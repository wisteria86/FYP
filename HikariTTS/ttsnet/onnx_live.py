"""ONNX Runtime version of the live TTS (ttsnet/live.py), CPU only, no PyTorch needed at run time. 2026-12-10.

Same algorithm as SynthesizerTrn.infer with the live setting: timing = mean of 16 flow-matching draws (one batched
call per step) rounded UP, sampled pitch with the deterministic voicing switch, devoiced p t k f th s sh h, pitch
prior + flow reverse, 8 acoustic flow-matching steps, decoder; sine-source STFT and the decoder's inverse STFT in
NumPy. Graphs come from ttsnet/onnx_export.py.

    from ttsnet.onnx_live import OnnxTTS
    tts = OnnxTTS("runs/onnx")                       # threads=4, eq_db=7
    for sentence, wav in tts.stream("Hello there. How are you?"): ...

`Graphs` can also run the same graphs in PyTorch (backend="torch") to check the ONNX numbers exactly.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from .text import phonemize, to_ids, intersperse, SYMBOL_TO_ID, PUNCT, SYMBOLS  # noqa: E402
from .context import WordContext, expand  # noqa: E402
from .eq import presence  # noqa: E402
from .live import split_sentences, clean  # noqa: E402

LIVE = dict(dur_temp=0.7, f0_temp=0.85, ac_temp=0.3, fm_steps=32, ac_steps=8, dur_max=45, dur_avg=16, length_scale=1.0)
DEVOICE = "ptkfθsʃh"
NAMES = ["enc", "fdp", "pp", "fpp", "prior", "fma", "dec", "electra"]


class Graphs:
    """The 8 graphs behind one interface: ONNX Runtime sessions, or the same wrappers in PyTorch."""
    def __init__(self, d, backend="ort", threads=4, model=None):
        self.backend = backend
        if backend == "ort":
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.s = {n: ort.InferenceSession(str(Path(d) / f"{n}.onnx"), so, providers=["CPUExecutionProvider"]) for n in NAMES}
        else:
            import torch
            from train import build
            from . import onnx_export as E
            torch.set_num_threads(threads)
            ck = torch.load(model, map_location="cpu", weights_only=False)
            net, _, _ = build(ck["config"], ck["n_speakers"], "cpu")
            net.load_state_dict({k: v.float() for k, v in ck["g"].items()}); net.eval()
            wc = WordContext("cpu")
            self.torch = torch
            self.m = {"enc": E.Enc(net), "fdp": E.Step(net.fdp), "pp": E.PP(net), "fpp": E.Step(net.fpp, extra=True),
                      "prior": E.Prior(net), "fma": E.FMA(net), "dec": E.Dec(net), "electra": E.Electra(wc.lm)}

    def __call__(self, name, **kw):
        if self.backend == "ort":
            sess = self.s[name]
            feed = {i.name: kw[i.name] for i in sess.get_inputs()}
            return sess.run(None, feed)
        t = self.torch
        args = {k: t.from_numpy(np.ascontiguousarray(v)) for k, v in kw.items()}
        with t.no_grad():
            out = self.m[name](**args)
        out = out if isinstance(out, (tuple, list)) else (out,)
        return [o.numpy() for o in out]


class OnnxTTS:
    def __init__(self, d=ROOT / "runs/onnx", threads=4, eq_db=7.0, backend="ort", model=None, seed=None, **overrides):
        self.d = Path(d)
        self.meta = json.loads((self.d / "meta.json").read_text(encoding="utf-8"))
        self.g = np.asarray(self.meta["g"], np.float32)
        self.sr = self.meta["sr"]
        self.G = Graphs(self.d, backend, threads, model)
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(self.d / "tokenizer" / "tokenizer.json"))
        self.kw = dict(LIVE, **overrides)
        self.eq_db, self.seed = eq_db, seed
        self.devoice = np.array([SYMBOL_TO_ID[c] for c in DEVOICE])
        self.marks = {SYMBOLS.index(c) for c in "ˈˌːˑ"}
        n = self.meta["n_fft"]
        self.win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)   # periodic Hann (torch default)
        dn = self.meta["dec_n_fft"]
        self.dwin = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(dn) / dn)).astype(np.float32)
        self.say("Hi.", seed=0)  # warm-up

    # ---- word meaning (ELECTRA-small), same as WordContext.word_vectors / token_word_index ----
    def word_ctx(self, sentence, ph):
        words = sentence.split()
        enc = self.tok.encode(words, is_pretokenized=True)
        ids, wid = enc.ids[:256], enc.word_ids[:256]
        hid = self.G("electra", input_ids=np.array([ids], np.int64), attention_mask=np.ones((1, len(ids)), np.int64))[0][0]
        v = np.zeros((len(words), 256), np.float32); n = np.zeros(len(words))
        for j, w in enumerate(wid):
            if w is not None:
                v[w] += hid[j]; n[w] += 1
        v /= np.maximum(n, 1)[:, None]
        ix = WordContext.token_word_index([sentence], [ph])[0]
        return expand(v, ix).numpy()[None].astype(np.float32)   # [1, 256, 2T+1]

    def _source(self, f0, rng):
        m = self.meta; hop, sr, K = m["hop"], m["sr"], m["n_harm"]
        f0u = np.repeat(f0.astype(np.float64), hop)
        voiced = (f0u > 0).astype(np.float64)
        k = np.arange(1, K + 1)[:, None]
        phase = np.cumsum(f0u / sr * k, axis=1)
        alias = (f0u[None] * k < sr / 2)
        sines = (np.sin(2 * np.pi * phase) * alias).sum(0) / math.sqrt(K)
        noise_amp = voiced * m["noise_std"] + (1 - voiced) * m["amp"] / 3
        e = (m["amp"] * sines * voiced + noise_amp * rng.standard_normal(f0u.size)).astype(np.float32)
        n = m["n_fft"]; pad = (n - hop) // 2
        e = np.pad(e, (pad, pad), mode="reflect")
        F = 1 + (len(e) - n) // hop
        fr = np.lib.stride_tricks.as_strided(e, (F, n), (e.strides[0] * hop, e.strides[0])) * self.win
        s = np.fft.rfft(fr, axis=1).T                                   # [n/2+1, F]
        s = s * (np.abs(s) + 1e-4) ** -0.5
        lf0 = np.where(f0 > 0, np.log(np.maximum(f0, 1.0)) - m["lf0_center"], 0.0)
        return np.concatenate([s.real, s.imag, lf0[None], (f0 > 0)[None].astype(np.float64)], 0)[None].astype(np.float32)

    def _istft(self, coeffs):
        n, hop = self.meta["dec_n_fft"], self.meta["dec_hop"]
        x = coeffs[0].T.astype(np.float64)                              # [n+2, F]
        mag, p = np.split(x, 2, axis=0)
        mag = np.minimum(np.exp(mag), 1e2)
        spec = mag * np.exp(1j * p)
        F = spec.shape[1]
        fr = np.fft.irfft(spec.T, n=n, axis=1) * self.dwin              # [F, n]
        L = n + hop * (F - 1)
        y = np.zeros(L); env = np.zeros(L)
        for i in range(F):
            y[i * hop:i * hop + n] += fr[i]; env[i * hop:i * hop + n] += self.dwin ** 2
        y /= np.where(env > 1e-11, env, 1.0)
        start = n // 2 + (n - hop) // 2
        return y[start:start + F * hop].astype(np.float32)

    def say(self, sentence, seed=None):
        k = self.kw
        rng = np.random.default_rng(seed if seed is not None else self.seed)
        ph = phonemize([sentence])[0]
        ids = np.array(intersperse(to_ids(ph)), np.int64)
        T = len(ids); g = self.g
        ctx = self.word_ctx(sentence, ph)
        h, m_p, x_mask, cd, cp = self.G("enc", ids=ids[None], lengths=np.array([T], np.int64), g=g, ctx=ctx)
        # timing: B draws in one batch per step, mean in log space, round up
        B, S = k["dur_avg"], k.get("dur_steps") or k["fm_steps"]
        x = (rng.standard_normal((B, 1, T)) * k["dur_temp"]).astype(np.float32)
        cdB, mB, gB = np.repeat(cd, B, 0), np.repeat(x_mask, B, 0), np.repeat(g, B, 0)
        for i in range(S):
            x = x + self.G("fdp", xt=x, t=np.full(B, i / S, np.float32), cond=cdB, mask=mB, g=gB)[0] / S
        logw = ((x * self.meta["fdp_sd"] + self.meta["fdp_mu"]) * mB).mean(0)[0]
        w = np.clip(np.ceil(np.exp(logw) * k["length_scale"]), 1, k["dur_max"]).astype(np.int64)
        idx = np.repeat(np.arange(T), w)                                 # frame -> token
        F = idx.size; ym = np.ones((1, 1, F), np.float32)
        m_e, h_e, hp = m_p[:, :, idx], h[:, :, idx], cp[:, :, idx]
        pred = self.G("pp", h_exp=h_e, y_mask=ym, g=g)[0]
        extra = ((pred[:, :1] + self.meta["lf0_center"] - self.meta["fpp_mu"]) / self.meta["fpp_sd"]).astype(np.float32)
        x = (rng.standard_normal((1, 1, F)) * k["f0_temp"]).astype(np.float32)
        S = k.get("f0_steps") or k["fm_steps"]
        for i in range(S):
            x = x + self.G("fpp", xt=x, t=np.full(1, i / S, np.float32), cond=hp, mask=ym, g=g, extra=extra)[0] / S
        lf0 = x * self.meta["fpp_sd"] + self.meta["fpp_mu"]
        f0 = np.where(pred[:, 1] > 0, np.exp(lf0[:, 0]), 0.0).astype(np.float32)
        f0 = f0 * (1 - np.isin(ids, self.devoice)[idx])[None]
        z_hat, ff = self.G("prior", m_e=m_e, h_exp=h_e, f0=f0.astype(np.float32), y_mask=ym, g=g)
        A = k["ac_steps"]
        x = (rng.standard_normal(z_hat.shape) * k["ac_temp"]).astype(np.float32)
        for i in range(A):
            x = x + self.G("fma", xt=x, t=np.full(1, i / A, np.float32), z_hat=z_hat, h_exp=h_e, ff=ff, mask=ym, g=g)[0] / A
        z = ((z_hat + self.meta["fma_sd"] * x) * ym).astype(np.float32)
        src = self._source(f0[0], rng)
        coeffs = self.G("dec", z=z, src=src, g=g)[0]
        wav = self._istft(coeffs)
        return presence(wav, self.sr, gain_db=self.eq_db) if self.eq_db else wav

    def stream(self, text, gap_ms=0):
        for i, s in enumerate(split_sentences(text)):
            w = self.say(s, None if self.seed is None else self.seed + i)
            if gap_ms:
                w = np.concatenate([w, np.zeros(int(self.sr * gap_ms / 1000), np.float32)])
            yield s, w
