"""Export the live TTS to ONNX (CPU inference without PyTorch). 2026-12-10.

The sampling loops (16-draw timing, pitch, acoustic flow matching) stay in Python/NumPy; each loop step calls one
small ONNX graph. STFT of the sine source and the decoder's inverse STFT are done in NumPy (ONNX has no ISTFT).

Graphs written to <out>/:
  enc.onnx      ids, lengths, g, ctx  -> h, m_p, x_mask, cond_dur, cond_pitch (token level)
  fdp.onnx      xt, t, cond, mask, g  -> velocity            (timing flow-matching step; batch = draws)
  pp.onnx       h_exp, y_mask, g      -> pred                (deterministic pitch: voicing switch + baseline)
  fpp.onnx      xt, t, cond, mask, g, extra -> velocity      (pitch flow-matching step)
  prior.onnx    m_e, h_exp, f0, y_mask, g -> z_hat, ff       (pitch prior net + flow reverse + f0 features)
  fma.onnx      xt, t, z_hat, h_exp, ff, mask, g -> velocity (acoustic flow-matching step)
  dec.onnx      z, src, g             -> coeffs [1, T, n_fft+2] (decoder up to the iSTFT)
  electra.onnx  input_ids, attention_mask -> mean of last 4 hidden layers (word-meaning model)
  meta.json     norms, speaker vector g, sizes
  python -m ttsnet.onnx_export <model.pt> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class Enc(nn.Module):
    def __init__(self, net):
        super().__init__(); self.net = net

    def forward(self, ids, lengths, g, ctx):
        h, m_p, logs_p, x_mask = self.net.enc_p(ids, lengths, g=g)
        return h, m_p, x_mask, self.net.ctx_cond(h, ctx, "dur", x_mask), self.net.ctx_cond(h, ctx, "pitch", x_mask)


class Step(nn.Module):
    """One velocity evaluation of a flow-matching predictor (fdp or fpp)."""
    def __init__(self, pred, extra=False):
        super().__init__(); self.pred, self.extra = pred, extra

    def forward(self, xt, t, cond, mask, g, extra=None):
        x = torch.cat([xt, extra], 1) if self.extra else xt
        return self.pred.net(x, t, cond, mask, g)


class PP(nn.Module):
    def __init__(self, net):
        super().__init__(); self.net = net

    def forward(self, h_exp, y_mask, g):
        return self.net.pp(h_exp, y_mask, g=g)


class Prior(nn.Module):
    def __init__(self, net):
        super().__init__(); self.net = net

    def forward(self, m_e, h_exp, f0, y_mask, g):
        if self.net.f0_prior:
            dm, _ = self.net.fpn(h_exp, f0, y_mask, g=g)
            m_e = m_e + dm
        z_hat = self.net.flow(m_e * y_mask, y_mask, g=g, reverse=True)
        return z_hat, self.net.fma.f0feat(f0)


class FMA(nn.Module):
    def __init__(self, net):
        super().__init__(); self.net = net

    def forward(self, xt, t, z_hat, h_exp, ff, mask, g):
        return self.net.fma.net(xt, t, z_hat, h_exp, ff, mask, g)


class Dec(nn.Module):
    def __init__(self, net):
        super().__init__(); self.net = net

    def forward(self, z, src, g):
        x = z + self.net.dec.cond(g)
        return self.net.dec.backbone(x, src)


class Electra(nn.Module):
    def __init__(self, lm):
        super().__init__(); self.lm = lm

    def forward(self, input_ids, attention_mask):
        hs = self.lm(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True).hidden_states
        return torch.stack(hs[-4:]).mean(0)


def export(model_path, out):
    from train import build
    from ttsnet.context import WordContext
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    net, _, _ = build(cfg, ck["n_speakers"], "cpu")
    net.load_state_dict({k: v.float() for k, v in ck["g"].items()}); net.eval()
    g = net._g(torch.LongTensor([592])).detach()
    H, C, Z = net.enc_p.hidden_channels, 256, net.flow.channels if hasattr(net.flow, "channels") else 192
    T, F = 37, 120
    ex = dict(dynamo=False, opset_version=17, do_constant_folding=True)

    def go(m, args, name, ins, outs, dyn):
        torch.onnx.export(m, args, str(out / f"{name}.onnx"), input_names=ins, output_names=outs, dynamic_axes=dyn, **ex)
        print("exported", name, flush=True)

    with torch.no_grad():
        ids = torch.randint(10, 100, (1, T)); ctx = torch.randn(1, C, T)
        go(Enc(net), (ids, torch.LongTensor([T]), g, ctx), "enc", ["ids", "lengths", "g", "ctx"],
           ["h", "m_p", "x_mask", "cond_dur", "cond_pitch"],
           {"ids": {1: "T"}, "ctx": {2: "T"}, "h": {2: "T"}, "m_p": {2: "T"}, "x_mask": {2: "T"},
            "cond_dur": {2: "T"}, "cond_pitch": {2: "T"}})
        B = 4
        go(Step(net.fdp), (torch.randn(B, 1, T), torch.rand(B), torch.randn(B, H, T), torch.ones(B, 1, T), g.repeat(B, 1, 1)),
           "fdp", ["xt", "t", "cond", "mask", "g"], ["v"],
           {k: {0: "B", 2: "T"} for k in ["xt", "cond", "mask", "v"]} | {"t": {0: "B"}, "g": {0: "B"}})
        hx = torch.randn(1, H, F); ym = torch.ones(1, 1, F)
        go(PP(net), (hx, ym, g), "pp", ["h_exp", "y_mask", "g"], ["pred"], {"h_exp": {2: "F"}, "y_mask": {2: "F"}, "pred": {2: "F"}})
        go(Step(net.fpp, extra=True), (torch.randn(1, 1, F), torch.rand(1), torch.randn(1, H, F), ym, g, torch.randn(1, 1, F)),
           "fpp", ["xt", "t", "cond", "mask", "g", "extra"], ["v"], {k: {2: "F"} for k in ["xt", "cond", "mask", "extra", "v"]})
        mz = torch.randn(1, net.enc_p.out_channels, F); f0 = torch.rand(1, F) * 300 + 100
        go(Prior(net), (mz, hx, f0, ym, g), "prior", ["m_e", "h_exp", "f0", "y_mask", "g"], ["z_hat", "ff"],
           {"m_e": {2: "F"}, "h_exp": {2: "F"}, "f0": {1: "F"}, "y_mask": {2: "F"}, "z_hat": {2: "F"}, "ff": {2: "F"}})
        z_hat, ff = Prior(net)(mz, hx, f0, ym, g)
        go(FMA(net), (torch.randn_like(z_hat), torch.rand(1), z_hat, hx, ff, ym, g), "fma",
           ["xt", "t", "z_hat", "h_exp", "ff", "mask", "g"], ["v"],
           {k: {2: "F"} for k in ["xt", "z_hat", "h_exp", "ff", "mask", "v"]})
        src = net.src(f0)
        go(Dec(net), (torch.randn_like(z_hat), src, g), "dec", ["z", "src", "g"], ["coeffs"],
           {"z": {2: "F"}, "src": {2: "F"}, "coeffs": {1: "F"}})
        wc = WordContext("cpu")
        enc = wc.tok(["hello", "there", "friend"], is_split_into_words=True, return_tensors="pt")
        go(Electra(wc.lm), (enc["input_ids"], enc["attention_mask"]), "electra", ["input_ids", "attention_mask"], ["hidden"],
           {"input_ids": {1: "S"}, "attention_mask": {1: "S"}, "hidden": {1: "S"}})
        wc.tok.save_pretrained(str(out / "tokenizer"))
    s = net.source
    meta = {"g": g.numpy().tolist(), "fdp_mu": float(net.fdp.mu), "fdp_sd": float(net.fdp.sd),
            "fpp_mu": float(net.fpp.mu), "fpp_sd": float(net.fpp.sd), "fma_sd": float(net.fma.sd),
            "sr": cfg["data"]["sample_rate"], "n_fft": s.n_fft, "hop": s.hop, "n_harm": s.n_harm, "amp": s.amp,
            "noise_std": s.noise_std, "dec_n_fft": net.dec.head.n_fft, "dec_hop": net.dec.head.hop}
    from ttsnet.models import LF0_CENTER
    meta["lf0_center"] = float(LF0_CENTER)
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    print("done ->", out)


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2])
