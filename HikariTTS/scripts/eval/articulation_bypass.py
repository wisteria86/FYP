"""Articulation report, step 0: free diagnostics. Which part of the text->latent path smears phone transitions?
40 of her real clips; every variant says the same sentence; same measures as articulation_diag.py. CPU only.
  live            single-pass live setting (predicted timing + pitch, 1-step acoustic sampler at temp 0.3)
  ac_temp 0 / 0.6 the same with the acoustic sampler's noise off / doubled
  real timing     her clip's MAS frame counts, predicted pitch, sampler
  real timing+f0  her timing and her pitch, sampler
  prior only      her timing and pitch, NO acoustic sampler (prior mean -> flow reverse -> decoder)
  recon           her clip's own posterior latent -> decoder (upper bound of the decoder)
  python articulation_bypass.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch
src = open("F:/TTS/articulation_diag.py", encoding="utf-8").read()
head = src[:src.index("groups = {")]
head = head.replace('build(ck["config"], ck["n_speakers"], "cpu")', 'build(ck["config"], ck["n_speakers"], "cuda")')
exec(compile(head, "articulation_diag", "exec"))   # build, net (on GPU), measures, vowel_sep, ...
dev = "cuda"
feats = feats.to(dev)


@torch.no_grad()
def mas_w(path, ids):  # GPU version
    import math
    y = torch.from_numpy(sf.read(path, dtype="float32")[0])[None].to(dev)
    spec = feats.linear(y); T = spec.size(2)
    g = net._g(torch.LongTensor([592]).to(dev)); x = torch.LongTensor([ids]).to(dev)
    h, m_p, logs_p, xm = net.enc_p(x, torch.LongTensor([len(ids)]).to(dev), g=g)
    _, m_q, _, ym = net.enc_q(spec, torch.LongTensor([T]).to(dev), g=g); z_p = net.flow(m_q, ym, g=g)
    s = torch.exp(-2 * logs_p)
    neg = (torch.sum(-0.5 * math.log(2 * math.pi) - logs_p, [1], keepdim=True) + torch.matmul(-0.5 * (z_p ** 2).transpose(1, 2), s)
           + torch.matmul(z_p.transpose(1, 2), m_p * s) + torch.sum(-0.5 * (m_p ** 2) * s, [1], keepdim=True))
    A = maximum_path(neg, (xm.unsqueeze(2) * ym.unsqueeze(-1)).squeeze(1))[0]
    return y[0].cpu().numpy(), A.sum(0).cpu().numpy().astype(int)
from ttsnet import commons
from ttsnet.text import SYMBOL_TO_ID
DEV = torch.LongTensor([SYMBOL_TO_ID[c] for c in "ptkfθsʃh"])
tts = LiveTTS(model=MODEL, device="cuda", eq_db=0)
real = [l for l in L if "/wav/real/" in l[0] and len((text.get(l[0]) or "").split()) >= 6][:40]


@torch.no_grad()
def synth(ids, w, ctx, f0_real=None, use_fma=True, ac_temp=0.3, seed=1):
    torch.manual_seed(seed)
    n = net; g = n._g(torch.LongTensor([592]).to(dev)); x = torch.LongTensor([ids]).to(dev)
    h, m_p, logs_p, xm = n.enc_p(x, torch.LongTensor([len(ids)]).to(dev), g=g)
    wt = torch.tensor(w, dtype=torch.float32, device=dev)[None, None]
    F = int(wt.sum()); ym = torch.ones(1, 1, F, device=dev)
    attn = commons.generate_path(wt, xm.unsqueeze(2) * ym.unsqueeze(-1)).squeeze(1)
    m_e = torch.matmul(attn, m_p.transpose(1, 2)).transpose(1, 2)
    h_e = torch.matmul(attn, h.transpose(1, 2)).transpose(1, 2)
    pred = n.pp(h_e, ym, g=g)
    if f0_real is None:
        hp = torch.matmul(attn, n.ctx_cond(h, ctx, "pitch", xm).transpose(1, 2)).transpose(1, 2)
        lf0 = n.sample_lf0(hp, pred, ym, g, 0.85, 1)
        f0 = torch.where(pred[:, 1] > 0, torch.exp(lf0[:, 0]), torch.zeros_like(lf0[:, 0]))
        f0 = f0 * (1 - torch.matmul(attn, torch.isin(x, DEV.to(dev)).float().unsqueeze(-1)).squeeze(-1).clamp(max=1))
    else:
        f0 = torch.from_numpy(np.pad(f0_real, (0, max(0, F - len(f0_real))))[:F])[None].float().to(dev)
    dm, _ = n.fpn(h_e, f0, ym, g=g)
    z_hat = n.flow((m_e + dm) * ym, ym, g=g, reverse=True)
    z = n.fma.sample(z_hat, h_e, f0, ym, g, temp=ac_temp, steps=1) if use_fma else z_hat
    return n.dec(z * ym, g=g, src=n.src(f0))[0, 0].float().cpu().numpy()


res = {k: [] for k in ["live", "live, ac_temp 0", "live, ac_temp 0.6", "real timing", "real timing+f0",
                       "prior only (real timing+f0)", "recon (her own latent)"]}
for p, _, ids_s, _ in real:
    s = text.get(p) or ""
    ph = phonemize([s])[0]; ids_p = intersperse(to_ids(ph))
    ctx_p = tts.wc.features([s], [ph])[0][None].to(dev)
    for name, at in [("live", 0.3), ("live, ac_temp 0", 0.0), ("live, ac_temp 0.6", 0.6)]:
        info = {}; kw = dict(tts.kw, ac_temp=at); kw["ctx"] = ctx_p
        with torch.no_grad():
            torch.manual_seed(1)
            o = tts.net.infer(torch.LongTensor([ids_p]).to(dev), torch.LongTensor([len(ids_p)]).to(dev), sid=tts.sid, max_len=3000, info=info, **kw)[0, 0].float().cpu().numpy()
        m = measures(o, ids_p, info["w"].numpy().astype(int))
        if m: res[name].append(m)
    ids = intersperse([int(i) for i in ids_s.split()])
    y, w = mas_w(p, ids)
    f0r = np.load(p.replace(d["audio_root"], d["f0_root"])[:-4] + ".npy").astype(np.float32)
    v, ix = __import__("torch").load("F:/TTS/data/hutao_ft/ctx.pt", weights_only=False)[p] if False else (None, None)
    ctx = tts.wc.features([s], [phonemize([s])[0]])[0][None].to(dev) if len(intersperse(to_ids(phonemize([s])[0]))) == len(ids) else None
    for name, kw in [("real timing", dict(f0_real=None)), ("real timing+f0", dict(f0_real=f0r)),
                     ("prior only (real timing+f0)", dict(f0_real=f0r, use_fma=False))]:
        if kw["f0_real"] is None and ctx is None:
            continue
        o = synth(ids, w, ctx, **kw)
        m = measures(o, ids, w)
        if m: res[name].append(m)
    with torch.no_grad():
        yt = torch.from_numpy(y)[None].to(dev); spec = feats.linear(yt); T = spec.size(2); g = net._g(torch.LongTensor([592]).to(dev))
        z, _, _, ymq = net.enc_q(spec, torch.LongTensor([T]).to(dev), g=g)
        f0t = torch.from_numpy(np.pad(f0r, (0, max(0, T - len(f0r))))[:T])[None].to(dev)
        o = net.dec(z * ymq, g=g, src=net.src(f0t))[0, 0].float().cpu().numpy()
    m = measures(o, ids, w)
    if m: res["recon (her own latent)"].append(m)

K = ["cv_db", "burst_db", "fric_cent", "flux_b", "contrast"]
print(f"{'variant (real clips: cv -2.3, burst 9.1, fric 2823, flux 1.28, contrast 19.5)':30s}")
print(f"{'variant':30s} " + " ".join(f"{k:>9s}" for k in K) + f" {'vowel_sep':>9s}")
for name, rs in res.items():
    if not rs: continue
    vals = [np.nanmedian([r[k] for r in rs]) for k in K]
    print(f"{name:30s} " + " ".join(f"{v:9.2f}" if abs(v) < 100 else f"{v:9.0f}" for v in vals)
          + f" {vowel_sep([v for r in rs for v in r['_vowels']]):9.3f} (n={len(rs)})", flush=True)
