"""Single-pass plan step 1 (PLAN_onepass.md): teacher targets for distilling the three flow-matching predictors.

For each training line (data/hutao_ft/train_v2.txt, with its word context) the live teacher runs once:
  logw: mean of 16 timing draws (32 steps, temp 0.7) in log frames            -> timing student target
  w:    ceil(exp(logw)) frame counts (the teacher timing everything else is conditioned on)
  p0/p1: pitch noise x0 (* 0.85) and the 32-step result from that x0 (normalized space)
  a0/a1: acoustic noise x0 (* 0.3) and the 8-step result (normalized residual space)
Saved as fp16 shards: <out>/shard_<k>.pt (list of dicts with the line's path and ids).
  python onepass_data.py runs/onepass_data [--device cuda] [--limit N]
"""
import argparse, math, sys, time
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import torch
sys.path.insert(0, "F:/TTS")
from train import build
torch.backends.cudnn.benchmark = False
from ttsnet import commons
from ttsnet.text import intersperse, SYMBOL_TO_ID
from ttsnet.context import expand

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--model", default="runs/dec_gta/gta.pt")
ap.add_argument("--device", default="cuda")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--shard", type=int, default=500)
a = ap.parse_args()
dev = a.device
a.out.mkdir(parents=True, exist_ok=True)
FT = Path("F:/TTS/data/hutao_ft")
ctxd = torch.load(FT / "ctx.pt", weights_only=False)
lines = [l.split("|") for l in (FT / "train_v2.txt").read_text(encoding="utf-8").splitlines()]
lines = [l for l in lines if l[0] in ctxd]
if a.limit:
    lines = lines[:a.limit]
ck = torch.load(a.model, map_location="cpu", weights_only=False)
net, _, _ = build(ck["config"], ck["n_speakers"], dev)
net.load_state_dict({k: v.float() for k, v in ck["g"].items()}); net.eval()
DEV = torch.LongTensor([SYMBOL_TO_ID[c] for c in "ptkfθsʃh"]).to(dev)
DUR_T, F0_T, AC_T, S, AS, NAVG, DMAX = 0.7, 0.85, 0.3, 32, 8, 16, 45


@torch.no_grad()
def teacher(path, ids_s):
    ids = torch.LongTensor([intersperse([int(t) for t in ids_s.split()])]).to(dev)
    xl = torch.LongTensor([ids.size(1)]).to(dev)
    v, ix = ctxd[path]; c = expand(v.float().numpy(), ix.long().numpy())[None].to(dev)
    g = net._g(torch.LongTensor([592]).to(dev))
    h, m_p, logs_p, x_mask = net.enc_p(ids, xl, g=g)
    cd = net.ctx_cond(h, c, "dur", x_mask)
    rep = lambda t: t.repeat_interleave(NAVG, 0)
    logw = net.fdp.sample(rep(cd), rep(x_mask), rep(g), temp=DUR_T, steps=S).view(NAVG, 1, -1).mean(0, keepdim=True)
    w = torch.clamp_max(torch.clamp_min(torch.ceil(torch.exp(logw)), 1) * x_mask, DMAX)
    y_len = torch.clamp_min(w.sum([1, 2]), 1).long()
    y_mask = commons.sequence_mask(y_len, None).unsqueeze(1).to(x_mask.dtype)
    attn = commons.generate_path(w, x_mask.unsqueeze(2) * y_mask.unsqueeze(-1)).squeeze(1)
    m_e = torch.matmul(attn, m_p.transpose(1, 2)).transpose(1, 2)
    h_e = torch.matmul(attn, h.transpose(1, 2)).transpose(1, 2)
    pred = net.pp(h_e, y_mask, g=g)
    hp = torch.matmul(attn, net.ctx_cond(h, c, "pitch", x_mask).transpose(1, 2)).transpose(1, 2)
    extra = net.pp_extra(pred) * y_mask
    p0 = torch.randn(1, 1, y_mask.size(2), device=dev) * F0_T
    x = p0.clone()
    for i in range(S):
        x = x + net.fpp.net(torch.cat([x, extra], 1), torch.full((1,), i / S, device=dev), hp, y_mask, g) / S
    p1 = x
    lf0 = (p1 * net.fpp.sd + net.fpp.mu) * y_mask
    f0 = torch.where(pred[:, 1] > 0, torch.exp(lf0[:, 0]), torch.zeros_like(lf0[:, 0])) * y_mask[:, 0]
    hit = torch.isin(ids, DEV).float()
    f0 = f0 * (1 - torch.matmul(attn, hit.unsqueeze(-1)).squeeze(-1).clamp(max=1))
    dm, _ = net.fpn(h_e, f0, y_mask, g=g)
    z_hat = net.flow((m_e + dm) * y_mask, y_mask, g=g, reverse=True)
    ff = net.fma.f0feat(f0)
    a0 = torch.randn_like(z_hat) * AC_T
    x = a0.clone()
    for i in range(AS):
        x = x + net.fma.net(x, torch.full((1,), i / AS, device=dev), z_hat, h_e, ff, y_mask, g) / AS
    a1 = x
    lw = ((logw - net.fdp.mu) / net.fdp.sd)[0, 0]  # normalized target
    hf = lambda t: t[0].half().cpu()
    return {"path": path, "ids": ids_s, "logw_n": lw.half().cpu(), "w": w[0, 0].short().cpu(),
            "p0": hf(p0), "p1": hf(p1), "a0": hf(a0), "a1": hf(a1)}


done = {int(p.stem.split("_")[1]) for p in a.out.glob("shard_*.pt")}
t0 = time.time()
for k in range(0, len(lines), a.shard):
    if k // a.shard in done:
        continue
    torch.manual_seed(20261210 + k)
    recs = [teacher(p, ids) for p, _, ids, _ in lines[k:k + a.shard]]
    torch.save(recs, a.out / f"shard_{k // a.shard:03d}.pt.tmp")
    (a.out / f"shard_{k // a.shard:03d}.pt.tmp").replace(a.out / f"shard_{k // a.shard:03d}.pt")
    print(f"{min(k + a.shard, len(lines))}/{len(lines)} lines ({time.time() - t0:.0f}s)", flush=True)
print("done")
