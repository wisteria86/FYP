"""Single-pass plan step 2 (PLAN_onepass.md): distil the timing, pitch and acoustic flow-matching predictors into
one-step students, from the teacher targets made by onepass_data.py.

  timing  (fdp): v = net(x=0, t=0)          -> normalized 16-draw-mean log frames      (deterministic)
  pitch   (fpp): v = net(x0, t=0)           -> x1 - x0  (x0 = noise * 0.85, x1 = teacher's 32-step result)
  acoustic(fma): v = net(x0, t=0)           -> x1 - x0  (x0 = noise * 0.3,  x1 = teacher's 8-step result)
Students start from the teacher weights; everything else is frozen. Conditions are rebuilt per line from the frozen
model with the teacher's frame counts. Run time: fm_steps 1, ac_steps 1, dur_avg 1, dur_temp 0.

  python train_onepass.py --data runs/onepass_data --run runs/onepass [--steps 20000]
Stop safely: create <run>/STOP.
"""
import argparse, random, sys, time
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
ap.add_argument("--data", type=Path, default=Path("runs/onepass_data"))
ap.add_argument("--run", type=Path, default=Path("runs/onepass"))
ap.add_argument("--model", default="runs/dec_gta/gta.pt")
ap.add_argument("--device", default="cuda")
ap.add_argument("--steps", type=int, default=20000)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--ckpt-every", type=int, default=2500)
ap.add_argument("--val-frac", type=float, default=0.03)
a = ap.parse_args()
dev = a.device
a.run.mkdir(parents=True, exist_ok=True)
FT = Path("F:/TTS/data/hutao_ft")
ctxd = torch.load(FT / "ctx.pt", weights_only=False)
recs = [r for p in sorted(a.data.glob("shard_*.pt")) for r in torch.load(p, weights_only=False)]
random.Random(0).shuffle(recs)
nv = max(1, int(len(recs) * a.val_frac))
val, tr = recs[:nv], recs[nv:]
print(f"{len(recs)} lines: train {len(tr)}, val {nv}", flush=True)
ck = torch.load(a.model, map_location="cpu", weights_only=False)
net, _, _ = build(ck["config"], ck["n_speakers"], dev)
net.load_state_dict({k: v.float() for k, v in ck["g"].items()}); net.eval().requires_grad_(False)
mods = [net.fdp.net, net.fpp.net, net.fma.net]
for m in mods:
    m.requires_grad_(True)
params = [p for m in mods for p in m.parameters()]
opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)
DEV = torch.LongTensor([SYMBOL_TO_ID[c] for c in "ptkfθsʃh"]).to(dev)
g = net._g(torch.LongTensor([592]).to(dev))


@torch.no_grad()
def conds(r):
    ids = torch.LongTensor([intersperse([int(t) for t in r["ids"].split()])]).to(dev)
    xl = torch.LongTensor([ids.size(1)]).to(dev)
    v, ix = ctxd[r["path"]]; c = expand(v.float().numpy(), ix.long().numpy())[None].to(dev)
    h, m_p, _, x_mask = net.enc_p(ids, xl, g=g)
    cd = net.ctx_cond(h, c, "dur", x_mask)
    w = r["w"].to(dev).float()[None, None]
    F = int(w.sum()); y_mask = torch.ones(1, 1, F, device=dev)
    attn = commons.generate_path(w, x_mask.unsqueeze(2) * y_mask.unsqueeze(-1)).squeeze(1)
    m_e = torch.matmul(attn, m_p.transpose(1, 2)).transpose(1, 2)
    h_e = torch.matmul(attn, h.transpose(1, 2)).transpose(1, 2)
    pred = net.pp(h_e, y_mask, g=g)
    hp = torch.matmul(attn, net.ctx_cond(h, c, "pitch", x_mask).transpose(1, 2)).transpose(1, 2)
    extra = net.pp_extra(pred) * y_mask
    p1 = r["p1"].to(dev).float()[None]
    lf0 = (p1 * net.fpp.sd + net.fpp.mu) * y_mask
    f0 = torch.where(pred[:, 1] > 0, torch.exp(lf0[:, 0]), torch.zeros_like(lf0[:, 0]))
    f0 = f0 * (1 - torch.matmul(attn, torch.isin(ids, DEV).float().unsqueeze(-1)).squeeze(-1).clamp(max=1))
    dm, _ = net.fpn(h_e, f0, y_mask, g=g)
    z_hat = net.flow((m_e + dm) * y_mask, y_mask, g=g, reverse=True)
    return cd, x_mask, hp, extra, y_mask, z_hat, h_e, net.fma.f0feat(f0)


def losses(r, student=True):
    cd, xm, hp, extra, ym, z_hat, h_e, ff = conds(r)
    t0 = torch.zeros(1, device=dev)
    mse = lambda v, y, m: (((v - y) ** 2) * m).sum() / (m.sum() * v.size(1)).clamp(min=1)
    v = net.fdp.net(torch.zeros_like(xm), t0, cd, xm, g)
    ld = mse(v, r["logw_n"].to(dev).float()[None, None], xm)
    p0, p1 = r["p0"].to(dev).float()[None], r["p1"].to(dev).float()[None]
    v = net.fpp.net(torch.cat([p0, extra], 1), t0, hp, ym, g)
    lp = mse(v, p1 - p0, ym)
    a0, a1 = r["a0"].to(dev).float()[None], r["a1"].to(dev).float()[None]
    v = net.fma.net(a0, t0, z_hat, h_e, ff, ym, g)
    la = mse(v, a1 - a0, ym)
    return ld, lp, la


@torch.no_grad()
def validate():
    for m in mods:
        m.eval()
    s = torch.zeros(3)
    for r in val:
        s += torch.tensor([float(x) for x in losses(r)])
    for m in mods:
        m.train()
    return (s / len(val)).tolist()


def save(step):
    p = a.run / f"ckpt_{step}.pt"
    torch.save({"g": net.state_dict(), "config": ck["config"], "n_speakers": ck["n_speakers"], "step": step,
                "onepass": {"fm_steps": 1, "ac_steps": 1, "dur_avg": 1, "dur_temp": 0.0, "teacher": a.model}},
               p.with_suffix(".tmp"))
    p.with_suffix(".tmp").replace(p)


v0 = validate()
print(f"VAL step=0 (teacher weights, 1 step) dur={v0[0]:.4f} pitch={v0[1]:.4f} ac={v0[2]:.4f}", flush=True)
for m in mods:
    m.train()
step, t0, acc, i = 0, time.time(), torch.zeros(3), 0
while step < a.steps:
    lr = a.lr * min(1.0, (step + 1) / 500)
    for gp in opt.param_groups:
        gp["lr"] = lr
    opt.zero_grad(set_to_none=True)
    for _ in range(a.accum):
        r = tr[i % len(tr)]; i += 1
        if i % len(tr) == 0:
            random.shuffle(tr)
        ld, lp, la = losses(r)
        ((ld + lp + la) / a.accum).backward()
        acc += torch.tensor([float(ld), float(lp), float(la)]) / a.accum
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); step += 1
    if step % 100 == 0:
        print(f"step={step} s_per_step={(time.time() - t0) / 100:.2f} dur={acc[0] / 100:.4f} pitch={acc[1] / 100:.4f} ac={acc[2] / 100:.4f}", flush=True)
        t0, acc = time.time(), torch.zeros(3)
        if (a.run / "STOP").exists():
            save(step); (a.run / "STOP").unlink(); print("STOP file seen", flush=True); break
    if step % a.ckpt_every == 0:
        vv = validate()
        print(f"VAL step={step} dur={vv[0]:.4f} pitch={vv[1]:.4f} ac={vv[2]:.4f}", flush=True)
        save(step)
save(step)
print("done", flush=True)
