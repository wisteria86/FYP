"""Phase 2 (PLAN_single_take.md): preference fine-tuning of the timing (fdp) and pitch (fpp) predictors.

Flow-matching DPO (Diffusion-DPO adapted to rectified flow) against a frozen reference copy:
  e(model, x) = masked MSE of the predicted velocity at a random (t, noise) point of sample x
  delta = [e_theta(win) - e_ref(win)] - [e_theta(lose) - e_ref(lose)]   (timing + pitch together)
  L_dpo = -log sigmoid(-beta * delta)
Pairs per training line (from gen_pref.py data.pt):
  some takes clean, some not -> win = a clean take,                       lose = the worst take
  every take has a word error -> win = the clip's REAL timing/pitch (MAS), lose = the worst take
Anchor: the ordinary flow-matching loss on the line's real timing/pitch (weight --sft), so the predictors
stay close to natural speech. Everything except fdp / fpp / word-context projections is frozen.

  python train_pref.py --data runs/pref/data.pt --run runs/pref_train [--beta 200] [--steps 1000]
Stop safely: create <run>/STOP.
"""
import argparse, copy, math, random, sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch, soundfile as sf
import torch.nn.functional as F
from pathlib import Path
sys.path.insert(0, "F:/TTS")
from train import build
torch.backends.cudnn.benchmark = False
from ttsnet import commons
from ttsnet.audio import Features
from ttsnet.text import intersperse
from ttsnet.context import expand
from ttsnet.mas import maximum_path
from ttsnet.prosody_fm import interp_lf0

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="runs/pref/data.pt")
ap.add_argument("--run", default="runs/pref_train")
ap.add_argument("--model", default="runs/hutao2_fma/polished.pt")
ap.add_argument("--beta", type=float, default=200.0)
ap.add_argument("--sft", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--steps", type=int, default=1000)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--n-t", type=int, default=4, help="flow times sampled per pair (variance reduction)")
ap.add_argument("--ckpt-every", type=int, default=250)
ap.add_argument("--val-frac", type=float, default=0.08)
a = ap.parse_args()
dev = "cuda"
run = Path(a.run); run.mkdir(parents=True, exist_ok=True)
FT = Path("F:/TTS/data/hutao_ft")
ctxd = torch.load(FT / "ctx.pt", weights_only=False)

ck = torch.load(a.model, map_location="cpu", weights_only=False)
cfg = ck["config"]; d = cfg["data"]
net, _, _ = build(cfg, ck["n_speakers"], dev)
net.load_state_dict(ck["g"]); net.eval().requires_grad_(False)
ref, _, _ = build(cfg, ck["n_speakers"], dev)
ref.load_state_dict(ck["g"]); ref.eval().requires_grad_(False)
mods = [net.fdp, net.fpp] + ([net.ctx_dur, net.ctx_pitch] if net.ctx_dim else [])
for m in mods:
    m.requires_grad_(True)
params = [p for m in mods for p in m.parameters()]
print(f"training {sum(p.numel() for p in params) / 1e6:.2f}M (fdp + fpp + word context); beta {a.beta} sft {a.sft} lr {a.lr}", flush=True)
opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)
feats = Features(d["sample_rate"], d["n_fft"], d["hop_length"], d["n_mels"], d["fmin"], d["fmax"]).to(dev)

# ---- pairs ----
recs = torch.load(a.data, weights_only=False)
items = []
for r in recs:
    tk = sorted(r["takes"], key=lambda t: t["wer"])
    if tk[-1]["wer"] == 0:
        kind = "sft_only"
    elif tk[0]["wer"] == 0:
        kind = "take_vs_take"
    else:
        kind = "real_vs_take"
    items.append({"r": r, "kind": kind, "win": tk[0], "lose": tk[-1]})
random.Random(0).shuffle(items)
nv = int(len(items) * a.val_frac)
val, tr = items[:nv], items[nv:]
cnt = lambda xs, k: sum(i["kind"] == k for i in xs)
print(f"lines {len(items)}: take_vs_take {cnt(items, 'take_vs_take')}, real_vs_take {cnt(items, 'real_vs_take')}, "
      f"sft_only {cnt(items, 'sft_only')}; val {nv}", flush=True)


def line_inputs(m, r):
    """Frozen text side for one line (with model m's word-context projections)."""
    ids = intersperse([int(t) for t in r["ids"].split()])
    x = torch.LongTensor([ids]).to(dev); xl = torch.LongTensor([len(ids)]).to(dev)
    g = m._g(torch.LongTensor([592]).to(dev))
    with torch.no_grad():
        h, m_p, logs_p, xm = m.enc_p(x, xl, g=g)
    v, ix = ctxd[r["path"]]; c = expand(v.float().numpy(), ix.long().numpy())[None].to(dev)
    return x, h.float(), m_p.float(), logs_p.float(), xm.float(), g.float(), c


@torch.no_grad()
def real_targets(r, h, m_p, logs_p, xm, g):
    """MAS timing (log frames per token) + continuous real log F0 of the clip, and its alignment."""
    y = torch.from_numpy(sf.read(r["path"], dtype="float32")[0])[None].to(dev)
    spec = feats.linear(y); T = spec.size(2)
    _, m_q, _, ym = net.enc_q(spec, torch.LongTensor([T]).to(dev), g=g)
    z_p = net.flow(m_q, ym, g=g).float(); ym = ym.float()
    s = torch.exp(-2 * logs_p)
    neg = (torch.sum(-0.5 * math.log(2 * math.pi) - logs_p, [1], keepdim=True)
           + torch.matmul(-0.5 * (z_p ** 2).transpose(1, 2), s) + torch.matmul(z_p.transpose(1, 2), m_p * s)
           + torch.sum(-0.5 * (m_p ** 2) * s, [1], keepdim=True))
    attn = maximum_path(neg, (xm.unsqueeze(2) * ym.unsqueeze(-1)).squeeze(1))  # [1, Ty, Tx]
    logw = torch.log(attn.sum(1, keepdim=True).clamp(min=1)) * xm
    f0 = np.load(r["path"].replace(d["audio_root"], d["f0_root"])[:-4] + ".npy").astype(np.float32)
    f0 = torch.from_numpy(np.pad(f0, (0, max(0, T - len(f0))))[:T])[None].to(dev)
    lf0 = interp_lf0(f0, torch.LongTensor([T]))[:, None] * ym
    return logw, lf0, attn, ym


def take_targets(tk, xm):
    """A rendered take's raw timing draw and pitch draw, with the alignment its rounded frames imply."""
    w = tk["w"].to(dev)[None, None].float()
    Ty = int(w.sum())
    ym = torch.ones(1, 1, Ty, device=dev)
    attn = commons.generate_path(w, xm.unsqueeze(2) * ym.unsqueeze(-1)).squeeze(1)  # [1, Ty, Tx], as infer()
    logw = tk["logw"].to(dev)[None, None] * xm
    lf0 = tk["lf0"].to(dev)[None, None][:, :, :Ty]
    return logw, lf0, attn, ym


def fm_err(m, pred_mod, cond, target, mask, x0, t, g, extra=None):
    """Masked velocity MSE of predictor pred_mod (fdp or fpp of model m) at flow time t with noise x0."""
    x1 = (target - pred_mod.mu) / pred_mod.sd
    tt = t[:, None, None]
    xt = (1 - tt) * x0 + tt * x1
    if extra is not None:
        xt = torch.cat([xt, extra], 1)
    v = pred_mod.net(xt, t, cond, mask, g)
    return (((v - (x1 - x0)) ** 2) * mask).sum() / mask.sum().clamp(min=1)


def sample_err(m, h, xm, g, c, logw, lf0, attn, ym, noise):
    """Timing + pitch flow-matching error of model m for one (timing, pitch) sample, with shared noise."""
    cd = m.ctx_cond(h, c, "dur", xm)
    cp = torch.matmul(attn, m.ctx_cond(h, c, "pitch", xm).transpose(1, 2)).transpose(1, 2)
    h_exp = torch.matmul(attn, h.transpose(1, 2)).transpose(1, 2)
    with torch.no_grad():
        pred = net.pp(h_exp, ym, g=g).float()  # frozen deterministic pitch / voicing baseline
    extra = net.pp_extra(pred) * ym
    e = 0.0
    for (x0d, x0p, t) in noise:
        e = e + fm_err(m, m.fdp, cd, logw, xm, x0d, t, g) + fm_err(m, m.fpp, cp, lf0, ym, x0p, t, g, extra)
    return e / len(noise)


def item_losses(it, train=True):
    r = it["r"]
    x, h, m_p, logs_p, xm, g, c = line_inputs(net, r)
    rl, rf, ra, rym = real_targets(r, h, m_p, logs_p, xm, g)
    def noise_for(lw, lf):
        return [(torch.randn_like(lw), torch.randn_like(lf), torch.rand(1, device=dev)) for _ in range(a.n_t)]
    # anchor: plain flow matching on the clip's real timing / pitch
    sft = sample_err(net, h, xm, g, c, rl, rf, ra, rym, noise_for(rl, rf))
    if it["kind"] == "sft_only":
        return sft, None, None
    W = (rl, rf, ra, rym) if it["kind"] == "real_vs_take" else take_targets(it["win"], xm)
    Lz = take_targets(it["lose"], xm)
    nw, nl = noise_for(W[0], W[1]), noise_for(Lz[0], Lz[1])
    ew, el = sample_err(net, h, xm, g, c, *W, nw), sample_err(net, h, xm, g, c, *Lz, nl)
    with torch.no_grad():
        rw, rlz = sample_err(ref, h, xm, g, c, *W, nw), sample_err(ref, h, xm, g, c, *Lz, nl)
    delta = (ew - rw) - (el - rlz)
    return sft, -F.logsigmoid(-a.beta * delta), delta.detach()


@torch.no_grad()
def validate():
    for m in mods:
        m.eval()
    torch.manual_seed(0)
    s, acc, n_p, dl = 0.0, 0, 0, []
    for it in val:
        sft, dpo, delta = item_losses(it, train=False)
        s += float(sft)
        if delta is not None:
            acc += int(delta < 0); n_p += 1; dl.append(float(delta))
    for m in mods:
        m.train()
    return {"val_sft": s / max(len(val), 1), "val_pref_acc": acc / max(n_p, 1), "val_delta": float(np.mean(dl)) if dl else 0.0}


def save(step):
    p = run / f"ckpt_{step}.pt"
    torch.save({"g": net.state_dict(), "step": step, "config": cfg, "n_speakers": ck["n_speakers"],
                "warm_from": a.model, "pref": vars(a)}, p.with_suffix(".tmp"))
    p.with_suffix(".tmp").replace(p)
    return p


v = validate()
print("VAL step=0 " + " ".join(f"{k}={x:.4f}" for k, x in v.items()), flush=True)
for m in mods:
    m.train()
step, t0, order = 0, time.time(), []
acc = {"sft": 0.0, "dpo": 0.0, "win": 0, "n": 0}
while step < a.steps:
    if len(order) < a.batch:
        order += random.sample(range(len(tr)), len(tr))
    batch = [tr[order.pop()] for _ in range(a.batch)]
    lr = a.lr * min(1.0, (step + 1) / 50)
    for gp in opt.param_groups:
        gp["lr"] = lr
    opt.zero_grad(set_to_none=True)
    for it in batch:
        sft, dpo, delta = item_losses(it)
        loss = a.sft * sft + (dpo if dpo is not None else 0.0)
        (loss / a.batch).backward()
        acc["sft"] += float(sft)
        if dpo is not None:
            acc["dpo"] += float(dpo); acc["win"] += int(delta < 0); acc["n"] += 1
    gn = torch.nn.utils.clip_grad_norm_(params, 5.0)
    opt.step()
    step += 1
    if step % 25 == 0:
        print(f"step={step} s_per_step={(time.time() - t0) / 25:.2f} lr={lr:.1e} sft={acc['sft'] / (25 * a.batch):.4f} "
              f"dpo={acc['dpo'] / max(acc['n'], 1):.4f} pref_acc={acc['win'] / max(acc['n'], 1):.3f} grad={float(gn):.3f}", flush=True)
        t0, acc = time.time(), {"sft": 0.0, "dpo": 0.0, "win": 0, "n": 0}
        if (run / "STOP").exists():
            (run / "STOP").unlink(); print(f"STOP: saved {save(step).name}", flush=True); break
    if step % a.ckpt_every == 0:
        save(step)
        v = validate()
        print(f"VAL step={step} " + " ".join(f"{k}={x:.4f}" for k, x in v.items()), flush=True)
print("done", flush=True)
