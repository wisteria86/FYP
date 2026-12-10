"""PLAN_predictors.md step 2: pretrain the timing (fdp) and pitch (fpp) predictors + word-context projections
on LibriTTS-R only (no Hu Tao data). Everything else is the v2 polished model, frozen.

- Predictor inputs: polished's text encoder (what they see at run time) and the clip's speaker embedding.
- Timing targets: MAS with the LibriTTS base model (--align), whose posterior side was never retrained on Hu Tao.
- Pitch targets: the LibriTTS pitch tracks. Pitch baseline input: polished's deterministic pitch predictor.
- fdp / fpp / ctx projections start FRESH (not from the Hu Tao-trained ones); normalisation from LibriTTS.
- Word context is looked up in the main process (the 1.2 GB table is never copied into loader workers).
Checkpoints are the full polished model with the new predictors, so they drop into single_take_eval.py.

  python pretrain_prosody.py --config configs/pre_prosody.json --run runs/pre_prosody
Stop safely: create <run>/STOP (resumes from the last checkpoint on rerun).
"""
import argparse, json, math, time, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from train import build
torch.backends.cudnn.benchmark = False
from ttsnet.audio import Features
from ttsnet.data import TTSDataset, BucketSampler, collate
from ttsnet.mas import maximum_path
from ttsnet.prosody_fm import interp_lf0
from ttsnet.context import CTX_DIM, expand

ROOT = Path(__file__).parent


class Indexed(Dataset):
    def __init__(self, ds):
        self.ds = ds
    def __len__(self):
        return len(self.ds)
    def __getitem__(self, i):
        return (*self.ds[i], i)


class IdxCollate:
    """collate() plus the dataset indices in collate's (length-sorted) order."""
    def __call__(self, items):
        out = collate([it[:-1] for it in items])
        order = sorted(range(len(items)), key=lambda k: items[k][1].size(0), reverse=True)
        return out, [items[k][-1] for k in order]


def ctx_batch(ctx, paths, idx, Tx):
    c = torch.zeros(len(idx), CTX_DIM, Tx)
    for r, i in enumerate(idx):
        v, ix = ctx[paths[i]]
        e = expand(v.float().numpy(), ix.long().numpy())
        c[r, :, :e.size(1)] = e
    return c


@torch.no_grad()
def targets(net, anet, feats, batch, hop, dev):
    """h / pitch baseline from polished (net); MAS durations from the base model (anet)."""
    x, xl, wav, wl, sid, f0 = (b.to(dev) for b in batch)
    yl = wl // hop
    spec = feats.linear(wav)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        g = net._g(sid)
        h, _, _, x_mask = net.enc_p(x, xl, g=g)
        ga = anet._g(sid)
        _, m_p, logs_p, _ = anet.enc_p(x, xl, g=ga)
        _, m_q, _, y_mask = anet.enc_q(spec, yl, g=ga)
        z_p = anet.flow(m_q, y_mask, g=ga)
    h, m_p, logs_p, z_p, g = h.float(), m_p.float(), logs_p.float(), z_p.float(), g.float()
    x_mask, y_mask = x_mask.float(), y_mask.float()
    s = torch.exp(-2 * logs_p)
    neg = (torch.sum(-0.5 * math.log(2 * math.pi) - logs_p, [1], keepdim=True)
           + torch.matmul(-0.5 * (z_p ** 2).transpose(1, 2), s)
           + torch.matmul(z_p.transpose(1, 2), m_p * s)
           + torch.sum(-0.5 * (m_p ** 2) * s, [1], keepdim=True))
    attn = maximum_path(neg, (x_mask.unsqueeze(2) * y_mask.unsqueeze(-1)).squeeze(1))
    logw = torch.log(attn.sum(1, keepdim=True).clamp(min=1)) * x_mask
    h_exp = torch.matmul(attn, h.transpose(1, 2)).transpose(1, 2)
    T = y_mask.size(2)
    f0 = f0[:, :T] * y_mask[:, 0]
    pred = net.pp(h_exp, y_mask, g=g).float()
    lf0 = interp_lf0(f0, yl)[:, None] * y_mask
    voiced = (f0 > 0).float()[:, None] * y_mask
    return h, x_mask, logw, y_mask, pred, lf0, voiced, g, attn


def conds(net, h, xm, attn, c):
    cd = net.ctx_cond(h, c, "dur", xm)
    cp = net.ctx_cond(h, c, "pitch", xm)
    return cd, torch.matmul(attn, cp.transpose(1, 2)).transpose(1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    fc = json.loads((ROOT / a.config).read_text(encoding="utf-8"))
    run = ROOT / a.run; run.mkdir(parents=True, exist_ok=True)
    dev = "cuda"

    ckpts = sorted(run.glob("ckpt_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    src = ckpts[-1] if ckpts else ROOT / fc["init"]
    ck = torch.load(src, map_location="cpu", weights_only=False)
    cfg = ck["config"]; d = cfg["data"]; n_speakers = ck["n_speakers"]
    net, _, _ = build(cfg, n_speakers, dev)
    sd = ck["g"] if ckpts else {k: v for k, v in ck["g"].items() if not k.startswith(("fdp.", "fpp.", "ctx_"))}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith(("fdp.", "fpp.", "ctx_")) for k in missing), (missing, unexpected)
    net.eval().requires_grad_(False)
    ak = torch.load(ROOT / fc["align"], map_location="cpu", weights_only=False)
    anet, _, _ = build(ak["config"], ak["n_speakers"], dev)
    anet.load_state_dict(ak["g"], strict=False); anet.eval().requires_grad_(False)
    del ak
    mods = [net.fdp, net.fpp, net.ctx_dur, net.ctx_pitch]
    for m in mods:
        m.requires_grad_(True)
    params = [p for m in mods for p in m.parameters()]
    print(f"{'resume' if ckpts else 'init'} from {src.name}: training {sum(p.numel() for p in params)/1e6:.2f}M fresh "
          f"(fdp + fpp + word context); MAS from {fc['align']}", flush=True)
    opt = torch.optim.AdamW(params, lr=fc["lr"], betas=(0.9, 0.99), weight_decay=fc.get("weight_decay", 0.01))
    step = 0
    if ckpts:
        opt.load_state_dict(ck["opt"]); step = ck["step"]
    del ck

    feats = Features(d["sample_rate"], d["n_fft"], d["hop_length"], d["n_mels"], d["fmin"], d["fmax"]).to(dev)
    roots = (fc["audio_root"], fc["f0_root"])
    ds = TTSDataset(ROOT / fc["train_filelist"], d["hop_length"], d["sample_rate"], 14.0, 0.8, f0_roots=roots)
    vds = TTSDataset(ROOT / fc["val_filelist"], d["hop_length"], d["sample_rate"], 14.0, 0.8, f0_roots=roots)
    paths, vpaths = [it[0] for it in ds.items], [it[0] for it in vds.items]
    ctx = torch.load(ROOT / fc["ctx"], weights_only=False)
    print(f"train {len(ds)} clips, val {len(vds)}; ctx {len(ctx)}", flush=True)
    vbatches = list(DataLoader(Indexed(vds), batch_size=8, shuffle=False, collate_fn=IdxCollate()))
    hop = d["hop_length"]

    def loader(epoch):
        smp = BucketSampler(ds.lengths, fc["max_frames_per_batch"], fc["max_batch"], seed=1000 + epoch + step)
        smp.epoch = epoch
        return DataLoader(Indexed(ds), batch_sampler=smp, collate_fn=IdxCollate(), num_workers=2, persistent_workers=False)

    def losses(bi, P):
        batch, idx = bi
        h, xm, logw, ym, pred, lf0, voiced, g, attn = targets(net, anet, feats, batch, hop, dev)
        c = ctx_batch(ctx, P, idx, h.size(2)).to(dev)
        cd, cp = conds(net, h, xm, attn, c)
        return net.fdp.fm_loss(cd, logw, xm, g), net.fpp.fm_loss(cp, lf0, ym, g, extra=net.pp_extra(pred) * ym)

    if not ckpts:  # normalisation from LibriTTS targets
        lw, lf = [], []
        for i, (batch, _) in enumerate(loader(0)):
            h, xm, logw, ym, pred, lf0, voiced, g, attn = targets(net, anet, feats, batch, hop, dev)
            lw.append(logw[xm > 0].cpu()); lf.append(lf0[voiced > 0].cpu())
            if i == 60:
                break
        lw, lf = torch.cat(lw), torch.cat(lf)
        net.fdp.mu.fill_(lw.mean()); net.fdp.sd.fill_(lw.std())
        net.fpp.mu.fill_(lf.mean()); net.fpp.sd.fill_(lf.std())
        print(f"norm: log-dur mean {lw.mean():.3f} sd {lw.std():.3f} | log-F0 mean {lf.mean():.3f} "
              f"({math.exp(lf.mean()):.0f} Hz) sd {lf.std():.3f}", flush=True)

    @torch.no_grad()
    def validate():
        for m in mods:
            m.eval()
        torch.manual_seed(0)
        ld = lp = 0.0; dc, pc = [], []
        for batch, idx in vbatches:
            h, xm, logw, ym, pred, lf0, voiced, g, attn = targets(net, anet, feats, batch, hop, dev)
            c = ctx_batch(ctx, vpaths, idx, h.size(2)).to(dev)
            cd, cp = conds(net, h, xm, attn, c)
            ld += float(net.fdp.fm_loss(cd, logw, xm, g))
            lp += float(net.fpp.fm_loss(cp, lf0, ym, g, extra=net.pp_extra(pred) * ym))
            sw0 = net.fdp.sample(cd, xm, g, temp=0.3)
            sl0 = net.sample_lf0(cp, pred, ym, g, temp=0.3)
            for b in range(h.size(0)):
                mx, mv = xm[b, 0] > 0, voiced[b, 0] > 0
                dc.append(float(torch.corrcoef(torch.stack([sw0[b, 0][mx], logw[b, 0][mx]]))[0, 1]))
                if mv.sum() > 2:
                    pc.append(float(torch.corrcoef(torch.stack([sl0[b, 0][mv], lf0[b, 0][mv]]))[0, 1]))
        for m in mods:
            m.train()
        k = len(vbatches)
        return {"val_dur_fm": ld / k, "val_f0_fm": lp / k, "dur_place": float(np.nanmean(dc)), "f0_place": float(np.nanmean(pc))}

    def save():
        path = run / f"ckpt_{step}.pt"; tmp = path.with_suffix(".tmp")
        torch.save({"g": net.state_dict(), "opt": opt.state_dict(), "step": step, "config": cfg,
                    "n_speakers": n_speakers, "warm_from": fc["init"], "pretrain": fc}, tmp)
        tmp.replace(path)
        for p in sorted(run.glob("ckpt_*.pt"), key=lambda p: int(p.stem.split("_")[1]))[:-fc["keep_ckpts"]]:
            if int(p.stem.split("_")[1]) % fc["keep_every"]:
                p.unlink()
        return path

    def evaluate():
        print(f"VAL step={step} " + " ".join(f"{k}={x:.4f}" for k, x in validate().items()), flush=True)

    if step == 0:
        evaluate()
    for m in mods:
        m.train()
    epoch, t0, acc = step // 10000, time.time(), [0.0, 0.0]
    while step < fc["total_steps"]:
        for bi in loader(epoch):
            lr = fc["lr"] * min(1.0, (step + 1) / fc["warmup_steps"])
            if fc.get("cosine"):
                lr *= 0.5 * (1 + math.cos(math.pi * min(1.0, step / fc["total_steps"])))
            for gp in opt.param_groups:
                gp["lr"] = lr
            l_d, l_p = losses(bi, paths)
            opt.zero_grad(set_to_none=True)
            (l_d + l_p).backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            step += 1
            acc[0] += float(l_d); acc[1] += float(l_p)
            if step % fc["log_every"] == 0:
                k = fc["log_every"]
                print(f"step={step} epoch={epoch} s_per_step={(time.time() - t0) / k:.3f} lr={lr:.2e} "
                      f"dur_fm={acc[0] / k:.4f} f0_fm={acc[1] / k:.4f} grad={float(gn):.3f} "
                      f"mem_gb={torch.cuda.max_memory_allocated() / 1e9:.1f}", flush=True)
                t0, acc = time.time(), [0.0, 0.0]
                if (run / "STOP").exists():
                    p = save(); (run / "STOP").unlink()
                    print(f"STOP file seen: saved {p.name} at step {step}, exiting", flush=True)
                    return
            if step % fc["ckpt_every"] == 0:
                save()
            if step % fc["eval_every"] == 0:
                evaluate()
            if step >= fc["total_steps"]:
                break
        epoch += 1
    if not (run / f"ckpt_{step}.pt").exists():
        save()
    print(f"done at step {step}", flush=True)


if __name__ == "__main__":
    main()
