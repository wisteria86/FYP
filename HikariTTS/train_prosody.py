"""Train only the sampling prosody predictors (fdp, fpp), everything else frozen.

No decoder, no discriminators: per batch it runs the frozen text and posterior encoders and the
flow to get the MAS alignment, then fits the two flow-matching predictors to the real durations
and the real (continuous) pitch. Fast, and it cannot change how the voice itself sounds.

  python train_prosody.py --config configs/hutao_fm.json --run runs/hutao_fm
Stop safely: create <run>/STOP.
"""
import argparse
import json
import math
import time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch.utils.data import DataLoader

from eval_samples import render
from train import build
from ttsnet import commons
from ttsnet.audio import Features
from ttsnet.data import TTSDataset, BucketSampler, collate
from ttsnet.mas import maximum_path
from ttsnet.prosody_fm import interp_lf0
from ttsnet.context import CTX_DIM, expand
from torch.utils.data import Dataset


class Indexed(Dataset):
    """Dataset items plus their index, so a batch can fetch its word-context vectors."""
    def __init__(self, ds):
        self.ds = ds
    def __len__(self):
        return len(self.ds)
    def __getitem__(self, i):
        return (*self.ds[i], i)


class make_collate:
    """collate() plus a [B, 256, Tx] word-context batch in the same (length-sorted) order.
    A class, not a closure, so DataLoader workers on Windows can pickle it."""
    def __init__(self, ds, ctx):
        self.paths = [it[0] for it in ds.items]
        self.ctx = ctx

    def __call__(self, items):
        out = collate([it[:-1] for it in items])
        if self.ctx is None:
            return out, None
        order = sorted(range(len(items)), key=lambda k: items[k][1].size(0), reverse=True)  # as collate
        c = torch.zeros(len(items), CTX_DIM, out[0].size(1))
        for r, k in enumerate(order):
            v, ix = self.ctx[self.paths[items[k][-1]]]
            e = expand(v.float().numpy(), ix.long().numpy())
            c[r, :, :e.size(1)] = e
        return out, c

ROOT = Path(__file__).parent


@torch.no_grad()
def targets(net, feats, batch, hop, dev, ret_attn=False):
    """Frozen model -> (h, x_mask, logw target, h_exp, y_mask, pp pred, continuous log F0, voiced, g)."""
    x, xl, wav, wl, sid, f0 = (b.to(dev) for b in batch)
    yl = wl // hop
    spec = feats.linear(wav)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        g = net._g(sid)
        h, m_p, logs_p, x_mask = net.enc_p(x, xl, g=g)
        _, m_q, _, y_mask = net.enc_q(spec, yl, g=g)
        z_p = net.flow(m_q, y_mask, g=g)
    h, m_p, logs_p, z_p, g = h.float(), m_p.float(), logs_p.float(), z_p.float(), g.float()
    x_mask, y_mask = x_mask.float(), y_mask.float()
    s = torch.exp(-2 * logs_p)
    neg = (torch.sum(-0.5 * math.log(2 * math.pi) - logs_p, [1], keepdim=True)
           + torch.matmul(-0.5 * (z_p ** 2).transpose(1, 2), s)
           + torch.matmul(z_p.transpose(1, 2), m_p * s)
           + torch.sum(-0.5 * (m_p ** 2) * s, [1], keepdim=True))
    attn = maximum_path(neg, (x_mask.unsqueeze(2) * y_mask.unsqueeze(-1)).squeeze(1))
    logw = torch.log(attn.sum(1, keepdim=True).clamp(min=1)) * x_mask  # [B,1,Tx]
    h_exp = torch.matmul(attn, h.transpose(1, 2)).transpose(1, 2)
    T = y_mask.size(2)
    f0 = f0[:, :T] * y_mask[:, 0]
    pred = net.pp(h_exp, y_mask, g=g).float()
    lf0 = interp_lf0(f0, yl)[:, None] * y_mask
    voiced = (f0 > 0).float()[:, None] * y_mask
    if ret_attn:
        return h, x_mask, logw, h_exp, y_mask, pred, lf0, voiced, g, attn
    return h, x_mask, logw, h_exp, y_mask, pred, lf0, voiced, g


def conds(net, h, xm, attn, ctx):
    """Inputs of the two sampling predictors: text hidden + word meaning (token / frame level)."""
    cd = net.ctx_cond(h, ctx, "dur", xm)
    cp = net.ctx_cond(h, ctx, "pitch", xm)
    return cd, torch.matmul(attn, cp.transpose(1, 2)).transpose(1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    fc = json.loads((ROOT / a.config).read_text(encoding="utf-8"))
    run = ROOT / a.run
    run.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    torch.backends.cudnn.benchmark = False

    ckpts = sorted(run.glob("ckpt_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    src = ckpts[-1] if ckpts else ROOT / fc["init"]
    ck = torch.load(src, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    cfg["model"].update(fm_dur=True, fm_pitch=True, ctx_dim=CTX_DIM if fc.get("ctx") else 0)
    cfg["train"]["sample_lines"] = fc.get("sample_lines", cfg["train"].get("sample_lines"))
    d = cfg["data"]
    if fc.get("train_filelist"):  # e.g. a data slice; val stays as it is
        d["train_filelist"] = str(ROOT / fc["train_filelist"])
    n_speakers = ck["n_speakers"]
    net, _, _ = build(cfg, n_speakers, dev)
    missing, unexpected = net.load_state_dict(ck["g"], strict=False)
    assert not unexpected and all(k.startswith(("fdp.", "fpp.", "ctx_")) for k in missing), (missing, unexpected)
    fresh_norm = "fdp.mu" not in ck["g"]
    net.eval().requires_grad_(False)
    train_mods = [net.fdp, net.fpp] + ([net.ctx_dur, net.ctx_pitch] if net.ctx_dim else [])
    for m in train_mods:
        m.requires_grad_(True)
    params = [p for m in train_mods for p in m.parameters()]
    print(f"{'resume' if ckpts else 'init'} from {src.name}: training {sum(p.numel() for p in params)/1e6:.2f}M "
          f"(fdp + fpp{' + word context' if net.ctx_dim else ''}), frozen {sum(p.numel() for p in net.parameters())/1e6 - sum(p.numel() for p in params)/1e6:.1f}M",
          flush=True)
    opt = torch.optim.AdamW(params, lr=fc["lr"], betas=(0.9, 0.99), weight_decay=fc.get("weight_decay", 0.01))
    step = 0
    if ckpts:
        opt.load_state_dict(ck["opt"]); step = ck["step"]

    feats = Features(d["sample_rate"], d["n_fft"], d["hop_length"], d["n_mels"], d["fmin"], d["fmax"]).to(dev)
    roots = (d["audio_root"], d["f0_root"])
    ds = TTSDataset(d["train_filelist"], d["hop_length"], d["sample_rate"], d["max_seconds"],
                    d["min_seconds"], f0_roots=roots)
    vds = TTSDataset(d["val_filelist"], d["hop_length"], d["sample_rate"], d["max_seconds"],
                     d["min_seconds"], f0_roots=roots)
    ctx = torch.load(ROOT / fc["ctx"], weights_only=False) if fc.get("ctx") else None
    vbatches = list(DataLoader(Indexed(vds), batch_size=8, shuffle=False, collate_fn=make_collate(vds, ctx)))
    hop = d["hop_length"]

    def loader(epoch):
        smp = BucketSampler(ds.lengths, fc["max_frames_per_batch"], fc["max_batch"], seed=int(time.time()))
        smp.epoch = epoch
        return DataLoader(Indexed(ds), batch_sampler=smp, collate_fn=make_collate(ds, ctx), num_workers=2,
                          persistent_workers=False)

    def losses(bc):
        batch, c = bc
        h, xm, logw, h_exp, ym, pred, lf0, voiced, g, attn = targets(net, feats, batch, hop, dev, ret_attn=True)
        cd, cp = conds(net, h, xm, attn, c.to(dev) if c is not None else None)
        l_d = net.fdp.fm_loss(cd, logw, xm, g)
        l_p = net.fpp.fm_loss(cp, lf0, ym, g, extra=net.pp_extra(pred) * ym)
        return l_d, l_p

    if not ckpts and fresh_norm:  # normalisation from data: mean / std of the targets
        lw, lf = [], []
        for i, (batch, _) in enumerate(loader(0)):
            h, xm, logw, h_exp, ym, pred, lf0, voiced, g = targets(net, feats, batch, hop, dev)
            lw.append(logw[xm > 0].cpu()); lf.append(lf0[voiced > 0].cpu())
            if i == 40:
                break
        lw, lf = torch.cat(lw), torch.cat(lf)
        net.fdp.mu.fill_(lw.mean()); net.fdp.sd.fill_(lw.std())
        net.fpp.mu.fill_(lf.mean()); net.fpp.sd.fill_(lf.std())
        print(f"norm: log-dur mean {lw.mean():.3f} sd {lw.std():.3f} | log-F0 mean {lf.mean():.3f} "
              f"({math.exp(lf.mean()):.0f} Hz) sd {lf.std():.3f}", flush=True)

    @torch.no_grad()
    def validate():
        """FM losses (fixed seed), plus how much the *sampled* prosody varies vs the real one."""
        for m in train_mods:
            m.eval()
        torch.manual_seed(0)
        ld = lp = 0.0; dsd_s = dsd_r = psd_s = psd_r = 0.0; n = 0; pc, dc = [], []
        for batch, c in vbatches:
            h, xm, logw, h_exp, ym, pred, lf0, voiced, g, attn = targets(net, feats, batch, hop, dev, ret_attn=True)
            cd, cp = conds(net, h, xm, attn, c.to(dev) if c is not None else None)
            ld += float(net.fdp.fm_loss(cd, logw, xm, g)); lp += float(net.fpp.fm_loss(cp, lf0, ym, g, extra=net.pp_extra(pred) * ym))
            sw = net.fdp.sample(cd, xm, g, temp=fc["temp"])
            sl = net.sample_lf0(cp, pred, ym, g, temp=fc["temp"])
            # placement: does the low-noise draw put emphasis where the teacher does?
            sw0 = net.fdp.sample(cd, xm, g, temp=0.3)
            sl0 = net.sample_lf0(cp, pred, ym, g, temp=0.3)
            for b in range(h.size(0)):
                mx, mv = xm[b, 0] > 0, voiced[b, 0] > 0
                dsd_s += float(sw[b, 0][mx].std()); dsd_r += float(logw[b, 0][mx].std())
                dc.append(float(torch.corrcoef(torch.stack([sw0[b, 0][mx], logw[b, 0][mx]]))[0, 1]))
                if mv.sum() > 2:
                    psd_s += float(sl[b, 0][mv].std()); psd_r += float(lf0[b, 0][mv].std())
                    pc.append(float(torch.corrcoef(torch.stack([sl0[b, 0][mv], lf0[b, 0][mv]]))[0, 1]))
                n += 1
        for m in train_mods:
            m.train()
        k = len(vbatches)
        return {"val_dur_fm": ld / k, "val_f0_fm": lp / k,
                "dur_var_ratio": dsd_s / max(dsd_r, 1e-6), "f0_var_ratio": psd_s / max(psd_r, 1e-6),
                "dur_place": float(np.nanmean(dc)), "f0_place": float(np.nanmean(pc))}

    def save():
        path = run / f"ckpt_{step}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save({"g": net.state_dict(), "opt": opt.state_dict(), "step": step, "config": cfg,
                    "n_speakers": n_speakers, "warm_from": str(fc["init"])}, tmp)
        tmp.replace(path)
        old = sorted(run.glob("ckpt_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
        for p in old[:-fc["keep_ckpts"]]:
            if int(p.stem.split("_")[1]) % fc["keep_every"]:
                p.unlink()
        return path

    def evaluate():
        v = validate()
        print(f"VAL step={step} " + " ".join(f"{k}={x:.4f}" for k, x in v.items()), flush=True)
        lines = [l.strip() for l in (ROOT / cfg["train"]["sample_lines"]).read_text(encoding="utf-8").splitlines() if l.strip()]
        render(net, cfg, run / "samples" / f"{step:07d}", dev, speakers=fc["sample_speakers"], sentences=lines)
        net.eval()
        for m in train_mods:
            m.train()

    if step == 0:
        evaluate()
    for m in train_mods:
        m.train()
    epoch, t0, acc = 0, time.time(), {"dur_fm": 0.0, "f0_fm": 0.0}
    while step < fc["total_steps"]:
        for batch in loader(epoch):
            lr = fc["lr"] * min(1.0, (step + 1) / fc["warmup_steps"])
            for gp in opt.param_groups:
                gp["lr"] = lr
            l_d, l_p = losses(batch)
            opt.zero_grad(set_to_none=True)
            (l_d + l_p).backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            step += 1
            acc["dur_fm"] += float(l_d); acc["f0_fm"] += float(l_p)
            if step % fc["log_every"] == 0:
                k = fc["log_every"]
                print(f"step={step} epoch={epoch} s_per_step={(time.time() - t0) / k:.3f} lr={lr:.2e} "
                      f"dur_fm={acc['dur_fm'] / k:.4f} f0_fm={acc['f0_fm'] / k:.4f} grad={float(gn):.3f} "
                      f"mem_gb={torch.cuda.max_memory_allocated() / 1e9:.1f}", flush=True)
                t0, acc = time.time(), {"dur_fm": 0.0, "f0_fm": 0.0}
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
