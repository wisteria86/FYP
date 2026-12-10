"""Train only the joint timing + pitch generator (fjp + its word-context projection), all else frozen.

Per batch the frozen encoders, flow and MAS give each sound's real length; the real continuous
pitch is read at K points across each sound. fjp learns one flow-matching draw of both together.

  python train_joint.py --config configs/hutao_joint.json --run runs/hutao_joint
Stop safely: create <run>/STOP.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from train import build
from train_prosody import Indexed, make_collate, targets
from ttsnet.context import CTX_DIM
from ttsnet.data import TTSDataset, BucketSampler
from ttsnet.audio import Features
from ttsnet.text import phonemize, to_ids, intersperse

ROOT = Path(__file__).resolve().parent
J = dict(dur_temp=1.0, fm_steps=32, dur_max=45, ac_temp=0.3)  # the chosen setting (one temperature for both now)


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
    cfg["model"].update(fm_joint=True)
    d = cfg["data"]
    n_speakers = ck["n_speakers"]
    net, _, _ = build(cfg, n_speakers, dev)
    missing, unexpected = net.load_state_dict(ck["g"], strict=False)
    assert not unexpected and all(k.startswith(("fjp.", "ctx_joint.")) for k in missing), (missing, unexpected)
    if not ckpts:  # word-context projection starts as the duration one (already trained)
        net.ctx_joint.load_state_dict(net.ctx_dur.state_dict())
    net.eval().requires_grad_(False)
    mods = [net.fjp, net.ctx_joint]
    for m in mods:
        m.requires_grad_(True)
    params = [p for m in mods for p in m.parameters()]
    print(f"{'resume' if ckpts else 'init'} from {src.name}: training {sum(p.numel() for p in params)/1e6:.2f}M "
          f"(joint timing+pitch + word context), frozen {sum(p.numel() for p in net.parameters())/1e6 - sum(p.numel() for p in params)/1e6:.1f}M",
          flush=True)
    opt = torch.optim.AdamW(params, lr=fc["lr"], betas=(0.9, 0.99), weight_decay=fc.get("weight_decay", 0.01))
    step = 0
    if ckpts:
        opt.load_state_dict(ck["opt"]); step = ck["step"]

    hop = d["hop_length"]
    feats = Features(d["sample_rate"], d["n_fft"], hop, d["n_mels"], d["fmin"], d["fmax"]).to(dev)
    roots = (d["audio_root"], d["f0_root"])
    ds = TTSDataset(d["train_filelist"], hop, d["sample_rate"], d["max_seconds"], d["min_seconds"], f0_roots=roots)
    vds = TTSDataset(d["val_filelist"], hop, d["sample_rate"], d["max_seconds"], d["min_seconds"], f0_roots=roots)
    ctx = torch.load(ROOT / fc["ctx"], weights_only=False)
    vbatches = list(DataLoader(Indexed(vds), batch_size=8, shuffle=False, collate_fn=make_collate(vds, ctx)))

    def loader(epoch):
        smp = BucketSampler(ds.lengths, fc["max_frames_per_batch"], fc["max_batch"], seed=int(time.time()))
        smp.epoch = epoch
        return DataLoader(Indexed(ds), batch_sampler=smp, collate_fn=make_collate(ds, ctx), num_workers=2,
                          persistent_workers=False)

    def prep(bc):
        batch, c = bc
        h, xm, logw, h_exp, ym, pred, lf0, voiced, g = targets(net, feats, batch, hop, dev)
        tgt = net.fjp.target(logw, lf0, xm)
        cond = net.ctx_cond(h, c.to(dev), "joint", xm)
        return cond, tgt, xm, g

    if not ckpts:  # per-channel normalisation from data
        with torch.no_grad():
            rows = []
            for i, bc in enumerate(loader(0)):
                _, tgt, xm, _ = prep(bc)
                keep = (xm[:, 0] > 0) & (tgt[:, 1:].min(1).values > 0)  # tokens of utterances that have pitch
                rows.append(tgt.transpose(1, 2)[keep].cpu())
                if i == 40:
                    break
            r = torch.cat(rows)
            net.fjp.mu.copy_(r.mean(0)[:, None]); net.fjp.sd.copy_(r.std(0)[:, None])
        print("norm mean " + " ".join(f"{x:.2f}" for x in r.mean(0)) + " | sd " + " ".join(f"{x:.2f}" for x in r.std(0)), flush=True)

    @torch.no_grad()
    def validate():
        for m in mods:
            m.eval()
        torch.manual_seed(0)
        lf = 0.0; dc, pc = [], []; ds_s = ds_r = ps_s = ps_r = 0.0
        for bc in vbatches:
            cond, tgt, xm, g = prep(bc)
            lf += float(net.fjp.fm_loss(cond, tgt, xm, g))
            s1 = net.fjp.sample(cond, xm, g, temp=1.0, steps=32)
            s0 = net.fjp.sample(cond, xm, g, temp=0.3, steps=32)
            for b in range(cond.size(0)):
                mx = xm[b, 0] > 0
                if tgt[b, 1:, mx].min() <= 0:
                    continue
                dc.append(float(torch.corrcoef(torch.stack([s0[b, 0, mx], tgt[b, 0, mx]]))[0, 1]))
                pc.append(float(torch.corrcoef(torch.stack([s0[b, 1:, mx].flatten(), tgt[b, 1:, mx].flatten()]))[0, 1]))
                ds_s += float(s1[b, 0, mx].std()); ds_r += float(tgt[b, 0, mx].std())
                ps_s += float(s1[b, 1:, mx].std()); ps_r += float(tgt[b, 1:, mx].std())
        for m in mods:
            m.train()
        return {"val_fm": lf / len(vbatches), "dur_place": float(np.nanmean(dc)), "f0_place": float(np.nanmean(pc)),
                "dur_var_ratio": ds_s / max(ds_r, 1e-6), "f0_var_ratio": ps_s / max(ps_r, 1e-6)}

    wc = None

    @torch.no_grad()
    def render(out_dir):
        nonlocal wc
        from ttsnet.context import WordContext
        if wc is None:
            wc = WordContext(dev)
        out_dir.mkdir(parents=True, exist_ok=True)
        lines = [l.strip() for l in (ROOT / fc["sample_lines"]).read_text(encoding="utf-8").splitlines() if l.strip()]
        phs = phonemize(lines)
        for ti, (ph, c) in enumerate(zip(phs, wc.features(lines, phs))):
            ids = intersperse(to_ids(ph))
            x = torch.LongTensor([ids]).to(dev); xl = torch.LongTensor([len(ids)]).to(dev)
            torch.manual_seed(1234 + ti)
            o = net.infer(x, xl, sid=torch.LongTensor([592]).to(dev), max_len=3000, ctx=c[None].to(dev), **J)
            sf.write(out_dir / f"spk0592_s{ti}.wav", o[0, 0].float().cpu().numpy(), d["sample_rate"])
        for m in mods:
            m.train()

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
        if step:
            render(run / "samples" / f"{step:07d}")

    if step == 0:
        evaluate()
    for m in mods:
        m.train()
    epoch, t0, acc = 0, time.time(), 0.0
    while step < fc["total_steps"]:
        for bc in loader(epoch):
            lr = fc["lr"] * min(1.0, (step + 1) / fc["warmup_steps"])
            for gp in opt.param_groups:
                gp["lr"] = lr
            cond, tgt, xm, g = prep(bc)
            loss = net.fjp.fm_loss(cond, tgt, xm, g)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            step += 1
            acc += float(loss)
            if step % fc["log_every"] == 0:
                k = fc["log_every"]
                print(f"step={step} epoch={epoch} s_per_step={(time.time() - t0) / k:.3f} lr={lr:.2e} "
                      f"fm={acc / k:.4f} grad={float(gn):.3f} mem_gb={torch.cuda.max_memory_allocated() / 1e9:.1f}", flush=True)
                t0, acc = time.time(), 0.0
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
