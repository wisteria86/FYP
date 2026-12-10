"""Train only the frame-level flow-matching feature generator (fma), everything else frozen.

Per batch: frozen text / posterior encoders, flow and MAS give the real timing; with the real
pitch, the pitch-conditioned prior mean through the inverse flow is the blurred estimate z_hat.
fma learns the residual from z_hat to the real recording's posterior latent (the decoder input).

  python train_acoustic.py --config configs/hutao_fma.json --run runs/hutao_fma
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
from ttsnet import commons
from ttsnet.audio import Features
from ttsnet.data import TTSDataset, BucketSampler, collate
from ttsnet.mas import maximum_path
from ttsnet.text import phonemize, to_ids, intersperse

ROOT = Path(__file__).resolve().parent
J = dict(dur_temp=1.0, f0_temp=1.0, fm_steps=32, dur_max=45)  # the prosody setting the user chose


@torch.no_grad()
def frozen(net, feats, batch, hop, dev):
    """-> z_real (posterior mean), z_hat (prior mean + pitch offset through inverse flow), h_exp, f0, y_mask, g."""
    x, xl, wav, wl, sid, f0 = (b.to(dev) for b in batch)
    yl = wl // hop
    spec = feats.linear(wav)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        g = net._g(sid)
        h, m_p, logs_p, x_mask = net.enc_p(x, xl, g=g)
        _, m_q, _, y_mask = net.enc_q(spec, yl, g=g)
        z_p = net.flow(m_q, y_mask, g=g)
    h, m_p, logs_p, z_p, m_q, g = (t.float() for t in (h, m_p, logs_p, z_p, m_q, g))
    x_mask, y_mask = x_mask.float(), y_mask.float()
    s = torch.exp(-2 * logs_p)
    neg = (torch.sum(-0.5 * math.log(2 * math.pi) - logs_p, [1], keepdim=True)
           + torch.matmul(-0.5 * (z_p ** 2).transpose(1, 2), s)
           + torch.matmul(z_p.transpose(1, 2), m_p * s)
           + torch.sum(-0.5 * (m_p ** 2) * s, [1], keepdim=True))
    attn = maximum_path(neg, (x_mask.unsqueeze(2) * y_mask.unsqueeze(-1)).squeeze(1))
    ex = lambda t: torch.matmul(attn, t.transpose(1, 2)).transpose(1, 2)
    m_e, h_e = ex(m_p), ex(h)
    f0 = f0[:, :y_mask.size(2)] * y_mask[:, 0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        dm, _ = net.fpn(h_e, f0, y_mask, g=g)
        z_hat = net.flow((m_e + dm.float()) * y_mask, y_mask, g=g, reverse=True)
    return m_q * y_mask, z_hat.float() * y_mask, h_e, f0, y_mask, g, wav, yl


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
    cfg["model"].update(fm_acoustic=True, fma_ch=fc.get("fma_ch", 320))
    d = cfg["data"]
    n_speakers = ck["n_speakers"]
    net, _, _ = build(cfg, n_speakers, dev)
    missing, unexpected = net.load_state_dict(ck["g"], strict=False)
    assert not unexpected and all(k.startswith("fma.") for k in missing), (missing, unexpected)
    net.eval().requires_grad_(False)
    net.fma.requires_grad_(True)
    params = list(net.fma.parameters())
    print(f"{'resume' if ckpts else 'init'} from {src.name}: training {sum(p.numel() for p in params)/1e6:.2f}M (fma), "
          f"frozen {sum(p.numel() for p in net.parameters())/1e6 - sum(p.numel() for p in params)/1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(params, lr=fc["lr"], betas=(0.9, 0.99), weight_decay=fc.get("weight_decay", 0.01))
    step = 0
    if ckpts:
        opt.load_state_dict(ck["opt"]); step = ck["step"]

    hop = d["hop_length"]
    feats = Features(d["sample_rate"], d["n_fft"], hop, d["n_mels"], d["fmin"], d["fmax"]).to(dev)
    roots = (d["audio_root"], d["f0_root"])
    ds = TTSDataset(d["train_filelist"], hop, d["sample_rate"], d["max_seconds"], d["min_seconds"], f0_roots=roots)
    vds = TTSDataset(d["val_filelist"], hop, d["sample_rate"], d["max_seconds"], d["min_seconds"], f0_roots=roots)
    vbatches = list(DataLoader(vds, batch_size=8, shuffle=False, collate_fn=collate))

    def loader(epoch):
        smp = BucketSampler(ds.lengths, fc["max_frames_per_batch"], fc["max_batch"], seed=int(time.time()))
        smp.epoch = epoch
        return DataLoader(ds, batch_sampler=smp, collate_fn=collate, num_workers=2, persistent_workers=False)

    if not ckpts:  # residual scale from data
        r = []
        for i, batch in enumerate(loader(0)):
            z, zh, *_ , ym, g, _, _ = frozen(net, feats, batch, hop, dev)
            r.append(((z - zh)[ym.expand_as(z) > 0]).cpu())
            if i == 30:
                break
        r = torch.cat(r)
        net.fma.sd.fill_(r.std())
        print(f"residual (real latent - blurred estimate): sd {r.std():.3f}", flush=True)

    @torch.no_grad()
    def validate():
        net.fma.eval()
        torch.manual_seed(0)
        lf = 0.0; mel = {"blurred z_hat": [0.0, 0.0], "fma": [0.0, 0.0], "posterior": [0.0, 0.0]}
        for batch in vbatches:
            z, zh, he, f0, ym, g, wav, yl = frozen(net, feats, batch, hop, dev)
            lf += float(net.fma.fm_loss(z, zh, he, f0, ym, g))
            zf = net.fma.sample(zh, he, f0, ym, g, temp=fc["temp"], steps=fc["steps"])
            src = net.src(f0)
            m_real = feats.log_mel(wav)
            for k, zz in (("blurred z_hat", zh), ("fma", zf), ("posterior", z)):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = net.dec(zz * ym, g=g, src=src).float()
                mh = feats.log_mel(y.squeeze(1))
                t = min(m_real.size(-1), mh.size(-1))
                mask = commons.sequence_mask(yl, t).unsqueeze(1).float()
                mel[k][0] += float((torch.abs(m_real[..., :t] - mh[..., :t]) * mask).sum()); mel[k][1] += float(mask.sum()) * mh.size(1)
        net.fma.train()
        out = {"val_fm": lf / len(vbatches)}
        out.update({f"val_mel[{k}]": 45 * a / b for k, (a, b) in mel.items()})
        return out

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
        cs = wc.features(lines, phs)
        net.eval()
        for ti, (ph, c) in enumerate(zip(phs, cs)):
            ids = intersperse(to_ids(ph))
            x = torch.LongTensor([ids]).to(dev); xl = torch.LongTensor([len(ids)]).to(dev)
            torch.manual_seed(1234 + ti)
            o = net.infer(x, xl, sid=torch.LongTensor([592]).to(dev), max_len=3000, ctx=c[None].to(dev),
                          ac_temp=fc["temp"], ac_steps=fc["steps"], **J)
            sf.write(out_dir / f"spk0592_s{ti}.wav", o[0, 0].float().cpu().numpy(), d["sample_rate"])
        net.fma.train()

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
        render(run / "samples" / f"{step:07d}")

    if step == 0:
        evaluate()
    net.fma.train()
    epoch, t0, acc = 0, time.time(), 0.0
    while step < fc["total_steps"]:
        for batch in loader(epoch):
            lr = fc["lr"] * min(1.0, (step + 1) / fc["warmup_steps"])
            for gp in opt.param_groups:
                gp["lr"] = lr
            z, zh, he, f0, ym, g, _, _ = frozen(net, feats, batch, hop, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = net.fma.fm_loss(z, zh, he, f0, ym, g)
            opt.zero_grad(set_to_none=True)
            loss.float().backward()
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
