#!/usr/bin/env python3
"""Train ttsnet (VITS2 + ConvNeXt/iSTFT decoder).

    python train.py --config configs/base_libritts.json --run runs/base_libritts
    python train.py ... --bench 30          # time 30 steps on random data, then exit
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from ttsnet import commons, losses                       # noqa: E402
from ttsnet.audio import Features                        # noqa: E402
from ttsnet.data import TTSDataset, BucketSampler, collate  # noqa: E402
from ttsnet.models import SynthesizerTrn, MultiDiscriminator, DurationDiscriminator  # noqa: E402
from ttsnet.text import SYMBOLS                          # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = os.environ.get("TTS_CUDNN_BENCH", "1") == "1"


def build(cfg, n_speakers, device):
    d, m = cfg["data"], cfg["model"]
    net_g = SynthesizerTrn(len(SYMBOLS), d["n_fft"] // 2 + 1, n_speakers=n_speakers,
                           n_fft=d["n_fft"], hop_length=d["hop_length"],
                           sample_rate=d["sample_rate"], **m).to(device)
    net_d = MultiDiscriminator().to(device)
    net_dur = DurationDiscriminator(m["hidden_channels"], m["hidden_channels"], 3, 0.1,
                                    m["gin_channels"] if n_speakers > 1 else 0).to(device)
    return net_g, net_d, net_dur


def count(m):
    return sum(p.numel() for p in m.parameters()) / 1e6


def random_batch(cfg, device, batch=16, text_len=120, seconds=6.0):
    d = cfg["data"]
    n = int(seconds * d["sample_rate"]) // d["hop_length"] * d["hop_length"]
    x = torch.randint(1, len(SYMBOLS), (batch, text_len), device=device)
    x_len = torch.full((batch,), text_len, device=device, dtype=torch.long)
    w = torch.randn(batch, n, device=device) * 0.1
    w_len = torch.full((batch,), n, device=device, dtype=torch.long)
    sid = torch.zeros(batch, dtype=torch.long, device=device)
    return x, x_len, w, w_len, sid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base_libritts.json")
    ap.add_argument("--run", default="runs/base_libritts")
    ap.add_argument("--bench", type=int, default=0, help="time N steps on random data and exit")
    ap.add_argument("--bench-batch", type=int, default=16)
    ap.add_argument("--bench-seconds", type=float, default=6.0)
    a = ap.parse_args()

    cfg = json.loads((ROOT / a.config).read_text(encoding="utf-8"))
    d, t = cfg["data"], cfg["train"]
    device = torch.device("cuda")
    if t.get("vram_fraction"):
        # Hard cap on PyTorch's cache: past it the allocator frees cached blocks
        # instead of growing, so Windows never pages training memory into
        # shared system RAM (which made steps ~50% slower).
        torch.cuda.set_per_process_memory_fraction(t["vram_fraction"])
    run = ROOT / a.run
    run.mkdir(parents=True, exist_ok=True)

    if a.bench:
        n_speakers = 1200
    else:
        speakers = json.loads(Path(d["speakers"]).read_text(encoding="utf-8"))
        n_speakers = len(speakers)

    net_g, net_d, net_dur = build(cfg, n_speakers, device)
    if t.get("compile"):
        # Decoder and discriminators only ever see fixed-size segments, so they
        # compile once. Module.compile() is in-place: state_dict keys unchanged.
        from ttsnet.models import DiscriminatorP, DiscriminatorR
        net_g.dec.backbone = torch.compile(net_g.dec.backbone)
        for disc in net_d.discs:
            if isinstance(disc, DiscriminatorP):
                disc.compile()
            elif isinstance(disc, DiscriminatorR):
                disc.net = torch.compile(disc.net)
        print("torch.compile: decoder backbone + discriminator conv stacks", flush=True)
    feats = Features(d["sample_rate"], d["n_fft"], d["hop_length"], d["n_mels"],
                     d["fmin"], d["fmax"]).to(device)
    inference_params = (count(net_g.enc_p) + count(net_g.dp) + count(net_g.flow) + count(net_g.dec))
    print(f"params: G {count(net_g):.1f}M (ships at inference: {inference_params:.1f}M; "
          f"text enc {count(net_g.enc_p):.1f}M, dp {count(net_g.dp):.1f}M, "
          f"flow {count(net_g.flow):.1f}M, decoder {count(net_g.dec):.1f}M) | "
          f"D {count(net_d):.1f}M | durD {count(net_dur):.1f}M", flush=True)

    # fused=True: one kernel for the whole update instead of per-parameter
    # launches (profiled: optimizer 90 ms -> 6 ms per step).
    opt = lambda p: torch.optim.AdamW(p, t["lr"], betas=t["betas"], eps=t["eps"], fused=True)
    g_params = list(net_g.parameters())
    if t.get("train_only"):
        # Fine-tune stage A: train only parameters whose name contains one of these strings.
        g_params = []
        for n, p in net_g.named_parameters():
            p.requires_grad_(any(s in n for s in t["train_only"]))
            if p.requires_grad:
                g_params.append(p)
        print(f"train_only {t['train_only']}: {sum(p.numel() for p in g_params)/1e6:.2f}M "
              f"of {count(net_g):.1f}M G params train", flush=True)
    optim_g, optim_d, optim_dur = opt(g_params), opt(net_d.parameters()), opt(net_dur.parameters())
    net_slm = optim_slm = None
    if t.get("slm"):
        # Frozen WavLM-base discriminator (PLAN.md): its conv head trains, WavLM never does.
        from ttsnet.slm import WavLMDiscriminator
        net_slm = WavLMDiscriminator(d["sample_rate"]).to(device)
        optim_slm = opt(net_slm.trainable())
        print(f"WavLM discriminator: head {sum(p.numel() for p in net_slm.trainable())/1e6:.2f}M "
              f"trainable, WavLM frozen", flush=True)

    step, epoch = 0, 0
    ckpts = sorted(run.glob("ckpt_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    # Newest first; if a checkpoint is unreadable (e.g. a power cut before Windows
    # flushed it to disk), fall back to the next older one instead of crashing.
    for cp in ([] if a.bench else reversed(ckpts)):
        try:
            ck = torch.load(cp, map_location=device)
            net_g.load_state_dict(ck["g"]); net_d.load_state_dict(ck["d"]); net_dur.load_state_dict(ck["dur"])
            optim_g.load_state_dict(ck["og"]); optim_d.load_state_dict(ck["od"]); optim_dur.load_state_dict(ck["odur"])
            if net_slm is not None and "slm" in ck:
                net_slm.load_state_dict(ck["slm"], strict=False); optim_slm.load_state_dict(ck["oslm"])
        except Exception as e:  # noqa: BLE001
            print(f"checkpoint {cp.name} unreadable ({type(e).__name__}: {e}); trying an older one",
                  flush=True)
            cp.rename(cp.with_suffix(".bad"))
            continue
        step, epoch = ck["step"], ck["epoch"]
        net_g.mas_noise_scale = ck.get("mas_noise", net_g.mas_noise_scale)
        warm_from = ck.get("warm_from")
        print(f"resumed from {cp.name} (step {step})", flush=True)
        del ck
        break
    else:
        warm_from = None
        if t.get("init") and not a.bench:
            # Warm start from another run (e.g. adding pitch to the base model):
            # load matching weights, keep new modules at their init, fresh G optimizer
            # (its state no longer lines up with the parameter list), and ramp G's
            # lr back up so the fresh Adam state cannot jolt the pretrained weights.
            ck = torch.load(ROOT / t["init"], map_location=device)
            res = net_g.load_state_dict(ck["g"], strict=False)
            net_d.load_state_dict(ck["d"]); net_dur.load_state_dict(ck["dur"])
            optim_d.load_state_dict(ck["od"]); optim_dur.load_state_dict(ck["odur"])
            step, epoch = ck["step"], ck["epoch"]
            net_g.mas_noise_scale = ck.get("mas_noise", net_g.mas_noise_scale)
            warm_from = step
            for pg in optim_g.param_groups:  # fresh optimizer: give the scheduler what a resume expects
                pg["initial_lr"] = t["lr"]
                pg["lr"] = t["lr"] * t["lr_decay"] ** epoch
            print(f"warm start from {t['init']} (step {step}); new: {res.missing_keys}; "
                  f"dropped: {res.unexpected_keys}", flush=True)
            del ck
            if t.get("init_g"):  # generator from another checkpoint (e.g. the full fma model), D/opt from init
                ckg = torch.load(ROOT / t["init_g"], map_location=device, weights_only=False)
                net_g.load_state_dict(ckg["g"])
                print(f"generator weights from {t['init_g']}", flush=True)
                del ckg
    warmup = t.get("warmup_steps", 0)

    sched = [torch.optim.lr_scheduler.ExponentialLR(o, t["lr_decay"], last_epoch=epoch - 1)
             for o in (optim_g, optim_d, optim_dur)]

    if a.bench:
        fixed = random_batch(cfg, device, a.bench_batch, seconds=a.bench_seconds)
        loader = None
    else:
        f0_roots = (d["audio_root"], d["f0_root"]) if cfg["model"].get("use_f0") else None
        ds = TTSDataset(d["train_filelist"], d["hop_length"], d["sample_rate"],
                        d["max_seconds"], d["min_seconds"], f0_roots=f0_roots)
        sampler = BucketSampler(ds.lengths, t["max_frames_per_batch"], t["max_batch"])
        sampler.epoch = epoch
        # Fresh shuffle on every (re)start: with a fixed seed, each restart replayed
        # the same batch order from the top, so later batches were never reached.
        sampler.seed = step
        loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate,
                            num_workers=t["num_workers"], pin_memory=True,
                            persistent_workers=True, prefetch_factor=2)
        hours = sum(n for *_, n in ds.items) / d["sample_rate"] / 3600
        print(f"data: {len(ds)} utterances, {hours:.1f} h, {n_speakers} speakers, "
              f"{len(sampler)} batches/epoch", flush=True)
        validator = None
        if d.get("val_seen_filelist") and Path(d["val_seen_filelist"]).exists():
            from ttsnet.validate import Validator
            validator = Validator(d["val_seen_filelist"], cfg, device)
            print(f"validation: {validator.n} held-out clips from training speakers", flush=True)

    hop, seg = d["hop_length"], cfg["model"]["segment_size"]
    log_f = open(run / "log.jsonl", "a", encoding="utf-8")
    net_g.train(); net_d.train(); net_dur.train()
    t_last, timings = time.time(), []
    oom_skips = 0

    def batches():
        nonlocal epoch
        if loader is None:
            while True:
                yield fixed
        while True:
            for b in loader:
                yield b
            epoch += 1
            for s in sched:
                s.step()

    # dec_fast: the decoder-only stage skips the frozen text side entirely
    fast = bool(t.get("dec_fast")) or bool(t.get("dec_gta"))
    assert not fast or t.get("train_only") == ["dec."], "dec_fast / dec_gta need train_only ['dec.']"
    zero = torch.zeros((), device=device)
    for batch in batches():
        # Step-based decay (lr_halve_every): the per-epoch ExponentialLR barely moves on a large set
        # (one epoch = ~16.5k steps), and a resumed optimizer keeps its saved lr. Halve every N steps
        # from lr_halve_from, floored at lr_min; applied to all three optimizers.
        if t.get("lr_halve_every"):
            lr_now = max(t.get("lr_min", 0.0),
                         t["lr"] * 0.5 ** (max(0, step - t["lr_halve_from"]) / t["lr_halve_every"]))
            for o in (optim_g, optim_d, optim_dur, optim_slm):
                for pg in (o.param_groups if o is not None else ()):
                    pg["lr"] = lr_now
        try:
            x, x_len, wav, w_len, sid, *f0 = (b.to(device, non_blocking=True) for b in batch)
            f0 = f0[0] if f0 else None
            with torch.no_grad():
                spec = feats.linear(wav)
                y_len = w_len // hop

            with torch.autocast("cuda", dtype=torch.bfloat16):
                if t.get("dec_gta"):  # decoder on generated (prior-path) latents, real timing + pitch
                    y_hat, ids_slice = net_g.gta_forward(x, x_len, spec, y_len, sid, f0=f0, ac_steps=t.get("gta_ac_steps", 8))
                    pitch = None
                elif fast:
                    y_hat, ids_slice = net_g.dec_forward(spec, y_len, sid, f0=f0)
                    pitch = None
                else:
                    (y_hat, l_length, attn, ids_slice, x_mask, z_mask,
                     (z, z_p, m_p, logs_p, m_q, logs_q), (hidden_x, logw, logw_), g, pitch) = \
                        net_g(x, x_len, spec, y_len, sid, f0=f0)
            y = commons.slice_segments(wav.unsqueeze(1), ids_slice * hop, seg * hop)
            y_hat = y_hat.float()

            # ---- discriminators
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y_d_r, y_d_g, _, _ = net_d(y, y_hat.detach())
                loss_disc = losses.discriminator_loss(y_d_r, y_d_g)
            optim_d.zero_grad(set_to_none=True)
            loss_disc.backward()
            log_now = (step + 1) % t["log_every"] == 0
            # Grad norms cost a GPU sync; compute them only when logging.
            grad_d = (torch.nn.utils.clip_grad_norm_(net_d.parameters(), float("inf")).item()
                      if log_now else 0.0)
            optim_d.step()

            if fast:
                loss_dur_disc = zero
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    dur_r, dur_g = net_dur(hidden_x.detach(), x_mask, logw_.detach(), logw.detach(),
                                           g.detach() if g is not None else None)
                    loss_dur_disc = sum(torch.mean((1 - r.float()) ** 2) + torch.mean(gg.float() ** 2)
                                        for r, gg in [(dur_r, dur_g)])
                optim_dur.zero_grad(set_to_none=True)
                loss_dur_disc.backward()
                optim_dur.step()

            if net_slm is not None:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss_slm_disc = net_slm.d_loss(y, y_hat.detach())
                optim_slm.zero_grad(set_to_none=True)
                loss_slm_disc.backward()
                optim_slm.step()

            # ---- generator
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, y_d_g, fmap_r, fmap_g = net_d(y, y_hat)
                if not fast:
                    _, dur_g = net_dur(hidden_x, x_mask, logw_, logw, g)
            mel = feats.log_mel(y.squeeze(1))
            mel_hat = feats.log_mel(y_hat.squeeze(1))
            loss_mel = F.l1_loss(mel_hat, mel) * t["c_mel"]
            if fast:  # frozen text side: its losses carry no gradient to the decoder
                loss_kl = loss_dur = loss_dur_gen = zero
            else:
                loss_kl = losses.kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * t["c_kl"]
                loss_dur = torch.sum(l_length.float())
                loss_dur_gen = torch.mean((1 - dur_g.float()) ** 2)
            loss_fm = losses.feature_loss(fmap_r, fmap_g)
            loss_gen = losses.generator_loss(y_d_g)
            loss_g = loss_gen + loss_fm + loss_mel + loss_dur + loss_kl + loss_dur_gen
            if net_slm is not None:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss_slm_gen, loss_slm_fm = net_slm.g_loss(y, y_hat)
                loss_g = loss_g + t.get("c_slm_gen", 1.0) * loss_slm_gen + t.get("c_slm_fm", 1.0) * loss_slm_fm
            if pitch is not None:
                loss_f0, loss_uv = pitch
                loss_g = loss_g + t.get("c_f0", 1.0) * loss_f0 + loss_uv
            optim_g.zero_grad(set_to_none=True)
            loss_g.backward()
            grad_g = (torch.nn.utils.clip_grad_norm_(net_g.parameters(), float("inf")).item()
                      if log_now else 0.0)
            # Ramp from a fixed target, not get_last_lr(): ExponentialLR multiplies the
            # *current* lr at each epoch end, so on a short epoch (small fine-tune set) it
            # would freeze a partly-ramped lr and the ramp would compound downwards.
            if warm_from is not None and warmup and step - warm_from <= warmup:
                target = t["lr"] * t["lr_decay"] ** epoch
                for pg in optim_g.param_groups:
                    pg["lr"] = target * min(1.0, (step - warm_from + 1) / warmup)
            optim_g.step()
        except torch.OutOfMemoryError:
            # A rare long batch can exceed the VRAM cap because of cache
            # fragmentation. Drop it and carry on instead of crashing.
            for o in (optim_g, optim_d, optim_dur, optim_slm):
                if o is not None:
                    o.zero_grad(set_to_none=True)
            del batch
            torch.cuda.empty_cache()
            oom_skips += 1
            print(f"OOM: skipped one batch at step {step} (total skipped {oom_skips})", flush=True)
            continue

        net_g.mas_noise_scale = max(net_g.mas_noise_scale - net_g.mas_noise_decay, 0.0)
        step += 1

        if a.bench:
            torch.cuda.synchronize()
            now = time.time(); timings.append(now - t_last); t_last = now
            if step == a.bench:
                warm = timings[5:] or timings
                sec = sum(warm) / len(warm)
                free, total = torch.cuda.mem_get_info()
                print(f"BENCH batch={a.bench_batch} seconds/utt={a.bench_seconds} "
                      f"-> {sec:.3f} s/step, peak tensors "
                      f"{torch.cuda.max_memory_allocated()/2**30:.2f} GiB, driver "
                      f"{(total-free)/2**30:.2f} GiB, losses mel {loss_mel.item():.2f} "
                      f"kl {loss_kl.item():.2f} dur {loss_dur.item():.2f}", flush=True)
                return
            continue

        if step % t["log_every"] == 0:
            now = time.time()
            rec = {"step": step, "epoch": epoch, "s_per_step": round((now - t_last) / t["log_every"], 3),
                   "lr": optim_g.param_groups[0]["lr"], "mel": loss_mel.item(),
                   "kl": loss_kl.item(), "dur": loss_dur.item(), "fm": loss_fm.item(),
                   "gen": loss_gen.item(), "disc": loss_disc.item(),
                   "dur_disc": loss_dur_disc.item(), "grad_g": grad_g, "grad_d": grad_d,
                   "mas_noise": net_g.mas_noise_scale,
                   **({"f0": loss_f0.item(), "uv": loss_uv.item()} if pitch is not None else {}),
                   **({"slm_disc": loss_slm_disc.item(), "slm_gen": loss_slm_gen.item(),
                       "slm_fm": loss_slm_fm.item()} if net_slm is not None else {}),
                   "mem_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
                   "alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            torch.cuda.reset_peak_memory_stats()
            t_last = now
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in rec.items()), flush=True)

        def save_ckpt():
            path = run / f"ckpt_{step}.pt"
            tmp = path.with_suffix(".tmp")
            torch.save({"g": net_g.state_dict(), "d": net_d.state_dict(), "dur": net_dur.state_dict(),
                        "og": optim_g.state_dict(), "od": optim_d.state_dict(),
                        "odur": optim_dur.state_dict(), "step": step, "epoch": epoch,
                        "mas_noise": net_g.mas_noise_scale, "config": cfg,
                        "n_speakers": n_speakers, "warm_from": warm_from,
                        **({"slm": {k: v for k, v in net_slm.state_dict().items() if not k.startswith("wavlm.")},
                            "oslm": optim_slm.state_dict()} if net_slm is not None else {})}, tmp)
            tmp.replace(path)  # never leave a half-written checkpoint
            old = sorted(run.glob("ckpt_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
            for p in old[:-t["keep_ckpts"]]:
                # keep_every: also keep every Nth checkpoint, so good earlier ones survive
                if not (t.get("keep_every") and int(p.stem.split("_")[1]) % t["keep_every"] == 0):
                    p.unlink()
            return path

        # Graceful stop: create runs/<run>/STOP and training saves and exits
        # within ~100 steps (checked on log steps).
        if step % t["log_every"] == 0 and (run / "STOP").exists():
            path = save_ckpt()
            (run / "STOP").unlink()
            print(f"STOP file seen: saved {path.name} at step {step}, exiting", flush=True)
            break

        if step % t["ckpt_every"] == 0:
            save_ckpt()

        # Validation and audio samples on their own, slower schedule.
        if step % t["eval_every"] == 0:
            if validator is not None:
                try:
                    v = validator(net_g, feats, t["c_mel"])
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache(); net_g.train()
                    v = {"val_mel": float("nan"), "val_dur": float("nan")}
                    print("OOM during validation; skipped this round", flush=True)
                v["step"] = step
                log_f.write(json.dumps(v) + "\n"); log_f.flush()
                print(f"VAL step={step} val_mel={v['val_mel']:.3f} val_dur={v['val_dur']:.4f}"
                      + (f" val_f0={v['val_f0']:.4f} val_uv={v['val_uv']:.4f}" if "val_f0" in v else ""),
                      flush=True)
                torch.cuda.empty_cache()  # drop validation's cached blocks
            from eval_samples import render
            render(net_g, cfg, run / "samples" / f"{step:07d}", device,
                   **({"speakers": t["sample_speakers"]} if t.get("sample_speakers") else {}),
                   **({"sentences": [l for l in (ROOT / t["sample_lines"]).read_text(encoding="utf-8").splitlines()
                                     if l.strip()]} if t.get("sample_lines") else {}))
            net_g.train()

        if step >= t["total_steps"]:
            if not (run / f"ckpt_{step}.pt").exists():
                save_ckpt()  # the next stage warm-starts from exactly this step
            break


if __name__ == "__main__":
    main()
