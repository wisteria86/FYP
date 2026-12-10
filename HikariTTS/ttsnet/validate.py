"""Validation on held-out clips from training speakers.

val_mel: the text-to-speech path (text encoder -> prior -> inverse flow ->
decoder), using durations from MAS on the real audio so the generated and
real spectrograms line up frame for frame. Same x45 scale as the training
mel loss, but on whole utterances with no noise, so the curve is steady.

val_dur: MSE of the duration predictor's log-durations against MAS.

With pitch (use_f0): the decoder gets the real pitch track for val_mel, and
val_f0 is the pitch predictor's L1 error in log F0 on voiced frames
(0.06 ~ one semitone), val_uv its voiced/unvoiced BCE.
"""

import torch
from torch.utils.data import DataLoader

from . import commons
from .data import TTSDataset, collate
from .mas import maximum_path


class Validator:
    def __init__(self, filelist, cfg, device, batch_size=4):
        d = cfg["data"]
        self.hop = d["hop_length"]
        self.device = device
        f0_roots = (d["audio_root"], d["f0_root"]) if cfg["model"].get("use_f0") else None
        ds = TTSDataset(filelist, d["hop_length"], d["sample_rate"], d["max_seconds"],
                        d["min_seconds"], f0_roots=f0_roots)
        # Load once and keep in RAM: 256 clips is small.
        self.batches = list(DataLoader(ds, batch_size=batch_size, shuffle=False,
                                       collate_fn=collate, num_workers=0))
        self.n = len(ds)

    @torch.no_grad()
    def __call__(self, net_g, feats, c_mel=45.0):
        net_g.eval()
        mel_sum = mel_frames = dur_sum = dur_tokens = f0_sum = uv_sum = 0.0
        n_batches = 0
        for batch in self.batches:
            x, x_len, wav, w_len, sid, *f0 = (b.to(self.device) for b in batch)
            f0 = f0[0] if f0 else None
            y_len = w_len // self.hop
            spec = feats.linear(wav)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                g = net_g._g(sid)
                h, m_p, logs_p, x_mask = net_g.enc_p(x, x_len, g=g)
                z, _, _, y_mask = net_g.enc_q(spec, y_len, g=g)
                z_p = net_g.flow(z, y_mask, g=g)
                m32, l32, z32 = m_p.float(), logs_p.float(), z_p.float()
                s = torch.exp(-2 * l32)
                neg = (torch.sum(-0.5 * 1.8378770664 - l32, [1], keepdim=True)
                       + torch.matmul(-0.5 * (z32 ** 2).transpose(1, 2), s)
                       + torch.matmul(z32.transpose(1, 2), m32 * s)
                       + torch.sum(-0.5 * (m32 ** 2) * s, [1], keepdim=True))
                attn_mask = x_mask.unsqueeze(2) * y_mask.unsqueeze(-1)
                attn = maximum_path(neg, attn_mask.squeeze(1).float()).unsqueeze(1)
                w = attn.sum(2)
                logw = net_g.dp(h, x_mask, g=g)
                dur_sum += float((((logw.float() - torch.log(w + 1e-6)) * x_mask) ** 2).sum())
                dur_tokens += float(x_mask.sum())
                m_exp = torch.matmul(attn.squeeze(1).to(m_p.dtype), m_p.transpose(1, 2)).transpose(1, 2)
                src = None
                if f0 is not None:
                    f0 = f0[:, :y_mask.size(2)]
                    h_exp = torch.matmul(attn.squeeze(1).to(h.dtype), h.transpose(1, 2)).transpose(1, 2)
                    l_f0, l_uv = net_g.pitch_loss(net_g.pp(h_exp, y_mask, g=g), f0, y_mask)
                    f0_sum += float(l_f0); uv_sum += float(l_uv); n_batches += 1
                    src = net_g.src(f0 * y_mask.squeeze(1))
                    if getattr(net_g, "f0_prior", False):  # prior mean follows the real pitch
                        m_exp = m_exp + net_g.fpn(h_exp, f0 * y_mask.squeeze(1), y_mask, g=g)[0].to(m_exp.dtype)
                z_hat = net_g.flow(m_exp, y_mask, g=g, reverse=True)
                y_hat = net_g.dec(z_hat * y_mask, g=g, src=src).float()
            mel = feats.log_mel(wav)
            mel_hat = feats.log_mel(y_hat.squeeze(1))
            t = min(mel.size(-1), mel_hat.size(-1))
            mask = commons.sequence_mask(y_len, t).unsqueeze(1).float()
            mel_sum += float((torch.abs(mel[..., :t] - mel_hat[..., :t]) * mask).sum())
            mel_frames += float(mask.sum()) * mel.size(1)
        net_g.train()
        out = {"val_mel": c_mel * mel_sum / mel_frames, "val_dur": dur_sum / dur_tokens}
        if n_batches:
            out["val_f0"] = f0_sum / n_batches
            out["val_uv"] = uv_sum / n_batches
        return out
