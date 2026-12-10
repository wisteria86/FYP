"""VITS2-style synthesizer with a Vocos-style ConvNeXt + iSTFT decoder.

Inference path (what ships): TextEncoder -> DurationPredictor -> Flow^-1 -> Decoder.
Training-only: PosteriorEncoder, MAS, discriminators, DurationDiscriminator.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import weight_norm, spectral_norm

from . import commons, modules, attentions
from .mas import maximum_path
from .prosody_fm import FMDurationPredictor, FMPitchPredictor, JointProsody
from .acoustic_fm import FMAcoustic
from .text import PUNCT as _PUNCT, SYMBOLS as _SYMBOLS
_MARKS = torch.LongTensor([_SYMBOLS.index(c) for c in "ˈˌːˑ"])


class TextEncoder(nn.Module):
    def __init__(self, n_vocab, out_channels, hidden_channels, filter_channels,
                 n_heads, n_layers, kernel_size, p_dropout, gin_channels=0):
        super().__init__()
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.emb = nn.Embedding(n_vocab, hidden_channels)
        nn.init.normal_(self.emb.weight, 0.0, hidden_channels ** -0.5)
        self.encoder = attentions.Encoder(hidden_channels, filter_channels, n_heads,
                                          n_layers, kernel_size, p_dropout,
                                          gin_channels=gin_channels)
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(self, x, x_lengths, g=None):
        x = self.emb(x) * math.sqrt(self.hidden_channels)
        x = x.transpose(1, -1)
        x_mask = commons.sequence_mask(x_lengths, x.size(2)).unsqueeze(1).to(x.dtype)
        x = self.encoder(x * x_mask, x_mask, g=g)
        stats = self.proj(x) * x_mask
        m, logs = torch.split(stats, self.out_channels, dim=1)
        return x, m, logs, x_mask


class DurationPredictor(nn.Module):
    """Deterministic predictor, trained with MSE + an adversarial duration
    discriminator (VITS2). Cheaper at inference than VITS's flow-based SDP."""

    def __init__(self, in_channels, filter_channels, kernel_size, p_dropout, gin_channels=0):
        super().__init__()
        self.drop = nn.Dropout(p_dropout)
        self.conv_1 = nn.Conv1d(in_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.norm_1 = attentions.LayerNorm(filter_channels)
        self.conv_2 = nn.Conv1d(filter_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.norm_2 = attentions.LayerNorm(filter_channels)
        self.proj = nn.Conv1d(filter_channels, 1, 1)
        if gin_channels:
            self.cond = nn.Conv1d(gin_channels, in_channels, 1)

    def forward(self, x, x_mask, g=None):
        x = torch.detach(x)
        if g is not None:
            x = x + self.cond(torch.detach(g))
        x = self.drop(self.norm_1(torch.relu(self.conv_1(x * x_mask))))
        x = self.drop(self.norm_2(torch.relu(self.conv_2(x * x_mask))))
        return self.proj(x * x_mask) * x_mask


class DurationDiscriminator(nn.Module):
    """VITS2 duration discriminator: judges (text hidden, log-duration) pairs."""

    def __init__(self, in_channels, filter_channels, kernel_size, p_dropout, gin_channels=0):
        super().__init__()
        self.drop = nn.Dropout(p_dropout)
        pad = kernel_size // 2
        self.conv_1 = nn.Conv1d(in_channels, filter_channels, kernel_size, padding=pad)
        self.norm_1 = attentions.LayerNorm(filter_channels)
        self.conv_2 = nn.Conv1d(filter_channels, filter_channels, kernel_size, padding=pad)
        self.norm_2 = attentions.LayerNorm(filter_channels)
        self.dur_proj = nn.Conv1d(1, filter_channels, 1)
        self.pre_out_conv_1 = nn.Conv1d(2 * filter_channels, filter_channels, kernel_size, padding=pad)
        self.pre_out_norm_1 = attentions.LayerNorm(filter_channels)
        self.pre_out_conv_2 = nn.Conv1d(filter_channels, filter_channels, kernel_size, padding=pad)
        self.pre_out_norm_2 = attentions.LayerNorm(filter_channels)
        self.output_layer = nn.Sequential(nn.Linear(filter_channels, 1), nn.Sigmoid())
        if gin_channels:
            self.cond = nn.Conv1d(gin_channels, in_channels, 1)

    def _prob(self, x, x_mask, dur):
        dur = self.dur_proj(dur)
        x = torch.cat([x, dur], 1)
        x = self.drop(self.pre_out_norm_1(torch.relu(self.pre_out_conv_1(x * x_mask))))
        x = self.drop(self.pre_out_norm_2(torch.relu(self.pre_out_conv_2(x * x_mask))))
        x = (x * x_mask).transpose(1, 2)
        return self.output_layer(x)

    def forward(self, x, x_mask, dur_r, dur_hat, g=None):
        x = torch.detach(x)
        if g is not None:
            x = x + self.cond(torch.detach(g))
        x = self.drop(self.norm_1(torch.relu(self.conv_1(x * x_mask))))
        x = self.drop(self.norm_2(torch.relu(self.conv_2(x * x_mask))))
        return [self._prob(x, x_mask, dur_r), self._prob(x, x_mask, dur_hat)]


class PosteriorEncoder(nn.Module):
    def __init__(self, in_channels, out_channels, hidden_channels, kernel_size,
                 dilation_rate, n_layers, gin_channels=0):
        super().__init__()
        self.out_channels = out_channels
        self.pre = nn.Conv1d(in_channels, hidden_channels, 1)
        self.enc = modules.WN(hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels)
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(self, x, x_lengths, g=None):
        x_mask = commons.sequence_mask(x_lengths, x.size(2)).unsqueeze(1).to(x.dtype)
        x = self.pre(x) * x_mask
        x = self.enc(x, x_mask, g=g)
        stats = self.proj(x) * x_mask
        m, logs = torch.split(stats, self.out_channels, dim=1)
        z = (m + torch.randn_like(m) * torch.exp(logs)) * x_mask
        return z, m, logs, x_mask


class Flow(nn.Module):
    def __init__(self, channels, hidden_channels, kernel_size, dilation_rate,
                 n_layers, n_flows=4, gin_channels=0):
        super().__init__()
        self.flows = nn.ModuleList()
        for _ in range(n_flows):
            self.flows.append(modules.ResidualCouplingTransformerLayer(
                channels, hidden_channels, kernel_size, dilation_rate, n_layers,
                gin_channels=gin_channels))
            self.flows.append(modules.Flip())

    def forward(self, x, x_mask, g=None, reverse=False):
        if not reverse:
            for f in self.flows:
                x, _ = f(x, x_mask, g=g, reverse=False)
        else:
            for f in reversed(self.flows):
                x = f(x, x_mask, g=g, reverse=True)
        return x


LF0_CENTER = 5.0  # log(Hz) offset so pitch targets sit near zero (e^5 ~ 148 Hz)


class PitchPredictor(nn.Module):
    """Frame-level pitch from the duration-expanded text hidden states.
    Outputs [log F0 - LF0_CENTER, voiced logit]. Input is detached, like the
    duration predictor, so it never disturbs the text encoder."""

    def __init__(self, in_channels, filter_channels, kernel_size=5, p_dropout=0.1, gin_channels=0,
                 n_layers=4):
        super().__init__()
        pad = kernel_size // 2
        self.pre = nn.Conv1d(in_channels, filter_channels, 1)
        self.convs = nn.ModuleList([nn.Conv1d(filter_channels, filter_channels, kernel_size, padding=pad)
                                    for _ in range(n_layers)])
        self.norms = nn.ModuleList([attentions.LayerNorm(filter_channels) for _ in range(n_layers)])
        self.drop = nn.Dropout(p_dropout)
        self.proj = nn.Conv1d(filter_channels, 2, 1)
        if gin_channels:
            self.cond = nn.Conv1d(gin_channels, filter_channels, 1)

    def forward(self, x, mask, g=None):
        x = self.pre(torch.detach(x) * mask)
        if g is not None:
            x = x + self.cond(torch.detach(g))
        for c, n in zip(self.convs, self.norms):
            x = x + self.drop(n(torch.relu(c(x * mask))))
        return self.proj(x * mask) * mask


class FramePriorNet(nn.Module):
    """Pitch-conditioned frame-level prior (VISinger-style). Takes the duration-expanded
    text hidden states plus the frame F0 track and returns offsets for the prior's mean and
    log-std, so the sampled latent carries the given pitch instead of a random melody.
    The output layer starts at zero: with it attached the model behaves exactly as before."""

    def __init__(self, hidden_channels, inter_channels, gin_channels=0, n_layers=4,
                 kernel_size=5, p_dropout=0.1):
        super().__init__()
        self.f0_emb = nn.Conv1d(2, hidden_channels, 1)
        self.convs = nn.ModuleList([nn.Conv1d(hidden_channels, hidden_channels, kernel_size,
                                              padding=kernel_size // 2) for _ in range(n_layers)])
        self.norms = nn.ModuleList([attentions.LayerNorm(hidden_channels) for _ in range(n_layers)])
        self.drop = nn.Dropout(p_dropout)
        if gin_channels:
            self.cond = nn.Conv1d(gin_channels, hidden_channels, 1)
        self.proj = nn.Conv1d(hidden_channels, 2 * inter_channels, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, h, f0, mask, g=None):
        f0 = f0.float()
        lf0 = torch.where(f0 > 0, torch.log(f0.clamp(min=1.0)) - LF0_CENTER, torch.zeros_like(f0))
        x = h + self.f0_emb(torch.stack([lf0, (f0 > 0).float()], 1).to(h.dtype))
        if g is not None:
            x = x + self.cond(g)
        for c, n in zip(self.convs, self.norms):
            x = x + self.drop(n(torch.relu(c(x * mask))))
        dm, dl = (self.proj(x * mask) * mask).chunk(2, dim=1)
        return dm, dl


class SineSource(nn.Module):
    """NSF-style harmonic excitation from a frame-rate F0 track, returned as
    frame features aligned with the decoder's frames: the compressed complex
    STFT of the excitation (same framing as audio.Features) plus normalised
    log F0 and a voiced flag. Gives the decoder the pitch and a phase-coherent
    harmonic template instead of making it infer both from z."""

    def __init__(self, sample_rate, n_fft, hop_length, n_harmonics=8, sine_amp=0.1, noise_std=0.003):
        super().__init__()
        self.sr, self.n_fft, self.hop = sample_rate, n_fft, hop_length
        self.n_harm, self.amp, self.noise_std = n_harmonics, sine_amp, noise_std
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.channels = n_fft + 2 + 2

    def excitation(self, f0):  # f0: [b, t] Hz (0 = unvoiced) -> [b, t*hop]
        f0 = f0.float()
        f0_up = torch.repeat_interleave(f0, self.hop, dim=1)
        voiced = (f0_up > 0).float()
        k = torch.arange(1, self.n_harm + 1, device=f0.device, dtype=torch.float32).view(1, -1, 1)
        rad = (f0_up / self.sr).unsqueeze(1) * k                      # cycles per sample
        phase0 = torch.rand(f0.size(0), self.n_harm, 1, device=f0.device) if self.training             else torch.zeros(f0.size(0), self.n_harm, 1, device=f0.device)
        phase = torch.cumsum(rad.double(), dim=2).float() + phase0
        alias = (f0_up.unsqueeze(1) * k < self.sr / 2).float()
        sines = (torch.sin(2 * math.pi * phase) * alias).sum(1) / self.n_harm ** 0.5
        noise_amp = voiced * self.noise_std + (1 - voiced) * self.amp / 3
        if getattr(self, "extra_noise", None) is not None:  # [b, t] frame-level extra noise (voiced fricatives)
            noise_amp = noise_amp + torch.repeat_interleave(self.extra_noise.float(), self.hop, dim=1)
        return self.amp * sines * voiced + noise_amp * torch.randn_like(f0_up)

    def forward(self, f0):  # -> [b, channels, t]
        e = self.excitation(f0)
        pad = (self.n_fft - self.hop) // 2
        e = F.pad(e.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        s = torch.stft(e, self.n_fft, self.hop, self.n_fft, window=self.window, center=False,
                       return_complex=True)
        s = s * (s.abs() + 1e-4) ** -0.5                             # magnitude -> sqrt(magnitude)
        voiced = (f0 > 0).float()
        lf0 = torch.where(f0 > 0, torch.log(f0.float().clamp(min=1.0)) - LF0_CENTER,
                          torch.zeros_like(f0, dtype=torch.float32))
        return torch.cat([s.real, s.imag, lf0.unsqueeze(1), voiced.unsqueeze(1)], dim=1)


class ISTFTHead(nn.Module):
    """Predict magnitude + phase, then inverse STFT to a waveform (Vocos)."""

    def __init__(self, dim, n_fft, hop_length):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop_length
        self.out = nn.Linear(dim, n_fft + 2)
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def forward(self, x):  # x: [b, t, dim]
        return self.from_coeffs(self.out(x))

    def from_coeffs(self, x):  # x: [b, t, n_fft + 2]
        x = x.transpose(1, 2).float()
        mag, p = x.chunk(2, dim=1)
        mag = torch.exp(mag).clamp(max=1e2)
        spec = torch.complex(mag * torch.cos(p), mag * torch.sin(p))
        frames = spec.size(-1)
        # "same" padding: output length = frames * hop
        pad = (self.n_fft - self.hop) // 2
        y = torch.istft(spec, self.n_fft, self.hop, self.n_fft, window=self.window,
                        center=True, length=frames * self.hop + 2 * pad)
        return y[:, pad:pad + frames * self.hop].unsqueeze(1)


class ConvNeXtDecoder(nn.Module):
    def __init__(self, in_channels, dim, intermediate_dim, n_blocks, n_fft, hop_length,
                 gin_channels=0, src_channels=0):
        super().__init__()
        self.conv_pre = nn.Conv1d(in_channels, dim, 7, padding=3)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        scale = 1.0 / n_blocks
        self.blocks = nn.ModuleList(
            [modules.ConvNeXtBlock(dim, intermediate_dim, layer_scale_init=scale)
             for _ in range(n_blocks)])
        self.final_norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = ISTFTHead(dim, n_fft, hop_length)
        if gin_channels:
            self.cond = nn.Conv1d(gin_channels, in_channels, 1)
        self.apply(self._init)
        if src_channels:
            self.src_proj = nn.Conv1d(src_channels, dim, 1)
            nn.init.zeros_(self.src_proj.weight)
            nn.init.zeros_(self.src_proj.bias)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.constant_(m.bias, 0)

    def backbone(self, x, src=None):
        """Everything before the iSTFT. Kept separate so it can be
        torch.compile'd on its own: Dynamo cannot trace complex istft."""
        x = self.conv_pre(x)
        if src is not None:
            x = x + self.src_proj(src.to(x.dtype))
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        for b in self.blocks:
            x = b(x)
        x = self.final_norm(x.transpose(1, 2))
        return self.head.out(x)

    def forward(self, x, g=None, src=None):
        if g is not None:
            x = x + self.cond(g)
        return self.head.from_coeffs(self.backbone(x, src))


class SynthesizerTrn(nn.Module):
    def __init__(self, n_vocab, spec_channels, segment_size, inter_channels,
                 hidden_channels, filter_channels, n_heads, n_layers, kernel_size,
                 p_dropout, n_speakers, gin_channels, dec_dim, dec_intermediate,
                 dec_blocks, n_fft, hop_length, flow_hidden, flow_wn_layers,
                 n_flows, post_hidden, post_layers, dp_filter, use_f0=False, sample_rate=24000,
                 pp_filter=256, f0_prior=False, fpn_layers=4, fm_dur=False, fm_pitch=False, ctx_dim=0, fm_acoustic=False, fma_ch=320, fm_joint=False, **_):
        super().__init__()
        self.segment_size = segment_size
        self.n_speakers = n_speakers
        self.use_f0 = use_f0
        if use_f0:
            self.source = SineSource(sample_rate, n_fft, hop_length)
            self.pp = PitchPredictor(hidden_channels, pp_filter, 5, 0.1, gin_channels)
        self.f0_prior = bool(use_f0 and f0_prior)
        if self.f0_prior:
            self.fpn = FramePriorNet(hidden_channels, inter_channels, gin_channels, fpn_layers)
        self.enc_p = TextEncoder(n_vocab, inter_channels, hidden_channels, filter_channels,
                                 n_heads, n_layers, kernel_size, p_dropout, gin_channels)
        self.dec = ConvNeXtDecoder(inter_channels, dec_dim, dec_intermediate, dec_blocks,
                                   n_fft, hop_length, gin_channels,
                                   src_channels=n_fft + 4 if use_f0 else 0)
        self.enc_q = PosteriorEncoder(spec_channels, inter_channels, post_hidden, 5, 1,
                                      post_layers, gin_channels)
        self.flow = Flow(inter_channels, flow_hidden, 5, 1, flow_wn_layers, n_flows, gin_channels)
        self.dp = DurationPredictor(hidden_channels, dp_filter, 3, 0.5, gin_channels)
        # Sampling prosody predictors (flow matching); replace dp / pp's pitch at inference.
        gch = gin_channels if n_speakers > 1 else 0
        self.fm_dur = bool(fm_dur)
        if self.fm_dur:
            self.fdp = FMDurationPredictor(hidden_channels, 256, gch)
        self.fm_pitch = bool(use_f0 and fm_pitch)
        if self.fm_pitch:
            self.fpp = FMPitchPredictor(hidden_channels, 256, gch)
        # Word meaning (ttsnet/context.py) for the sampling predictors: projected and added to
        # their text input. Last layer zero-init, so a warm start behaves exactly as before.
        self.ctx_dim = ctx_dim if (self.fm_dur or self.fm_pitch) else 0
        # Frame-level flow-matching feature generator (ttsnet/acoustic_fm.py): replaces the
        # noisy prior sample with the blurred prior mean plus learned within-sound detail.
        self.fm_acoustic = bool(use_f0 and fm_acoustic)
        if self.fm_acoustic:
            self.fma = FMAcoustic(inter_channels, hidden_channels, gch, fma_ch)
        # Joint timing + pitch generator (prosody_fm.JointProsody): replaces fdp and fpp at inference.
        self.fm_joint = bool(use_f0 and fm_joint)
        if self.fm_joint:
            self.fjp = JointProsody(hidden_channels, gch)
        if self.ctx_dim:
            def proj():
                m = nn.Sequential(nn.Conv1d(ctx_dim, hidden_channels, 1), nn.SiLU(),
                                  nn.Conv1d(hidden_channels, hidden_channels, 3, padding=1))
                nn.init.zeros_(m[2].weight); nn.init.zeros_(m[2].bias)
                return m
            self.ctx_dur, self.ctx_pitch = proj(), proj()
            if self.fm_joint:
                self.ctx_joint = proj()
        if n_speakers > 1:
            self.emb_g = nn.Embedding(n_speakers, gin_channels)
        self.mas_noise_scale = 0.01
        self.mas_noise_decay = 2e-6

    def _g(self, sid):
        return self.emb_g(sid).unsqueeze(-1) if self.n_speakers > 1 else None

    def src(self, f0):
        """Excitation features for the decoder, always in fp32 (complex STFT)."""
        if not self.use_f0:
            return None
        with torch.autocast("cuda", enabled=False):
            return self.source(f0)

    def pitch_loss(self, pred, f0, mask):
        """L1 on log F0 over voiced frames + BCE on the voiced flag."""
        pred, f0, mask = pred.float(), f0.float(), mask.float().squeeze(1)
        voiced = (f0 > 0).float() * mask
        target = torch.where(f0 > 0, torch.log(f0.clamp(min=1.0)) - LF0_CENTER, torch.zeros_like(f0))
        l_f0 = (torch.abs(pred[:, 0] - target) * voiced).sum() / voiced.sum().clamp(min=1)
        l_uv = (F.binary_cross_entropy_with_logits(pred[:, 1], voiced, reduction="none") * mask).sum()             / mask.sum().clamp(min=1)
        return l_f0, l_uv

    @staticmethod
    def scale_f0(f0, k):
        """Widen (k > 1) or narrow (k < 1) the pitch range around each utterance's mean log F0."""
        v = f0 > 0
        lf0 = torch.log(f0.clamp(min=1.0))
        mu = (lf0 * v).sum(-1, keepdim=True) / v.sum(-1, keepdim=True).clamp(min=1)
        return torch.where(v, torch.exp(mu + k * (lf0 - mu)), f0)

    @staticmethod
    def smooth_f0(f0, k):
        """Inference clean-up of a predicted pitch track (k = window in frames, odd).

        Voicing: a majority vote over k frames removes one- or two-frame voiced/unvoiced flips,
        which sound like clicks. Pitch: log F0 is averaged over the voiced frames in the window,
        so phoneme-to-phoneme steps become glides. Unvoiced frames stay 0.
        """
        if k <= 1:
            return f0
        pad = k // 2
        v = (f0 > 0).float()[:, None]
        v = (F.avg_pool1d(F.pad(v, (pad, pad), mode="replicate"), k, 1) > 0.5).float()
        lf0 = torch.log(f0.clamp(min=1.0))[:, None] * (f0 > 0).float()[:, None]
        num = F.avg_pool1d(F.pad(lf0, (pad, pad), mode="replicate"), k, 1)
        den = F.avg_pool1d(F.pad((f0 > 0).float()[:, None], (pad, pad), mode="replicate"), k, 1)
        # Frames newly voiced by the vote take the neighbourhood's mean pitch.
        sm = torch.exp(num / den.clamp(min=1e-3))
        sm = torch.where(den > 0, sm, torch.zeros_like(sm))
        return (sm * v)[:, 0]

    def ctx_cond(self, h, ctx, which, mask):
        """Text hidden state (detached) + projected word-meaning vectors, token level."""
        h = h.detach()
        if not self.ctx_dim or ctx is None:
            return h
        return h + getattr(self, f"ctx_{which}")(ctx.to(h.dtype) * mask).to(h.dtype) * mask

    def pp_extra(self, pred):
        """Deterministic predictor's log F0, normalised like fpp's target: fpp's baseline input."""
        return ((pred[:, :1].float() + LF0_CENTER - self.fpp.mu) / self.fpp.sd).detach()

    def sample_lf0(self, h_exp, pred, mask, g=None, temp=0.8, steps=8):
        """Sampled continuous log F0 (natural log Hz), [B, 1, T]."""
        return self.fpp.sample(h_exp, mask, g, temp=temp, steps=steps, extra=self.pp_extra(pred) * mask)

    def f0_from_pred(self, pred):
        return torch.where(pred[:, 1] > 0, torch.exp(pred[:, 0].float() + LF0_CENTER),
                           torch.zeros_like(pred[:, 0], dtype=torch.float32))

    def forward(self, x, x_lengths, y, y_lengths, sid=None, f0=None):
        g = self._g(sid)
        x, m_p, logs_p, x_mask = self.enc_p(x, x_lengths, g=g)
        z, m_q, logs_q, y_mask = self.enc_q(y, y_lengths, g=g)
        z_p = self.flow(z, y_mask, g=g)

        with torch.no_grad():
            m_p32, logs_p32, z_p32 = m_p.float(), logs_p.float(), z_p.float()
            s_p_sq_r = torch.exp(-2 * logs_p32)
            neg1 = torch.sum(-0.5 * math.log(2 * math.pi) - logs_p32, [1], keepdim=True)
            neg2 = torch.matmul(-0.5 * (z_p32 ** 2).transpose(1, 2), s_p_sq_r)
            neg3 = torch.matmul(z_p32.transpose(1, 2), m_p32 * s_p_sq_r)
            neg4 = torch.sum(-0.5 * (m_p32 ** 2) * s_p_sq_r, [1], keepdim=True)
            neg_cent = neg1 + neg2 + neg3 + neg4
            if self.training and self.mas_noise_scale > 0:
                eps = torch.std(neg_cent) * torch.randn_like(neg_cent) * self.mas_noise_scale
                neg_cent = neg_cent + eps
            attn_mask = x_mask.unsqueeze(2) * y_mask.unsqueeze(-1)
            attn = maximum_path(neg_cent, attn_mask.squeeze(1).float()).unsqueeze(1).detach()

        w = attn.sum(2)
        logw_ = torch.log(w + 1e-6) * x_mask
        logw = self.dp(x, x_mask, g=g)
        l_length = torch.sum((logw.float() - logw_.float()) ** 2, [1, 2]) / torch.sum(x_mask)

        m_p = torch.matmul(attn.squeeze(1).to(m_p.dtype), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p = torch.matmul(attn.squeeze(1).to(logs_p.dtype), logs_p.transpose(1, 2)).transpose(1, 2)

        z_slice, ids_slice = commons.rand_slice_segments(z, y_lengths, self.segment_size)
        pitch = None
        src = None
        if self.use_f0:
            h_exp = torch.matmul(attn.squeeze(1).to(x.dtype), x.transpose(1, 2)).transpose(1, 2)
            pitch = self.pitch_loss(self.pp(h_exp, y_mask, g=g), f0, y_mask)
            if self.f0_prior:
                dm, dl = self.fpn(h_exp, f0, y_mask, g=g)
                m_p, logs_p = m_p + dm.to(m_p.dtype), logs_p + dl.to(logs_p.dtype)
            f0_slice = commons.slice_segments(f0.unsqueeze(1), ids_slice, self.segment_size).squeeze(1)
            src = self.src(f0_slice)
        o = self.dec(z_slice, g=g, src=src)
        return (o, l_length, attn, ids_slice, x_mask, y_mask,
                (z, z_p, m_p, logs_p, m_q, logs_q), (x, logw, logw_), g, pitch)

    def dec_forward(self, y, y_lengths, sid=None, f0=None):
        """Decoder-only training path (train dec_fast): real audio -> posterior latent -> random slice
        -> decoder. Skips the text encoder, flow, alignment search and the duration/pitch heads,
        which a decoder-only stage freezes anyway."""
        g = self._g(sid)
        with torch.no_grad():
            z, _, _, _ = self.enc_q(y, y_lengths, g=g)
            z_slice, ids_slice = commons.rand_slice_segments(z, y_lengths, self.segment_size)
            src = None
            if self.use_f0:
                f0_slice = commons.slice_segments(f0.unsqueeze(1), ids_slice, self.segment_size).squeeze(1)
        if self.use_f0:
            src = self.src(f0_slice)
        return self.dec(z_slice, g=g, src=src), ids_slice

    def gta_forward(self, x, x_lengths, y, y_lengths, sid=None, f0=None, ac_temp=0.3, ac_steps=8):
        """Decoder fine-tune on GENERATED latents (ground-truth-aligned, 2026-12-10): the clip's real timing (MAS)
        and real pitch drive the inference path (enc_p -> fpn -> flow reverse -> fma.sample), so the decoder sees
        the latents it will get at run time, while its target stays the real audio, frame-aligned. Everything up
        to the decoder runs without gradients."""
        g = self._g(sid)
        with torch.no_grad():
            h, m_p, logs_p, x_mask = self.enc_p(x, x_lengths, g=g)
            _, m_q, _, y_mask = self.enc_q(y, y_lengths, g=g)
            z_p = self.flow(m_q, y_mask, g=g)
            m_p, logs_p, z_p = m_p.float(), logs_p.float(), z_p.float()
            s = torch.exp(-2 * logs_p)
            neg = (torch.sum(-0.5 * math.log(2 * math.pi) - logs_p, [1], keepdim=True)
                   + torch.matmul(-0.5 * (z_p ** 2).transpose(1, 2), s)
                   + torch.matmul(z_p.transpose(1, 2), m_p * s)
                   + torch.sum(-0.5 * (m_p ** 2) * s, [1], keepdim=True))
            attn = maximum_path(neg, (x_mask.unsqueeze(2) * y_mask.unsqueeze(-1)).squeeze(1).float())
            attn = attn.to(h.dtype)
            m_e = torch.matmul(attn, m_p.to(h.dtype).transpose(1, 2)).transpose(1, 2)
            h_e = torch.matmul(attn, h.transpose(1, 2)).transpose(1, 2)
            f0 = f0[:, :y_mask.size(2)] * y_mask[:, 0]
            if self.f0_prior:
                dm, _ = self.fpn(h_e, f0, y_mask, g=g)
                m_e = m_e + dm
            z_hat = self.flow(m_e * y_mask, y_mask, g=g, reverse=True)
            z = self.fma.sample(z_hat, h_e, f0, y_mask, g, temp=ac_temp, steps=ac_steps)
            z_slice, ids_slice = commons.rand_slice_segments(z, y_lengths, self.segment_size)
            f0_slice = commons.slice_segments(f0.unsqueeze(1), ids_slice, self.segment_size).squeeze(1)
        return self.dec(z_slice.detach(), g=g, src=self.src(f0_slice)), ids_slice

    @torch.no_grad()
    def infer(self, x, x_lengths, sid=None, noise_scale=0.667, length_scale=1.0, max_len=None,
              f0_scale=1.0, f0_smooth=0, dur_temp=0.8, f0_temp=0.8, fm_steps=8, dur_max=0, ctx=None, ac_temp=0.667, ac_steps=8, devoice=None, joint_pitch=True,
              tail_max=None, fade_ms=40, info=None, dur_mode="round", dur_min_phone=1, dur_det=0.0, dur_avg=1, w_force=None,
              fric=None, fric_noise=0.0, dur_spread=1.0):
        """info: optional dict; filled with per-token frame counts, token ids and the frame f0 track
        (for failure detectors; does not change the output)."""
        g = self._g(sid)
        ids = x
        x, m_p, logs_p, x_mask = self.enc_p(x, x_lengths, g=g)
        jp = None
        if self.fm_joint:
            jp = self.fjp.sample(self.ctx_cond(x, ctx, "joint", x_mask), x_mask, g, temp=dur_temp, steps=fm_steps)
            w_ceil = torch.clamp_min(torch.round(torch.exp(jp[:, :1]) * length_scale), 1) * x_mask
            if dur_max:
                w_ceil = torch.clamp_max(w_ceil, dur_max)
        elif self.fm_dur:
            # Sampled durations are whole-frame counts in log space: round, at least 1 frame.
            cdur = self.ctx_cond(x, ctx, "dur", x_mask)
            # dur_avg > 1: mean of several draws in log space (still one take); dur_det: blend with the
            # deterministic predictor (1 = deterministic only); dur_mode / dur_min_phone: how log
            # frames become whole frames ("round", "ceil", or "ceil_phone" = ceil for real sounds only).
            if dur_avg > 1:  # all draws in one batched call (no extra sequential steps)
                B = cdur.size(0)
                rep = lambda t: t.repeat_interleave(dur_avg, 0) if t is not None else None
                logw = self.fdp.sample(rep(cdur), rep(x_mask), rep(g), temp=dur_temp, steps=fm_steps)
                logw = logw.view(B, dur_avg, *logw.shape[1:]).mean(1)
            else:
                logw = self.fdp.sample(cdur, x_mask, g, temp=dur_temp, steps=fm_steps)
            if dur_det > 0:
                logw = (1 - dur_det) * logw + dur_det * self.dp(x, x_mask, g=g).to(logw.dtype)
            if dur_spread != 1.0:  # widen the spread of log durations around the line's mean (averaged timing is too even)
                mu = (logw * x_mask).sum(2, keepdim=True) / x_mask.sum(2, keepdim=True).clamp(min=1)
                logw = (mu + dur_spread * (logw - mu)) * x_mask
            wf = torch.exp(logw) * length_scale
            phone = ((ids > len(_PUNCT)) & ~torch.isin(ids, _MARKS.to(ids.device))).unsqueeze(1)
            if dur_mode == "ceil":
                w_ceil = torch.ceil(wf)
            elif dur_mode == "ceil_phone":
                w_ceil = torch.where(phone, torch.ceil(wf), torch.round(wf))
            else:
                w_ceil = torch.round(wf)
            w_ceil = torch.clamp_min(w_ceil, 1)
            if dur_min_phone > 1:
                w_ceil = torch.where(phone, torch.clamp_min(w_ceil, dur_min_phone), w_ceil)
            w_ceil = w_ceil * x_mask
            if dur_max:  # cap rare runaway draws (a sound stretched far past anything in the data)
                w_ceil = torch.clamp_max(w_ceil, dur_max)
        else:
            logw = self.dp(x, x_mask, g=g)
            w_ceil = torch.ceil(torch.exp(logw) * x_mask * length_scale)
        if w_force is not None:  # diagnostics: given frame counts where >= 0 (e.g. the real clip's), predicted elsewhere
            w_ceil = torch.where(w_force >= 0, w_force.to(w_ceil.dtype), w_ceil) * x_mask
        if tail_max is not None:  # frames after the last real sound (blanks, final punctuation) become a
            w_ceil = cap_tail(ids, w_ceil, tail_max)  # quiet voiced 'echo' if left long; cap them
        y_lengths = torch.clamp_min(torch.sum(w_ceil, [1, 2]), 1).long()
        y_mask = commons.sequence_mask(y_lengths, None).unsqueeze(1).to(x_mask.dtype)
        attn_mask = x_mask.unsqueeze(2) * y_mask.unsqueeze(-1)
        attn = commons.generate_path(w_ceil, attn_mask)
        m_p = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(1, 2)
        src = f0 = None
        if self.use_f0:
            h_exp = torch.matmul(attn.squeeze(1), x.transpose(1, 2)).transpose(1, 2)
            pred = self.pp(h_exp, y_mask, g=g)
            if jp is not None and joint_pitch:
                lf0 = self.fjp.frames(jp[:, 1:].float(), w_ceil[:, 0].float(), y_mask.size(2), x_mask)
                f0 = torch.where(pred[:, 1] > 0, torch.exp(lf0), torch.zeros_like(lf0))
            elif self.fm_pitch:
                hp = self.ctx_cond(x, ctx, "pitch", x_mask)
                hp = torch.matmul(attn.squeeze(1), hp.transpose(1, 2)).transpose(1, 2)
                lf0 = self.sample_lf0(hp, pred, y_mask, g, f0_temp, fm_steps)
                f0 = torch.where(pred[:, 1] > 0, torch.exp(lf0[:, 0].float()), torch.zeros_like(lf0[:, 0], dtype=torch.float32))
            else:
                f0 = self.f0_from_pred(pred)
            f0 = f0 * y_mask.squeeze(1)
            if devoice is not None:  # sounds that must not carry voice (k, t, p, f, s, ...): no sine buzz there
                hit = torch.isin(ids, devoice.to(ids.device)).to(attn.dtype)
                f0 = f0 * (1 - torch.matmul(attn.squeeze(1), hit.unsqueeze(-1)).squeeze(-1).clamp(max=1)).to(f0.dtype)
            if f0_smooth > 1:
                f0 = self.smooth_f0(f0, f0_smooth) * y_mask.squeeze(1)
            if f0_scale != 1.0:
                f0 = self.scale_f0(f0, f0_scale)
            if self.f0_prior:
                dm, dl = self.fpn(h_exp, f0, y_mask, g=g)
                m_p, logs_p = m_p + dm, logs_p + dl
        if self.fm_acoustic:
            z_hat = self.flow(m_p * y_mask, y_mask, g=g, reverse=True)
            z = self.fma.sample(z_hat, h_exp, f0, y_mask, g, temp=ac_temp, steps=ac_steps)
        else:
            z_p = m_p + torch.randn_like(m_p) * torch.exp(logs_p) * noise_scale
            z = self.flow(z_p, y_mask, g=g, reverse=True)
        if self.use_f0:
            if fric is not None and fric_noise > 0:  # voiced fricatives (v z dh zh): add frication noise to the source
                hitf = torch.isin(ids, fric.to(ids.device)).to(attn.dtype)
                self.source.extra_noise = (torch.matmul(attn.squeeze(1), hitf.unsqueeze(-1)).squeeze(-1).clamp(max=1) * fric_noise)[:, :max_len]
            src = self.src(f0[:, :max_len])
            self.source.extra_noise = None
        o = self.dec((z * y_mask)[:, :, :max_len], g=g, src=src)
        if info is not None:
            info["ids"] = ids[0].detach().cpu()
            info["w"] = w_ceil[0, 0].detach().cpu()
            info["f0"] = f0[0].detach().float().cpu() if f0 is not None else None
            if self.fm_dur and not self.fm_joint:  # the raw draws, for preference training
                info["logw"] = logw[0, 0].detach().float().cpu()
            if self.use_f0 and self.fm_pitch and not (jp is not None and joint_pitch):
                info["lf0"] = lf0[0, 0].detach().float().cpu()
        if tail_max is not None and fade_ms:
            n = min(o.size(-1), int(24 * fade_ms))  # 24 samples per ms at 24 kHz
            o[..., -n:] = o[..., -n:] * torch.cos(torch.linspace(0, math.pi / 2, n, device=o.device)) ** 2
        return o


def cap_tail(ids, w, tail_max):
    """Shrink the frames given to tokens after the last spoken symbol (blank, punctuation, space) so they
    total at most tail_max, proportionally. ids [B, T] (interspersed), w [B, 1, T] frame counts."""
    from .text import PUNCT
    w = w.clone()
    sound = ids > len(PUNCT)  # id 0 is the blank/pad, 1..len(PUNCT) are punctuation and space
    for b in range(ids.size(0)):
        idx = torch.nonzero(sound[b]).flatten()
        if len(idx) == 0:
            continue
        tail = w[b, 0, idx[-1] + 1:]
        tot = float(tail.sum())
        if tot > tail_max:
            w[b, 0, idx[-1] + 1:] = torch.floor(tail * (tail_max / tot))
    return w


# ---------------- discriminators (training only) ----------------

class DiscriminatorP(nn.Module):
    def __init__(self, period, kernel_size=5, stride=3):
        super().__init__()
        self.period = period
        p = commons.get_padding(kernel_size, 1)
        chans = [1, 32, 128, 512, 1024]
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(chans[i], chans[i + 1], (kernel_size, 1), (stride, 1), padding=(p, 0)))
            for i in range(4)] + [weight_norm(nn.Conv2d(1024, 1024, (kernel_size, 1), 1, padding=(p, 0)))])
        self.conv_post = weight_norm(nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x):
        fmap = []
        b, c, t = x.shape
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            t = t + n_pad
        x = x.view(b, c, t // self.period, self.period)
        for l in self.convs:
            x = F.leaky_relu(l(x), 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class DiscriminatorR(nn.Module):
    """Multi-resolution STFT discriminator (UnivNet / Vocos)."""

    def __init__(self, resolution):
        super().__init__()
        self.n_fft, self.hop, self.win = resolution
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, 32, (3, 9), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 3), padding=(1, 1))),
        ])
        self.conv_post = weight_norm(nn.Conv2d(32, 1, (3, 3), padding=(1, 1)))

    def forward(self, x):
        x = x.squeeze(1).float()
        window = torch.hann_window(self.win, device=x.device)
        x = torch.stft(x, self.n_fft, self.hop, self.win, window=window,
                       center=True, return_complex=True).abs().unsqueeze(1)
        return self.net(x.transpose(2, 3))  # [b, 1, t, f]

    def net(self, x):
        """Conv stack only, so it can be compiled apart from the complex STFT."""
        fmap = []
        for l in self.convs:
            x = F.leaky_relu(l(x), 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class MultiDiscriminator(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11),
                 resolutions=((512, 128, 512), (1024, 256, 1024), (2048, 512, 2048))):
        super().__init__()
        self.discs = nn.ModuleList([DiscriminatorP(p) for p in periods] +
                                   [DiscriminatorR(r) for r in resolutions])

    def forward(self, y, y_hat):
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        for d in self.discs:
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r); y_d_gs.append(y_d_g)
            fmap_rs.append(fmap_r); fmap_gs.append(fmap_g)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs
