"""Frozen-WavLM discriminator (PLAN.md: FLY-TTS / StyleTTS 2 "SLM" discriminator).

A frozen WavLM-base turns 16 kHz audio into 13 layers of hidden states. A small trainable
conv head on all of them judges real vs generated, and the generator also gets an L1 loss
between the WavLM features of real and generated audio. WavLM's weights never train; gradients
flow through it only to reach the generated waveform.
"""
import torch
import torchaudio
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import weight_norm

WAVLM = "microsoft/wavlm-base"


class WavLMDiscriminator(nn.Module):
    def __init__(self, sample_rate=24000, hidden=768, layers=13, ch=64):
        super().__init__()
        from transformers import WavLMModel
        self.sr = sample_rate
        self.wavlm = WavLMModel.from_pretrained(WAVLM)
        self.wavlm.eval().requires_grad_(False)
        self.pre = weight_norm(nn.Conv1d(hidden * layers, ch, 1))
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv1d(ch, ch * 2, 5, padding=2)),
            weight_norm(nn.Conv1d(ch * 2, ch * 4, 5, padding=2)),
            weight_norm(nn.Conv1d(ch * 4, ch * 4, 5, padding=2)),
        ])
        self.post = weight_norm(nn.Conv1d(ch * 4, 1, 3, padding=1))

    def train(self, mode=True):
        super().train(mode)
        self.wavlm.eval()  # keep dropout / layer drop off: it is a fixed feature extractor
        return self

    def trainable(self):
        return [p for n, p in self.named_parameters() if not n.startswith("wavlm.")]

    def features(self, wav):
        """wav [B, 1, T] at self.sr -> list of 13 hidden states [B, T', 768]."""
        x = torchaudio.functional.resample(wav.squeeze(1).float(), self.sr, 16000)
        # Run with TTS_CUDNN_BENCH=0: cuDNN autotuning re-benchmarks WavLM's convs (and their
        # backward) for every new batch size, which costs 5-100 s per new shape here.
        return self.wavlm(x, output_hidden_states=True).hidden_states

    def head(self, hs):
        x = torch.cat(hs, dim=-1).transpose(1, 2)  # [B, 13*768, T']
        x = self.pre(x)
        for c in self.convs:
            x = F.leaky_relu(c(x), 0.1)
        return self.post(x)

    def d_loss(self, y, y_hat):
        with torch.no_grad():
            hr, hg = self.features(y), self.features(y_hat)
        dr, dg = self.head(hr), self.head(hg)
        return torch.mean((1 - dr.float()) ** 2) + torch.mean(dg.float() ** 2)

    def g_loss(self, y, y_hat):
        """(adversarial loss, WavLM feature L1) for the generator."""
        with torch.no_grad():
            hr = self.features(y)
        hg = self.features(y_hat)
        adv = torch.mean((1 - self.head(hg).float()) ** 2)
        fm = sum(torch.mean(torch.abs(r.float() - g.float())) for r, g in zip(hr, hg)) / len(hr)
        return adv, fm
