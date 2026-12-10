"""Spectral features, computed on the GPU in the training loop."""

import torch
import torchaudio


class Features(torch.nn.Module):
    def __init__(self, sample_rate, n_fft, hop_length, n_mels, fmin=0.0, fmax=None):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop_length
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate, n_fft=n_fft, win_length=n_fft, hop_length=hop_length,
            f_min=fmin, f_max=fmax, n_mels=n_mels, power=1.0, center=False,
            norm="slaney", mel_scale="slaney")

    def _pad(self, y):
        p = (self.n_fft - self.hop) // 2
        return torch.nn.functional.pad(y, (p, p), mode="reflect")

    def linear(self, y):
        """y: [b, t] -> [b, n_fft//2+1, t//hop]"""
        s = torch.stft(self._pad(y.float()), self.n_fft, self.hop, self.n_fft,
                       window=self.window, center=False, return_complex=True)
        return torch.sqrt(s.real ** 2 + s.imag ** 2 + 1e-6)

    def log_mel(self, y):
        """y: [b, t] -> [b, n_mels, t//hop]"""
        m = self.mel(self._pad(y.float()))
        return torch.log(torch.clamp(m, min=1e-5))
