"""Dataset + length-bucketed batching.

Filelist format (one utterance per line):
    wav_path|speaker_id|phoneme ids (space separated)|n_samples
"""

import random
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, Sampler

from .text import intersperse


class TTSDataset(Dataset):
    def __init__(self, filelist, hop_length, sample_rate, max_seconds=14.0, min_seconds=0.8,
                 add_blank=True, f0_roots=None):
        self.hop = hop_length
        # f0_roots = (audio_root, f0_root): pitch track for <audio_root>/x/y.wav
        # lives at <f0_root>/x/y.npy (written by extract_f0.py).
        self.f0_roots = f0_roots
        self.items = []
        with open(filelist, encoding="utf-8") as f:
            for line in f:
                path, sid, ids, n = line.rstrip("\n").split("|")
                n = int(n)
                if not (min_seconds * sample_rate <= n <= max_seconds * sample_rate):
                    continue
                # Compact int16 arrays: every DataLoader worker on Windows gets
                # its own pickled copy, and Python int lists for 135k utterances
                # cost ~800 MB per worker.
                ids = np.array(ids.split(), dtype=np.int16)
                self.items.append((path, int(sid), ids, n))
        self.add_blank = add_blank
        self.lengths = np.array([n // hop_length for _, _, _, n in self.items], dtype=np.int32)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, sid, ids, _ = self.items[i]
        wav, _ = sf.read(path, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(1)
        n = (len(wav) // self.hop) * self.hop
        wav = wav[:n]
        peak = np.abs(wav).max()
        if peak > 0.99:
            wav = wav * (0.99 / peak)
        if self.add_blank:
            out = np.zeros(len(ids) * 2 + 1, dtype=np.int64)
            out[1::2] = ids
        else:
            out = ids.astype(np.int64)
        if self.f0_roots is None:
            return torch.from_numpy(out), torch.from_numpy(wav), sid
        a, b = self.f0_roots
        f0 = np.load(path.replace(a, b)[:-4] + ".npy").astype(np.float32)
        t = n // self.hop
        if len(f0) < t:
            f0 = np.pad(f0, (0, t - len(f0)))
        return torch.from_numpy(out), torch.from_numpy(wav), sid, torch.from_numpy(f0[:t])


TEXT_ROUND = 16          # pad text to a multiple of this many symbols
WAV_ROUND = 32 * 256     # pad audio to a multiple of 32 frames (hop 256)


def _round_up(n, m):
    return ((n + m - 1) // m) * m


def collate(batch):
    """Pad to rounded sizes so cuDNN's autotuner sees a few dozen shapes
    instead of a new one almost every batch."""
    batch = sorted(batch, key=lambda b: b[1].size(0), reverse=True)
    x_len = torch.LongTensor([b[0].size(0) for b in batch])
    w_len = torch.LongTensor([b[1].size(0) for b in batch])
    x = torch.zeros(len(batch), _round_up(int(x_len.max()), TEXT_ROUND), dtype=torch.long)
    w = torch.zeros(len(batch), _round_up(int(w_len.max()), WAV_ROUND))
    for i, (ids, wav, *_) in enumerate(batch):
        x[i, :ids.size(0)] = ids
        w[i, :wav.size(0)] = wav
    sid = torch.LongTensor([b[2] for b in batch])
    if len(batch[0]) == 3:
        return x, x_len, w, w_len, sid
    f0 = torch.zeros(len(batch), w.size(1) // (WAV_ROUND // 32))
    for i, b in enumerate(batch):
        f0[i, :b[3].size(0)] = b[3]
    return x, x_len, w, w_len, sid, f0


class BucketSampler(Sampler):
    """Batches of similar-length utterances, so padding (wasted GPU work) stays low.
    Batches are formed by total audio frames, not a fixed count, so long clips
    get smaller batches and VRAM stays flat."""

    def __init__(self, lengths, max_frames_per_batch, max_batch=64, seed=0):
        self.lengths = lengths
        self.max_frames = max_frames_per_batch
        self.max_batch = max_batch
        self.seed = seed
        self.epoch = 0

    def _batches(self):
        rng = random.Random(self.seed + self.epoch)
        idx = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i])
        # small local shuffle so batches differ between epochs
        chunks = [idx[i:i + 512] for i in range(0, len(idx), 512)]
        for c in chunks:
            rng.shuffle(c)
            c.sort(key=lambda i: self.lengths[i])
        idx = [i for c in chunks for i in c]
        batches, cur, cur_max = [], [], 0
        for i in idx:
            l = self.lengths[i]
            new_max = max(cur_max, l)
            if cur and (new_max * (len(cur) + 1) > self.max_frames or len(cur) >= self.max_batch):
                batches.append(cur)
                cur, new_max = [], l
            cur.append(i)
            cur_max = new_max
        if cur:
            batches.append(cur)
        rng.shuffle(batches)
        return batches

    def __iter__(self):
        b = self._batches()
        self.epoch += 1
        return iter(b)

    def __len__(self):
        return len(self._batches())
