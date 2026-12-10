"""Hu Tao chain v2 on the new base: python make_hutao2.py <base ckpt>. Writes configs/hutao2_*.json.
Same recipe as the first chain (hutao_ft_a/ft_b/dec/prior/fm/ctx/fma), with:
  - the new base (LibriTTS-only, lr-decayed, decoder stage)
  - data/hutao_ft/train.txt = 8.1 h (her 424 real clips + teacher sets 1, 2 and lessons)
  - decoder stage: her real clips repeated 4x (brighter than teacher audio: k/t/s detail)."""
import json, sys
import torch
base = sys.argv[1]
S = torch.load(base, map_location="cpu", weights_only=False)["step"]
C = lambda n: json.load(open(f"configs/{n}.json"))
put = lambda n, c: json.dump(c, open(f"configs/{n}.json", "w"), indent=2)
steps = {"ft_a": 5000, "ft_b": 30000, "dec": 15000, "prior": 20000}
prev, s = base, S
for st in ("ft_a", "ft_b", "dec", "prior"):
    c = C(f"hutao_{st}"); s += steps[st]
    c["train"].update(init=prev, total_steps=s)
    if st == "dec":
        c["data"]["train_filelist"] = "F:/TTS/data/hutao_ft/train_dec_real4.txt"
    put(f"hutao2_{st}", c); prev = f"runs/hutao2_{st}/ckpt_{s}.pt"
for st, n in (("fm", 7000), ("ctx", 6000), ("fma", 20000)):
    c = C(f"hutao_{st}"); c.update(init=prev, total_steps=n); put(f"hutao2_{st}", c)
    prev = f"runs/hutao2_{st}/ckpt_{n}.pt"
L = open("data/hutao_ft/train.txt", encoding="utf-8").read().splitlines()
real = [l for l in L if "/wav/real/" in l]
open("data/hutao_ft/train_dec_real4.txt", "w", encoding="utf-8").write("\n".join(L + real * 3) + "\n")
print(f"base step {S}; prior ends {s}; real clips {len(real)} x4 in the decoder stage; final {prev}")
