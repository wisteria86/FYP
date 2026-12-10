"""Put a polished decoder into a full (fma) checkpoint.
  python splice_dec.py <dec ckpt> <full ckpt> <out ckpt>"""
import sys, torch
src = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["g"]
ck = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
ks = [k for k in ck["g"] if k.startswith("dec.")]
assert ks and all(k in src for k in ks)
for k in ks:
    ck["g"][k] = src[k]
ck.pop("opt", None)
torch.save(ck, sys.argv[3]); print(f"spliced {len(ks)} decoder tensors -> {sys.argv[3]}")
