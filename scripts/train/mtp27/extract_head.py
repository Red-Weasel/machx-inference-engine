#!/usr/bin/env python3
"""Qwen3.8-27B draft head (blk.64 + nextn) and the shared embedding / output head out of a GGUF, as .npy (fp16 matrices
in [out, in] order, fp32 norms).  System python with gguf-py:
    python3 extract_head.py <model.gguf> <out_dir>
"""
import os, sys
import numpy as np
import gguf
from gguf import quants

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
r = gguf.GGUFReader(src)
want = {'output.weight', 'token_embd.weight', 'output_norm.weight'}
for t in r.tensors:
    if not (t.name.startswith('blk.64.') or t.name in want):
        continue
    if t.tensor_type.name in ('F32', 'F16'):
        a = np.asarray(t.data)
    else:
        a = quants.dequantize(np.asarray(t.data), t.tensor_type)
    shape = [int(x) for x in reversed(t.shape)]          # gguf dims are [in, out]; rows = out
    a = a.reshape(shape)
    a = a.astype(np.float32 if a.ndim == 1 else np.float16)
    np.save(os.path.join(out, t.name + '.npy'), a)
    print(t.name, a.shape, a.dtype, t.tensor_type.name, flush=True)
