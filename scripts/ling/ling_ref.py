#!/usr/bin/env python3
"""CPU-only float32 reference ("oracle") for Ling-3.2-air, text-only, greedy.

    python3 ling_ref.py --model-dir /path/to/Ling-3.2-air --prompt "..."
    python3 ling_ref.py --model-dir /path/to/Ling-3.2-air --selftest

Use a Python environment with NumPy, CPU PyTorch, fla-core 0.6.0,
Transformers and tokenizers. For dependencies in a separate directory,
use the standard PYTHONPATH environment variable. Use only trusted model
folders: this script imports Python code from the supplied folder.

What is ORIGINAL code (imported, not re-derived)
  * modeling_bailing_moe_v3_vl.py from the model directory, imported as a module:
    BailingMoeV3Model.forward (embedding, causal mask, rotary embedding, the
    42-layer loop, final norm), BailingMoeV3DecoderLayer, the MLA attention,
    the KDA attention wrapper, RMSNorm, the router (BailingMoeV3Gate), the MoE
    block (forward + moe_infer) and the SwiGLU MLP.
  * transformers' DynamicCache as the KV / state cache.
  * fla (fla-core 0.6.0): fla.ops.kda.naive.naive_recurrent_kda and
    fla.ops.kda.gate.naive_kda_lowerbound_gate (fla's own torch references).
  * chat_template.jinja rendered through transformers' jinja compiler,
    tokenizer.json through `tokenizers`.

What is OWN code (kept minimal, all in this file / _cpu_stubs.py)
  * triton import stub (fla's kernels are Triton = CUDA only).
  * CPU bodies for the three fla Triton entry points the model calls:
      - ShortConvolution.forward      (causal depthwise conv + [N,D,W] state)
      - FusedRMSNormGated.forward     (rms-norm * weight * sigmoid(gate))
      - chunk_kda / fused_recurrent_kda -> l2norm + fla naive gate + fla naive recurrence
    each written line by line from the Triton kernel source (cited below).
  * safetensors header parsing + mmap, BF16 -> f32, FP8(e4m3fn) table decode
    and block-scale dequant, lazy per-expert loading with an LRU cache.
  * the greedy loop, hooks that record the dump, timing.

No GPU is used anywhere.  The model directory is only read.
"""
import argparse
import collections
import concurrent.futures
import glob
import importlib.util
import json
import os
import resource
import struct
import sys
import time
import types

# Parse first so help and argument errors work without optional dependencies.
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--raw", action="store_true", help="plain text tokens, no chat template")
    ap.add_argument("--think", action="store_true", help="enable_thinking=True in the template (default off)")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--dump", default=None)
    ap.add_argument("--model-dir", required=True, help="local Ling-3.2-air checkpoint directory")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--io-threads", type=int, default=8, help="threads reading/dequantising routed experts")
    ap.add_argument("--expert-cache-gb", type=float, default=8.0)
    ap.add_argument("--check-cache", action="store_true",
                    help="after generating, recompute the last step in ONE uncached pass and compare logits")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if not args.selftest and args.prompt is None:
        ap.error("--prompt is required (unless using --selftest)")
    args.model_dir = os.path.abspath(os.path.expanduser(args.model_dir))
    if not os.path.isdir(args.model_dir):
        ap.error(f"--model-dir is not a directory: {args.model_dir}")
    return args


cli_args = parse_args() if __name__ == "__main__" else None
sys.dont_write_bytecode = True  # never write __pycache__ into the (read-only) model dir
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from _cpu_stubs import install_triton_stub, no_torch_compile  # noqa: E402

TRITON_STUBBED = install_triton_stub()
with no_torch_compile():
    from fla.modules import FusedRMSNormGated, ShortConvolution
    from fla.ops.kda.gate import naive_kda_lowerbound_gate
    from fla.ops.kda.naive import naive_chunk_kda, naive_recurrent_kda

STOP_IDS = (156892, 156895)  # <|endoftext|>, <|role_end|>
FP8_BLOCK = 128


# --------------------------------------------------------------------------
# float8_e4m3fn  (own code)
# --------------------------------------------------------------------------
def build_e4m3_table() -> np.ndarray:
    """256-entry decode table for float8_e4m3fn.

    bit 7 sign | bits 6..3 exponent (bias 7) | bits 2..0 mantissa.
    exponent 0  -> subnormal: (m/8) * 2^-6
    otherwise   -> (1 + m/8) * 2^(e-7)
    e4m3*fn*: no infinities; only 0x7F and 0xFF are NaN, so e=15 is an ordinary
    binade (max finite = 0x7E = 1.75 * 2^8 = 448).
    """
    t = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if b & 0x80 else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if (b & 0x7F) == 0x7F:
            v = float("nan")
        elif e == 0:
            v = (m / 8.0) * 2.0 ** -6
        else:
            v = (1.0 + m / 8.0) * 2.0 ** (e - 7)
        t[b] = s * v
    return t


E4M3 = build_e4m3_table()


def check_e4m3_table(verbose=False):
    exp = {
        0x00: 0.0, 0x01: 2.0 ** -9, 0x07: 7 * 2.0 ** -9, 0x08: 2.0 ** -6, 0x30: 0.5, 0x38: 1.0,
        0x39: 1.125, 0x40: 2.0, 0x7E: 448.0, 0xB8: -1.0, 0xFE: -448.0, 0x81: -(2.0 ** -9),
    }
    for b, v in exp.items():
        assert E4M3[b] == np.float32(v), (hex(b), E4M3[b], v)
    assert np.isnan(E4M3[0x7F]) and np.isnan(E4M3[0xFF]) and np.isnan(E4M3).sum() == 2
    assert np.signbit(E4M3[0x80]) and E4M3[0x80] == 0.0
    msg = "e4m3 table: 12 spot values + NaN codes OK"
    try:  # independent cross-check against torch's own CPU cast, if this build has it
        ref = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32).numpy()
        same = (ref == E4M3) | (np.isnan(ref) & np.isnan(E4M3))
        assert same.all(), np.nonzero(~same)
        msg += "; all 256 codes equal torch.float8_e4m3fn -> float32"
    except (AttributeError, RuntimeError, TypeError) as e:  # pragma: no cover
        msg += f"; torch cross-check unavailable ({type(e).__name__})"
    if verbose:
        print(msg)
    return msg


def dequant_fp8(codes: np.ndarray, scale_inv: np.ndarray) -> torch.Tensor:
    """W[n,k] = e4m3(codes[n,k]) * scale_inv[n//128, k//128]   (hypothesis (a))."""
    n, k = codes.shape
    assert scale_inv.shape == (-(-n // FP8_BLOCK), -(-k // FP8_BLOCK)), (codes.shape, scale_inv.shape)
    w = torch.from_numpy(E4M3.take(codes))  # float32 [n,k]
    s = torch.from_numpy(np.array(scale_inv, dtype=np.float32))
    s = s.repeat_interleave(FP8_BLOCK, 0)[:n].repeat_interleave(FP8_BLOCK, 1)[:, :k]
    w.mul_(s)
    if not bool(torch.isfinite(w).all()):
        raise ValueError("non-finite value after FP8 dequant (NaN code 0x7F/0xFF present?)")
    return w


# --------------------------------------------------------------------------
# safetensors shards, read lazily by header offsets  (own code)
# --------------------------------------------------------------------------
class Shards:
    """Header index over the 13 shards; tensors are fetched one at a time with
    os.pread(offset, size) (thread-safe, and unlike np.memmap the page cache
    pages are not charged to this process' RSS)."""

    def __init__(self, model_dir):
        self.index = {}
        self.maps = []
        for path in sorted(glob.glob(os.path.join(model_dir, "model-*.safetensors"))):
            with open(path, "rb") as fh:
                (hlen,) = struct.unpack("<Q", fh.read(8))
                header = json.loads(fh.read(hlen))
            mm = (os.open(path, os.O_RDONLY), 8 + hlen)
            self.maps.append(mm)
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                a, b = meta["data_offsets"]
                self.index[name] = (mm, meta["dtype"], tuple(meta["shape"]), a, b)
        assert len(self.maps) == 13, f"expected 13 shards, found {len(self.maps)}"

    def __contains__(self, name):
        return name in self.index

    def meta(self, name):
        _, dtype, shape, _, _ = self.index[name]
        return dtype, shape

    def raw(self, name):
        (fd, base), dtype, shape, a, b = self.index[name]
        buf = os.pread(fd, b - a, base + a)
        assert len(buf) == b - a, f"short read for {name}"
        return buf, dtype, shape

    def get(self, name) -> torch.Tensor:
        """Any tensor as float32 (FP8 dequantised with its sibling *_scale_inv)."""
        buf, dtype, shape = self.raw(name)
        if dtype == "F32":
            return torch.from_numpy(np.frombuffer(buf, dtype="<f4").reshape(shape).copy())  # copy: own the memory
        if dtype == "BF16":
            bits = torch.from_numpy(np.frombuffer(buf, dtype="<i2").reshape(shape).copy())
            return bits.view(torch.bfloat16).to(torch.float32)
        if dtype == "F8_E4M3":
            sbuf, sdtype, sshape = self.raw(name + "_scale_inv")
            assert sdtype == "F32"
            scale = np.frombuffer(sbuf, dtype="<f4").reshape(sshape)
            return dequant_fp8(np.frombuffer(buf, dtype=np.uint8).reshape(shape), scale)
        raise ValueError(f"{name}: unsupported dtype {dtype}")


# --------------------------------------------------------------------------
# CPU bodies for the fla Triton entry points  (own code, from kernel source)
# --------------------------------------------------------------------------
class CPUShortConvolution(ShortConvolution):
    """fla ShortConvolution (same parameters / attributes), CPU forward.

    Source followed: fla/modules/causal_conv1d/ops.py `causal_conv1d_update_kernel`
    (l.368-444): cache is [N, D, W] = the last W inputs, newest at index W-1;
    it is shifted left by one, x is written at W-1, y[d] = sum_w cache[d,w] *
    weight[d,w], then y = y*sigmoid(y) for activation 'silu'.  For T>1 this is
    the ordinary causal depthwise cross-correlation with the cache as left
    context (zeros when there is none).
    """

    def forward(self, x, residual=None, mask=None, cache=None, output_final_state=False,
                cu_seqlens=None, **kwargs):
        assert residual is None and mask is None and cu_seqlens is None, "not needed for this reference"
        B, T, D = x.shape
        W = self.kernel_size[0]
        if cache is None:
            cache = x.new_zeros(B, D, W)
        ctx = torch.cat([cache[:, :, 1:].to(x.dtype), x.transpose(1, 2)], dim=-1)  # [B, D, W-1+T]
        y = F.conv1d(ctx, self.weight, self.bias, groups=D).transpose(1, 2)  # [B, T, D]
        if self.activation is not None:
            assert self.activation in ("silu", "swish"), self.activation
            y = y * torch.sigmoid(y)
        return y, (ctx[:, :, -W:].contiguous() if output_final_state else None)


class CPURMSNormGated(FusedRMSNormGated):
    """fla FusedRMSNormGated (same parameters), CPU forward.

    Source followed: fla/modules/norm/fused_norm_gate.py `layer_norm_gated_fwd_kernel`
    (l.75-101, IS_RMS_NORM branch): var = sum(x*x)/D; rstd = 1/sqrt(var + eps);
    y = x*rstd*w (+b); 'sigmoid': y *= sigmoid(g); 'swish'/'silu': y *= g*sigmoid(g).
    """

    def forward(self, x, g, residual=None, prenorm=False, residual_in_fp32=False):
        assert residual is None and not prenorm
        xf, gf = x.float(), g.float()
        rstd = 1.0 / torch.sqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        y = xf * rstd
        if getattr(self, "weight", None) is not None:
            y = y * self.weight
        if getattr(self, "bias", None) is not None:
            y = y + self.bias
        if self.activation == "sigmoid":
            y = y * torch.sigmoid(gf)
        else:
            y = y * gf * torch.sigmoid(gf)
        return y.to(x.dtype)


def kda_cpu(q, k, v, g, beta, A_log=None, dt_bias=None, scale=None, initial_state=None,
            output_final_state=False, use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
            safe_gate=False, lower_bound=None, cu_seqlens=None, **kwargs):
    """Drop-in for BOTH fla.ops.kda.fused_recurrent_kda and fla.ops.kda.chunk_kda.

    Source followed: fla/ops/kda/fused_recurrent.py `fused_recurrent_kda_fwd_kernel`
      l.143-146  q = q / sqrt(sum(q*q) + 1e-6); same for k      (own 2 lines below)
      l.147      q *= scale, scale = K**-0.5 (wrapper l.463)     (inside fla naive)
      l.149-156  g = lower_bound * sigmoid(exp(A_log[h]) * (g + dt_bias[h,:]))
                                                                  (fla naive_kda_lowerbound_gate)
      l.159-182  S *= exp(g)[:,None]; v -= sum_k S*k; v *= beta; S += k (x) v; o = sum_k S*q
                                                                  (fla naive_recurrent_kda)
    chunk_kda is the same operator computed chunk-wise (fla/ops/kda/chunk.py:
    l2norm_fwd eps 1e-6 l.57-59; same lower-bound gate, docstring l.293-296), so
    one exact recurrence serves both sequence-length branches of the model.
    """
    assert cu_seqlens is None and not kwargs, kwargs
    assert use_gate_in_kernel and lower_bound is not None, "Ling config: gate in kernel with lower_bound"
    q, k = q.float(), k.float()
    if use_qk_l2norm_in_kernel:
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    g = naive_kda_lowerbound_gate(g, A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound)
    return naive_recurrent_kda(q=q, k=k, v=v, g=g, beta=beta, scale=scale,
                               initial_state=initial_state, output_final_state=output_final_state)


# --------------------------------------------------------------------------
# import the original modeling file  (own glue)
# --------------------------------------------------------------------------
def import_original(model_dir):
    pkg = types.ModuleType("ling_hf")
    pkg.__path__ = [model_dir]
    sys.modules["ling_hf"] = pkg
    mods = {}
    with no_torch_compile():
        for name in ("configuration_bailing_moe_v3_vl", "modeling_bailing_moe_v3_vl"):
            spec = importlib.util.spec_from_file_location(f"ling_hf.{name}", os.path.join(model_dir, name + ".py"))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            mods[name] = mod
    C, M = mods["configuration_bailing_moe_v3_vl"], mods["modeling_bailing_moe_v3_vl"]
    # CUDA-only pieces -> CPU bodies (see classes above).  Everything else in M is untouched.
    M.ShortConvolution = CPUShortConvolution
    M.FusedRMSNormGated = CPURMSNormGated
    M.fused_recurrent_kda = kda_cpu
    M.chunk_kda = kda_cpu
    return C, M


class no_param_init:
    """Skip random init of freshly constructed layers (weights are assigned right after)."""

    def __enter__(self):
        self._saved = [(c, c.reset_parameters) for c in (nn.Linear, nn.Embedding)]
        for c, _ in self._saved:
            c.reset_parameters = lambda self: None

    def __exit__(self, *exc):
        for c, f in self._saved:
            c.reset_parameters = f
        return False


# --------------------------------------------------------------------------
# lazy MoE experts  (own code)
# --------------------------------------------------------------------------
class ExpertPool:
    """LRU of dequantised experts (each a real M.BailingMoeV3MLP, ~23.6 MB f32)."""

    def __init__(self, M, cfg, shards, max_bytes, threads):
        self.M, self.cfg, self.shards = M, cfg, shards
        self.bytes_per = 3 * cfg.moe_intermediate_size * cfg.hidden_size * 4
        self.capacity = max(64, int(max_bytes // self.bytes_per))
        self.lru = collections.OrderedDict()
        self.pending = {}
        self.exe = concurrent.futures.ThreadPoolExecutor(max_workers=threads)
        self.loads = 0
        self.hits = 0

    def _read(self, layer, e):
        pre = f"model.layers.{layer}.mlp.experts.{e}."
        return [self.shards.get(pre + p + ".weight") for p in ("gate_proj", "up_proj", "down_proj")]

    def prefetch(self, layer, ids):
        for e in ids:
            key = (layer, int(e))
            if key not in self.lru and key not in self.pending:
                self.pending[key] = self.exe.submit(self._read, *key)

    def get(self, layer, e, limit):
        key = (layer, int(e))
        mlp = self.lru.get(key)
        if mlp is not None:
            self.lru.move_to_end(key)
            self.hits += 1
            return mlp
        fut = self.pending.pop(key, None)
        gate_w, up_w, down_w = fut.result() if fut is not None else self._read(*key)
        with no_param_init():
            mlp = self.M.BailingMoeV3MLP(config=self.cfg, intermediate_size=self.cfg.moe_intermediate_size,
                                         swiglu_limit=limit)
        for lin, w in ((mlp.gate_proj, gate_w), (mlp.up_proj, up_w), (mlp.down_proj, down_w)):
            assert lin.weight.shape == w.shape
            lin.weight = nn.Parameter(w, requires_grad=False)
        mlp.eval()
        self.lru[key] = mlp
        self.loads += 1
        while len(self.lru) > self.capacity:
            self.lru.popitem(last=False)
        return mlp


class LazyExperts:
    """Stands in for `nn.ModuleList` of 512 experts inside the ORIGINAL
    BailingMoeV3SparseMoeBlock; its moe_infer only uses len() and [i]."""

    pool = None  # set before the model is built

    def __init__(self, n, limit):
        self.n, self.limit, self.layer = n, limit, None

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return self.pool.get(self.layer, i, self.limit)


# --------------------------------------------------------------------------
# build + load  (own code)
# --------------------------------------------------------------------------
def build_model(args):
    t0 = time.time()
    C, M = import_original(args.model_dir)
    with open(os.path.join(args.model_dir, "config.json")) as fh:
        full_cfg = json.load(fh)
    text_cfg = dict(full_cfg["text_config"])
    # MTP layer (index 42) is never run in generation (M: `if mtp_layers and
    # output_mtp_hidden_states`); do not build it.
    text_cfg["num_nextn_predict_layers"] = 0
    cfg = C.BailingMoeV3Config(**text_cfg)
    shards = Shards(args.model_dir)

    LazyExperts.pool = ExpertPool(M, cfg, shards, args.expert_cache_gb * 2 ** 30, args.io_threads)

    def lazy_setup(self):  # replaces only the eager construction of 512 nn.Linear triples
        self.experts = LazyExperts(self.config.num_experts, self.expert_swiglu_limit)

    M.BailingMoeV3SparseMoeBlock._setup_experts = lazy_setup
    M.BailingMoeV3Model.post_init = lambda self: None  # no random init pass over ~14 GB
    with no_param_init():
        model = M.BailingMoeV3Model(cfg)
    model.eval()
    # Causal mask.  PreTrainedModel.__init__ resolves config._attn_implementation to
    # "sdpa" (M:1697 `_supports_sdpa = True`), so M:1797 sets _use_sdpa and M:1883 calls
    # `_prepare_4d_causal_attention_mask_for_sdpa`, which returns None for a full
    # prompt (it assumes the caller uses SDPA with is_causal).  But the MLA layer
    # always calls `eager_attention_forward` (M:1208), which only masks if given a
    # mask -> a multi-token pass would be NON-causal in the 7 MLA layers, and would
    # disagree with token-by-token decoding.  Select the model's own eager branch
    # (M:1890 `_prepare_4d_causal_attention_mask`), which builds the 4-D causal mask.
    attn_impl_default = cfg._attn_implementation
    model._use_sdpa = False
    model._use_flash_attention_2 = False

    used = set()
    n_fp8 = 0
    for name, p in model.named_parameters():
        key = "model." + name
        if key not in shards:
            raise KeyError(f"parameter {name} has no tensor in the checkpoint")
        dtype, _ = shards.meta(key)
        w = shards.get(key)
        if tuple(w.shape) != tuple(p.shape):
            raise ValueError(f"{key}: checkpoint {tuple(w.shape)} vs module {tuple(p.shape)}")
        p.requires_grad_(False)
        p.data = w
        used.add(key)
        if dtype == "F8_E4M3":
            n_fp8 += 1
            used.add(key + "_scale_inv")
    for i, layer in enumerate(model.layers):
        if isinstance(layer.mlp, M.BailingMoeV3SparseMoeBlock):
            layer.mlp.experts.layer = i
    lm_head = shards.get("lm_head.weight")
    used.add("lm_head.weight")

    # strict accounting: everything not loaded must be vision, MTP (layer 42) or a lazy expert
    left = collections.Counter()
    for key in shards.index:
        if key in used:
            continue
        if key.startswith("model.layers.42."):
            left["MTP layer 42 (unused in generation)"] += 1
        elif ".mlp.experts." in key:
            left["routed experts (lazy)"] += 1
        elif "visual" in key or "linear_proj" in key:
            left["vision tower / projector (out of scope)"] += 1
        else:
            raise RuntimeError(f"checkpoint tensor not consumed and not accounted for: {key}")
    info = {
        "load_s": time.time() - t0,
        "attn_impl_default": attn_impl_default,
        "params_loaded": len(used),
        "dense_fp8_mats": n_fp8,
        "unloaded": dict(left),
        "kinds": [("MLA" if l.attention_layer_type == "attention" else "KDA") for l in model.layers],
    }
    return C, M, cfg, model, lm_head, shards, info


# --------------------------------------------------------------------------
# prompt  (original template + tokenizer)
# --------------------------------------------------------------------------
def encode_prompt(args):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(args.model_dir, "tokenizer.json"))
    if args.raw:
        text = args.prompt
    else:
        from transformers.utils.chat_template_utils import _compile_jinja_template
        with open(os.path.join(args.model_dir, "chat_template.jinja")) as fh:
            template = _compile_jinja_template(fh.read())
        text = template.render(messages=[{"role": "user", "content": args.prompt}],
                               add_generation_prompt=True, enable_thinking=args.think)
    ids = tok.encode(text, add_special_tokens=False).ids
    return tok, text, ids


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
@torch.no_grad()
def run(args):
    torch.set_num_threads(args.threads)
    print(check_e4m3_table())
    assert not torch.cuda.is_available() or os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    tok, text, ids = encode_prompt(args)
    print(f"prompt text : {text!r}")
    print(f"prompt ids  : {ids}  (n={len(ids)})")

    C, M, cfg, model, lm_head, shards, info = build_model(args)
    print(f"model built + dense weights dequantised to f32 in {info['load_s']:.1f}s; "
          f"{info['params_loaded']} tensors loaded ({info['dense_fp8_mats']} FP8 matrices); "
          f"not loaded: {info['unloaded']}")
    print(f"attention mask: transformers resolved _attn_implementation={info['attn_impl_default']!r}; "
          f"forced the model's eager 4-D causal-mask branch (see build_model)")
    pool = LazyExperts.pool

    from transformers.cache_utils import DynamicCache
    cache = DynamicCache()

    rec = {"resid": {}, "moe": {}}
    recording = [True]

    def layer_hook(idx):
        def hook(mod, inp, out):
            if recording[0]:
                rec["resid"][idx] = out[0][0, -1].detach().float().clone()
        return hook

    def gate_hook(idx):
        def hook(mod, inp, out):
            topk_idx, topk_w, _ = out
            pool.prefetch(idx, torch.unique(topk_idx).tolist())  # speed only
            if recording[0]:
                rec["moe"][idx] = (topk_idx[-1].clone(), topk_w[-1].float().clone())
        return hook

    for i, layer in enumerate(model.layers):
        layer.register_forward_hook(layer_hook(i))
        if isinstance(layer.mlp, M.BailingMoeV3SparseMoeBlock):
            layer.mlp.gate.register_forward_hook(gate_hook(i))

    def step(tokens, past):
        """ORIGINAL BailingMoeV3Model.forward.  position_ids/cache_position are
        passed explicitly, as the VL wrapper does (plain 0..n-1 for text)."""
        pos = torch.arange(past, past + len(tokens), dtype=torch.long)
        out = model(input_ids=torch.tensor([tokens], dtype=torch.long), position_ids=pos[None],
                    cache_position=pos, past_key_values=cache, use_cache=True, return_dict=True)
        h = out.last_hidden_state[0, -1].float()
        return h, F.linear(h, lm_head)

    t0 = time.time()
    h_final, logits = step(ids, 0)
    t_prompt = time.time() - t0
    recording[0] = False

    n_layers = len(model.layers)
    resid = torch.stack([rec["resid"][i] for i in range(n_layers)]).numpy()
    moe_ids = np.full((n_layers, cfg.num_experts_per_tok), -1, dtype=np.int32)
    moe_w = np.zeros((n_layers, cfg.num_experts_per_tok), dtype=np.float32)
    for i, (e, w) in rec["moe"].items():
        moe_ids[i], moe_w[i] = e.numpy(), w.numpy()
    top = torch.topk(logits, 10)
    print(f"prompt pass : {t_prompt:.1f}s for {len(ids)} tokens ({t_prompt / len(ids):.2f} s/token, "
          f"{pool.loads} expert loads)")
    print("top-10 next tokens at last prompt position:")
    for v, i in zip(top.values.tolist(), top.indices.tolist()):
        print(f"   {i:>7d}  {v:10.4f}  {tok.decode([i], skip_special_tokens=False)!r}")

    gen, step_s = [], []
    nxt = int(torch.argmax(logits))
    past = len(ids)
    lg = logits
    gen_top_ids, gen_top_logits = [], []                         # top-5 of every generated step (near-tie checks)
    for n in range(args.max_new):
        gen.append(nxt)
        t5 = torch.topk(lg, 5)
        gen_top_ids.append(t5.indices.tolist())
        gen_top_logits.append(t5.values.tolist())
        if nxt in STOP_IDS or n == args.max_new - 1:
            break
        t1 = time.time()
        _, lg = step([nxt], past)
        step_s.append(time.time() - t1)
        past += 1
        nxt = int(torch.argmax(lg))

    out_text = tok.decode(gen, skip_special_tokens=False)
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    print(f"generated ids : {gen}")
    print(f"generated text: {out_text!r}")
    if step_s:
        print(f"decode speed  : {sum(step_s) / len(step_s):.2f} s/token mean over {len(step_s)} steps "
              f"(min {min(step_s):.2f}, max {max(step_s):.2f})")
    print(f"experts       : {pool.loads} loaded from disk, {pool.hits} cache hits, "
          f"cache capacity {pool.capacity} experts")
    print(f"peak RSS      : {peak_gb:.1f} GiB   threads={args.threads}")

    if args.check_cache and len(gen) > 1:
        # same ORIGINAL forward, fresh cache, whole sequence at once: must reproduce the
        # logits that the token-by-token (conv state / KDA state / MLA KV) path produced.
        cache = DynamicCache()
        seq = ids + gen[:-1]
        _, lg_full = step(seq, 0)
        print(f"cache check   : one-pass over {len(seq)} tokens vs stepwise: max|dlogit|="
              f"{float((lg_full - lg).abs().max()):.3e}, argmax {int(lg_full.argmax())} vs {int(lg.argmax())}"
              f" ({'KDA chunk branch (T>64)' if len(seq) > 64 else 'KDA recurrent branch (T<=64)'})")

    if args.dump:
        os.makedirs(os.path.dirname(os.path.abspath(args.dump)), exist_ok=True)
        np.savez(
            args.dump,
            prompt_ids=np.asarray(ids, dtype=np.int32),
            resid_last=resid.astype(np.float32),                 # [42, 2560] after layer L, last prompt pos
            moe_ids=moe_ids,                                     # [42, 8], -1 on dense-FFN layers 0-1
            moe_weights=moe_w,                                   # [42, 8], already x2.5, router order
            final_norm=h_final.numpy().astype(np.float32),       # [2560] after model.norm
            top10_ids=top.indices.numpy().astype(np.int32),
            top10_logits=top.values.numpy().astype(np.float32),
            logits_last=logits.numpy().astype(np.float32),       # extra: full [157184]
            gen_ids=np.asarray(gen, dtype=np.int32),
            gen_top5_ids=np.asarray(gen_top_ids, dtype=np.int32),          # extra: [len(gen), 5]
            gen_top5_logits=np.asarray(gen_top_logits, dtype=np.float32),
            layer_kind=np.asarray(info["kinds"]),                # extra: 'KDA' / 'MLA' per layer
            prompt_text=np.asarray(text),
            gen_text=np.asarray(out_text),
        )
        print(f"dump written  : {args.dump}")


# --------------------------------------------------------------------------
# self-test of the own-code pieces (no model weights except one FP8 statistic)
# --------------------------------------------------------------------------
@torch.no_grad()
def selftest(args):
    print(check_e4m3_table())
    torch.manual_seed(0)
    # conv: token-by-token with state == whole sequence == F.conv1d with left zero pad
    D, W, T = 16, 4, 9
    conv = CPUShortConvolution(hidden_size=D, kernel_size=W, activation="silu")
    x = torch.randn(1, T, D)
    full, st_full = conv(x=x, cache=None, output_final_state=True)
    ref = F.conv1d(F.pad(x.transpose(1, 2), (W - 1, 0)), conv.weight, groups=D)
    ref = (ref * torch.sigmoid(ref)).transpose(1, 2)
    outs, st = [], None
    for t in range(T):
        y, st = conv(x=x[:, t:t + 1], cache=st, output_final_state=True)
        outs.append(y)
    print(f"conv  : |full-ref|={float((full - ref).abs().max()):.2e}  "
          f"|stepwise-full|={float((torch.cat(outs, 1) - full).abs().max()):.2e}  "
          f"|state diff|={float((st - st_full).abs().max()):.2e}  state shape {tuple(st.shape)}")
    # KDA: one-shot == token-by-token with carried state; and == fla's naive *chunk* form
    B, T, H, K = 1, 128, 4, 16
    q, k, v, f = (torch.randn(B, T, H, K) for _ in range(4))
    beta = torch.rand(B, T, H)
    A_log, dt_bias = torch.randn(H) * 0.3, torch.randn(H * K)
    kw = dict(A_log=A_log, dt_bias=dt_bias, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
              lower_bound=-5.0, output_final_state=True)
    o, S = kda_cpu(q, k, v, f, beta, **kw)
    outs, st = [], None
    for t in range(T):
        ot, st = kda_cpu(q[:, t:t + 1], k[:, t:t + 1], v[:, t:t + 1], f[:, t:t + 1], beta[:, t:t + 1],
                         initial_state=st, **kw)
        outs.append(ot)
    qn = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
    kn = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    g = naive_kda_lowerbound_gate(f, A_log=A_log, dt_bias=dt_bias, lower_bound=-5.0)
    oc, Sc = naive_chunk_kda(qn, kn, v, g, beta, output_final_state=True, chunk_size=64)
    print(f"kda   : |stepwise-oneshot|={float((torch.cat(outs, 1) - o).abs().max()):.2e}  "
          f"|fla naive_chunk - fla naive_recurrent|={float((oc - o).abs().max()):.2e} "
          f"(state {float((Sc - S).abs().max()):.2e})  gate range [{float(g.min()):.3f}, {float(g.max()):.3f}]")
    # FP8 data statistics for hypothesis (a)
    shards = Shards(args.model_dir)
    for name in ("model.layers.0.attention.q_proj.weight", "model.layers.5.attention.kv_a_proj_with_mqa.weight",
                 "model.layers.20.mlp.experts.7.down_proj.weight"):
        buf, dtype, shape = shards.raw(name)
        sbuf, _, sshape = shards.raw(name + "_scale_inv")
        codes = np.frombuffer(buf, dtype=np.uint8).reshape(shape)
        scale = np.frombuffer(sbuf, dtype="<f4").reshape(sshape)
        dec = np.abs(E4M3.take(codes))
        n, k_ = shape
        blk_max = np.zeros(sshape, dtype=np.float32)
        for i in range(sshape[0]):
            for j in range(sshape[1]):
                blk_max[i, j] = dec[i * 128:(i + 1) * 128, j * 128:(j + 1) * 128].max()
        w = dequant_fp8(codes, scale)
        print(f"fp8   : {name} {dtype}{list(shape)} scale{list(sshape)}: per-block max|code value| "
              f"min {blk_max.min():.0f} / median {np.median(blk_max):.0f} / max {blk_max.max():.0f} (448 = e4m3 max); "
              f"scale_inv in [{scale.min():.3e}, {scale.max():.3e}]; "
              f"code*scale: rms {float(w.pow(2).mean().sqrt()):.4f} max|W| {float(w.abs().max()):.4f}; "
              f"code/scale would give max|W| {float((dec / np.repeat(np.repeat(scale, 128, 0)[:n], 128, 1)[:, :k_]).max()):.3e}")


if __name__ == "__main__":
    if cli_args.selftest:
        selftest(cli_args)
    else:
        run(cli_args)
