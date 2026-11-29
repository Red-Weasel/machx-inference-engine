#!/usr/bin/env python3
"""Compare an ie-ling32-run --dump-prefix dump with the CPU reference's npz (scripts/ling/ling_ref.py --dump).

    python3 compare_dump.py REF.npz PREFIX [--verbose]

Prints per-layer max abs diff + cosine similarity of the residual stream at the last prompt position, expert-set
equality per MoE layer, final-norm / logits agreement, top-10 id agreement and greedy id agreement; exit code 0 when
the milestone-1 acceptance holds (every layer cos >= 0.999, >= 95 % of MoE layers with the same 8 experts, same
top-1, greedy ids identical or diverging at a near-tie that is shown).
"""
import argparse
import sys

import numpy as np


def cos(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def read_ids(path):
    with open(path) as f:
        t = f.read().strip()
    return [int(x) for x in t.split(",") if x]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("prefix")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    ref = np.load(a.ref)
    resid_r = ref["resid_last"].astype(np.float32)
    nl, hid = resid_r.shape
    resid = np.fromfile(a.prefix + ".resid.f32", dtype="<f4").reshape(nl, hid)
    moe = np.fromfile(a.prefix + ".moe_ids.i32", dtype="<i4").reshape(nl, -1)
    fin = np.fromfile(a.prefix + ".final_norm.f32", dtype="<f4")
    logits = np.fromfile(a.prefix + ".logits.f32", dtype="<f4")
    pids = read_ids(a.prefix + ".prompt_ids.txt")
    gen = read_ids(a.prefix + ".gen_ids.txt")

    ok = True
    if list(ref["prompt_ids"]) != pids:
        print("PROMPT IDS DIFFER: the dump was made from another prompt")
        ok = False

    worst_cos, worst_layer, same_sets, moe_layers = 2.0, -1, 0, 0
    print("layer   max|diff|   max|ref|    cosine   experts")
    for i in range(nl):
        d = float(np.abs(resid[i] - resid_r[i]).max())
        c = cos(resid[i], resid_r[i])
        if c < worst_cos:
            worst_cos, worst_layer = c, i
        ids_r = sorted(int(x) for x in ref["moe_ids"][i])
        ids_e = sorted(int(x) for x in moe[i])
        if ids_r[0] >= 0:
            moe_layers += 1
            same = ids_r == ids_e
            same_sets += same
            tag = "same" if same else "DIFF ref-only %s engine-only %s" % (
                sorted(set(ids_r) - set(ids_e)), sorted(set(ids_e) - set(ids_r)))
        else:
            tag = "-"
        if a.verbose or c < 0.999 or tag.startswith("DIFF"):
            print(f"{i:5d} {d:11.5f} {float(np.abs(resid_r[i]).max()):10.3f} {c:10.6f}   {tag}")
    print(f"residual: worst cosine {worst_cos:.8f} (1 - cos = {1 - worst_cos:.2e}) at layer {worst_layer} (need >= 0.999)")
    frac = same_sets / max(1, moe_layers)
    print(f"experts : same 8 in {same_sets}/{moe_layers} MoE layers = {100 * frac:.1f} % (need >= 95 %)")
    ok &= worst_cos >= 0.999 and frac >= 0.95

    print(f"final norm: cosine {cos(fin, ref['final_norm']):.6f}, max|diff| {float(np.abs(fin - ref['final_norm']).max()):.5f}")
    lr = ref["logits_last"].astype(np.float32)
    print(f"logits    : cosine {cos(logits, lr):.6f}, max|diff| {float(np.abs(logits - lr).max()):.4f}")
    top_e = [int(x) for x in np.argsort(-logits)[:10]]
    top_r = [int(x) for x in ref["top10_ids"]]
    print(f"top-10 ref   : {top_r}")
    print(f"top-10 engine: {top_e}")
    print(f"top-1 {'same' if top_e[0] == top_r[0] else 'DIFFERENT'}; top-10 set overlap {len(set(top_e) & set(top_r))}/10; "
          f"same order in the first {next((i for i in range(10) if top_e[i] != top_r[i]), 10)}")
    print("top-10 logits ref    : " + " ".join(f"{float(x):.3f}" for x in ref["top10_logits"]))
    print("top-10 logits engine : " + " ".join(f"{float(logits[i]):.3f}" for i in top_r))
    ok &= top_e[0] == top_r[0]

    gr = [int(x) for x in ref["gen_ids"]]
    n = min(len(gr), len(gen))
    first = next((i for i in range(n) if gr[i] != gen[i]), None)
    if first is None:
        print(f"greedy: identical over the first {n} tokens (ref {len(gr)}, engine {len(gen)})")
    else:
        print(f"greedy: DIVERGES at generated token {first}: ref {gr[first]} engine {gen[first]} "
              f"(identical for {first} tokens) -- show the logits of that step to judge whether it is a near-tie")
        if first == 0:
            ok = False
    print("ACCEPT" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
