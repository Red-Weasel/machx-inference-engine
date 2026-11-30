# Qwen27 TP2 exact projection (non-default experiment)

Normal server dispatch is unchanged. The experiment requires **both** `IE_QWEN35_ROWS_EXACT_XMX=1` and literal `IE_QWEN35_ROWS_S8_MIN=0`. Only already-eligible grouped/rows Q8 single products use XMX. Within that arm, FFN gate/up **single** (K=5120, N=8704) and down (K=8704, N=5120) use paired XMX for T=9..16. Other eligible products use the original XMX leaf. Dual launches, solo verification, head and prefill retain their existing paths. `IE_QWEN35_ROWS_XMX_PAIRED=0` selects the original leaf for all eligible shapes; this switch alone never enables XMX.

## Two short server pairs

Restart the **server** for each arm. Use the same TP2 launch, strict decoding settings, prompts and cache priming, and reverse order for the second pair. The wrapper changes only the projection environment and executes the supplied command:

```sh
export IE_QWEN35_ROWS_PROJECTION_STATS=1
sh tools/q27_projection_arm.sh --projection-arm xmx-single -- <server-command> ...  # A: original XMX
sh tools/q27_projection_arm.sh --projection-arm xmx -- <server-command> ...         # B: pair eligible FFN only
```

Run the observer separately. A short R12 target is four overlapping lanes with `--spec --spec-k 3`, `IE_QWEN35_ROUND_LANES=4`, grouped rounds enabled, and prompts short enough for the context budget. Compare per-slot hashes as well as throughput. `--projection-arm dp4a` remains available as a separate control; it is not the old-XMX arm.

On normal shutdown, inspect `[q27-projection]` on stderr. `xmx=` is **all XMX submissions**, `paired=` is its subset; old-leaf hits are `xmx - paired`. Look on each card for the same shape and actual T: `paired=0` in A; `paired=xmx>0` on eligible FFN bins in B. Non-FFN bins and T<=8 must stay `paired=0`. Do not add `paired` to `total`. These are counts at the single-product boundary, not kernel timings. Leave stats unset for uninstrumented timing. No replay or scheduler relaxations are needed.

## Minimal streamed regression

`build/tools/ie-q8-exact-projection --paired-r12` checks old and paired FFN gate/down bytes against independently quantized single rows at T=9..16, including a guard after the last output row. It times **only R12** over five disjoint resident weight/scale planes per shape (~226 MiB), with the same quantize producer, untimed warmup and eleven interleaved measurements per arm. Compare median chain µs and the separate projection event times. Use byte identity as the correctness gate; no device-specific timing threshold is enforced.

For broader investigation, `--stream-r12` compares DP4A against the intended exact-XMX leaf (paired only for the two FFN shapes); `--hot-r12` uses the same sweep with one reused plane. No arguments checks every eligible width and includes oneDNN error counts. The tool calls leaves directly, independent of server environment. Reported GB/s is logical weight payload, not measured DRAM traffic. The benchmark is an explicit target (`ie_q8_exact_projection`), not part of the default build.
