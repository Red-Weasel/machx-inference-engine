# Flash-Next short-prefill wave experiment

`IE_Q4E_PF_HITS_FIRST` is **off by default**. `=1` separates resident experts from the following upload wave on
ring-enabled grouped prefills of 64–2047 rows at a nonzero position. The measured tool-return chunks are
eligible; full 2048-row cold-pipeline pieces are unchanged. The hypothesis is better compute/upload overlap,
not fewer uploaded bytes. An extra partial wave may cost more in launches than it saves.

`IE_Q4E_PF_RETAIN_FREQ=1` favors experts used by more input rows on the same short chunks.
It pins frequent residents, consumes low-demand misses first, and updates recency for experts still resident after the pass. The default is off.

## Two-card serving result

A greedy text conversation started at 42,569 tokens and then received three structured tool results.
The server read 1,231, 1,228 and 1,228 new tokens. All three runs used the same vision-enabled four-lane launch and produced identical reply bytes. Each enabled one experiment at most.

| Metric across the three continuations | Default | Split resident wave | Retain frequent experts |
|---|---:|---:|---:|
| Request prefill, ms | 2896.8 / 2962.3 / 3031.5 | 2926.5 / 2984.2 / 3025.5 | 2900.5 / 2955.7 / 3024.0 |
| Expert upload payload, GiB | 57.18 | 57.18 | 53.78 |
| Mixed waves | 144 | 0 | 139 |
| Total waves | 679 | 744 | 679 |
| Uploads beyond the initial misses | 0 | 0 | 0 |

Counters cover the six eligible stage forwards. Request times include the short trailing pieces.
Retaining frequent experts reduced submitted bytes by 5.9%. The median prefill changed by 6 ms over three tool results. Neither experiment has established a serving latency gain.
In a separate one-card check, all three configurations produced identical FP16 output logits after a 1,024-token continuation and after its 32 teacher-forced decode steps (993,280 bytes in each capture).

## CPU test

`qwen4exp_prefill_wave_test` is registered with CTest and `scripts/ci/host_tests.sh`. It checks 50,352 cache/wave
cases: default boundaries, resident reuse, exact-once uploads, refill fences and quarantined slots, plus 1,700 cases for frequency retention. CMake uses
`-UNDEBUG` so Release builds retain its assertions. It does not check GPU execution or numerical identity.

```sh
cmake --build build --target qwen4exp_prefill_wave_test
ctest --test-dir build -R '^qwen4exp_prefill_wave_test$' --output-on-failure
```

## Counters

`IE_Q4E_PREFILL_STATS=1` logs forward position, rows, stage wall time, initial resident jobs, uploaded experts,
submitted expert H2D MiB, host fill-submission time, waves and resident jobs sharing an upload fence. It adds no GPU waits.
`jobs - resident` is the initial-miss lower bound; compare it with `uploads` for redundant fills. The candidate
should eliminate mixed waves on eligible forwards without increasing uploads. Bytes are submitted payload,
not measured PCIe traffic; fill-submission time is not DMA time. Pipelined stage walls overlap and must not be summed.

## Serving comparison

Use the same binary, model, conversation and launch in both arms, changing only `IE_Q4E_PF_HITS_FIRST=0/1`:

```sh
IE_Q4E_PF_HITS_FIRST=0 IE_Q4E_PREFILL_STATS=1 build/src/ie serve "$FLASHNEXT_GGUF" \
  --gpus 2 --ctx 262000 --parallel 4 --slot-ctx 75000 --prefill-chunk 2048 \
  --thinking on --reasoning-effort xhigh --spec --spec-k 3 --port 8090
```

Replay the same long conversation and roughly 1,200-row tool returns in both arms. Record actual cached/new rows,
incremental TTFT and prefill time, subsequent decode rate and total turn latency; separate cold reads and warmup.
Use repeated, bracketed arms (A/B/B/A/A/B), comparable host load and page-cache state, and report per-run variation.
Check greedy reply identity, an image continuation and concurrent decoding; include a >=2048-row control.
Repeat timing without counters if logging is material. Keep the feature opt-in pending correctness and sustained
latency gains at the daily settings.

The optional `ie-qwen4exp-profile` mode `IE_PROFILE_TOOL_TURNS=N` measures synthetic 1024-token continuations
interleaved with 32 teacher-forced decode steps after its depth advance. `IE_PROFILE_TOOL_LOGITS=<file>` dumps
full logits after each prefill and decode tail for byte comparison. This one-card synthetic workload is diagnostic,
not a substitute for the two-card serving comparison; build the profiler from the same source as the engine.
