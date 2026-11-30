# Inkling 2 Mini: serving throughput and prefix reuse

Review of the fixed three-pass RL+Best Mini checkpoint on two Intel Arc Pro B70s. Tests used a dedicated OpenAI-compatible server at 8K context, four short text prompts and 160 greedy completion tokens per request (including reasoning). First warm-up excluded. These are operating points, not broad quality or maximum-context tests.

| Serving configuration | One request, end to end | One request, decode only | Four concurrent requests, end to end |
|---|---:|---:|---:|
| `--gpus 2 --parallel 1` (tensor parallel) | 78.4 tok/s | 81.1 tok/s | — |
| `--gpus 2 --parallel 4 --slot-ctx 8192` (replicas) | 58.1 tok/s | 61.0 tok/s | 169.6–191.1 tok/s **aggregate** |

The two modes use different KV precision. Three of the four message digests matched across solo and concurrent replica runs; the fourth differed. The rates do not imply equivalent output across configurations.

## Where time was lost

On branching follow-ups, card and slot selection compare the number of matching prompt tokens. The worker then checks whether the matching recurrent state can still be restored. A slot with a longer textual match can therefore cost more than another idle slot with a shorter, usable match. In one two-replica test, the chosen slot matched 1,576 tokens but could restore none; the 1,584-token prompt took 1.90 s to read. Steering the same request to the other slot reused 1,408 tokens and took 0.27 s for prefill. A second test gave 1.89 s vs 0.27 s. This affects time to first token, not decode rate.

The two cross-slot tests did not produce identical message digests. A separate one-slot cold/restored arithmetic control returned the same complete 95-token reply on both runs. Before changing routing, isolate the first differing token at identical input IDs and distinguish numerical differences across prefill chunks from stale state. Then consider ranking idle slots by restorable depth instead of just string match. **No routing fix, depth reduction or new default is claimed here.**

For single-chat decode, a smaller follow-up is to compare the existing CPU sampler with the device sampler used in multi-slot serving, on identical logits and RNG inputs. Earlier draft-head tests on a different Mini checkpoint did not beat plain decode on the tested prose, code or chat prompts: verifying several tokens can bring in different sets of routed experts. Those results have not been remeasured on this merge.
