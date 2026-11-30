
<div align="center">

<img src="docs/images/machx-logo.png" alt="Mach X" width="420">

# Mach X — LLM Inference Engine for Intel Arc

**A C++/SYCL local LLM inference engine for Intel Arc GPUs, built and tuned on two Arc Pro B70 cards: XMX kernels, quantized models, multi-GPU execution, an OpenAI-compatible server — and now text-to-video.**

![License](https://img.shields.io/badge/license-Apache%202.0-blue)
![Language](https://img.shields.io/badge/C%2B%2B20-SYCL%20%2F%20DPC%2B%2B-orange)
![Platform](https://img.shields.io/badge/Intel%20Arc-Battlemage%20B70-0071C5?logo=intel&logoColor=white)
[![Model coverage](https://img.shields.io/badge/models-dense%20%2B%20MoE%20%2B%20hybrid-brightgreen)](#supported-architectures)
![Vision](https://img.shields.io/badge/vision-VLM%20ready-purple)
![Multi-GPU](https://img.shields.io/badge/multi--GPU-tensor--parallel-success)
[![Release](https://img.shields.io/github/v/release/Red-Weasel/machx-inference-engine)](https://github.com/Red-Weasel/machx-inference-engine/releases)

</div>

☕ **Buy me a coffee.** -- extremely grateful for any support -- If Mach X saves you time — or you want to see more fast local inference on Intel Arc —
donations are welcome, one-time or monthly. All donations support the project.

[![Buy me a coffee on Ko-fi](https://img.shields.io/badge/Buy%20me%20a%20coffee-Ko--fi-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/redweasel) **[ko-fi.com/redweasel](https://ko-fi.com/redweasel)**

<a id="models"></a>
## 🤗 Our models on Hugging Face

Models we build and tune for this engine are published at [**huggingface.co/weasel2004**](https://huggingface.co/weasel2004).

| Model | What it is | Runs in Mach X |
|---|---|---|
| [**Inkling 2 Mini — Uncensored (Red Weasel)**](https://huggingface.co/weasel2004/inkling-2-mini-uncensored-red-weasel) | Thinking Machines' Inkling 2 Mini with the refusal direction removed in the weights; text and images, Apache 2.0, its own NVFP4 / MXFP8 weights | `ie serve <folder> --gpus 2` ([v0.2.46](#new-in-v0246)) |

---

<a id="dream"></a>
## 🌙 Dream — the desktop workspace that drives Mach X

[**Dream**](https://github.com/Red-Weasel/Dream-Agent-Harness) is the companion app: a free desktop workspace where local models served by Mach X sit beside Claude, Codex, Grok and Gemini in one window. Dream starts and stops the engine itself.

![Dream's Lucid Dream view: an orchestrator's plan on the left, four workers on different models on the right, one of them a local Qwen model](docs/images/dream-lucid.png)
<sub>Lucid Dream: an orchestrator and four workers, each on a different model, one of them local. Sample project with made-up content.</sub>

- **Every model in one place:** Claude, Codex, Grok, Gemini, any OpenAI-compatible endpoint, and models on your own Arc cards. A conversation can move from one model to another without starting over.
- **Chat that shows its work:** every thought and tool call is a line you can open, and a message sent mid-turn is read at the model's next step.
- **Lucid Dream:** an orchestrator plans the phases, builders do the work, and a separate verifier has to pass each phase before it counts as done.
- **Agents:** saved, specialized agents you make once and start by name.
- **Bots:** persistent characters on their own models, one-to-one or in groups, each with its own sandbox computer and routines.
- **Factory:** a zoomable board of terminals running Claude Code, Codex, Grok Build and others side by side, linked so one hands work to the next.
- **Evaluations:** host-graded checks, a coding quiz on a local model, and the DeepSWE benchmark with each task in its own container.
- **Train:** fine-tune a local model from a `.jsonl` file through this engine, with a live loss chart; the original model is never changed.
- **Sandman:** the main model asks your other signed-in models for advice or a pass / not-yet check of finished work.
- **And:** artifacts with a live preview, projects, skills, editable memories, and scheduled read-only runs.

Dream looks for the engine at `~/machx-inference-engine`; clone both repositories into your home folder and nothing needs configuring. [Get started with Dream →](https://github.com/Red-Weasel/Dream-Agent-Harness#get-started)

---

> [!IMPORTANT]
> ## 🚀 Qwen 4 — ready to run on Intel Arc the day it is released
>
> **We will have Qwen 4 up on Mach X the same day it drops.** Qwen3.8-Flash-Next is the public preview of Qwen 4's architecture (`qwen4exp`: QSA sparse attention + Gated DeltaNet, a 512-expert MoE, hyper-connections, per-layer n-gram embeddings, an MTP draft head), and Mach X already runs it on Arc Pro B70 cards. In v0.2.36–v0.2.38 we built ahead of time everything a Qwen 4 release is expected to ship with:
>
> - **Every community quant on its own kernels:** Q4_K, Q5_K, Q6_K, Q8_0, Q5_0 and Q4_0 expert banks stream as they lie on disk (no host F16 copy). Unsloth's UD-Q5_K_XL, UD-Q6_K_XL and Q8_0 Flash-Next builds were downloaded, loaded and checked against an fp64 reference, then perplexity, lossless speculation and speed.
> - **The draft head and the config the way the converters write them:** the MTP head in llama.cpp's `nextn` layout (Unsloth's `MTP/*.gguf` or inside the model), the hyperparameters llama.cpp reads (per-block attention schedule, per-block arrays), and the `qwen35` pre-tokenizer (30 of 30 lines identical to the HF tokenizer).
> - **Whatever shape Qwen 4 ships in:** a dense model with no experts, hidden size 5120, 4 KV heads, no sparse-attention indexer, fused gate/up expert banks, the `qwen4` / `qwen4moe` arch names. Each was built as a small random model from the Hugging Face reference code, written as a GGUF in llama.cpp's layout and run through the engine end to end: **15 shapes match the reference's output**. Four failed before v0.2.37 (hidden 5120 lost the GPU; dense and indexer-less files were refused) and are fixed.
> - **One card to four:** `--gpus N` splits the model into N stages, and on three or more cards every stage reads the prompt on its own thread (v0.2.38): a 12K-token prompt on four stages reads 572 → 910 tok/s, measured with two stages per card here.
> - **Fast where it counts:** integer-dot and XMX (DPAS) kernels for the K-quant and Q8_0 banks, and a faster decode step (two cards 41.1 → 49.7 tok/s over v0.2.36 and v0.2.37, the long-context step 26.2 → 20.1 ms of GPU time), all with identical output.
>
> <table>
> <tr><th align="left">Qwen 4 on Mach X</th><th align="left">Status</th></tr>
> <tr><td>Weights released</td><td><i>waiting for Alibaba's release</i></td></tr>
> <tr><td>Running in <code>ie serve</code></td><td><b>release day</b> — the model link, the files and the launch line go here</td></tr>
> <tr><td>Decode / prompt reading, 1 and 2 × Arc Pro B70</td><td><b>release day</b> — measured, not estimated</td></tr>
> </table>
>
> <sub>Placeholder: this box is replaced with the measured numbers the day Qwen 4 is out. If the release changes the preview architecture (other sizes, other head counts), the config reader already takes llama.cpp's hyperparameters, 15 such shapes already run against the reference, and anything the engine cannot run yet is refused by name instead of guessed.</sub>

**Latest**

- **v0.2.54 — the 27B draft head remembers context, Inkling 2 Mini uses less VRAM, and Ling-3.2-air runs:** [Qwen3.8-27B](#new-in-v0254) goes from 45.3 to 57.3 tok/s greedy on two cards with the same tested replies. Inkling saves about 1.04 GiB across the two cards at the same lane capacities. Ling serves text and tool calls from its original FP8 model folder, one request at a time.
- **v0.2.53, November 29 — more requests at once on the 27B, Inkling 2 Mini reads prompts faster and guards its tool calls:** [Qwen3.8-27B Q8_0 with four and five requests at once](#new-in-v0253) runs 111.5 and 120.2 tok/s together (88.6 and 104.0), two at once 75.4 (63.0). Inkling 2 Mini reads a prompt at 889 tok/s on one card (690) at the same precision, gets a tool-call guard that honours `tool_choice`, and its main-lane card no longer idles for clients that never ask for it.
- **v0.2.52, November 28 — the tool-call grammar is enforced on every sampled token of the Qwen request lanes, without losing the drafts:** the grammar was [not applied inside the 27B's draft rounds](#new-in-v0252); it is now, row by row, and in ordinary text the few invalid tokens are ruled out on the card instead of moving the whole logits row to the CPU. A 27B request with a tools list runs at the same 36 tok/s as one without.
- **v0.2.51, November 28 — Qwen3.8-27B: drafts now pay on the K-quant files, and two requests share each draft round:** with `--spec`, one request on a Q6_K / Q5_K / Q4_K file runs at [50 / 50 / 58 tok/s](#new-in-v0251) (36 / 36 / 39 in v0.2.50, where the drafts gained nothing over plain decoding), and two requests at once run 52 → 63 tok/s on Q8_0 and 60 → 73 on Q6_K, with identical replies.
- **v0.2.50, November 28 — Qwen3.8-27B: five lanes, faster pairs, and Unsloth's mixed quants at full speed with several requests:** the draft head keeps only the embedding rows it can use, so [a fifth request lane fits](#new-in-v0250) (five at once 102.5 tok/s together); two requests at once run 41 → 52 tok/s in the both-cards mode; and a file with a few IQ4 tensors (Unsloth's UD-Q5_K_XL) no longer drops to 33.6 tok/s total as soon as two requests overlap (now 63 / 102 / 104 at 2 / 4 / 8).
- **v0.2.49, November 28 — Qwen3.8-27B: four request lanes where three fit, 88 tok/s together:** in the both-cards mode the output head moves to card 1 and the draft head stops holding [1.5 GiB of VRAM it never read](#new-in-v0249), so the cards' free memory is even and one more lane fits: eight requests at once finish at 88.6 tok/s together (60.0 in v0.2.48). The layer split gains too (four at once 40.3 → 61.3 tok/s).
- **v0.2.48, November 28 — Qwen3.8-27B on both cards at once: 46 tok/s where it was 31:** with `IE_QWEN35_TP=1` [both cards work on every layer](#new-in-v0248) instead of taking turns, so a Q8_0 reply with `--spec` runs at 46.2 tok/s greedy (30.8 in the layer split) and 35–39 at temperature 0.7 (23.3). Reading a new prompt is slower in this mode (1,504 against 2,467 tok/s), so it is opt-in. Also: a request lane that does not fit in free VRAM is no longer created (eight requests at once finish at 60 tok/s together instead of stalling the cards), a memory-corruption fix for the layer split with `--spec` and several lanes, a VRAM floor for DeepSeek-V4.1, and a confidence-gated depth for variable-loop Inkling models.
- **v0.2.47, November 26 — Inkling 2 Mini gives the main conversation its full context beside five sub-agents:** at `--gpus 2 --parallel 6 --ctx 256000` every lane used to hold 32,768 positions, the main conversation's too. Now card 0 holds [one lane at the full 256,000](#new-in-v0247) for requests marked `"ie_lane": "main"`, and card 1 holds the other five at 66,560 (was 32,768). Images work on every lane, and training tools for a harness are included.
- **v0.2.46, November 23 — Inkling 2 Mini runs, with images, two cards on one conversation, and up to 24 agents:** Thinking Machines' 26B model (24 layers, the middle 12 run three times a token) is served from its own NVFP4 / MXFP8 weights: [62 tok/s on one card, 82 on two](#new-in-v0246), prompts read at 734 tok/s. Tool-call ids are now unique for the life of the server. Also in this release: Xing4.0-29B-A4B, a tool-call guard on the daily architectures, and a first LoRA trainer for the cards (`scripts/train`).
- **v0.2.45, November 20 — Hy4-flash gives its spare VRAM to experts:** the context cache is backed for 32K tokens and grows in steps to the full context only when a conversation gets that long (and shrinks again for the next short one), and the image tower loads at the first image. Until then that VRAM holds expert slots: 160 / 156 → 176 / 164 a layer on two Arc Pro B70 at `--ctx 262144`, 5–8 % fewer experts computed on the CPU per token. [Details](#-new-in-v0245)
- **v0.2.44, November 19 — Tencent Hy4-flash runs, with images, tool calls and long prompts:** the 220B model (512 experts a layer, 16 a token, four n-gram memories) is served from an 8-bit expert pack made from Tencent's full-precision release: a 25,000-token prompt reads at 462–470 tok/s and replies decode at 20–26 tok/s on two Arc Pro B70 cards, with the output closer to exact arithmetic than the reference is in bfloat16. Also: sampling with no top-p cut no longer sorts the whole vocabulary every token (DeepSeek-V4.1, MiMo-V2.6, Hy4-flash: 9.3 → 1.3 ms a token), and DeepSeek-V4.1 keeps a parked conversation in RAM down to 12 GiB free (it was 24, which a 256 GB machine never had). [Details](#-new-in-v0244)
- **v0.2.43, November 13 — DeepSeek-V4.1 reads images again:** from v0.2.36 through v0.2.42 every image request to DeepSeek-V4.1 failed with `the prompt holds fewer image placeholders than images`. The guard that keeps control-token spellings in a request plain text also caught the engine's own image placeholder. Fixed, with a test; a placeholder typed by a client still stays text. Also new: `IE_DS41_ACT_DUMP=<dir>` records DeepSeek-V4.1's internal activations (the stream entering every layer) while a file `RECORD` exists in that folder, for work on the weights; `scripts/ds41_acts.py` reads them.
- **v0.2.42, November 13 — DeepSeek-V4.1's VRAM expert set follows the conversation too:** a hot RAM expert trades places with the coldest expert of the fixed VRAM set, about once a token and card, with no extra memory: **16.4 → 17.7 tok/s** on one conversation, **13.8 → 17.2 tok/s** with three requests at once, greedy replies identical on and off. Also: Flash-Next honours `--no-prompt-cache` at one request lane and says when it does not take `--prefill-chunk`, a contributed container build (`Containerfile.b70`), and the first four-card numbers measured by a user. [Details](#new-in-v0242).
- **v0.2.41, November 12 — DeepSeek-V4.1 and MiMo-V2.6 keep the experts the conversation is using in fast memory:** both models held a fixed set of experts in VRAM and RAM, chosen by a ranking file. On real traffic expert use is strongly recent, so the sets now follow it. **DeepSeek-V4.1** (default on): an expert read from the NVMe tier takes the RAM place of the layer's coldest RAM expert, with no extra memory: one conversation of prose / code / prose turns decodes at **12.4 / 6.9 / 10.6 → 14.1 / 13.1 / 14.6 tok/s**, and greedy replies are identical with it on and off. **MiMo-V2.6** (opt-in, `IE_MIMO26_ADAPTIVE=1`, 34 GiB more RAM): every VRAM slot follows recent use: **19.0 → 23.9 tok/s**. [Details](#new-in-v0241). Also in v0.2.41: a Flash-Next load without its image encoder file is text-only again, not an error: v0.2.40 refused to load Flash-Next when no mmproj file was beside the model. The encoder is still loaded at the start whenever the file is there; without it the model now loads text-only with a warning that says what to add. `IE_VISION_REQUIRED=1` keeps v0.2.40's behaviour for a deployment where a model that cannot see must not load, and a file `ie.env` beside the `ie` binary can hold such `IE_NAME=value` defaults for one machine.
- **v0.2.40, November 10 — Flash-Next decodes 24 % faster with the same tokens, uses the whole card, and always reads images:** at `--gpus 2 --ctx 262000 --parallel 4 --spec` one conversation at 33–39K tokens decodes at **37.3 → 46.2 tok/s** (**36.6 → 44.9 tok/s** at temperature 1.0) and its 33.4K-token prompt reads in 33.1 s instead of 37.0, every greedy reply byte-identical to v0.2.39. Found with a [profile](#new-in-v0240): the card no longer idles while a missed expert uploads, the speculation guard re-tries rounds after 6 steps instead of 48, and three changes give the expert cache memory that sat unused — the token embedding moved to system RAM, the context buffers grow with the conversation, and the cards are filled to a real 1 GiB margin instead of leaving ~4 GiB free (**304 / 280 expert slots a layer, were 203 / 165**). The image encoder loads with every Flash-Next load that has its file. One lane (`--parallel 1`): 38.2 → 45.9 tok/s.
- **v0.2.39, November 10 — long conversations stop re-reading themselves:** on the request lanes (`--parallel N`) one changed token anywhere in a conversation's history used to re-read the whole prompt — 53 times and 7,711 seconds in one 37-hour session. Every lane now keeps [restart points](#new-in-v0239): a prompt with one word changed 85 % in reads in **14.6 s instead of 38.3 s**, a rewritten last turn reads 30 tokens instead of 33,609, replies byte-identical. Also: a reference check for [any architecture and any quant](#new-in-v0239) that found and fixed five engine defects, dense models on Intel GPUs without a matrix engine, and a 40-minute soak gate.
- **v0.2.38, November 8 — Flash-Next on four cards reads prompts up to 60 % faster:** on three or more cards every stage of the [layer split](#new-in-v0238) now reads its part of the prompt on its own thread; before, stages 1 … N − 1 read one after another. A 12,069-token prompt on four stages (two per card here) reads **572 → 910 tok/s**, and **610 → 975** with the request lanes, with byte-identical replies. The scheduling is a small header with its own race test, and two cards are unchanged. [Details](#new-in-v0238)
- **v0.2.37, November 8 — Qwen 4's possible shapes tested before the weights exist, and Flash-Next decodes 12 % faster:** a new [mini end-to-end check](#new-in-v0237) builds small random models from the Hugging Face reference code in 15 shapes a Qwen 4 tier may take (dense, hidden 5120, 4 KV heads, no sparse-attention indexer, fused expert banks, …), writes them in llama.cpp's layout and compares the engine's output with the reference. It found that hidden 5120 lost the GPU and that dense and indexer-less files were refused; all fixed. Fused gate/up expert banks load. Flash-Next's hyper-connection mixing reads 8-bit and its expert routing runs on the GPU when that pays: two cards **44.4 → 49.7 tok/s**, the tokens unchanged. [Details](#new-in-v0237)
- **v0.2.36, November 8 — Qwen 4 day-one readiness, Flash-Next decodes faster, and a request can no longer forge a control token:** every community quant of [Flash-Next](#new-in-v0236) (the Qwen 4 preview architecture) streams on its own kernels — Q8_0, Q5_K, Q6_K, Q5_0 and Q4_0 expert banks beside Q4_K — proven on Unsloth's UD-Q5_K_XL, UD-Q6_K_XL and Q8_0 builds; the MTP head loads in llama.cpp's layout; integer-dot and XMX kernels for the bigger quants (the Q8_0 build reads 87.4 → 103.9 tok/s on two cards). The decode step lost launches, a 3× faster sparse attention and a 4× faster router GEMV: two cards **41.1 → 44.4 tok/s**, the step at ~3K context 26.2 → 21.0 ms of GPU time, the output identical. Every chat renderer now keeps a control-token spelling inside a request's own text as text (a fetched page could open a turn or a tool call), a tool call whose JSON lost its last bracket is repaired, and DeepSeek-V4.1 serves with the expert ranking profiled on its own traffic (code-writing replies 7.8 → 12.8 tok/s). [Details](#new-in-v0236)
- **v0.2.35, November 2 — Flash-Next on N cards, and community GGUFs read right:** `ie serve --gpus N` runs [Flash-Next](#new-in-v0235) as an N-stage layer split (stage s owns layers [s·48/N, (s+1)·48/N)), with the request lanes, the draft head's rounds, the prompt cache, the restart points and the pictures all going through one chain, so no path can skip a stage; on this two-card box the 4-stage chain was proven byte-identical to the 2-stage one by running two stages per card (`IE_Q4E_LOGICAL_CARDS=2`), the way DeepSeek-V4.1's 4-card split was. The per-layer-embedding table of a community Q8_0 / UD-Q6_K_XL GGUF was read with the converter's IQ4_NL layout (garbage replies); it is read by its dtype now, and anything else is refused by name. The P2P context takes every card. An opt-in pinned-memory path for the expert uploads is there for boxes whose copy engine faults on the file mapping; here it cost 14–23 % of decode and made the first token 47 % later, so it is off by default.
- **v0.2.34, October 29 — Nanbeige4.3-33B, and the dense path three times faster with a prompt cache and prompt-lookup speculation:** [Nanbeige4.3-33B](https://huggingface.co/Nanbeige/Nanbeige4.3-33B) (a plain Llama-architecture dense model, Apache 2.0, 512K context, Qwen's ChatML `<think>` template) serves at **28.7 / 27.8 tok/s on two cards** at 0.9K / 5.3K of context in 65K (6.3 / 2.6 before the port), 19.3 on one card. The shared dense path (every K-quant `llama` / `qwen3` dense GGUF) got its Q6_K projections on the c32 int-dot kernel, the fa2 decode attention under tensor parallel, a prompt cache (turn 2 of a 5.4K-token conversation prefills in 1.7 s instead of 21.4, the reply byte-identical) and prompt-lookup `--spec` (a repeated passage at **78 tok/s** on two cards, 50 on one, the texts byte-identical to plain). The Nanbeige file is our own build from the authors' release. [Details](#new-in-v0234)
- **v0.2.33, October 23 — Flash-Next's request lanes take pictures, wake on demand, and run the draft head with `--spec`:** at `ie serve --parallel 4` an image prompt was refused and the three idle lanes took 20 % of the expert cache at the load; now a request's images are staged on its lane (the replies byte-identical to one lane's, alone or in a decoding group), a lane's VRAM is allocated on its first request (**224 / 227** resident experts a layer on the cards with one conversation, were 179 / 193), and `--spec` — Dream's speculation toggle — runs the MTP draft head's rounds on a lane decoding alone. At `--ctx 262000 --parallel 4 --slot-ctx 75000`, temperature 1.0: a 9.8K-token conversation **27.3 / 26.1 / 25.4 → 28.3 / 27.2 / 26.5 tok/s** over three turns, with `--spec` **29.5 / 28.0 / 27.2**; a 17.3K document 26.3 → 26.9, with `--spec` **30.0**; the tokens the same. [Details](#new-in-v0233)
- **v0.2.32, October 22 — the XMX decode attention keeps its output in registers:** the kernel the Qwen3.8-27B and the 35B-A3B class run from 4K context now uses one 32-lane work-group of two sub-groups per 64-key chunk (the scores and the softmax once, the next block's scores computed under this block's softmax, each sub-group's half of the output in registers), with the same bits. On the 35B-A3B: a 9.8K conversation **83.7 → 86.5 tok/s**, a 17K document 77.2 → 82.0, greedy decode at a 32K-token prompt 62.8 → 69.8 (+11 %); prompt reading unchanged. [Details](#new-in-v0232)
- **v0.2.31, October 22 — Qwen3.8-35B-A3B decodes 5–6 % faster, byte-identically:** the decode step's 705 kernel launches a card are now ~460 (one quantize per activation, the shared-expert gate inside the router launch, the DeltaNet prepare in one kernel, the residual folded into the next norm, SiLU fused with its quantize), with the same tokens. In `ie serve` at ctx 262144 with 6 lanes: one request **85.4 → 90.6 tok/s**, a 9.8K conversation 80.0 → 83.7, a 17K document 73.8 → 77.2, three at once 69.7 → 71.7 each; prompt reading unchanged. [Details](#new-in-v0231)
- **v0.2.30, October 22 — Flash-Next reads 35–45 % faster and its draft head is on by default; the 27B's lanes no longer starve its rounds and cache:** in `ie serve` on two cards at `--ctx 262000`, [Flash-Next](#new-in-v0230) reads a 9.8K-token conversation to its first token in **13.0 s** (was 16.7) and a 17.3K-token document in **21.1 s** (was 26.9); the bench reads unique text at **589 / 897 / 946 / 945 tok/s** at 2K / 8K / 16K / 32K (was 466 / 666 / 698 / 711), output byte-identical. The MTP draft head loads by itself when `mtp-head.gguf` sits beside the model (greedy decode +9–19 %, tokens identical; a sampled request gets speculative sampling and the rounds pause while they do not pay). The Qwen3.8-27B at `--parallel 8 --slot-ctx 60000` decodes **17.5 → 28.7 tok/s** and answers later turns from the prompt cache in **0.6–0.75 s** (were 4 s re-reads): its idle lanes had taken the VRAM the rounds and the cache needed. [Details](#new-in-v0230)
- **v0.2.28, October 21 — DeepSeek-V4.1's October 17 weights, faster tensor parallel, 27B Q8_0 drafts:** the [1017 update of DeepSeek-V4.1-Flash](#new-in-v0228) runs unchanged (perplexity 1.538 vs 1.517 for the September weights), and the disk prompt cache and the NVMe expert file now record the weight files they were made from. Tensor parallel (`IE_DS41_TP=1`) reads a 23.6K-token prompt at **325–352 tok/s** (was 280–288). The 27B's `--spec` lanes check three rows on Q8_0: one request **30.6 tok/s** (27.4), two at once 53.1 together (49.0), the same replies. GLM-5.3-Flash no longer refuses a conversation whose earlier reply was cut inside a tool call.
- **v0.2.27, October 21 — Qwen3.8-27B: MTP on the request lanes, Q4, pictures on the lanes; DeepSeek-V4.1 on more than two cards:** with `--spec --parallel N` the [27B's request lanes](#new-in-v0227) draft with its MTP head: one request writes **38 tok/s** at Q4_K_M (27.2 plain) and **27.4** at Q8_0 (17.4), two at once 63.1 together (51.8), with the same replies. The 27B's Q4_K_M decodes 27.5 tok/s on two cards (22.8) and 27.8 on one (19.1). Pictures work on the request lanes of the 27B and the 35B-A3B class, a VRAM leak of about 100 MiB a card per request is fixed, and DeepSeek-V4.1-Flash runs on more than two cards, with opt-in tensor parallel (`IE_DS41_TP=1`: 17.2 tok/s decode on two B70s against 14.6). [Details](#new-in-v0227)
- **v0.2.26, October 20 — GLM-5.3-Flash served fast, and issue #2:** in `ie serve`, [GLM-5.3-Flash](#new-in-v0226) reads a 9.6K-token agent prompt in **32.4 s** (was 243 s), answers later turns from the prompt cache in **9.5–9.7 s** (was 273–311 s) and decodes **13.5–14.3 tok/s** (was 10.8–11.5); the re-published `glm5-next` GGUF loads. Host↔device copies on the Qwen3.8-27B and 35B-A3B two-card splits and in `--spec`'s draft head go through pinned memory, at most 64 MiB a copy, for [issue #2](https://github.com/Red-Weasel/machx-inference-engine/issues/2) (a B70 wedged under the 27B). [Details](#new-in-v0226)
- **v0.2.25, October 20 — two new models:** [Laguna S 2.1](#new-in-v0225) (118B-A8B) and Inkling-Small (276B-A12B) run in `ie serve` on one card or two; Laguna writes **33.7–35.1 tok/s** on two cards. DeepSeek-V4.1-Flash decodes **10.6 % faster** with byte-identical output. Host↔device copies on the new models and in the VRAM self-test go through pinned memory, and the 27B's `ie serve` no longer crashes on exit. [Details](#new-in-v0225)
- **Video, October 5–6:** [LTX-2.5](docs/ltx25/LTX25_ON_ARC.md) makes 5 seconds of 1280×704 video with sound in about 21 s on two Arc Pro B70 cards (stock PyTorch: 79 s).
- **v0.2.23, October 12 — MiMo faster:** MiMo-V2.6-Flash writes **23–26 % faster** with the same tokens (27.8–28.3 tok/s with its drafter, 21.8–23.3 before) and reads long prompts up to **43 % faster** in `ie serve` (37,810 tokens: 92.5 → 53.4 s). DeepSeek-V4.1-Flash decodes about 7 % faster. [Details](#new-in-v0223)
- **v0.2.21, October 7 — Flash-Next sees long images:** Flash-Next answered image prompts of more than 2,048 tokens as if there were no image (v0.2.10 through v0.2.20); fixed. A conversation edited in the middle restarts from a saved point on Flash-Next too (28.5 → 18.4 s on a 15.7K-token prompt), and image conversations keep their restart points (second turn on Flash-Next 24.8 → 3.0 s). `--spec` is now offered for the 35B-A3B class and Flash-Next. [Details](#new-in-v0221)
- **v0.2.20, October 5 — one card:** an Arc Pro B70 now runs the Qwen models on the same fast code as two cards. On **one** card the 27B at Q6_K reads **823 tok/s** (it was 190) and writes 22 (33 with `--spec`), and the 35B-A3B class at Q5_K_M reads **1,337** (that file did not load before) and writes 87. A load is tried as asked: memory estimates warn, they do not refuse. [Details](#new-in-v0220)
- **v0.2.18, October 5:** replies that copy text already in the conversation are written several times faster with `--spec` (a 1,800-token file edit: 108 s → 28 s on the 27B, 24 s → 7 s on the 35B-A3B class, 69 s → 31 s on Flash-Next), and a conversation edited in the middle restarts from a saved point. [Details](#new-in-v0218)
- **v0.2.13, October 4 — two cards:** prompts are read 1.4–3.7× faster on the Qwen models. The 27B goes from 1,037 to **2,962 tok/s** at Q8_0 and from 987 to 1,378 at Q6_K; the 35B-A3B class at Q8_0 from 1,816 to 2,896. [Details](#new-in-v0213)

<sub>Why 2,962 and 823 are not a slowdown: reading speed depends on the card count and the file. The same 27B reads 2,962 tok/s at Q8_0 on two cards, 1,378 at Q6_K on two cards and 823 at Q6_K on one card.</sub>

Intel Arc is a genuinely capable AI GPU that inference tooling has mostly ignored. **Mach X is built for it from the metal up** — no fork of llama.cpp, no PyTorch in the language-model engine (the video pipeline uses PyTorch's Intel GPU build), no vendor runtime. Hand-written SYCL kernels (XMX matrix engines, int-dot quantized GEMV, tiled FlashAttention), an OpenAI-compatible server, tensor-parallel multi-GPU, and day-one support for the newest model architectures — often running them fast on Arc *before* anyone else does.

---

## ⚡ What people run on it

<sub>Per-model launch settings, the sampler each model is served with, and the figures measured there: [docs/MODEL_SETTINGS.md](docs/MODEL_SETTINGS.md).</sub>

One video model and seven language models, each run on **two Arc Pro B70 cards** (64 GB VRAM), with host RAM holding the
experts that do not fit. Dates, workloads and methods are in [Benchmarks](#benchmarks); every date is 2026.

### 🆕 New: video with LTX-2.5

<table>
<tr>
<td width="64" align="center" valign="middle"><img src="docs/images/logo-ltx.png" width="48" height="48" alt="Lightricks LTX"></td>
<td align="left" valign="middle"><b>LTX-2.5</b> · Lightricks' text-to-video model, with sound<br>
<b>5 s of 1280×704 video in about 21 s</b> on two Arc Pro B70 cards (stock PyTorch: 79 s) · <b>a clip every 17 s</b> with one process per card · loads in 20 s</td>
</tr>
</table>

- **What runs:** the transformer is stored in 8 bits (the Q8_0 layout, 19 GB, so a whole copy fits one 32 GB card). Both cards work in every block, the 8-bit weights go straight into the XMX multiply through Mach X's own video kernels, and the model card's two-stage flow does the rest (8 steps at half size, a 2× upscale, 3 steps at full size). Measured October 5–6.
- **Not the language-model engine:** the video pipeline runs in Python on PyTorch's Intel GPU build, with Mach X kernels called on PyTorch's own queue. The video scripts are not in this repository yet.
- **Quality:** the Mach X kernels add no loss of their own against stock operations on the same 8-bit weights (28.4 dB PSNR, 0.954 SSIM); the 8-bit weights themselves cost about 26 dB against bf16 — the same scenes, with small changes in detail.
- **Known issue:** about one clip in 30 comes out invalid (all NaN) on the test machine. The script catches it, saves the evidence and makes the clip again once; the cause is not found yet.
- **Every step, the rejected experiments and the numbers:** [LTX-2.5 on two Arc Pro B70 cards](docs/ltx25/LTX25_ON_ARC.md).

### Language models

<table>
<thead>
<tr>
<th align="left" colspan="2">Model</th>
<th align="left">Weights</th>
<th align="left">Prefill <sub>tok/s</sub></th>
<th align="left">Decode <sub>tok/s</sub></th>
</tr>
</thead>
<tbody>
<tr>
<td width="48" align="center" valign="middle"><img src="docs/images/logo-qwen.png" width="36" height="36" alt="Qwen"></td>
<td align="left" valign="middle" nowrap><b>Qwen3.8-27B</b><br><sub>dense · measured Oct 4–5<br>prompt cache · vision · 16 lanes</sub></td>
<td align="left" valign="middle" nowrap>Q8_0 GGUF</td>
<td align="left" valign="middle" nowrap><b>2,962</b> <sub>2.4K</sub><br><b>3,001</b> <sub>10.7K</sub></td>
<td align="left" valign="middle" nowrap><b>46.2</b> <sub>both cards per layer, <code>--spec</code></sub><br><b>24.3</b> <sub>layer split, <code>--spec</code></sub> · <b>17.1</b> <sub>plain</sub></td>
</tr>
<tr>
<td width="48" align="center" valign="middle"></td>
<td align="left" valign="middle" nowrap><b>Nanbeige4.3-33B</b><br><sub>dense (llama arch) · measured Oct 29<br>two cards · 65K context · prompt cache · lookup spec</sub></td>
<td align="left" valign="middle" nowrap>Q6_K GGUF<br><sub>27 GB</sub></td>
<td align="left" valign="middle" nowrap><b>367</b> <sub>at 0.9K</sub><br><b>254</b> <sub>at 5.3K</sub></td>
<td align="left" valign="middle" nowrap><b>28.7</b> <sub>at 0.9K</sub><br><b>27.8</b> <sub>at 5.3K</sub> · <b>78</b> <sub>on repeats, --spec</sub></td>
</tr>
<tr>
<td width="48" align="center" valign="middle"><img src="docs/images/logo-qwen.png" width="36" height="36" alt="Qwen"></td>
<td align="left" valign="middle" nowrap><b>Qwen3.8-35B-A3B</b><br><sub>MoE · measured Oct 4–22<br>16 lanes · 15-agent replay in 77 s</sub></td>
<td align="left" valign="middle" nowrap>Q8_0 GGUF</td>
<td align="left" valign="middle" nowrap><b>2,896</b> <sub>2.4K</sub><br><b>2,808</b> <sub>10.7K</sub></td>
<td align="left" valign="middle" nowrap><b>89.0</b> <sub>at 2K</sub><br><b>86.6</b> <sub>at 9.8K</sub></td>
</tr>
<tr>
<td width="48" align="center" valign="middle"><img src="docs/images/logo-qwen.png" width="36" height="36" alt="Qwen"></td>
<td align="left" valign="middle" nowrap><b>Qwen3.8-Flash-Next</b><br><sub>MoE · measured Oct 22<br>native vision · 16 lanes</sub></td>
<td align="left" valign="middle" nowrap>UD-Q4_K_XL GGUF<br><sub>104 GB</sub></td>
<td align="left" valign="middle" nowrap><b>978</b> <sub>at 8K</sub><br><b>1,031</b> <sub>at 16K</sub></td>
<td align="left" valign="middle" nowrap><b>38.9</b> <sub>MTP head, greedy</sub><br><b>35.6</b> <sub>plain</sub></td>
</tr>
<tr>
<td width="48" align="center" valign="middle"><img src="docs/images/logo-mimo.png" width="36" height="36" alt="Xiaomi MiMo"></td>
<td align="left" valign="middle" nowrap><b>Xiaomi MiMo-V2.6-Flash</b><br><sub>MoE · measured Oct 12<br>native vision · tool calls · 120K context</sub></td>
<td align="left" valign="middle" nowrap>FP8 + MXFP4<br><sub>178 GB safetensors</sub></td>
<td align="left" valign="middle" nowrap><b>596–630</b> <sub>at 5–6K</sub><br><b>708–716</b> <sub>at 38K</sub></td>
<td align="left" valign="middle" nowrap><b>27.8–28.3</b> <sub>with drafter</sub><br><b>16.9–18.9</b> <sub>plain</sub></td>
</tr>
<tr>
<td width="48" align="center" valign="middle"></td>
<td align="left" valign="middle" nowrap><b>Tencent Hy4-flash</b><br><sub>MoE + n-gram memories · measured Nov 19<br>native vision · tool calls · 262K context</sub></td>
<td align="left" valign="middle" nowrap>8-bit expert pack<br><sub>225 GB, made from the BF16 release</sub></td>
<td align="left" valign="middle" nowrap><b>487</b> <sub>at 4.9K</sub><br><b>462–470</b> <sub>at 25K</sub></td>
<td align="left" valign="middle" nowrap><b>22.6–25.8</b> <sub>short prompt</sub><br><b>22.4–24.2</b> <sub>after 25K</sub></td>
</tr>
<tr>
<td width="48" align="center" valign="middle"><img src="docs/images/logo-deepseek.png" width="36" height="36" alt="DeepSeek"></td>
<td align="left" valign="middle" nowrap><b>DeepSeek-V4.1-Flash</b><br><sub>MoE · measured Sep 16–27<br>native vision · tool calls · 223K context</sub></td>
<td align="left" valign="middle" nowrap>FP8 + MXFP4<br><sub>475 GB safetensors</sub></td>
<td align="left" valign="middle" nowrap><b>304</b> <sub>at 2K</sub><br><b>319</b> <sub>at 32K–223K</sub></td>
<td align="left" valign="middle" nowrap><b>14.9–15.3</b> <sub>one request</sub><br><b>25.1–25.8</b> <sub>two lanes together</sub></td>
</tr>
<tr>
<td width="48" align="center" valign="middle"><img src="docs/images/logo-deepseek.png" width="36" height="36" alt="DeepSeek"></td>
<td align="left" valign="middle" nowrap><b>DeepSeek-V4-Flash</b><br><sub>MoE · measured Sep 11<br>tool calls · prompt cache</sub></td>
<td align="left" valign="middle" nowrap>MXFP4 + Q8_0<br><sub>155 GB GGUF</sub></td>
<td align="left" valign="middle" nowrap><b>571</b> <sub>at 4K</sub></td>
<td align="left" valign="middle" nowrap><b>26.1</b> <sub>at 4K</sub><br><b>32.7</b> <sub>short prompt</sub></td>
</tr>
<tr>
<td width="48" align="center" valign="middle"><img src="docs/images/logo-glm.png" width="36" height="36" alt="Z.ai GLM"></td>
<td align="left" valign="middle" nowrap><b>GLM-5.3-Flash</b><br><sub>MoE · measured Oct 20<br>MTP draft · prompt cache</sub></td>
<td align="left" valign="middle" nowrap>UD-Q4_K_XL GGUF<br><sub>host-resident experts</sub></td>
<td align="left" valign="middle" nowrap><b>300</b> <sub>at 9.6K, served</sub></td>
<td align="left" valign="middle" nowrap><b>13.5–14.3</b> <sub>as served</sub><br><b>14.0–14.4</b> <sub>runner, at 16K</sub></td>
</tr>
</tbody>
</table>

<sub>Prefill is prompt reading and decode is writing, in tokens per second; 2.4K and 10.7K are prompt lengths in tokens (`ie-prompt-bench`, prompt cache off, greedy). "Plain" is without speculative decoding; `--spec` is speculative decoding: the 27B's own MTP draft head, and on Flash-Next lookup drafts, which pay only on replies that copy text already in the conversation. Qwen figures were measured on community fine-tunes of the models: the 35B-A3B on the Qwen3.8-35B-A3B Distill (the September 26 – October 1 rows of [Benchmarks](#benchmarks) used a Qwen3.6-35B-A3B fine-tune). GLM's 300 and 13.5–14.3 are `ie serve` with its defaults on a 9.6K-token agent prompt (October 20), and 14.0–14.4 the standalone runner with its MTP draft at 16K; Flash-Next's decode with its MTP head in the standalone runner is 37.1–38.2 chat and 44.4–44.6 code (September 27), and `ie serve` does not load that head. Every figure, with its date and conditions, is listed below.</sub>

<details>
<summary><b>Every figure, with its date and conditions</b></summary>

**Qwen3.8-27B** · Q8_0 GGUF, split over both cards
- **Prefill:** 2,962 / 3,001 tok/s at 2.4K / 10.7K tokens (`ie-prompt-bench`, prompt cache off, greedy; October 4, v0.2.13; it was 1,037 / 820 before). Q6_K: 1,378 / 1,549. An earlier version of this table said 945 tok/s at 2K, measured in August.
- **Decode:** 17.1 tok/s plain; 24.3 with `--spec` (`ie serve`, temperature 0.7, short prompt) and 29.7 as the median of five short prompts (bench, greedy). Q6_K 21.5 / 19.8 plain, 26.9 / 21.6 with `--spec`; Q5_K 23.3 / 21.4 and 26.3 / 22.9 (2.4K / 10.7K-token prompts, October 4–5). With `IE_QWEN35_TP=1` (both cards on every layer, [v0.2.48](#new-in-v0248), November 28): 46.2 greedy and 35–39 at temperature 0.7 with `--spec`, against 30.8 and 23.3 in the layer split at the same launch.
- **Serving:** prompt cache (layer-split); 16 requests at once at 153.5 tok/s together, 17.2–17.3 alone (`--ctx 8192 --parallel 16`, October 1); a reply that returns a file with one identifier renamed (1,800 tokens, temperature 0.7) takes 108.5 s plain and 28.4 s with `--spec`. With `--spec --parallel N` the lanes draft with the MTP head (v0.2.27, October 21, greedy): one request 17.4 → 27.4 tok/s, four at once 64.8 / 63.9 together.
- **Q4_K_M** (October 21, v0.2.27, a Q4_K_M re-quantized from the Q8_0): decode 27.5 tok/s on two cards and 27.8 on one; a 3,382-token prompt read at 1,393 / 1,045 tok/s; one request with `--spec` 37.1–39.6, at `--parallel N` 36.0–40.2 alone and 63.1 for two together. v0.2.29 (3 rows a round, the integer-dot kernel): one request 41.9 tok/s on the lanes and 38.9 at `--parallel 1`, two together 67.8; huihui-ai's Q4_K made from BF16 43.4 / 42.5 / 74.0.
- **One card** (Q6_K, October 5): prefill 823 / 830, decode 22.0 / 20.4, 32.6 / 19.8 with `--spec`.

**Qwen3.8-35B-A3B** · Q8_0 GGUF, split over both cards; measured on community fine-tunes (October 4–5: the Qwen3.8-35B-A3B Distill; earlier rows: a Qwen3.6-35B-A3B fine-tune, where this README says "35B-A3B class")
- **Prefill:** 2,896 / 2,808 tok/s at 2.4K / 10.7K tokens (October 4, v0.2.13; it was 1,816 / 1,256). One request, cold prompt: 2K in 1.28 s (October 2), 8K in 5.96 s, 32K in 48.4 s (October 1, before v0.2.13).
- **Decode (v0.2.32, October 22):** the XMX decode attention rewritten with the same bits: served at ctx 262144 with 6 lanes a 9.8K-token conversation 86.5 / 86.1 / 83.3 tok/s over three turns (v0.2.31: 83.7 / 82.9 / 78.7), a 17.3K-token document 82.0 (77.2); `ie-prompt-bench` greedy at 2K / 9.8K / 17K / 32K-token prompts 89.0 / 86.6 / 82.4 / 69.8 (89.2 / 83.8 / 77.2 / 62.8); prefill unchanged. [Details](#new-in-v0232)
- **Decode (v0.2.31, October 22):** served at ctx 262144 with 6 lanes, temperature 0.6: 90.6 tok/s on short prompts, 83.7 / 82.9 / 78.7 over the three turns of a 9.8K-token conversation, 77.2 at a 17.3K-token document, 71.7 each with three requests at once (v0.2.30: 85.4; 80.0 / 79.5 / 75.0; 73.8; 69.7), the same tokens; `ie-prompt-bench` (greedy, prompt cache off) at 2K / 9.8K / 17K / 32K-token prompts 84.4 / 78.9 / 73.4 / 60.5 → 89.2 / 83.8 / 77.2 / 62.8, prefill unchanged at 2,465 / 2,677 / 2,643 / 2,219. [Details](#new-in-v0231)
- **Decode (earlier):** 78.2 / 72.5 tok/s plain at 2.4K / 10.7K tokens (October 4–5); 85.7 on a short prompt (October 1); 60.9 at a 33K-token prompt (September 30). One card, Q5_K_M: 87.2 / 82.9 (October 5).
- **Serving:** up to 16 requests at once, the lane count picked at load: 16 at 414.1 tok/s together, 25.9 each (October 1); the 15-agent replay takes 77.1–77.2 s (October 4; 116.1 s before v0.2.13); a file edit takes 24.3 s plain and 7.1 s with `--spec`; XML tool calls and reasoning in the OpenAI fields; native Q6_K / Q5_K; image input with `--mmproj`, on every request lane since v0.2.27.

**Qwen3.8-Flash-Next** · UD-Q4_K_XL GGUF (104 GB)
- **Lanes (v0.2.33, October 23):** pictures on all request lanes (replies byte-identical to one lane's); a lane's VRAM is allocated on its first request, so one conversation keeps 224 / 227 resident experts a layer on the cards (were 179 / 193 with three idle lanes); the MTP draft head's rounds run on a lane decoding alone with `--spec` (Dream's speculation toggle). At `--ctx 262000 --parallel 4 --slot-ctx 75000`, temperature 1.0: a 9.8K-token conversation 27.3 / 26.1 / 25.4 → 28.3 / 27.2 / 26.5 tok/s over three turns, with `--spec` 29.5 / 28.0 / 27.2; a 17.3K-token document 26.3 → 26.9, with `--spec` 30.0. [Details](#new-in-v0233)
- **Prefill:** 628 / 978 / 1,031 / 1,006 tok/s on unique 2K / 8K / 16K / 32K-token prompts at `--ctx 40000` (bench, October 22, v0.2.30; it was 461 / 677 / 712 / 725) and 589 / 897 / 946 / 945 at `--ctx 262000`; served at that context a 9.8K-token conversation reaches its first token in 13.0 s (was 16.7) and a 17.3K-token document in 21.1 s (was 26.9). The expert cache kept re-uploading the whole bank every chunk (`IE_Q4E_PF_RING`, default 96 slots; 0 = the old behaviour); output byte-identical (greedy text and a 4,096-token perplexity to every digit). Earlier figures: 470 new text / 688 repeated prompt (October 4).
- **Decode:** the MTP draft head loads by itself from `mtp-head.gguf` beside the model (`scripts/fetch_mtp_head.py` + `scripts/mtp_to_gguf.py` make it from the official checkpoint; `IE_Q4E_MTP=0` = off): greedy 35.6 → 38.9 tok/s on short prompts and 26.4 → 31.4 at 8–64K of context, tokens identical to plain decoding; a sampled request (temperature 1.0, top_k 20) gets speculative sampling — the plain sampler's distribution — at 30–33 tok/s where plain gives 31 (the rounds pause by themselves while they do not pay). Its prefill cost is ~1 % (was 17 %) and its experts load as a Q8_0 bank. `--spec` alone = the lookup drafts (40.7 on a copy prompt, 26.9 plain).
- **Serving:** native vision; up to 16 requests at once (two at 59.0–62.6 tok/s together, ×1.94–2.06; 16 at 118.4 with row batching and 128.0 at `--ctx 8192`); a file edit takes 68.7 s plain and 30.7 s with `--spec`. Image prompts longer than 2,048 tokens are read with the image since v0.2.21 (v0.2.10 through v0.2.20 dropped it).

**Xiaomi MiMo-V2.6-Flash** · 178 GB safetensors (FP8 dense, MXFP4 experts), 256 GB RAM
- **Prefill:** 596–630 tok/s at 5.4–6K and 708–716 at 38K in `ie serve`, the two cards reading overlapping pieces of the prompt (v0.2.23, October 12; 416–465 and 409–414 with that off, same build); earlier builds 434–438 at 32K and 322 at 120K (September 22–27).
- **Decode:** 27.8–28.3 tok/s with its DFlash drafter on seven agent-style prompts and 16.9–18.9 without (v0.2.23, October 12; 21.8–23.3 and 14.1–14.7 with the new code switched off, same tokens); four requests at once 25.6 tok/s together (20.6 off). Earlier builds: 23.1–23.9 chat with the drafter, 24.3 on agent-style copy edits (September 22); `--parallel 2` / `4` 28.38 / 28.46 together (September 26).
- **Also:** released and running the same day; its bundled DFlash drafter, native vision, tool calls, thinking on/off, 120K context verified, other conversations kept in host memory, up to 16 requests at once in `ie serve` (`--parallel N`, [below](#several-requests-at-once-request-lanes)).

**DeepSeek-V4.1-Flash** · 475 GB safetensors (FP8 dense, MXFP4 experts), 256 GB RAM
- **Prefill:** 304 tok/s at 2K, 319 at 32K–223K (September 16–17).
- **Decode:** 12.8 tok/s chat, 14.0 in agent loops (September 17–18); 14.9–15.3 for one request on two tool-calling prompts (September 27); with `ie serve --parallel 2`, 25.1–25.8 together (×1.68–1.69 against one request in the same run); 25.7 together at 16.
- **Also:** native vision, tool calls, 223K context, 1–2 s follow-up turns from the prompt cache, a disk prompt cache that survives rebuilds, up to 16 requests at once in `ie serve` (`--parallel N`, [below](#several-requests-at-once-request-lanes)).

**DeepSeek-V4-Flash** · 155 GB GGUF (MXFP4 experts, Q8_0 dense)
- **Prefill** 571 tok/s at 4K; **decode** 26.1 tok/s at 4K, 32.7 on a short prompt; tool calls, prompt cache. Measured on the previous driver stack (September 11).

**GLM-5.3-Flash** · UD-Q4_K_XL GGUF, host-resident experts
- **Served (`ie serve`, October 20):** a 9.6K-token agent prompt is read at 300 tok/s (first token in 32.4 s, was 243 s); each later turn restores the conversation from the prompt cache and answers in 9.5–9.7 s (was 273–311 s); decode 13.5–14.3 tok/s with the MTP draft, which is on by default (was 10.8–11.5). Prefill runs expert batches of 32+ rows (split-K GEMMs), dense projections and MLA absorbs on XMX, in 2048-token chunks. [Measurements](docs/glm53/SERVE_SPEED_2026-10-19.md).
- **Standalone runner:** prefill 156.4 tok/s at 16K (September 27); decode 14.0–14.4 tok/s at 16K (`ie-glm5next-run`, MTP draft).
- **Also:** two-GPU pipelined prefill, request lanes in a test tool (two lanes ×1.68 against one request). `ie serve` runs GLM one request at a time.

</details>

**Also runs:** <img src="docs/images/logo-openai.png" width="22" height="22" alt="OpenAI" align="middle"> gpt-oss-120B (the former flagship) and 20B · <img src="docs/images/logo-gemma.svg" width="22" height="22" alt="Gemma" align="middle"> Gemma-4 31B and 26B-A4B · the Qwen3, Qwen3-Next and Qwen2.5 families · Llama-, Mistral-, Phi- and Granite-compatible GGUFs. See [Supported architectures](#supported-architectures).

Everything runs behind one OpenAI-compatible server (`ie serve`) with tool calls. Since v0.2.0, `ie supervise` puts
several servers — one per card set — behind **one endpoint that routes by model name**, and the
[Dream Agent Harness](https://github.com/Red-Weasel/Dream-Agent-Harness) drives either one as a local agent. Since
v0.2.6, `ie serve` picks its own number of request lanes and serves a lead with up to 15 sub-agents on the 35B-A3B
class ([New in v0.2.6](#new-in-v026)).

<sub>Logos are trademarks of their owners and identify the models only; they imply no endorsement.</sub>

---

### Serving and evaluation notes

- **Guarded Qwen request lanes.** Flash-Next, 35B-A3B and 27B apply the request's grammar to every sampled token. On the 27B a guarded request keeps its draft rounds: the grammar is applied row by row inside the round ([v0.2.52](#new-in-v0252)). On Flash-Next a guarded request uses ordinary decoding so the grammar advances between picks; other requests still use draft rounds. A single active request on a lane server is covered. Explicit `--parallel 1` takes a separate serial path, guarded since [v0.2.53](#new-in-v0253).
- **27B placement.** On two B70s, use `IE_QWEN35_TP=1` for cached conversations. For fresh long prompts the layer split reads faster. At the 222222-token Q8_0 preset, tensor parallel measured 46.2 tok/s greedy decode and 1504 tok/s cold prefill. The layer split measured 30.8 and 2467 respectively.
- **27B evaluation.** `ie-q27-ppl` puts the output head on the serving card in both modes. Its reference identifies the evaluated token sequence and ordered vocabulary. Regenerate older references with `--ref-out` before comparing another quant with `--ref-in`. Across 511 next-token predictions on coding prompts, Q8_0 and Q6_K measured perplexity 3.2186 and 3.2246. Top-token agreement was 98.43%, with 0.00176 nats of KL over the 64 reference tokens and the remaining vocabulary grouped together.
- **Flash-Next continuations.** `IE_Q4E_PREFILL_STATS=1` reports resident jobs, uploaded bytes and wave counts. On three cached tool returns, `IE_Q4E_PF_RETAIN_FREQ=1` cut expert upload payload from 57.18 to 53.78 GiB. Median prefill was 2.962 s by default, 2.956 s with retention and 2.984 s with the separate `IE_Q4E_PF_HITS_FIRST=1` wave split. Both experiments remain opt-in. [Measurement procedure](tools/qwen4exp_prefill_measurement.md).
- **DeepSeek-V4.1.** `IE_DS41_MISS_WAIT_PROFILE=1` reports the remaining upload, disk-reader and CPU-worker waits per layer, plus any pending exchange or prefetch wait on one-row decode with a layer split. The diagnostic synchronizes the compute queue. Use a separate uninstrumented run for serving latency. Expert prefetch remains off by default. In a four-token run at 265000 context with host pinning capped at 96 GiB, the 95th-percentile layer waits were 16.06 ms for disk, 0.75 ms for demand uploads and 0.81 ms for CPU work (160 samples). An earlier run at the automatic 196.8 GiB cap encountered severe host paging and was stopped. These measurements do not establish an optimal pin cap.

On the two-card 27B preset, Q8_0 and Q6_K each made 8/8 expected tool calls with two requests in flight. Both also honored a named tool choice on a solo sampled request. In three greedy coding tasks with reasoning off, both passed the retry decorator and failed the same reversed-range and rollback-DSU tests. Median per-request decode across those three coding answers was 32.4 tok/s for Q8_0 and 38.1 for Q6_K. (Those two figures are from before v0.2.52, when a request with tools ran without draft rounds.) With reasoning enabled at seed 19, each passed an additional tool call. On the range fix, Q8_0 exhausted its 3,072-token budget before producing code. Q6_K finished in 1,237 tokens and still failed the reversed-range check. These small samples support a speed-oriented Q6_K choice for cached conversations.

<a id="new-in-v0254"></a>
## Serving updates on main (after v0.2.54)

- **Qwen3.8-27B Q8_0, two Arc Pro B70s:** six sequential greedy requests of 160 output tokens each measured **27.3 tok/s end to end** with plain tensor-parallel decode vs **54.9 tok/s** at a fixed four-row speculative verification width, with identical replies on those fixtures. These are single-chat rates, not four-chat aggregate. A bounded draft window and removal of an unused draft prediction also improve the serial speculative path. See [server controls](SERVER_CONTROLS.md) for long-context attention, opt-in exact grouped projection and bounded host prefix recovery.
- **Shared cache and lanes:** guarded lane admission, iterative deep-prefix cleanup and copy-lifetime fencing; a [live eviction regression](tools/q27_cache_lifetime.py) verifies that a continuing reply survives replacement of its cached prefix.
- **Inkling 2 Mini:** a [serving review](docs/inkling2/SERVING_REVIEW.md) measures one-chat and concurrent performance and identifies a missed prefix-reuse opportunity. No Inkling runtime or default change is included in this update.

## 🆕 New in v0.2.54

### Qwen3.8-27B: the draft head remembers the conversation

With `--spec`, the model's draft head proposes tokens for the full model to check. It used to start each round with an empty attention cache. Now each request lane keeps up to **1,024 recent positions** for the head (4 MiB per lane). The head picks up the last 64 positions of a freshly read prompt chunk and adds accepted positions as the reply grows. When only one lane is active, the engine chooses how many tokens to check together (2–6 positions) based on how well the drafts have been doing; grouped rounds still check three positions per lane. The engine no longer generates an extra draft that it won't check, and single-lane rounds avoid the matrix path that could cut replies short at `--spec-k 6` or higher.

Measured on two Arc Pro B70s with Q8_0, `IE_QWEN35_TP=1`, `--ctx 222222 --parallel 8 --spec`. For one active request at a time across six 300-token replies, greedy decode went from **45.3 → 51.3 tok/s** with context and fixed three-position rounds, then to **57.3 tok/s** with adaptive rounds. At temperature 0.7 it went from **45.1 → 59.1 tok/s**; the new build measured **55.8 tok/s** at temperature 1.0. All six greedy replies were byte-identical, the quiz scored 45/45 and forced tool choice passed 10/10 checks.

| Simultaneous requests | Before, total tok/s | After, total tok/s |
|---:|---:|---:|
| 2 | 73.6 | 77.4 |
| 3 | 92.9 | 99.8 |
| 4 | 111.7 | 120.8 |
| 5 | 127.3 | 139.7 |

With Unsloth UD-Q5_K_XL, one request went from **50.8 → 65.6 tok/s**, and two went from **63.4 → 83.6 tok/s** combined (quiz 45/45). These are small benchmark sets, not expected rates for every workload. `IE_QWEN35_MTP_WINDOW=0` turns off the new context window. Explicit `--parallel 1` and command-line generation still start each draft round without that window; when the server restores a saved prompt, the window starts empty and fills during generation.

### Inkling 2 Mini: lower memory use without shrinking request lanes

Thanks to [Marian Ichimuta (@iki007)](https://github.com/iki007) for [PR #5](https://github.com/Red-Weasel/machx-inference-engine/pull/5). Inkling now shares working buffers for its short convolutions and saves rewind points instead of keeping a full copy of the state at every position. This works with a large main lane and a smaller lane on the same card, even when the cards read prompts in differently sized chunks.

On two Arc Pro B70s at fixed lane capacities (256,000 + 59,392 positions on card 0, four lanes of 59,392 on card 1), model-reported GPU allocations fell by **0.41 GiB on card 0** and **0.63 GiB on card 1**. A short before/after check matched all **47** next-token score fingerprints and the sampled full scores, including interleaved requests and rewinding to continue down a different branch. Six concurrent requests, main-lane prompt reuse and two image requests also passed. This is a memory measurement, not a throughput claim. Reusing an old prefix can mean rereading up to 31 tokens to get back to a saved point, or rereading the prompt if that point is no longer available. Lane capacity is unchanged.

### Ling-3.2-air: FP8 text serving on two cards

Serve the publisher's FP8 safetensors folder directly, without conversion. The port supports text chat, prompt reuse and automatic tool calls, but not images. Requests take turns on a single lane. The tested configuration used **two Arc Pro B70s**, **32,768 tokens of context capacity** and **112.5 GiB of pinned system RAM for expert weights**, in addition to other memory used by the server.

```sh
ie serve /path/to/Ling-3.2-air --gpus 2 --ctx 32768 --parallel 1 --thinking off
```

Measured with fixed prompts at that capacity (rates in tokens/s; **32K is the capacity, not the prompt length**):

| Input tokens | Prompt reading, before → after | Reply generation, before → after |
|---:|---:|---:|
| 1,447 | 180 → 253 | 29.7 → 35–36.6 |
| 12,296 | 195 → 808 | 19.0 → 33.55 |

On one 33-token fixture, the final GPU implementation and the float32 CPU reference agreed on the highest-scoring token and all **40 greedy continuation tokens** (next-token score cosine similarity **0.999863**). This is a check on one fixture, not a model quality estimate. In live HTTP tests, a repeated chat prompt reused 43 of 44 tokens. With automatic tool choice, the server returned a structured invoice lookup and used the returned tool result in its reply. Forced and required tool choice and streaming were not covered by that check. A separate 15.5K-token chat correctly looked up a record in a synthetic ledger; another long prompt missed an exact-output requirement.

<a id="new-in-v0253"></a>
## 🆕 New in v0.2.53

### Qwen3.8-27B: several requests at once, with drafts

With `--spec`, requests that decode together can share one step in which each checks its own drafts. Three or more doing so used to be slower than not drafting at all, for two reasons that are both fixed:

- **Row groups of six or more rows use the matrix engine.** The batched integer dot reads the weights at full bandwidth up to about four rows and is compute-bound above that (`ffn_down`: 212 µs at 4 rows, 388 at 8, 788 at 16). From six rows a group now takes the in-place 8-bit matmul the prompt chunks use (`IE_QWEN35_ROWS_S8_MIN`, default 6).
- **The lanes' drafts are made in one pass.** Each lane's draft reads the whole draft head; they ran one after another while the cards waited. Now two to eight lanes draft together, each weight read once.

Measured on 2 × Arc Pro B70, November 29, Q8_0, `IE_QWEN35_TP=1 --gpus 2 --ctx 222222 --parallel 8 --slot-ctx 60000 --spec`, greedy, tok/s of all requests together:

| Requests at once | v0.2.52 | v0.2.53 |
|---|---|---|
| 1 | 43.9 | 43.9 |
| 2 | 63.0 | **75.4** |
| 3 | 72.1 | **89.4** |
| 4 | 88.6 | **111.5** |
| 5 | 104.0 | **120.2** |
| 8 <sub>(five lanes, the rest queue)</sub> | not measured | 110.9 |

- **On an all-Q8_0 file** up to five lanes share draft rounds (`IE_QWEN35_ROUND_LANES`). **A file with K-quant tensors keeps two**: its row kernel has no matrix-engine route, and five lanes in shared rounds measured slower there (Q6_K: 77 against 114 tok/s at five). Two at once on Q6_K: 72.7 → 82.5.
- **These are short-prompt figures; the gain shrinks with context.** A round's rows each pay their request's attention over its whole context, while the weights are read once a step. With four 40K-token conversations already read and decoding together, shared rounds give 54.2 tok/s and plain shared steps 59.3. So lanes share rounds only while their contexts sum to at most 100,000 tokens (`IE_QWEN35_ROUND_CTX_BUDGET`); above that they decode in plain shared steps as before. One request alone at 40K: 24.6 tok/s without drafts (27.7 at a short context).
- **Checked:** the 45-question quiz, 45 of 45 with the same token count; tool calls 4 of 4 and 2 of 2; a staggered pair in both modes. A request that shares a step is not bit-equal to the same request alone: a near-tie token can differ.

### Qwen3.8-27B both-cards mode: prompts read 22–27 % faster

In `IE_QWEN35_TP=1` the two cards exchange their partial sums twice a layer. For a prompt chunk that is 5 MB each way, 128 times a chunk, and the direct card-to-card copy moves it at 5.45 GB/s here (960 µs). Card → pinned host memory → the other card runs at about 27 GB/s a hop (390 µs for both hops), so a chunk's sums now take that route (`IE_QWEN35_TP_HOST_MIN_KB`, default 256; a decode step's 10 KB stays on the direct copy). A new 12.6K-token prompt: 1,574 → 1,994 tok/s; a 39.9K-token one: 1,349 → 1,641. The layer split still reads faster (2,467 at 10.7K).

### Inkling 2 Mini

- **Prompt reading: 690 → 889 tok/s on one card, at the same precision** (7,900 tokens, prompt chunk 256). Its dense projections were 40 % of a prompt read on a tiled fp32 kernel. A chunk's rows now go through oneDNN's fp32 matmul, the weights rewritten into a scratch per call, so no extra copy is stored. After an 8K-token prompt the last-position logits sit as close to the pure fp32 path as before (KL divergence 1.8e-8 both ways). At `--gpus 2 --ctx 256000 --parallel 6` a new 16.3K-token prompt reads at 798 tok/s on a sub-agent lane (634).
  - **`IE_INKLING2_LINEAR_GEMM_F16=1`** runs them in fp16 on the matrix engine instead: 939 tok/s, at a KL divergence of 1.0e-3 from the fp32 path (same top-5 tokens). Off by default. `IE_INKLING2_LINEAR_GEMM=0` restores the tiled kernel.
- **The main lane reads prompts in chunks of 512** when card 0 has the memory (it holds one lane capped at `--ctx`, so memory is left that no context can use): a new 16.3K-token prompt on the main lane reads at 859 tok/s against 798 on a sub-agent lane at `--ctx 256000 --parallel 6`, the lane still 256,000 positions.
- **A tool-call guard.** Inkling had none: a call's JSON was unchecked and a forced `tool_choice` was ignored. A call's body is now checked character by character while it is written (`{"name": string, "args": object}`, valid JSON throughout, closed only when complete), `tool_choice` `none` / `required` / a named function is honoured, and a stop token cannot land inside a call. No speed cost (58.6–59.3 tok/s with tools against 58.1–60.6 without).
- **The main-lane card no longer idles.** With the main lane on, card 0 took only `"ie_lane": "main"` requests. A client that never sends that left it unused: on four cards, prompt reading was capped at three streams and a fourth new prompt waited a whole read behind them. Until the first `main` request, card 0 serves any request; that request reserves it.

### Also new

- **Flash-Next lanes:** a request with tools keeps its draft rounds (the guard applied row by row, as on the 27B).
- **`--parallel 1` on the Qwen family now has the tool-call guard** (Flash-Next, 27B, 35B): the serial decode loop applies the request's grammar before each sample, and a named or required `tool_choice` is honoured. Drafts stay on. Checked November 30 at `--gpus 2 --ctx 131000 --parallel 1 --spec` on Flash-Next (UD-Q4_K_XL) and the 27B layer split (Q8_0): tool calls 4 of 4, a forced or required choice gave a call in 10 of 10, `tool_choice: none` gave none. A 300-token prose reply with a tools list: 28–33 tok/s against 33–37 without on Flash-Next, 25–27 against 23–24 on the 27B (two runs each). The 35B takes the same loop and was not run. `IE_TOOL_GUARD=0` turns it off.
- **Measured and left off:** Inkling 2 Mini's own draft head (33–49 tok/s against 59.6 plain: every extra row reads its own experts); 8-bit copies of its dense matrices for decode (`IE_INKLING2_DENSE_Q8=1`: +13 % for one conversation, KL 1.6e-3, +1.1 GiB).


---

<a id="new-in-v0252"></a>
## 🆕 New in v0.2.52

### The tool-call grammar on every token, and the drafts stay on

A request with `tools` gets a guard: a grammar over the reply that rules out tokens which would break a tool call (an unknown tool name, a parameter the schema does not have, a call cut off by a stop token).

- **The hole:** on the Qwen request lanes the guard was not applied inside a draft round (`--spec`), where several rows are sampled before any token is committed. A tool call written during a round was unchecked.
- **Enforced everywhere:** Flash-Next, 35B-A3B and 27B lanes now filter the whole vocabulary on every sampled token, and a row with no valid token ends that request alone instead of the whole step.
- **The 27B keeps its drafts:** a guarded round's rows are sampled in order against a copy of the request's guard that advances with each pick; the request's own guard advances on the rows that are kept. (Flash-Next takes ordinary steps for a guarded request.)
- **No row copies in ordinary text:** which tokens are invalid does not depend on their scores, and outside a call's tags only the stop tokens and the tokens holding the tag's first character can be. Those are named on the CPU and ruled out on the card. The whole 248,320-entry row goes to the CPU and back only inside a call.

Measured on 2 × Arc Pro B70, November 28, Qwen3.8-27B Q8_0, `IE_QWEN35_TP=1 --gpus 2 --ctx 222222 --parallel 8 --slot-ctx 60000 --spec`, one greedy request of 300 tokens that calls no tool:

| | tok/s |
|---|---|
| No `tools` in the request | 35.1 |
| `tools`, v0.2.51 (no guard inside a round) | 36.0 |
| `tools`, guard enforced by turning the rounds off | 25.6 |
| `tools`, guard inside the round | 32.2 |
| `tools`, guard inside the round, invalid tokens ruled out on the card (v0.2.52) | **36.1** |

Checked: four tool-call prompts give 4 of 4 correct calls one at a time and 2 of 2 with two sampled requests at once (their draft rounds share a step); a named `tool_choice` is honoured; the 45-question quiz gives 45 of 45; the guard's and the scheduler's unit tests pass.

### Known in this release

- **DeepSeek-V4.1 stalled once in a release check, cause not found.** Loaded after four other models, it reported serving and then answered no request while the host swapped (25 GB of swap in use, 43 GiB available). An earlier version of this note blamed the page cache (the pinned-RAM size is taken from the available memory, which counted 194 GB of cached files). That was a guess and it did not hold: with 220 GB of other models' files in the page cache the same build loaded in 63 s and answered at 14–18 tok/s, and loaded on its own it passed every check. If a load stalls, `IE_DS41_PIN_CAP_GIB` below the automatic 196.8 GiB leaves the host more room.

### Also new

- **Flash-Next:** `IE_Q4E_PREFILL_STATS=1` reports a prompt piece's resident experts, uploads and waves; two opt-in experiments for short continuations, `IE_Q4E_PF_RETAIN_FREQ=1` (keeps the most-routed experts: 5.9 % less upload traffic, no measurable time gain) and `IE_Q4E_PF_HITS_FIRST=1`. Both off by default.
- **DeepSeek-V4.1:** `IE_DS41_MISS_WAIT_PROFILE=1` prints, per layer, what a one-row decode step still waits for (uploads, the disk reader, the CPU experts).
- **`ie-q27-ppl`:** the output head on the serving card in both modes; a reference file names its token sequence and vocabulary, and a mismatched one is refused before the cards are touched.
- **`scripts/env.sh`** pins oneAPI to the compiler the build is configured with (`IE_ONEAPI_COMPILER`, default 2026.1).
- **Training tools:** `scripts/train/coding_dataset/export.py` exports graded coding sessions for the trainer, with a round-trip check.

---

<a id="new-in-v0251"></a>
## 🆕 New in v0.2.51

### Qwen3.8-27B with `--spec`: the K-quant files get their drafts' speed

A draft round checks the draft head's two guesses and the next token in one step of three rows. On a Q6_K, Q5_K or Q4_K file that step cost almost twice a plain step, so the drafts gained nothing. The layers were not the cost: the round's output-head product (three rows over the 248,320-token vocabulary) was taking the prompt-reading route, which expands a K-quant head to F16 every round. It now runs through the same few-row kernel as the rest of the round.

One request alone, 2 × Arc Pro B70, November 28, `IE_QWEN35_TP=1 --gpus 2 --ctx 222222 --parallel 8 --slot-ctx 60000`, greedy, the same prompt:

| File | Plain | `--spec`, v0.2.50 | `--spec`, v0.2.51 | A round |
|---|---|---|---|---|
| Q8_0 | 27.7 tok/s | 41.7 | 41.1 | 45.8 → 45.0 ms |
| Q6_K | 34.5 | 35.7 | **50.2** | 53.6 → 38.0 ms |
| Q5_K | 37.1 | 35.7 | **50.5** | 51.2 → 36.0 ms |
| Q4_K | 40.4 | 39.3 | **57.6** | 49.2 → 33.6 ms |

### Two requests share each draft round

On one stage (the both-cards mode, or one card) two lanes' draft rounds used to take turns, or fall back to a plain two-row step. Now the two rounds run as one step: every weight is read once for both lanes' rows, and each lane's own state (the recurrent layers' scan and checkpoints, its attention cache) is advanced on its own rows by the same kernel calls a round alone makes.

| Two requests at once, tok/s together | v0.2.50 | v0.2.51 |
|---|---|---|
| Q8_0, both cards | 51.6 | **63.0** |
| Q6_K, both cards | 60.3 | **72.7** |
| Q4_K, one card (`--gpus 1 --ctx 32768 --parallel 4`) | 49.8 | **57.8** |

- **Same replies:** with the shared rounds off (`IE_QWEN35_ROUND_GROUPS=0`) and on, the reply texts are identical at 1 to 5 requests at once on Q8_0 and Q6_K, and at 1 to 3 on one card. The 45-question quiz gives 45 of 45.
- **Two lanes, not more:** three, four and five lanes in shared rounds measured slower than the plain shared steps they use today (Q8_0: 68 / 69 / 69 against 72 / 89 / 104 tok/s together), so from three requests up nothing changes. `IE_QWEN35_ROUND_LANES` sets the limit.
- **The table now**, tok/s together at 1 / 2 / 3 / 4 / 5 requests: Q8_0 43.9 / 63.0 / 72.1 / 88.6 / 104.0; Q6_K 49.8 / 72.7 / 82.4 / 99.6 / 114.4.

---

<a id="new-in-v0250"></a>
## 🆕 New in v0.2.50

### Qwen3.8-27B: several requests at once

- **A fifth request lane.** With `--spec` the draft head kept its own copy of the whole embedding table (1.35 GiB). Its drafts only ever come from the draft vocabulary's prefix, so it now keeps those rows (0.36 GiB at 65,536) and one spare row; when a burst starts from a token past the prefix, that token's row is copied into the spare one. `IE_QWEN35_MTP_FULL_EMBD=1` keeps the whole table.
- **Two requests at once in the both-cards mode.** The lanes' draft rounds were allowed while two lanes decode, which pays in the layer split (each lane's round on its own card) and not in the both-cards mode, where the two rounds took turns. The limit is now the number of stages, and two lanes share each step.
- **Mixed files with IQ4 tensors.** Unsloth's UD-Q5_K_XL has ten IQ4_XS / IQ4_NL tensors (0.42 GiB). They were loaded as F16, and one F16 projection turned the lanes' shared steps off for the whole model. They are now re-rounded to Q8_0 at load (one scale per 32 weights), which keeps every fast path on and takes half the VRAM of the F16 copy. `IE_QWEN35_IQ_Q8=0` restores the F16 route.

Measured on 2 × Arc Pro B70, November 28, `IE_QWEN35_TP=1`, `--gpus 2 --ctx 222222 --parallel 8 --slot-ctx 60000 --spec`, greedy, tok/s of all requests together:

| Requests at once | Q8_0, v0.2.49 | Q8_0, v0.2.50 | UD-Q5_K_XL, v0.2.49 | UD-Q5_K_XL, v0.2.50 |
|---|---|---|---|---|
| 1 | 41.3 | 41.3 | 48.6 | 49.4 |
| 2 | 41.2 | **52.1** | 33.6 | **63.1** |
| 4 | 87.6 | 87.6 | 33.6 | **102.4** |
| 5 (Q8_0) / 8 (UD) | 88.6 <sub>(4 lanes, 8 at once)</sub> | **102.5** | 33.5 | **104.4** |

- **Checked:** the 45-question quiz, 45 of 45 on both files, the Q8_0 run with the same token count as before (the drafts are unchanged). For the IQ4 re-rounding: KL divergence from the F16 route 0.00057 nats (the same file's mode-to-mode difference is 0.0010), perplexity 6.3561 → 6.3518 on 2,047 tokens.
- **Measured and left alone:** with the card-to-card sums removed entirely (a timing test, the output is garbage), plain Q8_0 decode in the both-cards mode goes from 27.8 to 29.9 tok/s. The layout is within about 7 % of what the kernels allow; more speed for one request comes from fewer bytes a token.

---

<a id="new-in-v0249"></a>
## 🆕 New in v0.2.49

### Qwen3.8-27B: one more request lane on the same cards

- **The output head is on card 1 in the both-cards mode** (`IE_QWEN35_TP=1`). v0.2.48 kept the embedding table, the output head and the draft head all on card 0, which left 6.4 GiB free there against 12.1 GiB on card 1. The number of lanes is set by the fuller card.
- **The draft head (`--spec`) held VRAM it never read**, in both modes:
  - its private attention cache was sized to `--ctx` (0.85 GiB at 222,222), though every draft burst starts at position 0 and is a few tokens long. It now holds 256 positions.
  - its F16 copy of the output head (0.67 GB) stayed allocated beside the Q8_0 head it borrows from the model. It is freed.

Measured on 2 × Arc Pro B70, November 28, Q8_0, `--gpus 2 --ctx 222222 --parallel 8 --slot-ctx 60000 --spec`:

| | v0.2.48 | v0.2.49 |
|---|---|---|
| Free VRAM after the load, card 0 / card 1, both-cards mode | 6.42 / 12.09 GiB | 10.83 / 9.15 |
| Request lanes that fit | 3 | 4 |
| Eight requests at once, total | 60.0 tok/s | **88.6** |
| Four at once, layer split | 40.3 tok/s | **61.3** |

One request alone is as fast as before, and a 45-question quiz gives the same 45 answers with the same token count.

---

<a id="new-in-v0248"></a>
## 🆕 New in v0.2.48

### Qwen3.8-27B: both cards on every layer (`IE_QWEN35_TP=1`)

The 27B is a dense model: every token reads all of its weights. In the layer split, card 0 runs the first half of the layers while card 1 waits, then they swap, so the pair reads weights at one card's speed. With `IE_QWEN35_TP=1` each card holds half of every weight matrix and both read at once; the halves are summed card to card after each block.

This mode existed since August as an experiment and was written off after wrong results. The cause was a race, not the design: a kernel on one card does not wait for an event from the other card's queue (`depends_on` and a barrier are both ignored across devices), so a card sometimes summed a buffer the other card was still writing. Each card's thread now waits on the host for the other card's copy.

Measured on 2 × Arc Pro B70, November 28, Q8_0, `--gpus 2 --ctx 222222 --parallel 8 --slot-ctx 60000 --spec`:

| | layer split | `IE_QWEN35_TP=1` |
|---|---|---|
| Decode, greedy, short prompt | 30.8 tok/s | **46.2** |
| Decode, temperature 0.7 | 23.3 | **35–39** |
| Decode at 18K tokens of context | 19.9 | **29.5** |
| Reading a new prompt | **2,467 tok/s** | 1,504 |
| Eight requests at once, total | — | 60.1 tok/s |

- **It is opt-in** because a new prompt is read 39 % slower. With the prompt cache a conversation reads only what is new each turn, so an agent session is faster overall; a workload of long, never-repeated prompts is not.
- **Checked:** a 45-question quiz, 45 of 45 in both modes; the KL divergence between the two modes on the same Q8_0 file is 0.0010 (`ie-q27-ppl`), the size of an fp16 rounding difference.
- **Other quants in this mode** (temperature 0.7 with `--spec`; KL against Q8_0 on the serving path):

| File | Decode | KL from Q8_0 |
|---|---|---|
| Q6_K | 46.8 tok/s | 0.0031 |
| Unsloth UD-Q5_K_XL | 47.1 | 0.0038 |
| Q5_K | 48.8 | 0.0078 |
| Q4_K | 52.4 | 0.0194 |

A file with IQ3 tensors (Unsloth's UD-Q4_K_XL) is refused at load: the engine has no IQ3 kernel.

### A request lane that does not fit is not created

With `--spec --parallel N` the 27B creates a lane on its first request. At a long `--slot-ctx` the cards hold fewer lanes than `--parallel`, and the lane past the limit used to be created anyway: the driver then moved buffers in and out of VRAM and every lane slowed to a crawl. Now a lane is created only if its buffers fit in free VRAM with 1 GiB to spare (the prompt cache's entries count as free, since they are dropped first). Otherwise the request takes another idle lane or waits in the queue, and the log says so once. At the launch above three lanes run and eight requests at once finish at 60.1 tok/s together.

### Fixed: garbage from every lane after two requests overlapped (27B layer split, `--spec`)

- **Seen as:** a reply that starts or turns into one repeated fragment, and every later reply the same, until the model is reloaded. It needed two cards in the layer split, `--spec`, more than one lane, and a second request arriving while the first was still writing.
- **Cause:** the switch that lets the in-place Q8_0 product round its row count up to 64 was one flag for the whole model. Card 0 set it while reading a prompt piece; card 1, at that moment checking another lane's three draft tokens, ran its vocabulary product with the flag on and wrote 64 rows into a 3-row buffer, over the weights of the last layers stored behind it.
- **Fix:** the flag is per card. The 35B's split had the same single flag and gets the same change before it could happen there.
- **Checked:** the sequence that failed every time (six requests, then two started 1 to 3 s apart) and four requests at once, in the layer split; the staggered pair, the quiz and eight at once in tensor parallel; the 35B at `--ctx 262144 --parallel 6`.

### DeepSeek-V4.1: `--vram-reserve-gib 0` no longer over-fills the cards

The reserve is VRAM kept free of experts. At 0 the experts took everything, and the buffers allocated after them (the batch workspace, the elastic block, the serving buffers) pushed the cards past their memory: the driver evicted buffers on every page fault and decode fell under 1 tok/s. The reserve now has a floor of what those later buffers measure, so 0 means "the minimum that works" (5.97 GiB at `--ctx 265000` here).

### Variable-loop Inkling models: fewer passes when the model is already sure

For an Inkling model trained to run its middle block a variable number of times:

- **`IE_INKLING2_PASSES=N`** sets the pass count: 116 / 79 / 59 / 41 tok/s at 1 / 2 / 3 / 5 passes on one B70.
- **`IE_INKLING2_GATE=<0..1>`** in `ie serve` runs one pass, and the remaining passes only when the top token's probability is under the threshold. For a greedy request without penalties the reply is identical to the full-depth one (tokens are emitted after the full-depth check confirms them): 74.1 against 60.5 tok/s at 0.6 on a 90-question quiz, 81 of 81 comparable replies identical. With sampling it is not checked, and it is off by default.
- Inkling 2 Mini itself is trained for three passes; its one-pass token agrees only 77 % of the time, so the gate gains little there.

### Also new

- **`ie-q27-ppl`**: perplexity of a 27B GGUF on the serving path (two cards, either mode), and its KL divergence from a reference run's top-64 probabilities (`--ref-out`, `--ref-in`). The quant table above comes from it.
- **DeepSeek-V4.1 `IE_DS41_PREFETCH`** (off): the next layer's router, applied one layer early, names 67 % of that layer's experts, and a prefetch built on it doubles the hits on streamed experts. The step is not shorter (a layer still waits for its slowest expert), so it stays off; `IE_DS41_LOOKAHEAD_PROBE` prints the measurement.

---

<a id="new-in-v0242"></a>
## 🆕 New in v0.2.47

### Inkling 2 Mini: a full-context main lane beside the sub-agents

Before, `--gpus 2 --parallel N` gave every conversation slot 32,768 positions whatever `--ctx` said, the main conversation's too, and a harness then compacted it to 32K. Now, with `--parallel` above 1 on two cards and `--ctx` above the lanes' size:

- **Card 0 holds one lane at the full `--ctx`** for the main conversation. A request with `"ie_lane": "main"` goes there, and so does any prompt too long for the other lanes.
- **Card 1 holds the other lanes** at `--slot-ctx` when given, otherwise at the most positions that fit. A second `"main"` request takes a free lane there while the main lane is busy.
- **`/props` reports both sizes:** `n_ctx` is the main lane's, and `slot_ctx` is the other lanes'.
- **Images work on every lane.** The image tower on card 0 encodes them for whichever lane runs the request.
- **To turn it off,** set `IE_INKLING2_MAIN_LANE=0` for the old layout, with every lane the same size.

Measured on 2 × Arc Pro B70, November 26, `--gpus 2 --ctx 256000 --parallel 6`:

| | |
|---|---|
| Layout | card 0: 1 lane × 256,000; card 1: 5 lanes × 66,560 (was 6 × 32,768) |
| 1 main + 5 other requests at once | the main one on card 0, all five on card 1, all finished |
| 100,850-token prompt, needle in the middle | found, in the main lane; the same prompt without the mark was routed there too |
| An image on a sub-agent lane and on the main lane | described correctly on both |

### Also new

- **Training tools for a harness** (`scripts/train/`):
  - `dream_rl.py` trains on real Dream agent sessions graded by hidden tests (GRPO, or supervised on the model's own passing sessions).
  - `merge.py` averages several fine-tunes' weight changes onto one base.
  - `coding_dataset/` runs held-out tasks through Dream or straight through the engine, and adds a scorecard and a setup audit.

<a id="new-in-v0246"></a>
## 🆕 New in v0.2.46

### Inkling 2 Mini (`inkling2_loop`)

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) has 26.4B parameters, 128 experts a layer of which a token uses 8, and a loop: layers 6 to 17 run three passes, so a token is 48 layer calls. `ie serve <directory>` runs the publisher's 19 GB checkpoint as it is, with the experts kept in NVFP4 / MXFP8 on the card and decoded in the kernels. The forward pass was checked call by call against the publisher's reference code.

Measured on Arc Pro B70 cards, November 23, single runs:

| Launch | Decode at context 30 / 2K / 8K / 32K | Prompt reading at 2K / 8K / 25K |
|---|---|---|
| One card, one conversation (`--ctx 32768`) | 62.4 / 58.6 / 56.5 / 49.0 tok/s | 734 / 696 / 624 tok/s |
| Two cards, one conversation (`--gpus 2 --parallel 1`) | 82.4 / 78.1 / 75.8 / 64.4 tok/s | 868 / 843 / 789 tok/s |

Many conversations at temperature 1.0, through HTTP, `--gpus 2 --ctx 16384`, a copy of the model on each card:

| At once | Each | Total |
|---|---|---|
| 6 | 38.6 tok/s | |
| 12 | 27.3 tok/s | 302 tok/s |
| 24 (`--parallel 24`) | 18.6 tok/s | 380 tok/s |

- **Two cards on one token.** Each card holds a full copy; attention heads, four of the eight experts and the output rows are split, and the cards exchange results on the device. The output matches one card bit for bit in the checks we ran. On this driver a queue barrier does not order a read of the other card's memory, so the cards synchronise on a flag word.
- **Prompt reading.** Attention shares key tiles across query rows, and the experts run on the matrix engines with the activations fed as fp16 plus their fp16 remainder, which lands within 2e-7 of the fp32 path.
- **A long prompt no longer starves the others.** While other conversations decode, prompt reading gets 45 % of the card's time (`IE_INKLING2_PREFILL_SHARE`). A 25K prompt arriving beside five decoding conversations starts in 98 s and the five keep 49 % of their speed.
- **Images.** Single images, several in one request, images in tool results, and video sent as ordered frames. Images above 4096 image tokens (about 2560 × 2560) are scaled down, which the publisher's code does not do.
- **Sampling on the card.** Temperature, top-k, top-p, min-p and the repetition penalties are drawn on the card for multi-conversation serving.
- **Run-time ablation sets.** A set file beside the model (`ie_ablation.json`) edits the stream as the engine runs. It works only in Mach X; `scripts/inkling2_ablit/bake.py` writes a refusal set into the weights for other runtimes.

Known limits:

- **The draft head is built but not served.** It drafts correctly, but verifying a draft reads every expert its tokens picked, and decoding with it was slower than without it (56 against 60 tok/s on code).
- With several conversations, asking the same prompt twice can differ at a near-tie, because a cached re-ask recomputes the last row with a different attention kernel.
- Contexts above 131K have not been measured on this model.

### Also new

- **Tool-call ids are unique for the life of the server** (`call_<salt>_<n>`). They used to be `call_0`, `call_1`, ... in every response, so a multi-turn client could send back an id that matched several earlier calls. A client that treats ids as opaque strings is unaffected.
- **Xing4.0-29B-A4B** in `ie serve`: Q8_0 and K-quants on two cards, with request lanes.
- **A tool-call guard** keeps the calls a model writes valid for the request's tools (Xing4, DeepSeek-V4.1, the Qwen XML form, MiMo-V2.6). `"ie_tool_guard": false` turns it off for a request.
- **`machx-train` (`scripts/train`)**: LoRA fine-tuning of Inkling 2 Mini on one or two B70 cards, about 370 tok/s on two. It has only had short test runs so far, and no run has yet been shown to improve the model.

## 🆕 New in v0.2.45

### Hy4-flash: the VRAM a short conversation does not need holds experts

Two allocations sat on the cards from the load on, whether a request used them or not: the indexed layers' context cache for the whole `--ctx` (2.4 GiB a card at 262,144) and the image tower (1.2 GiB on the first card). Both are now taken when needed.

- **Elastic context.** An indexed layer's cache is a reserved address range backed for 32,768 tokens. When a conversation grows past a tier (64K, 128K, the full context) the expert slots give up a piece of their VRAM in every layer and the cache maps it; when a conversation at most half the lower tier follows, the piece goes back and its slots are refilled with the best-scoring experts. A page remap, not a copy. A 50,654-token prompt grows the cache in the middle of the read (461–469 tok/s) and, with every expert on the cards' arithmetic (`IE_HY4F_Q8_CPU=0`), produces the same reply token for token as the whole-cache allocation. `IE_HY4F_ELASTIC_CTX=0` allocates the whole cache at load, as before.
- **The image tower loads at the first image.** It is still built at load (so a load that cannot see fails or warns there), measured and freed; the first image of a load takes about 3 s longer, once, and the tower stays resident after it. `IE_HY4F_VISION_LAZY=0` keeps it resident from the load.
- **What it gives.** At `--ctx 262144` on 2 × Arc Pro B70: 160 / 156 → 176 / 164 expert slots a layer. On one reply replayed token for token, 5–8 % fewer experts miss the cards per token and a token takes 2–4 % less time; `ie serve` replies measured 22–28 tok/s that evening on a desktop with other work going on, so the gain is inside the run-to-run spread there. A conversation past 32K tokens gives part of it back, one past 128K all of it.
- **Also in the source:** `ie-hy4flash-run` prints the decode alone by 50 tokens (experts computed on the CPU, their time, the token's time) and can replay a reply from a file for like-for-like timing.

Not kept: the slot count rounded to a multiple of 2 instead of 4 (one card came up with 164 slots on one load and 166 on the next, which changes which experts run where and with it the exact tokens); a smaller prompt workspace (no slots gained).

## 🆕 New in v0.2.44

### Tencent Hy4-flash

Hy4-flash (released November 18: 220B parameters, about 12B active a token) is a 42-layer model with 512 small routed experts a layer of which a token uses 16, four n-gram memories, sliding-window and indexed attention, a SigLIP2 image tower and a draft head. `ie serve <directory>` now runs it: text and images, reasoning split from the reply, tool calls in the OpenAI shape, a prompt cache. One request at a time, two cards.

Measured in `ie serve` on 2 × Arc Pro B70 + 256 GB RAM, `--ctx 262144`, thinking on, November 19. Single runs on a desktop with other work going on; decode moves by about ±2 tok/s between runs.

| | |
|---|---|
| Prompt read, 4,882 tokens | **487 tok/s** |
| Prompt read, 25,332 tokens | **462–470 tok/s** (54 s) |
| Decode, short prompt, greedy | 23.8–25.8 tok/s |
| Decode, short prompt, temperature 0.9 | 22.6–23.0 tok/s |
| Decode after the 25,332-token prompt | 22.4–24.2 tok/s |
| Decode after the 4,882-token prompt | 18.2–21.6 tok/s |
| Load | 73–79 s |
| An image (336 prompt rows) | read correctly; the tower matches the reference within 1.0e-3 to 2.2e-3 |

**The format, and why 8 bits.** The release is bfloat16 and was not trained for a low-bit format, and the model is touchy: on most tokens the 16th and 17th expert candidates are nearly tied, so a small change in the weights changes which experts run. Measured against Tencent's reference code in exact arithmetic on a 554-token chat sample (KL divergence of the next-token distribution, lower is better):

| Experts | KL, the reference's expert picks forced | KL, free-running | Same top token |
|---|---|---|---|
| The reference itself in bfloat16 | | 0.0195 | 525 of 554 |
| 8-bit integers, one scale per 32 weights (what is served) | 0.0002 | 0.0124 | 529 of 554 |
| 5-bit, error-fed rounding plus code flips, all three matrices | 0.0104 | 0.0379 | 512 of 554 |
| 5-bit gate / up, 8-bit down | 0.0057 | 0.0336 | 521 of 554 |
| MXFP4 (the format DeepSeek-V4.1 and MiMo ship in) | | 0.125 | 476 of 554 |

So the experts are served at 8 bits, where the engine sits closer to exact arithmetic than the reference does in bfloat16. The large matrices outside the experts are 8-bit too (KL 0.0007 with the picks forced). The n-gram tables are stored as the exact FP8 values the reference rounds them to (61.5 GB instead of 127 GB, every row compared). 5 bits would put about 60 % more experts on the cards; it was measured and not adopted. `ie-hy4flash-quant` (experts at 4 / 5 / 8 bits on the card, the whole model in under five minutes on two cards) stays in the tree for anyone who wants to try another format against the same yardstick.

**Where the time goes.** At 8 bits an expert is 7.5 MB and a layer's 512 are 3.6 GiB, so two 32 GB cards hold about 160 of each layer's 512. The engine keeps the ones the conversation is using on the cards and computes the rest on the CPU from RAM:

- *Decode:* 130–200 of a token's 656 expert picks miss the cards. Reading them from RAM is 17–25 ms of a 40–47 ms token, at 58–65 GB/s on a machine whose plain read test tops out at 81. The cards' own work is about 30 ms of kernels a token, shared between two cards that take turns. With the CPU work skipped (a timing test with wrong output) decode is 34–35 tok/s: that is the bound for a machine with enough VRAM for every expert.
- *Prompt reading:* a chunk of prompt rows touches nearly every expert, so the missed ones are streamed to the cards over PCIe (from a pinned copy of the pack, about 21 GB/s a card) while the CPU takes the least-used ones. Each expert on a card is read once per 32 of its picks, on the XMX units. For a long prompt the expert slots lend part of their VRAM to an 8,192-row workspace (a page remap, under a millisecond) and get it back, refilled, before the reply starts: 154–163 → 474–487 tok/s on the 4,882-token prompt. Decode right after is about 4 % slower than after the old path.
- *Attention* runs on the XMX units in both phases (decode: 74 → 15 µs a layer-half); the sliding layers' attention runs on both cards at once; the indexed layers pick their keys on the card.

**What did not pay, for the record.** The draft head is ported and matches a PyTorch forward, but it keeps about 1.4 of 5 drafts a round and a multi-token check touches more experts than the cards hold: 8–16 % slower in the server with thinking on, +36–48 % on plain code in the test tool. It is off by default (`IE_HY4F_DRAFT=1`). Merging the small kernels of a layer (2,349 → 2,026 launches a token) gave identical tokens and no speed. Moving experts onto the cards faster during a reply: +1–2 %.

**Making the directory.** The engine reads its own directory, built once from `tencent/Hy4-flash` (the 440 GB bfloat16 release), with the reference environment the model card describes (PyTorch and the transformers build with Hy4-flash):

```bash
python scripts/hy4flash_oracle/pack.py     <download> <dir> --no-experts   # sidecar, config, tokenizer, template
python scripts/hy4flash_oracle/pack_q8.py  <download> <dir>                # the 8-bit expert pack, 147 GiB
python scripts/hy4flash_oracle/make_selfcontained.py <download> <dir> --link-tables
ie-hy4flash-run <dir> --pack-tables                                        # the n-gram tables as exact FP8, 61.5 GB
python scripts/hy4flash_oracle/make_selfcontained.py <download> <dir>      # drops the links to the download
cp scripts/hy4flash_oracle/expert_ranking.u32 <dir>/                       # which experts start on the cards
ie serve <dir> --ctx 262144
```

The directory is 225 GB and no longer needs the download. These are the steps the measured directory was built with over two days; the sequence as a whole has not been re-run from a fresh download.

**Requirements and limits.**

- The 8-bit pack is pinned in RAM (about 158 GB) so the cards can pull experts from it directly: this is a 256 GB machine's configuration. `IE_HY4F_PIN_PACK=0` maps the file instead (prompt reading is then slower).
- One request at a time; no request lanes yet.
- Two cards were measured. One card and three or more were not.
- The Tencent Hy licence applies to the weights and to anything made from them.

### Sampling without a top-p cut

The host sampler shared by DeepSeek-V4.1, MiMo-V2.6 and Hy4-flash sorts only as far as the top-p nucleus reaches. With `top_p` 1 there is no nucleus to reach, and it grew its sorted prefix to the whole vocabulary: a full sort a token. It now stops as soon as the draw (or the `min_p` floor) is settled inside the prefix: 9.3 → 1.3 ms a row in its test, the same pick for the same seed in 720 of 720 cases, and Hy4-flash at temperature 0.9 goes 20.0 → 22.7 tok/s. Requests that set `top_p` below 1 were already fast.

### DeepSeek-V4.1: a parked conversation stays in RAM

The prompt cache keeps other conversations' state in host RAM only while a floor of memory stays available. The floor was 24 GiB, and the expert tier leaves 20–24 GiB on a 256 GB machine, so nearly every slot was refused: a 145K-token conversation was re-read in full twelve times in one day whenever another conversation had used the lane. The default is 12 GiB (`IE_DS41_CACHE_KEEP_FREE_GIB`); with it the same switch back takes a quarter of a second.

## 🆕 New in v0.2.42

### DeepSeek-V4.1: the fixed VRAM expert set follows the conversation

v0.2.41 let the RAM set follow the traffic (an expert read from NVMe takes the coldest RAM expert's place). The VRAM set was still fixed by the ranking file: its experts have no copy in RAM, and RAM is full, so they cannot simply be made replaceable. Now, at the end of a decode step, the hottest RAM expert the step found in a replaceable slot trades places with the coldest fixed-set expert the step did not use: the old one is read back into the newcomer's place in RAM, the newcomer is copied into the fixed slot. A step's uploads also go to the experts used most lately. No extra RAM or VRAM. Default on; `IE_DS41_EXCHANGE=0` turns it off.

Measured on 2 × Arc Pro B70 + 256 GB RAM, `--gpus 2 --ctx 265000 --parallel 4 --slot-ctx 75000 --prefill-chunk 2048 --thinking on --reasoning-effort high`, temperature 1.0, the v0.2.41 conversation (a 7.7K-token document, then prose / code / prose turns of 450 tokens). Single runs; both columns were measured the same day (the v0.2.41 section's 13.9 tok/s was a slower day for the whole machine).

| | v0.2.41 | v0.2.42 |
|---|---|---|
| Decode, all three turns | 16.4 tok/s | **17.7 tok/s** |
| Experts computed on the CPU per token | 58 | 45 |
| Three requests at once (different tasks, two turns each), together | 13.8 tok/s | **17.2 tok/s** |

With the CPU leg off (`IE_DS41_CPU_MISS=0`, the bit-exact mode) and greedy sampling, the replies are identical with the exchange on and off (2,458 exchanges in that run).

What did not work, for the record: the first version exchanged whenever a candidate had twice the recent use, about six times a token. Each exchange costs about 0.8 ms of the card, so it took back five of the six milliseconds the better set saved (16.4 → 16.6 tok/s). The replay of the recorded trace found the settings that keep the set nearly as good with a fifth of the exchanges (four times the recent use, a longer memory, eight steps of rest for a layer after one) and predicted the 0.9 exchanges a token that the real run then showed.

MiMo-V2.6 can use the same exchange (`IE_DS41_EXCHANGE=1`) when the RAM for `IE_MIMO26_ADAPTIVE=1` is not there: 19.5 → 21.0 tok/s, against 25.7 for adaptive residency.

### Flash-Next: two flags that were dropped without a word

Both were found by a user on a four-card box ([issue #3](https://github.com/Red-Weasel/machx-inference-engine/issues/3#issuecomment-6805091553)).

- `--no-prompt-cache` at one request lane now reads every prompt from its first token. It was ignored: a prompt that continued the previous one still reused it. With `--parallel` above 1 a lane still continues its own conversation, and the load says so; the per-request log line states the cached tokens either way.
- `--prefill-chunk N` is not used by Flash-Next, which reads in chunks of 4096 (the fastest measured). The load now says so and names `IE_Q4E_PREFILL_CHUNK=N`, the switch that does change it.

### A container build, and the first four-card numbers

`Containerfile.b70` at the top of the tree is a contributed, pinned container build (oneAPI 2026.0.0, compute-runtime 26.35.39758.10, IGC 2.41.5) with a slim runtime image: `podman build -f Containerfile.b70 -t machx-b70 .`. It is shipped as its author built and ran it on four Arc Pro B70 cards with v0.2.39; we have not built it in our own CI yet.

The same user measured v0.2.39 on four physical B70 cards (Flash-Next Q8_0, one stage a card, one request lane, no draft head, ctx 262144), from the server's own log lines with 0 cached tokens. Their caveats apply: single observations per arm, warm caches, not a general speedup estimate.

| Prompt | Deep pipeline (default) | `IE_Q4E_NO_DEEP_PIPE=1` |
|---|---|---|
| Prose, 33,804 tokens | 564 / 549 tok/s | 414 / 432 tok/s |
| Code, 8,768 tokens | 599 / 564 tok/s | 416 / 427 tok/s |
| Code, 34,370 tokens | 836 / 824 tok/s | 494 / 503 tok/s |
| Filler with a hidden code, 195,432 tokens | 1,171 tok/s | 499 tok/s |

Replies were byte-identical across the arms, decode ran at about 31 tok/s, and the hidden code was returned at every length up to 195K tokens. The device loss they reported on v0.2.38 happened with `IE_Q4E_NO_PIN_BANKS=1`, the case v0.2.39 moved onto pinned staging by itself; their v0.2.39 runs showed no fault.

---

<a id="new-in-v0241"></a>
## 🆕 New in v0.2.41

### DeepSeek-V4.1 and MiMo-V2.6: the expert sets follow the conversation

Both models are larger than the two cards, so each layer's experts live in three places: VRAM, pinned system RAM (computed on the CPU or uploaded when needed) and, for DeepSeek-V4.1, the NVMe drive. Until now a ranking file fixed which expert lives where, on the reasoning that training equalises expert use and no replacement policy can beat a fixed set. A recorded trace of real decode traffic says otherwise: expert use is strongly recent, and a change of subject (prose to code) moves it.

`IE_DS41_PICK_TRACE=<prefix>` records every expert a decode step uses and where it lived; `scripts/ds41_cache_sim.py` replays the record through other policies without a GPU. The replay predicted the MiMo result below within 1.5 points before any engine code was written.

**DeepSeek-V4.1, default on** (`IE_DS41_PROMOTE=0` turns it off). A decode step that reads an expert from the NVMe tier already holds its bytes; when that expert has been used more lately than the layer's coldest RAM expert, the bytes are copied into that expert's place in RAM and the two trade tiers. No extra RAM, no extra read.

Measured on 2 × Arc Pro B70 + 256 GB RAM, `--gpus 2 --ctx 265000 --parallel 4 --slot-ctx 75000 --prefill-chunk 2048 --thinking on --reasoning-effort high`, temperature 1.0, one conversation: a 7.7K-token document, then three turns of 450 tokens (prose, C++ code, prose). Single runs.

| | v0.2.40 | v0.2.41 |
|---|---|---|
| Decode, prose / code / prose turn | 12.4 / 6.9 / 10.6 tok/s | **14.1 / 13.1 / 14.6 tok/s** |
| Decode, all three turns | 9.4 tok/s | **13.9 tok/s** |
| Expert uses served from NVMe, card 0 / card 1 | 7.2 / 5.6 % | 1.3 / 0.6 % |
| Prompt reading (7.7K tokens) | 238 tok/s | 244 tok/s |

The code turn's first 100 tokens ran at 8.6 tok/s and the rest at 15.5: the set adapts within about a hundred tokens of a change of subject. With the CPU leg off (`IE_DS41_CPU_MISS=0`, the bit-exact mode) and greedy sampling, the three replies are identical with promotion on and off (3,581 promotions in that run).

**MiMo-V2.6, opt-in** (`IE_MIMO26_ADAPTIVE=1`). No fixed VRAM set: every slot starts from the ranking file and is then replaced by recency; the uploads a decode step already made go to the experts used most lately; a prompt read may only replace the 8 coldest slots of a layer, so reading does not flush the set. The cost is system RAM: every expert keeps a pinned copy (149.8 GiB, about 34 GiB more than before), which is why it is not the default. When RAM is short at load the engine says so and serves on the fixed set.

| `--gpus 2 --parallel 1`, same conversation | fixed set | `IE_MIMO26_ADAPTIVE=1` |
|---|---|---|
| Experts not in VRAM when a step needs them, card 0 / card 1 | 52.0 / 42.6 % | 36.4 / 24.9 % |
| Decode, greedy, ctx 200000 | 21.0 tok/s | **27.6 tok/s** |
| Decode, temperature 1.0, thinking on, ctx 250000 | 19.0 tok/s | **23.9 tok/s** |
| Prompt reading (8.2K tokens) | 646 tok/s | 653 tok/s |

Single runs on one conversation; MiMo's output is not deterministic run to run (its CPU expert leg), so the texts of the two arms differ. Raising the share of misses that is uploaded did not help with it on (0.4: 24.4 tok/s, 0.6: 18.9).

Not built yet: the same exchange between VRAM and RAM for DeepSeek-V4.1, where RAM is too full for MiMo's "every expert has a RAM copy" (the replay: experts not in VRAM 44 → 33 % and 34 → 26 %).

### A Flash-Next load without its image encoder file is text-only again

v0.2.40 refused to load Flash-Next when no mmproj file was beside the model. The encoder is still loaded at the start whenever the file is there; without it the model loads text-only with a warning that says what to add, and image requests are refused by name. `IE_VISION_REQUIRED=1` keeps v0.2.40's behaviour, and a file `ie.env` beside the `ie` binary can hold `IE_NAME=value` defaults for one machine (the environment wins).

---

<a id="new-in-v0240"></a>
## 🆕 New in v0.2.40

### Flash-Next decodes 24 % faster, with identical output

Measured on 2 × Arc Pro B70, UD-Q4_K_XL, `--gpus 2 --ctx 262000 --parallel 4 --slot-ctx 75000 --spec --spec-k 3`, one conversation at 33–39K tokens (6 turns of 300 tokens, each after a ~1K-token tool result). Greedy replies are byte-identical to v0.2.39 in every comparison below.

| | v0.2.39 | v0.2.40 |
|---|---|---|
| decode, greedy | 37.3 tok/s | **46.2 tok/s** |
| decode, temperature 1.0 | 36.6 tok/s | **44.9 tok/s** |
| a plain step | 29.1 ms | 26.9 ms |
| a 4-row speculative round | 73.2 ms | 59.6 ms |
| the 33.4K-token prompt, read cold | 37.0 s | 33.1 s |
| ~1K new tokens a turn | 333 tok/s | 396 tok/s |
| expert slots a layer at the load (card 0 / card 1) | 221 / 185 | 304 / 280 |
| free memory on the cards while serving | ~2.2 GiB (of a nominal 4) | ~1.0–1.6 GiB |
| one lane (`--parallel 1`), decode | 38.2 tok/s | 45.9 tok/s |

A profile came first. Flash-Next has 512 experts a layer and two 32 GB cards hold about 40 % of them, so a decode step missed ~36 experts and a 4-row speculative round ~141, each a 3 MiB upload at the PCIe rate; a quarter of a round was the card waiting for those uploads. Attention does not matter here: its cost is the same at 3K and at 39K tokens.

- **Cached experts compute while missed ones upload.** The kernels of the experts already in the cache are launched first; the uploads stream beside them and only the missed experts' jobs wait. A first version that merely reordered the launches gained nothing — the small job table's upload sat behind the expert uploads on the copy engine and held everything back. `IE_Q4E_HITS_FIRST=0` = the old order. **+8 %.**
- **The speculation guard re-tries after 6 plain steps, not 48** (`IE_Q4E_MTP_OFF_STEPS=N`). With rounds cheaper, the text passes the break-even again long before 48 steps are over. **+6 %**, on the request lanes and on one lane.
- **The token embedding lives in system RAM.** The 1.2 GiB table sat on both cards (the second only embeds the draft head's 1–3 tokens a round). Rows are now gathered on the host and uploaded, 5 KiB each: 17 more expert slots a layer on each card. Costs 1.2 GiB of RAM for each stage that embeds. `IE_Q4E_HOST_EMBED=0` keeps it on the cards. **+2.7 %.**
- **Lane 0's context grows with its conversation.** The lane that holds the whole `--ctx` (lane 0 with `--parallel N`, the only lane at `--parallel 1`) took 4.3 GiB on card 0 and 4.8 GiB on card 1 from the first token. They now start at 16,384 tokens and grow in 32,768-token steps before a longer prompt is read (rows saved to RAM, slots taken from the expert cache, buffers remade, rows restored: about a second a step at 100K tokens). The cache keeps what the conversation does not use yet. Gated on a conversation from 83K to 123K tokens with a history edit and a second conversation beside it, and the same on one lane: identical replies. `IE_Q4E_ELASTIC_CTX=0` = allocated whole. **+3.8 %** at 33–39K, less as a conversation nears the full context.

- **The cards are filled to a real margin.** The expert cache used to be sized before several workspaces existed, against an estimate plus a 4 GiB reserve; in practice ~2.2 GiB stayed free, and with the elastic context ~3.8 GiB. The cache is now sized last, against the memory really left, with a 1 GiB reserve (`IE_Q4E_RESERVE_GIB=N.N`) plus the image encoder's scratch on its card. Probed through a load, a 33K read, a 1024 × 1024 image, a second lane's wake and a context growth: nothing after the load took more than 0.25 GiB. **A guard** checks free memory at every request's start and has the cache give slots back below 384 MiB (another process, the driver's own growth), so an over-committed card — where the driver starts moving device memory and decode falls to a fraction of a token a second — is not reached silently. `IE_Q4E_VRAM_GUARD=0` = off.

### Several agents at once

The same launch with C conversations decoding at once (short 4K-token conversations, 300 tokens each, greedy; `--parallel 4` for up to 4, `--parallel 8 --slot-ctx 32768` for 8, `--parallel 16 --slot-ctx 16384` for 16). Tokens a second of all conversations together:

| conversations at once | v0.2.39 | v0.2.40 | each, v0.2.40 |
|---|---|---|---|
| 1 | 35.3 | 44.8 | 44.8 tok/s |
| 2 | 55.7 | 66.7 | 33.3 |
| 4 | 59.8 | **90.0** | 22.5 |
| 8 | 65.0 | **110.8** | 13.8 |
| 16 | 47.6 | **109.2** | 6.8 |

v0.2.39 lost ground past 8 conversations (every awake lane took expert slots from a cache that was already short); v0.2.40 holds its ceiling of about 110 tok/s from 8 on.

### Flash-Next always reads images

The image encoder is part of the load at every lane count: its weights go up before the expert cache of its card is sized and its scratch is reserved, so the first picture allocates nothing. Without an mmproj file beside the model (or `--mmproj`) the model loads text-only and says so; `IE_VISION_REQUIRED=1` makes that load fail instead, naming the files to add (v0.2.40 failed it always; v0.2.41 made that a choice).

### Measuring it

- `ie-qwen4exp-profile <gguf> [gpu] [ctx] [depth]`: a plain step against 2- and 4-row verify forwards, kernel by kernel, at any depth, with miss counts; with `IE_QUEUE_PROFILING=1` or without (true wall time).
- Counters, all off by default: `IE_Q4E_FWD_STATS=1` (forwards by kind: wall, expert accesses, misses, evictions), `IE_LANES_ROUND_STATS=1` (plain steps and rounds: tokens, pipe / draft / sampling ms), `IE_Q4E_MTP_STATS=1` (the draft head's step), `IE_ALLOC_LOG_MIB=N` (every device allocation of N MiB or more).
- `tests/unit/fill_overlap_bench`: does a cache fill run beside a compute kernel on this card, alone and in a 24-layer stage in miniature.

### Tried and left off

- The per-layer router copy and job table as compute-queue kernels (`IE_Q4E_KCOPY`): 3.7 % slower / no change.
- The existing segmented-LRU eviction (`IE_Q4E_ECACHE_SLRU=1`): more misses than the default on real traffic.

### What is still slow, and not checked

- The draft head costs 9 ms of a 60 ms round, and its expert bank holds 2.4 GiB of card 1.
- A ~1K-token tool result still reads at ~370 tok/s: each chunk streams most of the expert bank across PCIe.

---

<a id="new-in-v0239"></a>
## 🆕 New in v0.2.39

### Long conversations stop re-reading themselves (Flash-Next, request lanes)

With `--parallel N` a lane's prompt cache was all or nothing: one changed token anywhere in the history re-read the whole prompt. In one 37-hour session at `--parallel 4 --spec`, ctx 262000, that happened 53 times and cost 7,711 seconds — the worst single read took 332 s for 215,566 tokens.

- **Restart points on every lane.** While a prompt is read, every stage keeps copies of its recurrent state: every 8,192 tokens and at the last four turn boundaries, in pinned system RAM, allocated on first use. A prompt that changed its history is read from the copy below the change; the KV rows under it never left.
- **Gated byte-identical** to `IE_Q4E_LANE_LADDER=0` on a 33.6K-token prompt at 2 cards, 4 lanes, `--spec`: alone, with a second lane decoding the whole time (the read goes through the lane pipe), and on a 4-stage chain.

  | Request | Before | Now |
  |---|---|---|
  | One word changed 85 % into the prompt | 38.3 s (33,584 tokens read) | 14.6 s (9,008 read) |
  | The last assistant turn rewritten | a full re-read | 30 tokens read |
  | The first word changed | a full read | a full read (nothing can be reused) |

- **A restart point never steals a lane.** It makes a lane the prompt's own only when the prompt is that lane's conversation — about as long as it, or sharing at least half of it.
- **The log names the cause.** `[q4e lanes] lane L: the prompt (N tokens) leaves the lane's conversation (S tokens) at token X (P % in), after "…": the conversation went on "…", the prompt goes on "…"`. `IE_Q4E_DIVERGE_LOG=0` drops the text.
- **Soaked** for 40 minutes on that launch (`scripts/soak/`): 116 turns up to 118K tokens with 36 in-place history edits, a repeated greedy job whose reply never changed, client disconnects and bursts — no GPU fault, no error line, 972,064 tokens not re-read.

### A reference check for any architecture and any quant

`scripts/mini_oracle/generic_mini.py` builds a tiny random model with transformers, converts it with llama.cpp's own converter (or re-quantizes it with `llama-quantize`), runs the engine on it and compares every step's logits with the reference — about a minute a shape, no download, and a planted bug must fail each check. What it found:

| Found | Now |
|---|---|
| A matrix width that is not a multiple of 64 aborted the load (10 kernels) | Fixed, with a regression test |
| Every Llama / Mistral / Granite file in Q8_0 or Q5_K was refused | Fixed |
| `qwen35moe` read no shape from the file | The shape is read; a shape other than 35B-A3B's is refused with a message naming both |
| `moe_router` did nothing for any shape but 256 experts / top-8 | A general router, unit-tested on 7 shapes |
| The shared expert ran at the routed experts' width | Its own width |

Passing against the reference: qwen3, qwen2, llama, mistral, granite, qwen35 (Q8_0); llama Q4_K_M, qwen3 Q5_K_M, qwen2 IQ4_XS, qwen3moe Q4_K_M / Q6_K. Still refused: a Q8_0 token embedding on qwen3moe / qwen3next, and `qwen35moe` shapes other than 35B-A3B (their decode rows still leave the reference on random-weight models).

### Intel GPUs without a matrix engine

A GPU with no XMX (an integrated Xe-LPG, for one) now serves the dense models (qwen3 / qwen2 / llama family) with no switch: the engine sees the missing capability and takes its SIMD kernels. On an Arrow Lake integrated GPU a 2-layer test model matches the reference (cosine 0.999998). Other architectures still need XMX.

### Stability and tooling

- `IE_Q4E_NO_PIN_BANKS=1` (the low-RAM mode) stages expert uploads through pinned memory by itself, so the copy engine never reads pageable file memory. No speed cost in that mode (347 vs 357 tok/s reading); replies identical. `IE_Q4E_PINNED_UPLOADS=0` keeps the old direct copies.
- `scripts/soak/soak.sh` — the traffic gate above, for any launch line.
- `scripts/ci/host_tests.sh` and a GitHub Actions workflow: the 19 unit tests that need no GPU, built with plain g++ on every push.
- `scripts/compare/head_to_head.sh` — Mach X against llama.cpp builds on the same box and the same file, losses included.
- `IE_Q4E_PICK_TRACE` + `scripts/q4e_cache_sim.py` — record the expert accesses of real traffic and replay them through other cache policies. First result: an opt-in segmented LRU (`IE_Q4E_ECACHE_SLRU=1`) would miss 31–39 % fewer decode accesses on mixed four-lane traffic, and measured no decode gain in a single conversation (37.5 vs 37.2 tok/s) — so it stays off.

---

<a id="new-in-v0238"></a>
## 🆕 New in v0.2.38

### Flash-Next on three or more cards: every stage reads the prompt on its own thread

The N-stage chain (v0.2.35) overlapped only stage 0 with the rest. While stage 0 read chunk k + 1, stages 1 … N − 1 read chunk k one after another on a single thread, so on four cards three stages waited in line. Now every stage after the first runs on its own thread, chunk k on stage s beside chunk k + 1 on stage s − 1, and an N-card prompt read is bounded by the slowest stage. This is GitHub [issue 3](https://github.com/Red-Weasel/machx-inference-engine/issues/3)'s finding 7, rebuilt on our gates. The reporter measured +49–52 % prompt reading at 16K+ tokens on four B70s with their version.

- **The two races the reporter hit are designed out**, in one small header (`include/ie/deep_pipe.hpp`):
  - A stage's part of a chunk waits for its producer *and* for its own previous chunk, whatever either returned, so a stage is never driven by two threads.
  - The futures are shared and captured by value.
  - Chunk k's handoff buffer is ring slot k mod N, written only after the last stage is done with chunk k − N.
- **`deep_pipe_test`** (host-only, also clean under ThreadSanitizer) runs fake stages through the ring. Every value arrives intact, every stage sees its chunks in order, and no stage ever runs on two threads. A latch that only the next stage can open proves the stages really overlap, and an error drains without running a later part.
- **Measured** on the real UD-Q4_K_XL file at four stages, two per card (`IE_Q4E_LOGICAL_CARDS=2 --gpus 2`, ctx 32768), with a 12,069-token prompt:

  | `ie serve` | before | now |
  |---|---|---|
  | one request (`--parallel 1`) | 572 tok/s | **910 tok/s** |
  | request lanes (`--parallel 4`) | 610 tok/s | **975 tok/s** |
  | two stages on two cards (unchanged) | 921 tok/s | 921 tok/s |

  The replies to the prompt and to a follow-up turn are byte-identical in every row (the deep and the previous form, one request and the lanes, two and four stages); the follow-up restarts from the prompt cache in ~0.6 s. On four real cards each stage has a card to itself, so the gain should be larger, but we cannot measure that here.
- Restart points, the draft head's record and the request lanes' prefill all run through it. Two cards are unchanged (there is no middle stage to overlap). `IE_Q4E_NO_DEEP_PIPE=1` gives the previous form, and the startup log names the deep pipeline when it runs.

<a id="new-in-v0237"></a>
## 🆕 New in v0.2.37

### Qwen 4, day one: the shapes it may ship in, tested before the weights exist

Qwen 4's tiers are not out, and the rumoured ones differ from Flash-Next in size and layout. The new mini end-to-end check, [`scripts/qwen4exp_oracle/mini_gate.sh`](scripts/qwen4exp_oracle/README.md), builds a 4-block model with seeded random weights from the Hugging Face reference classes, writes it as a GGUF in llama.cpp's `qwen4exp` layout with every converter transform applied, runs the engine on it three ways (token-by-token decode, one prefill, a prefill split in two) and scores the logits against the reference's. It needs no download and takes about 30 s a shape. A negative control (one wrong norm transform in one block) must fail, and does.

- **Found and fixed:** hidden 5120 lost the GPU (the per-layer-embedding kernels and the dense-matmul scratch were sized for Flash-Next's 2560); a file without the QSA indexer was refused (it now attends densely); a dense model (no experts, a SwiGLU FFN in every block) was refused and now runs through the int-dot GEMV, the batched rows and the s8 GEMM; the `qwen4` / `qwen4moe` arch names read with the file's own key prefix.
- **15 shapes match the reference:** Flash-Next's own, 4 KV heads, no indexer, hidden 5120, dense at 2560 and at 5120 (with 4 KV heads and no indexer), head_dim 128, 32 Q / 8 KV heads, 64 experts top-8, 32 DeltaNet value heads, no per-layer embedding, 8 hyper-connection streams, low rank 512, a fused gate/up bank and the `qwen4` arch name. Decode rows and a prefill split in two reach cosine ≥ 0.999, a one-shot prefill ≥ 0.9998; rows where the reference's router scores nearly tie are held to 0.995, because F16 routing may pick the other expert there.
- The dense and hidden-5120 shapes, given the real tokenizer, pass `ie preflight` and answer a chat through `ie serve` on one card and on a two-card split.
- **Fused gate/up expert banks** (llama.cpp's `--fuse-gate-up-exps`, `ffn_gate_up_exps`) load, in the model and in an MTP head file: each expert's halves are split while the bank is copied to pinned host memory, so every kernel is unchanged, and the logits are byte-identical to the separate-bank file's. They were refused before.
- **On four cards:** checked on a 4-stage chain, two stages per card here (`ie-qwen4exp-run2 <file> 4 2`, the `--gpus 4` split): the real Flash-Next file and 8-block mini models with Q8_0 expert banks (Flash-Next's shape, dense, hidden 5120, fused banks) give logits bit-identical to one card, and `ie serve` of the dense shape on four stages answers exactly as on one card and on two.
- The real Flash-Next file's output is bit-identical before and after these changes.

### Flash-Next decodes faster again, with the same tokens

- **The hyper-connection mixing reads the file's 8-bit blocks** at decode and verify instead of F16 copies (half the bytes at 97 sites a step): the mixing 3.24 → 2.19 ms a step, two cards 44.3 → 47.2 tok/s. `IE_Q4E_HC_Q8=0` is the F16 path.
- **Expert routing on the GPU when it pays:** while the decode miss rate stays at or below 2 %, a MoE layer routes on the device straight into the expert-job table, and a missed expert is read from pinned host memory in place. The host routes with the device's arithmetic bit for bit, so the side never changes a token. Two cards 47.1 → 49.7 tok/s; a cold one-card cache stays on the host. `IE_Q4E_DEV_ROUTE=0` is host routing.
- **The QSA decode attention splits a head's keys into 64 tiles** (was 16): 131 → 44 µs a layer, the one-card step at ~3.1K context 21.0 → 20.1 ms of GPU time. `IE_Q4E_QSA_TILES=16` gives v0.2.36's sums bit for bit.
- Two cards **44.4 → 49.7 tok/s** over v0.2.36 (`ie-prompt-bench`, UD-Q4_K_XL, measured at each step). Every step was checked with the batched-verify probe, lossless speculation and the greedy text.

### EXL3: all three exllamav3 codebooks

turboderp's Flash-Next EXL3 quants use the `mul1` codebook, and the EXL3 kernels decoded only the default one (3INST), so they would have read such tensors as wrong values without a word. The kernels now decode 3INST, mcg and mul1 (device == host on all 65,536 codes of each). The importer refuses an `.mcg` / `.mul1` tensor by name until the GGUF carries its codebook. Flash-Next itself has no EXL3 path yet.

### What is still not checked
- A dense model's MTP draft head is refused (serving uses lookup drafts), and a dense model's request lanes decode one at a time (no row batching).
- A per-layer embedding on more than one block, or with a geometry other than Flash-Next's, is refused by name: no converter writes one yet.
- Tensor names a release adds that nobody has published cannot be tested before the files exist.

<a id="new-in-v0236"></a>
## 🆕 New in v0.2.36

### Qwen 4, day one: Flash-Next's every community quant streams natively

Qwen3.8-Flash-Next (`qwen4exp`) is the preview of Qwen 4's architecture. The Unsloth UD-Q5_K_XL, UD-Q6_K_XL and Q8_0 builds — and the Qwen 4 builds that will follow the same recipe — carry Q8_0 down banks on every layer and Q5_K / Q6_K / Q8_0 gate/up banks; bartowski's carry Q5_0 down banks. The engine streamed only Q4_K gate/up and Q5_1 down banks raw and dequantised everything else at load to a pinned host F16 copy (2 bytes an element): the Q8_0 file needed about 225 GiB of RAM and ran at 0.7 tok/s for the [issue 3](https://github.com/Red-Weasel/machx-inference-engine/issues/3) reporter.

- **New bank kernels** stream Q8_0, Q5_K, Q6_K, Q5_0 and Q4_0 banks as they lie on disk at every MoE site — decode, the speculative verify, the prefill tiles, the row batches — one column walk per type shared by every variant, so each is bit-identical to the solo kernel (`ie-qwen4-bank-test`, against an fp64 reference). On real banks the raw path is 4.5–4.8e-4 from fp64 where the old F16 copy was 1.0–1.8e-2. `IE_Q4E_RAW_KQ=0` is the old copy.
- **Proven on the real files:** Unsloth's UD-Q6_K_XL and Q8_0 builds load with every bank streaming raw, score 5.470 and 5.473 perplexity on the same prose the Q4 file scores 5.491 on, and decode losslessly under speculation with either MTP head. Integer-dot Q5_K / Q6_K gate/up kernels (decode and prefill) run at 308–395 GB/s where the floating-point unpack ran ALU-bound at ~100 GB/s: on UD-Q5_K_XL two-card decode 32.3 → 34.1 tok/s and prefill 104 → 124 tok/s for 0.3 % perplexity, the same int8-activation trade the Q4_K path makes (`IE_Q4E_KQ_INTDOT=0` keeps the unpack). int8-DPAS gate/up tiles and exact-int f16-DPAS down tiles for the Q8_0 banks: the Q8_0 build's two-card prefill 87.4 → 103.9 tok/s, perplexity 5.473 → 5.443.
- **The loader takes what the converters write:** llama.cpp's merged tensors (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`), every dtype with a reference dequant, the n-gram table in Q5_0 / Q5_1 / Q4_0 / F16 / BF16 / F32 beside IQ4_NL / Q8_0. A fused `ffn_gate_up_exps` bank is refused with the reason.
- **The MTP draft head in llama.cpp's layout:** Unsloth's `MTP/mtp-Qwen3.8-Flash-Next-{Q8_0,shared-Q8_0}.gguf` (a 49th block, `blk.48.nextn.*`) or a main file converted with the head inside; found beside the model, in `../MTP/` or inside it, and `--spec-head` takes either. Unsloth's head is lossless against plain greedy decoding like ours.
- **The config reader takes llama.cpp's hyperparameters:** a per-block `attention.recurrent_layers` schedule, `full_attention_interval` defaulting to 4, head counts and the expert FFN size as per-block arrays, the MTP blocks counted in `block_count`; where the kernels are fixed (a QSA compress ratio other than 4, a top-k not a multiple of 4) the load names the limit instead of selecting the wrong blocks. A `qwen35` pre-tokenizer matches the HF tokenizer on 30 of 30 golden lines.
- **Found and fixed on the way:** the batched-verify probe had not been bit-identical to serial decode for batches above four rows since the hyper-connection mix got its small-batch grid (the two grids add the fp32 sums in a different order); the verify path runs the mix in four-row pieces now. The default speculative shape (four rows) never was affected.

### Flash-Next decodes faster, with identical output

Measured on the UD-Q4_K_XL file with `ie-prompt-bench` (two cards, 128 tokens × 3) and the kernel profiler at ~3K tokens of context on one card; every change was checked bit-identical (the batched-verify probe, lossless speculation, the greedy text byte for byte):

- **Fewer launches a MoE layer:** SwiGLU fused into the grouped gate/up kernels, the ordered reduce + the shared expert's gated add + the cast in one launch, one pick-table copy a layer, the shared expert through the batched int-dot path (17 launches + 2 copies → 12 + 1 a layer); the hyper-connection combine fused with the next mix's norm; the shared expert queued behind the router read so the GPU works while the host routes.
- **The QSA decode attention 3× faster:** the query row in registers, the next key's rows loaded before the current key's softmax chain, the per-lane arrays sized at compile time (a runtime trip count had sent them to private memory): 393 → 131 µs a layer.
- **The router GEMV 4× faster:** the F16 rows kernel read each row's activation from global memory inside its loop; one row now runs the plain kernel and 2–8 rows stage their activations in shared local memory (the router 29 → ~7.7 µs a call; the speculative verify's four rows 37 → 12 µs).
- Two cards **41.1 → 44.4 tok/s**; the step at ~3K context **26.2 → 21.0 ms** of GPU time (wall 33.2 → ~28 ms).

### A request's own text can no longer forge a control token

Every chat renderer built its prompt by joining the template's markers with the request's strings, and the serve tokenised the whole string with special-token matching on — so the spelling of a control token inside a user message, a tool result or a tool argument (a page a tool fetched, say) became that control token: it could open a turn, end the model's reasoning or open a tool-call block. Now only the markers the template itself inserted are control tokens, the rule the official DeepSeek API states: `Tokenizer::encode` takes the byte ranges of the request's text and keeps a spelling inside them as text, and every renderer records those ranges (DeepSeek-V4.1, ChatML / Qwen, GLM5, MiMo, Laguna, Inkling, Llama-3, Mistral, R1-distill, DeepSeek-V4, Granite, Gemma, gpt-oss). No request is refused for it and nothing changes for a request without a spelling in its text: the golden suites hold and 4,016 old-vs-new renders are byte for byte identical. The raw-prompt completion endpoint is the caller's own text and keeps specials on.

### Also
- **Tool calls whose JSON lost its last bracket are repaired:** the closers owed at the end of a parameter are added when every string is closed and nothing dangles after a comma or a colon; an unterminated string, a trailing comma or a missing value stay errors.
- **DeepSeek-V4.1 serves with the expert ranking profiled on its own traffic** once the served profile holds 100K generated tokens (`IE_DS41_RANKING` overrides; the init line says which): on a code-writing reply 7.8 → 12.8 tok/s, the NVMe tier's share of selections 9 % → 1.6 %.
- The V4.1 staging tier's huge-page warning names the pool, the free pages and the processes holding them.
- `scripts/env.sh` pins the oneAPI compiler the build directories are configured with (`IE_ONEAPI_COMPILER`, default 2026.1): a newer oneAPI install linked 2026.1's SYCL runtime against the new loader and nothing linked.

### What is still slow, and not checked
- Speculation on Flash-Next at one card is not faster than plain decoding (36.1 vs 35.7 ms a token on the profile's text): the verify's four rows touch more experts than one.
- Expert pinning from a usage histogram (`IE_Q4E_EXPERT_PINS`, `IE_Q4E_EXPERT_HIST`) is built and lossless but measured no gain here: within a sequence the cache already keeps the hot set. Opt-in.
- A cold prefill chunk streams the experts that miss the VRAM cache over PCIe at link rate; the remaining prefill cost on the big quants is that upload, not a kernel.

<a id="new-in-v0235"></a>
## 🆕 New in v0.2.35

### Flash-Next on N cards: the layer split as a chain, proven on two

A 4 × Arc Pro B70 user ([issue 3](https://github.com/Red-Weasel/machx-inference-engine/issues/3)) wanted Flash-Next on all four cards. The engine's split was a pair, A → B, and `--gpus` was clamped at two. Now:

- **`--gpus N`** loads an N-stage chain: stage s owns layers [s·48/N, (s+1)·48/N) on card s (24 / 24 at two cards, 12 each at four); the wide state crosses every stage boundary through the host; each stage sizes its own expert cache from its card's free VRAM and logs its range (`[qwen4exp] stage 2/4: layers [24, 36) on card 2`). The device-to-device wide push (`IE_P2P=1`) stays a two-stage feature: the reporter measured the host bounce faster on B70, and so did we.
- **One chain for every path.** The forward, the pipelined prefill (stage 0 reads chunk k+1 while the rest of the chain runs chunk k), the MTP draft head's verify rounds and their commits, the prompt-lookup rounds' snapshot and restore, the prompt cache, the in-place restart points, the request lanes' stash and the shared-prefix store, the pictures' staging: each goes through the bundle's stage list, so a new path cannot skip a stage. The reporter's own first cut wired the middle stages into some paths and not others; a 4-card serve ran 24 of 48 layers and passed every gate he had.
- **The request lanes over the chain:** `--parallel N` at any stage count. The card pipe runs one thread per stage; the middle stages read and rewrite the lane's wide buffer; the tail keeps the logits, the sampler and the head.
- **Proven on two cards.** `IE_Q4E_LOGICAL_CARDS=k` (a test switch) runs each card as k stages, the way DeepSeek-V4.1's four-card split was proven here in October. At the owner's launch (`--gpus 2 --ctx 262000 --parallel 4 --slot-ctx 75000`) with `IE_Q4E_LOGICAL_CARDS=2` — a four-stage chain on two cards — the greedy replies to one, three and four requests at once and to an 8K-token prompt are byte-identical to the two-stage serve's. With the request lanes over the chain at the same launch (`--parallel 4`, four stages on two cards) the replies to one, three and four requests at once and to the 8K prompt are byte-identical to the two-stage serve's and to v0.2.34's, and the lazy lanes wake on every stage. With `--spec` as well, the full launch does not fit the two-card emulation (two stage contexts with four lanes each on one card, plus the 4.7 GiB head and its per-lane state, leave the tail 20 slots a layer, and the lanes' admission refuses the load, as it should); at `--ctx 131000 --slot-ctx 40000` the four-stage `--spec` serve is byte-identical to the two-stage one on all four request sets. The gate tool `ie-qwen4exp-run2 <gguf> [stages] [cards]` checks an N-stage chain's logits bit-for-bit against the one-card reference, counts every stage on every forward, and `IE_Q4E_RUN2_SKIP_STAGE=s` is its self-check (a chain that skips a stage fails it): on this box, 4 and 3 stages on two cards pass it (prefill logits identical to one card, every stage counted on every forward, the pipelined prefill identical to the serial chain), and the self-check fails it with the skipped stage's count at 0. Served the same way at `--parallel 1` (ctx 262000, the draft head's rounds on), the four-stage chain's greedy replies and 8K-prompt reply are byte-identical to the two-stage serve's, the prompt cache restores across the chain on later turns, and each of the four stages keeps 82–147 expert slots a layer from its half of a card.
- Four real cards were not available to us; the reporter's numbers on v0.2.35 would be the first.

### Community GGUFs: the per-layer-embedding table read by its dtype

The engine's own converter writes Flash-Next's `per_layer_token_embd.weight` as IQ4_NL (90 bytes a row); the community files (Unsloth Q8_0, UD-Q6_K_XL) carry it as Q8_0 (170 bytes a row). The gather read every table as IQ4_NL, so a community file loaded and answered garbage. The table is read by its dtype now; any other dtype, or a table whose bytes do not match its row count, is refused by name at load. `ie-qwen4-ple-test` gates the Q8_0 rows byte-for-byte against the reference dequant. (The routed-expert banks of those files still take the load-time F16 copy, 1.88× the file in host RAM; the raw Q8_0 streaming is a separate piece of work.)

### Also
- `gpu_p2p_shared_context` keeps every matching card and enables peer access both ways for every pair (it capped at two).
- **The expert uploads through pinned host memory, opt-in (`IE_Q4E_PINNED_UPLOADS=1`).** The issue-3 reporter saw the copy engine fault on the file mapping under page-cache pressure (`bcs -ENOENT`), on UD-Q4_K_XL too, and staged every upload through pinned memory. Built here as a ring of 32 pinned entries, one DMA a slot, measured at the owner's launch: the tokens identical, but a 9.4 MiB CPU copy per expert miss costs decode 28.5 / 27.0 / 26.0 → 24.4 / 21.7 / 20.0 tok/s over three turns, the first token 13.6 → 19.9 s, concurrent greedy requests 29–74 % longer, and the bench's reading 161 → 144 tok/s (that bench run also started with a colder page cache, so the served figures are the ones to trust). It stays off unless a box needs it; we never saw the fault here (no `xe` fault lines in any gate run).
- IGC 2.41.15 miscompiles a qwen4exp kernel on the reporter's box (all-nonfinite logits); 2.41.5 stays the pin (docs/INTEL_STACK_LIVING.md).
- A stray empty file named `src/*.cpp` was tracked and published; it is gone.

### What is still slow, and not checked
- Four physical cards: not measured here. The chain's per-stage expert caches should grow with the cards (the reporter saw 319–336 slots a layer at four cards against 70 at two on his Q8_0 file); the decode gain is his to measure.
- The deep per-stage prefill pipeline (every stage one chunk behind the previous, as the reporter's patch 0006 does) is not built: stage 0 runs ahead and the rest of the chain runs together behind it. At four stages that leaves the middle cards idle during a chunk; a later phase.
- Q8_0 expert banks stream through a host F16 copy at load.

---

<a id="new-in-v0234"></a>
## 🆕 New in v0.2.34

### Nanbeige4.3-33B, and the dense path three times faster: a prompt cache and prompt-lookup speculation for every dense GGUF

[Nanbeige4.3-33B](https://huggingface.co/Nanbeige/Nanbeige4.3-33B) (BOSS Zhipin, Apache 2.0, a plain Llama-architecture dense model with a 512K context and Qwen's ChatML `<think>` template) loads as a `llama` GGUF and serves at **28.7 tok/s on two cards with 65K of context** (`--gpus 2 --ctx 65536`; 6.3 before the port, 24 after its first pass), 19.3 tok/s on one card at 8K. Getting there fixed three things in the engine that any dense GGUF on this path benefits from:

- **Correctness for a llama-arch GGUF with a ChatML thinking template:** the reasoning split and the thinking switch were gated on a Qwen architecture, so the model's thinking leaked into `content`; and a GGUF that declares `<|im_start|>` as its BOS got a doubled tag at the start of every prompt (25 / 30 tokens where llama.cpp has 24 / 29), which made the thinking-off reply ramble. Both fixed; the engine's thinking-off reply is byte-identical to llama.cpp's on the same render.
- **The dense path's Q6_K projections on the c32 int-dot kernel** (the kernel the 27B split already used): the four K = 7168 projections per layer ran a W6A16 SLM-slab GEMV at 132 GB/s, 80 % of a decode step; now 51 ms a token instead of 168 on one card. The load-time Q8_0 copy of ffn_down is gone with it: on a 33B it was a second 8.7 GB of one tensor that over-committed the card and halved prefill. `IE_DENSE_KQ_C32=0` keeps the old path.
- **The two-card tensor-parallel dense path ran the naive prefill attention at T = 1**, so decode cost grew with context (11.5 tok/s at 900 tokens, 3.3 at 5K); it takes the fa2 decode kernel now: 24.2 and 23.6.

Perplexity on the same text as llama.cpp: 21.05 before, 20.94 after (llama.cpp 22.28 by its half-context method; 15.20 vs 15.27 on identical positions). Measured against llama.cpp on the identical GGUF: tokenizer ids identical on 5,400 tokens, every layer's activations at cosine 0.9998 or better. Settings and numbers: docs/MODEL_SETTINGS.md.

**October 29: the dense path's serving features.** The generic dense path (every `llama` / `qwen3` dense GGUF) had none of what the Qwen splits have. One-card loads now run on the two-card class on a one-card fleet, so the features are built once:

- **A prompt cache** (the engine's fleet prefix cache on the per-card KV): turn 2 of a 5.4K-token conversation restores 5,250 of its 5,414 tokens in 6 ms and prefills in 1.7 s instead of 21.4, the warm reply byte-identical to a cold one. Making the class's decode body run the one-card class's launch sequence (the fused norm + Q8 quant, the int-dot lm_head over a load-time SoA repack) took two-card decode from 24.4 to **29 tok/s**.
- **Prompt-lookup speculative decoding** (`--spec`): when the text being written repeats something in the context, the following tokens run as one forward of up to 16 rows and the sampler is answered from those rows; a row it does not follow costs only a length reset. A repeated passage decodes at **78 tok/s on two cards** (50 on one), 515 of 539 drafts accepted; prompts without repetition decode at exactly the plain speed, and every gate text is byte-identical to plain.
- Request lanes (`--parallel` up to 16) for the dense path are the next phase.

The Nanbeige file served here is our own build from the authors' release (the per-layer refusal-direction edit and its before/after report are in docs/MODEL_SETTINGS.md), not a third-party upload.

**Also in this release — DeepSeek-V4.1-Flash's NVMe tier and the first copy on each card.** The tier's 16 staging slots a tier were anonymous memory imported into the driver, which does not pin such a mapping: every page the kernel split, compacted or swapped forced a rebind on the card's own migrate queue, the queue that hung in three of three unrecoverable card-0 wedges, each time with the host under heavy reclaim. The slots are hugetlb pages now when the host has a pool (`vm.nr_hugepages`, 320 of 2 MiB here), never moved by the kernel; without a pool, or when the driver refuses the import, the anonymous slots of before with a warning naming the sysctl (`IE_DS41_STAGE_HUGETLB=0` keeps them). The first DMA on each card waits at most `IE_DS41_LINK_PROBE_DEADLINE_S` (10 s) a copy and then exits 76 with the diagnosis (the PCI link, the journal line, the devcoredump path) instead of hanging the load; `ie supervise` does not relaunch on that code.

### What is still slow, and not checked
- No request lanes on the dense path yet: `--parallel N` queues the requests. The next phase.
- With the prompt cache on, the prompt's last few tokens run as their own small forward (the int-dot rows kernel and the naive attention), so a one-card greedy reply can drift at a near-tie after 50–80 words against a cache-less prefill, and a warm turn's wall is mostly that tail (164 tokens in 1.7 s).
- `--int8-kv` on this path keeps the fp16 cache too (no VRAM saving).
- The speculative decoding was checked on one card and two (the texts byte-identical to plain on every request, 515 of 539 drafts accepted) by its author only; a second, independent pass over it is still to come.
- The abliterated file: 7 of 48 held-out harmful prompts still refuse with thinking off, about 37 % with thinking on; a wider layer window is the next iteration.

<a id="new-in-v0233"></a>
## 🆕 New in v0.2.33

### Flash-Next's request lanes: pictures on every lane, lanes that wake on demand, and the draft head's rounds with `--spec`

At `ie serve --parallel 4` — the usual Flash-Next launch — three things were wrong with the request lanes. An image prompt was refused (`image inputs need --parallel 1`) although the 27B and the 35B-A3B class have taken pictures on their lanes since v0.2.27. The three idle lanes took 3 × 1.13 GiB a card at the load whether or not a second request ever came, so the expert cache held 179 / 193 resident experts a layer (cards 0 / 1) instead of 224 / 227. And the MTP draft head, the default at one lane since v0.2.30, was never loaded on the lanes: every turn was plain decoding at 23–26 tok/s.

- **Pictures on all request lanes.** A request's images are encoded on its own thread and staged on its lane (its image rows and its M-RoPE table); the request stays out of the prompt cache (pad ids cannot key it); a decoding group may hold a lane with pictures — its rows rope at the lane's offset, the same arithmetic the one-lane path runs once the three streams are equal. The vision tower is placed at the load, before the expert caches are sized (on card 1, or on card 0 when the head's bank takes card 1), so no late allocation lands beside a full card; `/props` says `images on all N request lanes`. The greedy reply to a 1024-px photo is byte-identical at `--parallel 1` and on the lanes, alone and beside two text requests, and the text requests' replies are the one-lane path's.
- **Lazy lanes.** A lane's VRAM is allocated on its first request and taken back from the expert cache then: every layer's cache buffer is remade smaller and the page-alias self-test runs again (about 0.3 s a card; the residents stream back in over the next few hundred tokens). One conversation at a time keeps 224 / 227 experts a layer on the cards; the chooser prefers a lane that is already awake, so a second conversation wakes one more. `IE_Q4E_LAZY_LANES=0` is the eager load.
- **The draft head's rounds on the lanes, with `--spec`** (Dream's speculation toggle, offered for Flash-Next since v0.2.21): a lane decoding alone drafts with the head and verifies the drafts in one step — one lane's sampled rounds (speculative sampling, exact at any temperature; a greedy request compares), the tokens plain decoding's; the head's record is kept per lane. More lanes decoding share the cards in rows groups as before. It is opt-in on the lanes because the head's expert bank costs card 1 about 35 resident experts a layer, which three or four conversations decoding at once feel (−17 % in the table); one conversation gains. At one lane the head stays the default. `IE_Q4E_LANES_MTP=0` turns the rounds off with the head loaded; `IE_Q4E_LANES_MTP_MAX` lets more lanes round.

| `ie serve`, two B70s, `--ctx 262000 --parallel 4 --slot-ctx 75000`, temperature 1.0 / top_k 20 / top_p 0.95 | v0.2.32 | v0.2.33 | v0.2.33 `--spec` |
|---|---|---|---|
| a 9.8K-token conversation, decode over turns 1 / 2 / 3 | 27.3 / 26.1 / 25.4 | **28.3 / 27.2 / 26.5** | **29.5 / 28.0 / 27.2** |
| a 17.3K-token document | 26.3 | **26.9** | **30.0** |
| short prompts, median of three | 29.6 | 30.4 | 30.0 |
| three requests at once, 256 tokens each, lanes warm (time to finish) | 14.3 s | 14.5 s | 16.9 s |
| four at once | 17.3 s | 18.1 s | 20.7 s |
| resident experts a layer, cards 0 / 1, one lane awake | 179 / 193 | **208 / 210** | 191 / 162 |

Gates: the greedy texts with the rounds on and off are byte-identical on one lane, in three- and four-lane groups and on an 8K prompt; a conversation's text is the same before and after another lane wakes; the one-lane lossless tool is unchanged (`ie-qwen4exp-spec2`: 44.2 tok/s, 2.12 tokens a round). The first request on a lane pays the wake (+0.5 s on a cold 9.8K first token). The rounds' acceptance at temperature 1.0 moves from run to run: an earlier run of the same code gave 29.8 / 32.7 / 27.1 on the conversation and 32.0 on the document.

### What is still slow
- The head's expert bank on card 1 (2.5 GB as Q8_0) is what the concurrent case pays; placing it on card 0 does not help (that card has less room to begin with). A Q4_K bank or a bank of the head's most-used experts would give 15–25 slots back.
- On a lane with pictures the head drafts from the pad tokens' view of the prompt (its rope knows no images); the verify is exact, so the tokens are plain decoding's, and a picture description still went 120 tokens in 50 steps. A shared-prefix restore breaks the head's record for that request (plain steps until its next sequence).
- The rows path still ingests each group row into its lane's head record when the head is loaded (not measurable in the table, but there).

Other models: their code did not change; the shared lanes module accepts a draft shorter than the round (the 27B always drafts the full round).

<a id="new-in-v0232"></a>
## 🆕 New in v0.2.32

### The XMX decode attention keeps its output in registers, with the same bits

`full_attention_fa2_decode_xmx` — the decode attention the Qwen3.8-27B and the 35B-A3B class run from 4K context (head_dim 256) — ran one 16-lane work-group per (KV head, 64-key chunk) with the running output in local memory: every 16-key block loaded, multiplied and stored all 16 output tiles through SLM, and the 16 K-tile loads, the 8-lane softmax and the 16 P·V tiles ran one after the other. Latency-bound, about 0.12 ms a layer at 8K for 17 MB of KV. The new kernel (`IE_FA2_XMX_V2=3`, the default) uses one 32-lane work-group of two sub-groups per chunk: sub-group 0 computes the scores and the row softmax once, sub-group 1 computes the next block's scores meanwhile (into the other of two score buffers), and both accumulate their half of the output columns in `joint_matrix` registers; the FA-2 rescale goes through SLM only on the blocks where a row's max moved, the same multiply on the same values. Every fp32 operation on every output element is the old kernel's in the old kernel's order, so the bits are the same.

Gates on the 35B-A3B: the standalone outputs (`ie-attn-profile --mode xmx --dump-y`) byte-identical to the old kernel's at 4K–32K; the engine's greedy texts byte-identical on one lane and on three concurrent lanes; the 128-token greedy continuations of 2K / 8K / 16K / 32K-token prompts byte-identical (the ones that run this kernel).

| 35B-A3B Q8_0, two B70s | v0.2.31 | v0.2.32 |
|---|---|---|
| `ie serve` ctx 262144, 6 lanes: a 9.8K-token conversation, turns 1 / 2 / 3 | 83.7 / 82.9 / 78.7 | **86.5 / 86.1 / 83.3** |
| the same, a 17.3K-token document | 77.2 | **82.0** |
| `ie-prompt-bench` (greedy, prompt cache off), prompts of 2K / 9.8K / 17K / 32K tokens | 89.2 / 83.8 / 77.2 / 62.8 | **89.0 / 86.6 / 82.4 / 69.8** |
| `ie-qwen35moe-bench`, 8.3K context | 85.3 | **88.2** |
| three requests at once, short prompts | 71.7 | 71.7 |

The gain grows with context (+3 % at 10K, +7 % at 17K, +11 % at 32K); prompt reading is unchanged. Standalone, the partial pass at the 35B shape takes 0.07 / 0.10 / 0.25 ms a layer at 8K / 16K / 32K against 0.12 / 0.15 / 0.34 (−35–40 %). Two intermediate variants stay in the code for the A/B: `IE_FA2_XMX_V2=1` (two 16-lane work-groups per chunk with the scores and the softmax computed by both — bit-identical but slower in the engine, 83.7 → 78.9 at 9.8K: the duplicated K reads cost more than the SLM traffic saved) and `=2` (the new kernel without the pipelining); `=0` is the old kernel. The 27B uses the same kernel at head_dim 256; it was byte-checked standalone, not timed in the engine.

`ie-attn-profile` gained `--dump-y FILE` (the output vector after every context's sweep, the byte check) beside `--mode xmx`; time it with `--layers 10` — one short kernel a step lets the GPU's clock drift and the numbers do not repeat.

### What is still slow
- For one request the two cards still take turns (4.3 + 5.2 ms a token); expert-parallel across both is the larger lever.
- The router's two kernels (1.3 ms a token on the 35B-A3B), the rows path's per-lane DeltaNet conv and recurrence launches, and this kernel's combine pass.

<a id="new-in-v0231"></a>
## 🆕 New in v0.2.31

### Qwen3.8-35B-A3B decodes 5–6 % faster, byte-identically

At `ie serve --ctx 262144 --parallel 6 --slot-ctx 40000` the 35B-A3B's request lanes and prompt cache were already in good shape (0.41 GiB a lane, 4.8 GiB of snapshots a card), so the work went to the decode step: 12.4 ms a token, of which 10.4 ms GPU-busy in **705 kernel launches a card**, the expert and dense weight streams near the memory roofline and about 1.7 ms a card in small kernels at the launch floor. Five changes bring the launches to ~460 a card with the same tokens — the greedy texts of one lane and of three concurrent lanes equal v0.2.30's byte for byte:

- one `quantize_q8_1` per activation: each norm quantizes its own row in the same launch (`rms_norm_f32w_quant_q8_1`, `residual_add_rms_norm_{exact,fused}_quant_q8_1`), and the projections and the MoE read it (`pre_q8` on the dense GEMV routes; the q projection's quantization serves k and v, the qkv projection's the DeltaNet gate, the MoE's the shared expert);
- the shared-expert gate's serial chain runs as an extra work-group of the router's dot launch (`moe_router`'s `sh_gate_w` / `sh_gate_out`), not as its own ~14 µs kernel;
- the DeltaNet prepare (split, two L2 norms, two tiled repeats) is one launch, `dn_qkv_split_norm_fused` (its B70 kernel is `l2_128`'s lane order and fma chain), on the single-lane and the rows path; the padded alpha/beta row is read in place;
- `x += moe_y` rides with the next layer's norm (`residual_add_rms_norm_exact`: `residual_add`'s clamp and fp16 rounding, then `rms_norm_f32w`'s loop);
- the SiLU product and `sh_down`'s activation quantize are one launch (`swiglu_quant_q8_1`).

| `ie serve`, two B70s, ctx 262144, 6 lanes, temperature 0.6 | v0.2.30 | v0.2.31 |
|---|---|---|
| one request, short prompts | 85.4 tok/s | **90.6** |
| a 9.8K-token conversation, turns 1 / 2 / 3 (TTFT 3.6 / 0.4 / 0.3 s) | 80.0 / 79.5 / 75.0 | **83.7 / 82.9 / 78.7** |
| a 17.3K-token document (TTFT 5.3 s) | 73.8 | **77.2** |
| three requests at once, each | 69.7 | **71.7** |
| `ie-qwen35moe-bench`, 8.3K context | 80.7 | **85.3** |
| `ie-prompt-bench` (greedy, prompt cache off), prompts of 2K / 9.8K / 17K / 32K tokens | 84.4 / 78.9 / 73.4 / 60.5 | **89.2 / 83.8 / 77.2 / 62.8** |

Prompt reading is unchanged (the prefill path keeps every kernel: 2,465 / 2,677 / 2,643 / 2,219 tok/s at those four prompts on both builds). The per-token profile (`IE_DECODE_PROF=1 IE_QUEUE_PROFILING=1`) after the third set: 705 → 491 launches a card, GPU-busy 4.72 / 5.65 → 4.34 / 5.18 ms, the idle gaps between kernels down to ~0.06 ms a card. The MTP head in the GGUF is not used on this model: a 4-row verify re-reads up to four times the experts, so a round costs ~1.8 steps for ~2.1 tokens.

### What is still slow
- The XMX decode attention's partial pass: one sub-group per 64-key chunk with the running output in local memory, ~0.16 ms a layer at 8K (about 17 % of the card's bandwidth), growing with context — at a 32K-token prompt this release gains only 4 % (60.5 → 62.8) because the attention owns the step there. A register-resident rewrite that keeps the bits is next.
- For one request the two cards still take turns (4.3 + 5.2 ms a token); expert-parallel across both is the larger lever.
- `ie-attn-profile` gained `--mode xmx` (the 27B/35B decode kernel at head_dim 256); its partials scratch is now sized for that kernel — the old sizing overran under it and could take the card down at 32K.

<a id="new-in-v0230"></a>
## 🆕 New in v0.2.30

### Flash-Next reads 35–45 % faster, byte-identically

A 2,048-token chunk routes nearly every one of a layer's 512 experts, and the VRAM expert cache holds about 257 of them, so the LRU, walked in ascending expert order, evicted each resident expert just before its turn: every chunk uploaded the whole bank again (~40 GiB per card). Now the experts resident at a chunk's start keep their slots for the pass, misses stream through a 96-slot ring, and the resident experts' jobs run first (`IE_Q4E_PF_RING`, 0 = the old LRU). The per-token sums keep their order, so the output is byte-identical: the greedy text of five prompts and a 4,096-token perplexity equal to every digit.

| unique text, two cards, `ie-prompt-bench` | 2K | 8K | 16K | 32K |
|---|---|---|---|---|
| v0.2.29, `--ctx 40000` | 461 | 677 | 712 | 725 |
| **v0.2.30**, `--ctx 40000` | **628** | **978** | **1,031** | **1,006** |
| v0.2.29, `--ctx 262000` | 466 | 666 | 698 | 711 |
| **v0.2.30**, `--ctx 262000` | **589** | **897** | **946** | **945** |

Served at `--ctx 262000` (temperature 1.0, top_k 20): a 9.8K-token conversation reaches its first token in 13.0 s (was 16.7), a 17.3K-token document in 21.1 s (was 26.9). A 4,096-token pipeline chunk reads 16–32K prompts another 6–10 % faster but is not the same arithmetic (perplexity 1.0841 → 1.0854 over 8,192 tokens), so it stays an opt-in (`IE_Q4E_PIPE_CHUNK=4096`) until that is understood.

### Flash-Next's MTP draft head is on by default, and exact at any sampler

The head loads by itself when `mtp-head.gguf` sits beside the model (`scripts/fetch_mtp_head.py` and `scripts/mtp_to_gguf.py` make the 5.2 GB file from the official checkpoint; `IE_Q4E_MTP=0` = off), 3 rows a round. Its ingest ran the head's whole layer for every prompt token it read and nothing used the result (−17 % prefill): the ingest now stops after the attention half. Its experts load as a Q8_0 bank (the tail card keeps 186 instead of 157 expert slots at `--ctx 262000`). Greedy requests keep the bit-exact compare path: 35.6 → 38.9 tok/s on short prompts, 26.4 → 31.4 at 8–64K of context, the tokens plain decoding's. A sampled request used to lose with it (argmax drafts kept only when the sampled token happened to match: 31.0 → 26.1 tok/s at temperature 1.0 / top_k 20); now the drafts are drawn from the head's own distribution and verified by speculative sampling, a confidence gate ends an unsure draft (`IE_Q4E_MTP_QMIN`, 0.5), and a guard measures each request's plain step against its rounds and pauses them while they do not pay (`IE_Q4E_MTP_ADAPT=0` = always on). On this MoE a 4-row verify streams about 27 distinct experts against a step's 10, so a round costs about 2.6 plain steps and pays above about 2.6 tokens a round: maths and document conversations gain, free prose at temperature 1.0 comes out about even (30.7 / 29.6 / 33.4 against 31.4 / 31.1 / 30.8 plain). `IE_Q4E_LOOKUP_STATS=1` prints the rounds and the guard's yardstick per request.

### Qwen3.8-27B: the request lanes no longer starve the rounds and the prompt cache

At a launch like `--ctx 222222 --parallel 8 --slot-ctx 60000 --spec` on Q8_0, the seven idle lanes allocated 13.3 GiB a card at the load, the MTP rounds were then refused on "32 MiB free" and the prompt cache sized itself at 0 GB: the 27B decoded plain (17.5 tok/s) and re-read every turn (4.0 s for 10K tokens), where `--parallel 1` gave 29. Now a lane's state is allocated when a request first lands on it (`IE_QWEN35_LANES_EAGER=1` = at the load as before), the lane choice prefers an idle lane that is already allocated, and the prompt cache hands back what a filling lane takes (its budget re-fits to the cards' measured free memory). At those flags, served at temperature 1.0 / top_k 20: decode 17.4 / 17.5 / 17.5 → 20.7 / 28.7 / 29.5 on short prompts and 16.6 / 16.6 / 16.2 → 19.8 / 20.8 / 20.3 on a 9.8K-token conversation, whose turns 2 and 3 come from the cache in 0.75 / 0.61 s (were 4.0 s re-reads); a 17K prompt reads at 2,552 tok/s as before; two concurrent requests 17.1 / 16.5 each (as before). The engine's load log says what it allocates: `[27b-split-cache] lane N filled: the cache's budget a → b GB a card`.

### What is still slow, and not checked

- The 4,096-token pipeline chunk on Flash-Next (+6–10 % at 16–32K) changes the logits; opt-in until the differing kernel is found.
- Flash-Next's draft head still takes 52 expert slots of the tail card at `--ctx 262000` (7–8 % of prefill there); a smaller bank or the head on the roomier card would recover it. Its rounds on this MoE cost ~2.6 plain steps for 4 rows; a verify that reuses the step's routed experts would raise the sampled gain above "about even".
- The 27B's two concurrent lanes with rounds decode 17.1 / 16.5 each at the launch above, not the `--parallel 2` figure of 53 together; the round checkpoints are sized for every lane (1.7 GiB for 8 at K = 3) where a pool for the two that draft at once would be 0.4 GiB.
- None of the other models changed code; their tokens are v0.2.29's.

<a id="new-in-v0229"></a>
## 🆕 New in v0.2.29

Everything since [v0.2.28](https://github.com/Red-Weasel/machx-inference-engine/releases/tag/v0.2.28). Measured
October 21, 2026, on two Arc Pro B70 cards. All of it is the Qwen3.8-27B (and the 35B-A3B class's Q6_K / Q5_K
experts); every other model gives v0.2.28's tokens.

### Qwen3.8-27B: MTP checks cost less on the K-quants, and every file drafts 2 tokens a round

The decode kernel for Q4_K, Q5_K and Q6_K weights now takes its integer dot products from the GPU's own integer dot
instruction instead of building them byte by byte. The integers are the same, so the results are the same bit for bit,
and each extra row of an MTP check costs much less: Q4_K `ffn_down` at 1 / 3 / 4 rows went from 95 / 148 / 179 µs to
88 / 119 / 135. With that, every file now checks 3 rows a round (2 drafted tokens) by default, on the request lanes and
at `--parallel 1`; `--spec-k` still sets it.

| Qwen3.8-27B, `--spec`, two cards, 256 tokens a reply | v0.2.28 | v0.2.29 |
|---|---|---|
| Q4_K_M, one request (`--parallel 2`) | 37.2 tok/s | **41.9** |
| Q4_K_M, two at once, together | 63.2 | **67.8** |
| Q6_K, one request / two together | 31.8 / 52.5 | **37.4 / 61.8** |
| `--parallel 1`, one request: Q4_K_M / Q6_K / Q8_0 | 36.0 / 29.9 / 26.8 | **38.9 / 34.7 / 29.4** |

- Plain decoding is unchanged or a little faster (Q4_K_M two lanes 27.2 / 51.8 → 27.7 / 53.5); the 35B-A3B class's
  Q6_K experts take the same kernel change (two lanes 94.6 / 173.9 → 95.8 / 176.6 tok/s, the same text).
- **A better Q4 file for `--spec`:** huihui-ai's own `Huihui-Qwen3.8-27B-abliterated-Q4_K.gguf`, quantized from BF16,
  accepts more drafts than a Q4_K_M we re-quantized from the Q8_0 (2.00 against 1.92 tokens a round): **43.4 / 74.0**
  tok/s on two lanes, **42.5** at `--parallel 1`, plain the same 27.7. Its perplexity is within 0.2 % of the
  re-quantized file's (16,127 wikitext tokens: 4.784 against 4.775; Q8_0 4.728).
- **Checks:** every `--spec` reply has the same text and token count as plain decoding (lanes and `--parallel 1`,
  Q4_K_M, Q6_K and Q8_0, both Q4 files); the kernel unit test checks Q4_K, Q5_K and Q6_K rows against one row bit for
  bit. Four Q8_0 lanes with `--spec`: 8 of 8 replies the same as plain and as v0.2.28 (63.8 tok/s together). Every
  other model gives v0.2.28's tokens (Flash-Next, the 35B-A3B class, the 27B at Q8_0, MiMo, Laguna, and V4.1 with its CPU
  expert leg off); no GPU fault in any run.

### Qwen3.8-27B: four request lanes keep sharing steps

In v0.2.28, one of seven four-lane runs fell to 44.3 tok/s together: the lanes fell out of step and stayed in one-lane
steps. Card 1 holds the output head, so every finished token hands card 0 one lane at a time, and nothing gathered
them again. Card 0 now waits up to 50 ms for the next lane to land before starting a step that would leave three or
more lanes rotating alone, as the 35B-A3B class has done since v0.2.8 (`IE_QWEN35_GROUP_WAIT_US`; `IE_QWEN35_REGROUP=0`
turns it off). Sixteen requests of mixed lengths, four at a time, Q8_0 `--spec`: 53.9–57.9 tok/s together without the
wait, 59.0–59.1 with it, the same replies.

### What is still slow, and not checked

- For one request, `--parallel 1 --spec` is still slower than one lane of `--parallel 2` (Q4_K_M 38.9 against 41.9).
- The MTP checks still cost about 20 µs a row on `ffn_down`. An XMX (DPAS) kernel for the rows was built and measured:
  correct, but slower than this release's kernel on one row and faster only on `ffn_down`, so it is not shipped.
- Q5_K 27B files are covered by the kernel test only, not run end to end.
- The V4.1 expert ranking is still the one profiled on the September weights (see v0.2.28).

<a id="new-in-v0228"></a>
## 🆕 New in v0.2.28

Everything since [v0.2.27](https://github.com/Red-Weasel/machx-inference-engine/releases/tag/v0.2.27). Measured
October 21, 2026, on two Arc Pro B70 cards.

### DeepSeek-V4.1-Flash: the October 17 weights

DeepSeek's 1017 update of V4.1-Flash keeps the architecture, the tokenizer and the tensor layout and replaces every
weight file (the routers and the embedding change). Mach X runs it unchanged. Measured on a community FP8 build of the
1017 weights: perplexity **1.538** on 4,096 wikitext tokens (layer split, CPU expert leg off; the September weights
1.517, a paired difference of +0.014 nats at t = 1.27, 94.4 % the same top token), the picture probes answered right
(also after a 6,651-token prompt), tool calls structured 4 of 4.

Two files the engine makes from the weights now record which weight files they were made from (each shard's size and
modification time):

- **The disk prompt cache.** Entries written under other weights are not restored. Before, the key held only the
  embedding's first MiB, so an update or fine-tune that kept the embedding would have restored KV the old weights wrote.
- **The NVMe expert file** (`ie_experts_tail.ieslot`). A file written from other weight files is skipped with a warning
  (the tail then reads the shards: slower, and right). A file written before v0.2.28 has no record and keeps the
  one-expert check, which stops the load when that expert differs; the message now says to rebuild the file or set
  `IE_DS41_EXPERT_FILE=0`. **After a weight update, rebuild it** with `ie-ds41-expert-file`.
  `ie-ds41-expert-file <model> <ranking> --verify --rebind` re-records a file whose bytes still match (a copy of the
  model that did not keep the files' times); `--verify` alone exits 6 for such a file.

### DeepSeek-V4.1-Flash tensor parallel reads long prompts faster

`IE_DS41_TP=1` now runs 4096-token forwards: its two all-reduces a layer and its expert streams are paid once a
forward, so a long prompt pays them half as often.

| 23,581-token prompt, two cards | v0.2.27 | v0.2.28 |
|---|---|---|
| tensor parallel | 280–288 tok/s | **325–352** (six runs, both weight sets) |
| layer split (unchanged) | 490–513 | 505 |

- The layer split keeps 2048-token forwards: at 4096 it read 384 tok/s (505 at 2048).
- **Checks:** perplexity on 8,192 wikitext tokens of the 1017 weights, CPU expert leg off: tensor parallel with
  4096-token forwards 1.72309, the layer split 1.72277 (paired +0.0002 nats, within the noise). Short prompts give the
  same replies as v0.2.27 under tensor parallel and in the layer split (CPU leg off, four runs each). `IE_DS41_MAX_FWD`
  overrides the forward size; `IE_DS41_CPU_CONT_ROWS` now takes up to 4096 (the CPU leg's largest prompt chunk;
  at 4096 it measured no faster under tensor parallel, so the default stays 2048).

### Qwen3.8-27B: three drafted rows on Q8_0

Without `--spec-k`, the request lanes' MTP rounds now check 3 rows on a Q8_0 file (2 on the K-quants, as before).

| Qwen3.8-27B Q8_0, `--spec`, two cards, 256 tokens a reply | v0.2.27 | v0.2.28 |
|---|---|---|
| one request | 27.4 tok/s | **30.6** |
| two at once, together | 49.0 | **53.1** |

- Q4_K_M stays at 2: with 3 rows one request wrote 37.9 tok/s but two together 60.9 (63.1 at 2); 4 rows 34.5.
- **Checks:** every `--spec` reply has the same text and token count as the plain lanes' (two lanes at Q8_0 and
  Q4_K_M, four at Q8_0: 52 replies over eight runs). Four lanes at Q8_0 write 63.9–65.0 tok/s together, as v0.2.27 and
  plain (64.8). Every other model gives the same tokens as v0.2.27 (Flash-Next, the 35B-A3B class, the 27B, MiMo,
  Laguna; no GPU fault in any run).

### GLM-5.3-Flash: a reply cut inside a tool call no longer ends the conversation

When `max_tokens` cut a reply inside a tool call, the raw call went out as text, and the next request carrying that
history was refused ("glm5next: incomplete assistant tool history"). The cut call now stays in the history as the
model wrote it. Covered by `glm5_server_test` (it fails on the old code); not run against a loaded GLM in this
release's checks.

### What is still slow, and not checked

- Tensor parallel still reads long prompts slower than the layer split on two cards (325–352 vs 505 tok/s). Real
  four-card speed is not measured.
- One of seven four-lane runs of the 27B fell to 44.3 tok/s together: the lanes fell out of step and stopped sharing
  steps (same replies). The 35B-A3B class has a regroup wait for this; the 27B does not yet.
- The shipped V4.1 expert ranking ([results/ds41-chat-ranking-2026-09-16](results/ds41-chat-ranking-2026-09-16)) was
  profiled on the September weights; the 1017 routers differ, so expert placement may be less good until it is
  re-profiled (`IE_DS41_PROFILE_OUT=<file>` on your own traffic). Replies are not affected.
- The 27B's MTP checks pay for every extra row on Q4_K_M (3 rows about as fast as 2, 4 rows slower), which keeps the
  gain near 1.4×. A decode kernel that reads each weight once for several rows is the next step.
- DeepSeek-V4.1 with its CPU expert leg on (the default) is not repeatable token for token at long context; with
  `IE_DS41_CPU_MISS=0` it is.

<a id="new-in-v0227"></a>
## 🆕 New in v0.2.27

Everything since [v0.2.26](https://github.com/Red-Weasel/machx-inference-engine/releases/tag/v0.2.26). Measured
October 20–21, 2026, on two Arc Pro B70 cards.

### Qwen3.8-27B: MTP drafts on the request lanes (`--spec --parallel N`)

Until now `--spec` turned the 27B's request lanes off: the model's MTP draft head ran only at `--parallel 1`. Now the
lanes draft with it. While at most one lane a card decodes, a lane's next step checks the head's draft in the same
step as its next token (`--spec-k` rows); with more lanes decoding they share the cards in row groups, as without
`--spec`.

| greedy, 256 tokens a reply, two cards | plain | `--spec` |
|---|---|---|
| Q4_K_M, one request | 27.2 tok/s | **36.0–40.2** |
| Q4_K_M, two at once, together | 51.8 | **63.1** |
| Q4_K_M, four at once, together | 91.1 | 90.7 (row groups) |
| Q8_0, one request | 17.4 | **26.7–28.0** |
| Q8_0, four at once, together | 64.8 | 63.9 (row groups) |

- **Checks:** every reply above has the same text and token count as the plain server's: 39 replies, pictures
  included (the streamed chunks differ: a round sends two tokens at once). `--spec` at `--parallel 1` gives the same
  replies at the same speed as before the change (the code it shares with the lanes moved). 68–71 % of the drafts were
  kept. No kernel GPU fault in any run.
- `--spec` is near-lossless, not lossless: on a rare near-tie the checking step can pick a different token than plain
  decoding (see [v0.2.25](#new-in-v0225)). Run without `--spec` for bit-exact output.
- About 0.14 GiB a lane on each card (checked against free memory at load; if it does not fit, the lanes run without
  drafts and the load says why). Switches: `IE_QWEN35_LANES_MTP=0` turns the rounds off, `IE_QWEN35_LANES_MTP_MAX`
  sets how many decoding lanes may run them (default: the card count).

### Qwen3.8-27B: Q4_K_M on the fast path

The 27B's Q4_K files ran on an older kernel; they now take the same path as Q8_0, Q6_K and Q5_K.

| Qwen3.8-27B Q4_K_M | v0.2.26 | v0.2.27 |
|---|---|---|
| decode, two cards | 22.8 tok/s | **27.5** |
| decode, one card | 19.1 | **27.8** |
| reading a 3,382-token prompt, two cards | 1,232 tok/s | **1,393** |
| reading a 3,382-token prompt, one card | 390 | **1,045** |
| decode with `--spec` (one request) | | **37.1–39.6** |

- Q6_K reads that prompt at 1,330 tok/s (was 965) with the same replies; Q8_0 and the 35B-A3B class give the same
  replies at the same speed.
- **Checks:** perplexity on 4,096 wikitext tokens 5.8107 (old kernel 5.8133); one of three test replies differs from
  v0.2.26 after a near-tie (a different summation order); one card and two cards give the same replies.
- Measured on a Q4_K_M made from the Q8_0 file (`llama-quantize --allow-requantize`). Pictures on it are answered right
  in our probes, including after 16.7K tokens; a 640 px synthetic picture got "Sorry, I need..." on 3 of 9 (the Q8_0
  file 9 of 9). That is a near-tie in the twice-quantized file: the GPU encoder matches the CPU one, and the old kernel
  fails a different picture.

### Pictures on the request lanes: Qwen3.8-27B and the 35B-A3B class

`ie serve --parallel N --mmproj <projector>` now takes images on every lane (before: `--parallel 1` only, and `/props`
said vision was not ready). Each lane keeps its own picture rows and M-RoPE positions. An image request skips the
prompt cache and the reuse paths (sticky lane checkpoints, restart points).

- **Checks** (four lanes, Q4_K_M and Q8_0 27B, 35B-A3B Q6_K): every answer right; four at once give the same replies as
  each alone; a lane's picture reply is byte-identical to `--parallel 1`'s; text requests unchanged.
- The vision encoder's scratch leaked on every growth (270 MiB on card 1 after four picture sizes), a failed allocation
  passed a null pointer to a kernel, and its copies were pageable. All three fixed (pinned copies, as in issue #2).

### A VRAM leak on every request (v0.2.26 and earlier)

The oneDNN products used for prompt reading were cached per server thread and per row count, and each kept its own
12–20 MiB scratch buffer on the card for the life of the server. On the 27B that was about 100 MiB a card per request
(Q4_K_M, 12 requests: 9,648 → 10,939 MiB on card 0, still climbing). Each card queue now shares one scratch buffer:
after the first request the same 12 requests stay at 9,688–9,689 MiB, with the same replies and the same kernels
(oneDNN picks the same implementation for all 720 shapes checked). Every model whose prompt reading goes through
oneDNN gets the fix. DeepSeek-V4.1's disk prompt cache is keyed by its numerics files, so its first turn on a cached
prompt after the upgrade is read cold once.

### DeepSeek-V4.1-Flash on more than two cards, and tensor parallel

What the [v0.2.27-rc1 test build](https://github.com/Red-Weasel/machx-inference-engine/releases/tag/v0.2.27-rc1)
carried:

- **More than two cards:** v0.2.26 had to be told `--cards 0,1` (past two cards, prompts over 2,048 tokens failed and
  attention past 16K tokens was wrong). The pipeline now carries everything a later card needs across a card boundary;
  integrated graphics are skipped and `--gpus N` takes the first N discrete Arc cards; the CPU expert leg picks its
  cores from the machine, and each card's link is measured at load. Checked by emulating four cards as four pipeline
  stages on two B70s: 15 of 15 traces byte-identical to two cards (prompts up to 19,783 tokens; CPU expert leg off).
  Two-card replies are identical to v0.2.26's.
- **Tensor parallel, opt-in (`IE_DS41_TP=1`):** every card runs all 40 layers on its share of each layer. On two B70s
  it decodes 17.2 tok/s on a short prompt (layer split 14.6) and 12.3 at 23.5K tokens of context (10.5), and reads a
  23,581-token prompt at 301 tok/s (layer split 513). Perplexity on 4,096 wikitext tokens 1.51707 (layer split
  1.51685). Switches: `IE_DS41_TP_1BAR=0`, `IE_DS41_TP_AFFINITY=0`, `IE_DS41_DISK_CACHE`, `IE_DS41_STEP_DETAIL=1`.

### Also

- `dequant_q4_K_to_Bt` / `dequant_q5_K_to_Bt` skipped the last columns of a matrix whose width is not a multiple of 64
  (no shipped model has one); fixed, with a test that fails on the old kernels.

### What is still slow, and not checked

- **Real four-card DeepSeek-V4.1 speed is not measured** (emulation shares one card's memory and link between two
  stages). Tensor parallel reads long prompts about 40 % slower than the layer split on two cards.
- The 27B's MTP rounds help one or two decoding lanes on two cards; at four and more, row groups are faster and the
  rounds stay off. The 35B-A3B class and Flash-Next keep their lookup drafts.
- The other models (Flash-Next, the DeepSeeks, MiMo, GLM, Gemma and more) still copy host memory directly, mostly
  whole tensors at load. GLM-5.3-Flash prefill is bound by the host expert bank over PCIe; `ie serve` runs GLM one
  request at a time.
- DeepSeek-V4.1 with its CPU expert leg on (the default) is not repeatable token for token at long context; with
  `IE_DS41_CPU_MISS=0` it is.

<a id="new-in-v0226"></a>
## 🆕 New in v0.2.26

Everything since [v0.2.25](https://github.com/Red-Weasel/machx-inference-engine/releases/tag/v0.2.25). Measured
October 19–20, 2026, on two Arc Pro B70 cards.

### GLM-5.3-Flash in `ie serve`: first token 7.5× sooner, later turns 28–33× sooner

On an agent conversation (a 9.6K-token system prompt with three tools, then ~1.4K-token tool results), with the
server's defaults and the model card's sampling:

| | v0.2.25 | v0.2.26 |
|---|---|---|
| first turn, 9.6K tokens cold | 243.2 s (39 tok/s) | **32.4 s (300 tok/s)** |
| later turns | 273–311 s (the whole conversation read again) | **9.5–9.7 s** |
| decode | 10.8–11.5 tok/s | **13.5–14.3 tok/s** |

- **Prompt cache:** a turn that extends the conversation restores both cards' state from system RAM and reads only the
  new tokens. Re-sending a turn restored 10,989 of 10,991 tokens and answered in 0.57 s with the same reply.
- **Pipelined prefill:** card 1 reads the next prompt chunk while card 2 finishes the current one, in 2048-token chunks
  (was 256; `--prefill-chunk` up to 2048 sets it, and 1024 gives back about 4 % of decode).
- **MTP draft on by default** (`IE_G5_PIPEDRAFT=0` turns it off).
- **Prefill on XMX:** routed experts with 32 or more rows in a chunk, the dense Q8_0 projections and the MLA absorbs
  run as XMX GEMMs; experts below 256 rows split K four ways (`gemm_fp16_splitk`), and Q4_K/Q5_K dequant is tiled
  through shared local memory (bit-identical). Switches: `IE_G5_XMX_ROWS`, `IE_G5_Q8_GEMM_ROWS`,
  `IE_G5_ABSORB_XMX_ROWS`, `IE_G5_SPLITK` (0 = off each).
- **Checks:** greedy with the CPU expert leg off (`IE_G5_CPU_MISS=0`), the restored turn, pipelined prefill against
  serial prefill and the MTP draft against plain decode each give byte-identical replies. The XMX prefill changes the
  summation order, and benign arithmetic changes move this model's PPL by about 0.002; split-K is no worse (wikitext
  at 16K context: 1.9461 with it, 1.9469 without).
- **The re-published GGUF loads.** Unsloth's GLM-5.3-Flash files were rewritten on October 5 with the architecture
  named `glm5-next`; v0.2.25 refused them ("unsupported architecture"). Both names load now.
- Prefill chunks above 2048 are refused: at 4096 a kernel's 32-bit range overflowed.

[Measurements](docs/glm53/SERVE_SPEED_2026-10-19.md).

### Host↔device copies through pinned memory ([issue #2](https://github.com/Red-Weasel/machx-inference-engine/issues/2))

A B70 wedged after about two hours of `ie serve --gpus 2 --spec` on the Qwen3.8-27B (a copy-engine fault, then a
failed GPU reset). It matches an open driver issue ([intel/compute-runtime#948](https://github.com/intel/compute-runtime/issues/948),
drm/xe#8390) that sustained load exposes on B70 and B580, in other engines too. In #948 the copy engine faults on
single copies of 512 MiB or more from pageable memory, so the engine now copies through pinned memory, at most 64 MiB
a copy:

- Every host↔device copy of the Qwen3.8-27B and 35B-A3B two-card splits, including the card-to-card hand-off, the
  samplers' per-token copies and the dense loaders, goes through a 64 MiB pinned buffer per card. No single copy is
  larger than 64 MiB.
- `--spec`'s MTP draft head loaded `token_embd` and the packed `output.weight` (about 1 GB each) in single pageable
  copies, in exactly the issue's configuration. Both go through the pinned buffer now.
- Small device-to-host reads (up to 1 MiB) run as a kernel on the compute queue: as copy-engine copies they waited
  for the compute → copy-engine hand-off after every step and cost the 27B's two-lane decode 0.55 %.
- **Checks:** the 27B in the issue's configuration (`--ctx 262144 --parallel 1 --spec --spec-k 3`), on one card with
  `--spec`, and with two lanes; the 35B-A3B with one request and with lanes; with and without repetition penalties:
  byte-identical replies to v0.2.25 at the same speed or slightly faster. The prompt-cache slot stash restores
  bit-exactly. No kernel GPU fault in any run.
- **Not shown:** a multi-hour soak. A soak can show the fault; it cannot prove it is gone.
- Switches: `IE_NO_PINNED_STAGE=1` restores the direct copies, `IE_NO_D2H_KERNEL=1` the copy-engine reads,
  `IE_COPY_STATS=1` prints calls and time per copy path at exit.

### What is still slow, and not checked

- **DeepSeek-V4.1-Flash runs on two cards only in v0.2.26.** On a machine with more Arc cards it takes all of them, and
  past two cards prompts over 2,048 tokens fail and attention past 16K tokens of context is wrong. Run it with
  `--cards 0,1` (`ie cards` lists the numbers). Fixed in [v0.2.27](#new-in-v0227).
- GLM-5.3-Flash prefill is bound by streaming the host expert bank over PCIe 5.0 x8 and by per-expert compute;
  dequantizing inside the split-K GEMM is the next step. `ie serve` runs GLM one request at a time.
- The other models (Flash-Next, the DeepSeeks, MiMo, GLM, Gemma and more) still copy host memory directly, mostly
  whole tensors at load. Laguna and Inkling have used the pinned buffer since v0.2.25. Each conversion needs its own
  old-against-new gate.

<a id="new-in-v0225"></a>
## 🆕 New in v0.2.25

Everything since [v0.2.23](https://github.com/Red-Weasel/machx-inference-engine/releases/tag/v0.2.23) (v0.2.24 was not
published). Measured October 13–18, 2026, on Arc Pro B70 cards; greedy unless a line says otherwise.

### Laguna S 2.1 and Inkling-Small run

- **Laguna S 2.1** (poolside, 118B-A8B, UD-Q4_K_M): `ie serve` with its chat template, thinking, tool calls and prefix reuse.
  Its 24-token greedy text matches llama.cpp. On two cards each card runs half the layers and caches its own layers'
  experts. After a 548-token prompt, decode goes from 20.8 tok/s on one card to 32.9 on two, with identical tokens. The
  full `ie serve` test on two cards (chat, a tool call, the tool result, a streamed tool call) decoded 33.7–35.1 tok/s.
  On two cards, card 1 reads the next prompt chunk while card 2 finishes the current one: prefill on a 2,192-token
  prompt goes from 119.1 to 178.4 tok/s, with the same tokens.
- **Inkling-Small** (Thinking Machines Lab, 276B-A12B, UD-Q4_K_XL): `ie serve` with its chat template (8/8
  byte-identical to the GGUF's own), thinking and tool calls. Its greedy text matches llama.cpp (the reference graph in
  llama.cpp PR #25731). On two cards: 22.45 tok/s decode with a cold expert cache; prefill on a 2,200-token prompt goes
  from 146.0 to 211.6 tok/s with the cards overlapped.

### DeepSeek-V4.1-Flash decodes 10.6 % faster

The expert stream cache gets extra slots from a 3 GiB block that prefill borrows as scratch and decode gets back, so
they cost no VRAM at the prefill peak. Decode goes from 8.42 to 9.31 tok/s on the gate prompt; the output is
byte-identical with the block on and off. `IE_DS41_ELASTIC_GIB=0` turns it off.

The DeepSeek V4 and V4.1 tool-call parsers are hardened: a stray `>` or quote left on a tool name is cleaned, markup in
a name is refused, and one-reading JSON slips are repaired (raw control characters, invalid escapes, trailing commas).
A malformed call still executes nothing.

### MiMo-V2.6-Flash decode attention

Two heads per sub-group with float tiles of 8 keys. A full layer at 30K positions × 8 rows takes 2.03 ms instead of
3.74, bit-identical; `ie serve` at 38K tokens is about 6 % faster.

### Reliability

- Pageable host memory: on fresh contexts, copies from it faulted the card (`-EFAULT`, then DEVICE_LOST). Laguna's and
  Inkling's host↔device copies now go through a 64 MiB pinned buffer per card. The VRAM page-alias self-test, which runs
  on every device allocation of 64 MiB or more, does its copy-engine writes and read-back through pinned memory too.
- The Qwen3.8-27B's `ie serve` segfaulted on every exit (restart points freed after their allocators); fixed.
- `--spec` is documented as near-lossless, not lossless: on rare near-ties the verify pass can pick a different token
  than plain greedy decoding. Run without `--spec` for bit-exact output.

<a id="new-in-v0223"></a>
## 🆕 New in v0.2.23

Everything since [v0.2.21](https://github.com/Red-Weasel/machx-inference-engine/releases/tag/v0.2.21) (v0.2.22 was not
published). Every figure was measured on October 12, 2026, on two Arc Pro B70 cards with MiMo-V2.6-Flash-RL, the new code
against the same build with its switches set to the old behaviour; greedy unless a line says otherwise.

### MiMo-V2.6-Flash writes 23–26 % faster, with the same tokens

MiMo's decode is bound by memory traffic: the routed experts that are not in VRAM either cross PCIe or run on the CPU's
E-cores, and both share the same RAM. The CPU half got cheaper: a layer's whole list of CPU experts runs in one parallel
region with one barrier per expert (it was about five regions per expert), the MXFP4 weights decode through an fp16 table
with a 2 KB prefetch, the elementwise work is split over the team, and the hand-offs between the GPU thread and the CPU
team spin for up to 2 ms before they sleep. The FP8 dense projections of a decode step read each weight once for up to
eight rows. Which experts go to the CPU and which to the GPU is unchanged, so every expert is rounded where it was.

| MiMo-V2.6-Flash | old code | v0.2.23 |
|---|---:|---:|
| decode with its DFlash drafter, 7 agent-style prompts x 128 tokens (two A-B-A runs) | 21.8–23.3 tok/s | **27.8–28.3** |
| decode without the drafter (2 prompts) | 14.1–14.7 tok/s | **16.9–18.9** |
| four requests at once in `ie serve`, decode together | 20.6 tok/s | **25.6** |

The generated tokens equal v0.2.21's in every arm (7 x 128). DeepSeek-V4.1-Flash runs the same CPU expert code: decode about
7 % faster (11.3 → 11.8–12.3 tok/s on a 5.7K-token prompt), prefill about 4 %, the text byte-identical in four runs.

### MiMo-V2.6-Flash reads long prompts up to 43 % faster in `ie serve`

A prompt is read in 2,048-token pieces, and the two cards used to take turns on each piece. Now card 0 reads the next piece
while card 1 finishes the current one; every piece is computed as before, so a request's reply is the same.

| `ie serve`, one request at a time | old | v0.2.23 |
|---|---:|---:|
| 6,003-token prompt, request lanes (the default) | 13.4 s | **9.6 s** |
| 5,466 / 5,403 tokens, lanes | 12.9 / 12.2 s | **9.2 / 8.7 s** |
| 37,810 tokens, lanes | 92.5 s | **53.4 s** |
| 6,003 / 37,810 tokens, `--parallel 1` | 12.9 / 91.3 s | **9.5 / 53.0 s** |

The replies were identical, and the lane test tool, which runs with the CPU expert path off, found the logits equal byte
for byte (two lanes and three prompts; one lane and a 37.8K-token prompt). The overlap is used while one request is reading; when a second request
is busy the pieces go one at a time, as before. Two requests at the same time can get other replies than in v0.2.21:
the overlap changes the order of the two requests' steps, and v0.2.21 gives the same replies when the second request
arrives a few seconds later (checked). Image prompts keep the old path.

### Switches

Each restores the old behaviour: `IE_MIMO26_PIPE_PREFILL=0` (the prompt overlap), `IE_DS41_CPU_FUSED=0`,
`IE_CPU_MXFP4_PF=0`, `IE_CPU_MXFP4_F16=0`, `IE_CPU_MXFP4_TEAM=0`, `IE_DS41_CPU_SPIN_US=0`, `IE_DS41_CPU_BLOCKTIME=0` (the CPU
expert code), `IE_MIMO26_FP8_LUT=1` (the FP8 projections).

### What is still slow, and not checked

- **Long-context decode on MiMo:** at 30K tokens a full-attention layer takes 3.65 ms for the eight rows of a drafted step
  (0.55 for one row), bound by the per-key softmax chain. A matrix-engine version would be faster but changes the rounding;
  not done.
- **Not checked:** a client that leaves in the middle of an overlapped prompt read (in the test the server noticed only at
  the end of the prompt, old and new alike).
- **Other models:** their code did not change. The 35B-A3B class (16 lanes, 262K context), Flash-Next and the 27B were
  loaded on this build: replies with thinking on and off and tool calls as before, and on the 35B four requests at once equal
  to one at a time. One sampled 27B request showed the known mid-sentence `</think>` phantom tool call.
- Everything listed under [New in v0.2.21](#new-in-v0221) still holds.

---

<a id="new-in-v0221"></a>
## 🆕 New in v0.2.21

Everything since [v0.2.20](https://github.com/Red-Weasel/machx-inference-engine/releases/tag/v0.2.20). Every figure was
measured on October 5, 2026, on two Arc Pro B70 cards, on community fine-tunes of the models, old path against new path on
the same day; "serve" is `ie serve` with an OpenAI client, greedy unless a line says otherwise.

### Flash-Next reads long image prompts with the image

An image prompt of more than 2,048 tokens was answered by Flash-Next as if there were no image (v0.2.10 through v0.2.20). A
picture of a green square was described correctly at 281 and 1,318 prompt tokens and as "a red circle" or "a blue circle" at
2,199, 5,697 and 16,747. The pipelined prefill (the path for prompts over 2,048 tokens) resets both stages and did not stage
the picture again afterwards, so the model saw image-pad embeddings at plain positions; `IE_Q4E_NO_PIPELINE=1` had been right
before the fix, which is how it was isolated. Now both test images are right at all four lengths and in a two-picture
conversation. The indexer's pooled block keys also take the picture's position streams, as its query already did
(`IE_Q4E_QSA_MROPE_KEYS=0` reverts that part; the evidence for it is weak).

### A conversation edited in the middle restarts from a saved point on Flash-Next, and image conversations keep theirs

The restart points of v0.2.18 now cover Flash-Next at one request lane. Its recurrent state (DeltaNet state and conv, the PLE
conv and history, the indexer's block count) is copied to pinned **host** memory, because the cards are full of expert cache,
at the conversation boundary, at the reply's end and wherever a 2,048-token chunk of the pipelined prefill passes a multiple
of the step; each stage takes its copy right after its own part of the chunk, so the pipeline is not cut. On a 15.7K-token
prompt (`ie serve --ctx 65536`): one line changed two thirds in 28.5 → **18.4 s**, back to the first prompt 28.5 → 18.4 s, the
edited prompt with another question 26.4 → 16.2 s; the first read costs nothing (29.1 s against 29.0). All six replies equal
with the restart points on and off. `IE_DN_LADDER=0` turns them off.

Image conversations keep their restart points too (27B and 35B-A3B splits, Flash-Next): the token record carries the picture's
hash at every image position, so the same picture shares its start and a different picture of the same size ends the shared
part where it starts. The second turn of a 16.7K-token image conversation:

| second turn of a 16.7K-token image conversation | before | v0.2.21 |
|---|---:|---:|
| Qwen3.8-27B | 10.2 s | **4.5 s** |
| 35B-A3B class | 7.2 s | **1.0 s** |
| Flash-Next | 24.8 s | **3.0 s** |

The 35B-A3B replies were byte-equal (five requests, two pictures) and so was Flash-Next's first conversation; Flash-Next's
other follow-up was token-equal for 151 tokens of reasoning and then words its answer differently (the 32-token tail is read
in another chunk shape). `IE_DN_LADDER_VISION=0` turns the image part off.

### `--spec` is offered for the 35B-A3B class and Flash-Next

`ie capabilities` reported `features.speculative` only for the dense 27B and Gemma-4, so a client's load screen had no switch
for the other two even though `--spec` works there. It now reports it for the 35B-A3B class (lookup drafts across the request
lanes) and Flash-Next (lookup drafts at one request lane: with `--parallel` above 1 they are off, and the load says so; they
are not used on image requests). What the switch does is described in [New in v0.2.18](#new-in-v0218).

### Flash-Next's MTP draft head: opt-in, and measured as not worth turning on

`--spec --spec-head <mtp-head.gguf>` (or `IE_Q4E_MTP_HEAD`) at one request lane loads the model's multi-token-prediction head
onto the tail stage (5.2 GB, a separate file taken from the base model's repository; it is not found by itself). Every committed
forward is fed to it, and where there is no repeat to copy a round drafts three tokens and checks four rows with the exact
verify kernels. The tokens are plain decoding's (800 greedy bench tokens and the restore / restart test equal); a draft of five
gave different tokens and was slower, so it stays at three. Measured on the UD-Q4_K_XL file, both cards:

| Flash-Next, MTP head on, against off | off | on |
|---|---:|---:|
| bench decode, greedy | 28.7 / 28.3 tok/s | **30.8 / 33.7** (2.7–3.0 tokens a round) |
| bench decode at temperature 0.7 | | no gain |
| prefill | 502 tok/s | 412 |
| serve, two long reasoning replies | 36.5 / 36.0 s | 34.1 / 33.8 |
| serve, an ordinary question at temperature 0.7 | 9.0 s | 9.4 |
| serve, a 1,800-token file edit with `--spec` | 30.7 s | 33.5 |

A four-row check costs two plain steps and the head takes about 4.7 GiB of expert cache, so it is a small greedy gain against
a slower read; it is off unless a path is given. `IE_Q4E_MTP=0` keeps it off even with a path.

### What is still slow, and not checked

- **Re-checked for this release on October 7, on the build that was published:** Flash-Next with the vision tower answered both pictures correctly at 281, 1,318, 2,386, 6,617 and 16,747 prompt tokens (10 of 10); a 15.6K-token text prompt took 21.0 s to read and 12.4 s after one line changed two thirds in (a restart in place at token 8,192, 4.6 ms); `ie capabilities` reports `speculative` for Flash-Next; the capabilities, CLI-help and ChatML host tests pass. The 27B and 35B-A3B class were not loaded again: their figures above are the October 5 ones.
- **The standalone runner's Flash-Next figures with the head** (37.1–38.2 chat and 44.4–44.6 code tok/s, September 27, greedy,
  96 tokens, the base model) were not reproduced in `ie serve`. A side-by-side run of both on the same served file would say
  why; until then the table above is what the server does.
- **Flash-Next's restart points and lookup drafts are for one request lane**; the lanes do not have them. The MTP head is one
  lane, greedy, and is not combined with images.
- **Not covered:** a copy cursor or change list on the 27B and 35B-A3B class (small expected gain, skipped).
- Everything listed under [New in v0.2.20](#new-in-v0220) still holds.

---

<a id="new-in-v0220"></a>
## 🆕 New in v0.2.20

Everything since [v0.2.18](https://github.com/Red-Weasel/machx-inference-engine/releases/tag/v0.2.18). Every figure was
measured on October 5, 2026, on Arc Pro B70 cards, on community fine-tunes of the models; "bench" is `ie-prompt-bench`
(prompt cache off, greedy, prompts of 2,404 and 10,693 tokens), "serve" is `ie serve` with an OpenAI client.

### One card

Most people have one card. Until now `--gpus 1` put the Qwen models on older code: the 27B on an fp16 path, and the
35B-A3B class on a loader that did not accept a Q5_K_M or Q6_K file at all (`token_embd: unsupported dtype`). A Q8_0,
Q6_K or Q5_K file on one card now runs the two-card model's code on a single stage, so one card gets the same prefill and
decode kernels, the prompt cache, `--spec` with its lookup drafts, the in-place restart points and the request lanes.

| one Arc Pro B70 | prefill, tok/s (2.4K / 10.7K) | decode, tok/s | with `--spec` |
|---|---:|---:|---|
| Qwen3.8-27B Q6_K, before | 190 / 173 | 13.1 / 12.5 | |
| Qwen3.8-27B Q6_K, now | **823 / 830** | **22.0 / 20.4** | 32.6 / 19.8 tok/s |
| 35B-A3B class Q5_K_M, before | did not load | | |
| 35B-A3B class Q5_K_M, now | **1,337 / 1,304** | **87.2 / 82.9** | a 1,800-token file edit 22.2 s → 9.4 s |

- **Replies are the two-card ones**: three greedy file edits gave byte-equal replies on one card and on two, on both models.
- **Several requests at once on one card.** The 35B-A3B class picks its request lanes by what the card has free: 3 with
  the Q5_K_M file (four 1,800-token edits and a question at once: 64.9 s, 45.1 s with `--spec`). The 27B takes one lane
  unless `--parallel N` says more.
- **What fits one 32 GB card**: the model file plus the context. The 27B at Q6_K (22.4 GB) or Q5_K (19.5 GB) and the
  35B-A3B class at Q5_K_M (25.3 GB) were run; the 27B at Q8_0 (29.0 GB) is tight and was not run; the 35B at Q8_0 (37.8 GB)
  does not fit. Other files (Q4_K_M) keep the previous one-card path.
- `IE_QWEN35_ONE_CARD_SPLIT=0` / `IE_Q35MOE_ONE_CARD_SPLIT=0` restore the previous one-card paths.

### A load is tried as asked

The engine no longer refuses a load from a memory estimate.

- **Qwen3.8-27B**: its load-time memory check is gone. It loads at `--ctx 250000` with the prompt cache and `--spec` on.
- **The prompt cache gets what is free.** On the 27B and the 35B-A3B class the cache's room is the VRAM each card reports
  free after the model, the context and the lanes are allocated (less 2 GiB for the first request's working buffers):
  6.1 GB a card on the 27B at `--ctx 200000`, 12.4 GB on the 35B-A3B class at one lane. `IE_PROMPT_CACHE_VRAM_MIB` sets it.
- **Estimates warn.** A lane count the free-memory measure says is too large (27B, 35B-A3B class), Flash-Next's and GLM's
  system-RAM checks, DeepSeek-V4.1's pinned-RAM floor and MiMo's free-memory reserve print a `WARNING` and the load goes
  on. Pinned system RAM cannot be swapped: a model that pins more than the machine has can stall it, and an over-filled
  card can take the display driver down. That choice is now the user's.
- **What still stops a load**: an allocation that really fails, and the two minimums without which a step cannot run
  (MiMo's smallest expert tier, DeepSeek-V4.1's stream partition).

### Restart points on the lead lane

With request lanes on the 35B-A3B class, the lane that holds the long conversation (lane 0, the one at `--ctx`) now keeps
the in-place restart points of v0.2.18: after one line changed two thirds into a 29,300-token conversation the next
request took 7.8 s instead of 10.8 s, and the edited prompt with another question 5.9 s instead of 9.0 s; all six
replies byte-equal with them on and off. Sixteen busy lanes cost nothing measurable (56–58 s with, 55–58 s without).
`IE_Q35MOE_LANE_LADDER=0` turns them off. A conversation short enough for a small lane (`--slot-ctx`) is served there,
without them.

### What is still slow, and not checked

- **Not run on one card**: Flash-Next, the DeepSeek, GLM and MiMo models (they lean on two cards and a lot of RAM), the
  27B at Q8_0, images.
- **Not run**: a load that truly does not fit, and the warning paths themselves (they need a machine short of memory).
- **An explicit `--parallel N` on one card** is tried even when it will not fit; the automatic count is the safe one.
- Everything listed under [New in v0.2.18](#new-in-v0218) still holds.

---

<a id="new-in-v0218"></a>
## 🆕 New in v0.2.18

Everything since [v0.2.13](https://github.com/Red-Weasel/machx-inference-engine/releases/tag/v0.2.13) (versions 0.2.14
to 0.2.18). Every figure was measured on October 4–5, 2026, on two Arc Pro B70 cards, on community fine-tunes of the
models, old path against new path on the same day; "bench" is `ie-prompt-bench` (prompt cache off, greedy), "serve" is
`ie serve` with an OpenAI client.

### Replies that copy are written several times faster (`--spec`)

An agent's reply often repeats text that is already in the conversation: a file returned with one change, a quoted
function, a tool result read back. With `--spec` the engine keeps an index of the conversation's tokens (built per
request, in memory, discarded after). When the last tokens of the reply repeat an earlier span, the tokens that followed
that span are taken as a draft and checked by the model in ONE forward; the reply follows the draft for as long as the
model's own sampled token is the drafted one, and the rest is rolled back. The model still decides every token, with
the request's sampler; nothing is added to the weights or the prompt.

| a reply that returns a file with one identifier renamed (serve, temperature 0.7, 1,800 tokens) | plain | with `--spec` |
|---|---:|---:|
| Qwen3.8-27B Q8_0 | 108.5 s | **28.4 s** |
| 35B-A3B class Q8_0, one request | 24.3 s | **7.1 s** |
| Flash-Next UD-Q4_K_XL | 68.7 s | **30.7 s** |

| bench, greedy | plain | with `--spec` |
|---|---:|---:|
| 27B, a file copied with comments added (400 tokens) | 16.9 tok/s | **146** (58–67 with exact rows only) |
| 27B, a documentation page repeated with rewording | 17.0 | **37.3** |
| 35B-A3B class, the same copy prompt | 78.4 | **281** |
| 35B-A3B class, the reworded page | 84.4 | **118.7** |
| Flash-Next, the copy prompt (600 tokens) | 26.9 | **40.7** |
| ordinary prompts (2.4K / 10.7K tokens): 35B-A3B class | 78.2 / 72.5 | 78.1 / 74.8 |
| ordinary prompts: Flash-Next | 28.7 / 28.2 | 28.7 / 28.2 |

**On the 35B-A3B class it works across the request lanes** (`ie serve --parallel N --spec`): one lookup round runs at a
time and the other lanes make two steps between rounds.

| 35B-A3B class, `ie serve`, 1,800-token file edits at temperature 0.7 | plain | with `--spec` |
|---|---:|---:|
| 8 lanes: 4 edits and 1 ordinary question at once | 36.8 s (202 tok/s together) | **22.6 s** (330) |
| ... the ordinary question beside them | 7.6 s | 10.4 s |
| 16 lanes: 12 edits and 1 ordinary question at once | 74.3 s (294 tok/s together) | **53.6 s** (408) |
| ... the ordinary question beside them | 15.7 s | 19.6 s |

**What it changes in the text.** A long draft is checked through the prefill kernels (the ones that read every prompt),
not the decode kernels, so a token at a near-tie can come out differently from plain decoding, and the text after it
then differs. Measured: Flash-Next's greedy 900-token edit was byte-equal to plain decoding and the first 394 of 600
tokens of its copy bench were equal; on the 35B-A3B class one of three greedy edits was byte-equal and the first
different token of two copy benches came after 143 and 160 of 400 tokens. On the 27B, `IE_QWEN35_LOOKUP_FAST=0` keeps
every row exact (text equal to plain decoding; 58 tok/s on the copy bench instead of 146). No task benchmark was run
with the feature on against off.

On Flash-Next a lookup round costs far more than on the other two (200 ms for 8 rows, about 2.3 s for 512, against
35–42 ms for a plain token), so it waits for a repeat of 32 tokens and starts at 64 rows; a reply that picks up the
copy again after a changed word resumes four tokens later, and a draft stops just before a word pair the reply has
been changing.

### `--spec` on the 27B's Q6_K and Q5_K files

Three faults in the draft head off the Q8_0 path made `--spec` slower than plain decoding on these files (every draft
was noise). Fixed; greedy text equal to plain decoding on both files.

| Qwen3.8-27B, `--spec --spec-k 3`, bench (2.4K / 10.7K-token prompts) | plain | speculative |
|---|---:|---:|
| Q6_K | 21.5 / 19.8 tok/s | **26.9 / 21.6** |
| Q5_K | 23.3 / 21.4 | **26.3 / 22.9** |
| Q6_K, five short prompts (median) | | **33.2** |

`--spec-k 3` measured best (Q8_0 / Q6_K, short prompts: K=3 29.7 / 33.2, K=4 29.3 / 32.4, K=5 28.6 / 28.5 tok/s).

### A conversation edited in the middle restarts from a saved point

These models keep a running state over everything they have read (the DeltaNet layers), which cannot be rewound, so a
change in the middle of a context used to mean reading it again from the last saved prompt. On the Qwen3.8-27B and
35B-A3B splits at one request lane, with the prompt cache on, the engine now keeps small copies of that state every
8,192 tokens while a prompt is read (every 16,384 at `--ctx 200000`), one at the conversation boundary and one at the
reply's end. A next prompt that shares its beginning with the live conversation restarts from the deepest copy before
the change, in place: no KV rows are copied.

| `ie serve --ctx 65536`, greedy, a 29,300-token prompt | before | now |
|---|---:|---:|
| 27B: one line changed two thirds in | 22.9 s | **17.5 s** (12,949 tokens read instead of 29,333) |
| 35B-A3B class: the same | 15.2 s | **9.0 s** |
| 27B: next turns of a conversation too large for the prompt cache | 22.9–23.0 s | **11.1–17.5 s** |

Every reply was byte-equal with the copies on and off (six requests on each model). A copy is 73 MiB a card on the 27B
and 30 MiB on the 35B-A3B class, allocated on first use.

### The 27B loads at long context with the prompt cache on

The 27B's load used to estimate memory and could refuse a long context although it fit. It no longer does (see
[New in v0.2.20](#new-in-v0220)): the prompt cache gets the memory the cards have free, drops its oldest entries to stay
inside it, and skips a snapshot that alone does not fit.

### Switches

On by default where a line says so; `=0` restores the previous path.

| switch | applies to |
|---|---|
| `--spec` | turns the lookup drafts on (with the MTP draft head on the 27B); without it nothing here changes decoding |
| `IE_QWEN35_LOOKUP`, `IE_QWEN35_LOOKUP_FAST` (`=0`: exact rows only), `IE_QWEN35_LOOKUP_MIN` (8) | Qwen3.8-27B split, one request lane |
| `IE_Q35MOE_LOOKUP`, `IE_Q35MOE_LANES_LOOKUP`, `IE_Q35MOE_LOOKUP_MIN` (16), `IE_Q35MOE_LOOKUP_GAP` (2) | 35B-A3B class: one lane; the lanes; the repeat that starts a lookup; the other lanes' steps between rounds |
| `IE_Q4E_LOOKUP`, `IE_Q4E_LOOKUP_MIN` (32), `IE_Q4E_LOOKUP_ROWS` (512) | Flash-Next, one request lane |
| `IE_DN_LADDER`, `IE_DN_LADDER_STEP` (8192) | the in-place restart points (27B and 35B-A3B splits, one lane, prompt cache on) |

### What is still slow, and not checked

- **Lookup needs `--spec`, and one request lane on the 27B and Flash-Next** (the 27B's lanes are off under `--spec`).
- **Only one lookup round runs at a time across the lanes**: one edit gets 3.4×, twelve at once 1.4×, and a lane that
  is not copying waits longer beside them.
- **Ordinary writing is unchanged**: the 27B is still at the memory wall (about 17 tok/s plain, 20–25 with the draft
  head), and at temperature 1.0 fewer drafts are followed than at 0.7 (not measured here).
- **Flash-Next often answers an edit with reasoning only**, in plain decoding too; lookup does nothing for those replies.
- **The restart points are not on the request lanes or Flash-Next**; a prompt identical to the live one still restarts
  from the conversation boundary, not from its last token.
- **`ie serve --help` does not describe the lookup drafts.**
- **Not run for this release:** image requests (they take plain decoding and no restart points), `--int8-kv`, two
  clients sharing one lane during a lookup round, a client that disconnects during one, the 15-agent replay with
  `--spec`, a load of the 27B above `--ctx 200000`.

---

<a id="new-in-v0213"></a>
## 🆕 New in v0.2.13

Everything since [v0.2.8](https://github.com/Red-Weasel/machx-inference-engine/releases/tag/v0.2.8). Every figure was
measured on October 4, 2026 (October 2 where a line says so), on two Arc Pro B70 cards, on community fine-tunes of the
models, old path against new path on the same day; "bench" is `ie-prompt-bench` (prompt cache off, greedy), prompts of
2,404 and 10,693 tokens.

### Prompts are read 1.4–3.7× faster on the Qwen models

A per-card profile of the 27B's prefill showed its attention kernels took 47 % of the time and re-expanding the 8-bit
weights to fp16 on every chunk took 25 %; the matrix multiply itself was 17 %. Three changes, none of them lower
precision:

- **Attention as matrix multiplies.** A prefill chunk's attention is two oneDNN matmuls on the XMX engines (scores and
  output, reading the KV cache in place) with one softmax kernel between them.
- **Q8_0 weights read in place.** The prefill matmul takes the int8 plane and its scales directly (oneDNN weights
  decompression); the expand-to-fp16 pass is gone.
- **The DeltaNet scan keeps its state in registers** (four state columns per thread group, no shared-memory staging).

| model | measure | before | v0.2.13 |
|---|---|---:|---:|
| Qwen3.8-27B Q8_0 | bench prefill, 2.4K / 10.7K tokens | 1,037 / 820 tok/s | **2,962 / 3,001** tok/s |
| | `ie serve`, a 20,248-token turn | 33.0 s | **7.8 s** |
| | `ie serve`, a follow-up of 153 new tokens | 1,233 ms | **381 ms** |
| Qwen3.8-27B Q6_K | bench prefill | 987 / 794 tok/s | **1,378 / 1,549** tok/s |
| 35B-A3B class Q8_0 | bench prefill | 1,816 / 1,256 tok/s | **2,896 / 2,808** tok/s |
| | `ie serve --parallel 4`, a 20,210-token turn | 16.4 s | **5.8 s** |
| | the 15-agent replay of v0.2.8 | 116.1 s | **77.1–77.2 s** |
| | replay: a worker's decode, median (5th percentile) | 9.89 (7.13) tok/s | **14.8–15.2 (12.1)** tok/s |
| | replay: a worker's first token, median; the wave's | 2.79 s; 11.2 s | **1.6–1.7 s; 5.8 s** |
| Qwen3.8-Flash (Flash-Next) | bench prefill, text never seen before / a repeated prompt | 241 / 487 tok/s | **470 / 688** tok/s |
| | `ie serve`, a 20,248-token turn | 39.4 s | **28.1 s** |

Flash-Next has two more changes: its 26.8 GiB per-layer token table is read into RAM in the background at load (it was
read from the file mapping one page fault at a time, which halved the speed on any text the page cache had not seen),
and its sparse attention runs as the same matmuls with the selected keys as a mask, up to 65,536 tokens of context.

Quality: perplexity moved by −0.14 % to +0.21 % across the three models (wikitext, four read lengths on the 27B and
35B; Flash-Next scored through the prefill path), and is identical run to run. Greedy replies can differ from v0.2.8's
at near-ties (another rounding). Decode speed without speculation is unchanged.

### Speculative decoding on the 27B works in normal serving

`--spec` (the model's own MTP draft head) used to run only at temperature 0, on prompts up to 4,096 tokens, and re-read
the whole prompt. It now runs as a step of the normal decode loop: the engine samples every token itself and the step
supplies already-verified logits whenever the sampled token equals the draft. So it works with any sampler, with the
prompt cache and at any prompt length, and the tokens are those of plain decoding — four `ie serve` replies at
temperature 0.7 with a fixed seed were byte-equal to a plain server's.

| Qwen3.8-27B Q8_0, `--spec --spec-k 3` | plain | speculative |
|---|---:|---:|
| `ie serve`, temperature 0.7, short prompt | 17.1 tok/s | **24.3** |
| `ie serve`, temperature 0.7, 10,891-token prompt | 15.9 | **17.8** |
| bench, greedy, five short prompts (median) | 17.1 | **29.7** |

Use it on Q8_0: on the Q6_K file it is slower than plain decoding (14.9 against 21.8 tok/s).

### A memory-page fault is caught at load

On one of the two test cards, two 2 MiB pages of a single GPU allocation can be backed by one physical page: a write to
one silently changes what the other reads. On Flash-Next this put one expert's weights in another expert's cache slot,
and replies ended after a few tokens (`finish_reason: stop`). Since v0.2.13 every device allocation of 64 MiB or more
is tested before use (every word tagged by a kernel, each page's first word rewritten by the copy engine, all verified,
then zeroed; about 0.5 s for 49 GiB across both cards); a faulty allocation is kept aside and another is made.

### Also since v0.2.8

- **Image input on the Qwen3.8-27B and 35B-A3B two-card splits** at `--parallel 1` with `--mmproj`.
- **`/props` `prompt_cache_slots`** reports the two Qwen splits' real prompt-cache capacity.
- **Flash-Next's expert cache counts the context's KV and workspaces** in its budget: at `--ctx 250000` decode went
  from 0.2 to 23 tok/s (October 2).

### Switches

Each new path is on by default and read once per process; `=0` restores the previous path.

| switch | applies to |
|---|---|
| `IE_QWEN35_ATTN_GEMM`, `IE_QWEN35_S8_PREFILL`, `IE_QWEN35_DN_SCAN` | Qwen3.8-27B split: prefill attention, in-place Q8_0, DeltaNet scan |
| `IE_QWEN35_SPEC_STEP`, `IE_QWEN35_SPEC_ROWS` | Qwen3.8-27B with `--spec`: the in-loop step; the verify rows' attention in one pass |
| `IE_Q35MOE_ATTN_GEMM`, `IE_Q35MOE_S8_PREFILL`, `IE_Q35MOE_DN_SCAN` | 35B-A3B class split |
| `IE_Q4E_ATTN_GEMM` (`IE_Q4E_ATTN_GEMM_MAXCTX`, default 65536), `IE_Q4E_S8_PREFILL`, `IE_Q4E_DN_SCAN`, `IE_Q4E_PLE_PREFETCH` (`=wait` blocks the load) | Flash-Next |
| `IE_NO_ALLOC_ALIAS_TEST=1`, `IE_Q4E_NO_ALIAS_TEST=1` | skip the allocation self-test / Flash-Next's expert-cache test |

### What is still slow, and not checked

- **Flash-Next's prefill is now 82 % expert layers** (Q4_K experts in hand kernels); past 65,536 tokens of context its
  previous attention kernel runs.
- **Plain decode on the 27B is at the memory wall** (each card reads its half of the weights, then waits for the other).
- **The speculative gain depends on the draft head's hit rate**: 1.35–1.7 tokens per forward at temperature 0.7.
- **`ie serve --help` still describes `--spec` as greedy-only.**
- **Not run for this release:** image requests on the new prefill paths, `--int8-kv`, the 35B's Q6_K / Q5_K files.
- **The allocation test cannot see** a page shared between two different allocations.

---

<a id="new-in-v028"></a>
## 🆕 New in v0.2.8

Everything since [v0.2.6](https://github.com/Red-Weasel/machx-inference-engine/releases/tag/v0.2.6). The
[release notes](https://github.com/Red-Weasel/machx-inference-engine/releases/tag/v0.2.8) list every change and the
behaviour changes. Three changes to the agent-swarm scheduling of the Qwen3.6-35B-A3B class (Q8_0, split over both
cards); there is no new kernel and no change to the request API. Every figure here was measured on October 2, 2026, on
the driver stack the v0.2.6 figures were measured on, on a community fine-tune of the model, by an independent run of
each build against the build before it, two runs per build where a line gives two numbers; the replies of each build
were compared byte for byte with the build before it.

### The agent replay: 12 % faster, a worker's first token in 2.6–2.8 s

The replay from [v0.2.6](#new-in-v026) (`tools/swarm_replay.py`: 15 worker conversations for 3 turns each, prompts
growing from 1.4K to about 8K tokens, then a wave of 15 new conversations that share one system prompt of about 12K
tokens, with one follow-up each; 75 requests against
`ie serve --gpus 2 --ctx 262144 --parallel 16 --max-queue 16 --thinking on`), every run 75 of 75 requests with 0 errors.
Each row compares two runs of a build with two runs of the build before it, all on October 2: alternating in one
session for the first row, at most three hours apart for the other two (the same prompts). v0.2.6's 139.7 s in the
section below was measured on October 1; the same binary measured 131.3 and 132.4 s on October 2, so compare within a
row, not with the v0.2.6 section.

| change | whole replay | workers' decode per request, median (5th percentile) | workers' first token, median |
|---|---:|---:|---:|
| serial turns beside the lane pipe | 132.4 / 131.3 → **127.7 / 127.7 s** | 8.65 / 8.80 (6.88 / 6.50) → 8.59 / 8.61 (**7.66 / 7.65**) tok/s | 3.79 / 4.79 → 4.16 / 4.00 s |
| decoding lanes regrouped; a lone prompt's remainder re-cut, a prompt's tail first | 127.8 / 128.9 → **122.2 / 122.2 s** | 8.76 / 8.61 (7.68 / 7.24) → **8.85 / 8.93** (7.87 / 7.84) | 4.15 / 4.15 → 4.06 / 4.01 s |
| tiled prefill attention from 512 positions | 122.2 / 122.2 → **116.3 / 116.5 s** | 8.85 / 8.93 (7.87 / 7.84) → **9.83 / 9.86** (7.12 / 7.13) | 4.06 / 4.01 → **2.83 / 2.58 s** |
| **v0.2.6 → v0.2.8** | 131.3–132.4 → **116.3–116.5 s (−12 %)**; the workers phase 82.0–82.8 → 70.3 s | 8.65–8.80 (6.50–6.88) → **9.83–9.86 (7.12–7.13)** | 3.79–4.79 → **2.58–2.83 s** |

- **The serial turns run beside the lane pipe.** Between a lane's prefill pieces and its decode steps the server takes
  short exclusive turns for that lane: restoring a cached prefix, marking a shared prefix, snapshotting the
  conversation, ending the prompt. In v0.2.6 every turn paused the two-card pipe and waited for every step in flight to
  land, because the prompt-end turn ran the prompt's last 3–6 rows (the generation prompt) as a full two-card forward
  on the cards' shared workspace. In one trace of the replay on v0.2.6 that was 84 pauses and 16.5 s of waiting, 89 %
  of it the prompt-end turn's. Now those rows go through the pipe as the prompt's last piece, each turn's copies
  address their lane by index, and the turns run while the other lanes keep stepping; only a lost lane's reset, and
  the snapshot of a reply that ended at its length limit (taken only on templates without thinking), still pause the
  pipe. Measured over two runs of each build: pauses 84–86 → 0, the pipe's paused time 13.3–13.4 → 0.7 s; card 0's
  longest idle gap before a decode step 2.07 s → 0.29 s and its idle time in the workers phase 19.9 → 10.8 s
  (24.5 → 13.8 %); card 1 never idles before a decode step any more; the 15 workers' first tokens at the start of the
  replay 5.17–5.19 → 4.22–4.23 s (median). The median decode did not move, and the trace shows why: without the
  pauses' release bursts the decoding lanes formed smaller groups (3.20 rows per card step against 4.53), which the
  next item fixes. With an 80K-token lead and six workers (the v0.2.6 shape below) nothing regressed: the workers'
  first token 12.2 s against 12.6, the lead's 169.0 s against 169.5, the same replies. The replies of all five lane
  models (35B-A3B class, Qwen3.8-27B, Qwen3.8-Flash, MiMo-V2.6-Flash, DeepSeek-V4.1-Flash) equalled v0.2.6's byte for
  byte (156 checks, 0 differences), and the replay's 45 worker replies too; 28 of the 30 wave replies differ because
  the wave's first prompt took the prefill path of a prompt that starts alone (its first 8,192 rows in one piece) in
  every run of the new builds, a path v0.2.6 takes too, depending on arrival timing (1 of its 4 runs) — the pieces
  decide the bits, as the v0.2.6 note says. `IE_Q35MOE_TURN_DRAIN=1` restores v0.2.6's protocol; on the build with
  only this change the replay's 75 replies then equalled v0.2.6's.
- **Decoding lanes regroup.** The decoding lanes step in groups; a group is one card step that reads the weights
  once, so a row costs 5.7–5.8 ms in a 1-row step and 2.2 ms in an 8-row step (17.5–17.7 ms). The pipe merges only
  the lanes it finds queued when it forms a group, and a landed group's lanes resubmit together, so three or more
  groups rotating over the two cards never met: one lands per step, one forms per step. The paused turns had been
  merging them by accident, releasing every parked lane at once. Now, before forming a group that would leave three or
  more rotating, card 0 waits up to 20 ms for the decode group landing on card 1 and forms from everything queued; one
  or two decoders never wait, and a merge is paid once. In the replay's workers phase: 3.30 → 4.56 rows per decode
  card step (v0.2.6: 4.53), 1-row steps 792–819 → 175–177, 21.9–22.4 → 19.6–19.7 s of decode card time for the same
  7,236 rows; the waits held card 0 for 636–644 ms in all (37–41 waits, 4–5 of them timed out). The replay's replies
  are 75 of 75 identical to the build before: a row's bytes do not depend on its group. `IE_Q35MOE_REGROUP=0` turns it
  off; `IE_Q35MOE_GROUP_WAIT_US` sets the wait. Qwen3.8-27B and Qwen3.8-Flash keep their paused turns and are
  unchanged.
- **The wave's first prompt.** The first change had moved the first token of the shared-prompt wave's leader from
  8.57 s (v0.2.6 when the leader interleaved with its followers from the start) or 10.22 s (v0.2.6 when it prefilled
  alone first) to 12.4 s: released into the running pipe, its remaining 3,275 rows ran as one piece, and its 7-row
  tail queued behind the 14 followers' first pieces. Now a prompt that started alone has its remaining pieces re-cut
  into 512-row pieces as soon as another request waits for its turn (the leader's prefill 11.1 → 8.9 s, where v0.2.6
  alone took 8.8), and a prompt's tail piece goes to the front of the queue (one piece of at most 512 rows per prompt,
  so nothing starves). The leader's first token 12.38–12.43 → **11.17–11.31 s**; the followers' 12.41–12.42 →
  **11.29–11.31 s** (v0.2.6: 11.28–11.36 or 12.93–13.00, by the same timing). The leader stays 2.6–2.7 s behind
  v0.2.6's better outcome: see [What is still slow](#what-is-still-slow-v028).
- **Tiled prefill attention from 512 positions.** v0.2.6 took the tiled attention kernel for a prefill piece whose last
  position reached 6,144 and the previous kernel below, a threshold copied from the 27B and never measured on this
  class. Measured on the replay's 512-row pieces (card 0 medians): below 6,144 the previous kernel cost 155 ms + 30 ms
  per 1,000 positions of depth, the tile 159 + 18 at every depth, with no overhead at depth 0 (156.5 against 158.0 ms),
  so a piece at 4–6K depth (296 ms) was slower than one at 6–8K (276 ms). From 512 positions every piece lies on the
  one line: 208.0 → 190.1 ms at 0–2K (−9 %), 247.1 → 215.0 at 2–4K (−13 %), 295.8 → 248.8 at 4–6K (−16 %),
  unchanged from 6K up. In the replay: the workers' first token 4.06 / 4.01 → 2.83 / 2.58 s (median), their prefill
  1,085 → 1,171 tok/s together, their decode median 8.85 / 8.93 → 9.83 / 9.86 tok/s, the workers phase 75.9 → 70.3 s;
  the wave, all of it deeper than 8K, is unchanged. One request at a time: a 2,038-token cold prompt 1.41 → 1.28 s
  (server-side 1,395 → 1,271 ms; measured with the threshold set by environment on the v0.2.6 build), 8,065- /
  16,369- / 32,161-token prompts unchanged within 0.4 % (their 8,192-row pieces were on the tile already); needle
  prompts of 2,043 and 3,580 tokens got their first token in 1.36–1.42 s instead of 1.47–1.50 and in 2.30–2.31 s
  instead of 2.65–2.67, found 6 of 6 needles, and gave byte-identical replies. Numerics: perplexity on the
  12,288-token anchor is 2.3529 at both thresholds; on prefill chunks of 4,096 / 2,048 / 1,024 / 512 rows, which
  change kernel, it moves −0.064 / +0.183 / −0.497 / +0.028 % (511 scored tokens each; the sign changes between
  windows). Bits: a prompt whose prefill pieces end between 512 and 6,143 positions computes other bits than on v0.2.6
  (39 of the replay's 45 worker replies differ, 6 are identical; the 30 wave replies, deeper than 8K, are identical);
  prompts shorter than 512 tokens and pieces ending at 6,144 or deeper are unchanged. It also removes a dependence of
  the bits on timing: on v0.2.6 a prompt crossing 6,144 computed its rows below 6,144 with the other kernel if it had
  been re-cut into 512-row pieces beside a running lane (28 of 30 wave replies differed between two v0.2.6 runs at the
  same threshold). `IE_Q35MOE_FA2_TILE_MINCTX=6144` gives v0.2.6's kernel choice: with it the release build
  reproduced v0.2.6's recorded replies on the check's short prompts, tool call and batch of four, and v0.2.6's
  perplexity to six decimals on the chunks that change kernel. The 27B's own threshold is unchanged.

### Serving

- **The load log says which protocol a run used**: `[qwen35moe] serial turns run BESIDE the lane pipe ...` (or
  `DRAIN the lane pipe (IE_Q35MOE_TURN_DRAIN=1)`), `[qwen35moe] decode regroup ON: stage 0 waits up to 20000 us ...`
  (or `OFF`), and `[qwen35moe_split] prefill attention: tiled (FA2 wide tile) from 512 positions, naive below ...`.
- **`/health` gains** `turns_nodrain` (serial turns that ran beside the pipe), `turns_boundary_first`, and on the
  35B-A3B class `pipe`: `groups` (the decode groups formed so far, by size), `regroup_waits`, `regroup_merges`,
  `regroup_timeouts`, `regroup_wait_ms`. `drains`, `drain_ms`, `drain_max_ms` and `paused_ms` now count only the turns
  that paused the pipe. The shutdown line's `groups by size` gains the regroup counts.
- **A stop is as fast as before**: 0.45 s from `POST /admin/shutdown` to process exit on the release build with the
  80K-token lead and six workers mid-run (a 512-row piece at 42K positions in flight), a clean restart that answered
  the same reply, and 0 GPU fault lines after each of the 40 GPU jobs that checked this release (0.53 s on the build
  before the attention change; 0.38 s on the first build of the series with four ~18.8K-token prompts mid-prefill,
  where v0.2.6 took 0.43).

### Switches

Each is read once per process and applies to the 35B-A3B class's two-card split with more than one lane; the
kernel threshold applies to `--parallel 1` as well.

| switch | default | what the other value does |
|---|---|---|
| `IE_Q35MOE_TURN_DRAIN` | unset: the serial turns (restore, shared-prefix mark, conversation snapshot, prompt end, the snapshot of a reply that ended with a stop) run beside the lane pipe, each waiting only for its own lane's steps | `=1` every turn pauses the pipe and the prompt's last rows run inside the prompt-end turn, as in v0.2.6 |
| `IE_Q35MOE_REGROUP` | on | `=0` no wait before a decode group forms; the groups stay as the lanes' arrival aligned them |
| `IE_Q35MOE_GROUP_WAIT_US` | 20000 (1–1,000,000) | the most card 0 waits for the decode group landing on card 1 before forming a group that would leave three or more rotating |
| `IE_Q35MOE_FA2_TILE_MINCTX` | 512 (6144 in v0.2.6): a prefill piece whose last position reaches this takes the tiled attention kernel | `=6144` v0.2.6's kernel choice (the same bytes for the same prefill pieces); `IE_Q35MOE_NO_FA2_TILE` set to any value: the previous kernel at every depth |

<a id="what-is-still-slow-v028"></a>
### What is still slow

- **Many agents reading at once.** With 15 agents that each append 1–3K tokens of tool output per turn, an agent
  decodes at a median 9.8 tok/s (5th percentile 7.1), against 25.9 tok/s per agent when 16 only write. The cards
  still spend the difference reading the agents' prompts.
- **The first prompt of a shared-prompt burst.** When 15 conversations arrive together with one shared prompt, the
  first one's first token comes at 11.3 s, against 8.6 or 10.2 s on v0.2.6 (by the timing of the followers' arrival);
  the 14 followers' at 11.3 s, as v0.2.6's better outcome. The cause is not established: the leader's prefill is as
  fast as v0.2.6's (8.9 s), but 2.3–2.4 s pass between its first sampled token and the first byte the client receives,
  against 1.3–1.4 s on v0.2.6. A test build that ran the leader's first decode step ahead of the followers' pieces
  did not change its first token (11.2 s), so the decode queue is not the cause. Not fixed in this release.
- **The slowest 5 % of agent replies decode slower than on the build before the attention change**: 7.87 / 7.84 →
  7.12 / 7.13 tok/s, still above v0.2.6's 6.50–6.88. Per-step times are unchanged; the slowest replies are 18–55
  tokens long and decode during the replay's opening while 14 other lanes read their prompts, and the faster pieces
  leave more 1-row decode steps (285–288 against 175–177 in the workers phase).
- **Bits change for prompts with prefill pieces ending between 512 and 6,143 positions** on the 35B-A3B class;
  perplexity on such chunks moved by at most 0.5 % in either direction. `IE_Q35MOE_FA2_TILE_MINCTX=6144` gives
  v0.2.6's kernel choice.
- **The regroup wait holds card 0 for up to 20 ms per merge**: 636–650 ms over the replay (37–46 waits, 4–8 of them
  timed out at the bound).
- **The changes are for the 35B-A3B class only.** Qwen3.8-27B and Qwen3.8-Flash keep their paused turns, and the
  v0.2.6 list below still applies.

---

<a id="new-in-v026"></a>
## 🆕 New in v0.2.6

Everything since [v0.2.0](https://github.com/Red-Weasel/machx-inference-engine/releases/tag/v0.2.0). The
[release notes](https://github.com/Red-Weasel/machx-inference-engine/releases/tag/v0.2.6) list every change and the
behaviour changes. Most of the work serves one workload: **an agent harness that runs a lead and up to 15 sub-agents
on one engine**, all of them reading files and writing at the same time, on the Qwen3.6-35B-A3B class (Q8_0, split
over both cards). Figures were measured September 29 – October 1, 2026 on the driver stack v0.2.0 shipped on; the
35B-A3B-class figures, and the Qwen3.8-27B's 16-lane and Q6_K / Q5_K figures, are on community fine-tunes of those
models. One run per figure unless a line says A-B-A. The new scheduling is for the 35B-A3B class; the kernels and
the serving changes say which models they reach.

### Agent swarms: up to 16 agents that read and write at once

v0.2.0's 16-lane figure (310 tok/s) was measured with short prompts and long replies. Agents do the opposite: each
turn appends 1–3K tokens of tool output and writes a short reply, so the cards spend most of their time reading. The
engine's replay of that workload (`tools/swarm_replay.py`) runs 15 worker conversations for 3 turns each (prompts
growing from 1.4K to about 8K tokens), then a wave of 15 new conversations that share one 12.3K-token system prompt,
with one follow-up each: 75 requests against `ie serve --gpus 2 --ctx 262144 --parallel 16 --thinking on`, the flags
the Dream Agent Harness starts it with. Its worker phase reads 87.8K new prompt tokens and writes 8.6K.

| build | whole replay | decode, summed over the run | decode per request, workers (median) | the shared-prompt wave |
|---|---:|---:|---:|---|
| September 30, before this work | not finished at the 336 s cut (45 of 75 requests) | 25.4 tok/s | 3.87 tok/s | 0 of 30 requests done: each of the 15 agents read the shared prompt itself |
| v0.2.6's scheduler and kernels, October 1 | **139.7 s**, 75 of 75 | **101.2 tok/s** | **8.10 tok/s** (5th percentile 6.64) | 30 of 30 done |

Step by step, each pair of runs made back to back (the same build measured 146 s and 158.0 s in two sessions, so
compare within a row, not down a column):

| change | whole replay | decode, summed over the run |
|---|---:|---:|
| a shared prompt read once, conversations kept per lane, tiled prefill attention (September 30) | not finished at 336 s → 212.7 s | 25.4 → 67.0 tok/s |
| native int-dot Q8_0 MoE kernels (October 1) | 214.9 → 169.6 s | 66.3 → 84.2 |
| both cards busy during a deep prefill, short requests first (October 1) | 166.2 → 154.3 s | 86.3 → 92.7 |
| 512-row prefill pieces beside running lanes, were 2,048 (October 1) | 156.1 → 144.6 s | 91.6 → 99.1 |
| native int-dot Q8_0 GEMVs (October 1) | 144.8 → 139.7 s | 99.0 → 101.2 |

- **A shared prompt is read once.** When several agents arrive with the same system prompt and tools, the first one
  reads it and the others wait for it and restore it (the prefill FIFO, now on by default for the 35B-A3B class). In
  the replay's wave of 15 agents with a 12.3K-token shared prompt, all 15 used to read it themselves and none had
  finished a reply after 142 s; now 14 of 15 restore 12,279 tokens and the wave's 30 requests finish in 69 s
  (September 30; 53.2–58.4 s on the October 1 builds). `IE_LANES_PREFILL_FIFO=0` turns it off; with it off the wave
  was cut at the deadline with 18 of 30 requests done.
- **A conversation resumes in its lane.** Each lane keeps a checkpoint of its conversation, so the next turn restores
  in place (sticky lanes); the prompt cache is sized for the lanes within a VRAM budget, and a conversation's new
  snapshot replaces its older ones instead of pushing other conversations out. Worker follow-ups that restored their
  previous turn: 6 of 30 before, 30 of 30 now, and the worker phase reads 87.8K new tokens instead of 126.6K. A new
  user query after a tool loop restores up to the previous query's end (the anchor snapshot: 373 cached tokens instead
  of 0 in a five-round test). At 16 lanes and `--ctx 262144` the checkpoints take 491 MiB per card and the cache holds
  up to 40 entries in 2.24 GiB per card, with 1.5 GiB per card kept free.
- **Long prompts prefill faster at depth.** The split's prefill attention takes the tiled kernel from 6,144
  positions (from 512 since v0.2.8, [above](#new-in-v028)): a cold 55,923-token prompt in 94.5 s instead of 200.4 s,
  and a follow-up turn with 1,164 new tokens at 56K depth in 6.38 s instead of 11.70 s (September 30). Not
  bit-identical: perplexity 2.3529 against 2.3525 (+0.017 %; a 12,288-token prefill, then 511 scored tokens), and
  needles at 10 / 50 / 90 % depth found 6 of 6 at 32K and 54K. Setting `IE_Q35MOE_NO_FA2_TILE` restores the previous
  kernel and its exact output.
- **Both cards busy during a deep prefill.** A lane's next piece enters card 0 while card 1 still runs the piece
  before it (the lane pipeline). A 51,459-token prompt prefilling beside a decoding lane: first token in 64.1 s
  instead of 119.3 s (×1.86), the cards 93 / 96 % busy instead of 50 / 51 %, and the lane decoding beside it at
  18.1 tok/s instead of 10.9, with the same bytes (October 1). `IE_Q35MOE_LANE_PIPELINE=0` turns it off.
- **Short requests go first.** A prompt with at most 16,384 tokens left to read goes ahead of a long prompt's next
  piece and past the FIFO's window; the long prompt waits for at most 2 short pieces or 10 s. With an 80K-token lead
  prefilling and six ~2.2K-token workers arriving 2 s later, the workers' first tokens came at 53 s; with the lane
  pipeline alone they came at 208 s, and with neither at 267 s. The lead was not slowed: its first token came at
  175.9 s, against 208.0 s and 267.7 s (October 1, 64-token replies). `IE_Q35MOE_SHORT_FIRST=0` turns it off.
- **Workers keep writing during a deep prefill.** A long prompt that started alone in 8,192-row pieces is cut into
  512-row pieces once another lane decodes or reads a short prompt (re-cut), and its next piece waits until every
  decoding lane has made 32 steps, for at most 2 s (the decode quota). Before, a worker got one token per lead piece.

The same lead and six workers, all on October 1 (`--parallel 16 --ctx 262144 --thinking on`, a 79,952-token lead):

| workers' replies | build or setting | workers' first token | workers' decode while the lead prefills | workers done | lead's first token |
|---|---|---:|---:|---:|---:|
| 69–319 tokens | lane pipeline and short-first only | 53.2 s | 0.09 tok/s each | 176.8 s (median) | 175.8 s |
| 69–319 tokens | **v0.2.6 defaults** | **12.6 s** | **20.1 tok/s** each (median) | **18.6 s** (median; the last at 29.5 s) | 169.8 s |
| 1,200 tokens | lane pipeline and short-first only | 34.2 s | 0.09 | 202.7 s | 175.9 s |
| 1,200 tokens | **v0.2.6 defaults** | not recorded | **11.6** | **116.1 s** | 214.2 s |
| 1,200 tokens | `IE_Q35MOE_DECODE_QUOTA=0` | 12.7 s | 0.51 | 187.5 s | 162.4 s |

The short-reply row for the defaults was measured with those values set by environment, on the build before they
became the defaults. The quota is a trade. With short, tool-call-sized replies it costs the lead nothing (169.8 s
against 175.8 s). With long worker replies the lead's prefill takes 214 s: 22 % more than before and 32 % more than
with the quota off, and all the work is done at 215 s instead of 190 s. `IE_Q35MOE_DECODE_QUOTA=0` turns the quota
off: every job then finishes soonest, and agents decode at about 0.5 tok/s while a deep prompt prefills.

### Tool calls and reasoning in the OpenAI fields

- **XML tool calls come back as structured `tool_calls`.** Models whose GGUF chat template teaches the `<function=`
  XML tool form (Qwen3.8-27B, the 35B-A3B class) get that template's own tools block and history form, and their
  calls are parsed into `tool_calls` with parameters typed by the request's schema. A captured Dream explorer request
  went from 0 of 8 alone and 0 of 8 at once to 7 of 8 and 8 of 8 structured (35B-A3B class, `--parallel 16`,
  September 30; the miss was a call the model cut off itself). `IE_QWEN_TOOLS_JSON=1` restores the Qwen3 JSON
  preamble (1 of 8 on that request).
- **Calls are taken only from the answer.** With thinking on, a call block the model quotes while it reasons is never
  a call; a function name the request does not list is rejected; `True`, `02` and Python-quoted lists are typed by the
  schema. A reply that ends with a complete call without ever closing its reasoning is accepted as that call.
- **Thinking goes to `reasoning_content`** on the Qwen thinking templates (Qwen3.8-Flash, Qwen3.8-27B, the 35B-A3B
  class), streamed and non-streamed alike; `content` holds the answer only. Before, the reasoning arrived in `content`
  with an empty `reasoning_content`. A reply cut off before the model closes its reasoning is all `reasoning_content`
  with an empty `content`, as on DeepSeek, MiMo and GLM. With thinking off the bytes are unchanged.
- **Checked on October 1** on Qwen3.8-Flash (1 and 4 lanes), Qwen3.8-27B, the 35B-A3B class (16 lanes),
  MiMo-V2.6-Flash and DeepSeek-V4.1-Flash: one-call requests 4 of 4 structured on each, and requests that paste a
  tool-call snippet as text gave 0 calls. On the 35B-A3B class, every round of a four-round tool loop restored the
  round before.

### Faster kernels

In the one-token Q8_0 GEMV, the engine's portable integer-dot helper compiled to 28 instructions per dot on the B70,
24 of them byte moves; the compiler's native dot takes 4. v0.2.6 moves the Q8_0 kernels of the 35B-A3B class,
Qwen3.8-27B and Qwen3.8-Flash to the native dot, each in a new kernel beside the old one, with the same per-lane sums
in the same order: the replies checked on all three models, and perplexity on the 35B-A3B class, are byte-identical
with the switches on or off.

| kernel | measured | switch (`=0` = the previous kernel) |
|---|---|---|
| Q8_0 MoE prefill, down and gate+up (35B-A3B class) | per launch at 2,048 rows: down 17.56 → 3.15 ms, gate+up 10.57 → 6.26 ms. One request's prefill, A-B-A: 2,038 tokens 2.20 → 1.41 s, 8,065 tokens 9.04 → 5.96 s, 16,369 tokens 22.72 → 16.44 s, 32,161 tokens 60.86 → 48.38 s | `IE_Q8_MOE_DOWN_V2`, `IE_Q8_MOE_GATEUP_V2` |
| Q8_0 MoE decode and lane rows (35B-A3B class) | 16 lanes 390.6–391.3 → **414.1** tok/s together (+5.9 %, 25.9 per lane), 8 lanes 315.2–316.7 → 331.9, one request 80.8–81.1 → 81.9–82.4; A-B-A, `--ctx 32768 --parallel 16` | `IE_Q8_MOE_DECODE_V2` |
| Q8_0 GEMVs, lane rows and one token (Qwen3.8-27B, 35B-A3B class, Qwen3.8-Flash) | Qwen3.8-27B 16 lanes 113.7–113.8 → **153.5** tok/s together (+34.9 %), 8 lanes 92.3 → 111.3; Qwen3.8-Flash 16 lanes 124.6–124.8 → 128.0 (+2.6 %); one request +0.4–0.6 %; A-B-A, `--ctx 8192 --parallel 16` | `IE_Q8_SOA_BATCHED_V2`, `IE_Q8_SOA_GEMV_ND`, `IE_Q8_SOA_GEMV_G_ND` |
| XMX decode attention at head size 256, from 4,096 tokens of context (27B and 35B-A3B splits) | decode at a 32,979-token prompt: 35B-A3B class 42.01 → 57.95 tok/s, Qwen3.8-27B Q8_0 13.75 → 14.56, Q6_K 16.68 → 17.89. Not bit-identical: perplexity moves by at most 0.002 nats | `IE_Q35_XMX_DECODE` |
| K/V prefetch and a wider combine pass in decode attention | at a 32,979-token prompt: 35B-A3B class 36.25 → 41.67 (prefetch) and 57.92 → 60.91 (combine), Qwen3.8-27B 12.69 → 13.65 and 14.57 → 14.82; same bytes | `IE_FA2_VEC_PF`, `IE_FA2_TILE_PF`, `IE_FA2_COMBINE_SPLIT` |
| shared-expert gate in one pass (35B-A3B class) | decode after a 1K-token prompt 62.0 → 82.6 tok/s; same bytes | `IE_Q35MOE_SHEXP_GATE_V0=1` = the previous kernel |
| lane rows' decode attention in one launch per pass (27B and 35B-A3B splits) | 35B-A3B class 16 lanes 348.9 → 390.7 tok/s (+11.7 %), four 16K lanes +5.3 %; Qwen3.8-27B four 16K lanes +2.9 %; same bytes | `IE_Q35_ROWS_ATTN` |

The attention and shared-expert rows are from September 29–30, the int-dot rows from October 1. The 35B-A3B class's
16-lane figure on this short-prompt test was 310.2 tok/s in v0.2.0's table and is 414.1 here, measured with the same
server flags but a longer reply cap (1,600 tokens against 512) on a different community fine-tune of the model, so
the two are not a like-for-like pair; the gain this release claims is the A-B-A's +5.9 %. On the Qwen3.8-27B the prefix cache shared by
several conversations is now on by default, cut on the model's 512-row prefill grid so single-request output does not
change: four new agents behind a 13.6K-token shared prefix got their first tokens in 5.6–8.5 s instead of 72–75 s
(`IE_QWEN35_SHARED_PREFIX=0` turns it off).

### Serving

- **The engine picks the lane count.** `ie serve` without `--parallel`, or with `--parallel auto`, sizes the request
  lanes at load and logs why (`[lanes] auto ...`); `/props` `total_slots` and `/health` `parallel` report the pick,
  and `--max-queue` defaults to the pick + 8. An explicit `--parallel N` loads exactly as before. Measured picks
  (October 1): the 35B-A3B class at `--gpus 2 --ctx 262144` takes **16 lanes** of 32,768 positions (9.44 GiB free per
  card against 8.68–8.69 needed); Qwen3.8-27B Q8_0 takes 16 at `--ctx 8192`, 12 at `--ctx 16384` and 1 at
  `--ctx 32768` (its load budget has no room for a second lane there); MiMo-V2.6-Flash, DeepSeek-V4.1-Flash and
  Qwen3.8-Flash take a fixed **4 lanes of 16,384** positions, because their lanes come out of the expert cache. One
  card, `--int8-kv`, `ie run`, a switch that refuses the lanes, and every other architecture give 1. The replay above
  ran the same with the pick as with an explicit 16 (167.2 s against 166.7 s). A four-request batch equalled the solo
  replies on all five models under the pick (MiMo with its drafter off, MiMo and DeepSeek-V4.1 with the CPU expert
  path off).
- **`/props` reports `slot_ctx`**: the positions each lane after the first holds (lane 0 holds `n_ctx`), 0 with one
  lane. A client can size a sub-agent's context to its lane, 32,768 by default on the 35B-A3B class, instead of to
  the lead's window.
- **A stop is fast and safe.** SIGTERM, SIGINT or `POST /admin/shutdown` now ends every request at once, drops the
  queued work and waits only for the steps already on a card; a running 35B-A3B prefill piece stops at its next layer.
  The log ends with `[ie] stopped in X.X s (waited for N in-flight GPU steps)`. A harness that kills a server which
  is slow to stop leaves work on the card: on September 30 that ended in GPU page faults and an engine reset.

| stop request to process exit | before | v0.2.6 |
|---|---:|---:|
| 4 lanes, four ~18.8K-token prompts mid-prefill | 14.58 s | **0.43 s** |
| 16 lanes at `--ctx 262144`, a 79,738-token prompt mid-prefill beside six ~15.5K-token prompts | 49.70 s | **1.08 s** |
| 16 lanes, the 80K lead and six workers, on the release's defaults | — | 0.45–0.53 s |
| Qwen3.8-27B, 4 lanes mid-prefill | — | 0.82 s |
| Qwen3.8-Flash, 4 lanes mid-prefill (it waits for the running chunk) | — | 3.08 s |

Every stop left 0 GPU fault lines, and a server started right after each 35B-A3B stop loaded and answered
(October 1). The bound is one layer of the running prefill piece, measured down to 43K tokens of depth; deeper stops
were not measured. DeepSeek-V4.1-Flash and MiMo-V2.6-Flash stop as before, at the next token.

### Native Q6_K and Q5_K on the 27B and 35B-A3B splits

- **Qwen3.8-27B (two-card split):** Q6_K decodes at **22.0 tok/s** instead of 5.2, and a Q5_K_M file, which did not
  load, at **24.0 tok/s**; Q8_0 is unchanged at 17.2 with the same bytes (one request, September 29). The weights are
  repacked once at load from the file's own bits (6.56 / 5.63 bits per weight) for an int-dot GEMV, and the lanes'
  rows match the one-token kernel bit for bit.
- **35B-A3B class:** Q6_K / Q5_K dense weights and experts run from the file's own bits instead of being requantized
  to Q8_0 at load, row batching included, and the Q5_K tensors that stopped a Q5_K_M file from loading now load. On
  a test file requantized from the Q8_0 model to pure Q5_K: decode 62.1 → 70.1 tok/s, a 3.4K-token prefill
  867 → 934 tok/s, perplexity 5.9314 against 5.8671 for Q8_0, and 4 and 16 lanes identical to solo (September 29). A
  published Q6_K or Q5_K_M file of this class was not measured.
- `IE_QWEN35_SPLIT_KQ=0` keeps the previous paths on both.

### Switches

Every default below can be turned off on its own; each is read once per process.

| switch | default | what the other value does |
|---|---|---|
| `--parallel` | `auto`: the load picks the lanes | `--parallel N` (1–16): exactly N, as in v0.2.0 |
| `IE_LANES_PREFILL_FIFO` | on for the 35B-A3B class, off on the other lane models | `=0` every waiting prompt's pieces at once; `=1` turns it on for Qwen3.8-Flash and Qwen3.8-27B |
| `IE_Q35MOE_STICKY_LANES` | on | `=0` no per-lane checkpoint |
| `IE_Q35MOE_LANES_CACHE` | on: up to max(12, 2 × lanes + 8) entries within a VRAM budget | `=0` 12 entries, no budget; `IE_PROMPT_CACHE_MAX_ENTRIES` and `IE_PROMPT_CACHE_VRAM_MIB` set the limits |
| `IE_Q35MOE_CACHE_SUPERSEDE` | on | `=0` a conversation keeps its older snapshots |
| `IE_Q35MOE_ANCHOR` | on | `=0` no snapshot kept at the last user query |
| `IE_Q35MOE_NO_FA2_TILE` | unset: tiled prefill attention from `IE_Q35MOE_FA2_TILE_MINCTX` positions (6144 in v0.2.6, 512 since v0.2.8; the 27B's threshold is its own) | set to any value: the previous kernel and output at every depth |
| `IE_Q35MOE_LANE_PIPELINE` | on | `=0` one piece of a lane in the pipe at a time |
| `IE_Q35MOE_SHORT_FIRST` | on, with `IE_Q35MOE_SHORT_ROWS` 16384, `IE_Q35MOE_SHORT_SLOTS` 2, `IE_Q35MOE_SHORT_WAIT_MS` 10000 | `=0` the FIFO window and arrival order alone |
| `IE_Q35MOE_MIX_CHUNK` | 512 rows | `=<rows>` another piece size; `=0` the plan's 8,192-row pieces, which also turns re-cut off |
| `IE_Q35MOE_RECUT` | on | `=0` a prompt that started alone keeps its pieces |
| `IE_Q35MOE_DECODE_QUOTA` | 32 steps, with `IE_Q35MOE_QUOTA_MAX_MS` 2000 | `=0` off: the most throughput, agents stall while a deep prompt prefills |
| `IE_Q8_MOE_DOWN_V2`, `IE_Q8_MOE_GATEUP_V2`, `IE_Q8_MOE_DECODE_V2` | on | `=0` the previous MoE kernels, same bytes |
| `IE_Q8_SOA_BATCHED_V2`, `IE_Q8_SOA_GEMV_ND`, `IE_Q8_SOA_GEMV_G_ND` | on | `=0` the previous GEMV kernels, same bytes |
| `IE_Q35_XMX_DECODE` | on from `IE_Q35_XMX_DECODE_MIN` (4096) tokens of context | `=0` the previous decode attention and its bytes |
| `IE_FA2_VEC_PF`, `IE_FA2_TILE_PF`, `IE_FA2_COMBINE_SPLIT` | 8, on, 16 | `=0` each: no prefetch, the original combine kernels |
| `IE_QWEN35_SHARED_PREFIX` | on (Qwen3.8-27B) | `=0` off |
| `IE_QWEN35_SPLIT_KQ` | on | `=0` Q6_K / Q5_K through the previous fallbacks |
| `IE_QWEN_TOOLS_JSON` | unset | `=1` the Qwen3 JSON tool preamble |
| `IE_LANES_TRACE`, `IE_DECODE_PROF` | off | `=1` one log line per card step; a per-token decode breakdown (27B and 35B-A3B splits) |

`/health` gains lane counters: `lookaheads`, `short_bypass`, `short_guard`, `short_guard_wait`, `recuts`,
`quota_holds`, `quota_guard`, `snapshots`, and `drains` / `drain_ms` / `drain_max_ms`.

### What is still slow

- **Many agents reading at once.** With 15 agents that each append 1–3K tokens of tool output per turn, an agent
  decodes at a median 8.1 tok/s (5th percentile 6.6), against 25.9 tok/s per agent when 16 only write. The cards
  spend the difference reading. The replay's conversations stay under about 8K tokens and it has no lead. A live
  session is slower still: with a lead that started 15 file-reading workers in one reply (the Dream Agent Harness,
  October 2, one session, the build before `slot_ctx`), the 57 replies of the first ten minutes read 145K new prompt
  tokens and decoded at a median 6.1 tok/s; the 37 that ended with 15 lanes busy at a median 4.0 (slowest 3.2), and
  replies with one lane busy at 61.8. Decoding inside the other lanes' prefill steps is the next work on this.
- **A deep prefill beside workers that write long replies is about 22 % slower** than before (the decode quota,
  above). `IE_Q35MOE_DECODE_QUOTA=0` reverts it.
- **The first request after an upgrade compiles the new kernels once**: 4.87 s to the first token instead of
  0.29–0.35 s on the 35B-A3B class, 6.95 s instead of 1.85 s on Qwen3.8-Flash. The result is cached on disk and
  later server starts do not pay it. A machine with an empty kernel cache compiles every kernel and takes longer
  (not measured).
- **A prompt that arrives beside running lanes computes other bits than the same prompt alone** on the 35B-A3B
  class: it is read in 512-row pieces (a prompt that gets company mid-prefill is re-cut the same way). A prompt of up
  to 512 tokens, a prompt that starts alone and runs alone, and `--parallel 1` are byte-identical to before.
- **Long-context replies differ from v0.2.0's** on the 27B and 35B-A3B splits: the tiled prefill attention (from
  6,144 positions on the 35B-A3B class in v0.2.6, from 512 since v0.2.8; `IE_Q35MOE_FA2_TILE_MINCTX=6144` gives
  v0.2.6's bytes) and the XMX decode attention (from 4,096) are not bit-identical to the kernels they replace.
  Perplexity moved by +0.017 % and by at most 0.002 nats.
- **The new scheduling is for the 35B-A3B class only.** On Qwen3.8-27B, Qwen3.8-Flash, MiMo-V2.6-Flash and
  DeepSeek-V4.1-Flash a long new prompt still slows or pauses the other lanes while it prefills. The Qwen3.8-27B
  gets no lanes from the pick at `--ctx 32768` with the prompt cache on.
- **A default load of MiMo-V2.6-Flash or Qwen3.8-Flash now has 4 lanes, and their lanes do not take images.** Pass
  `--parallel 1` for image input and for the one-lane server of v0.2.0.
- **Tool calls:** a complete call block that the model writes in its answer is taken as a call even when prose
  follows it, so a prompt that asks the model to reproduce a call snippet can produce a call.
- **DeepSeek-V4.1-Flash greedy replies can differ between two server sessions** of the same build (seen on October 1
  with the previous build too; within a session both builds agree). The cause is not established.

---

<a id="new-in-v020"></a>
## In v0.2.0

Everything since [v0.1.0](https://github.com/Red-Weasel/machx-inference-engine/releases/tag/v0.1.0) (September 21, 2026).
The [release notes](https://github.com/Red-Weasel/machx-inference-engine/releases/tag/v0.2.0) list every change,
including the few behaviour changes. The layout, card and supervisor features are additive: without `--config` and
`--cards`, the engine parses its arguments and picks its GPUs exactly as before.

### Several models on one endpoint

- **`ie supervise --config <layout.json>`** starts every server of a layout as its own `ie serve` child, each with its
  own model, cards, port, context and prompt cache, and serves **one OpenAI-compatible endpoint** in front of them. A
  request goes to the server its `"model"` names (or the layout's `default`); streams pass through byte for byte, and a
  client that disconnects is disconnected upstream. `GET /v1/models` lists every server and whether it is loading or
  ready, `GET /health` aggregates them, and `GET /props?model=<name>` is that server's own `/props`. A server that
  crashes is reported while the others keep serving; `"restart": "on-failure"` restarts it (at most 3 times, never after
  a lost device). Shutdown asks every child to stop and never kills one: killing a process that holds a model can
  wedge the GPU.
- **Layout files for `ie serve --config`.** A JSON file holds a server's model, cards, port, context and every launch
  flag, plus environment variables; it is validated by the same parser as the command line, and flags on the command
  line win.
- **`--cards` pins a process to chosen GPUs**, and **`ie cards`** lists them without loading anything. At most one
  engine process holds a card at a time (a per-card lock). Pinned to card 1, a server put 2,292–2,363 MiB on card 1
  while card 0 stayed at 28 MiB; two servers, one per card, loaded side by side and answered concurrent requests.
- **`ie --help`, `ie help <command>` and `ie <command> --help`** print every flag, its default, the architectures it
  applies to and the environment variables that matter, without loading a model.

A card belongs to one server at a time, so on a two-card machine a model served across both cards (as DeepSeek-V4.1
and MiMo are) is the whole layout, and smaller models can run one per card. [Layouts, routing, card locks and
limits](docs/serve_config.md).

<a id="several-requests-at-once-request-lanes"></a>
### Several requests at once: request lanes

`ie serve --parallel N` serves up to **16** requests at once on MiMo-V2.6-Flash, DeepSeek-V4.1-Flash, Qwen3.8-Flash,
the Qwen3.6-35B-A3B class and Qwen3.8-27B.
Each model checks at load whether N lanes fit its memory and refuses, with the numbers, a count that does not.
Since v0.2.6, a load without `--parallel` picks the lane count itself, so where this section calls `--parallel 1` the
default, that was v0.2.0's default; `--parallel 1` still gives that server ([New in v0.2.6](#new-in-v026)).
New for the 35B-A3B class, Qwen3.8-Flash and Qwen3.8-27B is **row batching**: the decoding lanes' one-token steps are
grouped, and a group runs as one card step that reads the weights once. Every reply is byte-identical to the same
request run alone (since v0.2.6, on the 35B-A3B class, for prompts of up to 512 tokens and prompts that start alone:
a longer prompt arriving beside running lanes is read in 512-row pieces and computes other bits). Here and below,
"byte-identical" and "the previous server byte for byte" compare requests with the
same sampling settings ([recommended sampling](#recommended-sampling-per-model)).

| model | 1 request | 4 at once | 8 at once | 16 at once | |
|---|---:|---:|---:|---:|---|
| Qwen3.6-35B-A3B class | 60.8 tok/s | 178.8 | 249.2 | **310.2** | ×5.11 at 16 |
| Qwen3.8-Flash | 28.0 | 74.7 | 97.7 | **118.4** | ×4.24 at 16; long counting-task replies |
| Qwen3.8-27B | 17.1 | 60.0 | 88.4 | **108.0** | the previous joint-step path: 49.3 / 60.0 / 63.4 at 4 / 8 / 16 |
| MiMo-V2.6-Flash | ~20 | 22.8 | – | 24.7 | flat (DFlash drafter on, the default) |
| DeepSeek-V4.1-Flash | ~13 | 22.6 | – | 25.7 | ×1.92 at 16 |

Tokens per second summed over the requests, on the release-candidate build, new driver stack, September 27–28, 2026:
`ie serve --ctx 32768 --parallel 16` with lanes of 32,768 positions (the 27B `--ctx 16384 --slot-ctx 4096`), served
defaults, greedy, short prompts and long replies, one A-B-A run per N (one request alone, N together, one alone).
Qwen3.8-Flash's figures depend on the workload (through its expert-cache hits). DeepSeek-V4.1 got a long tutorial
task instead of the counting task, which it declines.
With row batching off, Qwen3.8-Flash makes 60.9 tok/s at 4 and 67.1 at 16.

What each agent sees: tokens per second per request, approximate, assuming an even share (the total above ÷ N):

| model | N=4, each | N=8, each | N=16, each | alone |
|---|---:|---:|---:|---:|
| Qwen3.6-35B-A3B class | 44.7 | 31.2 | 19.4 | 60.8 |
| Qwen3.8-Flash | 18.7 | 12.2 | 7.4 | 28.0 |
| Qwen3.8-27B | 15.0 | 11.1 | 6.75 | 17.1 |

Choosing N: use few lanes when each agent needs to be fast, and many lanes for bulk throughput.

**Why MiMo and DeepSeek-V4.1 scale less.** Their experts live partly in host RAM: a token's experts that are not on
the card come over PCIe or run on the CPU expert leg, and with two or more requests that host side, not the cards,
sets the pace. Lanes share out that fixed budget of expert work instead of adding to it; on V4.1 the CPU leg is
estimated at about 94 % busy at 16 lanes. On MiMo the drafter already fills a step's 8 rows with a single request, so
with drafting on the aggregate stays flat (with the drafter off, an earlier run reached 29.1 tok/s at 16).

**Shared-prefix cache.** On the 35B-A3B class, Qwen3.8-Flash and Qwen3.8-27B (on by default), a system
prompt plus tool schemas that several conversations share (1,024 tokens or more) is cached once and restored into any lane. Four agents arriving at
once with a 13.1K-token shared prefix (16 tools) got their first tokens in 2.9–3.1 s instead of 60.5 s on the 35B-A3B
class, and with an 8.7K-token prefix on Qwen3.8-Flash in 4.2–4.5 s instead of 65.6 s. The output is byte-identical to
a cold prefill. `IE_SHARED_PREFIX=0` turns it off. On the 27B the cache boundary sits on the model's 512-row prefill grid,
so its single-request output is unchanged with the cache on; `IE_QWEN35_SHARED_PREFIX=0` turns it off there.

**Context per lane.** 16 lanes of 64K context fit on the 35B-A3B class (31.06 GB used per card) and on Qwen3.8-Flash.
On Qwen3.8-Flash every lane's context comes out of the expert cache, so 64K lanes decode about 10 % slower than 8K lanes
(20.7 against 23.0 tok/s alone, 47.0 against 51.4 at 16, measured before row batching); on the 35B-A3B class the lane
size does not change short-prompt speed.

**Switches.** `IE_Q35MOE_ROWS=0`, `IE_Q4E_ROWS=0` and `IE_QWEN35_ROWS=0` turn row batching off (one step per lane);
`IE_Q35_ROWS_ATTN=0` makes the 27B / 35B-A3B row step run its decode attention one row at a time again (by default
the group's rows go through one launch per pass, byte-identical to the per-row loop: 35B-A3B 16 lanes +12 %, four
16K lanes +5 %; 27B four 16K lanes +3 %);
`IE_QWEN35_LANES=0` puts the 27B back on its joint-step path; `IE_SHARED_PREFIX=0` and `IE_QWEN35_SHARED_PREFIX=0` as above.
`IE_QWEN_TOOLS_JSON=1` renders tool requests with the Qwen3 JSON preamble again on models whose chat template teaches the
`<function=` XML tool form (Qwen3.8-27B, the 35B-A3B class; by default those get their template's tools block and their XML
calls are parsed into structured `tool_calls`: the Dream explorer request went from 0/16 to structured calls).
`IE_LANES_PREFILL_FIFO` (with `IE_LANES_HANDOVER_MS`) sends new prompts through the cards one at a time and hands the
cards back to the decoding lanes between them: in a burst of four ~13K-token prompts beside four decoding lanes, the
longest decode pause fell from 27.8 s to 11.4 s, while the burst's first tokens came at 45–91 s instead of 52 s. Since
v0.2.6 it is on by default for the 35B-A3B class (`=0` turns it off there, [New in v0.2.6](#new-in-v026)) and stays
opt-in (`=1`) on Qwen3.8-Flash and Qwen3.8-27B. Opt-in: `IE_MIMO26_DFLASH_MAX_LANES=5` stops MiMo's
drafting while five or more lanes decode (off by default: it was slower at 8 lanes).

**MiMo lanes and short prefixes.** At `--parallel` > 1, MiMo no longer reuses a cached prefix shorter than 1,024 tokens,
so a reply no longer depends on which lane served it or in what order requests arrived; short multi-turn chats re-read
up to 1,023 tokens a turn. `--parallel 1` is unchanged.

**Limits.** A long new prompt's prefill pauses the decoding lanes until it ends (see the prefill FIFO above; since
v0.2.6 the 35B-A3B class keeps its decoding lanes stepping during a long prefill, [New in v0.2.6](#new-in-v026)). With the drafter
on (the default), MiMo can give a different reply beside other requests than alone on some sampled or thinking prompts:
1 of 16 requests at 16 lanes, and 2 of the release gate's prompts at 4 lanes; with the drafter off
(`IE_MIMO26_DFLASH=0`) every check passes. On DeepSeek-V4.1 at `--parallel` > 1 a follow-up turn reuses a lane's cached
prefix and can differ from the same turn read cold at `--parallel 1` (pre-existing: the previous build gives the same
bytes; batch equals solo within one server). MiMo and DeepSeek-V4.1 are bound by the CPU expert leg, not the cards.

The first lanes were MiMo's; the per-model notes below date from September 26–27 and, unless the table above repeats
them, were measured with two to four lanes.

A single MiMo-V2.6-Flash request keeps each card busy only 51–64 % of the time.
v0.2.0 gives the MiMo forward **lanes**: each lane has its own attention caches, sliding-window rings and drafter
context, carved out of the static expert tier; one extra lane at 32K context costs about 1.34 GB across both cards.
With two lanes, card 0 runs one lane's step while card 1 runs the other's, and each card is 87–99 % busy.
With four lanes, two lanes' rows go through one forward together; every shared operation is bit-identical row by row
to a one-row call.

| lanes | aggregate decode | against one request |
|---:|---:|---:|
| 1 | 15.1–17.0 tok/s | — |
| 2 | 28.1–28.2 tok/s | **×1.66–1.69** |
| 4 | 28.9–30.0 tok/s | **×1.85–1.90** |

Plain decoding with the CPU expert path on, as served; A-B-A runs of the lanes test tool on held-out Dream prompts.
With the CPU expert path off, every lane's output is byte-identical to the same request run alone,
and with one lane (`--parallel 1`) the engine is the previous one: the same tokens and VRAM use, at the same speed within
run-to-run noise.
MiMo's single-request default also runs the DFlash drafter (23.6 tok/s), so the served gain over one drafted request is
smaller than these ratios: served, with the lanes drafting too, two requests together make ×1.25 of one drafted request
and four ×1.27 (below).

- **`ie serve --parallel N` for MiMo-V2.6-Flash** (N up to 16). `--parallel 1` (the default until v0.2.6)
  is the previous server byte for byte, streamed responses included (ids and timings aside).
  Lane 0 keeps `--ctx` and every other lane gets `--slot-ctx` positions (default 32,768); a load whose lanes do not fit
  is refused with the numbers.
  The lanes draft with DFlash within a budget of 8 rows per step: a request decoding alone drafts up to 7 tokens as
  before, two decoding requests up to 7 each, three or four up to 3 each (`IE_MIMO26_DRAFT_BUDGET=0` drafts only for a
  request decoding alone).
  On held-out Dream transcripts two requests decode at **28.38 tok/s** together, 14.2 tok/s each, and four at
  **28.46 tok/s**, 7.1 each: ×1.25 and ×1.27 against one drafted request on the same prompts.
  A 1.6K-token prompt arriving while three requests decode got its first token in 4.4 s, within one prefill chunk of its
  time alone, and the decoding requests pause for about that long (measured before the draft budget).
  With the CPU expert path and the drafter off, every request's reply equals its solo run and a cancelled request leaves
  the others unchanged; over 20 requests host memory grew 17 MiB after the first wave, and VRAM and threads stayed flat.
  Limits: images are served at `--parallel 1` only; prompt lookup is off above 1; with the drafter on, a greedy reply can
  change at a near-tie when other requests decode beside it; and a request prefers a lane with room for its reply, but
  when only a smaller lane is free its reply can be cut at that lane's size.
- **`ie serve --parallel N` for DeepSeek-V4.1-Flash** (N up to 16, on both cards). `--parallel 1` (the default until
  v0.2.6) is the previous server byte for byte, streamed responses included (ids and timings aside). Lane 0 keeps `--ctx` and every
  other lane gets `--slot-ctx` positions (default 32,768), out of the static expert tier. Prompt lookup works per request,
  as with one lane.
  Two requests decode at **24.92 tok/s** together, 12.46 each, against 14.81 / 13.99 tok/s for one request (×1.73); more
  lanes add room for more requests, and little speed (22.6 tok/s at 4, 25.7 at 16, table above).
  A 1.7K-token prompt arriving while two requests decode got its first token in 7.9 s, against 7.1 s alone; over 20
  requests host memory grew 10 MiB after the first wave, VRAM 10 MiB per card, and threads stayed at 119.
  With the CPU expert path off, every request's reply equals its solo run, prompt lookup on or off, and a cancelled
  request leaves the others unchanged.
  Images work with several lanes: a prompt with images prefills in its own turn while the other requests wait.
  Limits: with more than one lane the load refuses DSpark (`IE_DS41_SPEC=1`), `IE_DS41_PROFILE_OUT`,
  `IE_DS41_DUMP_ROUTING`, expert parallel (`IE_DS41_EP`) and a single card; the lanes were measured with `--ctx 32768` and
  prompts up to 8K tokens, not at the 75,000-token context of the quick start below. The same lanes also run in the
  `ie-ds41-lanes-test` tool (Benchmarks).
- **GLM-5.3-Flash:** request lanes and a two-card pipe, in a test tool (`ie-glm-lanes-test`), off by default. Two lanes
  decode at 22.26 tok/s together against 13.28 for one request (×1.676, in the configuration `ie serve` uses); with the
  CPU expert path off, each lane's output is byte-identical to its solo run. `ie serve` runs GLM one request at a time
  in this release. [Measurements](docs/glm53/P4_B7_LANES.md).
- **`ie serve --parallel N` for Qwen3.8-Flash** (N up to 16, on both cards), the first model on a **shared request-lanes
  module** (admission, lane choice, the card pipe, cancel and shutdown in one place) that the 35B-A3B class and the 27B
  below also use.
  Each lane holds its own attention, indexer and DeltaNet state, taken out of the expert cache (about 0.55 GiB per card
  per extra lane at 32K); `--parallel 1` (the default until v0.2.6) is the previous server byte for byte, and at `--parallel 2` every
  request, sampled ones included, streamed the same bytes as at `--parallel 1`.
  Two requests decode at **59.0–62.6 tok/s** together against 29.0–31.9 for one (×1.94–2.06, two runs, the base model,
  short prompts); with row batching, 16 decode at 118.4 tok/s together (table above). Over 16 requests after the first
  four, host memory grew 1 MiB, and VRAM and threads stayed flat.
  Limits: images are served at `--parallel 1` only; while a long prompt prefills beside them, the other requests slow sharply or
  pause. `IE_Q4E_LANES=0` restores the old time-sliced path, `IE_Q4E_ROWS=0` one step per lane.
- **`ie serve --parallel N` for Qwen3.6-35B-A3B-class models** (`qwen35moe`, split over both cards, N up to 16) on the
  same module.
  An extra lane at 32K takes 0.34 GiB per card; `--parallel 1` is the previous server byte for byte, and at `--parallel 2`
  sampled, tool-call, thinking, follow-up-turn and 8K-token requests all equal `--parallel 1`. Before row batching two
  requests decoded at **117.09 tok/s** together against about 61 for one (**×1.91**), three at 117.24 (×1.92); with it,
  4 decode at 178.8 and 16 at 310.2 (table above). A card holds about 2.8 GiB
  more VRAM at `--parallel 2` before any request (the lane plus a prefill workspace sized up front). Measured on a Q8_0
  fine-tune of Qwen3.6-35B-A3B; images at `--parallel 1` with `--mmproj` (the Qwen3.8-27B bullet below). `IE_Q35MOE_LANES=0` restores the one-at-a-time path,
  `IE_Q35MOE_ROWS=0` one step per lane.
- **Qwen3.8-27B** now serves `--parallel N` (up to 16) on the shared lanes module with row batching: 16 requests decode
  at 108.0 tok/s together against 17.1 alone, where its previous joint-step path reached 63.4 (table above), every reply
  byte-identical to the same request alone. `IE_QWEN35_LANES=0` restores the joint-step path; on it, two requests
  decoded at 32.28 tok/s together against 17.32 for one (×1.86, September 26), and a long prompt held up the other
  request while it prefilled (13.0 tok/s decode during a 3.4K-token prefill).
- **Images at `--parallel` > 1:** since v0.2.27 the Qwen3.8-27B and 35B-A3B splits take images on every lane
  ([New in v0.2.27](#new-in-v0227)). Where the lanes cannot take images (MiMo-V2.6-Flash, Qwen3.8-Flash, and
  DeepSeek-V4-Flash with its vision sidecar), `/props` says vision is not ready and an image request gets
  HTTP 400 `vision_not_ready` before admission. The DeepSeek-V4-Flash case was verified with host tests and a code
  probe, not with the model loaded.
- **Qwen3.8-27B and 35B-A3B image input** (`--gpus 2 --parallel 1 --mmproj <mmproj-...-F16.gguf>`): the Flash-Next
  vision tower class with each model's own projector (its `mm.2` width is read from the file: 5120 for the 27B, 2048
  for the 35B-A3B, 2560 on Flash-Next; F16 and BF16 projectors load; the 35B-A3B Distill repo's
  `mmproj-Qwen3.8-35B-A3B-F16.gguf` is found beside the model by name), spliced into the split's embedding rows with
  the 3-stream M-RoPE positions Flash-Next uses. Text requests run the same kernels as before. GPU-gated separately;
  see the release notes.

[Lanes](docs/mimo26/P4_B1_LANES.md), [the card pipeline](docs/mimo26/P4_B2_PIPELINE.md),
[row groups](docs/mimo26/P4_B3_ROWS.md), [serving with `--parallel N`](docs/mimo26/P4_B4_SERVE.md),
[the draft budget](docs/mimo26/P4_B5_DRAFT_BUDGET.md), [DeepSeek-V4.1 serving](docs/deepseek41/P4_B6B_SERVE.md).

<a id="recommended-sampling-per-model"></a>
### Recommended sampling per model

- **Requests that omit sampling fields now use each model's published recommendation for thinking or instruct mode**,
  so sampled replies differ from v0.1; pass the fields, or set `--temp/--top-k/...` or `IE_SERVE_*`, to keep the old
  0.7/40/0.95. The order is the request's value, then a command-line flag or `IE_SERVE_*`, then the model card's value
  for the request's mode, then the library default. Greedy requests (a temperature of 0) and requests that set
  `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty` and the repeat penalty are unchanged; `max_tokens` and
  `frequency_penalty` are not part of it.
- **The cards' values:** Qwen3.8-27B and Qwen3.8-Flash think at temperature 1.0, top_p 0.95, top_k 20, and answer
  without thinking at 0.7, 0.80, top_k 20 with presence 1.5; the Qwen3.8-35B-A3B distill thinks at 0.6 and uses the
  same instruct row; MiMo-V2.6-Flash, GLM-5.3-Flash and DeepSeek-V4.1-Flash use 1.0 and 0.95 (GLM has no official
  instruct mode). Fields a card leaves out are switched off; other models keep the library defaults.
- **`chat_template_kwargs`** takes `enable_thinking` and `reasoning_effort` in the form the Qwen cards use (the
  top-level field wins), and **`ie capabilities`** reports a `recommended` block (per mode the values, a when-to-use
  note and the maximum output; the effort levels, context and card link) and the real per-model `defaults`.
- DeepSeek-V4.1 and MiMo-V2.6 sample on the host without presence or frequency penalties: a nonzero value is served
  without them and logged as a WARNING. `scripts/hermes-engine` no longer wipes its own prompt-cache caps at
  `--parallel` > 1.

[Server controls](SERVER_CONTROLS.md).

### MiMo-V2.6-Flash sees, keeps conversations, and reports its vital signs

- **Native vision from the checkpoint's own tower**, on the GPU. The tower's block weights stream from pinned host
  memory, so an image encode borrows a 766 MiB block on the first card and returns it.
  Keeping that block free costs about 1.3 % of decode time in an A-B-A on the deterministic expert path.
  Its output sits within 5.4e-3 relative L2 of an fp32 reference of the checkpoint's own module, 11–20× closer than
  the module's own BF16 run.
  Images go in as OpenAI `image_url` parts, a picture the prompt cache has seen is never encoded again, and
  `GET /props` says whether this load takes images.

- **Other conversations are kept in host memory.** Switching back to a conversation restores its state instead of
  re-reading it: a 123.7K-token conversation resumed after ten side requests in 1.7 s instead of 415.3 s.
- **A discarded reply resumes in seconds.** The state at the end of the prompt is kept, so a request that repeats the
  prompt after a cut or discarded reply starts decoding at once: 3.9 s instead of 44.8 s to the first token at 16K
  tokens, bit-identical to a fresh read.
- **Tool calls repaired.** At temperature 1 the model sometimes leaves a parameter unterminated or quotes an enum value;
  each call is now parsed on its own, repaired where the intent is unambiguous, and logged. The host sampler sorts only
  as far as the top-p nucleus reaches: 12 ms to 1.8 ms per sampled row with the same picks.
- **Vital signs, opt-in.** A streamed request with `"ie_vitals": true` gets the sampling distribution's entropy and
  margin and the drafter's hit counts every 16 tokens, and a summary at the end. Without the field the stream is byte
  for byte what it was;
  with it, sampling costs about 0.1 ms more per row.
  MiMo-V2.6 only for now.

[Conversations in host memory and the prompt-end snapshot](docs/mimo26/P7_FIX64_FIX70.md), [vital signs](docs/mimo26/IE_VITALS.md).

### Serving that holds up

- **DeepSeek-V4.1's disk prompt cache survives rebuilds.** Entries are keyed by a manifest of the source files that
  decide its numerics, not by the executable, so an unrelated rebuild no longer empties the cache; a unit test checks
  that no numerics source is missing from the key.
  The first turn after a rebuild restored from disk in 1.4 s where the cold prefill had taken 79 s.
- **An idle-spin watchdog.** If the server burns CPU with nothing in flight, it names the busy threads in its log and in
  `/health`;
  20 of 20 client disconnects mid-generation left it idle.
- **A lost device ends the process** (exit code 75) so a supervisor can see it, instead of leaving an unhealthy server
  spinning in teardown; `IE_EXIT_ON_DEVICE_LOST=0` keeps the old behaviour.
- **Steadier long sessions:** `ie serve` grows less per request (glibc's mmap threshold is pinned) and no longer
  leaks an expert-cache event per reply, the CPU expert path also serves DeepSeek-V4.1 prompt chunks, and teardown
  drains every in-flight copy before it frees memory.

[The disk cache key](docs/deepseek41/103_PREFIX_CACHE_NUMERICS_KEY_2026-09-24.md), [the idle-spin watchdog](docs/server_idle_spin_watchdog_2026-09-24.md).

### A newer Intel driver stack

- **Released on Intel compute-runtime 26.35, IGC 2.41.5 and GuC firmware 70.65** (from compute-runtime 26.22, IGC 2.33
  and GuC 70.54). A SYCL context that holds both cards no longer costs host RAM for device memory: allocating 8 GiB on
  one card through such a context now leaves available host RAM unchanged, where it used to drop by 8.03 GiB. The engine already worked around that mirror with one
  context per card ([below](#earlier-updates)).
- **Output quality is unchanged.** DeepSeek-V4.1 perplexity 1.88767 against 1.88776 on the old stack over 16,383 tokens
  (0.04 standard errors apart), MiMo-V2.6 wikitext-2 3.4734 against 3.4749, and the Qwen3.8-27B gives byte-identical
  text on both stacks with the same binary. Greedy replies of the MoE models can differ from the old stack's at near-ties
  (new code generation). No GPU faults over the trial; the card firmware (IFWI) was checked, not changed.
- **Qwen3.8-27B `--spec`** passes its 5-prompt byte-identity certification (twice, deterministically) on the new stack,
  but it is not byte-identical to plain greedy decoding on every prompt: on one of two longer served prompts it picked a
  different near-tie token.

### Measured and closed

- **A restricted draft vocabulary for MiMo's drafter** (scoring only the most frequent token ids) is built, measured and
  left out of this release: the drafter's LM head is 0.74 % of decode time, and a 64K-token subset would make 2.6 % of generated tokens
  impossible to draft. [Measurement](docs/mimo26/P4_B5V_DRAFT_VOCAB.md).

---

## Highlights

- 🆕 **Agent swarms on two B70s** — a lead and up to 15 sub-agents on one `ie serve` (Qwen3.6-35B-A3B class, Q8_0): a shared system prompt read once, each conversation resumed in its lane, both cards busy during a deep prefill, structured tool calls and `reasoning_content`, and a lane count the engine picks at load. A 15-agent replay that did not finish in 336 s took 139.7 s on v0.2.6 and takes 116 s on v0.2.8 (v0.2.6 measured 131–132 s in that session). See [New in v0.2.8](#new-in-v028) and [New in v0.2.6](#new-in-v026).
- 🐋 **DeepSeek-V4.1-Flash on two B70s** — the 475 GB safetensors checkpoint with host-resident experts: 223K-token context verified, native tool calls and **image input** through `ie serve`, a prompt cache that answers follow-up turns in ~1–2 s, and prompt-lookup speculation that decodes agent tool loops **1.47× faster**, and several requests at once ([lanes](#several-requests-at-once-request-lanes)). See [the V4.1 numbers](#deepseek-v41-flash).
- 🆕 **MiMo-V2.6-Flash** — Xiaomi's 309B / 15B-active hybrid sliding-window model, running from its safetensors the day it was released: XMX attention kernels for its 192/128 head sizes, FP8 dense weights kept FP8 on the card, its bundled DFlash drafter decoding **1.46×** faster, native vision, conversations kept in host memory, and request lanes that decode several requests together ([lanes](#several-requests-at-once-request-lanes)). See [the MiMo numbers](#mimo-v26-flash).
- 🧩 **Several models, one endpoint** — `ie supervise` routes each request by model name to its own `ie serve` child on its own cards; `--cards`, layout files and `ie cards` make placement explicit. See [New in v0.2.0](#new-in-v020).
- 🏛 **Dense, MoE and hybrid models** — GLM-5.3-Flash, DeepSeek-V4.1-Flash, MiMo-V2.6-Flash, DeepSeek-V4-Flash, Qwen3.8-Flash-Next, Qwen3.6, Qwen3 / Coder / Tongyi, Qwen3-Next, Gemma-4, gpt-oss, and Llama-compatible dense models. GLM-5.2 and Tencent Hy4-preview have experimental standalone runners. See [architecture coverage](#supported-architectures) for entry points and status.
- 👁 **Native vision** — DeepSeek-V4.1-Flash and MiMo-V2.6-Flash (each checkpoint's own vision tower, no extra files), Qwen3.8-Flash-Next and experimental DeepSeek-V4-Flash-Vision-Exp, including image inputs through the OpenAI-compatible API. DeepSeek-V4 vision requires its native vision sidecar weights.
- 🥇 **Beats llama.cpp on Arc** — on prefill *and* decode across the models below.
- 🧠 **Runs the big ones** — gpt-oss-**120b** (117B) and Qwen3-Next-**80B** on 2× B70 via tensor-parallel; **~2.5× faster than LM Studio** on 120b.
- 🔀 **Multi-GPU built in** — `ie serve --gpus 2` (tensor-parallel + layer-split), no P2P required.
- 🔌 **OpenAI-compatible server** + tool-calling (Harmony + Qwen) + **image inputs** (`image_url` data URIs) — point any OpenAI client (or [Hermes](https://github.com/NousResearch)) at `:11435`.
- 📦 **One-command Docker** — `docker pull` (or build) → `ie-docker serve` → running on your Arc GPU in minutes. The prebuilt image dates from July 2026 and predates DeepSeek-V4.1, MiMo-V2.6 and `ie supervise`; build from source for those.
- ✅ **Correctness-first** — PPL-validated, per-layer cosine ≈ 1.0 vs a llama.cpp oracle, bit-exact where claimed.

---

## Supported architectures

Coverage below describes this source branch. A standalone runner does not imply
integration with `ie serve`; experimental ports have narrower qualification than
the benchmarked models. Prebuilt container images may lag these source updates.

| Family / architecture | Models | Entry point and coverage |
|---|---|---|
| **Ling-3.2-air** · safetensors folder (`bailing_moe_v3_vl`) | Original FP8 checkpoint | `ie serve <model dir>`; text chat, prompt reuse and automatic tool calls; one request at a time, no images; measured on two Arc Pro B70s at 32K context with 112.5 GiB of pinned host memory for experts ([v0.2.54](#new-in-v0254)) |
| **GLM-5.3-Flash** · `glm5next` | UD-Q4_K_XL GGUF | `ie serve` and `ie-glm5next-run`; sparse MLA + KDA, host-resident MoE, two-GPU pipelined prefill and MTP draft; kernel and full-model validation in [PERFORMANCE.md](PERFORMANCE.md); request lanes and a two-card lane pipe in a test tool (`ie-glm-lanes-test`, off by default; `ie serve` runs one request at a time) |
| **DeepSeek-V4.1** · safetensors directory (`deepseek_v41`) | Flash (FP8 dense, MXFP4 experts) | `ie serve <model dir>` and `ie-ds41-run`; a pipeline over two or more cards (`--gpus N`) or opt-in tensor parallel (`IE_DS41_TP=1`), CSA/engram/hyper-connections, three expert tiers (VRAM, pinned host RAM, NVMe), chunked long-context prefill, native DSML tool calls, native vision, prefix cache (memory + disk, keyed by its numerics), prompt-lookup speculation, request lanes and a decode pipe across the cards served with `ie serve --parallel N`; needs ~256 GB of system RAM. |
| **MiMo-V2.6** · safetensors directory (`mimo_v2`) | Flash-RL (FP8 dense, MXFP4 experts) | `ie serve <model dir>` and `ie-mimo26-run`; two-card pipeline, 9 full-attention + 39 sliding-window layers with sinks (K 192 / V 128) on XMX prefill and split-K decode kernels, FP8-resident dense weights, three expert tiers (VRAM, pinned host RAM, NVMe) with a CPU expert path, the checkpoint's DFlash drafter for speculative decoding (on by default; prompt-lookup speculation when a checkpoint has none), XML tool calls, thinking on/off, native vision (the checkpoint's own tower), conversations kept in host memory and a prompt-end snapshot, request lanes (card-pipelined, row-batched) served with `ie serve --parallel N`, opt-in vital signs; measured with 256 GB of system RAM. Pro not yet qualified |
| **DeepSeek-V4** · `deepseek4` | Flash (ggml-org MXFP4, Q8_0 dense), Flash-Vision-Exp | `ie serve`; streaming expert caches, long-context sparse attention, prompt caching and structured tool calls; experimental native vision requires sidecar weights |
| **Qwen3.8-Flash-Next** · `qwen4exp` | Qwen4 preview | `ie serve`; DeltaNet + sparse QSA, hyper-connections, PLE embeddings, streamed MoE and native vision; request lanes on two cards served with `ie serve --parallel N` (up to 16, row-batched, shared-prefix cache; 4 lanes when `--parallel` is left out, images at `--parallel 1`) |
| **Qwen3.5 / Qwen3.6 / Qwen3.8 hybrid** · `qwen35`, `qwen35moe` | 27B dense (incl. Qwen3.8-27B), 35B-A3B MoE | `ie serve`; gated-DeltaNet + full attention, dense or MoE feed-forward paths; the 27B and 35B-A3B MoE splits serve request lanes with row batching and a shared-prefix cache (up to 16 lanes, picked at load or set with `--parallel N`), run Q8_0, Q6_K, Q5_K and (the 27B) Q4_K natively, take images on every lane with `--mmproj`, draft with the 27B's MTP head on the lanes with `--spec`, and return XML tool calls and reasoning in the OpenAI fields; the 35B-A3B split adds the agent-swarm scheduling of v0.2.6 (a prefill FIFO, per-lane checkpoints, a lane pipeline, short-first, a decode quota) |
| **Qwen3 MoE** · `qwen3moe` | Coder-30B-A3B, Tongyi-30B | `ie serve`; QK-normalized attention and routed MoE |
| **Qwen3-Next** · `qwen3next` | 80B-A3B | `ie serve`; DeltaNet + full attention and 512-expert MoE |
| **gpt-oss** · `gpt-oss` | 20b, 120b (MXFP4) | `ie serve`; attention sinks, sliding-window attention, Harmony chat and tool calls |
| **Gemma-4** · `gemma4` | 31B dense, 26B-A4B MoE | `ie serve`; per-layer head geometry, sandwich norms, softcap and sliding-window attention |
| **Qwen dense** · `qwen2`, `qwen3` | Qwen2/2.5/3, compatible Qwen distills | `ie serve`; shared dense transformer path with architecture-specific attention handling |
| **Llama-compatible dense** · `llama`, `phi3`, `granite` | Nanbeige4.3-33B, Llama-3.x, compatible Mistral, Phi and Granite GGUFs | `ie serve` on one card or two (`--gpus 2`, tensor parallel); shared dense path with the Q6_K projections on the c32 int-dot kernels, the reasoning split for a ChatML `<think>` template, and for K-quant files the prompt cache and prompt-lookup `--spec` (v0.2.34); compatibility depends on GGUF architecture and tensor layout |
| **GLM-5.2** · `glm-dsa` | GLM-5.2 | Experimental `ie-glm52-run`; standalone MLA + MoE forward path |
| **Laguna S 2.1** · `laguna` | Laguna-S-2.1 (118B-A8B MoE) | `ie serve` on one or two cards; sliding-window + full attention, GLM-style thinking and tool calls |
| **Inkling-Small** · `inkling` | Inkling-Small (276B-A12B MoE) | `ie serve` on one or two cards; shortconv + relative-bias attention |
| **Tencent Hy4-flash** · `hy_v4_flash` | Hy4-flash | `ie serve <directory>`: text, images (SigLIP2 tower), reasoning and tool calls, prompt cache; one request at a time; two cards; 8-bit expert pack made with `scripts/hy4flash_oracle/` (see v0.2.44) |
| **Tencent Hy4-preview** · `hyv4` | Hy4-preview | Experimental `ie-hyv4-run`; standalone generation/PPL, two-GPU stage split and STQ1/IQ1 quantization support; no general server qualification claimed |

Every model `ie serve` runs can also be one server of an `ie supervise` layout, on the cards the layout gives it
([layouts](docs/serve_config.md)).

**Weight import:** `ie import` converts supported AWQ, GPTQ and EXL3 safetensors
to native GGUF. Import format support does not add an unsupported architecture.

---

## Earlier updates


<details>
<summary><b>September 22 back to September 10, 2026</b> — MiMo-V2.6-Flash on release day, DeepSeek-V4.1-Flash vision and prompt-lookup speculation, chunked long prompts, the two-card memory root cause</summary>

**September 22, 2026 — MiMo-V2.6-Flash on release day.**

- **Attention kernels for MiMo's head sizes.** Its 9 full-attention layers use 192-wide keys and 128-wide values with
  per-head sinks, outside the engine's existing fast attention kernels. An XMX (joint_matrix) prefill kernel and a split-K decode kernel
  written for those sizes took a 32K prompt from 34.9 to 241 tok/s and 32K decode from 571–680 to 101–105 ms/token;
  with the router, sliding-window and chunking work after them, 32K prefill runs at 434–438 tok/s.
- **Serving defaults, each measured A-B-A.** A residency ranking from chat traffic (−16 % per decode token), a static
  expert tier sized from free VRAM (−11 %), FP8 dense weights kept FP8 on the card (−8 %, perplexity unchanged) and
  prompt-lookup speculation (−13 % on agent turns): 16.1 tok/s decode on held-out Dream prompts, 16.8 tok/s in a Dream
  agent loop. Wikitext-2 perplexity 3.4749 against llama.cpp's 3.4794 on the same checkpoint.
- **DFlash speculative decoding, from the checkpoint's own drafter.** MiMo ships a 5-layer block drafter that reads the
  model's hidden states and proposes 7 tokens at once; the model verifies them in one multi-row step. Drafts the
  drafter rates below 0.7 probability are not sent (an extra verify row costs ~27 ms). Held-out Dream prompts decode
  at **23.6 tok/s** (42.1–42.7 ms/token) against 16.2 plain and 18.1 with prompt lookup, the previous default; verbatim
  copies run as fast as lookup's. The drafter's drafts match a CPU fp32 reference on 1,736 of 1,736 tokens.
  [Measurements and limits](docs/mimo26/MIMO_V26_FLASH_2026-09-22.md).

**September 18, 2026 — DeepSeek-V4.1-Flash sees images, and agent loops decode 1.47× faster.**

- **Native vision from the checkpoint's own tower** (32-block ViT + aligner, 926 MB of weights already in the
  shards): images go in as OpenAI `image_url` parts, including a tool's screenshot. The tower's rows match DeepSeek's
  reference implementation at rel-L2 0.1–0.6 % (the model's own bf16 run is at 5 %), bit-identical run to run. The
  encoder borrows 1.5 GB of VRAM only while an image encodes (0.2 s for 640×480, 2.9 s at the 1,024-token budget),
  and a follow-up turn about the same image is served from the prompt cache without re-encoding it.
  [Tower](docs/deepseek41/94_PHASE55_VISION_TOWER_2026-09-18.md), [in the forward](docs/deepseek41/95_PHASE56_IMAGE_POSITIONS_IN_THE_FORWARD_2026-09-18.md),
  [serving and a 42-step agent soak](docs/deepseek41/96_PHASE57_IMAGES_IN_SERVE_AND_THE_AGENT_SOAK_2026-09-18.md).
- **Prompt-lookup speculation.** Agents spend much of their output copying text they have already seen (a todo list
  rewritten with one change, a file written back, a quoted string). When at least 12 context tokens match, the engine
  drafts the next 7 from that earlier occurrence and verifies all of them in one forward; prose is never drafted. The
  first A/B gave only 1.04×: an 8-row verify sent 17 GB of experts over PCIe, because the CPU expert path served
  one-row steps only. With that path extended to multi-row steps the verify drops 780 → 488 ms, and 42 recorded
  agent requests (18–34K context, replayed byte-identically, A-B-A) decode at **106 → 71.6 ms/token (9.4 → 14.0
  tok/s, 1.47×)**, outputs bit-identical to plain decoding with the CPU split off. On by default in `ie serve`
  (`IE_DS41_LOOKUP=0` turns it off). [Lookup speculation](docs/deepseek41/97_PHASE58_PROMPT_LOOKUP_SPECULATION_2026-09-18.md),
  [multi-row CPU expert path](docs/deepseek41/98_PHASE59_MULTI_ROW_CPU_EXPERT_LEG_2026-09-18.md).

**September 16–17, 2026 — DeepSeek-V4.1-Flash: faster long prompts, tool calls in the server, a prompt cache.**

- **Chunked prefill with the two cards as pipeline stages.** Card 1 works on chunk *k* while card 0 works on chunk
  *k+1*, so both PCIe links stream expert weights at once (a 2,048-token chunk moves ~180 GB of expert bytes).
  Bit-identical to the serial loop. With a gathered continuation attention (each row reads only its ~640 live keys)
  and candidate-block indexer scoring: **32K prompt 165 → 319 tok/s, 24K real text 183 → 344 tok/s, 223K real text
  104 → 319 tok/s** (36 → 12 minutes, needle at 50 % depth still retrieved). A split top-k defect that aborted every
  decode step past 131K keys was found and fixed on the way. [Pipeline](docs/deepseek41/83_PHASE43_PIPELINED_CHUNK_PREFILL_CRITERIA_2026-09-16.md),
  [gathered attention](docs/deepseek41/84_PHASE44_GATHERED_CONT_PREFILL_ATTENTION_CRITERIA_2026-09-16.md),
  [candidate skip + 223K](docs/deepseek41/85_PHASE45_INDEXER_SCORE_CANDIDATE_SKIP_CRITERIA_2026-09-16.md).
- **V4.1 behind the OpenAI server with native tool calls** (the DSML format, checked against the checkpoint's own
  encoder: 654 checks, shipped examples byte for byte), and prompts longer than one 2,048-token forward admitted.
- **Prefix cache.** Small ring checkpoints at every chunk boundary (the latent caches are append-only), other
  conversations kept in host memory, and a client's system prompt + tools written to disk once. A Dream-style chat
  with 90 tool schemas (17.7K tokens): time to first token **68.5 s → 1.1–2.3 s** on later turns, **2.4 s** on the
  first turn of a new server process. Every restore is bit-identical to recomputing (21/21 checks).
  [In memory](docs/deepseek41/86_PHASE46_PREFIX_CACHE_2026-09-16.md), [on disk](docs/deepseek41/87_PHASE47_DISK_PREFIX_CACHE_2026-09-16.md).
- **A served-process thread leak fixed.** Every NVMe expert fill spawned a thread whose OpenMP team was never
  reclaimed: 94K threads and ~0.5 GB per reply until decode starved. Persistent readers keep a server flat
  (~150 threads). [Details](docs/deepseek41/88_PHASE48_READER_THREAD_LEAK_AND_VRAM_2026-09-16.md).
- **Chat decode.** An expert-residency ranking profiled on chat decode (held-out prompts **7.26 → 10.81 tok/s**,
  A-B-A confirmed), engram rows faulted in parallel (host prep 9.4 → 2.7 ms/token), and an NVMe expert file rebuilt
  for that ranking (decode −6 % ms/token, prefill +6 %). A decode token is now expert bytes on PCIe, NVMe and
  E-core DRAM plus ~17 ms of attention. [Ranking](docs/deepseek41/89_PHASE49_CHAT_DECODE_RANKING_2026-09-16.md),
  [decode terms](docs/deepseek41/90_PHASE50_51_CHAT_DECODE_TERMS_2026-09-16.md), [expert file](docs/deepseek41/91_PHASE52_CHAT_EXPERT_FILE_2026-09-17.md).
- **New V4.1 defaults (September 17).** 10 GiB more pinned expert memory (still leaving at least 30 GiB free at load),
  the XMX W4A16 prefill expert route, and an FP8 LM head quantized at load into the checkpoint's own FP8 layout
  (perplexity unchanged: −0.0007 nats paired, 99.46 % top-1 agreement; +4 % decode, 0.66 GB of VRAM returned to
  the expert cache). 2K-token prompts **291 → 304 tok/s**. Each has an off switch (`IE_DS41_PIN_EXTRA_GIB=0`,
  `IE_DS41_PREFILL_XMX=0`, `IE_DS41_HEAD_FP8=0`). [Measurements and gates](docs/deepseek41/93_PHASE54_PIN_XMX_FP8_HEAD_DEFAULTS_2026-09-17.md).

**September 11, 2026 — two-card memory root cause, and the standard DeepSeek-V4-Flash GGUF.**

- **Every two-card run was mirroring its VRAM into host RAM.** On this stack a device allocation made in a
  SYCL context that contains both B70s (including the platform default context that `sycl::queue(device)`
  binds to whenever both cards are visible) is made resident on the peer card, and the kernel driver keeps a
  system-memory copy: 20 GiB of `malloc_device` cost 20 GiB of `MemAvailable`. The allocator, the DeepSeek
  runtime and the fleet's pipeline-split paths now use single-device contexts. GLM-5.3-Flash at 16K context
  pins every stage-1 expert layer for the first time: decode **9.9 → 14.5 tok/s**, prefill **66–106 → 156 tok/s**,
  identical text; the Qwen3.8-27B split takes **1 GiB** of host RAM at load instead of 29 at the same speed;
  DeepSeek two-card runs leave **0 GiB unattributed**. Tensor-parallel fleets keep their shared context on
  purpose (per-device contexts drop 27B tensor-parallel prefill 503 → 280 tok/s).
  [Root cause, mechanism and the runs](docs/glm53/DECODE_HOST_WAITS_2026-09-10.md).
- **ggml-org's DeepSeek-V4-Flash-0731 MXFP4 GGUF (the non-abliterated model) loads and runs at full speed.**
  Its 661 dense tensors are Q8_0; five F32-consumed roles now bind from Q8_0, and Q8_0 dense projections take
  the tuned Q8-SoA / oneDNN route instead of the packed per-element kernels: prefill **66 → 571 tok/s** at
  4,096 tokens, decode **18.9 → 26.1 tok/s** at 4K context, batch perplexity 3.948 on the first 512 wikitext-2
  test tokens. [Dtype map, change and measurements](docs/deepseek4/80_GGML_ORG_Q8_DENSE_BIND_2026-09-11.md).
- **Measured and closed:** GLM's expert CPU/GPU split ratio is flat within noise once every bank is pinned
  (pipelined MTP draft = 1.15× over serial); removing four DeepSeek per-layer host syncs was correct on every
  NLL dump but did not move decode, which is bound by expert-miss DMA at 4K (patch archived);
  DeepSeek expert prefetch is a dead end on the two-card runtime; Flash-Next's opt-in P2P context costs 60 GiB
  of host RAM for ≤ 2% decode. [Host-sync inventory and profile](docs/deepseek4/79_DECODE_HOST_SYNC_PLAN_2026-09-10.md),
  [prefetch verdict and the parked CPU/PCIe miss-split plan](docs/deepseek4/81_DECODE_PREFETCH_VERDICT_AND_CPU_SPLIT_PLAN_2026-09-11.md).

GLM-5.3-Flash now uses faster expert top-k selection, B70 KDA recurrence and
shape-specialized attention indexing. In-model kernel buckets improved by
**1.61×, 1.33× and 1.24×**, respectively, in the measured 24K profiling run.
Shared Q8 projections, FP16 XMX tiles, MLA tile reuse and convolution state
handling also received performance or correctness improvements.

These are kernel gains. Repeated full-model comparisons did **not** establish
a combined throughput improvement; slower runs also showed more expert staging
and host I/O. See [performance and validation](PERFORMANCE.md) for the measured
results, rejected experiments, test coverage and reproduction commands.

</details>

---

## Benchmarks

**Measured for v0.2.6** (September 29 – October 1, 2026, on the driver stack v0.2.0 shipped on; two cards; Q8_0
unless a row says otherwise; the 35B-A3B-class rows, and the Qwen3.8-27B's lanes and Q6_K / Q5_K rows, on community
fine-tunes of those models). The
agent replay, the lead-and-workers runs and the stop times are in [New in v0.2.6](#new-in-v026); v0.2.8's replay,
its per-piece prefill times and its stop time (October 2, 2026, the same stack) are in [New in v0.2.8](#new-in-v028).

| model | workload | v0.2.6 | before |
|---|---|---:|---:|
| Qwen3.6-35B-A3B class | one request, cold prompt of 2,038 / 8,065 / 16,369 / 32,161 tokens, wall time for the prompt plus one token; A-B-A on the MoE prefill kernels (October 1) | **1.41 / 5.96 / 16.44 / 48.38 s** | 2.20 / 9.04 / 22.72 / 60.86 s |
| Qwen3.6-35B-A3B class | the same with 16.3K / 32.1K tokens restored from the prompt cache and about 2K new | **3.51 / 6.16 s** | 4.30 / 6.94 s |
| Qwen3.6-35B-A3B class | one request, cold 55,923-token prompt; a follow-up with 1,164 new tokens at that depth (September 30, before the MoE prefill kernels) | 94.5 s; 6.38 s | 200.4 s; 11.70 s |
| Qwen3.6-35B-A3B class | one request, decode on a short prompt (October 1) | **85.7 tok/s** | 85.0 with the new GEMV kernels off |
| Qwen3.6-35B-A3B class | one request, decode after a 1K-token prompt (September 29) | 82.6 tok/s | 62.0 |
| Qwen3.6-35B-A3B class | one request, decode at a 32,979-token prompt (September 29–30) | **60.91 tok/s** | 36.25 |
| Qwen3.6-35B-A3B class | `ie serve --ctx 32768 --parallel 16`, short prompts, long replies, 1 / 4 / 8 / 16 at once; A-B-A on the MoE decode kernels (October 1) | **81.9–82.4 / 236.1 / 331.9 / 414.1 tok/s** together | 80.8–81.1 / 230.0–230.8 / 315.2–316.7 / 390.6–391.3 |
| Qwen3.8-27B | `ie serve --ctx 8192 --parallel 16`, short prompts, long replies, 1 / 4 / 8 / 16 at once; A-B-A on the Q8_0 GEMV kernels (October 1) | **17.2–17.3 / 64.5 / 111.3 / 153.5 tok/s** together | 17.1–17.2 / 61.5 / 92.3 / 113.7–113.8 |
| Qwen3.8-27B | one request, decode at a 32,979-token prompt (September 29–30) | **14.82 tok/s** | 12.69 |
| Qwen3.8-27B | one request, Q6_K / Q5_K_M (September 29) | **22.0 / 24.0 tok/s** | 5.2 / did not load |
| Qwen3.8-Flash | `ie serve --ctx 8192 --parallel 16`, 16 at once; A-B-A on the Q8_0 GEMV kernels (October 1) | **128.0 tok/s** together | 124.6–124.8 |

"Before" is the same build with the named kernels switched off, or the build before the change. The lanes rows are
tokens per second summed over the requests, per lane 25.9 (35B-A3B class), 9.59 (Qwen3.8-27B) and 8.00
(Qwen3.8-Flash) at 16. They use other lane sizes than the v0.2.0 table below (the 27B `--ctx 16384 --slot-ctx 4096`
there, Qwen3.8-Flash `--ctx 32768`), so compare within this table. The 35B-A3B row uses the v0.2.0 table's server
flags on a different community fine-tune; v0.2.0 measured 60.7–60.9 / 178.8 / 249.2 / 310.2 there. Perplexity on the
35B-A3B class is 2.3529 with the new int-dot kernels on or off (a 12,288-token prefill, then 511 scored tokens of
wikitext-2).

**Re-measured for v0.2.0 on the new driver stack** (compute-runtime 26.35), September 27, 2026, on a quiet machine
(no other heavy work, checked before each run), on the same commands and prompts as the dated rows they repeat:

| model | workload | v0.2.0, new driver stack | previous stack (date) |
|---|---|---:|---:|
| MiMo-V2.6-Flash | 10 held-out Dream prompts, 128 greedy tokens, DFlash drafter (the default) | decode **23.1–23.9** tok/s; prefill **438–483** at 4–6K | 23.6; 429–472 (September 22) |
| MiMo-V2.6-Flash | the same prompts, plain decoding | **16.7–16.9** tok/s | 16.2 (September 22) |
| DeepSeek-V4.1-Flash | `ie serve --ctx 32768 --parallel 2`, two tool-calling prompts (239–274 tokens each), A-B-A | **25.1–25.8** tok/s together, **×1.68–1.69** (one request 14.9–15.3) | 24.92, ×1.73 (September 26) |
| GLM-5.3-Flash | 16K-token prompt | prefill **156.4**, decode **14.0–14.4** tok/s | 156, 14.5 (September 10) |
| GLM-5.3-Flash | 2 lanes in `ie-glm-lanes-test`, served configuration, A-B-A | **21.35** tok/s together, **×1.68** (one request 12.64 / 12.76) | 22.26, ×1.676 (September 26) |
| Qwen3.8-Flash | pipelined prefill, 4×1024 tokens, once warm | **495–502** tok/s | 467–468 (August 28) |
| Qwen3.8-Flash | speculative decode, K=3, lossless: chat / code | **37.1–38.2** / **44.4–44.6** tok/s | 35.0 / 41.8 (August 28) |
| Qwen3.8-Flash | `ie serve --parallel 2`, A-B-A | **59.0–62.6** tok/s together, **×1.94–2.06** | — |

One to three runs per figure; each range spans the runs. The MiMo and V4.1 figures are on the v0.2.0 build, which stages
this driver's small device-to-host copies through pinned memory; without that change they measured 11–20 % lower on this
stack, with byte-identical output either way.
Qwen3.8-Flash's pipelined prefill warmed up over several runs after the model loaded: 206 tok/s on the first, 272–453 on
the next three, then 495–502.

**Request lanes, 1 to 16 requests at once** (release-candidate build, new driver stack), measured September 27–28, 2026
with the engine's lanes gate: `ie serve --ctx 32768 --parallel 16` (the 27B `--ctx 16384 --slot-ctx 4096`), served
defaults, greedy, short prompts, long replies, an A-B-A run per N with the last request arriving while the others
decode; tokens per second summed over the requests while all N decode. One run per figure. The 35B-A3B-class
row is on a community fine-tune of that model.

| model | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| Qwen3.6-35B-A3B class, row batching | 60.7–60.9 | — | **178.8** (×2.94) | **249.2** (×4.10) | **310.2** (×5.11) |
| Qwen3.8-Flash, row batching | 25.9–28.5 | — | **74.7** (×2.75) | **97.7** (×3.47) | **118.4** (×4.24) |
| Qwen3.8-Flash, `IE_Q4E_ROWS=0` | 26.2–28.5 | — | 60.9 | — | 67.1 |
| Qwen3.8-27B, lanes with row batching | 17.1 | 32.9 | **60.0** | **88.4** | **108.0** |
| Qwen3.8-27B, joint-step path (`IE_QWEN35_LANES=0`) | 17.1 | 31.9 | 49.3 | 60.0 | 63.4 |
| MiMo-V2.6-Flash, DFlash drafter on (the default) | 19.3–20.5 | — | 22.8 | — | 24.7 |
| DeepSeek-V4.1-Flash (long tutorial task) | 12.4–13.5 | — | 22.6 (×1.76) | — | 25.7 (×1.92) |

Each Qwen3.8-Flash run's first solo arm was the slowest (25.9 and 26.2 tok/s); the ×-figures are the gate's, against
the mean of the solo runs around each arm. The 27B lanes match or beat its joint-step path at every N.
Agents that share a system prompt with 16 tool schemas, four arriving at once, first token: 35B-A3B class (13.1K-token
prefix) 2.9–3.1 s with the shared-prefix cache against 60.5 s without; Qwen3.8-Flash (8.7K) 4.2–4.5 s against 65.6 s;
eight at once 5.6–6.2 s and 6.2–9.0 s.

Unless a block says otherwise, the rows below were measured on the previous Intel driver stack (compute-runtime 26.22);
the Qwen3.8-Flash, Qwen3.6-35B-A3B-class and Qwen3.8-27B blocks marked "new driver stack" and the request-lanes
block below on compute-runtime 26.35 ([New in v0.2.0](#new-in-v020)).

📊 **[Interactive charts →](https://red-weasel.github.io/machx-inference-engine/benchmarks.html)** · all measured on **Arc Pro B70** hardware; gpt-oss rows are clean-box head-to-head with identical GGUFs.


**gpt-oss-20b, head-to-head vs llama.cpp** — same GGUF, same GPU (1× Arc Pro B70), llama.cpp on its *fastest* config (FlashAttention on):

| context | **Mach X** prefill | llama.cpp | speedup | **Mach X** decode | llama.cpp | speedup |
|---|---|---|---|---|---|---|
| 512  | **1795** t/s | 927 | **1.94×** | **58.3** t/s | 50.3 | **1.16×** |
| 2K   | **4147** t/s | 927 | **4.47×** | **57.4** t/s | 49.9 | **1.15×** |
| 4K   | **3428** t/s | 896 | **3.83×** | **55.6** t/s | 49.4 | **1.13×** |

Wins both axes at every context length, and stays flat as context grows. Clean-box, reproducible (`ie-bench` vs `llama-bench`).

**gpt-oss-120b** (117B, MXFP4) — 2× B70, tensor-parallel:
| metric | Mach X | LM Studio (same 2 cards) |
|---|---|---|
| decode | **~31 tok/s** (peak 32) | ~12.4 tok/s |
| fit | full MXFP4, display-safe | — |

Coherent Harmony chat (math / poem / factual + multi-turn) and function-calling tool use. Batched-prefill PPL 15.20, bit-identical to T=1.

**Qwen3.6-35B-A3B "crown"** (all-Q8_0, ~36 GB) — 2× B70 vs llama.cpp SYCL layer-split:
| axis | Mach X | llama.cpp | speedup |
|---|---|---|---|
| prefill | **963** t/s | 763 | **1.26×** |
| decode | **63** t/s | 42 | **1.49×** |

PPL 6.36. Hybrid gated-DeltaNet + 128-expert MoE — one of the hardest architectures to run correctly, let alone fast.

**Tongyi-DeepResearch-30B** (qwen3moe) — 2× B70 tensor-parallel, long context (~17K):
| axis | layer-split | tensor-parallel | speedup |
|---|---|---|---|
| prefill | 124 t/s | **291** t/s | **2.35×** |
| decode | 21 t/s | **27.4** t/s | **1.30×** |

**Gemma-4** prefill (sliding-window attention) vs llama.cpp: **2.03× @4K**, **1.91× @8K**, **1.58× @16K**.

**Qwen3.6-27B** dense vs llama.cpp SYCL: prefill **1.21×** (349 vs 288 t/s).

**Speculative decode** (self-drafting MTP head, byte-identical to greedy on the certification prompts): Gemma-4 **1.46×**, Qwen3.6-27B **1.47×**.

**DeepSeek V4 Flash Vision-Exp Abliterated** (MXFP4 experts, F16/F32 remaining weights, 164.70 GB GGUF), two B70 cards with expert tensor parallelism. Measured September 10, 2026 after seven further kernel passes:

| prompt/context tokens | prefill tok/s | decode tok/s |
|---|---:|---:|
| 128 | **143.3** | **33.3** |
| 512 | **288.5** | — |
| 4,096 | **574.0** | **27.9** |
| 16,384 | **546.6** | — |

Three fresh unprofiled runs per variant in A/B/B/A/A/B order; single stream, synthetic prompts, 128 generated tokens, 2,048-token prefill chunks and eight decode warmup tokens. Loading is excluded. No speculative decoding or clean reboot. These are text-only measurements for the Vision-Exp derivative.

The 4K and 16K prefill medians changed by **+1.59%** and **+1.32%** against the previous seven-pass candidate. All **511 per-token likelihoods matched exactly**, with perplexity **5.4721**.

Decode medians changed by -0.41% at 128 context and -0.17% at 4K, with overlapping run ranges.

Five passes were retained: attention Q preparation fusion, MoE gather/scatter index reuse, RMS input reuse and in-place RoPE pair dispatch. RoPE also rejects dimensions that previously caused an out-of-bounds write. Q8 quantization grouping and Q8-to-half vector loads were slower and were rejected; both gained regression tests. All 20 affected CTest entries passed on each card. Coverage is still limited to two B70 cards and one compiler/driver combination.

[New run ranges, profiles, hashes and reproduction](bench/deepseek4/2026-09-09/SEVEN_MORE_PASSES.md). [Previous seven-pass results](bench/deepseek4/2026-09-09/SEVEN_PASSES.md).

<a id="deepseek-v41-flash"></a>**DeepSeek-V4.1-Flash** (safetensors: FP8 dense, MXFP4 experts, 475 GB), two B70 cards with 256 GB of
system RAM (≈197 GB pinned expert arena, at least 30 GiB left free), measured September 16–17, 2026, single runs:

| workload | prefill tok/s | decode tok/s |
|---|---:|---:|
| 2,048-token prompt, one forward | **304** | — |
| 32,768 tokens, synthetic repeated text, 2,048-token chunks | **319** | **14.9** (64 tokens) |
| 24,193 tokens, held-out real document | **344** | 10.4 (120 tokens) |
| 223,237 tokens, held-out real document, needle at 50 % retrieved | **319** (700 s) | 4.7 (300 tokens) |
| Dream-style chat: 17.7K-token system prompt + 90 tool schemas, `ie serve`, 6 held-out prompts | first turn **281**; follow-ups served from the prefix cache (1.1–2.3 s to first token) | **12.8** (range 10.5–15.5) |
| agent loop: 42 recorded tool-calling requests with screenshots, 18–34K context, `ie serve` (September 18) | follow-ups from the prefix cache | **14.0** with prompt-lookup speculation (9.4 without) |
| image input: 640×480 / 1920×1080 screenshot (206 / 968 image tokens) | vision encode **0.2 s / 2.9 s** | — |

Perplexity 1.887 on 16,384 wikitext-2 test tokens (exact path). Decode at long context is bound by expert
residency (VRAM and host RAM against the checkpoint), not kernels. Design and measurement notes:
[docs/deepseek41](docs/deepseek41).

**DeepSeek-V4.1-Flash served with `ie serve --parallel N`** (same machine and checkpoint), measured September 26, 2026 on
a server started with `--ctx 32768 --parallel 2` (lanes of 32,768 positions) in the served configuration, prompt lookup
on, greedy, thinking off; the server's own count of tokens while exactly one or two requests decode:

| prompts | one request alone, before / after | 2 together | ratio |
|---|---:|---:|---:|
| two prompts with nothing to copy, 320 tokens each | 14.81 / 13.99 tok/s | **24.92** tok/s, 12.46 each | **×1.73** |
| one of the two a copy task (prompt lookup drafts), 256 tokens | 14.04 / 14.23 tok/s | 24.27 tok/s (6.5 s window) | ×1.72 |

Three requests decode no faster than two: 118.7 ms per lane step with three decoding, about 25 tok/s (one run). A
one-row step takes a median 67.8 ms with one request decoding and 76.8 ms per request with two. A request with images
prefills in its own turn while the others wait (6.5 s in the measured case). [Method, checks and limits](docs/deepseek41/P4_B6B_SERVE.md).

**DeepSeek-V4.1-Flash lanes in the `ie-ds41-lanes-test` tool** (same machine and checkpoint; other prompts and settings
than the served run above), measured September 26, 2026 in the configuration `ie serve` uses (CPU expert path, FP8 LM
head, chat ranking, NVMe expert file), context 16,384, 4 prompts over 2 lanes, 192 tokens each, A-B-A:

| arm | 2 lanes together | one request alone, before / after (same prompts) | ratio | whole run incl. prefill |
|---|---:|---:|---:|---:|
| plain decoding | **16.32** tok/s | 11.17 / 10.63 tok/s | **×1.50** | **×1.58** (43.3 s vs 66.1 / 70.3 s) |
| prompt lookup on, copy-heavy prompts | **18.09** tok/s | 12.81 / 13.62 tok/s | **×1.37** | ×1.25 (53.0 s vs 69.3 / 62.7 s) |

Over three runs, plain decoding measured ×1.33–1.58, depending on how the window is counted; with lookup on, the arms
generate different text and so draft differently, which makes those ratios less exact.
With the CPU expert path off, every lane's logits and tokens match its solo run, lookup verify steps included.
During plain decoding each card is about 51–58 % busy with one request and 84–92 % with two lanes.
One extra lane at 16K context costs 125.0 MiB of VRAM on card 0 and 45.0 MiB on card 1, out of the static expert tier.

<a id="mimo-v26-flash"></a>**MiMo-V2.6-Flash** (safetensors: FP8 dense, MXFP4 experts, 178 GB), two B70 cards with 256 GB of system
RAM (115 GB pinned expert tier; 75 / 70 experts per layer in VRAM), measured September 22, 2026, single runs:

| workload | prefill tok/s | decode tok/s |
|---|---:|---:|
| 10 held-out Dream prompts (7 of 4.1–6.0K tokens), 128 greedy tokens each, with the bundled DFlash drafter (the default) | **429–472** | **23.6** (42.1–42.7 ms/token) |
| the same prompts: plain decoding / prompt lookup (the previous default) | — | 16.2 / 18.1 |
| 3 copy-heavy prompts (repeat a passage, re-emit a file or JSON with a rename), 512 tokens, DFlash | — | **24.3** |
| 32K-token haystack, needles at 10 / 50 / 90 % retrieved 3/3 | **434–438** | — |
| ~120K-token haystack, needle retrieved (ctx 131,072) | **322–324** | 12.3–13.6 |
| Dream agent loop through `ie serve` (write code and tests, run, fix; follow-ups from the live caches), before the drafter | — | **16.8** (14.7–18.9) |

Wikitext-2 perplexity **3.4749** (8 × 2,048 tokens) against 3.4794 ± 0.077 for upstream llama.cpp on a BF16 conversion
of the same checkpoint, and 3.7557 against 3.7526 at 8,192 tokens. These rows were measured text-only, one request at
a time; vision and request lanes came later. [Measurements, method and limits](docs/mimo26/MIMO_V26_FLASH_2026-09-22.md).

**MiMo-V2.6-Flash, several requests at once** (request lanes; same machine and checkpoint), measured September 26, 2026,
A-B-A with plain decoding and the CPU expert path on, 128 tokens per request on held-out Dream prompts:

| lanes | solo, before / after | lanes together | ratio |
|---:|---:|---:|---:|
| 2, one lane per card (card pipeline) | 16.79 / 16.49 tok/s | **28.17** tok/s | **×1.69** |
| 2, the same on the row-group build | 16.85 / 16.99 tok/s | **28.07** tok/s | **×1.66** |
| 4, two lanes per step (row groups), defaults | 16.10 / 15.08 tok/s | **28.85** tok/s | **×1.85** |
| 4, independent re-run on the same binary | — | **29.98** tok/s | **×1.90** |

With the CPU expert path off (a slower but run-to-run exact setting), 2 lanes reach ×1.68 and 4 lanes ×1.84, and every
lane's tokens match its solo run.
[Lanes](docs/mimo26/P4_B1_LANES.md), [card pipeline](docs/mimo26/P4_B2_PIPELINE.md), [row groups](docs/mimo26/P4_B3_ROWS.md).

**MiMo-V2.6-Flash served with `ie serve --parallel N`** (same machine and checkpoint), measured September 26, 2026 on a
server started with `--ctx 32768 --parallel 4 --slot-ctx 16384`, CPU expert path on, greedy, thinking off, 256 tokens per
request, on four held-out Dream transcripts (5.4–6.0K tokens) each first read into its own lane; the server's own count
of tokens while all N requests decode, against the same prompts' drafted rate alone:

| requests at once | one drafted request alone (same prompts) | together, lanes drafting (the default) | ratio |
|---|---:|---:|---:|
| 2 | 22.76 tok/s | **28.38** tok/s, 14.2 each | **×1.25** |
| 4 | 22.46 tok/s | **28.46** tok/s, 7.1 each | **×1.27** |

With drafting off while several requests decode (`IE_MIMO26_DRAFT_BUDGET=0`), a separate run on the same prompts gave
23.41 and 25.18 tok/s together.
Each configuration ran once on a busy machine, so compare within a run. The drafts are highly accepted on these
transcripts (92–99 % of the offered drafts kept); text that drafts less well was not measured with the budget.
A 1.6K-token prompt arriving while three requests decode got its first token in 4.4 s (measured before the draft
budget).
[Method, checks and limits](docs/mimo26/P4_B5_DRAFT_BUDGET.md); [serving before the draft budget](docs/mimo26/P4_B4_SERVE.md).

**GLM-5.3-Flash, two requests at once** (request lanes in the `ie-glm-lanes-test` tool, off by default; `ie serve` runs
GLM one request at a time), measured September 26, 2026 on held-out agent prompts re-rendered in GLM's chat template,
A-B-A in one process:

| configuration | one request | 2 lanes together | ratio |
|---|---:|---:|---:|
| CPU expert path on (as served), ~2K-token prompts, 128 tokens | 13.28 / 13.27 tok/s | **22.26** tok/s | **×1.676** |
| CPU expert path off, 4 prompts, 48 tokens | 9.54 tok/s | 18.16 tok/s | ×1.90 |

Each card goes from 58–60 % busy with one request to 99.5 % with two lanes (CPU expert path on).
With the CPU expert path off, each lane's logits and tokens are byte-identical to its solo run, over 2 mid-run
re-admissions; that run's steady window is short (4.7 s), so its ×1.90 is indicative.
One extra lane at 32K context takes 244.5 MiB on card 0 and 270.3 MiB on card 1 out of the expert cache.
[Measurements and limits](docs/glm53/P4_B7_LANES.md).

**Qwen3.8-Flash served with `ie serve --parallel N`** (UD-Q4_K_XL),
new driver stack, measured September 27, 2026 on `--ctx 32768 --parallel 2`, greedy,
512-token cap, 36–40-token prompts, A-B-A with the client's decode rate:

| run | one request alone, before / after | 2 together | ratio |
|---|---:|---:|---:|
| 1 | 29.00 / 31.89 tok/s | **59.00** tok/s | **×1.94** |
| 2 | 28.96 / 31.90 tok/s | **62.63** tok/s | **×2.06** |

Over 16 more requests in 8 waves of 2, host memory grew 1 MiB and VRAM and threads stayed flat. An extra lane at 32K
takes 0.554 + 0.553 GiB out of the expert cache.

**Qwen3.6-35B-A3B-class split served with `ie serve --parallel N`** (`qwen35moe`, Q8_0, measured on a fine-tune of
Qwen3.6-35B-A3B), new driver stack, measured September 26, 2026 on `--ctx 32768`, greedy, 512-token cap, A-B-A:

| lanes | one request alone, before / after | together | ratio |
|---:|---:|---:|---:|
| 2 | 61.25 / 61.10 tok/s | **117.09** tok/s | **×1.91** |
| 3 | 60.85 / 61.14 tok/s | **117.24** tok/s | ×1.92 |

One run each, over short windows (3.5–5.5 s): the two cards are saturated at two lanes. An 8,792-token prompt prefills in
about 12.3 s alone (~715 tok/s); two arriving together each got their first token in 23.6 s.


**DeepSeek-V4-Flash-0731** (ggml-org MXFP4 GGUF: MXFP4 experts, Q8_0 dense, 155 GB, the non-abliterated model), two B70 cards with expert tensor parallelism, measured September 11, 2026 on the same lines as above:

| prompt/context tokens | prefill tok/s | decode tok/s |
|---|---:|---:|
| 128 | **141.6** | **32.7** |
| 512 | **319.5** | — |
| 4,096 | **571.1** | **26.1** |
| 14,612 (serve, 64 greedy tokens) | **463** | **25.3** (30.5 warm cache) |

Before the September 11 loader and dense-route changes the same file measured 73.9 / 92.9 / 66.4 tok/s prefill and 21.8 / 18.9 tok/s decode. Batch perplexity **3.9170** on the packed route and **3.9476** on the shipped route over the first 512 wikitext-2 test tokens (stream-mode 3.9514), run-to-run byte-identical; the 64-token greedy continuation is identical between routes. No external reference for this exact file exists on the test box, so these are consistency figures, not an oracle comparison. [Details](docs/deepseek4/80_GGML_ORG_Q8_DENSE_BIND_2026-09-11.md).

Earlier measurements remain available: [September 3 binary benchmark](bench/deepseek4/2026-09-09/REPORT.md),
[eight-token expert optimization](bench/deepseek4/2026-09-09/OPTIMIZATION.md), and
[indexer optimization](bench/deepseek4/2026-09-09/INDEXER_OPTIMIZATION.md).

**Qwen/GLM kernel update, September 10:** in-place Qwen RoPE measures **2.25–3.04×** at the tested larger prefill shapes; GLM KDA gate **1.09–1.25×** at selected small chunks; half-rounded convolution-to-float fusion **1.04–1.38×** at T128–1024/C8192. Empty convolution calls now preserve dependencies. All eight affected regression tests pass on both B70s.

Paired Qwen 27B continuations, Flash-Next's 75MiB layer-output capture and all 490 GLM likelihood values match exactly. These are shape-specific kernel gains; whole-model timings remain mixed. [Changes, rejected RMS variants, model checks, existing GLM repeat-request variation and reproduction](bench/qwen-glm/2026-09-10/REPORT.md).

**Seven additional kernel passes, September 10:** retained bounded improvements to DeltaNet L2 normalization, fused QKV preparation, float/half gate preparation, QKV conversion, Q/gate splitting, head repetition and GLM KDA normalization. Final production-linked measurements range from **1.08× to 6.93×** across the retained shapes. All **11 affected regression tests pass on both B70s**, including exhaustive half-value checks on the vector conversion path. Paired Qwen/GLM outputs remain exact. Warm model gains are modest; cold GLM throughput declined, and a Qwen first-request delay did not recur on repeat. [Dispatch limits, timing distributions, rejected variants and model validation](bench/qwen-glm/2026-09-10/SEVEN_MORE_PASSES.md).

**Qwen3.8-27B** (Q8_0) — 2× B70, recorded August 15–26, 2026:
| workload | figure |
|---|---|
| short-context decode, layer-split + speculative | **22.0 tok/s** |
| short-context decode, tensor-parallel + speculative | **24.5 tok/s** |
| decode at 18.7K prompt depth, layer-split | **12.9–13.0 tok/s** (plain / speculative) |
| pipelined prefill, 2K / 4K / 9K prompts | **945 / 851 / 731 tok/s** |

The decode rows use the August 26 serving matrix; the prefill rows come from
the August 15 campaign with different prompts. Layer-split retains prompt caching.
See the [dated measurements and source excerpts](bench/deepseek4/2026-09-09/REPORT.md#archived-qwen-measurements).

**Qwen3.8-27B on the new driver stack** (Q8_0, 2× B70 layer split), measured September 26, 2026:

| workload | figure |
|---|---|
| `ie serve`, one request, plain greedy decode | **17.0–17.2 tok/s** (short prompts) |
| `ie serve`, prefill of a 3,382-token prompt | **820 tok/s** |
| `ie serve --spec --spec-k 3`, one request | **24.5 / 27.8 tok/s** decode (two prompts); prefill **924 tok/s** at 3.4K |
| `ie serve --parallel 2`, two requests at once | **32.28 tok/s** together against 17.32 alone (**×1.86**) |
| perplexity, built-in corpus, streaming | **5.3419** |

The September 10 binary gives byte-identical text on the old and new stacks. `--spec` passes its 5-prompt byte-identity
certification twice on the new stack, but on one of two longer served prompts it picked a different near-tie token
than plain greedy decoding, so it is not guaranteed byte-identical on every prompt. One run per arm, short prompts.

**Qwen3.8-Flash-Next** (UD-Q4_K_XL, 104 GB, host-resident experts) — 2× B70, recorded August 28, 2026:
| axis | figure |
|---|---|
| speculative decode, K=3 | **35.0 tok/s chat; 41.8 tok/s code** (lossless-greedy) |
| warm pipelined prefill, 4×1024 tokens | **467–468 tok/s** |
| warm serving prefill | **~290 tok/s** |
| decode during sampled agent runs | **~17–22 tok/s** |

These are archived campaign results, not a fresh run of the current build.
Standalone benchmarks and sampled agent workloads use different settings;
the agent runs did not complete their task. See the
[benchmark close-out and agent-run observations](bench/deepseek4/2026-09-09/REPORT.md#archived-qwen-measurements).

Vision demo: a 1236×1343 terminal screenshot is read at 990 vision tokens with OCR-level detail ("VS Code terminal… session capture… segmentation fault…"), ~15 tok/s decode with the image in context.

> Methodology varies by row: the dated DeepSeek, MiMo and Qwen campaigns describe their workloads and limits above. Historical `ie-bench --prefill P --decode N` rows mirror `llama-bench -pP -nN`. Some non-gpt-oss figures predate the latest clean-box sweep; the gpt-oss head-to-heads are ledger-verified.

---

## Built & tested on

**2× Intel Arc Pro B70** — Battlemage (BMG-G31), 32 GB GDDR6 each (**64 GB total**), **608 GB/s** bandwidth, ~183 FP16 TFLOPS via XMX. oneAPI 2026.x / SYCL. All single- and multi-GPU benchmarks above are on this hardware.
Released on Intel compute-runtime 26.35.39758.10, IGC 2.41.5 and GuC firmware 70.65.0 with the kernel's `xe` driver.

---

## Quick start

**Docker** — pull the prebuilt image (or build it yourself), then serve any GGUF on your Arc GPU:
```bash
docker pull ghcr.io/red-weasel/ie-engine:latest && docker tag ghcr.io/red-weasel/ie-engine:latest ie-engine
# ── or build from source (~15 min):   docker build -t ie-engine .
./scripts/ie-docker pull llama8b                     # or any Hugging Face GGUF
./scripts/ie-docker serve /models/…/model.gguf --gpus 1
# → OpenAI-compatible server on :11435 (point any OpenAI client at it)
```
Full 5-minute path in **[QUICKSTART.md](QUICKSTART.md)**.
The prebuilt image dates from July 2026: it does not contain DeepSeek-V4.1, MiMo-V2.6, `ie supervise` or the other
v0.2.0 and v0.2.6 features above. For those, build from source (below).

**From source** (needs oneAPI 2026.x + an Intel Arc GPU):
```bash
source scripts/env.sh
cmake -S . -B build -G Ninja && cmake --build build -j
./build/src/ie pull llama8b
./build/src/ie serve <model.gguf> --gpus 1
./build/src/ie serve --help          # every flag, its default, and the environment variables that matter
```

Multi-GPU: add `--gpus 2` (VRAM-aware; tensor-parallel + layer-split). Runs models bigger than one card — e.g. Qwen2.5-72B or gpt-oss-120b across 2× B70.

**A lead and its sub-agents on one server** (new in v0.2.6; 2× B70, a Q8_0 GGUF of the Qwen3.6-35B-A3B class):
```bash
./build/src/ie serve <35B-A3B-Q8_0.gguf> --gpus 2 --ctx 262144 --thinking on   # no --parallel: the load picks the lanes
curl -s localhost:11435/props        # "total_slots": the lanes it picked; "slot_ctx": the positions of each lane after the first
curl -s -X POST localhost:11435/admin/shutdown   # an orderly stop: the log ends with "[ie] stopped in X.X s"
```
On the test machine this load picks 16 lanes: lane 0 holds `--ctx` and lanes 1–15 hold 32,768 positions each
(`--slot-ctx` changes that). `--parallel N` sets the count by hand, and `--parallel 1` is the one-request server.
The first request after an upgrade compiles the new kernels once (4.87 s to the first token when measured on this
model); they are cached on disk.

**Several models on one endpoint** (new in v0.2.0): list the cards, write a layout, start the supervisor.
```bash
./build/src/ie cards                                 # the GPUs --cards can choose, without loading anything
./build/src/ie supervise --config two-models.json    # one endpoint; each request goes to the server its "model" names
curl -s localhost:11470/v1/models                    # every server, loading or ready
curl -s -X POST localhost:11470/admin/shutdown       # asks every child to stop; nothing is killed
```
```json
{
  "version": 1,
  "default": "chat",
  "port": 11470,
  "servers": [
    {"name": "chat",  "model": "~/models/model-a.gguf", "cards": [0], "port": 11471, "ctx": 16384},
    {"name": "coder", "model": "~/models/model-b.gguf", "cards": [1], "port": 11472, "ctx": 16384,
     "restart": "on-failure"}
  ]
}
```
A layout with one server works with `ie serve --config <layout.json>` too, and `--cards 1` pins any single server to
card 1. [Layouts, routing, card locks and limits](docs/serve_config.md).

**MiMo-V2.6-Flash server** (2× B70, ~256 GB system RAM, the checkpoint directory):
```bash
./build/src/ie serve /path/to/MiMo-V2.6-Flash-RL --ctx 131072 --vram-reserve-gib 1.5
./build/src/ie serve /path/to/MiMo-V2.6-Flash-RL --ctx 32768 --parallel 4 --slot-ctx 16384   # four requests at once
```
The checkpoint's DFlash drafter is on by default (`IE_MIMO26_DFLASH=0` turns it off); images are accepted when `/props`
reports vision ready.
With `--parallel N` (up to 16), lane 0 keeps `--ctx` and every other lane gets `--slot-ctx` positions (default 32,768),
taken from the static expert tier; a load whose lanes do not fit is refused with the numbers. The second line is the
configuration the served measurements used. Images are served at `--parallel 1` only.
Since v0.2.6 a load without `--parallel` takes 4 lanes of 16,384 positions (measured at `--ctx 32768`); add
`--parallel 1` to the first line for image input and for the one-lane server its 120K-context figures were measured
on.


**DeepSeek-V4.1-Flash server** (2× B70, ~256 GB system RAM, the checkpoint directory):
```bash
./build/src/ie serve /path/to/DeepSeek-V4.1-Flash --ctx 75000
```
The directory needs `engram_tables.json` + `engram_token_map.i32` beside the weights (generate once with
`tools/ds41_reference/engram_tables.py`, which calls the checkpoint's own `inference/engram.py`). Optional beside
it: an expert ranking (`ie_ranking_decode_chat.txt` — the chat ranking is in
[results/ds41-chat-ranking-2026-09-16](results/ds41-chat-ranking-2026-09-16)) and an NVMe expert file written by
`ie-ds41-expert-file`. Prefix entries are cached under `~/.cache/machx-ie` (`IE_DS41_PROMPT_CACHE_DIR=0` turns
that off); `IE_DS41_PROFILE_OUT=<file>` profiles your own traffic into a ranking.
`--parallel N` serves several requests at once ([request lanes](#several-requests-at-once-request-lanes)); the lanes were
measured with `--ctx 32768`, and with more than one lane the load refuses `IE_DS41_PROFILE_OUT`.
Since v0.2.6 a load without `--parallel` takes 4 lanes of 16,384 positions (measured at `--ctx 32768`, not at the
75,000-token context above), or 1 lane when `IE_DS41_PROFILE_OUT` is set; add `--parallel 1` for the one-lane server
the figures above were measured on.

**Use it from an agent desktop:** [Dream Agent Harness](https://github.com/Red-Weasel/Dream-Agent-Harness) launches
and manages `ie serve` (model picker, GPUs, context, tuning) and talks to it over the OpenAI API, including tool calls.
Dream finds a checkout at `~/machx-inference-engine` on its own; set `DREAM_MACHX_DIR=/path/to/machx-inference-engine` for
any other location. New in v0.2.0: `DREAM_MACHX_LAYOUT=<layout.json> dream local` starts `ie supervise` with a layout,
and Dream's settings can send sub-agents, the verifier or the filer to another server of that layout. With its
`engine.parallel` setting, Dream starts MiMo-V2.6-Flash or DeepSeek-V4.1-Flash with `--parallel N` and runs the
sub-agents of one reply side by side on the lanes. Since v0.2.6 the engine can pick the lane count itself, and `/props`
reports each lane's size (`slot_ctx`) so a harness can size a sub-agent's context to its lane.

**GLM-5.3-Flash server and Dream controls**:
```bash
./build/src/ie capabilities <model-00001-of-00006.gguf>
./scripts/ie-run-guarded --mem 220G ./build/src/ie serve \
  <model-00001-of-00006.gguf> --gpus 2 --ctx 200000 --threads 8
```
The server streams expert weights from host RAM and budgets resident weights,
context workspaces and expert caches per physical GPU. Dream now offers
**Model → GPUs → Context → Model tuning**, with validated sampling, stop,
threading and overflow controls. See [server controls](SERVER_CONTROLS.md) for
supported options, the observed GLM qualification and remaining limits.

**GLM-5.3-Flash standalone runner** (two B70 cards, host-resident expert banks):
```bash
./scripts/ie-run-guarded --mem 220G ./build/tools/ie-glm5next-run \
  <model-00001-of-00006.gguf> --gpus 2 --ctx 32768 \
  --prompt "Your prompt" --ngen 128
```
Prefill uses chunks of 1024 tokens and overlaps the two stages automatically,
including long `--prompt` input. Generation of 64 or more tokens automatically
uses MTP pipedraft when the model has an MTP head. Short generation, PPL scoring,
prefill benchmarks, plain-decode profiling/logit dumps and expert-parallel experiments do
not automatically load the draft head. Use `--no-pipeline --no-pipedraft` for
serial comparisons, or `--pipedraft` to request drafting explicitly. Drafting
uses extra model memory; its benefit depends on draft acceptance. These options
apply to the standalone runner, not the server.
Exact continuation comparisons use `IE_G5_CPU_MISS=0`; normal q* CPU/GPU expert
routing can produce different continuations between the two schedules.
Warm prefill batches that exceed the expert cache use waves of at most 16
experts, leaving room to retain weights needed later in the chunk. Cold
batches, batches that fit, and decode keep their existing wave width. This
adds no GPU workspace; `IE_G5_PP_WAVE=0` restores the previous half-cache
wave schedule for comparisons.
For prefill kernel timings, set `IE_QUEUE_PROFILING=1` and use
`--ppl <corpus> --ppbench <chunks>`; the runner reports instrumented kernel
time by bucket and device. Device windows cover the whole profile, including
gaps between that device's chunks.

Shared Q8 projections use shape-aware decode workgroups and combine aligned
prefill batches of at least 128 tokens into one grid. Small FP16 XMX GEMMs
use bounded 64-row tiles; larger or unsupported shapes retain the original
128-row path. These dispatches also apply to other models using the same
operators. GLM MLA projections load ahead without changing their accumulation
order, and sparse attention reuses latent tiles across heads. See
[performance and validation](PERFORMANCE.md) for the measured results and limits.

---

## Under the hood

- **Quantized GEMV** — W4A8/W6A8/W8A8 int-dot kernels (dp4a) over SoA-repacked weights: read each weight once, decode in-register. Q4_K, Q6_K, Q8_0, Q5_K, MXFP4. Since v0.2.6 the Q8_0 GEMVs and the Q8_0 MoE kernels use the compiler's native integer dot (4 instructions per dot instead of 28 in the one-token GEMV), bit-identical to the kernels they replace.
- **FlashAttention** — register-tiled SIMD inner loop (no XMX for attention, following the fastest llama-SYCL path), plus split-K decode, sliding-window, and attention-sink variants.
- **MoE** — expert-batched weight-stationary prefill + fused gate/up/down; oneDNN XMX GEMM for the large-M regime.
- **Multi-GPU** — head-sharded attention + expert-sharded MoE (tensor-parallel) with host-bounced all-reduce; layer-split for pure capacity (bit-identical to single-GPU).
- **Speculative decode** — self-drafting NextN/MTP head with batched int-dot verify, byte-identical to greedy on each model's certification prompts (not guaranteed on every prompt: see the Qwen3.8-27B note in [Benchmarks](#benchmarks)); the checkpoint's own DFlash block drafter on MiMo-V2.6; prompt-lookup drafts for agent copies.
- **Request lanes** — per-request caches carved from the static expert tier (or free VRAM); the two cards run different lanes' steps at once, and on MiMo-V2.6 lanes' rows share one forward where every shared operation is bit-identical row by row. Qwen3.8-Flash, the 35B-A3B class and the Qwen3.8-27B share one lanes module for admission, lane choice, the card pipe, cancel and shutdown; on those three the decoding lanes' one-token steps run as one grouped card step that reads the weights once (row batching, byte-identical per lane), and a shared system prompt is snapshotted once and restored into any lane. On the 35B-A3B class the lanes are scheduled for agent swarms: new prompts go through the cards one at a time so a shared prefix is read once, a lane keeps a checkpoint of its conversation, a prefilling lane's next piece enters card 0 while card 1 runs the piece before, short prompts go ahead of long ones, and a long prompt's pieces wait for the decoding lanes' steps.
- **Supervisor** — `ie supervise` routes by model name over per-card `ie serve` children, with per-card locks, byte-exact stream passthrough and an orderly shutdown that never kills a child.
- **Vision** — the model's own 449M SigLIP-style ViT ported natively: XMX GEMMs + custom LN / h-w rope / bidirectional packed-attention kernels, numpy-oracle-gated to 2e-6; embeddings splice into the LLM with true 3-stream interleaved M-RoPE (bit-identical to text rope when no image is present).
- **P2P pipeline** — 2-GPU layer-split with device-to-device wide-state push and double-banked chunk pipelining; every transport certified bit-identical.

Per-model design and measurement notes are in **[docs/](docs)**.

---

## License

**Apache License 2.0** — see [LICENSE](LICENSE). Copyright © 2026 Red-Weasel.

Free to use, modify, and ship (including commercially). Apache-2.0's patent grant + retaliation clause protects you and downstream users.

## Requests

Requests and suggestions are welcome — [open an issue](https://github.com/Red-Weasel/machx-inference-engine/issues).
