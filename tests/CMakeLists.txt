add_executable(mtp_alloc_test unit/mtp_alloc_test.cpp)
add_test(NAME mtp_alloc_test COMMAND mtp_alloc_test)

add_executable(dequant_test unit/dequant_test.cpp)
target_link_libraries(dequant_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME dequant_test COMMAND dequant_test)

add_executable(exl3_decode_test unit/exl3_decode_test.cpp)
target_link_libraries(exl3_decode_test PRIVATE ie_core ie_sycl_flags)
target_compile_definitions(exl3_decode_test PRIVATE
  EXL3_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data/exl3")
add_test(NAME exl3_decode_test COMMAND exl3_decode_test WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(dequant_bt_test unit/dequant_bt_test.cpp)
target_link_libraries(dequant_bt_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME dequant_bt_test COMMAND dequant_bt_test)

add_executable(gemv_iq_raw_test unit/gemv_iq_raw_test.cpp)
target_link_libraries(gemv_iq_raw_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME gemv_iq_raw_test COMMAND gemv_iq_raw_test)

add_executable(elementwise_test unit/elementwise_test.cpp)
target_link_libraries(elementwise_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME elementwise_test COMMAND elementwise_test)

add_executable(gemv_q4k_test unit/gemv_q4k_test.cpp)
target_link_libraries(gemv_q4k_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME gemv_q4k_test COMMAND gemv_q4k_test)

add_executable(gemv_q4_dual_dispatch_test unit/gemv_q4_dual_dispatch_test.cpp)
target_link_libraries(gemv_q4_dual_dispatch_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME gemv_q4_dual_dispatch_test COMMAND gemv_q4_dual_dispatch_test)
set_tests_properties(gemv_q4_dual_dispatch_test PROPERTIES SKIP_RETURN_CODE 77)

add_executable(gemv_q5_dispatch_test unit/gemv_q5_dispatch_test.cpp)
target_link_libraries(gemv_q5_dispatch_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME gemv_q5_dispatch_test COMMAND gemv_q5_dispatch_test)
set_tests_properties(gemv_q5_dispatch_test PROPERTIES SKIP_RETURN_CODE 77)

# Batched Q4/Q5, including out-of-order event dependencies.
add_executable(gemv_qk_rows_test unit/gemv_qk_rows_test.cpp)
target_link_libraries(gemv_qk_rows_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME gemv_qk_rows_test COMMAND gemv_qk_rows_test)

add_executable(conv1d_state_test unit/conv1d_state_test.cpp)
target_link_libraries(conv1d_state_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME conv1d_state_test COMMAND conv1d_state_test)

# Host Q4_K/Q5_K GEMV vs ie::ref dequant (no GPU). GLM-5.3-Flash CPU-miss path.
add_executable(cpu_moe_gemv_test unit/cpu_moe_gemv_test.cpp)
target_link_libraries(cpu_moe_gemv_test PRIVATE ie_core)
add_test(NAME cpu_moe_gemv_test COMMAND cpu_moe_gemv_test)

# The V4.1 CPU expert leg's default cores: this box keeps 8-19, a homogeneous CPU gets its physical cores (no GPU).
add_executable(ds41_cpu_cores_test unit/ds41_cpu_cores_test.cpp)
target_link_libraries(ds41_cpu_cores_test PRIVATE ie_core)
add_test(NAME ds41_cpu_cores_test COMMAND ds41_cpu_cores_test)
add_executable(ds41_tp_slice_test unit/ds41_tp_slice_test.cpp)
target_link_libraries(ds41_tp_slice_test PRIVATE ie_core)
add_test(NAME ds41_tp_slice_test COMMAND ds41_tp_slice_test)
add_executable(ds41_attn_xmx_ht16_test unit/ds41_attn_xmx_ht16_test.cpp)
target_link_libraries(ds41_attn_xmx_ht16_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME ds41_attn_xmx_ht16_test COMMAND ds41_attn_xmx_ht16_test)
add_executable(ds41_xmx_ntail_test unit/ds41_xmx_ntail_test.cpp)
target_link_libraries(ds41_xmx_ntail_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME ds41_xmx_ntail_test COMMAND ds41_xmx_ntail_test)

# Dual W8A16 GEMV bit-identity vs two singles (GPU1).
add_executable(gemv_q8_soa_dual_test unit/gemv_q8_soa_dual_test.cpp)
target_link_libraries(gemv_q8_soa_dual_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME gemv_q8_soa_dual_test COMMAND gemv_q8_soa_dual_test)

add_executable(gemm_fp16_shape_test unit/gemm_fp16_shape_test.cpp)
target_link_libraries(gemm_fp16_shape_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME gemm_fp16_shape_test COMMAND gemm_fp16_shape_test)
set_tests_properties(gemm_fp16_shape_test PROPERTIES SKIP_RETURN_CODE 77)

# Grouped Q4_K gate/up vs P gemv_q4_K_dual (GPU1). GLM-5.3 decode MoE.
add_executable(moe_q4_grouped_test unit/moe_q4_grouped_test.cpp)
target_link_libraries(moe_q4_grouped_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME moe_q4_grouped_test COMMAND moe_q4_grouped_test)

# Grouped Q5_K down vs P gemv_q5_K (GPU1). GLM-5.3 decode MoE.
add_executable(moe_q5_grouped_test unit/moe_q5_grouped_test.cpp)
target_link_libraries(moe_q5_grouped_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME moe_q5_grouped_test COMMAND moe_q5_grouped_test)

# Router load-ahead vs frozen FP32 lane order, including out-of-order queues.
add_executable(g5_router_test unit/g5_router_test.cpp)
target_link_libraries(g5_router_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME g5_router_test COMMAND g5_router_test)
set_tests_properties(g5_router_test PROPERTIES SKIP_RETURN_CODE 77)

add_executable(g5_router_topk_test unit/g5_router_topk_test.cpp)
target_link_libraries(g5_router_topk_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME g5_router_topk_test COMMAND g5_router_topk_test)
set_tests_properties(g5_router_topk_test PROPERTIES SKIP_RETURN_CODE 77)


# Prefill Q4_K XMX vs rows at M=4/8/16/32 (GPU1).
add_executable(gemm_q4_xmx_prefill_test unit/gemm_q4_xmx_prefill_test.cpp)
target_link_libraries(gemm_q4_xmx_prefill_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME gemm_q4_xmx_prefill_test COMMAND gemm_q4_xmx_prefill_test)

# A bench, not a CTest: the tiled Q4_K / Q5_K -> B^T dequants vs the kernels they replaced (bitwise + time), on GPU1.
add_executable(dequant_bt_bench unit/dequant_bt_bench.cpp)
target_link_libraries(dequant_bt_bench PRIVATE ie_core ie_sycl_flags)

# DeviceAllocator::h2d / d2h + DeviceFleet::copy_across through pinned stages (GitHub issue #2), on the B70s.
add_executable(pinned_stage_test unit/pinned_stage_test.cpp)
target_link_libraries(pinned_stage_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME pinned_stage_test COMMAND pinned_stage_test)
set_tests_properties(pinned_stage_test PROPERTIES SKIP_RETURN_CODE 77)

# 2026-10-27: the V4.1 mmap tier's staging as MAP_HUGETLB pages -- huge pages for real, O_DIRECT in, driver import, DMA out
# byte for byte, 20 rounds, on a B70 (IE_TEST_PCI picks it). Skips without a reserved pool (vm.nr_hugepages).
add_executable(ds41_hugetlb_staging_test unit/ds41_hugetlb_staging_test.cpp)
target_link_libraries(ds41_hugetlb_staging_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME ds41_hugetlb_staging_test COMMAND ds41_hugetlb_staging_test)
set_tests_properties(ds41_hugetlb_staging_test PROPERTIES SKIP_RETURN_CODE 77)

# A bench, not a CTest (2026-10-28): the Q6_K -> fp16 B^T prefill expand, AoS vs c32 tiled, at Nanbeige4.3-33B's shapes.
add_executable(dequant_q6k_c32_bench unit/dequant_q6k_c32_bench.cpp)
target_link_libraries(dequant_q6k_c32_bench PRIVATE ie_core ie_sycl_flags)

# A bench, not a CTest: host <-> device copy latency, pageable vs the pinned stage vs pinned memory (issue #2), at decode sizes.
add_executable(copy_path_bench unit/copy_path_bench.cpp)
target_link_libraries(copy_path_bench PRIVATE ie_core ie_sycl_flags)
add_executable(fill_overlap_bench unit/fill_overlap_bench.cpp)
target_link_libraries(fill_overlap_bench PRIVATE ie_core ie_sycl_flags)

# A bench, not a CTest: gemm_fp16_splitk vs gemm_fp16 at GLM-5.3 expert row counts (time + error vs fp64), on GPU1.
add_executable(gemm_splitk_bench unit/gemm_splitk_bench.cpp)
target_link_libraries(gemm_splitk_bench PRIVATE ie_core ie_sycl_flags)

# A bench, not a CTest: GLM-5.3 prefill expert GEMM, rows GEMV vs dequant + XMX (IE_G5_XMX_ROWS), on GPU1.
add_executable(glm5_moe_rows_vs_xmx_bench unit/glm5_moe_rows_vs_xmx_bench.cpp)
target_link_libraries(glm5_moe_rows_vs_xmx_bench PRIVATE ie_core ie_sycl_flags)

# Gemma 4 Q4_0 GEMV/GEMM — validates against a real Gemma QAT tensor (SKIPs if absent).
add_executable(gemv_q4_0_test unit/gemv_q4_0_test.cpp)
target_link_libraries(gemv_q4_0_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME gemv_q4_0_test COMMAND gemv_q4_0_test)

# P2 Task 2: dense fp16 GEMV (qwen3 F16 attn_v). GPU + pure-random, no GGUF.
add_executable(gemv_fp16_test gemv_fp16_test.cpp)
target_link_libraries(gemv_fp16_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME gemv_fp16_test COMMAND gemv_fp16_test)

# P3b Task 1: K-tiled int-dot Q6_K GEMV (dense ffn_down decode). GPU +
# pure-random Q6_K, no GGUF; CPU double reference over the device q8 stream.
add_executable(gemv_q6k_ktiled_test gemv_q6k_ktiled_test.cpp)
target_link_libraries(gemv_q6k_ktiled_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME gemv_q6k_ktiled_test COMMAND gemv_q6k_ktiled_test)

# MXFP4 dequant gate (gpt-oss expert format): kernel vs llama-bit-exact host ref.
add_executable(mxfp4_dequant_test mxfp4_dequant_test.cpp)
target_link_libraries(mxfp4_dequant_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME mxfp4_dequant_test COMMAND mxfp4_dequant_test)

# P2 Task 4: DenseModel::forward GPU smoke — loads qwen3-8b, prefill + 4
# greedy decode steps, asserts finite logits.
# NOT registered with add_test (model-loading; GPU-exclusivity rule —
# concurrent ctest runs must not trigger a second model load; same
# precedent as engine_generate_test). Run manually:
#   ./build/tests/dense_forward_smoke
add_executable(dense_forward_smoke dense_forward_smoke.cpp)
target_link_libraries(dense_forward_smoke PRIVATE ie_core ie_sycl_flags)

add_executable(attention_test unit/attention_test.cpp)
target_link_libraries(attention_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME attention_test COMMAND attention_test)
# Same binary with the XMX decode dispatch OFF: the xmx-vs-dispatcher rows then
# compare the XMX kernel against the SIMD16 kernel instead of against itself.
add_test(NAME attention_test_simd16 COMMAND attention_test)
set_tests_properties(attention_test_simd16 PROPERTIES ENVIRONMENT "IE_FA2_DECODE_XMX=0")

add_executable(deltanet_test unit/deltanet_test.cpp)
target_link_libraries(deltanet_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deltanet_test COMMAND deltanet_test)

add_executable(moe_test unit/moe_test.cpp)
target_link_libraries(moe_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME moe_test COMMAND moe_test)

# DeepSeek-V4 Phase 2: the five compute primitives vs the reference parity
# blobs.  SKIPs (exit 0) when the blob directories are absent; override the
# defaults with $DS4_PARITY_DIR / $DS4_PARITY2_DIR.
add_executable(deepseek4_parity_test unit/deepseek4_parity_test.cpp)
target_link_libraries(deepseek4_parity_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_parity_test COMMAND deepseek4_parity_test)

# Phase 4 gate: expert compute path (device IQ3_XXS GEMV + mixed IQ3_XXS/MXFP4
# expert dispatch).  Needs the parity blobs for the host-reference check and the
# real UD-Q3_K_XL GGUF for the device checks; reports honestly when either is
# absent rather than exiting green.
add_executable(deepseek4_experts_test unit/deepseek4_experts_test.cpp)
target_link_libraries(deepseek4_experts_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_experts_test COMMAND deepseek4_experts_test)

# Numerical gate for the two dense projection kernels (dense_f16/grouped_f16),
# which carry ~66% of prefill and had no coverage before this.  Registered TWICE
# so BOTH dispatch routes are gated: the fp32-accumulate kernels and the oneDNN
# fp16-activation route, each against the same double-precision host reference
# under its own derived tolerance.  Needs no model file.
add_executable(deepseek4_dense_gate_test unit/deepseek4_dense_gate_test.cpp)
target_link_libraries(deepseek4_dense_gate_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_dense_gate_test COMMAND deepseek4_dense_gate_test)
set_tests_properties(deepseek4_dense_gate_test PROPERTIES ENVIRONMENT "IE_DS4_ONEDNN=0")
add_test(NAME deepseek4_dense_gate_onednn_test COMMAND deepseek4_dense_gate_test)
set_tests_properties(deepseek4_dense_gate_onednn_test PROPERTIES ENVIRONMENT "IE_DS4_ONEDNN=1")

# Gates for the 2026-08-03 decode-latency fleet.
add_executable(deepseek4_sched_gate_test unit/deepseek4_sched_gate_test.cpp)
target_link_libraries(deepseek4_sched_gate_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_sched_gate_test COMMAND deepseek4_sched_gate_test)

add_executable(deepseek4_decgemv_gate_test unit/deepseek4_decgemv_gate_test.cpp)
target_link_libraries(deepseek4_decgemv_gate_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_decgemv_gate_test COMMAND deepseek4_decgemv_gate_test)

add_executable(deepseek4_ops_gate_test unit/deepseek4_ops_gate_test.cpp)
target_link_libraries(deepseek4_ops_gate_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_ops_gate_test COMMAND deepseek4_ops_gate_test)

add_executable(deepseek4_swiglu_f16_test unit/deepseek4_swiglu_f16_test.cpp)
target_link_libraries(deepseek4_swiglu_f16_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_swiglu_f16_test COMMAND deepseek4_swiglu_f16_test)

add_executable(deepseek4_router_tile_test unit/deepseek4_router_tile_test.cpp)
target_link_libraries(deepseek4_router_tile_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_router_tile_test COMMAND deepseek4_router_tile_test)

add_executable(deepseek4_indexer_tile_test unit/deepseek4_indexer_tile_test.cpp)
target_link_libraries(deepseek4_indexer_tile_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_indexer_tile_test COMMAND deepseek4_indexer_tile_test)

# V4.1 Phase 45 (docs/deepseek41/85): the candidate-skip score equals score + apply bit for bit.
add_executable(ds41_cand_skip_test unit/ds41_cand_skip_test.cpp)
target_link_libraries(ds41_cand_skip_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME ds41_cand_skip_test COMMAND ds41_cand_skip_test)

add_executable(deepseek4_hc_mix_test unit/deepseek4_hc_mix_test.cpp)
target_link_libraries(deepseek4_hc_mix_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_hc_mix_test COMMAND deepseek4_hc_mix_test)

# Gates owned one-per-agent by the 2026-08-03 streaming/compute optimisation pass.
# Wired here up front so three concurrent agents never edit this file.
add_executable(deepseek4_stream_gate_test unit/deepseek4_stream_gate_test.cpp)
target_link_libraries(deepseek4_stream_gate_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_stream_gate_test COMMAND deepseek4_stream_gate_test)

add_executable(deepseek4_expertgemm_gate_test unit/deepseek4_expertgemm_gate_test.cpp)
target_link_libraries(deepseek4_expertgemm_gate_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_expertgemm_gate_test COMMAND deepseek4_expertgemm_gate_test)

add_executable(deepseek4_mxfp4xmx_gate_test unit/deepseek4_mxfp4xmx_gate_test.cpp)
target_link_libraries(deepseek4_mxfp4xmx_gate_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_mxfp4xmx_gate_test COMMAND deepseek4_mxfp4xmx_gate_test)

add_executable(deepseek4_xmx_queue_test unit/deepseek4_xmx_queue_test.cpp)
target_link_libraries(deepseek4_xmx_queue_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_xmx_queue_test COMMAND deepseek4_xmx_queue_test)

add_executable(deepseek4_attn_xmx_gate_test unit/deepseek4_attn_xmx_gate_test.cpp)
target_link_libraries(deepseek4_attn_xmx_gate_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_attn_xmx_gate_test COMMAND deepseek4_attn_xmx_gate_test)

add_executable(deepseek4_decode_gate_test unit/deepseek4_decode_gate_test.cpp)
target_link_libraries(deepseek4_decode_gate_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_decode_gate_test COMMAND deepseek4_decode_gate_test)

# Sequence-slot gate (Ds4Options::seq_slots — the per-sequence attention state
# that continuous batching is built on).  Bitwise: one slot must be the numbers
# the single-conversation path already ships, and two slots must not be able to
# see each other.  Needs no model file and no parity blobs; it forces
# IE_DS4_ONEDNN=0 itself, since every check is a memcmp.
add_executable(deepseek4_seqcache_gate_test unit/deepseek4_seqcache_gate_test.cpp)
target_link_libraries(deepseek4_seqcache_gate_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_seqcache_gate_test COMMAND deepseek4_seqcache_gate_test)

# Prompt-cache gate (Ds4LayerCache::snapshot_to/restore_from and the runtime's
# single-endpoint snapshot).  Bitwise: restoring at depth N and prefilling the
# suffix must equal prefilling [0..N) and the suffix, the snapshot must survive
# later generation, and a restore of a different conversation must DIFFER.
# Needs no model file and no parity blobs; forces IE_DS4_ONEDNN=0 itself.
add_executable(deepseek4_promptcache_gate_test unit/deepseek4_promptcache_gate_test.cpp)
target_link_libraries(deepseek4_promptcache_gate_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_promptcache_gate_test COMMAND deepseek4_promptcache_gate_test)

# Gate for ds4_attention's mask-first early skip.  Needs NO parity blobs and no
# model file: it drives the same kernel down the skip and the walk paths and
# requires bit-identity, then checks both against a double-precision host softmax.
# docs/deepseek4/73 Phase 1 gate: the two-segment kv axis (Ds4KvSegs) must be
# bit-identical to the contiguous one on every dispatch shape, XMX included.
add_executable(deepseek4_attn_segs_test unit/deepseek4_attn_segs_test.cpp)
target_link_libraries(deepseek4_attn_segs_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_attn_segs_test COMMAND deepseek4_attn_segs_test)

add_executable(deepseek4_attn_sparse_test unit/deepseek4_attn_sparse_test.cpp)
target_link_libraries(deepseek4_attn_sparse_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_attn_sparse_test COMMAND deepseek4_attn_sparse_test)

# Phase 3 gate: attention stack (RoPE, sinks, compressors, cache, indexer).
add_executable(deepseek4_attn_test unit/deepseek4_attn_test.cpp)
target_link_libraries(deepseek4_attn_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_attn_test COMMAND deepseek4_attn_test)

# V4.1 decode miss path (docs/deepseek41/34): the CPU MXFP4 kernel vs the scalar reference and the nibble table
add_executable(cpu_moe_mxfp4_test unit/cpu_moe_mxfp4_test.cpp)
target_link_libraries(cpu_moe_mxfp4_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME cpu_moe_mxfp4_test COMMAND cpu_moe_mxfp4_test)

add_executable(gemv_fp8_test unit/gemv_fp8_test.cpp)
target_link_libraries(gemv_fp8_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME gemv_fp8_test COMMAND gemv_fp8_test)
add_executable(gemv_rows_test unit/gemv_rows_test.cpp)
target_link_libraries(gemv_rows_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME gemv_rows_test COMMAND gemv_rows_test)
set_tests_properties(gemv_fp8_test PROPERTIES SKIP_RETURN_CODE 77)

add_executable(tokenizer_test unit/tokenizer_test.cpp)
target_link_libraries(tokenizer_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME tokenizer_test COMMAND tokenizer_test)

# 2026-10-28: no second BOS when the text already begins with the BOS literal (Nanbeige4.3: add_bos with bos = <|im_start|>).
# CPU only; skips 77 without the GGUF (IE_BOS_TEST_GGUF names another).
add_executable(tokenizer_bos_literal_test unit/tokenizer_bos_literal_test.cpp)
target_link_libraries(tokenizer_bos_literal_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME tokenizer_bos_literal_test COMMAND tokenizer_bos_literal_test)
set_tests_properties(tokenizer_bos_literal_test PROPERTIES SKIP_RETURN_CODE 77)

# 2026-10-28 (serving campaign P1): CPU only -- the dtype rule that sends a one-card dense GGUF to the fleet class
# (DenseModelTP, the prompt cache's path) or keeps it on DenseModel (include/ie/dense_fleet_rules.hpp).
add_executable(dense_fleet_rules_test unit/dense_fleet_rules_test.cpp)
target_link_libraries(dense_fleet_rules_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME dense_fleet_rules_test COMMAND dense_fleet_rules_test)

add_executable(dense_lanes_test unit/dense_lanes_test.cpp)
target_link_libraries(dense_lanes_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME dense_lanes_test COMMAND dense_lanes_test)

# The dense request lanes with the prompt cache. Host-only: the real LanesServe, pipe and dense_lanes.hpp rules over a fake model and cache. No ie_core.
add_executable(dense_lanes_cache_test
  unit/dense_lanes_cache_test.cpp
  ${CMAKE_SOURCE_DIR}/src/engine/lanes_serve.cpp
  ${CMAKE_SOURCE_DIR}/src/engine/tool_guard.cpp
  ${CMAKE_SOURCE_DIR}/src/model/glm5_lanes.cpp)
target_include_directories(dense_lanes_cache_test PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/third_party)
add_test(NAME dense_lanes_cache_test COMMAND dense_lanes_cache_test)

# The real KvCache copies between lanes of different sizes. It picks a CPU device and nothing else (77 = none: skipped).
add_executable(dense_lane_kv_test unit/dense_lane_kv_test.cpp)
target_link_libraries(dense_lane_kv_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME dense_lane_kv_test COMMAND dense_lane_kv_test)
set_tests_properties(dense_lane_kv_test PROPERTIES SKIP_RETURN_CODE 77)

add_executable(q6_head_rows_test unit/q6_head_rows_test.cpp)
target_link_libraries(q6_head_rows_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME q6_head_rows_test COMMAND q6_head_rows_test)

# 2026-10-28 (serving campaign P2): CPU only -- the prompt-lookup draft policy of the dense fleet class
# (include/ie/dense_lookup.hpp: rounds, served rows, rollback, the probe / grow / block rule), driven by a scripted decode.
add_executable(q27_cluster_policy_test unit/q27_cluster_policy_test.cpp)
target_include_directories(q27_cluster_policy_test PRIVATE ${PROJECT_SOURCE_DIR}/include)
add_test(NAME q27_cluster_policy_test COMMAND q27_cluster_policy_test)

add_executable(dense_lookup_policy_test unit/dense_lookup_policy_test.cpp)
target_link_libraries(dense_lookup_policy_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME dense_lookup_policy_test COMMAND dense_lookup_policy_test)

if(IE_ENABLE_UNSAFE_BMG_ESIMD_EXPERIMENTS)
  # UNSAFE on BMG-G31: every ESIMD tile-load variant tried causes DEVICE_LOST.
  add_executable(esimd_block2d_smoke_test unit/esimd_block2d_smoke_test.cpp)
  target_link_libraries(esimd_block2d_smoke_test PRIVATE ie_core ie_sycl_flags)
  add_test(NAME esimd_block2d_smoke_test COMMAND esimd_block2d_smoke_test)
endif()

add_executable(sampler_test unit/sampler_test.cpp)
target_link_libraries(sampler_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME sampler_test COMMAND sampler_test)

add_executable(q8dot_test unit/q8dot_test.cpp)
target_link_libraries(q8dot_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME q8dot_test COMMAND q8dot_test)

add_executable(quant_soa_test unit/quant_soa_test.cpp)
target_link_libraries(quant_soa_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME quant_soa_test COMMAND quant_soa_test)

add_executable(gemv_q2_0_soa_test unit/gemv_q2_0_soa_test.cpp)
target_link_libraries(gemv_q2_0_soa_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME gemv_q2_0_soa_test COMMAND gemv_q2_0_soa_test)

# P4 B21: c32 Q6_K/Q5_K repack == ggml, GEMV vs reference, rows == T=1 bit for bit (`--bench`: 27B shapes GB/s).
add_executable(gemv_kq_c32_test unit/gemv_kq_c32_test.cpp)
target_link_libraries(gemv_kq_c32_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME gemv_kq_c32_test COMMAND gemv_kq_c32_test)
add_executable(dense_c32_test unit/dense_c32_test.cpp)
target_include_directories(dense_c32_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(dense_c32_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME dense_c32_test COMMAND dense_c32_test)

# P4 B22: the vec decode partial pass with K/V prefetch == without, byte for byte (`--bench`: time per case).
add_executable(fa2_vec_pf_test unit/fa2_vec_pf_test.cpp)
target_link_libraries(fa2_vec_pf_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME fa2_vec_pf_test COMMAND fa2_vec_pf_test)

# Arc device parity/benchmark modes, deliberately not part of scripts/ci/host_tests.sh.
option(IE_ENABLE_DEVICE_TESTS "Register opt-in device parity tests" OFF)
if(IE_ENABLE_DEVICE_TESTS)
  foreach(mode IN ITEMS tp-group tp-xmx-rows)
    add_test(NAME fa2_${mode} COMMAND ${CMAKE_COMMAND} -E env
      --unset=IE_FA2_XMX_ROWS_PIPELINE --unset=IE_FA2_COMBINE_SPLIT
      IE_FA2_XMX_V2=0 -- $<TARGET_FILE:fa2_vec_pf_test> --${mode})
    set_tests_properties(fa2_${mode} PROPERTIES LABELS "device;gpu" RUN_SERIAL TRUE)
  endforeach()
endif()

# P4 B31: the Q8_0 MoE prefill down v2 == v1, byte for byte (`--bench`: device time per launch, `--small`: small cases).
add_executable(moe_q8_down_v2_test unit/moe_q8_down_v2_test.cpp)
target_link_libraries(moe_q8_down_v2_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME moe_q8_down_v2_test COMMAND moe_q8_down_v2_test)

# P4 B32 (1): the Q8_0 MoE prefill gate_up v2 == v1, byte for byte (`--bench`: device time per launch, `--small`).
add_executable(moe_q8_gate_up_v2_test unit/moe_q8_gate_up_v2_test.cpp)
target_link_libraries(moe_q8_gate_up_v2_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME moe_q8_gate_up_v2_test COMMAND moe_q8_gate_up_v2_test)

# P4 B32 (2): the Q8_0 MoE per-slot (decode + lanes rows) gate_up / down v2 == v1 byte for byte, T = 1..16 rows
# (`--bench`: device time per launch at T = 1, 2, 4, 8, 16; `--small`).
add_executable(moe_q8_decode_v2_test unit/moe_q8_decode_v2_test.cpp)
target_link_libraries(moe_q8_decode_v2_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME moe_q8_decode_v2_test COMMAND moe_q8_decode_v2_test)

# P4 B37 (1): the Q8_0-SoA batched / dual int-dot GEMV v2 == v1 byte for byte, T = 1..33 (`--bench`, `--small`).
add_executable(gemv_q8_soa_batched_v2_test unit/gemv_q8_soa_batched_v2_test.cpp)
target_link_libraries(gemv_q8_soa_batched_v2_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME gemv_q8_soa_batched_v2_test COMMAND gemv_q8_soa_batched_v2_test)

# P4 B37 (2) / (3): the T = 1 Q8_0-SoA int-dot GEMVs (_nd, _g_nd) == v1 byte for byte (`--bench`, `--small`).
add_executable(gemv_q8_soa_nd_test unit/gemv_q8_soa_nd_test.cpp)
target_link_libraries(gemv_q8_soa_nd_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME gemv_q8_soa_nd_test COMMAND gemv_q8_soa_nd_test)

add_executable(gemv_q1_0_soa_test unit/gemv_q1_0_soa_test.cpp)
target_link_libraries(gemv_q1_0_soa_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME gemv_q1_0_soa_test COMMAND gemv_q1_0_soa_test)

# Perf microbench (not a ctest): per-shape GB/s of the Q2_0 decode GEMV at the
# Bonsai production shapes — docs/q2_0_optimization campaign instrument.
add_executable(gemv_q2_0_shape_bench unit/gemv_q2_0_shape_bench.cpp)
target_link_libraries(gemv_q2_0_shape_bench PRIVATE ie_core ie_sycl_flags)

add_executable(engine_util_test unit/engine_util_test.cpp)
target_link_libraries(engine_util_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME engine_util_test COMMAND engine_util_test)

# Process-wide runtime defaults (SYCL_CACHE_PERSISTENT) — host-only, no GPU.
add_executable(runtime_defaults_test unit/runtime_defaults_test.cpp)
target_link_libraries(runtime_defaults_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME runtime_defaults_test COMMAND runtime_defaults_test)

# Host-only (no GPU): P2 arch detection + DenseConfig metadata reader.
# Skips-with-warning when local GGUFs are absent. CI-safe.
add_executable(model_config_test model_config_test.cpp)
target_link_libraries(model_config_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME model_config_test COMMAND model_config_test)

add_executable(q27_ppl_reference_test unit/q27_ppl_reference_test.cpp)
target_include_directories(q27_ppl_reference_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME q27_ppl_reference_test COMMAND q27_ppl_reference_test)

add_executable(dense_unpermute_test dense_unpermute_test.cpp)
target_link_libraries(dense_unpermute_test PRIVATE ie_core ie_sycl_flags)
target_compile_options(dense_unpermute_test PRIVATE -UNDEBUG)
add_test(NAME dense_unpermute_test COMMAND dense_unpermute_test)

# Host-only (no GPU, no SYCL link): Qwen3-MoE Task 2 — counting-sort MoE packer.
# Self-contained TU + packer source; does NOT link ie_core (pure host code).
add_executable(qwen3moe_pack_test
  unit/qwen3moe_pack_test.cpp
  ${CMAKE_SOURCE_DIR}/src/model/qwen3moe_pack.cpp)
target_link_libraries(qwen3moe_pack_test PRIVATE ie_sycl_flags)
target_include_directories(qwen3moe_pack_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
# Keep assert()s live: Release defines -DNDEBUG, which would no-op the test's
# checks. -UNDEBUG on the test TU makes the assertions actually validate.
target_compile_options(qwen3moe_pack_test PRIVATE -UNDEBUG)
add_test(NAME qwen3moe_pack_test COMMAND qwen3moe_pack_test)

# Wave-1: tekken pre-tokenizer encode-parity (Mistral-Nemo/Small-24B/Devstral).
# Host-only (NO GPU, NO model weights). Compiles the SYCL-free tokenizer +
# gguf_reader TUs directly (same precedent as qwen3moe_pack_test — does NOT
# link ie_core). Loads only the tokenizer metadata KVs from a real tekken GGUF
# (skips-with-warning if absent → CI-safe). -UNDEBUG keeps the asserts live.
add_executable(tekken_tokenizer_test
  unit/tekken_tokenizer_test.cpp
  ${CMAKE_SOURCE_DIR}/src/tokenizer/tokenizer.cpp
  ${CMAKE_SOURCE_DIR}/src/loaders/gguf_reader.cpp
  ${CMAKE_SOURCE_DIR}/src/core/dtype.cpp)
target_link_libraries(tekken_tokenizer_test PRIVATE ie_sycl_flags)
target_include_directories(tekken_tokenizer_test PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_SOURCE_DIR}/third_party)
target_compile_options(tekken_tokenizer_test PRIVATE -UNDEBUG)
add_test(NAME tekken_tokenizer_test COMMAND tekken_tokenizer_test)

# Phi-unblock Task 3: dbrx (cl100k / gpt2-tiktoken) pre-tokenizer encode-parity
# (Phi-4). Host-only (NO GPU, NO model weights). Compiles the SYCL-free
# tokenizer + gguf_reader + dtype TUs directly (same precedent as
# tekken_tokenizer_test — does NOT link ie_core). Loads only the tokenizer
# metadata KVs from a real dbrx GGUF (skips-with-warning if absent → CI-safe).
# -UNDEBUG keeps the asserts live.
add_executable(dbrx_pretok_test
  unit/dbrx_pretok_test.cpp
  ${CMAKE_SOURCE_DIR}/src/tokenizer/tokenizer.cpp
  ${CMAKE_SOURCE_DIR}/src/loaders/gguf_reader.cpp
  ${CMAKE_SOURCE_DIR}/src/core/dtype.cpp)
target_link_libraries(dbrx_pretok_test PRIVATE ie_sycl_flags)
target_include_directories(dbrx_pretok_test PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_SOURCE_DIR}/third_party)
target_compile_options(dbrx_pretok_test PRIVATE -UNDEBUG)
add_test(NAME dbrx_pretok_test COMMAND dbrx_pretok_test)

# DeepSeek-V4-Flash Phase 6: the joyai-llm pre-tokenizer (token-for-token vs
# llama.cpp), the unknown-`pre` diagnostic, and the encoding_dsv4.py prompt
# encoder + output parser. Host-only (NO GPU, NO model weights) — reads only the
# tokenizer metadata KVs from the real GGUF's metadata-only shard 1, same
# precedent as dbrx_pretok_test; skips with exit 0 if the model is absent.
# -UNDEBUG keeps the asserts live under Release.
add_executable(deepseek4_tokenizer_test
  unit/deepseek4_tokenizer_test.cpp
  ${CMAKE_SOURCE_DIR}/src/tokenizer/tokenizer.cpp
  ${CMAKE_SOURCE_DIR}/src/loaders/gguf_reader.cpp
  ${CMAKE_SOURCE_DIR}/src/core/dtype.cpp)
target_link_libraries(deepseek4_tokenizer_test PRIVATE ie_sycl_flags)
target_include_directories(deepseek4_tokenizer_test PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_SOURCE_DIR}/third_party)
target_compile_options(deepseek4_tokenizer_test PRIVATE -UNDEBUG)
add_test(NAME deepseek4_tokenizer_test COMMAND deepseek4_tokenizer_test)

# Tool-call repair helpers (docs/deepseek41/107): header-only, host-only (no GPU, no model).
# known_bugs 45 (2026-11-05): the after-the-fact content ranges of a rendered prompt (the families that render plain strings)
add_executable(prompt_guard_test unit/prompt_guard_test.cpp)
target_include_directories(prompt_guard_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME prompt_guard_test COMMAND prompt_guard_test)

add_executable(tool_call_repair_test unit/tool_call_repair_test.cpp)
target_link_libraries(tool_call_repair_test PRIVATE ie_sycl_flags)
target_include_directories(tool_call_repair_test PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_SOURCE_DIR}/third_party)
target_compile_options(tool_call_repair_test PRIVATE -UNDEBUG)
add_test(NAME tool_call_repair_test COMMAND tool_call_repair_test)

# DS4.1 completion parser, tool-call handling (docs/deepseek41/107): host-only, links the one parser source directly.
add_executable(ds41_tool_parse_test
  unit/ds41_tool_parse_test.cpp
  ${CMAKE_SOURCE_DIR}/src/model/deepseek41_prompt.cpp)
target_link_libraries(ds41_tool_parse_test PRIVATE ie_sycl_flags)
target_include_directories(ds41_tool_parse_test PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_SOURCE_DIR}/third_party)
target_compile_options(ds41_tool_parse_test PRIVATE -UNDEBUG)
add_test(NAME ds41_tool_parse_test COMMAND ds41_tool_parse_test)

# Wave-1 Task 3/4: Mistral [INST] + DeepSeek-R1-Distill chat-template builders.
# Host-only (NO GPU, NO model weights) — pure string builders. Compiles the
# SYCL-free tokenizer + gguf_reader + dtype TUs directly (same precedent as
# tekken_tokenizer_test — does NOT link ie_core). -UNDEBUG keeps the asserts live.
add_executable(mistral_template_test
  unit/mistral_template_test.cpp
  ${CMAKE_SOURCE_DIR}/src/tokenizer/tokenizer.cpp
  ${CMAKE_SOURCE_DIR}/src/loaders/gguf_reader.cpp
  ${CMAKE_SOURCE_DIR}/src/core/dtype.cpp)
target_link_libraries(mistral_template_test PRIVATE ie_sycl_flags)
target_include_directories(mistral_template_test PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_SOURCE_DIR}/third_party)
target_compile_options(mistral_template_test PRIVATE -UNDEBUG)
add_test(NAME mistral_template_test COMMAND mistral_template_test)

# Wave-1 Task 1: arch-detect / template-family / SWA-guard PURE logic.
# Host-only (NO GPU, NO model weights). Compiles the SYCL-free model_config +
# gguf_reader + dtype TUs directly (same precedent as tekken_tokenizer_test —
# does NOT link ie_core). -UNDEBUG keeps the asserts live under Release.
add_executable(arch_template_test
  unit/arch_template_test.cpp
  ${CMAKE_SOURCE_DIR}/src/loaders/model_config.cpp
  ${CMAKE_SOURCE_DIR}/src/loaders/gguf_reader.cpp
  ${CMAKE_SOURCE_DIR}/src/core/dtype.cpp)
target_link_libraries(arch_template_test PRIVATE ie_sycl_flags)
target_include_directories(arch_template_test PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_SOURCE_DIR}/third_party)
target_compile_options(arch_template_test PRIVATE -UNDEBUG)
add_test(NAME arch_template_test COMMAND arch_template_test)

# Host-only (no GPU): P2 Task 6 — qwen3-8b dense vocab goldens vs
# llama-tokenize b8902 reference IDs. Skips-with-warning when the GGUF is
# absent. CI-safe.
add_executable(tokenizer_qwen3_golden_test tokenizer_qwen3_golden_test.cpp)
target_link_libraries(tokenizer_qwen3_golden_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME tokenizer_qwen3_golden_test COMMAND tokenizer_qwen3_golden_test)

# Host-only (no GPU): P3e Task 0 — safetensors reader against a synthetic file.
add_executable(safetensors_reader_test safetensors_reader_test.cpp)
target_link_libraries(safetensors_reader_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME safetensors_reader_test COMMAND safetensors_reader_test)

# Host-only (no GPU): P3e Task 1 — AWQ dequant interleave + (q-z)*s bit-exact.
add_executable(awq_dequant_test awq_dequant_test.cpp)
target_link_libraries(awq_dequant_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME awq_dequant_test COMMAND awq_dequant_test)

# Host-only (no GPU): P3e Task 2 — HF config parse + HF→GGUF name mapping.
add_executable(hf_import_test hf_import_test.cpp)
target_link_libraries(hf_import_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME hf_import_test COMMAND hf_import_test)

# Host-only (no GPU): P3e Task 2 — GGUF writer round-trips through GgufReader.
add_executable(gguf_writer_test gguf_writer_test.cpp)
target_link_libraries(gguf_writer_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME gguf_writer_test COMMAND gguf_writer_test)

# Host-only (no GPU): P3e Task 2 — fp32->Q6_K encoder round-trip via ref decoder.
add_executable(quantize_q6k_test quantize_q6k_test.cpp)
target_link_libraries(quantize_q6k_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME quantize_q6k_test COMMAND quantize_q6k_test)

# Host-only (no GPU): pure OpenAI protocol translation. CI-safe.
add_executable(openai_proto_test unit/openai_proto_test.cpp)
target_link_libraries(openai_proto_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME openai_proto_test COMMAND openai_proto_test)

# Host-only (no GPU): P4 B27, the Qwen3.6+ XML tool convention -- the renderer against the GGUFs' own chat templates
# (tests/data/chatml_xml_tools_golden.json, HF jinja reference renders) and the tool-call parser + salvage.
add_executable(chatml_xml_tools_test unit/chatml_xml_tools_test.cpp)
target_link_libraries(chatml_xml_tools_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME chatml_xml_tools_test COMMAND chatml_xml_tools_test ${CMAKE_SOURCE_DIR}/tests/data/chatml_xml_tools_golden.json)

# Preflight Task 1: pure dtype-classification predicate (is_loadable_weight_dtype,
# Global Constraint #4 supported set). Host-only (no GPU, no GGUF) — links ie_core
# for the symbol, same pattern as openai_proto_test.
add_executable(preflight_test unit/preflight_test.cpp)
target_link_libraries(preflight_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME preflight_test COMMAND preflight_test)

# Inkling-Small: the native chat template vs the GGUF's Jinja template (transformers-rendered goldens) and the reply parser.
add_executable(inkling_template_test unit/inkling_template_test.cpp)
target_link_libraries(inkling_template_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME inkling_template_test COMMAND inkling_template_test WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(server_capabilities_test unit/server_capabilities_test.cpp)
target_link_libraries(server_capabilities_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME server_capabilities_test COMMAND server_capabilities_test)

add_executable(glm5_weight_plan_test unit/glm5_weight_plan_test.cpp)
target_link_libraries(glm5_weight_plan_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME glm5_weight_plan_test COMMAND glm5_weight_plan_test)

add_executable(glm5_memory_policy_test unit/glm5_memory_policy_test.cpp)
target_include_directories(glm5_memory_policy_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME glm5_memory_policy_test COMMAND glm5_memory_policy_test)

# Host-only (no GPU, no SYCL): GLM-5.3 request lanes (P4 B7, include/ie/glm5_lanes.hpp) -- the card pipe's scheduling with
# fake stages (order, per-lane residual, overlap, claims, pos0, the error latch, stop from a callback) and the per-lane VRAM
# arithmetic (glm5_lane_bytes). Does NOT link ie_core.
add_executable(glm5_lanes_test
  unit/glm5_lanes_test.cpp
  ${CMAKE_SOURCE_DIR}/src/model/glm5_lanes.cpp)
target_include_directories(glm5_lanes_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME glm5_lanes_test COMMAND glm5_lanes_test)

add_executable(tool_guard_test tool_guard_test.cpp ${CMAKE_SOURCE_DIR}/src/engine/tool_guard.cpp)
target_include_directories(tool_guard_test PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/third_party)
add_test(NAME tool_guard_test COMMAND tool_guard_test)

# Host-only (no GPU, no SYCL): the shared lanes module (P4 B8, include/ie/lanes_serve.hpp) with a fake two-stage model --
# concurrent requests == their solo references, the serial turn, prefill through the pipe beside decoding lanes, the prompt
# cache, cancel, stop, a stage error's recovery, teardown -- plus Flash-Next's host rules (include/ie/q4e_lanes.hpp) and
# Glm5LanePipe's set_lane_pos / error. Does NOT link ie_core.
add_executable(lanes_serve_test
  unit/lanes_serve_test.cpp
  ${CMAKE_SOURCE_DIR}/src/engine/lanes_serve.cpp
  ${CMAKE_SOURCE_DIR}/src/engine/tool_guard.cpp
  ${CMAKE_SOURCE_DIR}/src/model/glm5_lanes.cpp)
target_include_directories(lanes_serve_test PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/third_party)
add_test(NAME lanes_serve_test COMMAND lanes_serve_test)

# Host-only (no GPU, no SYCL): the crown split's request lanes (P4 B10, include/ie/q35m_lanes.hpp) -- the per-lane VRAM
# arithmetic, the prefill chunk rule, the plan == --parallel 1's prefill loop, and the crown's hooks (a prompt cache shared by
# every lane) through the shared lanes module with a fake two-stage model against a --parallel 1 reference. No ie_core.
add_executable(q35m_lanes_test
  unit/q35m_lanes_test.cpp
  ${CMAKE_SOURCE_DIR}/src/engine/lanes_serve.cpp
  ${CMAKE_SOURCE_DIR}/src/engine/tool_guard.cpp
  ${CMAKE_SOURCE_DIR}/src/model/glm5_lanes.cpp)
target_include_directories(q35m_lanes_test PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/third_party)
add_test(NAME q35m_lanes_test COMMAND q35m_lanes_test)

# P4 B18: the Qwen3.8-27B split's request lanes (include/ie/q27_lanes.hpp) -- the prefill ops against --parallel 1's pipelined
# prefill loop (the kernels of every 1-row piece), the plan / prompt-end split, and the 27B's hooks through the shared lanes module
# with a fake two-stage model against a --parallel 1 reference, rows on and off. No ie_core.
add_executable(q27_lanes_test
  unit/q27_lanes_test.cpp
  ${CMAKE_SOURCE_DIR}/src/engine/lanes_serve.cpp
  ${CMAKE_SOURCE_DIR}/src/engine/tool_guard.cpp
  ${CMAKE_SOURCE_DIR}/src/model/glm5_lanes.cpp)
target_include_directories(q27_lanes_test PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/third_party)
add_test(NAME q27_lanes_test COMMAND q27_lanes_test)

# Host-only (no GPU, no SYCL): the deep prefill pipeline's scheduling (include/ie/deep_pipe.hpp, 2026-11-08: Flash-Next's
# N-stage chain) with fake stages carrying values through the handoff ring -- intact, in order, never two threads on a stage,
# the stages really overlap, an error drains, the destructor waits. Header-only: no ie_core.
add_executable(deep_pipe_test unit/deep_pipe_test.cpp)
target_include_directories(deep_pipe_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME deep_pipe_test COMMAND deep_pipe_test)

# Host-only (no GPU, no SYCL): P4 B30, the lane pick of `ie serve` without --parallel (include/ie/lanes_auto.hpp) with fake
# free-VRAM numbers per arch -- one card / an arch without lanes / a refusing switch = one lane, the measured pick's edges
# (never above or below what fits; the explicit --parallel admission's rule), the 27B's load-time budget, the load line.
# Header-only: no ie_core.
add_executable(lanes_auto_test unit/lanes_auto_test.cpp)
target_include_directories(lanes_auto_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME lanes_auto_test COMMAND lanes_auto_test)

# P4 B57: the in-place restart points' host bookkeeping (include/ie/dn_ladder_plan.hpp)
add_executable(dn_ladder_test unit/dn_ladder_test.cpp)
target_include_directories(dn_ladder_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME dn_ladder_test COMMAND dn_ladder_test)

add_executable(glm5_server_test unit/glm5_server_test.cpp)
target_link_libraries(glm5_server_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME glm5_server_test COMMAND glm5_server_test)
# known_bugs 45: the MiMo-V2.6 chat renderer's own request-text ranges (host-only).
add_executable(mimo26_chat_test unit/mimo26_chat_test.cpp)
target_link_libraries(mimo26_chat_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME mimo26_chat_test COMMAND mimo26_chat_test)
# known_bugs 45: the Laguna chat renderer's own request-text ranges (host-only).
add_executable(hy4flash_template_test unit/hy4flash_template_test.cpp)
target_link_libraries(hy4flash_template_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME hy4flash_template_test COMMAND hy4flash_template_test WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# Inkling 2 Mini serving: the native chat template against the checkpoint's Jinja renders (+ token ids when the model is on
# disk), the request-text ranges, the effort table, the reply parser and its stream (host-only).
add_executable(inkling2_serve_test unit/inkling2_serve_test.cpp)
target_link_libraries(inkling2_serve_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME inkling2_serve_test COMMAND inkling2_serve_test WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# Ink2Json (2026-11-29): the prefix rule of Inkling 2's tool-call body. Header only, no device.
add_executable(inkling2_json_test unit/inkling2_json_test.cpp)
target_include_directories(inkling2_json_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME inkling2_json_test COMMAND inkling2_json_test)
# speculative sampling's accept / resample step: the returned token follows the model's distribution (host-only, Monte Carlo).
add_executable(spec_accept_test unit/spec_accept_test.cpp)
target_link_libraries(spec_accept_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME spec_accept_test COMMAND spec_accept_test)

add_executable(laguna_chat_test unit/laguna_chat_test.cpp)
target_link_libraries(laguna_chat_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME laguna_chat_test COMMAND laguna_chat_test)
# known_bugs 45: the plain-string chat renderers' own request-text ranges (Llama-3, Mistral, R1, DS4, Granite, Gemma, Harmony).
add_executable(chat_ranges_test unit/chat_ranges_test.cpp)
target_link_libraries(chat_ranges_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME chat_ranges_test COMMAND chat_ranges_test)
# Qwen 4 readiness: llama.cpp's merged tensors split into two views (include/ie/qwen4exp.hpp, host-only).
add_executable(qwen4exp_split_test unit/qwen4exp_split_test.cpp)
target_link_libraries(qwen4exp_split_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME qwen4exp_split_test COMMAND qwen4exp_split_test)
# the MTP draft head's two file layouts (engine mtp-head.gguf, llama.cpp nextn export); IE_QWEN35_MTP_GGUF = a nextn export to
# check the mapping against (skipped without one)
add_executable(qwen4exp_mtp_layout_test unit/qwen4exp_mtp_layout_test.cpp)
target_link_libraries(qwen4exp_mtp_layout_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME qwen4exp_mtp_layout_test COMMAND qwen4exp_mtp_layout_test)
# the qwen4exp config reader on synthetic files: the layer schedule (recurrent_layers / interval default), nextn blocks,
# uniform per-block arrays, the QSA block-of-4 limits
add_executable(qwen4exp_schedule_test unit/qwen4exp_schedule_test.cpp)
target_link_libraries(qwen4exp_schedule_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME qwen4exp_schedule_test COMMAND qwen4exp_schedule_test)
# The "qwen35" pre-tokenizer against HF tokenizers' ids (tests/data/qwen35_pretok_*); needs a Flash-Next GGUF (IE_QWEN35_GGUF), else skips.
add_executable(tokenizer_qwen35_golden_test unit/tokenizer_qwen35_golden_test.cpp)
target_link_libraries(tokenizer_qwen35_golden_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME tokenizer_qwen35_golden_test COMMAND tokenizer_qwen35_golden_test)
set_tests_properties(tokenizer_qwen35_golden_test PROPERTIES SKIP_RETURN_CODE 77)
# The "raon" pre-tokenizer and its NFC step (Raon-1 mini) against llama.cpp's ids (tests/data/raon_pretok_*); host-only, like
# tekken_tokenizer_test. The NFC cases always run; the encoding needs the Raon-1 mini GGUF (IE_RAON_GGUF), else exit 77.
add_executable(tokenizer_raon_golden_test
  unit/tokenizer_raon_golden_test.cpp
  ${CMAKE_SOURCE_DIR}/src/tokenizer/tokenizer.cpp
  ${CMAKE_SOURCE_DIR}/src/loaders/gguf_reader.cpp
  ${CMAKE_SOURCE_DIR}/src/core/dtype.cpp)
target_link_libraries(tokenizer_raon_golden_test PRIVATE ie_sycl_flags)
target_include_directories(tokenizer_raon_golden_test PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_SOURCE_DIR}/third_party)
target_compile_options(tokenizer_raon_golden_test PRIVATE -UNDEBUG)
add_test(NAME tokenizer_raon_golden_test COMMAND tokenizer_raon_golden_test)
set_tests_properties(tokenizer_raon_golden_test PROPERTIES SKIP_RETURN_CODE 77)
# Raon-1 mini settings and tensor check: a tiny file written by the test (valid + 14 broken copies), and the real GGUF when
# IE_RAON_GGUF is set (else exit 77). Host-only, like tekken_tokenizer_test.
add_executable(raon1_config_test
  unit/raon1_config_test.cpp
  ${CMAKE_SOURCE_DIR}/src/model/raon1_config.cpp
  ${CMAKE_SOURCE_DIR}/src/loaders/gguf_reader.cpp
  ${CMAKE_SOURCE_DIR}/src/loaders/gguf_writer.cpp
  ${CMAKE_SOURCE_DIR}/src/core/dtype.cpp)
target_link_libraries(raon1_config_test PRIVATE ie_sycl_flags)
target_include_directories(raon1_config_test PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_SOURCE_DIR}/third_party)
target_compile_options(raon1_config_test PRIVATE -UNDEBUG)
add_test(NAME raon1_config_test COMMAND raon1_config_test)
set_tests_properties(raon1_config_test PROPERTIES SKIP_RETURN_CODE 77)
# Raon-1 mini's chat renderer against its own template (jinja2-rendered cases in tests/data/raon1_template_cases.json).
add_executable(raon1_template_test unit/raon1_template_test.cpp)
target_link_libraries(raon1_template_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME raon1_template_test COMMAND raon1_template_test)
# Raon-1 mini's W8A8 / W5A8 grouped expert-down kernel against a host reference (any SYCL device; the CPU device with the
# GPUs hidden and the portable dot build).
add_executable(raon1_down_q8_test unit/raon1_down_q8_test.cpp)
target_link_libraries(raon1_down_q8_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME raon1_down_q8_test COMMAND raon1_down_q8_test)
set_tests_properties(raon1_down_q8_test PROPERTIES SKIP_RETURN_CODE 77)
add_executable(raon1_down_dpas_test unit/raon1_down_dpas_test.cpp)
target_link_libraries(raon1_down_dpas_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME raon1_down_dpas_test COMMAND raon1_down_dpas_test)
set_tests_properties(raon1_down_dpas_test PROPERTIES SKIP_RETURN_CODE 77)

add_executable(glm5_config_test unit/glm5_config_test.cpp)
target_link_libraries(glm5_config_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME glm5_config_test COMMAND glm5_config_test)

add_executable(engine_options_validation_test unit/engine_options_validation_test.cpp)
target_link_libraries(engine_options_validation_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME engine_options_validation_test COMMAND engine_options_validation_test)

add_executable(stop_sequences_test unit/stop_sequences_test.cpp)
target_include_directories(stop_sequences_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME stop_sequences_test COMMAND stop_sequences_test)

add_executable(gpu_count_test unit/gpu_count_test.cpp)
target_link_libraries(gpu_count_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME gpu_count_test COMMAND gpu_count_test)
set_tests_properties(gpu_count_test PROPERTIES SKIP_RETURN_CODE 77)

add_executable(server_controls_test unit/server_controls_test.cpp)
target_link_libraries(server_controls_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME server_controls_test COMMAND server_controls_test)

add_executable(serve_options_test unit/serve_options_test.cpp)
target_link_libraries(serve_options_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME serve_options_test COMMAND serve_options_test)

# Host-only (no GPU): `ie serve --config` layouts, --cards parsing and card numbering (docs/serve_config.md; the doc's
# JSON examples must parse), and the help coverage derived from the parser's source.
add_executable(serve_config_test unit/serve_config_test.cpp)
target_link_libraries(serve_config_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME serve_config_test COMMAND serve_config_test ${CMAKE_SOURCE_DIR}/docs/serve_config.md)
add_executable(cli_help_test unit/cli_help_test.cpp)
target_link_libraries(cli_help_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME cli_help_test
         COMMAND cli_help_test ${CMAKE_SOURCE_DIR}/include/ie/serve_options.hpp ${CMAKE_SOURCE_DIR}/src/cli/main.cpp)
# Host-only (no GPU, no SYCL): `ie supervise` (ie/supervisor.hpp) -- routing, /health aggregation, SSE passthrough and
# shutdown ordering against fake `ie serve` children (this binary re-run with --fake-child), and the per-card locks.
add_executable(supervisor_test unit/supervisor_test.cpp)
target_link_libraries(supervisor_test PRIVATE ie_supervisor)
add_test(NAME supervisor_test COMMAND supervisor_test)
set_tests_properties(supervisor_test PROPERTIES TIMEOUT 300)

# Server admission (bounded wait queue, shutdown, device-fault latch) — host-only.
add_executable(server_admission_test unit/server_admission_test.cpp)
target_link_libraries(server_admission_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME server_admission_test COMMAND server_admission_test)

add_executable(sampling_penalties_test unit/sampling_penalties_test.cpp)
target_link_libraries(sampling_penalties_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME sampling_penalties_test COMMAND sampling_penalties_test)
set_tests_properties(sampling_penalties_test PROPERTIES SKIP_RETURN_CODE 77)

# VRAM planner hard gate Task 2: pure should_block_oom predicate (refuse an
# over-budget, non-forced load unless IE_ALLOW_OOM). Host-only (no GPU, no GGUF)
# — links ie_core for the symbol, same pattern as preflight_test.
add_executable(memory_plan_gate_test unit/memory_plan_gate_test.cpp)
target_link_libraries(memory_plan_gate_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME memory_plan_gate_test COMMAND memory_plan_gate_test)

# Increment-2 universal loader: bit-exact KAT for the host reference dequant of
# Q4_1/Q5_0/Q5_1/Q2_K/Q3_K vs ggml's own golden output. Standalone / header-only
# — needs only ie/dequant_ref.hpp + the sibling dequant_fixtures.inc, so it does
# NOT link ie_core/ie_sycl_flags (no SYCL, fast CPU-only build). CI-safe.
add_executable(dequant_ref_test unit/dequant_ref_test.cpp)
target_include_directories(dequant_ref_test PRIVATE
  ${CMAKE_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/unit)
add_test(NAME dequant_ref_test COMMAND dequant_ref_test)

# DeepSeek-V4-Flash Milestone 0: detect_arch + read_deepseek4_config against the
# real GGUF's metadata-only shard 1 (5 MB, 0 tensors). Host-only (mmap header
# parse, no GPU); skips with exit 0 if the model is absent, like model_config_test.
add_executable(deepseek4_config_test unit/deepseek4_config_test.cpp)
target_link_libraries(deepseek4_config_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_config_test COMMAND deepseek4_config_test)

add_executable(inkling_shortconv_test unit/inkling_shortconv_test.cpp)
target_link_libraries(inkling_shortconv_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME inkling_shortconv_test COMMAND inkling_shortconv_test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(laguna_ops_test unit/laguna_ops_test.cpp)
target_link_libraries(laguna_ops_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME laguna_ops_test COMMAND laguna_ops_test WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(laguna_manifest_test unit/laguna_manifest_test.cpp)
target_link_libraries(laguna_manifest_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME laguna_manifest_test COMMAND laguna_manifest_test)

add_executable(laguna_config_test unit/laguna_config_test.cpp)
target_link_libraries(laguna_config_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME laguna_config_test COMMAND laguna_config_test)

add_executable(inkling_load_test unit/inkling_load_test.cpp)
target_link_libraries(inkling_load_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME inkling_load_test COMMAND inkling_load_test)

add_executable(inkling_layer_test unit/inkling_layer_test.cpp)
target_link_libraries(inkling_layer_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME inkling_layer_test COMMAND inkling_layer_test WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(inkling_manifest_test unit/inkling_manifest_test.cpp)
target_link_libraries(inkling_manifest_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME inkling_manifest_test COMMAND inkling_manifest_test)

add_executable(inkling_config_test unit/inkling_config_test.cpp)
target_link_libraries(inkling_config_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME inkling_config_test COMMAND inkling_config_test)

# Inkling 2 Mini phase-1 ops vs the numpy reference (fixtures: scripts/inkling2/gen_ops_fixtures.py); needs one GPU
add_executable(inkling2_ops_test unit/inkling2_ops_test.cpp)
target_link_libraries(inkling2_ops_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME inkling2_ops_test COMMAND inkling2_ops_test)

# GgufReader must leave kernel readahead ON over every shard mapping: MADV_RANDOM
# zeroes the VMA's ra_pages and turns each mmap fault into one blocking 4 KiB
# read, which is wrong for both the sequential header walk and the whole-tensor
# streaming every loader does. Asserts on VmFlags (exact, never timing); the
# throughput lines it prints are diagnostics only. Host-only, skips if absent.
add_executable(gguf_madvise_test unit/gguf_madvise_test.cpp)
target_link_libraries(gguf_madvise_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME gguf_madvise_test COMMAND gguf_madvise_test)

# DeepSeek-V4-Flash Phase 1: DeepSeek4Model::load() binds all 1328 tensors of the
# real 4-shard GGUF (opens shard 1; the reader merges 2-4). Host-only (mmap header
# parse, no tensor bytes read, no GPU); skips with exit 0 if the model is absent.
add_executable(deepseek4_model_test unit/deepseek4_model_test.cpp)
target_link_libraries(deepseek4_model_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_model_test COMMAND deepseek4_model_test)

# Integration test: requires daily-driver GGUF + B70 GPU.
# NOT registered with add_test (model-dependent).
# Run manually: ./build/tests/engine_generate_test
add_executable(engine_generate_test integration/engine_generate_test.cpp)
target_link_libraries(engine_generate_test PRIVATE ie_core ie_sycl_flags)

# Phase 5 gate: expert streaming (pinned arena, per-card slot cache, transfer
# queue, measured overlap) + the forward-assembly primitives vs the parity2
# blobs.  §1-§3 need no model file; §4 needs $DS4_PARITY2_DIR and FAILS LOUDLY
# if it is absent (a vanished blob dir must never look like a green pass);
# §5 reports honestly on the real 128 GB GGUF.
add_executable(deepseek4_forward_test unit/deepseek4_forward_test.cpp)
target_link_libraries(deepseek4_forward_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_forward_test COMMAND deepseek4_forward_test)

# Tiered VRAM/host residency: an expert held permanently in the VRAM arena must
# NOT also keep a pinned host copy (docs/deepseek4/33 §2.2).  §1-§3 are pure
# arithmetic over the REAL tensor tables of both quants (mmap header parse, no
# weight byte read, no GPU) and degrade to a loud SKIP if a model is absent;
# §4-§6 allocate ~35 MB pinned host + ~2 MB device.  It never loads a model.
add_executable(deepseek4_residency_test unit/deepseek4_residency_test.cpp)
target_link_libraries(deepseek4_residency_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_residency_test COMMAND deepseek4_residency_test)

# qwen4exp vision tower CPU reference vs numpy golden oracle (P1 gate,
# docs/qwen4/16_vision_port.md). Needs IE_VIS_GOLDEN; skips without it.
add_executable(qwen4_vision_cpu_test unit/qwen4_vision_cpu_test.cpp)
target_link_libraries(qwen4_vision_cpu_test PRIVATE ie_core)
add_test(NAME qwen4_vision_cpu_test COMMAND qwen4_vision_cpu_test)

# P4 B45 (host-only, no GPU): the vision position builder (text-only identity, the HF get_rope_index contract, the
# per-piece slice) and the splice ranges the 27B split shares with Flash-Next (include/ie/qwen4_vision.hpp).
add_executable(qwen_vision_pos_test unit/qwen_vision_pos_test.cpp)
target_link_libraries(qwen_vision_pos_test PRIVATE ie_core)
add_test(NAME qwen_vision_pos_test COMMAND qwen_vision_pos_test)

# P4 B45 (3) (host-only, no SYCL): /props "prompt_cache_slots" per arch (include/ie/prompt_cache_slots.hpp).
add_executable(prompt_cache_slots_test unit/prompt_cache_slots_test.cpp)
target_include_directories(prompt_cache_slots_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME prompt_cache_slots_test COMMAND prompt_cache_slots_test)

# Deep teardown and failed host insertion use the production cache trie helpers.
add_executable(fleet_cache_trie_test unit/fleet_cache_trie_test.cpp)
target_include_directories(fleet_cache_trie_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME fleet_cache_trie_test COMMAND fleet_cache_trie_test)

# Allocation-free per-card admission boundary (no SYCL, GPU, or model).
add_executable(fleet_cache_budget_test unit/fleet_cache_budget_test.cpp)
target_include_directories(fleet_cache_budget_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME fleet_cache_budget_test COMMAND fleet_cache_budget_test)

# 3-stream interleaved M-RoPE kernel (vision): text bit-identity + host-ref parity.
add_executable(rope_imrope3_test unit/rope_imrope3_test.cpp)
target_link_libraries(rope_imrope3_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME rope_imrope3_test COMMAND rope_imrope3_test)

# qwen4exp vision tower GPU path vs CPU reference (P3 gate).
add_executable(qwen4_vision_gpu_test unit/qwen4_vision_gpu_test.cpp)
target_link_libraries(qwen4_vision_gpu_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME qwen4_vision_gpu_test COMMAND qwen4_vision_gpu_test)

# DeepSeek-V4-Flash-Vision-Exp tower + aligner + block layout vs the numpy
# oracle golden (P2 gate, docs/deepseek4/70_VISION_EXP_PORT_PLAN.md). Needs
# IE_DS4_VIS_GOLDEN; skips without it.
add_executable(ds4_vision_gpu_test unit/ds4_vision_gpu_test.cpp)
target_link_libraries(ds4_vision_gpu_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME ds4_vision_gpu_test COMMAND ds4_vision_gpu_test)

# B70 KDA register tuning: exact output/state, OOO dependencies and shape errors.
add_executable(kda_recurrence_test unit/kda_recurrence_test.cpp)
target_link_libraries(kda_recurrence_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME kda_recurrence_test COMMAND kda_recurrence_test)
set_tests_properties(kda_recurrence_test PROPERTIES SKIP_RETURN_CODE 77)
add_executable(kda_recurrence_rows_test unit/kda_recurrence_rows_test.cpp)
target_link_libraries(kda_recurrence_rows_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME kda_recurrence_rows_test COMMAND kda_recurrence_rows_test)
add_executable(q4k_grouped_dual_fixed_test unit/q4k_grouped_dual_fixed_test.cpp)
target_link_libraries(q4k_grouped_dual_fixed_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME q4k_grouped_dual_fixed_test COMMAND q4k_grouped_dual_fixed_test)
add_executable(raon1_gateup_bench unit/raon1_gateup_bench.cpp)   # timing only (no add_test)
target_link_libraries(raon1_gateup_bench PRIVATE ie_core ie_sycl_flags)

# Shape-specialized indexer sort: exact causal/padding/tie behavior on both B70s.
add_executable(indexer_topk_test unit/indexer_topk_test.cpp)
target_link_libraries(indexer_topk_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME indexer_topk_test COMMAND indexer_topk_test)
set_tests_properties(indexer_topk_test PROPERTIES SKIP_RETURN_CODE 77)

add_executable(deepseek4_xmx_boundary_test unit/deepseek4_xmx_boundary_test.cpp)
target_link_libraries(deepseek4_xmx_boundary_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_xmx_boundary_test COMMAND deepseek4_xmx_boundary_test)
add_test(NAME deepseek4_xmx_boundary_fallback_test COMMAND deepseek4_xmx_boundary_test)
set_tests_properties(deepseek4_xmx_boundary_fallback_test PROPERTIES ENVIRONMENT "IE_DS4_EXPERT_XMX_FUSED=0")
set_tests_properties(deepseek4_xmx_boundary_test PROPERTIES ENVIRONMENT "IE_DS4_EXPERT_XMX_FUSED=1")

add_executable(deepseek4_rope_test unit/deepseek4_rope_test.cpp)
target_link_libraries(deepseek4_rope_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_rope_test COMMAND deepseek4_rope_test)

add_executable(deepseek4_attn_xmx_prep_test unit/deepseek4_attn_xmx_prep_test.cpp)
target_link_libraries(deepseek4_attn_xmx_prep_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_attn_xmx_prep_test COMMAND deepseek4_attn_xmx_prep_test)

add_executable(deepseek4_rms_reuse_test unit/deepseek4_rms_reuse_test.cpp)
target_link_libraries(deepseek4_rms_reuse_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_rms_reuse_test COMMAND deepseek4_rms_reuse_test)

add_executable(quantize_q8_1_test unit/quantize_q8_1_test.cpp)
target_link_libraries(quantize_q8_1_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME quantize_q8_1_test COMMAND quantize_q8_1_test)

add_executable(deepseek4_q8_dequant_test unit/deepseek4_q8_dequant_test.cpp)
target_link_libraries(deepseek4_q8_dequant_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_q8_dequant_test COMMAND deepseek4_q8_dequant_test)

add_executable(deepseek4_moe_movement_test unit/deepseek4_moe_movement_test.cpp)
target_link_libraries(deepseek4_moe_movement_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_moe_movement_test COMMAND deepseek4_moe_movement_test)

# Qwen partial/M-RoPE and GLM KDA gate: exact baseline, OOO events, guards.
add_executable(qwen_glm_kernel_test unit/qwen_glm_kernel_test.cpp)
target_link_libraries(qwen_glm_kernel_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME qwen_glm_kernel_test COMMAND qwen_glm_kernel_test)
add_test(NAME conv1d_empty_dependency_test COMMAND qwen_glm_kernel_test empty)

add_executable(conv1d_f32_test unit/conv1d_f32_test.cpp)
target_link_libraries(conv1d_f32_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME conv1d_f32_test COMMAND conv1d_f32_test)

add_executable(kda_norm_test unit/kda_norm_test.cpp)
target_link_libraries(kda_norm_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME kda_norm_test COMMAND kda_norm_test)

add_executable(dn_prepare_test unit/dn_prepare_test.cpp)
target_link_libraries(dn_prepare_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME dn_prepare_test COMMAND dn_prepare_test)

add_executable(kernel_movement_test unit/kernel_movement_test.cpp)
target_link_libraries(kernel_movement_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME kernel_movement_test COMMAND kernel_movement_test)

# Host-only: the Q8_0 -> F32 layout contract behind bind_f32_src (2026-09-11).
add_executable(deepseek4_q8_f32_bind_test unit/deepseek4_q8_f32_bind_test.cpp)
target_link_libraries(deepseek4_q8_f32_bind_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_q8_f32_bind_test COMMAND deepseek4_q8_f32_bind_test)

# Host-only: the dense-weight placement policy (kAuto / kKeepWide / kWideF16).
add_executable(deepseek4_dense_route_test unit/deepseek4_dense_route_test.cpp)
target_link_libraries(deepseek4_dense_route_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME deepseek4_dense_route_test COMMAND deepseek4_dense_route_test)

# Host-only (no GPU): OCP FP8 E4M3 / E8M0 element decoders vs torch goldens, all 256
# codes each. Closes the coverage gap the Phase 2 gate found in the V4.1 dense dequant.
add_executable(fp8_decode_test unit/fp8_decode_test.cpp)
target_link_libraries(fp8_decode_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME fp8_decode_test COMMAND fp8_decode_test)

# V4.1 mHC coefficient math vs the engine own ds4_hyper_connection: the duplicated
# Sinkhorn in deepseek41_ops.cpp must not drift from the V4 kernel. Needs a GPU; SKIPs (77) without.
add_executable(ds41_hc_parity_test unit/ds41_hc_parity_test.cpp)
target_link_libraries(ds41_hc_parity_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME ds41_hc_parity_test COMMAND ds41_hc_parity_test)
set_tests_properties(ds41_hc_parity_test PROPERTIES SKIP_RETURN_CODE 77)

# Host-only: the V4.1 three-tier expert residency planner (VRAM / pinned RAM / mmap).
add_executable(ds41_residency_plan_test unit/ds41_residency_plan_test.cpp)
target_link_libraries(ds41_residency_plan_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME ds41_residency_plan_test COMMAND ds41_residency_plan_test)

# MiMo-V2.6 P1 (docs/mimo26/00_PORT_PLAN.md): config parse, bind over the real checkpoint, host dequant vs the llama.cpp
# converter's and gguf-py's values (tools/mimo26/ref_dump.py). SKIPs (77) without the checkpoint or the reference dump.
add_executable(mimo26_model_test unit/mimo26_model_test.cpp)
target_link_libraries(mimo26_model_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME mimo26_model_test COMMAND mimo26_model_test)
set_tests_properties(mimo26_model_test PROPERTIES SKIP_RETURN_CODE 77)
# MiMo-V2.6 P2 kernels vs host references (attention with K 192 / V 128, sinks, window). Needs a GPU; SKIPs (77) without.
# The host sampler shared by DeepSeek-V4.1 and MiMo-V2.6: the nucleus-first sample_row vs the full sort it replaced. CPU only.
add_executable(ds41_sampler_test unit/ds41_sampler_test.cpp)
target_link_libraries(ds41_sampler_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME ds41_sampler_test COMMAND ds41_sampler_test)
# P4 B6b (docs/deepseek41/P4_B6B_SERVE.md): Ds41Generator::plan_prefill -- run()'s inline plan it replaced, and every plan
# admissible step by step in the lane pipe. CPU only.
add_executable(ds41_prefill_plan_test unit/ds41_prefill_plan_test.cpp)
target_link_libraries(ds41_prefill_plan_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME ds41_prefill_plan_test COMMAND ds41_prefill_plan_test)
# Host-only (no GPU, no SYCL): the V4.1 serving rules at --parallel > 1 (include/ie/ds41_serve_rules.hpp, P4 B6b) -- the lane
# choice (MiMo B4's reply room + the continuation preference) and the reply budget. Does NOT link ie_core.
# 2026-11-05: the hugetlb pool report the V4.1 staging tier prints with its WARNING (who holds the pool)
add_executable(hugetlb_pool_test unit/hugetlb_pool_test.cpp)
target_include_directories(hugetlb_pool_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME hugetlb_pool_test COMMAND hugetlb_pool_test)

add_executable(ds41_serve_rules_test unit/ds41_serve_rules_test.cpp)
target_include_directories(ds41_serve_rules_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME ds41_serve_rules_test COMMAND ds41_serve_rules_test)
# ie_vitals (docs/mimo26/IE_VITALS.md): sampler entropy / margin vs hand values, the pick unchanged, the window JSON, the parser. CPU only.
add_executable(ie_vitals_test unit/ie_vitals_test.cpp)
target_link_libraries(ie_vitals_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME ie_vitals_test COMMAND ie_vitals_test)
add_executable(mimo26_ops_test unit/mimo26_ops_test.cpp)
target_link_libraries(mimo26_ops_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME mimo26_ops_test COMMAND mimo26_ops_test)
set_tests_properties(mimo26_ops_test PROPERTIES SKIP_RETURN_CODE 77)
# MiMo-V2.6 P4 B3 (docs/mimo26/P4_B3_ROWS.md): batch invariance of a row-batched decode step's shared ops -- M rows vs 1 row, row
# by row (RMSNorm, FP8 GEMV, router, the tier's per-row expert jobs + scatter bit-identical; the oneDNN o-proj / head reported).
# Needs an Arc GPU: SKIPs (77) without.
add_executable(mimo26_rows_test unit/mimo26_rows_test.cpp)
target_link_libraries(mimo26_rows_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME mimo26_rows_test COMMAND mimo26_rows_test)
set_tests_properties(mimo26_rows_test PROPERTIES SKIP_RETURN_CODE 77)
# Host-only (no GPU, no SYCL): MiMo-V2.6 serving rules (docs/mimo26/P7_FIX64_FIX70.md) -- the host slots' ring runs, servable
# prefix, continuation test and admission policy (#70), and the drafter's fp16 range check (#64). Self-contained TU + the
# rules' source; does NOT link ie_core.
add_executable(mimo26_host_rules_test
  unit/mimo26_host_rules_test.cpp
  ${CMAKE_SOURCE_DIR}/src/model/mimo26_host_rules.cpp)
target_include_directories(mimo26_host_rules_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME mimo26_host_rules_test COMMAND mimo26_host_rules_test)
# Host-only (no GPU, no SYCL): MiMo-V2.6 lanes (P4 B1, include/ie/mimo26_lanes.hpp) -- per-lane VRAM arithmetic and the fit
# refusal, the commit rule, admission and the serial round robin with a mid-run finish / re-admit. Does NOT link ie_core.
add_executable(mimo26_lanes_test
  unit/mimo26_lanes_test.cpp
  ${CMAKE_SOURCE_DIR}/src/model/mimo26_lanes.cpp)
target_include_directories(mimo26_lanes_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME mimo26_lanes_test COMMAND mimo26_lanes_test)
# Host-only (no GPU, no SYCL): #48 (docs/deepseek41/103) -- the V4.1 disk prompt cache key (the derivation) and its input
# list (every listed file exists, the list is closed under #include, and -- nm over ie_core's objects -- every function a
# listed source calls is defined in a listed or a named-unlisted source). Self-contained TU + the key's source; the
# repository root, the list and ie_core's objects are its arguments (it does not link ie_core, but needs it built).
add_executable(ds41_prefix_key_test
  unit/ds41_prefix_key_test.cpp
  ${CMAKE_SOURCE_DIR}/src/model/deepseek41_prefix_key.cpp)
target_include_directories(ds41_prefix_key_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_dependencies(ds41_prefix_key_test ie_core)
add_test(NAME ds41_prefix_key_test
         COMMAND ds41_prefix_key_test ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/src/model/deepseek41_numerics_inputs.txt
                 --objects $<TARGET_OBJECTS:ie_core>
         COMMAND_EXPAND_LISTS)
# Host-only (no GPU, no SYCL): #29 (docs/server_idle_spin_watchdog_2026-09-24.md) -- the idle-spin watchdog's detector on
# fake samples, its /proc readers against a thread it spins, and its report line. Self-contained TU + the watchdog's source.
find_package(Threads REQUIRED)
add_executable(idle_spin_test
  unit/idle_spin_test.cpp
  ${CMAKE_SOURCE_DIR}/src/server/idle_spin.cpp)
target_include_directories(idle_spin_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(idle_spin_test PRIVATE Threads::Threads)
add_test(NAME idle_spin_test COMMAND idle_spin_test)

# 2026-11-08: read_qwen35moe_config -- the owner's 35B-A3B files read back QwenConfig's defaults exactly (header parse, no
# GPU; absent files skip). See tests/unit/qwen35moe_config_test.cpp.
add_executable(qwen35moe_config_test unit/qwen35moe_config_test.cpp)
target_link_libraries(qwen35moe_config_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME qwen35moe_config_test COMMAND qwen35moe_config_test)

# 2026-11-10: the request lanes' restart points -- the record / slot rules (host-only). See include/ie/q4e_lane_ladder.hpp.
add_executable(q4e_lane_ladder_test unit/q4e_lane_ladder_test.cpp)
target_include_directories(q4e_lane_ladder_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME q4e_lane_ladder_test COMMAND q4e_lane_ladder_test)

# Host-only: Flash-Next prefill wave boundaries and refill fences (no ie_core / SYCL dependency).
add_executable(qwen4exp_prefill_wave_test unit/qwen4exp_prefill_wave_test.cpp)
target_include_directories(qwen4exp_prefill_wave_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_options(qwen4exp_prefill_wave_test PRIVATE -UNDEBUG)
add_test(NAME qwen4exp_prefill_wave_test COMMAND qwen4exp_prefill_wave_test)

# 2026-11-10 (known_bugs 51): ie::moe_router on every router shape against a host reference (GPU).
add_executable(moe_router_any_test unit/moe_router_any_test.cpp)
target_link_libraries(moe_router_any_test PRIVATE ie_core ie_sycl_flags)
add_test(NAME moe_router_any_test COMMAND moe_router_any_test)
