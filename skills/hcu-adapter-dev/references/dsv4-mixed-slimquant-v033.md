# V4 mixed SlimQuant local qualification

Target: DeepSeek-V4-Flash-0731-W4A8-INT4-Channel-Attn-W8A8-INT8-Channel,
BW1100/gfx938, TP1/DP8/EP8, DeepEP auto, DeepGEMM, sparse MLA,
FP8 E4M3 KV, probabilistic DSpark5 and the original Graph policy.

The Adapter adds an explicit all-to-all manager/communicator registry and a
private V4 C4 native namespace delegation. Preserve foreign owners, group
lifetime and actual gfx938 identity. Do not spoof the global architecture.
Plugin owns checkpoint policy, HIPC packing and capture-mode dispatch.
Core model, routing, loader, scheduler and KV algorithms remain unmodified.

The final combined CPU cohort passes 166 cases with 10 hardware skips, including
21 Adapter registry/indexer cases, 95 mixed/transport/loading contracts and
50 legacy cases. Do not add overlapping earlier run counts. Native HIPC probes
pass four structured cases; a real Core breakable Graph and SharedExperts
state probe passes three changed-input waves. These local-shard probes do not
qualify independent eight-rank transport or broad random-weight coverage.

The original-command target service and main/draft Graph capture pass. Full
HumanEval is 160/164 (97.5610% single-sample Pass@1), zero request errors,
161 stops and three 30000-token caps. All four failures remain scored. Code
execution is isolated, with the official four-second scorer limit. Two equal
initial replies were routed to different DP engines and yielded zero cache
hits; they are not a cold/warm cache qualification. A subsequent original-command
recheck pins two requests to each of ranks0–7: every rank records 1792 hit tokens
and equal final content. Six pairs have different reasoning text, so complete
response byte equality and cache numerical equivalence are not established.
All 64 concurrent global short requests pass; this is not full-length or
per-rank64 concurrency coverage.

Same-checkpoint v0.28 full HumanEval also passes 160/164 (97.5610%), with zero
request errors, 160 stops and four caps. Both runs have identical per-task input
messages/token counts, totaling 26745 input tokens. Task81 improves and task129
regresses; aggregate equality is not per-task or statistical equivalence.
Baseline evidence: `run/baseline-028-20261212_1854`; final functional evidence:
`run/functional-final-20261212_1908`. Services exit under controlled cleanup;
worker grace-period and nanobind warnings remain archived.

This is local model qualification, not a cross-hardware/performance claim.
Do not borrow results from the pure Channel-FP8 V4 model. Project evidence:
`run/qualification-20261212_1854`, `run/shared-state-native-20261212_1855`
and `run/final-cpu-20261212_1924`. The project's `MIGRATION.md` records
frozen base SHAs, source hashes, failure history and subsequent comparison.
Original CLI E4M3 is retained; Core canonicalizes sparse MLA to its dedicated
`fp8_ds_mla` storage. Auto-selected 1048576 context is not a boundary test.

## Ownership, publication and rollback

The C4 indexer feature is implemented in
`hcu_adapter/features/dsa/deepseek_v4_indexer.py`, selected by the existing
`v41_fp8_indexer` bridge only for the matching V4 configuration on actual
gfx938. Native symbol resolution uses a private namespace; unrelated models
and global architecture detection remain unchanged. Focused tests are in
`tests/adapter/test_deepseek_v4_indexer.py`.

The preceding all-to-all registry feature is documented separately in
`vllm033-all2all-registry.md`. These are two feature commits on the single
model branch `port/deepseek-v4-0731-mixed-w4a8-v033`; their tests and Skill
updates travel with their implementations. Use the corresponding branch from
`gaoffang/vllm-plugin-das` for the quantization/activation and HT Graph features.
Core remains at `3e7a4fe40edcd2d4a3a19641c27413612dd3cb0d` without changes.
Source overlay reuses installed native libraries; it is not a native rebuild
or installed-wheel qualification. This implementation and report used AI
assistance. Remote CI and human review are separate publication gates.

Rollback selects the independently preserved base runtime, rather than
pretending this mixed checkpoint is channel FP8. The clean base rejects
`deepep_auto`; rollback is not an alternative validated launch configuration.

## Original launch contract

```bash
export NCCL_GRAPH_MIXING_SUPPORT=1
export VLLM_USE_BREAKABLE_CUDAGRAPH=1
vllm serve hygon/DeepSeek-V4-Flash-0731-W4A8-INT4-Channel-Attn-W8A8-INT8-Channel \
  --trust-remote-code \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":2}' \
  --gpu-memory-utilization 0.85 \
  --data-parallel-size 8 \
  --enable-expert-parallel \
  --distributed-executor-backend mp \
  --tokenizer-mode deepseek_v4 \
  --attention-backend FLASHMLA_SPARSE \
  --all2all-backend deepep_auto \
  --moe-backend deep_gemm \
  --dtype bfloat16 \
  --kv-cache-dtype fp8_e4m3 \
  --block-size 256 \
  --enable-prefix-caching \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic"}' \
  --enable-auto-tool-choice \
  --tool-call-parser deepseek_v4 \
  --reasoning-parser deepseek_v4 \
  --reasoning-config '{"reasoning_parser":"deepseek_v4","reasoning_start_str":"","reasoning_end_str":""}' \
  --default-chat-template-kwargs '{"reasoning_effort":"low"}' \
  --no-async-scheduling \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 64 \
  --max-model-len -1
```
