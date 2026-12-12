# vLLM 0.33 explicit all-to-all registry

`hcu_adapter/bridges/vllm_all2all.py` owns framework-free manager and communicator
registrations. `bridges/vllm.py` consults the selected backend in the current
configuration and otherwise delegates to the original platform method.
Registration is explicit and idempotent for the same owner; foreign owners are
not overwritten. The registry does not implement DeepEP or mutate Core files.

Tests: `tests/adapter/test_all2all_registry_cpu.py`. They cover ownership,
invalid names, conflicts and the untouched platform fallback. CPU contracts
alone do not qualify native communication or Graph execution.

The integration consumer is the V4-0731 mixed SlimQuant model branch
`port/deepseek-v4-0731-mixed-w4a8-v033` in `gaoffang/vllm-plugin-das`.
Install the paired Adapter and Plugin sources together. The model-specific
indexer and checkpoint policy are separate features; this registry alone does
not enable that checkpoint.

Integrated validation on nmz10/BW1100/gfx938: original-command DP8/EP8 serving,
main/draft Graph capture, 64 concurrent short requests and full HumanEval
160/164 (97.5610% single-sample Pass@1), matching the v0.28 aggregate score.
Evidence lives in the model project's `run/qualification-20261212_1854`,
`run/functional-final-20261212_1908` and `run/final-cpu-20261212_1924`.
The combined cohort passes 166 tests with 10 hardware skips; these are shared
integration results, not an isolated registry performance qualification.
