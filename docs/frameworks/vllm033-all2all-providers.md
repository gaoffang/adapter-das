# vLLM 0.33 all-to-all 平台注册桥

Adapter 提供不导入框架的 `bridges/vllm_all2all.py` 注册表；Plugin 提供实际
manager 与 communicator 的 dotted class path。通过 Core 已有的
`Platform.get_device_communicator_cls()` 接线，不增加或写回 Core API。

- 同名同 owner 重复注册幂等；不同 owner、非 dotted 路径拒绝。
- 只查询当前配置显式选择的 backend；未注册后端保持官方平台分派。
- manager 的构造、容量、HT/LL 路由与具体算子属于 Plugin，不属于本桥。
- 不在平台注册时导入 Torch、vLLM、DeepEP，保留 worker 的设备选择顺序。

此桥用于 DeepSeek-V4-Flash-0731 Channel-FP8 的 gfx938 TP1/DP8/EP 组合。
它是 v0.33 接口接线，不是直接移植某个旧 patch。旧 DeepEP auto 来源为 Plugin
`1228d9e6c37ab883d8c2e30f072c9bc9cdcabe0e`，传输特性在 Plugin 单独提交。

2026-12-12 nmz10 组合验证：原参数服务、默认 Graph 和功能探针通过；同协议
HumanEval：28 为 156/164，33 为 158/164。注册表 CPU 契约不能单独代替这组
整模证据，也不代表其他 backend、硬件或并行拓扑已验证。
