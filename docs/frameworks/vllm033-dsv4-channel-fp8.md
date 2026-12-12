# DeepSeek-V4-Flash-0731 Channel-FP8：Core 零修改适配

## 范围与职责

仅资格化 nmz10 的 gfx938 / TP1 / DP8 / EP8 / PP1 / PCP1 / DCP1。
Core 固定 `3e7a4fe40edcd2d4a3a19641c27413612dd3cb0d`，源码与工作树保持干净。
Adapter 提供平台注册桥与 C4 委托；DeepEP auto、DSpark 接线及 Channel-FP8
量化选择属于配套 Plugin 的 `adapter_extension`，不是根目录旧包。

- C4 只接 V4 hidden4096、64×128 index heads、top-k512、ratio4、source-owned
  FP8 K、NORMAL packed-cache。保留 Core compressor、cache、metadata、logits 与 top-k。
- 通过既有 V41 reference wrapper 的独立分支接线；非 V4、错误几何及 kill switch
  必须先返回，再读取 V4 专用并行字段，不能改变 HY4/GLM/V41 的构造配置契约。
- 注册独立 `hcu_dsv4_c4_sparse_indexer`；使用既有 `bind_native` 复用 Core 原字节码，
  只在私有函数 globals 委托 NORMAL logits 与二维 reduced profile workspace。
  不替换 Core 函数、全局架构标记，不写回源码，不伪装 gfx942/gfx950。
- compile factor 同时绑定 Adapter C4 源文件及未修改的 Core 算子源文件。
- `HCU_DISABLE_OPS=vllm_sparse_indexer` 保留；构造后切换需重启。

这是 v0.33 接口适配，不机械搬运旧 patch。接线参考相邻候选
`338e7a717056a4e278ee06e051fccb3b6550d37a`，不复制其 TP8 准入。
配套 Plugin 的 28 来源为 `1228d9e6` / `2434b9b6`（DeepEP auto）、
`7a0e4e84`（V4/DSpark scale 加载）、`2f876dd5`（真实 top-k 的 LL cleanup）。

## 2026-12-12 验证

模型工程：`vllm033-DeepSeek-V4-Flash-0731-Channel-FP8-w8a8`，证据位于工程 `run/`。
28 与 33 串行占用原命令要求的八卡，不换 backend、不降 KV 精度、不关闭 Graph。

| 项目 | 结果与证据 |
| --- | --- |
| 组合 CPU | 260 passed、380 subtests passed、4 skipped；`core-zero-20261212/cpu-integrated-final.xml` |
| 相邻 HY4/C4 CPU | 35 passed；`core-zero-20261212/cpu-neighbor-indexers-fixed.xml` |
| C4 GPU | 16 组数值与变输入 Graph 通过；`core-zero-20261212/c4-numeric-graph-2.json` |
| Profile 组件 | 8 行 query scratch 从 2 GiB 到 32 MiB；不是整模峰值；`core-zero-20261212/c4-profile.json` |
| 原参数服务 | Ready、默认 FULL_DECODE_ONLY 主/草稿 Graph、HTTP 生成及功能探针通过；`serve-20261212_142655-379978/` |
| 28 HumanEval | 156/164，95.12%；`baseline-wait-fixed-20261212_1347/service/generation/report.json` |
| 33 HumanEval | 158/164，96.34%；`accuracy-20261212_143749-459856/generation/report.json` |
| 同协议对照 | +2 题、+1.2195 个百分点；`final-serial-20261212_1414/comparison.json` |

协议：完整164题，每题1样本，temperature0、top_p1、seed42、max_tokens30000、并发8、
reasoning_effort=low；数据集 commit `b9453e8f1865df0a0057a1383767caa400acfbcf`。
EvalScope1.15.1 checker 在无网络、无 GPU、非特权只读容器中每题限时4秒评分。
两版 collector、请求、评分器/镜像相同，生成前后源码冻结；不重采样、不删题、不修答案。
33 的 1/76/116/127/134/145 六题思考耗尽预算、无最终代码，全部计失败。
总体高于28基线，但 116/127/134 逐题退步，不把单次分数解释为统计显著改进。

## 原参数复现

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=7200
vllm serve hygon/DeepSeek-V4-Flash-0731-Channel-FP8-w8a8 \
  --trust-remote-code \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":2}' \
  --gpu-memory-utilization 0.85 --data-parallel-size 8 --enable-expert-parallel \
  --distributed-executor-backend mp --tokenizer-mode deepseek_v4 \
  --all2all-backend deepep_auto --moe-backend deep_gemm \
  --kv-cache-dtype fp8_e4m3 --block-size 256 --enable-prefix-caching \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}' \
  --enable-auto-tool-choice --tool-call-parser deepseek_v4 --reasoning-parser deepseek_v4 \
  --reasoning-config '{"reasoning_parser":"deepseek_v4","reasoning_start_str":"","reasoning_end_str":""}' \
  --default-chat-template-kwargs '{"reasoning_effort":"low"}' \
  --max-num-batched-tokens 8192 --max-num-seqs 64 --max-model-len -1
```

本地使用权重镜像映射，测试额外指定 localhost/端口/服务别名，不改变上述模型参数。
精度入口 `bash acc.sh`；两版生成完成后在 nmz10 宿主运行
`bash tool/finalize_humaneval.sh <generation目录>`，再用 `tool/compare_humaneval.py` 对照。
28 基线使用原安装态包，启用其全部三个入口 `hcu,hcu_model,hcu_ops`，不使用33 overlay。

## 验证边界与历史失败

使用源码 Python 和既有 native 二进制；私有 wheel 构建/归属通过，不等于独立安装态
服务或 native 重编译通过。未覆盖其他架构/拓扑、完整依赖解析和1M请求压力测试。
CPU 的4个 skipped 是设备依赖用例，不算 GPU 通过。
历史 pinned-host/UVA OOM 未根因闭环，后续成功不证明已消除；退出仍有 nanobind /
进程清理警告。本轮生成/汇总退出1是缺最终代码，非服务推理崩溃；结束后八卡显存0%。
28 首次启动因漏启用 general 入口而 scale KeyError，不是已证明旧包不支持模型。
此前含 Core 差量或修复前候选分数不替代本表。分析与验证工具使用了 AI 辅助。
