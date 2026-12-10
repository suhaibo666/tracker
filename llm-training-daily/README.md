# LLM 技术进展日报

每日自动生成的大模型领域进展汇总，覆盖模型与技术报告、预训练与架构、后训练、推理与服务、工业开源项目、评估及硬件软件协同。

文件命名：`llm-training-daily-YYYY-MM-DD.md`

## 日报索引

| 日期 | 日报 | 说明 |
|---|---|---|
| 2026-12-10 | [查看日报](llm-training-daily-2026-12-10.md) | Nex权重与Atlas报告；循环／低精度证据、训练恢复及缓存与同步正确性 |
| 2026-12-09 | [查看日报](llm-training-daily-2026-12-09.md) | 开放模型与预训练新证据；批不变／缓存正确性、正式版本与性能分母复核 |
| 2026-12-08 | [查看日报](llm-training-daily-2026-12-08.md) | Beam2预训练与Cohere2；状态分层、蒸馏批量、训练显存及训推正确性边界 |
| 2026-12-07 | [查看日报](llm-training-daily-2026-12-07.md) | 混合架构与开放工件补录；训推数值修复、动态缓存/并行及复现负对照 |
| 2026-12-05 | [查看日报](llm-training-daily-2026-12-05.md) | Qwen4与开放训练工件；流/投机/KV新证据、SGL1.0及训推正确性 |
| 2026-12-04 | [查看日报](llm-training-daily-2026-12-04.md) | M4系统报告与空间/语音新工件；持续RL调度、DeepInfer补录、缓存正确性及性能代价 |
| 2026-12-03 | [查看日报](llm-training-daily-2026-12-03.md) | Gemini实时与网页RL新工件；预训练数据、训推对齐、缓存/同步正确性及评估噪声 |
| 2026-12-02 | [查看日报](llm-training-daily-2026-12-02.md) | Ergo许可与未合入集成；搜索RL、共享KV、FP4反向、冷页及跨后端正确性 |
| 2026-12-01 | [查看日报](llm-training-daily-2026-12-01.md) | Olmicro训练工件、单卡RL与训推一致性；多模态、Neuron正式版及工程负结果 |
| 2026-11-30 | [查看日报](llm-training-daily-2026-11-30.md) | 回放蒸馏与失败边界补录；窄矩阵推理、投机状态与静默梯度正确性 |
| 2026-11-29 | [查看日报](llm-training-daily-2026-11-29.md) | MoLT成本边界、医疗与音视频新工件；完整batch后训、容量换吞吐及评估修订 |
| 2026-11-28 | [查看日报](llm-training-daily-2026-11-28.md) | GigaChat4系统报告；SFT选参、DFly2与分片权重同步、弹性EP及多后端正确性 |
| 2026-11-27 | [查看日报](llm-training-daily-2026-11-27.md) | 续查26日缺档；循环与MTP证据、模型补录、CPU入站瓶颈和缓存/低精度正确性 |
| 2026-11-25 | [查看日报](llm-training-daily-2026-11-25.md) | ERNIE/Raon/Bonsai新工件；循环与Muon成本证据、批不变训推、AtomRL和缓存正确性 |
| 2026-11-24 | [查看日报](llm-training-daily-2026-11-24.md) | GLM循环与新权重；预训练和后训练证据、长上下文检索、CPU卸载及缓存正确性 |
| 2026-11-23 | [查看日报](llm-training-daily-2026-11-23.md) | 预训练损失与新医疗权重；Agent训练证据、通信重叠和缓存/低精度正确性 |
| 2026-11-22 | [查看日报](llm-training-daily-2026-11-22.md) | Munin开放后训练与奖励边界；MegaUlysses、TPU路由、量化与缓存正确性、论文补录 |
| 2026-11-21 | [查看日报](llm-training-daily-2026-11-21.md) | Inkling循环模型与WeMM视频工件；训推权重、KV及低精度正确性和TRT1.3迁移 |
| 2026-11-20 | [查看日报](llm-training-daily-2026-11-20.md) | Olala混合架构与评测预算纠正；MCore0.20.1、激活卸载、投机与固件正确性 |
| 2026-11-19 | [查看日报](llm-training-daily-2026-11-19.md) | Gemini Neon 与 DaisyRose、异步RL及预训练证据；ROCm10.2、缓存正确性和接口更正 |
| 2026-11-18 | [查看日报](llm-training-daily-2026-11-18.md) | GPT‑6.2、SenseNova 与 Hy4 Flash，TPU Zero-TIM、训推权重同步及 KV 生命周期 |
| 2026-11-17 | [查看日报](llm-training-daily-2026-11-17.md) | Qwen4-Max 架构披露、MLPerf Agentic RL、MTP 归一化与推理状态修复 |
| 2026-11-15 | [查看日报](llm-training-daily-2026-11-15.md) | Lara 多语基座与 Decider 抽取；RDMA 权重同步、稀疏更新及端侧和异构推理 |
| 2026-11-14 | [查看日报](llm-training-daily-2026-11-14.md) | Duo 与 ZONOS3 报告、反馈预训练与量化对照；llama.cpp 1.0、训练正确性与 NCCL 拆分 |
| 2026-11-13 | [查看日报](llm-training-daily-2026-11-13.md) | Inkling开放权重与Hydrogen；低精度训练证据、KV生命周期和多后端正确性 |
| 2026-11-12 | [查看日报](llm-training-daily-2026-11-12.md) | Qwen4-Max 与文心 Flash、投机和长上下文证据、训推一致性与 Neuron 修复 |
| 2026-11-11 | [查看日报](llm-training-daily-2026-11-11.md) | Gemini 4 Carbon 与 H3-Image、801 预训练、TPU/ROCm 大内核与低精度训推 |
| 2026-11-10 | [查看日报](llm-training-daily-2026-11-10.md) | Claude 5.2 与 LongCat 权重核验、TPU Sync、NCCL 正确性及统一 KV |
| 2026-11-09 | [查看日报](llm-training-daily-2026-11-09.md) | DSpine 权重与评估口径，Megatron/DeepSpeed 训推改动及昇腾故障追踪 |
| 2026-11-08 | [查看日报](llm-training-daily-2026-11-08.md) | Beam 训练报告与 Qwen 模板更新、vLLM Runner V1 移除和 NVMe 正确性 |
| 2026-11-07 | [查看日报](llm-training-daily-2026-11-07.md) | Cola2 权重与异步 RL；长上下文 KV、低精度正确性及 CANN 补录 |
| 2026-11-06 | [查看日报](llm-training-daily-2026-11-06.md) | ERNIE 基座与 Inkling 训练披露；TPU 线性注意力、KV 正确性和 vLLM 工件补录 |
| 2026-11-05 | [查看日报](llm-training-daily-2026-11-05.md) | Kimi 权重与 Ripple 报告；训推对齐、FlashInfer/CUDA 升级及关键更正 |
| 2026-11-04 | [查看日报](llm-training-daily-2026-11-04.md) | NorthCUA/Hydrogen与优化器证据；训推精度、KV生命周期及评估方法 |
| 2026-11-03 | [查看日报](llm-training-daily-2026-11-03.md) | Mistral/LongCat技术报告；训推数值一致性、长上下文与状态管理、关键正确性修复 |
| 2026-11-02 | [查看日报](llm-training-daily-2026-11-02.md) | MFSDP/TP交叉熵与量化新工件；阶段推理策略、确定性及评测退步 |
| 2026-11-01 | [查看日报](llm-training-daily-2026-11-01.md) | 训练精度与图资源寿命；KV正确性、低并发推理及工件口径更正 |
| 2026-10-31 | [查看日报](llm-training-daily-2026-10-31.md) | 循环/语音/电脑操作新工件；预训练基线纠偏与KV、低精度及训练正确性 |
| 2026-10-30 | [查看日报](llm-training-daily-2026-10-30.md) | Mistral Large4/MCore0.20；ParaTTT/TIDE与后训练证据、KV及低精度正确性 |
| 2026-10-29 | [查看日报](llm-training-daily-2026-10-29.md) | PyTorch2.15/TorchTitan0.4发布；优化器与训推同步、低精度/KV正确性及报告新证据 |
| 2026-10-28 | [查看日报](llm-training-daily-2026-10-28.md) | LFM3/Ling新工件；低精度训练、KV/投机正确性与Triton3.9迁移边界 |
| 2026-10-27 | [查看日报](llm-training-daily-2026-10-27.md) | Recycler/ALTO与长上下文；模型工件、异步RL/KV正确性及版本证据更正 |
| 2026-10-25 | [查看日报](llm-training-daily-2026-10-25.md) | Kimi后训练与权重边界；Dolci污染披露、KV/通信正确性与论文补录 |
| 2026-10-24 | [查看日报](llm-training-daily-2026-10-24.md) | Bolt E4B纯RL与多模态工件；训练显存、低精度/KV正确性及论文补录 |
| 2026-10-23 | [查看日报](llm-training-daily-2026-10-23.md) | MiniMax权重/IQuest报告；KV与权重寿命修复、低精度边界和形式验证 |
| 2026-10-22 | [查看日报](llm-training-daily-2026-10-22.md) | Youtu/Flint新权重、KV生命周期修复；长训与低精度边界、Tokenizer版本纠正 |
| 2026-10-21 | [查看日报](llm-training-daily-2026-10-21.md) | TorchTPU/llm-d1.0、MemT与Glimmer报告；KV正确性、蒸馏和评测纠偏 |
| 2026-10-20 | [查看日报](llm-training-daily-2026-10-20.md) | M3.1 Flash/Mercury3、Neuron原生PyTorch；训推系统与有损投机边界 |
| 2026-10-18 | [查看日报](llm-training-daily-2026-10-18.md) | DeepSeek1017权重与评测边界；KV/专家scale修复、MoE与异构训练补录 |
| 2026-10-17 | [查看日报](llm-training-daily-2026-10-17.md) | Dory循环与低精度预训、Beam权重兑现、Hy-Memory；RL效率边界与工程正确性 |
| 2026-10-16 | [查看日报](llm-training-daily-2026-10-16.md) | Muse Spark Open与Nemotron新报告；预训练、后训练负面结果及核心工程正确性 |
| 2026-10-15 | [查看日报](llm-training-daily-2026-10-15.md) | 续扫与72小时查漏；模型工件、数值正确性、KV生命周期及预训练研究 |
| 2026-10-14 | [查看日报](llm-training-daily-2026-10-14.md) | 手动首跑；补查10月8日以来进展，附来源覆盖与缺口 |
| 2026-10-08 | [查看日报](llm-training-daily-2026-10-08.md) | 历史归档 |
| 2026-10-07 | [查看日报](llm-training-daily-2026-10-07.md) | 历史归档 |
| 2026-10-06 | [查看日报](llm-training-daily-2026-10-06.md) | 历史归档 |
| 2026-10-02 | [查看日报](llm-training-daily-2026-10-02.md) | 历史归档 |
| 2026-09-24 | [查看日报](llm-training-daily-2026-09-24.md) | 历史归档 |
| 2026-09-23 | [查看日报](llm-training-daily-2026-09-23.md) | 历史归档 |
| 2026-09-02 | [查看日报](llm-training-daily-2026-09-02.md) | 历史归档 |
| 2026-08-28 | [查看日报](llm-training-daily-2026-08-28.md) | 历史归档 |
| 2026-08-27 | [查看日报](llm-training-daily-2026-08-27.md) | 历史归档 |

## 阅读说明

日报正文注明实际扫描窗口、补录日期、版本与原始来源。论文、厂商测试和开源 PR 的结论均保留实验条件；“已合入 main”不等于已经正式发版。


