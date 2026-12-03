# LLM 技术动态日报 · 2026-12-03

> 时区 **Asia/Shanghai（UTC+8）**。主扫描窗口 **(2026-12-02 08:56:59, 2026-12-03 08:58:53]**；回溯72小时至 **2026-11-29 08:56:59**，继续保留全部更早未完成区间。实际生成 **2026-12-03T09:23:40+08:00**。已先核本地日报、持久化记录及GitHub `tracker/main@f6eb36e0c477`：上期正文与本地逐字一致，索引核对通过，待上传队列为空。**主截止是下轮发现续扫位置，不是完整语义覆盖水位。** HardwareDx官方页面于09:00:18发布，晚于主截止85秒，单项延伸核读并单独去重，不推进整体水位。

LLM为大语言模型；MoE为混合专家，KV为键值缓存，SWA为滑动窗口注意力，MLA为多头潜在注意力，GQA为分组查询注意力，GDN为门控DeltaNet，KDA为逐通道门控Delta注意力。SFT为监督微调，RL为强化学习，GRPO为组相对策略优化，KL为Kullback–Leibler散度，LoRA为低秩适配，MTP为多词元预测。TP/PP/DP/CP/EP分别为张量/流水线/数据/上下文/专家并行；PCP/DCP为预填充/解码上下文并行，P/D为预填充/解码拆分，FSDP为全分片数据并行，EPLB为专家并行负载均衡，BI为批不变。TTFT为首词元时延，TPOT/ITL为每输出词元耗时/词元间隔；SA是具体基准的统计口径，不能与普通输出token吞吐互换。GEMM为矩阵乘法，SDPA为缩放点积注意力，RoPE为旋转位置编码，RMSNorm为均方根归一化；TMA为张量内存搬运，CTA为线程块，HBM为高带宽显存，LDS为AMD片上共享存储，RDMA为远程直接内存访问；JIT/AOT为即时/提前编译，PDL为程序依赖启动，SM为GPU流式多处理器。W/A后的数字表示权重/激活位宽，BF/FP后的数字表示浮点位宽。下列测量均为作者或项目方报告，**本轮未运行训练、设备压测或付费模型API**。

## 本次重要变化

- **实时多模态与网页Agent新增可读材料。** Gemini4 Live降低首音频等待，但high-thinking能力分数不是同一延迟运行点；MolmoWeb2开放分阶段权重、数据和在线RL配方，部分小模型拒绝行为在RL后退步。[Google官方说明](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-live-gemini-4-live-translate/) · [MolmoWeb2固定卡](https://huggingface.co/allenai/molmoweb2_27B/blob/446afc4373b9f5d6d795e51cd6dd9e0023ff0249/README.md)
- **预训练数据价值与低通信MoE有新对照。** Generative Curation在同原始池研究数据数量/质量/重复权衡，最大实训2.9B；DiLoCo-MoE提示专家不同步的损失，但单T4串行模拟不能证明分布式提速。InfiX数据另有非商业许可。[数据筛选论文](https://arxiv.org/html/2612.02061v1) · [低频同步论文](https://arxiv.org/html/2612.01273v1)
- **训推一致性从目标函数推进到实际数值与权重生命周期。** SeqSC/GRACE提供序列目标和滞后校正证据，torchtitan接统一策略loss；TE新增W4A8、verl修ROCm direct reload静默错权重。应先排除错权重，再谈RL效率。[SeqSC](https://arxiv.org/html/2612.02448v1) · [TE实现](https://github.com/NVIDIA/TransformerEngine/pull/3810) · [verl修复](https://github.com/verl-project/verl/pull/8964)
- **缓存、专用核与调度有收益也有代价。** NCA的3.5倍是静态批估算；ATOM自适应调度以更高TTFT换部分交互性，lockstep放置最终可选；部分FlashInfer专用后端已进入auto但不保证逐位重复。[NCA](https://arxiv.org/html/2612.00550v1) · [调度最终实现](https://github.com/ROCm/ATOM/pull/3647) · [默认专用候选](https://github.com/flashinfer-ai/flashinfer/pull/9573)
- **评测与升级应优先核正确性。** Blackwell贪心结果受设备、缓存与调度影响；多语语音评估揭示英文排名迁移边界。Transformers补丁、LMCache正式版与TensorRT-LLM RC分开阅读，RC仍列服务整体停止等已知问题。[评估噪声](https://arxiv.org/html/2612.01085v1) · [多语评估](https://huggingface.co/blog/ServiceNow-AI/eva-bench-goes-multilingual) · [TRT-LLM RC](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc5)

[模型与技术报告](#topic-1) · [预训练与架构](#topic-2) · [后训练](#topic-3) · [推理与部署](#topic-4) · [开源工程](#topic-5) · [硬件软件协同](#topic-6) · [评估与可靠性](#topic-7) · [覆盖与更正](#coverage)

<a id="topic-1"></a>
## 模型与技术报告

### Gemini 4 Live / Live Translate（12 月 2 日）：实时音频降低首响应等待，主动视频仍为预览

Google 发布两款闭源 API 模型，主要基于 Gemini 3 Pro 并引入 Gemini 4 Hydrogen 能力；卡披露 **128K 输入上下文、64K 输出**，Live 接受音频/图像/视频/文本，Translate 接受音频。具体参数、此次音频训练数据量与训练配方未新增公开。Live 首音频延迟为 **0.39 秒**、较 3.8 Live 快逾三倍，high thinking 下 Tau Voice v2 **79.6% 对 65.1%**；评测方法注明 production checkpoint、默认采样、单次生成（pass@1）；首音频不是完整工具任务完成时间。

Translate 支持逾 70 语种，初始翻译等待（源语音开始到译语音开始，由语音活动检测测量）由逾 3 秒降到不足 2 秒；质量/延迟比较仅在 **1,500 片段、12 语言对**，分别测翻译质量、自然度、说话人相似/一致性、开始等待与持续逐词落后，不能把 12 对结果推广到全部语种。主动视频的 ProactiveVideoQA 只测 WEB/EGO（全量 82.7% turn），对手沿用已发表分数。

**实践与建议：**模型在 AI Studio/Live API 逐步上线，主动视频为预览，自定义声音仅 Tier 3；企业 API 仍标 coming soon。优先分别核首音频、整任务延迟、thinking token 与误打断，不以“快三倍”推断所有语音任务加速。音频有 SynthID 标记；没有可下载权重或开源许可，使用依对应服务条款。本轮核官方全文、模型卡及两份评测 PDF 的方法文字；图表未另行数字化，未运行模型实验。

来源：[官方发布](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-live-gemini-4-live-translate/) · [模型卡](https://deepmind.google/models/model-cards/gemini-4-audio) · [Live 评测方法](https://deepmind.google/models/evals-methodology/gemini-4-live/) · [Translate 评测方法](https://deepmind.google/models/evals-methodology/gemini-4-live-translate/)。

### MolmoWeb2（12 月 2 日完整披露）：开放视觉网页 Agent 的两阶段 SFT 与在线 RL

Ai2 本轮补齐 **4B、9B、27B** 三档及各阶段权重、MolmoWebMix2 数据和训练说明；部分 checkpoint 于 12 月 1 日已上传，不把今天的卡补齐误写成全部权重首次上传。模型基于 Qwen3.5，连视觉编码器全参数微调；只看当前截图和最近 30 步动作。两阶段监督微调（SFT）后，在真实网页做组相对策略优化（GRPO）：每步 20 组×16 条轨迹、每轨迹最多 50 动作，单次 GPT-6 Luna 判断提供整轨迹二元奖励，重要性比率截断为 2，KL 系数为 0。

27B 在作者统一重评下，Online-Mind2Web **75.3%**，阶段二 SFT 为 64.8%；Odysseys 全部条件完美完成率 **46.0%**，前阶段 37.8%。推理为 1280×720 截图、100 动作预算、temperature 0.7/top-p 0.8；不是裸模型文本分数。拒绝数据使 27B 的 WebTailBench-Refusals 从 61.9% 升至 95.5%，但 9B 在 RL 后由 93.7% 降到 88.9%，可见任务收益与安全行为需要分开跟踪。

**实践与建议：**Apache 2.0 模型和开放配方适合研究网页 RL、动作加权和拒绝迁移。它仅训练单指令网页任务与固定动作集，不能据此推导多轮用户协作、桌面/终端操作或通用工具定义泛化；实时网页与模型裁判会改变分数。本轮核读固定卡和官方报告入口，未审全部训练实现、未复现；报告摘要的 SafeArena 55.8 是阶段二数值，最终卡为 58.2，使用时注明阶段。

来源：[27B 固定卡](https://huggingface.co/allenai/molmoweb2_27B/blob/446afc4373b9f5d6d795e51cd6dd9e0023ff0249/README.md) · [官方报告](https://allenai.org/papers/molmoweb2) · [代码入口](https://github.com/allenai/molmoweb)。

### Flint 1.1（12 月 2 日）：同预训练底座重做后训练，重点改善工具调用

Recursive 发布 **39.8B 总参数／约 2.5B 激活**的 Flint 1.1，沿用 Flint 的预训练底座、49 层及混合滑窗/全局注意力，新增后训练；具体数据量和后训练算法未披露。BF16、INT4、NVFP4 官方版本可查，Apache 2.0。相较旧版，Terminal-Bench 2.1 **54.9→64.5%**、SWE-bench Verified **74.2→76.6%**；temperature 1/top-p .95/top-k 20，前者 Terminus 2、后者 mini-swe-agent，均为五次尝试的 mean pass@1。

六种 Harness 各 200 个代码任务、单次尝试中，工具调用不可执行错误 ≤0.4%。但所谓四位量化稳健性来自 **BF16 内模拟 NVFP4**：六 Harness 平均成功率 92.0→90.8%，不是实际四位内核的端到端质量/吞吐测量。MCP-Atlas 的 66.8 是删去坏任务后的 407/500 子集 pass@0.75，不能与完整集或 pass@1 混排。

**实践与建议：**适合看工具格式跨 Harness 的后训练收益。固定卡的 SGLang kit 提供单 H200/B300 配方，但仍写 Transformers modeling code 尚未包含；原 Flint 的 Transformers 支持不能自动当作 1.1 已验证。保留 reasoning_content、原模板和至少 32K 输出预算，先核任务完成率与工具错误率。

来源：[BF16 固定卡](https://huggingface.co/RecursiveSI/flint-v1.1/blob/db1fdc0fbffecf3b1df4fa2b0d44b75e5237e469/README.md) · [官方 NVFP4 卡](https://huggingface.co/RecursiveSI/flint-v1.1-nvfp4/blob/cfe46781e18094d2cd010f043dafb67c280e6ff1/README.md)。

### LegoReview（12 月 2 日）：用 PR 历史验证审查发现，再训练仓库级 reviewer

Lego-X 发布 LegoReview-35B-A3B、**167,960 任务、59,338 条验证后轨迹**与评测集。模型从 Qwen3.5-35B-A3B-Base 全参数 SFT，三 epoch、196,608 上下文、全局批 64；从 PR 历史验证每条缺陷发现，区别于只按整篇 review 是否可用过滤。

LegoReview-Bench 为 **75 个专家审核任务／46 仓库／430 条参考发现**，其中 11 个 clean 任务。固定 OpenHands 提示与工具、每题三次汇总，模型 precision/recall/F1 为 **62.5/50.9/56.1%**，基座 F1 5.7%；clean rate 90.9% 指有效报告且无高优先级发现的 clean-task 运行比例。另一 Martian Code Review Bench F1 43.1%。

**实践与建议：**可研究缺陷级验证、无缺陷样本与误报约束，不能把只有 11 个 clean 任务的高 clean rate 当生产误报率。模型 Apache 2.0；数据的项目标注/工具亦为 Apache 2.0，但源码快照保留上游许可。168K 任务与约 154K teacher rollout 不能统称 168K 已验证训练轨迹。本轮核卡，论文 2612.00862 和实现仍待逐节审查。

来源：[固定模型卡](https://huggingface.co/Lego-X/LegoReview-35B-A3B/blob/958cdba43a29f7c12b8a30d3ed09dc66819bbfbe/README.md) · [固定评测卡](https://huggingface.co/datasets/Lego-X/LegoReview-Bench/blob/d2d243251e2ef24964919671cbb1ab2cafed6703/README.md) · [训练轨迹](https://huggingface.co/datasets/Lego-X/LegoReview-Traj/blob/f4537d6d1d009b62b8ab79dcc17eef717336c81f/README.md)。

### Yuanbao-Reranker v1.5（12 月 1 日发布、2 日口径澄清）：结构剪枝的质量—体积取舍

腾讯新核实两档 **0.410B／2.370B** 重排模型，从 0.596B／4.022B v1 剪 FFN、层数，2B 档还剪注意力头，再恢复排序能力；保持标准稠密 Qwen3 结构，无稀疏 kernel。Top-100 候选来自 Qwen3-Embedding-0.6B，MTEB 1.38.9、FP16、五面板 nDCG@10 均值分别 **69.50／71.59**，较各自原模型下降 **1.46／2.04 点**，参数减少约 31%／41%。

**实践与建议：**首次发布在 12 月 1 日，今天主要澄清比较基准，本条作为回溯补录。延迟仅测相同形状的 Qwen3 剪枝模型，不能把 1.49×直接归到腾讯 checkpoint。每目标一次恢复、无种子区间，小于一点的差异不宜作强结论。评分须用 v1 四换行答案 cue、末位置 yes/no logits、批量左 padding；误用 Qwen3 thinking 模板会静默改变结果。元数据虽标自定义许可，实际 LICENSE 明确权重 Apache 2.0 并保留第三方条款；训练数据和教师未开放。

来源：[2B 固定卡](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-2B/blob/424f968518e5e0a8db14eae0fc6f2088e65c2283/README.md) · [0.4B 固定卡](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-0.4B/blob/2eea5fed9e74a1a80dd58ddb675b30cf270dfadc/README.md) · [实际许可](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-2B/blob/424f968518e5e0a8db14eae0fc6f2088e65c2283/LICENSE)。

### Ergo：已报项目的新增证据（12月2日）

新增推荐 temperature=1/top-p=.99、128K 输出与 1M 总上下文，并明确 Transformers 推理/微调应取 BF16 checkpoint；旧能力与自定义许可不重复。卡新增选型说明不等于全部框架新版本已经合入。[固定更新](https://huggingface.co/Amazon-FMR/Ergo/blob/746d7568105afa62f08e88f7632cef007897e1be/README.md)

### GLM-5.4：已报项目的新增证据（12月2日）

Mistral Cloud 12 月 2 日新增托管、支持图像与 1M 上下文；Z.ai 原模型已在 11 月 23 日发布，不能按第三方上架日期重报新模型。尚未因这次托管确认开放权重。[Mistral 官方上架](https://mistral.ai/news/glm-5-4/) · [Z.ai 原发布](https://z.ai/blog/glm-5.4?lang=en)

<a id="topic-2"></a>
## 预训练与架构

### InfiX 新增开放数据（12 月 2 日）：模型 MIT 不代表数据可商用

昨日已报 InfiX-V1-base，本轮模型卡仅增加正式报告链接与引用，不重报能力。新核实 **InfiX-OpenWeb：300.06B 英文 token、约 4.615 亿文档、6,470 个 Parquet 分片**，从 Common Crawl 经规则清洗、精确/近似去重、模型质量过滤和基准去污染；以及 **InfiX-OpenMath：303,660 英文数学样本、3.38B token**，含问题、推理/答案、参考答案、九学科及模型估计难度。

**实践与建议：**两份数据均 **CC BY-NC 4.0，仅限非商业研究与教育**；原网站权利与 Common Crawl 条款另需遵守。OpenWeb 卡明确不声明它是否用于任一特定模型训练，不能把 300B 当成昨日 13.36T 预训练配方的已证实公开子集。数学集的多模型投票与解答过滤未披露完整教师、阈值、错误率或独立训练收益，适合先审数据管线和污染边界。

来源：[OpenWeb 固定卡](https://huggingface.co/datasets/InfiX-ai/InfiX-OpenWeb/blob/733a2d24b645c5583d4c5af82ad4cf70a89e8e09/README.md) · [OpenMath 固定卡](https://huggingface.co/datasets/InfiX-ai/InfiX-OpenMath/blob/83f2ac5762baa338e2d3dfbc531ea43e70b381ab/README.md) · [正式报告](https://arxiv.org/abs/2611.41324)。

### Generative Curation：先让LLM定义筛选目标，再蒸馏到网页处理级联（2026-12-01 · v1）

用自然语言规格让Qwen3-8B同时决定保留与抽取，再把固定规格蒸馏成FastText、26M Transformer、68M BERT与规则抽取器。同一Common Crawl原始池、157M/998M/2.9B、12档计算预算及500余训练对照，GC-Cascade保留103.5B token，DCLM为9.5B；2.9B上Olmix的最佳每字节比特损失（bpb）比各基线低7.6–14.6%。作者据此构建17.1T-token Atlantic-CC。

**证据边界：**收益混有较少重复训练及按评估目标优化的数据配比；DCLM在小预算仍领先。最大实训2.9B，不能直接外推前沿规模；新数据去污染而基线未做同一步。LLM抽取会幻觉，最终级联改用规则抽取；17.1T全量工件未逐文件核查。本文不提供可直接比较的整栈训练吞吐。

**实践与建议：**优先审数据覆盖与筛选规格，再按固定原始池、相同计算预算及重复次数核对；采用前需另核数据下载完整性、许可证和污染清单。 [一手原文](https://arxiv.org/html/2612.02061v1)（§3–6、Appendix F–L）。

### DiLoCo-MoE：低频同步的主要风险在专家与共享层失步（2026-12-01 · v1）

从零训练78M总参数、17M激活、8选2专家模型，以相同活跃规模稠密模型作对照。35组FineWeb-Edu实验、2/4 worker、16–256步同步，MoE额外验证损失约0.02–0.03；后期worker路由一致率94–97%。把专家同步周期拉长到共享层的4倍，损失最多再升0.95；更频繁同步router、按token数合并专家均无可测收益。

**证据边界：**全部worker在单张T4顺序精确模拟，只验证训练数学，不测网络、慢机或墙钟加速。规模约400M训练token，数据同分布，关键比较仅两seed；DiLoCo相对同步基线的总损失差额仍明显。

**实践与建议：**值得把“专家落后共享层”加入低通信训练对照，不能据此推荐大规模异构集群部署。 [一手原文](https://arxiv.org/html/2612.01273v1)（§4–7、Table 1–7）。

### 序列长度压缩：压缩主干位置，同时覆盖每个自回归状态（2026-12-01 · v1）

在embedding后加入归一化与投影，把X个token合成主干位置；训练同时覆盖块内各自回归状态，前面完整块共享KV，当前部分块单独计算，避免训练看到完整块而生成时只见前缀。DCLM、79M–537M非embedding参数、20倍参数token预算，在537M的2倍压缩接近未压缩质量，且可与分组查询注意力（GQA）叠加。

**证据边界：**质量只到8192上下文、每配置单次训练；7B和超长上下文吞吐用随机权重，仅是架构计时。训练8张H100-80GB、推理537M为A100-40GB、7B为H200-141GB；推理用常规kernel，训练需FA2反向merge改动。训练线性层总成本不因X减少，不能把预填充近X平方收益套到整步训练。

**实践与建议：**适合作为新预训练架构候选；先核有限质量尺度及训练构造，勿当现成模型的即插即用KV压缩。 [一手原文](https://arxiv.org/html/2612.02368v1)（§3–6、Appendix B–G）。

### BitState：全1-bit参数与离散状态的有限状态语言模型（2026-12-01 · v1）

二进制token码本、二进制转移和有限离散记忆令整个推理前向仅用位运算与整数计算；训练通过直通估计（STE）保留浮点潜参数。TinyStories/WikiText-103、128-token训练窗、8/32/128 Mbit存储预算下，作者发现把比特用于更宽状态，优于提升每权重精度。

**证据边界：**最大128 Mbit、40M累计预测目标，不能等同通用十亿参数LLM。能耗为7nm算术成本模型，排除内存搬运，尚无打包位运算kernel端到端时延/能耗；放宽三值运算假设后，严格能耗优势会消失。附录某个PTQ 4-bit比较的损失略优，摘要的全面领先须按其纳入基线范围解读。

**实践与建议：**值得作为低位宽架构研究读物；当前不能据此估算实际设备省电或速度。 [一手原文](https://arxiv.org/html/2612.01664v1)（§3–5、Appendix C、E–F）。

<a id="topic-3"></a>
## 后训练

### GRACE：把可刷新消除的权重滞后与引擎差异分开处理（2026-12-01 · v1）

论文把训推偏差分为采样器权重滞后和刷新后仍存在的数值差异；用采样器top-32概率估计重要性截断外的概率质量，按其增长触发刷新，数值差异大时开启截断，持续进行score centering。Qwen3-1.7B、MATH、1536-token预算、64题×8响应、单RTX5090、NVFP4权重/FP8 KV、至多3步滞后：每步94秒，对DLC为106秒。

**证据边界：**自动刷新只在Countdown 0.6B/1.7B验证；异步MATH沿用原流水线刷新频率。8B个别seed门控来不及阻止策略锐化；采样器未访问前缀上的失败无法从该统计看见。只测算术/数学、二元奖励和SGD；8B部分对照改用B200，跨硬件结果不能当纯算法计时比较。代码与逐步日志仍为承诺发布。

**实践与建议：**先区分“刷新能修复什么”，并保留最长滞后上限；此结果适合训练诊断与受控算法对照。 [一手原文](https://arxiv.org/html/2612.02058v1)（§3–7、Appendix C、F–G）。

### SeqSC：序列级重要性权重需要序列级score校正（2026-12-01 · v1）

token级score centering（SC）忽略一个token也会改变整条响应权重。SeqSC用可选停止把运行中均值为1的权重限制在边界内，计算每个前缀的期望加权score。Qwen3-4B/8B及30B-A3B、三种序列级方法、噪声/量化/滞后对照中，4B–30B设置均未见崩溃；15种设置平均准确率比SC分别增14.6/12.7/6.6个百分点。

**证据边界：**不能泛化为全部规模零崩溃：0.6B权重噪声仍有残余失败。训练为单节点8GPU（正文未明确具体卡型）、SGD一步一批，4B/8B最长1024、30B为16题×8条、1024 token且无路由回放；FP4 KV含伪量化。固定随机总token数归一化还会留下协方差项；省一半训练步数不等于端到端时间减半。

**实践与建议：**对GSPO等序列目标先核完整权重及归一化定义，再验证校正；不要直接移植token级SC。 [一手原文](https://arxiv.org/html/2612.02448v1)（§3–6、Appendix A、C、E）。

### OPSE：自生成题目与仅教师可见的提示，并保留自监督边界（2026-11-30 · v1）

同一模型生成问题和提示，奖励要求提示保留多数答案且提高完成比例，再选择学生前缀分歧小的样本做在策略自蒸馏。Qwen3-4B、OLMo-3-7B、Ministral-3-8B，一轮四数学基准平均增1.5–3.3点；Qwen三轮55.7%→62.6%。

**证据边界：**平均数含用于选择checkpoint的AMC23，另三项才是留出测试；多数答案仍可能错，zero-data指后训练无外部题库。Qwen在AIME25的16样本多数投票会被基线反超，较高pass@128也未转为更高多数票准确率。论文公开详细训练配置，但本轮未核代码或外推等计算预算优势。

**实践与建议：**把题目/提示质量、单样本准确率和多数票分开核，防止自一致性掩盖错误共识。 [一手原文](https://arxiv.org/html/2612.00577v1)（§2–3、Fig.3–6、Appendix B–C）。

### torchtitan统一五类策略loss并接入score centering
 [pytorch/torchtitan #6376](https://github.com/pytorch/torchtitan/pull/6376)（2026-12-02T19:21:44Z，`main@9901dd9ba679`）；[pytorch/torchtitan #6378](https://github.com/pytorch/torchtitan/pull/6378)（2026-12-02T19:22:17Z，`main@2c4f6eed2ce7`）。

PolicyGradientLoss共享温度logprob、有限值mask、重要性比率、归一化与指标，提供DAPO/GRPO、CISPO截断、IcePop屏蔽和DPPO概率信赖域。可选ScoreCentering从生成器top-k logprob估计纠正训推分布失配造成的无奖励漂移；未取top-k的尾部采用“q与p成比例”假设，并非完整词表精确校正。 **实践与建议：**对照先固定surrogate、ratio边界、top-k与数据版本；源码新增与toy梯度说明不等于长程RL收敛优于现有算法。

### verl修FSDP2融合head生命周期并移除旧patch接口
 [verl-project/verl #8096](https://github.com/verl-project/verl/pull/8096)（2026-12-02T08:09:35Z，`main@7592d06cdb23`）；[verl-project/verl #8968](https://github.com/verl-project/verl/pull/8968)（2026-12-02T13:28:51Z，`main@4525109047c1`）。

独立分片的untied fused LM head通过register_fsdp_forward_method注册专用forward，使unshard、混精、offload和反向hook按FSDP2生命周期执行，避免梯度累积时_unsharded_param缺失。后续重构统一HF/VeOmni路径并删除旧逐模型forward、TiledMLP、PrefixGrouper及torch融合后端；配置只接受auto/triton/liger/tilelang。 **实践与建议：**旧YAML/调用参数需迁移，tied head仍跟root共享；#8096有双2080Ti及TileLang矩阵，#8968大重构主要CPU验证，更新的分布式GPU套件待CI，不混用证据。

### verl ROCm镜像修direct reload后的静默MoE错权重
 [verl-project/verl #8964](https://github.com/verl-project/verl/pull/8964)（2026-12-02T08:57:18Z，`main@42a9da862b6d`）。

镜像构建在vLLM 62d4bc3c7+padding补丁上再打#71171源码diff，direct reload后重建256-byte专家行padding，避免CUDA图沿旧padded stride读取dense权重。Qwen3-30B-A3B-Instruct-2507、4×MI355X、Megatron+vLLM BF16首步，训推KL2.99→0.0010，旧镜像替换模块的首步1185→820秒（新镜像实际三步885/622/608秒）；这是修错输出的连带变化，非纯性能优化。 **实践与建议：**#71171在取证时仍未合入vLLM；verl仅合入Dockerfile与patch，旧预构建镜像须重建/更新标签，不能宣称拉旧tag即已修复。

### verl让PPO指标可保持tensor以进入图训练
 [verl-project/verl #8942](https://github.com/verl-project/verl/pull/8942)（2026-12-02T01:47:11Z，`main@f38c602fefda`）。

compute_policy_loss_vanilla新增metrics_as_tensors=False，开启时clipfrac、KL等返回detach的0维tensor，避免.item()打断make_fx；默认float接口保持。CPU数值/追踪45项回归与TPU v7x、Qwen3-30B-A3B、2×2×1训练加2×2×1 rollout五步一致性检查。 **实践与建议：**复用原PPO公式进入插件图训练；此开关本身没有新增吞吐保证。

### TRL修FP16 QLoRA与PyTorch2.16卸载检查点组合
 [huggingface/trl #8706](https://github.com/huggingface/trl/pull/8706)（2026-12-02T19:45:03Z，`main@b45cb4486681`）；[huggingface/trl #8710](https://github.com/huggingface/trl/pull/8710)（2026-12-02T11:15:11Z，`main@1b8aa524ff85`）。

七类稳定trainer只在args.bf16时将QLoRA adapter转BF16，否则保留PEFT默认FP32，修FP16 GradScaler不能unscale BF16梯度的首步崩溃。选择性激活重算在torch>=2.14默认respect_saved_tensors_hooks=False，兼容2.16对saved_tensors_hooks内checkpoint的显式要求，用户值优先。 **实践与建议：**覆盖FP16/BF16及选择性重算+activation offload两维组合；后者是版本兼容默认，不是增加卸载比例。

### TRL恢复异步蒸馏时跳过已训练乱序完成样本
 [huggingface/trl #8672](https://github.com/huggingface/trl/pull/8672)（2026-12-02T09:52:36Z，`main@c90c285118c1`）；[huggingface/trl #8696](https://github.com/huggingface/trl/pull/8696)（2026-12-02T12:30:29Z，`main@bcd020cab58b`）。

checkpoint除首个未训练prompt游标外，保存游标后已训练prompt的相对偏移，恢复时跳过生成并计入停止条件，防重复训练与提前结束。另将子配置attn_implementation字典传回from_pretrained，避免VL学生post-load设置被拒绝或静默落SDPA。 **实践与建议：**旧checkpoint没有已训练集合时仍按旧行为恢复；padding-free蒸馏确认text子模型实际attention实现。

### NeMo RL参考评分只备份可训练LoRA状态
 [NVIDIA-NeMo/RL #5289](https://github.com/NVIDIA-NeMo/RL/pull/5289)（2026-12-02T07:32:38Z，`main@43f7e055c484`）。

Megatron PEFT参考state创建、policy backup与恢复跳过共享冻结基座。Qwen3-0.6B BF16、LoRA32、TP1/PP1/DP2、2×H100 80GB，第三次参考调用rank0 CPU参考+备份2358.9→85.2MiB，host-device总状态搬运3538.4→127.8MiB，调用2324.0→2209.9ms；CUDA allocated1425.4MiB不变。 **实践与建议：**>96%是状态payload减少，参考调用降4.9%；DPO日志step timer不含该阶段，不推导全step收益。

### NeMo RL为NIXL两阶段checkpoint保留稳定cut
 [NVIDIA-NeMo/RL #5255](https://github.com/NVIDIA-NeMo/RL/pull/5255)（2026-12-02T15:44:51Z，`main@22f60b24200f`）。

可选data_plane.nixl.async_checkpoint在barrier内capture并hold各unit blob，barrier后persist，最后release；期间clear/update不破坏被捕获cut。SSD写入完成后不再pin spill IO副本，索引改由unit本地msgpack文件存储，manifest列文件/计数。 **实践与建议：**默认false；checkpoint布局v3明确拒绝v2加载，升级/回滚要保留可恢复格式。

### NeMo RL合入Megatron多P/D refit骨架，rollout仍禁用
 [NVIDIA-NeMo/RL #4912](https://github.com/NVIDIA-NeMo/RL/pull/4912)（2026-12-02T19:15:23Z，`main@75d9ebc37d65`）。

新MegatronDynamoGeneration为每个prefill/decode角色构建独立MegatronGeneration与rank offset，refit、suspend/resume按engine扇出，允许TP4 P与TP2 D并置；失败suspend先恢复所有engine。 **实践与建议：**这是六项栈的第2项，validate_settings仍拒绝dynamo开关，后续runtime与rollout接入未启用；不能称已能通过Dynamo跑此rollout。

### Miles Ergo文档先合入，实现仍是open预览
 [radixark/miles #5103](https://github.com/radixark/miles/pull/5103)（2026-12-02T05:56:44Z，`main@6105dd829f7c`）。

昨日open的Ergo配方文档于12月2日合入main，公开16×GB300、BF16训练/MXFP8 rollout、LoRA32与路由重放的配置及100步日志。文档依赖实现#5102仍open，SGLang#54467也仍open；页面链接radixark/miles:ergo专用镜像不能证明默认主线已含实现。 **实践与建议：**这是文档PR状态转移；保留镜像/源码快照与依赖，暂不把官方站点已有recipe等同main或正式release支持。

<a id="topic-4"></a>
## 推理与部署

### Keyrings / TextOrca（12 月 2 日）：水印与推测解码共同设计，但检测率依赖生成熵

Mistral 公布采样时 Keyrings 水印和 TextOrca 检测器：伪随机函数（PRF）驱动 Gumbel-max，多个隐藏 keyring 恢复重复提示的输出多样性；共享噪声 relay 兼容推测解码。英文 ELI5、ML4、256 token、误报率 0.1% 下，检测率约 **91–95%**；同配方在低熵 Qwen3.6-27B 只有 **24.4–33.2%**，400 token 为 63.0–72.2%，不能宣传成普遍 95%。

**实践与建议：**同 relay 引擎内水印未增加测得开销，不等于与原生推测解码同速；relay 仍有工程差距及更小 KV 池。质量面板的不显著差异也不等于证明等效，部分 agentic 条件区间含负收益。同期产品标记在 Vibe 默认开启，API/Studio 默认关闭；OCR/转写除外，C2PA 文件元数据与文本水印是独立层，Private Cloud 仍滚动上线。先分清支持范围、长文本/低熵检测和自托管密钥维护。本轮核官方全文，未核全部 Lean 证明及实现的发布状态。

来源：[官方技术长文](https://mistral.ai/news/keyrings-textorca-watermark/) · [产品可用性与边界](https://mistral.ai/news/content-authenticity/)。

### UBTree Qwen3.8-27B：已报项目的新增证据（12月2日）

当前卡删除了此前的 8×L20X、原始 step 12,314 与 benchmark 文件/SGLang commit 链接，保留 TP8、并发 1、BF16 及 B16/32 对 B8/8 节点。昨天固定卡仍是历史证据，今天不能把已删除条件当当前完整可复现配方；并未发现新性能结果。[当前固定卡](https://huggingface.co/inclusionAI/Qwen3.8-27B-UBTree/blob/57a986e798cca8475581ebbb9e6e667c753b8776/README.md)

### NCA：用短微调学习非均匀的KV锚点与摘要（2026-11-30 · v1）

按chunk保留重要token作锚点、其余合成摘要，并给各注意力头不同预算；在三款4B全注意力/Gated DeltaNet/Mamba2混合模型上，32张H100进行1000步16K热身及1000步64K训练，增加0.2–1.4%参数，4–8倍KV压缩通常接近原模型。

**证据边界：**Qwen3.5-4B单H100、4倍压缩的最高3.5倍请求吞吐是实测prefill和采样decode组合的静态批估算，含放大批量；固定batch4最高1.7倍，不是在线并发SLA测量。训练只到64K，256K检索下降；模型确实微调，和免训练压缩对照时需看同数据未压缩控制。

**实践与建议：**长会话缓存可优先研究；部署前按自身输入/输出比和压缩后的批量预算验收。 [一手原文](https://arxiv.org/html/2612.00550v1)（§3–4、Table 1–7、Appendix C–I）。

### AttnEx：给各层分配索引头，并流式精确保留top-k（2026-12-01 · v1）

按注意力覆盖率重训查询投影和头权重，每层平均约15个索引头取代DeepSeek-V3.2的64和GLM-5.1的32；融合FP8评分与精确top-k，只落盘候选，避免完整FP32评分矩阵。每模型约8 H100小时校准；8张H200、FP8权重/KV、vLLM0.32，原生上下文内首token时延（TTFT）最高改善1.52倍。

**证据边界：**1M上下文、默认512MB评分预算下1.76倍依赖额外RoPE扩展、DCP、8192-token chunk且关闭CUDA Graph；质量是在八个128K基准测量，不能把1M计时当1M质量证据。减少head会改变索引结果，“精确top-k”仅对新评分而言；解码仍填充至32头。

**实践与建议：**优先核索引器在prefill占比及score预算，关注长输入首token，而不是把局部核收益当全请求加速。 [一手原文](https://arxiv.org/html/2612.01233v1)（§3–5、Table 3–5、Fig.9–12）。

### Speculative Loop：浅循环草稿的接受率更高，吞吐仍可能更低（2026-12-01 · v1）

让循环Transformer少迭代几次作草稿，再用完整深度验证。单L20-46GB、BF16、greedy、batch1、256输出token、四任务，Huginn-3.5B/Parcae-1.3B/Ouro-1.4B的vLLM平均加速分别1.85/1.93/1.83倍。

**证据边界：**多迭代虽保留更长前缀，也可能令草稿成本超过收益；Huginn上训练过的EAGLE-1在多数batch更快。vLLM计时含prompt，PyTorch只测decode，两者验证策略也不同；只单卡、短输出、batch至16，长上下文、采样性能及张量并行未验证，脚本仍承诺释放。

**实践与建议：**按每个已交付token的总工作量选草稿深度与窗口，不能单看接受长度。 [一手原文](https://arxiv.org/html/2612.00989v1)（§3–6、Table 1–3、Appendix A、C）。

### RIVET：结合路由统计与验证反馈缩减MoE草稿路径（2026-12-01 · v1）

以前轮验证反馈跳过低影响FFN层，router统计确定各层专家预算，当前分数选择专家，再由完整目标模型按标准投机接受规则验证。RTX PRO6000 Blackwell Server Edition-96GB、DeepSeek-MoE-16B/Qwen3-30B-A3B、六类各80题，三次计时含控制器、验证和纠错，最高端到端1.55倍。

**证据边界：**对照将稠密模型方法适配到同一MoE；batch增长到16的相对收益保持较好，不等于任意大batch仍获益。本轮正文未找到统一的最大输入/输出长度与运行精度披露，不能与其他论文横比绝对速度；分布保持依赖完整验证正确实现。

**实践与建议：**作为MoE免训练自投机候选，先补齐长度与精度配置，再评草稿控制成本。 [一手原文](https://arxiv.org/html/2612.01990v1)（§3–4、Table 1–2、Fig.3–4）。

### SWAN：扩大只读工具预取范围，再精确回答窄调用（2026-12-01 · v1）

预测较早但参数不完全相同的工具调用时，以可证明的包含关系取更宽结果，并从中恢复最终窄调用；跨轮结果池复用。单H200、BF16 Qwen3-8B/4B，同步保持逐token轨迹一致，SWE-bench Verified上8B遮蔽85.7%串行工具时间，SPORK为55.2%。

**证据边界：**1.5–3.4倍指被遮蔽的工具时间，非整任务加速；工具通常只占全程几个百分点。仅支持观察可重复、参数存在包含关系的只读动作，写操作仍等模型真正调用；冻结网页与锁步协议限制生产外推。

**实践与建议：**先算真实工具等待占全程比例，再考虑预取；可复现观察和状态版本是采用前提。 [一手原文](https://arxiv.org/html/2612.00940v1)（§3–5、Limitations、Appendix B–C）。

### 服务端Quality Checker：窄问题与带线索重写，比泛问幻觉有效（2026-12-01 · v1）

在SGLang逐段检查，取消请求后从保留前缀重发，借prefix cache完成rewind；对工具是否存在等问题，先用规则定位再让检查器判会话事实。27B字符级生成模型的案例中，仅换随机seed后仍否认可用工具的比例为47%，加入检查线索降至11%；规则配合终止思考，严重循环5.2%→0.3%。

**证据边界：**四检查器泛问整篇是否幻觉接近随机；无完整人工幻觉真值，循环指标偏向自身规则，真实长会话故障仅两段/八例。27B稠密检查器BF16、35B-A3B为FP8，代际/结构/精度混杂，不能归因为稠密必胜MoE。第一版只接管单路纯文本，客户端须支持retract或延迟交付，检查失败放行。

**实践与建议：**可借鉴可机械核实的局部断言与反馈重写；不应当作通用事实审核或安全隔离。 [一手原文](https://arxiv.org/html/2612.00779v1)（§4–9、Appendix A）。

### vLLM BI量化线性层直接选Humming，省每forward解量化
 [vllm-project/vllm #69020](https://github.com/vllm-project/vllm/pull/69020)（2026-12-02T21:11:01Z，`main@cd1ee5c4b060`）。

CUDA开启VLLM_BATCH_INVARIANT=1时优先batch-invariant mixed-precision kernel；compressed-tensors WNA16可直接用packed权重，无法实现才保留unpack+BI matmul。H100、RedHatAI/Qwen3-8B W4A16、humming0.1.20、无prefix cache，2入512出c1输出43.33→145.35tok/s，512入256出c32为1329.82→3241.41；2048入1出c1总吞吐1.13×。 **实践与建议：**需安装兼容Humming并满足其dtype/设备准入；FP32激活明确拒绝，逐位端到端实测仅覆盖FLASH_ATTN。均为单次上游跑分；flag关闭仍选Machete且时延不变。其他selector调用方如W4A8未获真实模型验证。

### vLLM Kimi-K3.1专用解码扩至480rows并分离可选低延迟路径
 [vllm-project/vllm #69998](https://github.com/vllm-project/vllm/pull/69998)（2026-12-02T23:07:07Z，`main@223e2b0b239a`）。

默认加入DCP16/DCP8小步通信与TP8策略，并把专用step上限320→480rows；LOW_LATENCY_DECODE与HYBRID_EP_MOE仍默认关。GB300、Kimi-K3.1-Pro MXFP4、AgentX trace、main5aea30579a：1P1D TP8×DCP8、DSpark K4、c128且D最多96请求，45分钟每臂两轮，tok/s/GPU24635→27581（+12%），P90端到端54.52→45.56秒。 **实践与建议：**c11低延迟flag仅该GB300拓扑验证；部分默认/可选核改变归约顺序，不保证逐位等价。AgentX变长trace无统一输入/输出长度，不能当固定长度吞吐。

### vLLM把GLM-5.3-Flash Hopper专用decode设为默认
 [vllm-project/vllm #70003](https://github.com/vllm-project/vllm/pull/70003)（2026-12-02T01:30:17Z，`main@ad1b88ff18cb`）。

符合条件的Hopper TP4将MoE finalize/shared add/all-reduce/mHC/norm边界、KDA core、W_UK+KV写、top-k展开/映射与logits gather贯通专用路径，其他shape回退。作者random2入1024出、32请求、c1、TP4、MTP5报告约11.8%–12%端到端吞吐改善。 **实践与建议：**保留Hopper TP4与负载条件；旧日志peak输出按SSE chunk计数不可信，使用总输出token吞吐，不采用其peak列。

### vLLM对短GDN预填充禁用FlashInfer chunk-parallel
 [vllm-project/vllm #64621](https://github.com/vllm-project/vllm/pull/64621)（2026-12-02T15:23:34Z，`main@1f5c76b476ef`）。

每批总prefill token<8192时传use_cp=False，以上继续auto；避免短批固定约175µs开销。GB300、FlashInfer0.7.2.post1、Qwen3.5-397B-A17B的每rank head形状，512tokens调用约190→32–34µs，8192以上反而并行路更快；TP4、64会话agentic回放整程generation吞吐+2.7%。 **实践与建议：**1.4–5.7倍是短批单kernel收益，整程仍看token分布；这里CP指kernel chunk parallel，区别模型上下文并行。

### vLLM把ReplaySSM跟踪器纳入页，并保留共同边界状态
 [vllm-project/vllm #65510](https://github.com/vllm-project/vllm/pull/65510)（2026-12-02T15:28:03Z，`main@8f01832a3f38`）；[vllm-project/vllm #70838](https://github.com/vllm-project/vllm/pull/70838)（2026-12-02T13:16:13Z，`main@8e7295ed44df`）。

Mamba2/GDN的ring_start与num_committed成为页内第六类状态，随block复制、对齐预拷贝和KV计费迁移；Mamba2将dt ring放末尾保持16-byte敏感状态布局，需FlashInfer0.7.4的strided tracker接口。另在Mamba/KDA稀疏保留时持有共同block网格的最近decode checkpoint，避免attention与recurrent block粒度不同导致长前缀重算。 **实践与建议：**DCP使attention block更粗时保守预留第三个recurrent块；“最多重算一个共同块”还要求checkpoint物化、hash就绪和cache可用。

### vLLM修共享窗口offload与跨PP stage容量分歧
 [vllm-project/vllm #66959](https://github.com/vllm-project/vllm/pull/66959)（2026-12-02T12:29:02Z，`main@b5d252bc3396`）；[vllm-project/vllm #69348](https://github.com/vllm-project/vllm/pull/69348)（2026-12-02T11:05:03Z，`main@b6fc2150066a`）。

本地GPU命中的SWA共享块从本步写候选排除，避免仍待store的块被归零后永久跳过；Mamba仍是写候选。PP各stage统一按最大stage bytes/block计算CPU chunk/page，修不均层划分填满池后cuMemcpyBatchAsync报错和Tiering mmap大小等待超时。 **实践与建议：**回归覆盖共享命中/延迟store及PP大小正反分配；PP1尺寸不变。升级后需重新核有效CPU容量，不能按stage0层数估算。

### vLLM细化CPU前缀命中，并减少无关store fence
 [vllm-project/vllm #71032](https://github.com/vllm-project/vllm/pull/71032)（2026-12-02T08:34:46Z，`main@22573dc98ab4`）；[vllm-project/vllm #70936](https://github.com/vllm-project/vllm/pull/70936)（2026-12-02T05:56:30Z，`main@1b7ddf0ef7cf`）；[vllm-project/vllm #68860](https://github.com/vllm-project/vllm/pull/68860)（2026-12-02T04:16:19Z，`main@bf6047487bd3`）。

lazy SimpleCPUOffload允许hybrid细粒度hash边界命中，并在稀疏保留CPU命中遇未缓存共享后缀时pin fork junction，避免下一分支失去前缀。OffloadingConnector只把本步load目标、归零/写时复制与scheduled forward实际块作为冲突候选，预留未来MTP块不再无条件阻塞异步load。 **实践与建议：**#68860只选择jobs_to_flush；“在归零/CoW前真正等待”属于尚未合入的#59410，不能称此PR独立消除所有写/传输竞态。

### vLLM修窄draft词表遗漏target-only概率质量
 [vllm-project/vllm #61152](https://github.com/vllm-project/vllm/pull/61152)（2026-12-02T18:28:14Z，`main@13b5165c1ae9`）。

V2 rejection sampling分别对target与draft词表做mask，缺失draft logits视为负无穷且不需扩填draft张量，保留仅target拥有token的概率。standard/block/watermark边界及EAGLE真实生成回归：RTX3050 8GB、目标8201/draft8193，7680个验证token分布落误差0.035内。 **实践与建议：**这是采样正确性，不是接受率或质量保证；旧路径target-only token实测零概率。

### vLLM只对Qwen2-Audio启用packed变长音频塔
 [vllm-project/vllm #66820](https://github.com/vllm-project/vllm/pull/66820)（2026-12-02T08:10:32Z，`main@2060ca9715b9`）。

音频塔先裁到批内有效最长mel，再将各项有效conv token打包，用cu_seqlens隔离attention，pool/project后按项切回；移除原3000-frame固定窗的padding计算。runner和scheduler不改，也无新配置。 **实践与建议：**当前仅Qwen2-Audio；PR列出的FireRed、GLM-ASR、SenseVoice、Cohere等仍后续，不能将其都列成已优化。

### vLLM修投机流式benchmark的peak计量单位
 [vllm-project/vllm #50677](https://github.com/vllm-project/vllm/pull/50677)（2026-12-02T13:56:23Z，`main@78b9195c8e25`）。

vllm bench serve原来每SSE chunk记一token，投机解码多token合包导致peak输出吞吐竟低于平均；现按请求完成token数/该请求chunk数给每个chunk加权。 **实践与建议：**总量可对齐usage，但每chunk真实token未知，1/4/1/4会被平均为2.5，峰值仍是平滑估计；历史peak值不宜跨版本比较。

### vLLM为Intel XPU开放block FP8 W8A8批不变
 [vllm-project/vllm #70488](https://github.com/vllm-project/vllm/pull/70488)（2026-12-02T11:43:10Z，`main@79e956612532`）。

VLLM_BATCH_INVARIANT=1下允许原生block-wise Fp8Config，复用BI Triton Linear与MoE；在线量化override仍拒绝，不新增per-tensor FP8或native W8A16 BI。Qwen3-30B-A3B-FP8 TP2、两张32GB级XPU模型回归27项通过。 **实践与建议：**后续恢复guard后只重跑单测，未重跑模型；没有24GB实卡或性能数据，不推导显存适配和加速。

### SGLang HiSparse只给top-k源层分配index-K
 [sgl-project/sglang #47455](https://github.com/sgl-project/sglang/pull/47455)（2026-12-03T00:34:49Z，`main@019002c47bfc`）。

非投机HiSparse中复用其他层top-k的DSA层不再分配重复index-K，并修PP全局layer id到本stage buffer映射；MLA KV与投机target/draft的dense index-K保留。GLM-5.2源层78→21，八卡总index-K估算160.88→43.31GiB（-73.1%）。 **实践与建议：**145个256K驻留上下文是PP8、每卡30GiB预算、host1779.94GiB的容量投影，未含runtime admission限制，未实测并发145。

### SGLang Muse Spark新增Hopper专用MoE与prefill SP
 [sgl-project/sglang #52182](https://github.com/sgl-project/sglang/pull/52182)（2026-12-03T00:55:29Z，`main@90d13ce5d801`）。

SM90的Muse Spark NVFP4专家用W4A16融合核替Marlin，attention融合norm/RoPE/gate；TP4/EP4或TP8/EP8等受限布局默认prefill sequence parallel。SGLANG_MUSE_SPARK_HOPPER_KERNELS=0回旧路径；确定性推理或RL on-policy目标自动关闭，因新核会随batch形状选路。 **实践与建议：**这是已删减后的Muse Spark自身补丁，scheduler、DFlash混合/tree verify、draft快路径、weight updater均不在最终范围；不能引用早期宽范围收益。

### SGLang确定性BF16 GEMM改用FlashInfer批不变类
 [sgl-project/sglang #51618](https://github.com/sgl-project/sglang/pull/51618)（2026-12-02T03:22:05Z，`main@fda548ee32fa`）。

SM100/103/107、BF16输入/权重/输出、K/N整除8及对齐/布局条件满足时，mm/addmm先走flashinfer.mm_bf16(batch_invariant=True)，fallback维持DeepGEMM/Triton。资格只依赖设备、dtype和权重，不随M改provider。GB200、Qwen3-8B、1024入256出、确定性模式，c1/32/128输出吞吐+4.0%/+5.4%/+2.0%。 **实践与建议：**窄长K、split-K形状有≤1.6%元素差一个BF16舍入步，仍批不变但不等旧版bits；训推需同版本。Hopper不变，SM107未实卡、全RL未测，eager还会付约150µs host调用开销。

### SGLang修torch.compile对GDN与KV池的巨量clone
 [sgl-project/sglang #51709](https://github.com/sgl-project/sglang/pull/51709)（2026-12-02T01:33:36Z，`main@75d24d4133a1`）。

将原地conv与packed GDN decode注册mutates_args custom op，并在同一编译图内从共享KV allocation切K/V，避免Inductor克隆全pool或到第k层的所有slice。Qwen3.5-9B、A10080GB、context262144、max256、mem0.88，旧compiled启动在6.96GiB clone处OOM，修后可启动。 **实践与建议：**eager不改；非融合conv、非packed decode等未覆盖。KV写前需eager预热JIT、切片与store在同图；main上的compiled输出有2/4长回答分叉，不能声称端到端逐位一致。

### SGLang P/D减少copy-engine排队与末次KV发送等待
 [sgl-project/sglang #54415](https://github.com/sgl-project/sglang/pull/54415)（2026-12-02T21:48:06Z，`main@ccb96bced09a`）；[sgl-project/sglang #54294](https://github.com/sgl-project/sglang/pull/54294)（2026-12-02T20:33:13Z，`main@36bc82974d9e`）。

decode host-receive+direct HiCache IO的tiny int上传改用kernel参数写设备，避免被大块H2D load-back堵在copy engine。Mooncake在prefill_complete、PP1、无DCP pack buffer/统一内存时，可在decode transfer-info到达的bootstrap线程立即发预先构造的最后KV，不再等scheduler当前forward结束。 **实践与建议：**前者仅CUDA decode特定组合；后者保留bootstrap timeout与在途send的已知窗口，其余布局继续poll路径。没有统一可泛化端到端提速数字。

### SGLang为PP中间prefill chunk显式等待KV写完
 [sgl-project/sglang #54238](https://github.com/sgl-project/sglang/pull/54238)（2026-12-02T07:42:28Z，`main@f3b82a0490d8`）。

PP循环传递本rank最新forward-done event给KV sender，Mooncake/Ascend、NIXL/Mori worker读源KV前同步，替代对粗WAR barrier的偶然依赖。覆盖CUDA shared-read快路径以及默认无该barrier的ROCm/NPU风险。 **实践与建议：**上游B300、Qwen3-8B、PP2的端到端尝试未稳定复现旧竞态，证据主要为代码顺序与回归；不声称已测出错误率或性能改善。

### SGLang Mooncake重租跨rank一致前缀，并支持页条带CP
 [sgl-project/sglang #53995](https://github.com/sgl-project/sglang/pull/53995)（2026-12-02T10:35:05Z，`main@675a5d927b87`）；[sgl-project/sglang #53588](https://github.com/sgl-project/sglang/pull/53588)（2026-12-02T07:05:06Z，`main@1351a7dd2ad9`）。

各rank相交后选定更短restore前缀时重新lookup/lease其尾窗口，避免只租各自最长前缀、实际读到未租Mamba/SWA状态被驱逐；分歧时追加一致投票，通常一致路径仍一次all-reduce。另开放DSA page-interleaved prefill CP的Mooncake linker，按owner条带存/读、load cyclic旋转可跨rank迁移，空offload仍排队保持ACK顺序。 **实践与建议：**分片只限Mooncake且拒绝prefetch。2×B300 dummy模型用随机页字节校验约98K加载页无错，比uniform-logprob输出更能检出坏页，但不能代替真实模型质量和吞吐。

### SGLang DFlash top-k稀疏verify减少全词表通信
 [sgl-project/sglang #50244](https://github.com/sgl-project/sglang/pull/50244)（2026-12-02T12:01:23Z，`main@6a7eb7f2b66b`）。

可选SGLANG_OPT_DFLASH_SPARSE_VERIFY在CUDA、TP>1、target softcap、采样top_k<=64等条件下all-gather各shard shortlist并在精确top-k support做接受/残差采样，TP8/202K词表每rank每row约101KB→1KB。4×GB300、Muse Spark NVFP4+DFlash2、8 draft、ShareGPT输出上限1024，c1/8/32/64总吞吐+4.6%/+0.4%/+1.3%/+3.2%。 **实践与建议：**top-p/min-p、logit改写、grammar、logprob、block verify等回dense；k边界tie和FP32无残差质量边界可换token，不能称逐token完全等价。

### SGLang修Pixtral视觉批次跨图片互相注意
 [sgl-project/sglang #53127](https://github.com/sgl-project/sglang/pull/53127)（2026-12-02T23:23:04Z，`main@114e74f74cd8`）。

PixtralHFVisionModel不再仅传FA3/FA4/Triton/AITER忽略的dense block mask，改用每图patch数构造cu_seqlens并传metadata，隔离整批图片。影响LightOnOCR及llava适配的Pixtral，也影响并发单图请求；H800 LightOnOCR-2-1B，16并发识别正确ticket从3/16→16/16。 **实践与建议：**单图batch原无此问题；并发多模态部署应优先核隔离，不能只用单请求回归。

### SGLang确定性模式关闭mixed chunked prefill
 [sgl-project/sglang #44701](https://github.com/sgl-project/sglang/pull/44701)（2026-12-02T05:08:19Z，`main@fcf43983d947`）。

mixed batch把decode token送到extend/prefill kernel，归约顺序乃至分阶段backend随同批prefill而变；确定性模式现告警关闭--enable-mixed-chunk，普通模式保留用户值。 **实践与建议：**原mixed chunk默认就关；MI350X回执还依赖当时open的#43788/#34543，不把此单项合入当该AMD确定性栈完整可用。

### SGLang Ascend支持V4.1 host offload与C8索引缓存
 [sgl-project/sglang #53204](https://github.com/sgl-project/sglang/pull/53204)（2026-12-02T01:24:07Z，`main@657f1e062f8b`）；[sgl-project/sglang #53662](https://github.com/sgl-project/sglang/pull/53662)（2026-12-02T06:52:27Z，`main@20e833dba509`）。

V4.1 HiCache L2修NPU整页字节计算并预留C1/C2 KV、index K/scale host块；DSpark draft608B/token与target544B/token不等时转独立sidecar，A5 DP8诊断七pool CRC匹配。另一项为GLM-5.3-Flash支持INT8/普通FP8 KPool index缓存：INT8用逐row FP16 scale、普通FP8逐row FP32+Hadamard。 **实践与建议：**V4.1单请求814token的15.465→0.364秒是诊断host-hit对cold，非正式跑分；C8合入版没有NPU实测，需kernel-npu#1109/#1085及A5 CANN，MXFP8索引recipe仍延期。

### SGLang为Xe2开放原生FP8/MXFP8 MoE派发
 [sgl-project/sglang #43994](https://github.com/sgl-project/sglang/pull/43994)（2026-12-02T01:46:35Z，`main@818c248111dd`）。

兼容量化路径经sgl_kernel.fused_experts进入sgl-kernel-xpu的Xe2 FP8 W8A16 grouped GEMM，传递scalar/block/MXFP8量化元数据；不支持的runner/布局继续受资格判断约束。 **实践与建议：**已补XPU正确性测试入口，PR无端到端模型性能回执；W8A8 checkpoint派发存在不等于原生W8A8计算。

### TensorRT-LLM新增HALO-R逐层动态专家副本规划
 [NVIDIA/TensorRT-LLM #20887](https://github.com/NVIDIA/TensorRT-LLM/pull/20887)（2026-12-03T00:43:38Z，`main@ed9650f2123b`）。

per_layer_dynamic模式可选halo_r，按当前层路由把过载rank热专家token迁到空闲rank，由2–16辅助SM上的融合kernel交换计数、规划、映射并NVLink单播relay拷权重；驻留helper槽命中可跳拷，支持breakable prefill图。默认仍halo_q；HALO-R限偶数EP2–32、每rank至少4专家、最多4helper槽。 **实践与建议：**EP32无multicast helper对象可避免此前绑定OOM；MegaMoE-CuTeDSL仍拒绝hot reload，reset只是前置防护。当前head有GB200四卡功能回归，不把早期性能版本当当前head端到端收益。

### TensorRT-LLM在P端预构造V4.1 DSpark draft KV
 [NVIDIA/TensorRT-LLM #22866](https://github.com/NVIDIA/TensorRT-LLM/pull/22866)（2026-12-02T14:53:40Z，`main@39a2b2959adf`）。

DeepSeek-V4.1 CTX只加载drafter KV投影/归一化，生成保留draft KV并经原生拆分传输，GEN消费统一管理器PRIVATE页及稳定表地址；CTX/GEN draft配置必须一致且remote tail关闭。七组GB300测试吞吐/交互变化均高于-1%门槛，整体以持平为主。 **实践与建议：**性能使用强制接受（K3=1.9、K5=2.51）而非真实接受率；DEP16 c7900 TTFT P50+24.52%，DEP32有1/1006148客户端空内容错误，六个wrapper缺辅助脚本退出2，末rebase只静态核查，均保留限制。

### TensorRT-LLM修overlap下Kimi-K3.1 draft历史回退
 [NVIDIA/TensorRT-LLM #23164](https://github.com/NVIDIA/TensorRT-LLM/pull/23164)（2026-12-02T06:53:42Z，`main@27907c44e70e`）。

context chunk forward后、释放旧页前先在host发布draft history，晚到device readback不能把position倒退，避免下一步依据旧历史检查已释放页而missing-pages失败。 **实践与建议：**Rubin DEP16 NVFP4、DFlash2 K4、1024并发、8192入1024出，开启overlap回执+7%输出/GPU使用固定2.46接受，不能当真实接受率下单补丁加速。

### TensorRT-LLM按checkpoint block识别MTP专家精度
 [NVIDIA/TensorRT-LLM #22096](https://github.com/NVIDIA/TensorRT-LLM/pull/22096)（2026-12-02T11:03:41Z，`main@d22f6cb2a18c`）。

DeepSeek-V4的NVFP4 export可能body为NVFP4而MTP专家为MXFP4，现按实际映射的layers.0/mtp块选择格式并在写入前验证scale形状/宽度/global scale，避免把窄MXFP4 scale静默零填成NVFP4、输出错权重。 **实践与建议：**多精度checkpoint加载核body与MTP分别的dtype/scale；这是正确性修复，不是新增统一精度支持。

### TensorRT-LLM R1加载按最后一次读取释放host键
 [NVIDIA/TensorRT-LLM #22797](https://github.com/NVIDIA/TensorRT-LLM/pull/22797)（2026-12-02T16:13:14Z，`main@7d0152449a28`）。

DeepSeek-R1-0528 NVFP4 Modeling V2目标在开始即释放本rank不消费键，并按manifest读取次数在最后消费后mark_consumed_keys，使read-ahead共享buffer及时回收。GB300 dep8每rank旧加载持70–80GB；在线EPLB两tray场景匿名host峰值约580→240–290GB/节点。 **实践与建议：**该host峰值来自含在线EPLB的场景，补丁本身适用无EPLB加载；不等同设备权重或HBM减半。

### TensorRT-LLM Rubin MXFP8专家可沿locality domain切两片
 [NVIDIA/TensorRT-LLM #21708](https://github.com/NVIDIA/TensorRT-LLM/pull/21708)（2026-12-02T02:33:38Z，`main@9369d52362cf`）。

SM107 MXFP8 fused FC1+FC2按专家中间通道分两domain：FC1沿N、FC2沿K与scale一起切，expert shards成为唯一权重副本；共享reset/量化一次后并行执行并合出结果，资格还受依赖、dtype、shape、activation、EPLB与finalize约束。 **实践与建议：**PR正文主要为自动审阅摘要，源码路径已核；未取得当前head完成CI回执，不宣称全shape提速或长期稳定。refit重分配与既有CUDA图地址兼容性应由部署方复核。

### OpenEngine编码拆分采用独立Encode与显式release
 [NVIDIA/TensorRT-LLM #21639](https://github.com/NVIDIA/TensorRT-LLM/pull/21639)（2026-12-02T23:13:39Z，`main@14e20e90eb5c`）；[ai-dynamo/dynamo #19289](https://github.com/ai-dynamo/dynamo/pull/19289)（2026-12-02T21:51:00Z，`main@34e51b5c86b0`）。

TRT-LLM以Encoder.Encode返回native opaque reference，Generate消费encoded_media，ReleaseEncodedMedia回收已完成输出，Abort取消活跃请求；支持E+PD和E/P/D。Dynamo保留必须Encoder/Prefill阶段，worker消失不授权decode跳过，释放回原producer并保活在途传输。 **实践与建议：**标准HTTP和跨host B200验收使用新runtime/sidecar及checksum确认的TRT-LLM overlay，未资格化未修改stock nightly；vLLM无release支持时仍走consume-before-cancel，不能套用同一取消语义。

### Dynamo Live Retune改由operator声明绑定运行条件
 [ai-dynamo/dynamo #19493](https://github.com/ai-dynamo/dynamo/pull/19493)（2026-12-02T15:09:42Z，`main@bde01468e794`）。

Planner组件retune设置显式绑定frontend、trace RWX PVC、admin端口与路由startup值，移除对其他进程环境/脚本/入口的重建解释；观察实际Pod挂载及完整收敛后窗口再调优，旧结果受绑定隔离。默认关闭，启用须恰一frontend/一Planner。 **实践与建议：**当前仍有限直接flag检查、非完整有效配置证明；#19552兼容接口仍后续。focused215项通过，但更广3217通过/3跳过/2失败归于旧SDK；不要称全套全绿。

### LMCache SGLang MP缓存键纳入模型revision
 [LMCache/LMCache #6726](https://github.com/LMCache/LMCache/pull/6726)（2026-12-02T03:57:39Z，`dev@851a4d9b1f12`）。

同一model path不同权重revision现在以lmcache.tag.revision区分lookup/store/retrieve与lock释放，避免跨版本重用相同token前缀KV；未配置revision可继续既有untagged条目。 **实践与建议：**共享KV以完整不可变commit指定--revision；branch/tag名称移动仍不改变字符串identity，不能解决浮动ref污染。

### FlashInfer批不变采样归约追上训练形状，量化主机开销同步下降

收益来自保留归约树的执行布局与减少Python/主机工作，而非放松数值标准。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [flashinfer-ai/flashinfer #10261](https://github.com/flashinfer-ai/flashinfer/pull/10261)；2026-12-02T22:02:43Z；`193fc3ccbacd` | softmax/log_softmax/log_probs为大词表训练行数引入重读cluster、按对齐类加载和只启动有效CTA；小批decode派发不变。B200独占、每次冲L2、30次CUPTI均值，fp32九词表×三算子×三行数81格相对同场vLLM核几何均值由1.13到1.78，落后格由38降1；这是算子比率，非整步RL加速。CPU精确模型校核配置空间逐位一致。 |
| [flashinfer-ai/flashinfer #9912](https://github.com/flashinfer-ai/flashinfer/pull/9912)；2026-12-02T22:03:22Z；`76f90ef9495d` | 缓存NVFP4全局尺度常数、传递已有operand并去掉每次import/view，减少批不变量化器主机开销；不是cuDNN新迁移API已自动包含同一缓存。 |
| [flashinfer-ai/flashinfer #10279](https://github.com/flashinfer-ai/flashinfer/pull/10279)；2026-12-02T20:00:49Z；`7a08dc527b0e` | CuTe DSL4.9下inner_steps循环改为trace期展开，修复批不变核编译兼容；部署不能只拣性能PR而漏编译修复。 |
| [flashinfer-ai/flashinfer #10258](https://github.com/flashinfer-ai/flashinfer/pull/10258)；2026-12-02T02:46:46Z；`0dcec8b6d783` | QK-MXFP8对peer S槽只wait、不重复acquire，恢复每槽一次acquire/commit，兼容DSL4.8/4.9检查；等待顺序不变。 |

**实践建议：**训推一致性团队考虑复现，固定词表、dtype、行数、flush与主机计时口径；先纳入组合兼容修复。

### cuDNN varlen开始承接分页KV，公开选择器仍阻挡部分批不变调用

PyTorch provider的内部可服务域扩大，公开API是否能路由到它仍有独立限制。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [NVIDIA/cudnn-frontend #3074](https://github.com/NVIDIA/cudnn-frontend/pull/3074)；2026-12-03T00:13:26Z；`cc0a40d66775` | install_sdpa_overrides路径接纳分页KV与batch_invariant；单query/sequence改声明dense以命中decode核。num_splits=1映射BATCH_INVARIANT，没有相应plan就退Flash；但Torch公开varlen selector仍拒cuDNN的所有num_splits，该调用暂不能经公共选择器进入provider。分页仅前向，num_splits>1拒绝。 |
| [NVIDIA/cudnn-frontend #3014](https://github.com/NVIDIA/cudnn-frontend/pull/3014)；2026-12-02T21:53:08Z；`8a100cc170ab` | FP8 forward保留E4M3概率尾并按Scale_S×Descale_S缩放输出，修复低精度尾和尺度组合；应验证最终数值路径而非只看placement变化。 |
| [NVIDIA/cudnn-frontend #3076](https://github.com/NVIDIA/cudnn-frontend/pull/3076)；2026-12-02T17:30:05Z；`bf175b6e5746` | B200/B300分页D128、THD单query每序列时禁backend engine10，避免不合适计划；这是限定图形的派发保护。 |

**实践建议：**服务集成团队核查真实入口、fallback和图cache key，不能把provider单测通过写成全部公开调用已切换。

### FlashInfer新增多项专用后端：部分已是auto候选，均有严格合同

标题中的“specialized”不等于必须显式开启。最终实现把部分路径加入auto；也不能因此泛化到整个模型族。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [flashinfer-ai/flashinfer #9579](https://github.com/flashinfer-ai/flashinfer/pull/9579)；2026-12-02T10:26:35Z；`7d7a8146674b` | SM90 FP8 block-scale MoE是MoELayer默认auto候选，BF16输入/输出和DeepSeek堆叠布局；仅指定token bands可用。不是flat cutlass_fused_moe内部的新默认。 |
| [flashinfer-ai/flashinfer #9581](https://github.com/flashinfer-ai/flashinfer/pull/9581)；2026-12-02T09:45:33Z；`e219c8a47697` | SM90 latent MoE：56专家/top16、H3584/I3072、原生group32 MXFP4、SiTU。MoELayer默认候选拒EP；flat API另支持rank-partial。最终改FP32累加再BF16舍入，早期BF16 atomic精度描述已过时。 |
| [flashinfer-ai/flashinfer #9572](https://github.com/flashinfer-ai/flashinfer/pull/9572)；2026-12-02T07:50:45Z；`4e75b66ee95a` | SM120 NVFP4 W4A16为128专家/top6、H2688/I1856、ReLU²的默认MoELayer候选，严格token白名单，不代表通用NVFP4 MoE。 |
| [flashinfer-ai/flashinfer #9573](https://github.com/flashinfer-ai/flashinfer/pull/9573)；2026-12-02T05:46:22Z；`0e4063530462` | SM120 FP8 block-scale为Qwen3.6-35B-A3B几何256专家/top8、H2048/I512，auto默认候选但须device profile与token allowlist。 |
| [flashinfer-ai/flashinfer #9571](https://github.com/flashinfer-ai/flashinfer/pull/9571)；2026-12-02T05:15:27Z；`f18a63c3d3fb` | SM120 blockwise FP8 GEMM的auto仅对白名单形状选specialized；显式指定不静默换其它融合后端，不可服务时有可组合torch路径。修正N不128对齐的读取。 |

**实践建议：**升级需记录实际backend命中和kill switch，按最终MoELayer入口验收；SM120这两项专用MoE不保证逐位重复，应按确定性需求选择后端。建议在受支持工作负载复现，不搬用单核峰值估算所有请求。

### 稀疏注意力和MTP新增专用核，索引布局与缩放是采用前提

几个新核分别服务不同阶段，生产索引与消费索引之间仍需严格适配。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [flashinfer-ai/flashinfer #9585](https://github.com/flashinfer-ai/flashinfer/pull/9585)；2026-12-02T07:41:33Z；`58c61b460603` | GB300/SM103 DSV4.1 masked/SWA sparse MLA、BF16 dense KV，在严格allowlist下auto选择新核；13个捕获验证类按API边界作者加权几何均值2.30倍，相对FlashInfer0.7.4。不是整个模型吞吐。 |
| [flashinfer-ai/flashinfer #9584](https://github.com/flashinfer-ai/flashinfer/pull/9584)；2026-12-02T06:38:30Z；`7e4fb7f35934` | SM103 MiniMax类context核要求FP8 Q、token-interleaved分页FP8 KV、page128、16Q/1KV、D128；新增backend-neutral入口auto只在allowlist走specialized。 |
| [flashinfer-ai/flashinfer #9589](https://github.com/flashinfer-ai/flashinfer/pull/9589)；2026-12-02T06:38:17Z；`d4b35aa7db47` | SM107新增QSA top-k生产端，输出[T,2052]含本地token id与valid count；不能直接交给不同布局的qsa_indexed_forward。 |
| [flashinfer-ai/flashinfer #9577](https://github.com/flashinfer-ai/flashinfer/pull/9577)；2026-12-02T02:25:16Z；`aa12b9ae0d45` | SM90分页MTP验证固定8Q/1KV、D128、page16、每请求6query、B≤128、KV≤262144。正有限descales和logit下界属调用方前提，非运行时device扫描；最终PV用BF16，注意指数范围与精度权衡。 |
| [flashinfer-ai/flashinfer #10234](https://github.com/flashinfer-ai/flashinfer/pull/10234)；2026-12-02T18:34:37Z；`bd4e0669e217` | SDSA indexer新增无scale FP8 Q/K原值点积、FP32累加；SM10x三算子扩展，非SM10x Triton仍仅BF16。逐query共同缩放不改排名，但key相关scale若不同就不能据此省掉恢复。 |

**实践建议：**推理团队按入口、KV ABI、索引编码和per-sequence尺度复现；不能仅比较同名“稀疏注意力”核。

### ATOM以事件替换设备同步，并延后P/D早交接的外部计时起点

关键变化是把同步范围收窄到目的缓冲区真正安全的边界，并把排队与已提交prefill分开。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/ATOM #4064](https://github.com/ROCm/ATOM/pull/4064)；2026-12-02T11:59:36Z；`50a1bd2784f8` | Mooncake decode写请求线程轮询接收事件，替代hipDeviceSynchronize；事件在runner流排在旧forward/复用staging scatter之后。MI355X 16卡、DSV4.1 Flash、c2048 AgentX，作者trace均步43.86→39.18ms、616步中≥3ms空闲为0，属于该trace证据。 |
| [ROCm/ATOM #3976](https://github.com/ROCm/ATOM/pull/3976)；2026-12-02T13:32:05Z；`8ccfdb0aeb0f` | ATOM_PD_EARLY_HANDOFF默认1，仅首个正prefill commit才回复D，排队/Store HOLD不启动外部deadline、不占D资源。必须搭配#4044冷rail修复；功能验证有72,108请求零非预期失败，但不构成性能A/B。 |
| [ROCm/ATOM #4044](https://github.com/ROCm/ATOM/pull/4044)；2026-12-02T07:26:49Z；`77b3a043fdfa` | rail pool惰性初始化不阻塞已ready rails；与默认早交接组合必须纳入，否则冷启动可触发lookup超时空响应。 |
| [ROCm/ATOM #3997](https://github.com/ROCm/ATOM/pull/3997)；2026-12-02T07:13:22Z；`6859ec0f9805` | MoRIIO_VERIFY可选摘要按4MiB片有界扩大int64；MI455X 131072token旧scratch1728/6144MiB降132/99MiB且摘要相同，最终review小改未重新GPU测。verify=0路径不变。 |

**实践建议：**P/D服务团队优先核对以上组合与流假设；在本机验证排空、取消、冷启动和trace，不能把单项trace差直接外推全部负载。

### ATOM自适应prefill存在交互性与首词元延迟取舍，lockstep放置最终改回可选

最终patch比早期描述更保守：默认调度策略未切换，固定周期下限仍在。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/ATOM #3647](https://github.com/ROCm/ATOM/pull/3647)；2026-12-02T02:17:07Z；`a58762f473cc` | adaptive按实测prefill及后续扰动成本、decode截距和持续backlog选择FIRE；最终_FLOOR_TICKS=40，backlog同样受下限约束，初始ramp/must-fire例外优先。interval仍默认。8×MI355X、DSV4.1 Flash DEP8、900s A/B/B/A，相对部署recipe的fixed40/2000ms，c128–384吞吐±0.34%、交互p90约+2–4%，TTFTp90从1.40→1.81、2.21→2.52、3.70→4.20s。另以主线adaptive（db9333644、旧4步下限）作对照，DSparkK5+shared cache/Store配置c512吞吐-5.6%、交互p90+33.2%、TTFTp90 1.77→9.17s；基线不同，不能混表。不是无代价统一加速。 |
| [ROCm/ATOM #3837](https://github.com/ROCm/ATOM/pull/3837)；2026-12-02T02:17:39Z；`5011db3048e6` | share_cache新增按最忙rank的组步时增量放置，平衡prefill队列、decode宽度与prefix tier加载。P/D保持旧规则。 |
| [ROCm/ATOM #4074](https://github.com/ROCm/ATOM/pull/4074)；2026-12-02T04:05:39Z；`2afe9d972593` | 紧随上一项，把LockstepCostPlacement改为--dp-share-cache-lockstep显式开启，默认恢复SharedWorkPlacement；真实KV字节成本及默认启用A/B仍留待后续。不能只摘#3837当当前默认。 |

**实践建议：**考虑在业务SLO下复现调度策略；同时比较吞吐、交互速率和TTFT，保留最后合入的默认值。

### ATOM草稿头DP分片、路由融合与MiniMax拓扑保护

多个改动缩减decode启动和权重读量；各自准入条件须分别固定。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/ATOM #3939](https://github.com/ROCm/ATOM/pull/3939)；2026-12-02T09:51:04Z；`d8bd41506393` | DSV4.1 greedy DSpark在纯DP一致行数下真正启用DP draft argmax：词表头每rank只读V/DP，聚合局部最大值，按M padding保位模式。lossless sampled block不改，不是所有draft都默认同收益。 |
| [ROCm/ATOM #3938](https://github.com/ROCm/ATOM/pull/3938)；2026-12-02T09:45:27Z；`1dbaa06ee00d` | DSV4.1≤128rows在gate GEMM之后一次launch完成top6路由、EPLB映射/记账及必要shared remap；修正早期原型Inf和舍入差异。gate GEMM本身未融合。 |
| [ROCm/ATOM #3906](https://github.com/ROCm/ATOM/pull/3906)；2026-12-02T07:55:22Z；`f84d37b200cd` | MiniMax-M3.1开DP attention时禁indexer CP；多KV head block table直接gather且位置优先。作者未完成最终head的TP4+DP attention完整启动验证。 |
| [ROCm/ATOM #3866](https://github.com/ROCm/ATOM/pull/3866)；2026-12-02T05:16:44Z；`9f29a2d4264b` | MiniMax PP场景KV从拥有该stage的进程发送，避免用其它stage缓冲区解释传输；仅相应P/D开关路径。 |
| [ROCm/ATOM #4112](https://github.com/ROCm/ATOM/pull/4112)；2026-12-02T14:41:10Z；`0d1da623a472` | 文档新增每并发最优测得P/D配方，12–16×MI355X、AgentX 3600s、c256–2048，报告SA tok/s/GPU而非普通输出token/s。各点硬件/布局不同，c768还受Mooncake QP ERR问题；不能直接当同资源算法对照。 |

**实践建议：**推理团队深读配方及组件状态；先确认greedy/采样、DP/TP/PP和统计口径。

### AITER低精度decode补齐融合量化与稀疏MLA，但小批有负收益

新路径覆盖具体形状；平均收益与慢形状都应进入复现设计。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/aiter #8665](https://github.com/ROCm/aiter/pull/8665)；2026-12-02T03:27:58Z；`8919dc2568ec` | gfx950 DSV4.1 TP4 a8w4的32/64/128桶stage1直接出MXFP8，省中间BF16量化launch；MI355X作者真实routing核11–15%、vLLM无投机c32–128约4%吞吐，不外推到别的投机/EP配方。 |
| [ROCm/aiter #7415](https://github.com/ROCm/aiter/pull/7415)；2026-12-02T03:41:47Z；`423e5562b6f9` | gfx950 opt-in FP8 flat-row MTP MLA，CPU planner+stage1+BF16 partial merge；MI355X qlen6/B≥4时相对upstream opus，96head+CP约1.06–1.81倍、12head约1.09–1.23倍，但B1–2的12head有0.80倍慢形状；默认未换。 |
| [ROCm/aiter #8871](https://github.com/ROCm/aiter/pull/8871)；2026-12-02T10:04:29Z；`878c64b602aa` | SiLU-mul直接出group32 MXFP8，目标逐字节等于先激活再量化，需对应module_activation契约。 |
| [ROCm/aiter #8612](https://github.com/ROCm/aiter/pull/8612)；2026-12-02T14:06:31Z；`28e9b0780107` | gfx950 packed BF16 GDR decode前校验math.isfinite(scale)，堵NaN绕过固定scale比较后全NaN输出；合法固定scale行为不变。 |

**实践建议：**考虑在受支持shape复现；成本估算必须保留小批负收益和kernel/模型层级差异。

### 昇腾KV生命周期：异步存取分界、HiSparse层推送与独立SSD预取

同属KV功能，但准备、传输完成与可复用时间不同，须按组合读取。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [vllm-project/vllm-ascend #23833](https://github.com/vllm-project/vllm-ascend/pull/23833)；2026-12-02T14:39:09Z；`67bb1026255d` | AscendStore GET预取与layer-end PUT解耦，最终只在save_kv_layer路径提交PUT；撤回PR中途新增的pre-attention Store hook。复用HBM等待上次PUT与layer-end save event；FA3最终无净改动。 |
| [vllm-project/vllm-ascend #23495](https://github.com/vllm-project/vllm-ascend/pull/23495)；2026-12-02T10:31:40Z；`438c1fe1ea00` | Mooncake V2 producer push把offloaded Prefill的恢复prefix和新KV逐层写到HiSparse Decode Host及Indexer；WRITE完成后才能复用source slot。双端layerwise+MemFabric及Decode eager Host mirror等配置必需，非所有P/D默认路径。 |
| [vllm-project/vllm-ascend #22197](https://github.com/vllm-project/vllm-ascend/pull/22197)；2026-12-02T00:58:12Z；`71c339c5e637` | enable_ssd_prefetch与本地SSD所有权解耦，使不贡献DRAM的client也能预取。默认off，独立Ascend部署另需Mooncake#5598/#5938，未更新依赖pin且不能运行时识别远端缺修复。 |
| [vllm-project/vllm-ascend #24337](https://github.com/vllm-project/vllm-ascend/pull/24337)；2026-12-03T00:04:58Z；`f3c51bcdf83f` | SFA内恢复共享注册并在相应scope准备staging，修复KV transfer注册/布局边界。 |
| [vllm-project/vllm-ascend #22716](https://github.com/vllm-project/vllm-ascend/pull/22716)；2026-12-02T01:10:03Z；`16fc3647f218` | HiSparse以16-row子页PA_BSND和统一staging处理shared slab stride及PCP padding；避免为整128页对齐浪费容量，并保护-1 padding索引。 |

**实践建议：**KV团队按源/目的内存、prefetch与PUT完成信号复现，先验证独立Store、混合状态和padding组合。

### mlxcel形成持久输入、FP8池和整步图组合，外部KV仍只有合同

这些变化为实际服务减少host构造和launch，但默认行为须以最后PR为准。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [lablup/mlxcel #3695](https://github.com/lablup/mlxcel/pull/3695)；2026-12-02T13:26:38Z；`22ee939275bf` | CUDA pooled decode输入写pinned staging、最多两次异步拷贝到固定device buffer，按统一bucket pad；dense/cache族不自动全纳入。 |
| [lablup/mlxcel #3693](https://github.com/lablup/mlxcel/pull/3693)；2026-12-02T11:57:29Z；`d4fd7f04d1cf` | SM89+分页池可用FP8 E4M3、每层K/V scalar scale，池字节减半；dense缓存仍FP16，超过±448会饱和，容量比不等于质量无损。 |
| [lablup/mlxcel #3680](https://github.com/lablup/mlxcel/pull/3680)；2026-12-02T07:31:37Z；`aa52c2f6ed1d` | 权重加载后prefill profile并按逐层KV几何规划显存，默认util0.90；预算不够显式拒启动。 |
| [lablup/mlxcel #3714](https://github.com/lablup/mlxcel/pull/3714)；2026-12-03T00:35:10Z；`517ede2d7b0e` | CUDA整decode步图按bucket捕获；可lookahead的多row tick默认保pipeline，单row/不能lookahead才replay，always另可强制。最终对Gemma4重新默认paged sliding，Gemma3 CUDA仍dense；不沿旧#3676概括两者。 |
| [lablup/mlxcel #3694](https://github.com/lablup/mlxcel/pull/3694)；2026-12-02T19:44:20Z；`4837c0d3dd54` | Qwen4预填充score按key/query切tile、decode按物理stride有序gather；Spark 64位置top1一致但logit非逐位，未覆盖多chunk prefill/allocator peak。 |
| [lablup/mlxcel #3712](https://github.com/lablup/mlxcel/pull/3712)；2026-12-02T19:27:44Z；`9a20732b1ef6` | external prefix shard只有v1 host codec、identity/digest和内存adapter完整层manifest合同；明确尚未接持久化、调度/真实分布式服务，不能写成外部KV部署已可用。 |

**实践建议：**小型服务栈团队深读组合与默认变化，复现需同时报告graph命中、缓存精度和lookahead选择。

<a id="topic-5"></a>
## 开源工程

### TensorRT-LLM 1.4.0rc5仍有KV V2容量与80GB启动风险
 [NVIDIA/TensorRT-LLM v1.4.0rc5](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc5)（2026-12-02T03:12:03Z，`d4314fac7000`）。

12月2日03:12Z发布RC，集成Kimi K3.1、Inkling2及多项Modeling V2目标。官方Known Issues明确：chunked prefill请求超KV容量时默认V2可令服务整体停止；大词表或VL在单80GB默认配置可能OOM，Qwen3.5 MoE配FP8 KV/64token块在B200/GB200/B300/GB300可能hang或错输出。 **实践与建议：**按RC评估，勿当稳定版；NGC release container未带Mooncake transfer engine，需独立匹配依赖。

### Transformers 5.25.1正式补丁版
 [huggingface/transformers v5.25.1](https://github.com/huggingface/transformers/releases/tag/v5.25.1)（2026-12-02T17:30:34Z，`377606c5730c`）。

12月2日17:30Z发布，集成tokenizer控制token清理、Gemma4 TP、past recording默认值和Hub kernel兼容修复；具体kernel边界见本节兼容条目。 **实践与建议：**这是5.25.0后的补丁集成事件，不重复昨天默认启用Hub kernels的发布原文。

### LMCache 0.5.9正式版切换默认多进程传输
 [LMCache/LMCache v0.5.9](https://github.com/LMCache/LMCache/releases/tag/v0.5.9)（2026-12-02T12:05:42Z，`1f3b3a4732d9`）。

12月2日12:05Z正式发布，多进程默认从ZMQ转gRPC并弃用ZMQ，multi-chunk-size贯通注册/integration与unfull tail；release同时汇集paged大传输、chunk-hash lookup、L1容量释放唤醒prefetch及FP8序列化按字节拷贝等变化。 **实践与建议：**升级协调server、connector、client与chunk-size协商；release列出的GCU/NPU等设备集成不等于每后端都有同等端到端性能或验收。

### Transformers 5.25.1修默认Hub kernel兼容，部分映射回退
 [huggingface/transformers #51621](https://github.com/huggingface/transformers/pull/51621)（2026-12-02T17:14:10Z，`main@d1ef0a3fc039`）；[huggingface/transformers #51587](https://github.com/huggingface/transformers/pull/51587)（2026-12-02T09:52:10Z，`main@ec7f52a3313d`）。

5.25.1正式版集成mamba-ssm v6、flash-attn4 v2，改从Hub einops kernel取依赖，修未装pip einops时Mamba2加载失败；activation kernel v2和ROCm RoPE映射开放训练。与此同时暂停EsmFold2 triangle与GB10/Strix Halo的GDN自动映射，后者尚不兼容cache改名且缺反向拒绝。sonic-moe在最终补丁改为revision 4。 **实践与建议：**升级5.25.0默认kernels的环境优先核此补丁；区分移除不兼容快路径与新增模型支持，不沿用早期PR的ep-support说明。

### Megatron修原生Adam续训计数串用
 [NVIDIA/Megatron-LM #7864](https://github.com/NVIDIA/Megatron-LM/pull/7864)（2026-12-02T12:22:01Z，`main@f33a8445f5fc`）。

DistributedOptimizer恢复native Torch Adam时为每个参数clone独立step标量，避免多个参数共享同一计数，保存12步后下次更新竟变14/16步，改变bias correction。作者给12个CPU用例及双进程Gloo真实分片保存/恢复回归，含下一步参数与moments参考比较。 **实践与建议：**native Adam续训核step和下一次更新；这些CPU契约回归没有覆盖完整CUDA/DDP训练。

### Megatron GTP按权重使用序列规划头与MTP通信
 [NVIDIA/Megatron-LM #9237](https://github.com/NVIDIA/Megatron-LM/pull/9237)（2026-12-02T02:17:40Z，`main@fa68218437f2`）。

广义张量并行（GTP）为重复使用的embedding、LM head和多词元预测（MTP）权重建立每链消费计划：buffer仍驻留则复用，余下提前一个gather预取；reduce-scatter按发出顺序排队并在fence收齐。图执行、重算、首轮和无fence循环继续旧链接。16/64/256 GPU代理模型报告吞吐+4.5%–8.1%；256卡86层半深Ultra式模型GBS256，step3097→2962ms，头/MTP阻塞190→57.5ms。 **实践与建议：**按模型深度、GTP/EP拓扑与microbatch复用；公开表未明示GPU型号，不将结果移植到具体硬件。保留整套5项旧失败和38项跳过限制。

### Megatron默认按GPU NUMA节点收窄CPU亲和性
 [NVIDIA/Megatron-LM #9860](https://github.com/NVIDIA/Megatron-LM/pull/9860)（2026-12-02T06:24:33Z，`main@c470f0f95ced`）。

分布式初始化把rank限制到其GPU对应NUMA节点内且本来已获准的CPU，避免GB300双NUMA主机的首次触页把host内存集中在单节点。仅减少现有CPU集合，不扩张；sysfs/NUMA未知或保留CPU过少则告警并维持原亲和性。 **实践与建议：**核启动日志与容器cpuset；已有调度绑核可用--no-bind-to-gpu-numa-node关闭。此PR没有独立吞吐测量。

### Megatron隔离离线蒸馏logits的原地写
 [NVIDIA/Megatron-LM #9824](https://github.com/NVIDIA/Megatron-LM/pull/9824)（2026-12-02T04:41:57Z，`main@cd7b845015fc`）。

StudentLogitsCapture在LM交叉熵前保存可微clone，隔离原生FP32/TE交叉熵的原地覆盖及top-k KL原地减最大值，修TE BF16静默蒸馏错值和FP32反向版本错误。H800、S8192/MBS1/V262144/TP1/BF16整步peak allocated仍36.11GiB，但reserved44.09→48.09GiB，不能称完全无显存代价。 **实践与建议：**KD与LM loss并用优先核梯度和TE overwrite_input；区分allocated峰值、阶段谷值和reserved。

### Megatron参考评分以设备clone替代host备份
 [NVIDIA/Megatron-LM #9857](https://github.com/NVIDIA/Megatron-LM/pull/9857)（2026-12-02T04:29:08Z，`main@527e3a8dee4c`）。

RL加载reference权重前，当前策略state不再逐项搬CPU，改为detach().clone()保留在设备；计算后恢复并删除备份，减少往返搬运。 **实践与建议：**这是host传输与设备临时驻留的取舍；补丁没有整步性能或峰值显存数字，接近显存上限的任务需先评估副本空间。

### Megatron整块CUDA图进入dev，THD与卸载有严格边界
 [NVIDIA/Megatron-LM #5258](https://github.com/NVIDIA/Megatron-LM/pull/5258)（2026-12-02T12:52:19Z，`dev@5182cb5176b6`）。

dev分支新增--cuda-graph-impl chunk_wise：每个流水线/虚拟流水线model chunk的完整decoder block每microbatch槽捕获一对前后向图；THD打包训练末stage可另捕获MTP、head和loss。打包要求MBS1、动态microbatch、显式max-seqlen-per-dp-cp-rank和max对齐；MoE要求静态token形状。MFSDP/FSDP2、动态CP、若干通信重叠及打包GDN/KDA等被拒绝；开发验证TE2.20、GB200，旧TE未测。 **实践与建议：**只称dev已合入。细粒度卸载为每个图槽保留独立pinned host缓冲，host占用按offload字节×槽数增长；勿把“整块捕获”当无条件低显存开关。

### Megatron sparse indexer loss省掉两次重排复制
 [NVIDIA/Megatron-LM #9574](https://github.com/NVIDIA/Megatron-LM/pull/9574)（2026-12-02T02:32:03Z，`dev@a3c3b017b11f`）。

dev的SBHD sparse-loss路径将q与压缩KV的permute视图直接送cuDNN score-recompute，最后一维stride1即可；dense loss仍contiguous。DeepSeek-V4-Flash、mock、GBS512、seq4096、32×B300、120步，step8.56→8.45秒，实际strided-vs-contiguous目标逐位一致。 **实践与建议：**保留sparse、stride和dev分支条件；不可扩写到dense indexer loss或所有布局。

### Megatron修global-batch分位数路由诊断崩溃
 [NVIDIA/Megatron-LM #9538](https://github.com/NVIDIA/Megatron-LM/pull/9538)（2026-12-02T02:17:40Z，`main@318db9932044`）。

global-batch quantile balancing的qb_beta为None，诊断不能对其取负；改读expert_bias，microbatch估计仍读-qb_beta，补两种scope及grad/no-grad指标回归。 **实践与建议：**这是观测指标与稳定性修复，未改变token路由或bias更新算法。

### torchtitan修量化FSDP权重被误判别名
 [pytorch/torchtitan #6179](https://github.com/pytorch/torchtitan/pull/6179)（2026-12-02T23:17:03Z，`main@af4002f385ea`）。

torch_checkpointing不识别__get_tensor_shard__，量化FSDP包装器data_ptr为0，HF加载把不同权重误判同一别名、只加载最后一个，HF导出也因无storage失败。现统一展开storage-backed本地shard并按原mesh/placement重建DTensor，贯穿加载、预热、保存与末步导出。Muse Spark816B案例371项权重留随机初值、首步loss15.64，而BF16参考2.81。 **实践与建议：**已有量化checkpoint应验实际权重、loss与HF round-trip；在含#6187的对照基线上原生async resume此前可运行，不能把所有恢复路径都说成原来损坏。

### torchtitan避免chunked-loss后的重复head all-gather
 [pytorch/torchtitan #6454](https://github.com/pytorch/torchtitan/pull/6454)（2026-12-02T13:22:46Z，`main@65f9a178f32e`）。

chunked CE结束后，如果外层decoder backward还会使用同一FSDP组的norm/embedding且该组不在forward后reshard，则保持已gather权重，交给随后backward收尾。省每microbatch一次head组all-gather；Llama3-8B约1GiB是通信体积示例。单独head组、eval、强制reshard和流水线路径保留原行为。 **实践与建议：**以collective计数和梯度回归验收益，不将1GiB通信减少写成峰值显存减少。

### torchtitan把MoE输出后处理参数归回dense mesh
 [pytorch/torchtitan #6133](https://github.com/pytorch/torchtitan/pull/6133)（2026-12-02T18:48:45Z，`main@4b254c512f11`）。

Dist-MoE输出postprocess在combine回token owner后执行，梯度沿DP/CP/TP分布，应随dense参数归约。改按每个参数声明中是否有EP轴选dense/sparse FSDP mesh，不再按模块位置推断；移除每MoE层每microbatch一次阻塞FP32 EP all-reduce。Muse Spark816B、DP8×CP8×EP64配方为每步496次小collective。 **实践与建议：**保留TP也需归约的布局语义；496是该64卡配方的次数，不是通用速度倍数。

### ATOM多请求Session流：减少消息数量，路由整栈仍分阶段合入

同一实例的请求复用一条gRPC流，每engine step发一条StreamBatch，减少逐请求流的消息开销。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/ATOM #3674](https://github.com/ROCm/ATOM/pull/3674)；2026-12-02T12:50:02Z；`3c51bfe66a51` | Session协议含Submit/Abort/Completions/Rejected，未识别采样字段明确INVALID，n=1，超4096条未读消息则RESOURCE_EXHAUSTED并取消请求。这里只是8PR栈的C段；Session路由启用还依赖后续客户端/路由段。p99 1.2/5.4ms来自CPU stub模型、DP1/4，比较是Completions有无id，不是Session相对Generate的GPU性能。 |

**实践建议：**服务团队深入阅读背压、取消、engine id窗口与协议拒绝规则，不能只用消息数量降低推定真实模型提速。

### PyTorch默认分支：数值等价回退、越界保护与融合扩展

这些PR采用ghstack等落地方式，连接器显示merged=false；本条以默认分支真实commit及patch证明，未伪称普通PR合并。

| 仓库／默认分支提交（UTC） | 技术增量、证据与限制 |
|---|---|
| [pytorch/pytorch `b1871b8b0a52`](https://github.com/pytorch/pytorch/commit/b1871b8b0a52920e6201cd33e0e7495036998d86)；2026-12-02T20:21:11Z | 回退确定性Inductor/Triton FMA舍入变更以恢复GEM v6 B200 PT2数值等价；作者隔离backout修复169 metric mismatch。deterministic不等于跨编译实现相同舍入。 |
| [pytorch/pytorch `b652de4476f5`](https://github.com/pytorch/pytorch/commit/b652de4476f54a12988ed74d85e724a21a56f566)；2026-12-02T13:57:12Z | 首次MKL VML派发用call_once串行预热，规避oneMKL CPU类型懒初始化竞争误选低精度核；不是ATen通用算术精度升级。 |
| [pytorch/pytorch `66c1270f29df`](https://github.com/pytorch/pytorch/commit/66c1270f29df38008294a408e9756a2c7fd8d6fc)；2026-12-02T03:25:45Z | CPU向量tail显式截mask，避免LayerNorm/padding等越界读取未存回的尾lane；数值看似正常仍可能页边界segfault。 |
| [pytorch/pytorch `ba62ad4989ed`](https://github.com/pytorch/pytorch/commit/ba62ad4989edfcad52ccf15775ad32f589f5f7c9)；2026-12-02T04:04:46Z | HIP hsaco且Triton≥3.10静态LDS时动态shared请求设0，防LDS重复计入导致>80KiB分配失败/occupancy下降；旧版本与CUDA不套同规则。 |
| [pytorch/pytorch `33cfc1dfa0f0`](https://github.com/pytorch/pytorch/commit/33cfc1dfa0f0175672713b1684f62fc6fee5b856)；2026-12-02T02:51:08Z | Triton GEMM模板epilogue可融合row reductions，降低中间访存；仅能由模板和融合合法性允许的图采用，未建立统一模型收益。 |
| [pytorch/pytorch `17cbc1bf5f56`](https://github.com/pytorch/pytorch/commit/17cbc1bf5f56337a7378eb4a1e59f9742ffa6930)；2026-12-02T19:39:09Z | B2B GEMM强制IEEE dot、跳FP64并处理pre-SM80 TF32限制，避免融合越过精度条件。 |
| [pytorch/pytorch `de2ecc2d558b`](https://github.com/pytorch/pytorch/commit/de2ecc2d558b67acf4c9edb9880bca7d1854ed04)；2026-12-02T23:39:58Z | decompose-K按输出tile和FP32 workspace筛候选，符号shape/EXHAUSTIVE跳过且不删光；H10064形状作者删27% split，属于搜索成本降低。 |
| [pytorch/pytorch `bddd72dd131a`](https://github.com/pytorch/pytorch/commit/bddd72dd131a66075cc0da96bfd0e3869bfea52a)；2026-12-02T23:31:13Z | extern GEMM preference与prologue upcast新增opt-in knobs，默认中性/关闭，以应对独占微核测时高估并发低功耗下模板优势；需目标负载验证。 |
| [pytorch/pytorch `ced9f4fe140d`](https://github.com/pytorch/pytorch/commit/ced9f4fe140d0e3dbf312d175527ebc9e2b95696)；2026-12-02T19:01:00Z | NIXL transport接受当前accelerator并按非CPU注册VRAM，但硬件传输支持由NIXL backend决定；Intel libfabric工作尚未上游，不能据此宣称全XPU RDMA已完成。 |

**实践建议：**编译/训练团队先核数值与启动配置回归，再测融合；保留真实commit以复现，不用PR状态替代默认树证据。

<a id="topic-6"></a>
## 硬件软件协同

### Transformer Engine：W4A8训练缩小权重侧训推差异，仍有量化与分片边界

新增MXFP4权重×MXFP8激活的自定义recipe。它使训练前向可使用rollout同格式权重；这只关闭权重侧的一类差异，并不保证整模型逐位一致或RL收益。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [NVIDIA/TransformerEngine #3810](https://github.com/NVIDIA/TransformerEngine/pull/3810)；2026-12-02T07:16:22Z；`3326e96e8303` | Linear、LayerNormLinear和GroupedLinear接入：前向行式MXFP4、输入梯度列式MXFP4，均由高精度参数独立量化；权重梯度仍是MXFP8×MXFP8、cuBLASLt。混合GEMM用CUTLASS，要求Blackwell能力10.0+、CUDA≥12.8和权重维度128对齐；MXFP4 Tensor明确不支持FSDP2。GroupedLinear模块支持不等于通用grouped MXFP4存储已支持。未见本PR完整RL收敛/吞吐对照。 |
| [NVIDIA/TransformerEngine #3758](https://github.com/NVIDIA/TransformerEngine/pull/3758)；2026-12-02T19:07:45Z；`1c75162482a2` | parallel_cross_entropy新增grad_quantizer与recipe查询入口。BF16输入且满足MXFP8一维量化条件时，反向直接写编码和尺度，针对有限梯度与先生成BF16梯度再量化逐字节等价；其它条件仍回退量化既有梯度。包含TP及SP消费测试，不是任意精度都免中间buffer。 |

**实践建议：**后训练框架团队深入阅读；分别验收权重导出、方向量化、梯度精度和并行组合，再测目标训练收敛。

### TE融合梯度契约迁移与Userbuffers启动同步修复

一个改动去掉无效梯度占位，另一个修复上游通信语义变化；升级需要同时核对消费者。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [NVIDIA/TransformerEngine #3759](https://github.com/NVIDIA/TransformerEngine/pull/3759)；2026-12-02T05:34:43Z；`eae394040d55` | 真实wgrad已写main_grad时向autograd返回None，删除dummy cache及tied-embedding额外加法。配套Megatron-LM #4680本轮复核仍open/unmerged，不能直接宣布现有所有Megatron配置兼容。 |
| [NVIDIA/TransformerEngine #3978](https://github.com/NVIDIA/TransformerEngine/pull/3978)；2026-12-02T17:50:33Z；`2a01ffff6119` | UB bootstrap交换POSIX文件描述符需要主机屏障。新ProcessGroupNCCL2的work.wait不再保证原先主机阻塞，故显式BarrierOptions.asyncOp=false，仅在返回handle时再wait；TE最低PyTorch2.8已有该字段。 |
| [NVIDIA/TransformerEngine #3864](https://github.com/NVIDIA/TransformerEngine/pull/3864)；2026-12-02T17:37:32Z；`5b532e9ff78a` | JAX FFI initialize阶段显式捕获到TE自有stream，修正初始化工作与XLA执行的流关系；这是初始化/捕图语义修复，不是通用JAX吞吐声明。 |

**实践建议：**优先回归训练启动、通信初始化和梯度hook；不要只升TE再凭空假定框架已完成None契约迁移。

### cuDNN批不变能力覆盖量化、跨步长RMSNorm和Hopper拆分注意力

这些是cuDNN frontend目标分支的源码能力，不代表已进入系统安装的cuDNN稳定包。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [NVIDIA/cudnn-frontend #2933](https://github.com/NVIDIA/cudnn-frontend/pull/2933)；2026-12-02T07:38:59Z；`e781a2942f78` | 新增独立MXFP8/MXFP4/NVFP4量化函数，按行编码/尺度与批组成无关；从FlashInfer迁入实现而无运行时依赖。该API不走graph numerical note；不含NVFP4 4over6，也未包含FlashInfer #9912主机缓存，浮点global_scale仍每次device fill。SM100作者187pass/9skip，未提供跨全部架构统一保证。 |
| [NVIDIA/cudnn-frontend #3016](https://github.com/NVIDIA/cudnn-frontend/pull/3016)；2026-12-02T16:25:56Z；`3e26ec47e813` | 批不变RMSNorm可直接处理较宽buffer中的跨步长行，例如576列中的512列，避免pack复制；拒负row stride等不可服务布局。仅graph forward；作者相对先复制路径2–4倍不能读成相对所有RMSNorm均提速。 |
| [NVIDIA/cudnn-frontend #3019](https://github.com/NVIDIA/cudnn-frontend/pull/3019)；2026-12-02T16:25:45Z；`2446f66f2f4e` | Hopper每CTA处理绝对512-key chunk，按降序有序fixup，保持fused路径位模式；KV_CHUNK_SPLIT=1011为性能布局开关。H100/H200、BF16 D128、32/8 heads的低批decode受益，但并非任意scale/bias图可服务。 |

**实践建议：**对批不变要求强的后训练和低并发服务值得深读；采用前核dtype、布局、正scale/no-bias条件和硬件验证域。

### cuDNN原生JAX线性注意力与确定性反向扩展到Rubin

共享FROST执行器减少框架桥接；支持范围、确定性范围与默认派发优先级分别成立。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [NVIDIA/cudnn-frontend #2537](https://github.com/NVIDIA/cudnn-frontend/pull/2537)；2026-12-02T20:25:32Z；`36adca074564` | 为GDN/GDN2/GDP/Mamba2新增JAX前反向及连同KDA的上下文并行summary；打包BF16/FP16、SM100/103/107、JAX≥0.9.1，新家族CuTeDSL≥4.8.1。仅一阶反向；共享参数梯度定形replay可逐位复现，重打包仍可能改变字节。最新review跟进未真机验证SM103/107及多进程，不能将较早B300资格结果当全部新路径已验证。 |
| [NVIDIA/cudnn-frontend #3041](https://github.com/NVIDIA/cudnn-frontend/pull/3041)；2026-12-02T02:22:14Z；`a65bb1630fbb` | Rubin接纳D64/D128确定性pair与dense D256原子无关反向；THD D256仍typed decline，相关FP8/MXFP8行不能因此全获确定性。 |
| [NVIDIA/cudnn-frontend #3042](https://github.com/NVIDIA/cudnn-frontend/pull/3042)；2026-12-02T23:33:54Z；`9b3f7974bb80` | FP8 D128确定性请求使用固定归约的dK/dV+dQ pair，SM107扩大FP8/MXFP8反向覆盖；D256 MXFP8走Rubin专属行。仍排在backend之后，不能说新核已默认领先；部分shape比backend慢。 |
| [NVIDIA/cudnn-frontend #2968](https://github.com/NVIDIA/cudnn-frontend/pull/2968)；2026-12-02T03:05:56Z；`bc1f0bc85820` | 修正grouped GLU Hadamard的packed TMEM存储，是低精度布局正确性修复。 |

**实践建议：**JAX与新硬件训练团队深入阅读qualification报告，区分硬件真正执行、模拟target选择和尚未验证组合。

### cuDNN分组wgrad减少描述符开销，SDPA派发继续按shape收窄

分组wgrad可有稳定局部收益；注意力启发式调整不能相加成模型收益。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [NVIDIA/cudnn-frontend #2948](https://github.com/NVIDIA/cudnn-frontend/pull/2948)；2026-12-02T19:57:25Z；`8ef997471bdb` | MXFP8 wgrad改host-built全局TMA描述符、短专家复用A；GB200五MoE形状×EP4/8×两权重梯度、每rank8192 routed tokens，相对stock核时间几何均值0.891/0.899（两scheduler）。BF16宽tile为0.960/0.982；caller-owned claim counter分拆launch与PDL为opt-in，默认数值保持。 |
| [NVIDIA/cudnn-frontend #3086](https://github.com/NVIDIA/cudnn-frontend/pull/3086)；2026-12-02T19:46:48Z；`c4e4784efe3d` | Blackwell grouped GLU以128行块配对规范operands，约束低精度数据/scale布局。 |
| [NVIDIA/cudnn-frontend #3057](https://github.com/NVIDIA/cudnn-frontend/pull/3057)；2026-12-02T18:41:00Z；`e7dbfb8b8f59` | Rubin宽head dense KV与D576尾部split准入分开建模，避免统一KV tile规则误判。 |
| [NVIDIA/cudnn-frontend #3090](https://github.com/NVIDIA/cudnn-frontend/pull/3090)；2026-12-02T18:00:46Z；`36305b2788fe` | SM100分页THD D256按物理origin降低索引，修正envelope宽度组合。 |
| [NVIDIA/cudnn-frontend #3073](https://github.com/NVIDIA/cudnn-frontend/pull/3073)；2026-12-02T15:54:03Z；`bf3907fcc647` | SM100/103 FP8 decode拆分成本受滑窗实际范围约束，并调整swap-AB驻留估计。 |
| [NVIDIA/cudnn-frontend #3004](https://github.com/NVIDIA/cudnn-frontend/pull/3004)；2026-12-02T10:33:42Z；`02979c4fe25a` | Rubin D128 multi-Q按完整GQA组打包，支持head-group不能整除旧tile的情形。 |
| [NVIDIA/cudnn-frontend #3044](https://github.com/NVIDIA/cudnn-frontend/pull/3044)；2026-12-02T09:55:13Z；`85d2e1817bea` | SM90 MLA decode扩展head数、page与dense KV准入，仍受对应engine合同约束。 |
| [NVIDIA/cudnn-frontend #3036](https://github.com/NVIDIA/cudnn-frontend/pull/3036)；2026-12-02T04:31:18Z；`b93e47d3b789` | SM107新增packed split-KV D192/V128；与dense D256、FP8等组合不能互推支持。 |

**实践建议：**算子团队按同一shape与调度器复现；分拆新增API、正确性修复和纯启发式选择，保留负收益单元。

### MegaMoE扩展RTX Blackwell和Hopper跨节点EP

端侧/工作站显卡与数据中心互联分别有新路径，支持域与依赖不相同。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [flashinfer-ai/flashinfer #4874](https://github.com/flashinfer-ai/flashinfer/pull/4874)；2026-12-02T20:15:13Z；`77a7a05f7290` | SM120新增原生NVFP4×NVFP4、E4M3 block16 scale、BF16输出MegaMoE，含多rank EP、外层图replay和不均匀路由测试；默认启发式面向DSV4/GLM5.3 Flash，其它模型需调参。 |
| [flashinfer-ai/flashinfer #5374](https://github.com/flashinfer-ai/flashinfer/pull/5374)；2026-12-02T06:19:49Z；`f6f6e3da4332` | Hopper pull式MegaMoE用NCCL GIN跨节点：rail peer接RDMA token、节点内归约结果再put回；需nccl4py0.6.0、NCCL2.32.3与llvmlite位码内联。单节点不引入该依赖，不能把新互联机制当所有部署立即可用。 |
| [flashinfer-ai/flashinfer #9766](https://github.com/flashinfer-ai/flashinfer/pull/9766)；2026-12-03T00:41:03Z；`c9c42d256c14` | B300 FC2新增store-warp、N tile swizzle及L2 hint tactic，受fused finalize/BF16等约束，Rubin/localized/swapAB拒绝；作者Qwen3.8 Flash-Next形状10K/20K token仅约1.05/1.03倍微核收益。 |

**实践建议：**对应硬件和EP团队深入阅读；先核同步workspace生命周期与依赖版本，再测跨节点吞吐和尾时延。

### AITER并发排序、长张量寻址和BF16舍入修复值得先于调参采用

这些问题会产生静默错值、NaN或故障，短串行测试不一定触发。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/aiter #7349](https://github.com/ROCm/aiter/pull/7349)；2026-12-02T07:53:17Z；`4fb090db3246` | FlyDSL MoE排序p23在读取专家边界与复用LDS之间补barrier；无expert mask且同CU并发时会错写排序/漏行。作者DSV4.1 TP4投机重叠5分钟从数千NaN步到0，不代表全部长压已覆盖。 |
| [ROCm/aiter #8931](https://github.com/ROCm/aiter/pull/8931)；2026-12-02T07:26:16Z；`a84010d11a4d` | varlen attention backward预处理补64位offset，避免q_start×stride_m在2^31元素后回绕、静默污染dQ/dK/dV；主反向已有flag不能保护漏转型预处理。 |
| [ROCm/aiter #9026](https://github.com/ROCm/aiter/pull/9026)；2026-12-02T05:01:32Z；`7bdd03748f7b` | dao_ai反向仅在最大实际stride offset/dropout跨度超32位时启int64，并纳入autotune key；全量int64曾与Triton3.9寄存器压力/LLVM误编译交互。 |
| [ROCm/aiter #8929](https://github.com/ROCm/aiter/pull/8929)；2026-12-02T05:59:58Z；`a9fb0c1577f8` | gfx950 HGEMM output行先转64位再乘N；M32768/N67584输出超2^31元素原会故障。split-K原子buffer offset仍有FlyDSL32位约束，不可说所有超大tensor均解决。 |
| [ROCm/aiter #9011](https://github.com/ROCm/aiter/pull/9011)；2026-12-02T10:59:38Z；`0dbaa95c4ab2` | gfx942 BF16 scatter从截断改RNE，符合FP32累加后BF16舍入；未测性能，原CI模块hash未绑定，不能宣称由某一历史PR引入。 |
| [ROCm/aiter #8497](https://github.com/ROCm/aiter/pull/8497)；2026-12-02T02:30:14Z；`51d3006807ec` | 16bit gate半行非整4byte时显式拒绝，gelu_fast不完整向量改安全tail核，避免跨行与越界访问。 |
| [ROCm/aiter #8753](https://github.com/ROCm/aiter/pull/8753)；2026-12-02T02:18:47Z；`852ac4bd1872` | custom allreduce仅接FP32/FP16/BF16，其它dtype回RCCL，修复FP8以int8载荷传输时错误落自定义核。 |

**实践建议：**训练与推理团队优先回归并发、极长pack、odd shape和低精度路由；别将显式拒绝非法shape写成扩展支持。

### AITER图重捕计数器不再耗尽，shared expert融合保持独立FP8权重

融合的意义在减少launch和读写，不改变shared expert的checkpoint格式。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/aiter #9074](https://github.com/ROCm/aiter/pull/9074)；2026-12-02T23:09:06Z；`9b1dc9035b8d` | MiniMax QKV链epoch计数改每(device,stream)一组，移除每capture占用且永不归还的512组池。图必须按capture stream次序replay，不能并发重放共享组；不同stream独立。 |
| [ROCm/aiter #8878](https://github.com/ROCm/aiter/pull/8878)；2026-12-02T16:38:37Z；`1f9a7fb502fb` | DSV4.1 shared_in在MegaMoEV2内计算FP8 shared expert并加路由结果；shared仍MXFP8、routed仍MXFP4，不是把shared改FP4合并进路由专家。独立落main，不需已关闭#8491。 |
| [ROCm/aiter #8889](https://github.com/ROCm/aiter/pull/8889)；2026-12-02T13:30:35Z；`63fbeade29d4` | gfx1250 packed-A先计算storecnt字段是否容得下：H7168的64计数超6bit63而回退，H5120保旧路径；避免预编译启动失败。 |
| [ROCm/aiter #7449](https://github.com/ROCm/aiter/pull/7449)；2026-12-02T12:00:24Z；`a7752f188216` | gfx1250 PTPC小批split-K可把FP32 partial交给消费者归约，省单独reduce；仅匹配shape且消费者正确承接才成立，任意view不能当已完成输出读。 |
| [ROCm/aiter #6586](https://github.com/ROCm/aiter/pull/6586)；2026-12-02T05:30:19Z；`ae00d9765580` | 修多block FP16/BF16 top-k重复id/漏kth和-inf不足时未初始化id；Python wrapper传workspace使图可捕获，裸调用缺workspace仍可能hipMalloc。 |
| [ROCm/aiter #8310](https://github.com/ROCm/aiter/pull/8310)；2026-12-02T02:38:09Z；`9a9223091a68` | gfx1250 allreduce+residual+RMSNorm新增原生group32 MXFP8输出，明确quant_type和quant_dtype组合。不要把旧per_1x32默认MXFP4误写为已全面切MXFP8。 |

**实践建议：**训推sleep/wake与MoE团队深入阅读同步及输出所有权合同，再测真实图重捕和消费者组合。

### MoRI新增可选L2释放防护、SDMA队列准入与GEM跨进程注册

内存生命周期与doorbell可达性是正确性条件，单纯同步stream不能替代它们。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/mori #1133](https://github.com/ROCm/mori/pull/1133)；2026-12-02T10:19:10Z；`5fa885e8565e` | MORI_FLUSH_L2_ON_UNCACHED_FREE=1在gfx942/950释放uncached页前用加载小code object触发全L2 writeback，默认off。单次约130–145μs、最多保8对象16MB且淘汰unload约1.5ms；可能影响同GPU缓存负载。脏线写入的具体访问尚未定位，属于有证据的workaround，不是驱动根因已修。 |
| [ROCm/mori #1108](https://github.com/ROCm/mori/pull/1108)；2026-12-02T09:43:43Z；`bc8fd569278b` | GPU写SDMA doorbell有32B粒度，旧驱动odd engine前几队列可能写到前一engine；按doorbell对齐选择可从kernel启动的队列，并在已修驱动启用odd engines，不笼统禁一半引擎。 |
| [ROCm/mori #1114](https://github.com/ROCm/mori/pull/1114)；2026-12-02T04:01:18Z；`8516c1f85a2a` | standalone UMBP对HIP GEM buffer走dma-buf/SCM_RIGHTS导入与设备绑定，替代不可用hipIpcGetMemHandle；普通buffer保持旧IPC路径。 |

**实践建议：**通信团队深入阅读驱动版本、缓存成本与失败复现；按自己的驱动和内存allocator开关验证。

### 昇腾新增MC2故障缩容：需冗余专家，外部编排仍参与恢复

DP+EP一rank故障会使全组all-to-all挂起。新NPU后端在上游sentinel框架中补齐超时和幸存rank重路由。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [vllm-project/vllm-ascend #16145](https://github.com/vllm-project/vllm-ascend/pull/16145)；2026-12-02T16:33:23Z；`235cbb71af8b` | 瞬时故障重试可清worker状态并重建DP组；MC2缩容原位重建elastic_info，重新分配专家、刷新路由、按槽重载和重排权重，并dummy验证可运行。要求MRV2、EPLB冗余专家>0、dispatch_v2，拒fused_mc2/层次通信；当前支持unquantized与动态W8A8重载。ft_communication_abort_timeout默认0关闭，需要显式设置；在途请求会中止，不能解释为无损无停顿容错。 |

**实践建议：**多机服务团队深入阅读并考虑故障演练；把外部协调、重载成本、容量缩水和请求重试一起验收。

### 昇腾显存与量化准入修正，优化不应掩盖不受支持shape

修复会改变可用KV预算与fallback选择，须保留设备和模式限制。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [vllm-project/vllm-ascend #22545](https://github.com/vllm-project/vllm-ascend/pull/22545)；2026-12-02T13:57:57Z；`9370b515a0a6` | 普通NPUWorker保Core实测non-KV总量，避免持久分配在增量peak里抵消后高估KV池；310P继承建议仍旧算法。A2/A3有作者验证，不是所有设备容量普涨。 |
| [vllm-project/vllm-ascend #24067](https://github.com/vllm-project/vllm-ascend/pull/24067)；2026-12-02T10:05:17Z；`198e8f91ff1f` | A5 MegaMoe装载完成后释放独立shared线性权重及MXFP8缓存，减少重复HBM；仅eligible generate/EP配置，multistream overlap等消费原层路径明确跳过，不能随意释放。 |
| [vllm-project/vllm-ascend #24239](https://github.com/vllm-project/vllm-ascend/pull/24239)；2026-12-02T13:32:19Z；`94c3aa6dcc89` | W8A8/W4A8 shared-expert local gate-up宽<128或不64整除回LINEAR_WRAPPER；GLM4.6V TP8宽352原warmup失败。BF16本不受影响。 |
| [vllm-project/vllm-ascend #22677](https://github.com/vllm-project/vllm-ascend/pull/22677)；2026-12-02T06:08:07Z；`92b1b3b8b808` | 对不支持的W4A8-MXFP4 routed SwiGLU shard报错，不以错误kernel继续执行。 |
| [vllm-project/vllm-ascend #24023](https://github.com/vllm-project/vllm-ascend/pull/24023)；2026-12-02T11:22:18Z；`43fd43d18185` | 仅声明optional.quarot却缺global rotation map的checkpoint fail-fast；is_rot_used的MTP-only导出不等于全局QuaRot合同，不能误报。 |
| [vllm-project/vllm-ascend #24254](https://github.com/vllm-project/vllm-ascend/pull/24254)；2026-12-02T11:03:03Z；`e4510ee7617f` | PCP O权重gather一次wait失败后仍wait其余handle，再抛首个错误，避免清理漏等待；证据为CPU故障注入。 |

**实践建议：**部署优先回归容量规划、量化TP切分、损坏checkpoint与异常清理，不能只跑正常短请求。

### 昇腾并行重叠与xlite扩展，两个近期能力已回退

同一天有功能交付也有撤回，采用应按最终分支，而非孤立PR的合入顺序。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [vllm-project/vllm-ascend #23353](https://github.com/vllm-project/vllm-ascend/pull/23353)；2026-12-02T08:41:49Z；`ece89b061b5c` | SuperKernel capture排除开关控制的multistream区，保indexer/shared expert重叠。作者A5 ITL减1.5ms，但缺模型、长度、并发等完整配置，不作可横比统一提速。 |
| [vllm-project/vllm-ascend #23352](https://github.com/vllm-project/vllm-ascend/pull/23352)；2026-12-02T08:36:44Z；`92e82f028a64` | xlite0.2.0rc7接Qwen3.5混合GDN与GLM5.3 Flash稀疏MLA适配，含hybrid cache/YaRN与dummy identity；运行时仍RC，支持以GVirt当前guide与测试为准。 |
| [vllm-project/vllm-ascend #24147](https://github.com/vllm-project/vllm-ascend/pull/24147)；2026-12-02T01:41:12Z；`15ba12f6f626` | 撤回#23463的GLM5.3 DFlash2/MTP FULL graph MemCache layerwise支持，本轮不再把原feature当仍生效。 |
| [vllm-project/vllm-ascend #24257](https://github.com/vllm-project/vllm-ascend/pull/24257)；2026-12-02T06:37:04Z；`587d93a76f66` | 撤回#23178非AllGather路径group-wide EPLB负载记录；PR正文含旧设计细节，当前增量为revert，不能将正文重写成已完成修复。 |

**实践建议：**相关部署固定最后源码快照，检查撤回记录和实际命中路径；缺benchmark条件的数值只用于定位复现线索。

### TPU混合MTP、EP push与BF16通信：新增路径和精度成本分开看

训练/推理协同与服务通信分别变化，不是单一开关提升。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [vllm-project/tpu-inference #4062](https://github.com/vllm-project/tpu-inference/pull/4062)；2026-12-02T21:51:51Z；`d63793efdb22` | pure-JAX flax_nnx为非Gemma4 MTP分配draft KV，接hybrid GDN/Mamba prefix scratch、postnorm hidden、FP32 logits编译及RL sync；修多种组合缺口。功能接通不等于全部模型/多host已获得性能证据。 |
| [sgl-project/sglang-torchtpu #2416](https://github.com/sgl-project/sglang-torchtpu/pull/2416)；2026-12-02T07:22:38Z；`ca2f481cc264` | 改通用SGLANG_TPU_MOE_FUSED_EP_KERNEL_IMPL=v2/push/auto；auto≤1024rows/rank选push，未设置保持moe-runner-backend。要求SGLANG_SHARED_EXPERT_TP1=1，push/auto需配套XLA flags；只对准入target层生效。作者v7x2×2×1（4芯片/8TensorCore）、TP8/attn-DP8/EP8、DSV4.1 DSparkK5，GSM8K1319题中v2 97.04%、push96.82%，random-ids 1K/1K decode与8K/16 prefill、c64–512有吞吐改善但c128 median ITL从9.37到10.52ms变慢；不声明统一胜出。 |
| [sgl-project/sglang-torchtpu #2566](https://github.com/sgl-project/sglang-torchtpu/pull/2566)；2026-12-03T00:30:03Z；`1250c30b3b3e` | 最终变量是SGLANG_TPU_DCP_REDUCE_SCATTER_DTYPE，默认bf16，LSE仍FP32而部分attention结果降BF16再reduce-scatter，线缆量减半会改变舍入。作者GLM5.3 Flash TP8/DCP8、FP8 KV、random8K/1K、c16吞吐+1.60%，但load-format dummy，只证明该合成性能；不能作真实权重质量验证。 |
| [sgl-project/sglang-torchtpu #2258](https://github.com/sgl-project/sglang-torchtpu/pull/2258)；2026-12-02T03:08:24Z；`fb645450e5cf` | 隔离P/D decode健康探针，避免探针混入正常处理资源/队列。 |
| [sgl-project/sglang-torchtpu #2497](https://github.com/sgl-project/sglang-torchtpu/pull/2497)；2026-12-02T17:41:20Z；`1653c351bbd1` | true on-policy MoE不再逐次写os.environ，避免全局状态与编译/并发交互；并非完整训练算法新发布。 |

**实践建议：**TPU团队考虑固定权重、芯片拓扑和精度做对照，保留push慢形状与BF16通信误差。

### TPU同步与可执行身份：版本pin和完成Future减少生命周期歧义

源码API开始显式表达接收版本和完成状态；系列中的一个阶段不能当端到端事务已完工。

| 仓库／默认分支提交（UTC） | 技术增量、证据与限制 |
|---|---|
| [google/tpu-sync `b9a4ba266af4`](https://github.com/google/tpu-sync/commit/b9a4ba266af42fd3f2fc0c1df1e29fe41e0d6d14)；2026-12-02T18:31:02Z | WeightSynchronizerBase增加versioned receive setup与pins，为权重版本持有和接收清理建立状态；提交标[6/N]，不能写为整个版本化同步系列交付。 |
| [google/tpu-sync `a2f1bc1f6501`](https://github.com/google/tpu-sync/commit/a2f1bc1f6501ecda61946fb0fa81e5bce4d1d5fd)；2026-12-02T02:11:56Z | TransferSession用GetDoneFuture统一poll/wait/continuation，在解锁后resolve promise一次，避免同步OnReady回调锁反转；原Done/AwaitForDone消费者需迁移。 |
| [google-pytorch/torch_tpu `3d90db9771c0`](https://github.com/google-pytorch/torch_tpu/commit/3d90db9771c0c92e8d11b7538f138881e6f4496b)；2026-12-02T20:59:17Z | 多rank executable握手ID由LLO fingerprint增加设备分配及顺序，防同程序不同设备排列误视同执行。 |
| [google-pytorch/torch_tpu `af6a6ca344ce`](https://github.com/google-pytorch/torch_tpu/commit/af6a6ca344ce2234a5b002063608de7af08c2272)；2026-12-02T03:13:56Z | 宽dynamic tensor的32位plane bound触2GiB时显式拒绝，避免偏移溢出；这是支持域保护，不是扩容。 |

**实践建议：**权重同步与多host训练团队深入阅读版本所有权、关闭路径及调用方迁移。

### Gaudi校准工具落第一阶段，投机草稿和随机数流修正更直接影响质量

RFC与已合入第一步区分记录，旧脚本尚未移除。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [vllm-project/vllm-gaudi #1968](https://github.com/vllm-project/vllm-gaudi/pull/1968)；2026-12-02T19:00:00Z；`be09d96e0436` | 统一vllm-gaudi-calibrate用lm-eval驱动文本/VLM，measure/quantize分进程，查每rank新测量文件，产manifest；512样本/任务默认。旧脚本仅deprecated，RFC三阶段未全部完成。 |
| [vllm-project/vllm-gaudi #2061](https://github.com/vllm-project/vllm-gaudi/pull/2061)；2026-12-02T13:15:51Z；`a7e8ff7c82f6` | 重加和新请求写真实scheduled drafts，避免读旧row或从-1 placeholder采样；discarded/padded行不再推进seed generator。接受率计数按HPU实际scheduled real drafts，不能与上游proposed drafts口径直接对比。 |
| [vllm-project/vllm-gaudi #2046](https://github.com/vllm-project/vllm-gaudi/pull/2046)；2026-12-02T10:07:10Z；`7c10d79f509a` | HPU流水线stage间转交intermediate tensors，接通PP执行对象边界。 |
| [vllm-project/vllm-gaudi #1795](https://github.com/vllm-project/vllm-gaudi/pull/1795)；2026-12-02T10:12:49Z；`e34ce303e86f` | 支持qk_rope_head_dim=0的MLA变种，避免零RoPE组合按常规旋转路径处理。 |

**实践建议：**HPU团队优先回归seed、chunking、抢占恢复和校准样本数；升级后输出变化可能来自修正而非模型改变。

### XLA修复分片和FP8溢出语义，SwapMemorySpace新增分块主存通路

主存卸载机制能避免连续大分配，但不是可直接执行的张量内存。

| 仓库／默认分支提交（UTC） | 技术增量、证据与限制 |
|---|---|
| [openxla/xla `c9898d11872a`](https://github.com/openxla/xla/commit/c9898d11872a096e61019d350df704e352326886)；2026-12-02T07:42:10Z | SwapRawBuffer按8MiB chunk、尾部递减到2MiB及精确余数分配pinned host，跨chunk直传，不经连续bounce。 |
| [openxla/xla `cd7a9351922d`](https://github.com/openxla/xla/commit/cd7a9351922d642f7d337be410ae745a170a17a5)；2026-12-02T21:01:22Z | CommonPjRt接受transfer-only swap buffer并跳额外staging；Execute/output和必须连续pointer、跨host等API仍拒绝。 |
| [openxla/xla `f713c28d4f04`](https://github.com/openxla/xla/commit/f713c28d4f04170e2c9352d3f0f4e0ecb4722d82)；2026-12-03T00:40:54Z | chunked swap新增跨chunk CopySlice/UpdateSlice，不必先重建连续主存。 |
| [openxla/xla `d79cdd5b18b9`](https://github.com/openxla/xla/commit/d79cdd5b18b9a51e762b30168be5dc74a9028ad8)；2026-12-02T15:23:09Z | SPMD三个以上batch维非自逆置换时修transpose逆序，防复制operand静默切错shard。 |
| [openxla/xla `ffec853216bd`](https://github.com/openxla/xla/commit/ffec853216bd089e6f33886303b8c800994b4791)；2026-12-02T22:01:38Z | 窗口分片含空middle shard时修uneven tail padding掩码、pad值dtype和ordinal。 |
| [openxla/xla `8197d7e6688d`](https://github.com/openxla/xla/commit/8197d7e6688d6e6d97f50bf1a9911738b3d1d777)；2026-12-02T12:40:09Z | Triton emitter FP8 E5M2溢出由饱和57344改返回inf，与reference/native一致；autotune选不同emitter不应改变该语义。 |
| [openxla/xla `d9ee09731b0b`](https://github.com/openxla/xla/commit/d9ee09731b0ba346ae44257fc06aab59d5b7a315)；2026-12-02T05:19:08Z | S4/U4归一化不能按浮点excess precision规则省掉窄化，恢复4bit整数溢出回绕。 |
| [openxla/xla `9c9fde9e98b3`](https://github.com/openxla/xla/commit/9c9fde9e98b39f82735891b5a21b62e8d56a0701)；2026-12-02T06:13:41Z | async collective fusion统一识别为通信scope并排到通信stream，而非散落compute stream；未报告端到端扩展效率。 |

**实践建议：**大模型训练与卸载团队深入阅读支持域；用不均匀分片、整数低比特和异常数验证正确性。

### Triton跨CTA同步与FP8前端语义修复，AMD新增warp调度hint

编译合法性和同步是前提，调度hint仍可能被拒绝。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [triton-lang/triton #12845](https://github.com/triton-lang/triton/pull/12845)；2026-12-02T02:56:09Z；`34bdf9863968` | NVIDIA末端pass对跨CTA local_store/初始化local_alloc插cluster rendezvous、cluster async-proxy fence及第二次rendezvous，补共享写可见性。 |
| [triton-lang/triton #13042](https://github.com/triton-lang/triton/pull/13042)；2026-12-02T12:08:08Z；`184e22a6ea51` | membar先证贪心最优，否则exact search改善放置；最坏指数复杂度，内部核报告<1ms不构成所有程序上界。 |
| [triton-lang/triton #11705](https://github.com/triton-lang/triton/pull/11705)；2026-12-02T12:04:48Z；`d0f8a2bf2b56` | 修FP8→FP64返回类型、FNUZ abs保NaN、reduce/scan LLVM i8 accumulator匹配及三元类型提升顺序依赖，涉及真实数值而非仅编译风格。 |
| [triton-lang/triton #12587](https://github.com/triton-lang/triton/pull/12587)；2026-12-02T18:32:21Z；`6d3e584cf19e` | gfx950 warp_pipeline_stage可指定mfma-valu和delay=N，在寄存器直线、无依赖干扰的MFMA+VALU阶段交错；不满足条件或其它架构warn并忽略hint。 |
| [triton-lang/triton #13053](https://github.com/triton-lang/triton/pull/13053)；2026-12-02T15:56:17Z；`66a1c32b0020` | Gluon layout转换前拒非2次幂shape，避免非法布局拖入更深编译路径。 |

**实践建议：**算子团队优先核同步与数值回归，再考虑限定架构调度hint；不要把hint存在当实际执行已重排。

### torch-npu编译与打包修复，FXRT返回边界改为异步

多项变化直接影响设备上下文、内存估算及输入输出生命周期。

| 仓库／默认分支提交（UTC） | 技术增量、证据与限制 |
|---|---|
| [Ascend/pytorch `625261338cb7`](https://github.com/Ascend/pytorch/commit/625261338cb7b81ef97ab52c43df387c694f60e5)；2026-12-02T12:14:20Z | auditwheel排除libprofapi/error_manager/mmpa/ascend_dump，防与已装CANN双份动态库在import时segfault；仍需配套CANN运行库。 |
| [Ascend/pytorch `6d9f15438a36`](https://github.com/Ascend/pytorch/commit/6d9f15438a36790a5f63ee789f223ab2bd2656b7)；2026-12-02T09:28:26Z | 融合组遍历最大非64bit dtype、全64bit回FP32估tile，防UB容量低估溢出。 |
| [Ascend/pytorch `8edf8b3b020f`](https://github.com/Ascend/pytorch/commit/8edf8b3b020ffee2d1f0490a58af5062d7af4f01)；2026-12-02T07:36:49Z | RoPE扩维tuple分组融合及负FloorDiv优化修正，保持负数索引数学语义。 |
| [Ascend/pytorch `319a79eff9b8`](https://github.com/Ascend/pytorch/commit/319a79eff9b80ba8652f11fa23210ec8b55f7840)；2026-12-02T03:42:37Z | NpuInterface.device换真实NPU guard并声明compile-time guard能力，避免仅default-device mode不切实际设备。 |
| [Ascend/pytorch `896c488fb29b`](https://github.com/Ascend/pytorch/commit/896c488fb29b3f17410df0bd54cc8a50a3021637)；2026-12-02T03:27:20Z | 用户Triton kernel HOP穿透NPU autocast，修fullgraph AOT元信息收集失败，不代表自动把kernel内部算术转BF16。 |
| [Ascend/pytorch `0f884b3a427b`](https://github.com/Ascend/pytorch/commit/0f884b3a427bd3fe739ce32c334de38937444893)；2026-12-02T06:24:08Z | FXRT BMM保stride减少连续化复制、fallback按需准备；CompiledModel.execute在调用stream异步执行，返回时输出可仍pending，调用方负责同步和生存期。 |

**实践建议：**NPU框架团队回归非连续BMM、autocast/fullgraph、多设备编译与异步消费者，不能沿旧同步返回约定使用FXRT。

### MUSA把BF16 indexer与DeepSelect分开计量，累计优化不重复相乘

减少score带宽与top-k算子替换是两个因素，报告保留独立对照。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [MooreThreads/vllm-musa #393](https://github.com/MooreThreads/vllm-musa/pull/393)；2026-12-02T08:36:01Z；`5821143c4589` | DSV4 indexer score改BF16，DeepSelect为opt-in top-k；固定DeepSelect与其mutlass gitlink并覆盖V4.1两级candidate，不是只改可选包名。 |
| [MooreThreads/vllm-musa #394](https://github.com/MooreThreads/vllm-musa/pull/394)；2026-12-02T06:36:40Z；`8936ee80659a` | MLA双RMSNorm融合、indexer query RoPE+FP8融合默认、GLM shared-expert重叠累计：作者GLM5.3 FP8单次4K/1K C1输出18.43→19.84tok/s，32K/1K C8 55.32→57.79；仅该MUSA配方，未给方差，不逐项相乘。 |
| [MooreThreads/vllm-musa #390](https://github.com/MooreThreads/vllm-musa/pull/390)；2026-12-02T11:11:30Z；`0ac3bad043c9` | 移除三项过时v0.28适配（Qwen-VL vision graph/DSV4 MRV1等），恢复对应文件与pin上游一致；检查旧cookbook开关，别把删除简单写成能力退化。 |

**实践建议：**MUSA团队考虑按同一负载分别复现score dtype、top-k和重叠；保留量化质量与接受率检查。

### MLX重计算是可选实验，FP16注意力反向修复有实际训练证据

内存收益与正确性修复应独立采用和验证。

| 项目／目标分支提交时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [ml-explore/mlx #4991](https://github.com/ml-explore/mlx/pull/4991)；2026-12-02T13:16:00Z；`a2b3c4988b1a` | 编译图在simplify与fuse间重算可融合elementwise前向值，以min-cut式选择换激活驻留；MLX_COMPILE_RECOMPUTE默认0。作者4B Qwen3.5、batch4/8192context声称省100GB，B200微增吞吐/M5 Ultra无时长差；缺完整原始基线表，不将100GB推广所有训练。 |
| [ml-explore/mlx #5012](https://github.com/ml-explore/mlx/pull/5012)；2026-12-02T02:10:44Z；`14b5db92310a` | FP16 SDPA backward的dS改FP32、BF16不变，缓解小cotangent下dQ/dK误差；M1 Max等设备、Qwen3-1.7B FP16 LoRA/8K tokens曾11步loss2.97→5.74，修后追随FP32 attention对照。低至1e-6仍有FP16舍入误差，非任意精度完全等价。 |

**实践建议：**Apple/CUDA MLX训练团队优先纳入梯度修复，重计算开关另做收敛和内存对照。

### 补录：Groq 3 LPX单决策推理有延迟证据，128LPU与双GPU不等资源

**NVIDIA，12月1日；本轮补录。** 确定性编译排程与PP/TP切prompt面向prefill加一个决策token。官方Gemma4 31B、2K–8K输入/中位4K，128LPU对生产2×RTX PRO6000报告中位延迟约11倍、P95约26倍改善，LPX约55ms、P95距中位2%以内。未给同成本/同功耗和相同优化程度，不能当等资源硬件效率。Clef段落正文写30倍、图注写3倍且GPU基线不同，冲突未消除，故不采该倍数。**建议深入阅读**决策模型的延迟分解，等待完整配置及价格/功耗对照。[原始技术文章](https://developer.nvidia.com/blog/reduce-decision-model-latency-for-agent-security-with-nvidia-groq-3-lpx/)


### HardwareDx：本轮截止后的单项补充，故障图模型有线上A/B证据

**Google，页面元信息2026-12-03 09:00:18（上海时间），晚于本轮08:58:53主截止；本项延伸核读，不推进全局水位。** 将服务器物理连接、遥测和LLM日志embedding合成图，以局部GATv2与全局Transformer定位多部件故障。官方线上A/B覆盖2,567次TPU、225次H100维修，相对规则系统平均维修耗时减16.1%±2.6%/18.3%±7.6%，QA交付耗时减25.1%±2.5%/28.3%±10.7%。这是维修/上线效率，不是模型token吞吐；内部遥测、数据与完整部署不可直接公开复现。**建议基础设施团队深入阅读**多平台预训练与错误级联归因；原论文为11月工作，本次增量是新官方实践说明，尚未完成论文全文对读。[官方正文](https://cloud.google.com/blog/topics/ai-infrastructure/how-google-cloud-uses-ai-to-diagnose-and-repair-hardware-faster) · [原论文](https://arxiv.org/abs/2611.23398)

<a id="topic-7"></a>
## 评估与可靠性

### EVA-Multilingual（12 月 2 日）：英文语音 Agent 排名不能直接迁移到其他语言

ServiceNow 将 EVA-Bench **213 个企业场景扩到九语言**，覆盖航空客服、医疗人事和 IT 服务，保留任务/业务规则并本地化姓名、号码、数据库与预期结果；同时给模型裁判增加同音字母/数字、性别/礼貌一致及跨语种实体指导。六套语音系统在非英语的准确性（EVA-A）pass@1 平均较英语低约 **17 点**，交互体验（EVA-X）低约 11 点；日/韩准确性平均低 35/26 点。

**实践与建议：**应分别看单语言、相对英文配对差异与九语言全部通过率。后者所有系统准确性均不超过 12%，不是平均准确性只有 12%。报告做按域等权、10,000 次 bootstrap 和 384 检验的 Holm–Bonferroni 校正，但**英语三次、其他语言各一次**，测试量不同。场景源于英文、呼叫者与声音合成、裁判仍可能有语言偏差，且不含普通话/阿拉伯语；不能据此判断中文客服选型。MIT 仓库提供语言扩展流程，本轮核官方文与代码入口，未复跑。

来源：[官方团队技术文](https://huggingface.co/blog/ServiceNow-AI/eva-bench-goes-multilingual) · [代码与扩展指南](https://github.com/ServiceNow/eva/blob/main/README.md#adding-a-language)。

### AudioFC v1.0（12 月 2 日）：把语音工具调用与澄清、确认一起评测

Liquid AI 公开 **1,000 个英文场景、1,417 段用户语音**，八类任务、六业务域，含并行/依赖调用、澄清、没有适用工具和执行前确认；每场景预置 5/10/15/20 工具，榜单用 20 个。语音由 VoxCPM2 合成，参考 Mozilla Common Voice 25.0 英文测试集；不是实录口音/噪声综合测试。

**实践与建议：**CC BY 4.0 数据适合区分语音理解、工具选择与控制流程。Limited 通常只计第一响应，依赖调用则计完整交互；Continued 计后续额外调用，必须分栏。GPT-5.4 为裁判，170 题还要求自主撰写内容，不能单用参数精确匹配评判；本轮未核完整榜单和评分实现，不据此给模型排序。

来源：[固定数据卡](https://huggingface.co/datasets/LiquidAI/audio-fc/blob/960a9181620488a1770e61376643aef218ee9f41/README.md) · [官方代码](https://github.com/Liquid4All/audio-fc)。

### Cooperation Bench：已报项目的新增证据（12月2日）

新增 Ergo 1.0＋OpenCode max，75 题各三次、225 次运行，pass³ **1.3%**、pass@1 **3.1%**；这是系统组合结果，不能由代码榜单表现推断协作能力。卡同时有 21/22 模型文字不一致，比较应取实际表行。[数据入口](https://huggingface.co/datasets/ScaleAI/cooperation-bench/blob/8e7b60ef7d67ff7b24f7008e510effec9e9e0419/README.md)

### Blackwell贪心评估：同机热重启稳定，不代表换设备或缓存仍稳定（2026-12-01 · v1）

预注册主实验固定Qwen3-4B-Instruct-2507、BF16权重/KV、4096输出预算、2244题、vLLM固定调度上限。GB300与RTX PRO6000跨设备判题翻转超出各自热重启底噪约3.9点（95%区间2.9–5.0）；改顺序或冷编译缓存也约4–5%。RTX PRO6000/GB10/RTX5080共享kernel表时batch-invariant可逐字一致，GB300仍不一致。

**证据边界：**翻转比例不是准确率净下降；探索性1.7B HTTP结果与预注册4B不可混算。并发96的HTTP fresh-server比较会翻转4.7–6.1%，串行与offline稳定，说明动态批是主要路径之一；只覆盖vLLM/Blackwell，不能泛化所有后端。部分跨设备比较还混有由输出差异导致的调度差异。

**实践与建议：**升级/换卡前固定请求顺序、编译状态和harness随机性，报告配对翻转及净准确率，别用temperature0代替复测。 [一手原文](https://arxiv.org/html/2612.01085v1)（§3–5、Reproducibility）。

### 防御论文审计：攻击成功率之外，先核自适应攻击和裁判校验（2026-11-30 · v1）

对217篇越狱/提示注入防御论文逐全文编码24项，其中198篇有防御实验。高引/随机arXiv/Scopus-only三组仅静态攻击分别占63%/68%/96%；针对防御设计攻击为16%/11%/0%，需判断器时校验仅32%/32%/10%。高引用未明显改善这些核心测量问题。

**证据边界：**单次检索与数据库覆盖有限；一模型提议、第二模型复核后由一位知晓建议的人验证，99%接受率不是独立盲评一致性。审计是披露实践，不能把未报告自动判成实际没做，也不能由此宣布某种防御无效。

**实践与建议：**采用防御前要求攻击者权限、针对防御的攻击、裁判校验、重复实验和效用成本一起披露。 [一手原文](https://arxiv.org/html/2612.00254v1)（§3–7、Online Resource引用口径）。

### Monitorability：真正抓到违规的监控器，也可能被坏标签罚分（2026-11-30 · v1）

在APPS-backdoor及bio-math监控评估中，侧任务成功常被当作违规真值；演员明确尝试违规但未成功时，监控器正确报警反被记为假阳性。纠正这类“假的假阳性”会显著改变相对可监控性排序；论文还对良性任务、统计量和指令通用性作实现层对照。

**证据边界：**修正依赖启发式和人工迭代，提示诱发的违规不是所有自然违规；未验证探针、辩论等监控技术的全面泛化。作者对政策可用性的担忧属于讨论性判断，应与已测排序变化区分。

**实践与建议：**把“违规企图”“违规成功”“正常行为”分别标注，先审标签再比监控器分数。 [一手原文](https://arxiv.org/html/2612.00347v1)（§2–4、Appendix A）。

### Code Slop：功能通过之外，衡量编码代理留下的维护负担（2026-12-01 · v1）

42个SWE-EVO版本演进任务、三模型三seed六清理策略共2268次，固定mini-swe-agent与100步上限，以SonarQube比较整库行数、控制流复杂度和维护债务变化。功能效用70–76%附近，单次终局清理效果小；监控触发清理减少代理指标，成本比最强周期清理低约25%。

**证据边界：**仅Python、单harness，48题中6题Docker构建失败而排除；strict resolve较低。代理静态指标不等于人的维护体验，也没让下一位人或agent接手验证后续收益。

**实践与建议：**把可维护性指标作为功能测试的补充，先防用删代码或压行数迎合代理分数。 [一手原文](https://arxiv.org/html/2612.01914v1)（§4–8、Table 1、Appendix C–F）。

### Green CI：消掉异常处理告警，仍可能保留违背docstring的吞错（2026-12-01 · v1）

合成与真实函数注入的受控陷阱要求异常按docstring传播；代理常把宽catch缩窄到“本应抛出的异常”，令CI变绿但行为仍错。真实函数第三研究、七代理中，原CI下9.7–51.5%的陷阱留下吞错；对含可执行契约见证的子集，事后统计从12.6–54.8%降至0–6%。

**证据边界：**这是陷阱存在时的失败率，不是真实仓库发生率；原始628个有raise文档函数未找到同一注入形状。review同时增加工具预算，不能只归功提示；CLI中途升级且题序固定，两个因素混杂，适用范围限Python异常。研究1/3本地hash冻结无独立时间戳。

**实践与建议：**CI应直接测承诺的错误路径；不要以lint消失替代行为合同验收。 [一手原文](https://arxiv.org/html/2612.02421v1)（§4–9、Online Resource表口径）。

### Anthropic逻辑bug研究：简单代码审查胜过强行接入模糊测试（2026-12-02 · official_page_modified_2026-12-02T17:04:45.768Z）

21个历史逻辑bug、四开源库，每方法每bug三次、每次最多提交1000输入，以未修复/已修复版本行为差异事后评分。Mythos5盲测代码审查发现11/21，非形式化证明8/21，LLM模糊测试断言和符号执行均0；告知不变量后代码审查20/21。主要价值是允许agent自主推断不变量，而非限定它通过预置工具表达发现。

**证据边界：**11/21是三次运行并集，不是单次成功率。版本差异评分未直接验证推断过程；旧bug有记忆污染，对九个所有模型不记得的bug另报。额外316唯一bug由LLM judge核验去重，其中189已修复或已知、127待报告，不能全称新0-day。不同模型的调用/算力预算不构成已证等成本比较；本轮未核查全部漏洞修复。

**实践与建议：**先给审查agent真实构建/测试与可执行反例，再决定是否需要专门工具；复核误报与记忆污染。 [一手原文](https://www.anthropic.com/research/finding-logic-bugs)（Detecting historical logic bugs / Results / Appendix）。

<a id="coverage"></a>
## 覆盖、补录、更正与续查

本次实际检查官方模型/研究/硬件站点、HF模型和数据集工件、arXiv与正式发表入口、工业开源release/默认分支/PR，并做中英文主题检索。**仍是部分语义覆盖**。目录访问、分页枚举、标题筛选、关键机制核读及独立设备验证不是同一层证据；未搜到不能推出机构没有发布。

**论文与会议：**10个arXiv分类目录均取回，12月2日公告1450个唯一ID及501个替换ID；选择核读18篇固定v1和1篇官方研究全文。精确更新API429、OpenReview API/ICLR接口403、NeurIPS入口404；ACL/PMLR/ICLR主页可访问但不代表内容完整。1432个目录候选及版本差分仍待审，历史缺口保留。

**开源工程：**六个核心项目及训练/推理扩展仓均有实际目录或合入检查；默认分支和merged_at时间分开核对，Megatron包含明确标注的dev增量。公共REST限流后转已认证连接器和HTML，仍有长尾与未审候选，详见本轮检查记录。

**硬件软件协同：** 检查32个硬件/算子/后端仓、公共commit/release目录72页，其中18页触403；6仓以已认证最近100提交补查，仍不是完整72小时合入目录。487个主窗commit目录行选择核读，165份PR原文/diff与35个默认分支commit留证；未审候选和全部旧缺口继续保留。71个官网入口63个HTTP200，另核3篇新文章；页面动态壳、MLCommons/CANN映射/libtpu和不可访问项不当已覆盖。HardwareDx为截止后单项延伸，未推进主窗；AMD/HPE公告只作来源检查，缺LLM实测未单列新闻。未做设备或API实验。

**论文补充：**

本轮核读18篇固定 arXiv v1 及1份官方研究原文；论文版本提交时间均在11月30日至12月1日，今日实际目录公告日为12月2日。首次公开秒级时间未证，不能把目录日期直接归为主窗口新增，也不能把提交时间当首次可见时间。以下均为作者报告，本轮无设备实验。

**论文补充：**

实际请求10个arXiv类别目录（cs.CL/LG/AI/AR/DC/PF/IR/SE/CV、stat.ML），12月2日公告共1450个唯一基础ID，仅选择核读18篇；其余题目及所有替换版语义差异待审。精确更新窗口API返回429；OpenReview TMLR/ICLR API为403，NeurIPS2026论文入口404。TMLR、ACL、PMLR、ICLR论文入口可读，仅完成入口发现与部分目录阅读，不证明正式来源逐卷/逐篇或秒级更新覆盖。中英文交叉搜索用于发现，核心机制均回到固定原文。继承12月2日未审候选、旧替换版与更早窗口，未关闭其全局缺口。

**补录与本轮证据边界变化。** 论文v1提交日主要为11月30日至12月1日，12月2日目录公告只证明当日可见，首次公开秒级时间未证，作为回溯新核读，不冒充本日日报日期首发。Yuanbao-Reranker与Groq决策推理明确补录；旧模型的新卡、报告链接、部署文档与新权重分别记版本。UBTree当前卡删除旧硬件/源码配方链接，保留昨日固定快照作历史证据，不能用今日卡声称仍完整披露。Ergo文档已合入但实现未主线；不是新模型重复发布。HardwareDx是主窗外单项延伸，其旧论文未完成全文核读。Groq Clef正文与图注倍数/基线矛盾，本轮不采相关倍数。

**采用条件更正。** ATOM最终adaptive仍有40步下限、lockstep placement为opt-in；TPU DCP最终变量为`SGLANG_TPU_DCP_REDUCE_SCATTER_DTYPE`且默认BF16，dummy权重跑分不是质量实验证据。FlashInfer若干specialized后端最终已纳入auto，与旧标题不同；SM120确定性限制保留。昇腾两个功能本轮revert，未写成仍生效。PyTorch以默认分支真实commit证明落地，未将`merged=false`的ghstack PR冒充普通合并。三线交叉复核与本轮修订记录留存；未静默改写旧日报。

**持久化与同步。** 原始响应、来源检查、固定版本事件、独立复核和候选保存在本地`.monitor/research-2026-12-03/`；完整覆盖水位保持为空，全部历史未完成区间继续保留。下轮从2026-12-03 08:58:53上海时间续扫并回溯72小时，优先处理待上传和未完成队列；已单独补充的HardwareDx按稳定标识去重。`.monitor/state.json`分别记录本地保存与远端同步，上传失败另留待补传。本次只维护指定日报归档与索引，未修改知识库wiki。
