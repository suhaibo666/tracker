# LLM 技术动态日报 · 2026-12-02

> 时区 **Asia/Shanghai（UTC+8）**。主扫描窗口 **(2026-12-01 09:03:42, 2026-12-02 08:56:59]**；回溯72小时至 **2026-11-28 09:03:42**，并继续保留更早未完成区间。实际生成 **2026-12-02T09:15:24+08:00**。已先读取本地归档、持久化运行状态及GitHub `tracker/main@bb7808ca9c61`：昨日正文逐字回读相同、索引内容及blob一致，无待补传文件。扫描截止是下轮发现续扫位置，**不是完整语义覆盖水位**。各条原始UTC时间另标；日报日期不等于论文提交日、首次公告日或模型仓创建日。

LLM为大语言模型；MoE为混合专家，KV为键值缓存，SWA为滑动窗口注意力，MLA为多头潜在注意力，GQA为分组查询注意力，GDN为门控DeltaNet，KDA为逐通道门控Delta注意力。SFT为监督微调，RL为强化学习，RLVR为可验证奖励强化学习，GRPO为组相对策略优化，OPD为在策略蒸馏，LoRA为低秩适配，MTP为多词元预测。TP/PP/DP/CP/EP分别为张量/流水线/数据/上下文/专家并行，PCP为预填充上下文并行，DCP为解码上下文并行，P/D为预填充/解码拆分，FSDP为全分片数据并行，EPLB为专家并行负载均衡。TTFT为首词元时延，TPOT为每输出词元耗时；每用户生成速率、全处理token吞吐与每GPU吞吐不能混用。GEMM为矩阵乘法，SDPA为缩放点积注意力，RoPE为旋转位置编码，RMSNorm为均方根归一化，TMA为张量内存搬运，CTA为线程块，HBM为高带宽显存，RDMA为远程直接内存访问，JIT/AOT为即时/提前编译，PDL为程序依赖启动，SM为GPU流式多处理器。BF/FP后数字表示浮点位宽，W/A后数字为权重/激活位宽。所有测量均为作者或项目方报告，**本轮未运行训练、设备压测或付费模型API**。

## 本次重要变化

- **新模型的采用边界比榜单更重要。** Amazon Ergo开放1.1T/55B长任务模型及多精度工件，但自定义许可含MaaS服务商营收条件；SGLang/Miles实现仍open，专用镜像不等于主线正式发版。[固定模型与许可](https://huggingface.co/Amazon-FMR/Ergo/tree/5700ec7df58ec686f71aff5705e640c03aa530f9) · [实现状态](https://github.com/sgl-project/sglang/pull/54467)
- **训练环境与规模研究出现可深读的新材料。** DR Tulu2以本地检索环境扩长轨迹RL；InfiX公开渐进扩容基座；SwaFlow与TALA分别提供受控预训练资源和循环模型共享KV证据，仍有复现/规模边界。[DR Tulu2](https://allenai.org/papers/dr-tulu2) · [InfiX固定卡](https://huggingface.co/InfiX-ai/InfiX-V1-base/blob/d2547889ecc81e0650f3b09eacb811ad78f6f8a5/README.md) · [TALA](https://arxiv.org/html/2611.39694v1)
- **训推一致性有新算法，也有真实成本。** Sampler Replay回放隐藏状态、logits与路由来近似采样器梯度；大批记录可达370GiB，未实现真正异步RLVR。FP4梯度直接生成与有序跨微批累加有真实整步数据，但仅限指定Blackwell MIG配置。[Sampler Replay](https://arxiv.org/html/2611.41862v1) · [FP4执行优化](https://arxiv.org/html/2611.39032v1)
- **部署变化应按存储层与硬件状态拆开。** TurboQuant进入TensorRT-LLM的Host/Disk冷页，最终只支持2/3/4位；KV V2原生休眠有严格全组失败边界。Trainium3SR有限预览、P7 Rubin正式供给、Trainium4仍是2027路线图。[冷页实现](https://github.com/NVIDIA/TensorRT-LLM/pull/22095) · [内存生命周期](https://github.com/NVIDIA/TensorRT-LLM/pull/21221) · [Amazon公告](https://www.aboutamazon.com/news/aws/aws-trainium3sr-ai-inference-chip)
- **工程默认值与数值修复值得优先审。** Transformers5.25默认Hub kernels、verl默认动态批与融合头；TRL sequence-KL、AOTAutograd别名guard、Triton FP8累加、FlashInfer同步及昇腾KV池都有影响正确性的变化。应先固定旧配置再比较，不能以版本升级笼统归因收益。[Transformers正式版](https://github.com/huggingface/transformers/releases/tag/v5.25.0) · [TRL梯度修正](https://github.com/huggingface/trl/pull/8664) · [FlashInfer组合修复](https://github.com/flashinfer-ai/flashinfer/pull/10257)
- **新评估更接近工作流，也更依赖Harness。** Cooperation Bench、DocGallery、MExAS与FrontierCowork分别揭示协作、多跳文档、穷尽检索和原生产物交付的失败边界；系统组合、重试和隐藏任务比例需一起阅读。[Cooperation Bench](https://labs.scale.com/papers/cooperation-bench) · [MExAS](https://arxiv.org/html/2611.41869v1) · [FrontierCowork](https://arxiv.org/html/2611.41685v1)

[模型与技术报告](#topic-1) · [预训练与架构](#topic-2) · [后训练](#topic-3) · [推理与部署](#topic-4) · [开源工程](#topic-5) · [硬件软件协同](#topic-6) · [评估与可靠性](#topic-7) · [覆盖与更正](#coverage)

<a id="topic-1"></a>
## 模型与技术报告

### Amazon Ergo：开放权重的长任务编码模型，许可有服务商营收门槛

Amazon Frontier Model Research 于 **12 月 1 日**正式发布 Ergo。固定 HF 版本 `5700ec7d` 的配置显示 64 层、每四层一次全局注意力、其余为 512-token 局部窗口；混合专家（MoE）每层 256 个路由专家选 8 个，再加共享专家。模型卡标注 **1.1T 总参数／55B 激活、1M 上下文、128K 最大输出**，开放 MXFP4、MXFP8、BF16；MXFP4 权重索引实际列出 65 分片、625.99 GB，部署不能按 55B 激活参数估算显存。

作者报告 DeepSWE pass@1 为 74.2、FrontierSWE v2 为 31.5、Terminal-Bench 4.0 为 46.2；DeepSWE 仍低于其表中的 Kimi K3.1 Pro 77.9。内部 FMR-Bench、私有预训练损失及“计算效率”估计均不能当作可独立重跑的公开结论。Bedrock 的 >400 output token/s 属于指定服务实现，Turbo 2,200 属于限量预览，不能移植成通用 GPU 吞吐。

**实践与建议：**重点观察长任务的成功率、总耗时与总 token 成本；首版仅文本且固定开启推理。许可证允许修改、再分发及商业集成，但 **Model-as-a-Service 经营者及其关联方任意连续 12 个月总营收超过 2,000 万美元时，须另签 Amazon 协议**；自用与非 MaaS 产品内功能另有豁免。它是自定义开放权重许可，不能简称 Apache 或无条件免费商用。前沿模型安全报告仍标记 forthcoming。

来源：[官方公告](https://www.aboutamazon.com/amazon-ergo) · [固定模型卡](https://huggingface.co/Amazon-FMR/Ergo/blob/5700ec7df58ec686f71aff5705e640c03aa530f9/README.md) · [配置](https://huggingface.co/Amazon-FMR/Ergo/blob/5700ec7df58ec686f71aff5705e640c03aa530f9/config.json) · [许可证第 3 条](https://huggingface.co/Amazon-FMR/Ergo/blob/5700ec7df58ec686f71aff5705e640c03aa530f9/LICENSE.md)。

### Scale DeepResearch：同名基准也必须核 Harness 与重试规则

ScaleAI 于 **12 月 2 日 00:03 UTC**上传 `Nemotron-3.5-Lightning-30B-A3B-DeepResearch` RL step 30 固定版本 `2ac392d7`。流程为 SFT、0.7/0.3 权重混合，再在 800 个提示上做 30 步 RL；服务上下文 131,072、最多 400 轮。作者报告 HLE 37.2、GAIA 80.6、BrowseComp 46.4、DeepSearchQA 76.0。

**实践与建议：**它提供可用的新研究 checkpoint，但这些结果不能与上一项直接排名：采用三次运行均值，无答案可最多重跑三次，推理时会裁剪历史；DeepSearchQA 报 Mean-F1，且最终模型额外启用工具错误重试/重复调用防护，基线没有。模型卡还披露基础模型训练数据含 HLE 派生问题。MTP（多词元预测）头未训练且已移除，不能套用基础模型的 MTP 推测解码配方。许可证沿用 OpenMDW-1.1。

来源：[固定模型卡与完整协议](https://huggingface.co/ScaleAI/Nemotron-3.5-Lightning-30B-A3B-DeepResearch/blob/2ac392d7505ae52db385fe1f4089c451ff914401/README.md)。

### Unlimited-SVG：用紧凑视觉前缀生成可编辑矢量图

百度 ERNIE 多模态团队 **12 月 1 日**正式发布 Unlimited-SVG；仓库准备提交早于当天。模型基于 DeepSeek-OCR，将 2048×2048 全局图像压成 **1,024 个视觉 token**，以约 **0.5B 激活参数**的稀疏解码器输出 SVG（可缩放矢量图形）代码。MIT 权重、自定义模型代码及 Transformers/vLLM 示例已开放。

**实践与建议：**可关注图表、界面、工程图转可编辑表示，以及用渲染结果核对视觉理解。但“10K+ token 实时生成”未附统一硬件、延迟分布与完整质量基准；案例展示不能支撑全面优于前沿模型。默认配置仍含 1024 图像字段，官方 2048 配方显式改 processor 并禁用切块，复现须保持该路径。几何图推荐低温，自然图建议适度采样避免重复；不能只取模型名套默认 OCR 配方。

来源：[官方项目页](https://unlimited-svg.github.io/) · [固定 HF 卡与代码](https://huggingface.co/baidu/Unlimited-SVG/tree/b639846504cd82058351bd2db65da17c4a848b6c) · [固定推理说明](https://github.com/baidu/Unlimited-SVG/blob/7dca319d1a34bf09476d76dbb88163508fcc9793/README.md)。

### UBTree 扩展到 Qwen3.8-27B：草稿权重与服务预算同时交付

inclusionAI 于 **12 月 1 日**新增 `Qwen3.8-27B-UBTree`，固定版本 `488782b3`。这是 **1.842B 参数、五层草稿网络和 bigram 选择器**，需加载目标 Qwen3.8-27B 的词嵌入及输出头；它不能单独提供文本服务。B16 指草稿块长，验证树节点预算另配。

作者在 **8×L20X、张量并行 TP8、并发 1、BF16、greedy xhigh-thinking**下，六数据集报告平均 **845.18 token/s**，DFlash2 为 660.99；但 UBTree 用 B16/32 节点，DFlash2 用 B8/8 节点。吞吐包含预填充、思考及答案，每数据集一次运行、输出上限 8,192。

**实践与建议：**这是新目标模型的可复现配方增量，约 27.9% 的均值差不能解释为等预算纯算法收益，也不能推广到高并发。固定 SGLang 分支、Gated DeltaNet 验证路径及树预算后再比较端到端延迟。草稿 MIT、目标 Apache 2.0。

来源：[固定模型卡](https://huggingface.co/inclusionAI/Qwen3.8-27B-UBTree/blob/488782b33f0a46e028277241dadb9534cbf9bfb6/README.md) · [原方法报告](https://www.inclusion-ai.org/ubtree/UBTree.pdf)。

### 决策模型新增两条路径：俄英 T-Decision-1 与多模态 SingVL 27B

**T-Tech，12 月 1 日：**发布 0.8B、2B、4B、9B、27B 五档 T-Decision-1，含 BF16/FP8/GGUF。它在首个答案位置给候选标签评分，返回选择、二元概率或等级分布，采用双向注意力和 Brier 概率校准。自建俄英评测的俄语 track 中，27B 为 **74.30**，Qwen3.8 基座为 64.30。Apache 2.0；重点价值是俄语覆盖和概率校准，而非开放生成能力。训练主要是文本决策，保留视觉编码器不等于专门训练了视觉决策；量化与不同后端须分别检查校准和服务成本。

来源：[官方技术说明](https://huggingface.co/blog/t-tech/t-decision-1) · [固定 27B 卡](https://huggingface.co/t-tech/T-Decision-1-27B/blob/26e77203b657719967000fe6682bac465559cf6d/README.md)。

**inclusionAI，12 月 1 日：**新增 `SingVL_S1_27B`，基于 Qwen3.5-27B，可输入文本/JSON 和最多四图；每个问题一次前向，full-attention 层双向、Gated DeltaNet 层保持因果。固定卡报告 Decision Index 0.3 Text **74.50**、Vision **84.496**，分别完成 140,178／12,210 请求无推理错误。分数依赖 BF16 SDPA、候选原序、temperature=1、文本 65,536／视觉 10,000 token 上限；不能与不同 Index 版本混排。短示例仍要求至少 80GB 加速卡，长输入另计显存。Apache 2.0 元数据，尚未见独立技术报告及完整训练披露；建议优先验证业务标签校准、图像顺序和异常输入。

来源：[固定卡](https://huggingface.co/inclusionAI/SingVL_S1_27B/blob/d8282123fdb9a345767477a676bd1e53faded594/README.md) · [随权重提供的推理代码](https://huggingface.co/inclusionAI/SingVL_S1_27B/tree/d8282123fdb9a345767477a676bd1e53faded594/inference)。

### Voxtral Transcribe 3：新增架构、归一化和语音轮次检测披露

Mistral **12 月 1 日**技术长文披露离线双向音频编码器+语言解码器，以及实时因果音频编码器、延迟条件归一化与独立语义 VAD（语音活动检测）头。支持 53 语种；公平对照用共同 45 语种的宏平均错误率，日/韩/泰/中用字符错误率，其余用词错误率。Small 与 Mini 的该平均分别为 **4.0%／4.5%**，多语种 normalizer 代码开放。

实时版本可配 80–1,200ms 或 2,400ms 延迟，作者推荐 480ms；它不是端到端对话响应延迟。**实践与建议：**评测必须同时固定语言 forcing、文本归一化、延迟与误切断率；Mu-Bench 的上下文改善使用前轮**标准转写**，不能当成含噪真实历史的收益。今天确认的是技术披露与工具开放，未确认这两款新转写模型权重今日同步开放。

来源：[官方技术长文](https://mistral.ai/news/voxtral-transcribe-3-tech-deep-dive/)。

### CellGemma：语言模型只预测生物扰动的残差信号

Google DeepMind **12 月 1 日**发布 CellGemma。模型在 Gemma 4 E4B 上加入约 20K 基因专用词元，**8B 总参数、4.5B 有效参数、16K 上下文**。输入基线细胞、扰动条件及 mean-shift 预测，先输出残差上/下调基因排序，再用**数据集专属**多层感知机解码器还原连续表达。Apache 2.0 权重、各数据集 decoder 和示例已列出。

模型卡在 10 数据集、32 个 held-out 划分报告 Pearson Δ；例如 Tahoe 未见扰动为 **0.56±0.02**，mean-shift 为 0.26±0.02。**实践与建议：**这是将基础模型适配成结构化科学预测器的实例；统一 checkpoint 并不等于 decoder 可跨 assay 通用，新归一化/测序条件需要重训 decoder。18MB 预印本在网页工具因体积超限未展开，本节依据固定卡与官方文档，不把博客实验室概念验证推广为患者疗效。用途限定研究。

来源：[官方发布](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/cellgemma/) · [固定 HF 卡](https://huggingface.co/google/cellgemma-e4b/blob/6212145e0131d3744171739ea5232afc6aaa7c76/README.md) · [官方模型卡](https://gemma.ai/models/cellgemma/model-card/)。

### 已报项目的实质更新与边界

- **IBM Docling V2（12 月 1 日）：**固定卡把九基准/16,205 页 **96.5%** 内容相似度，更新为十基准/20,502 页 **95.8%**；新增 ParseBench v2，所有系统均按全页计分，不可解析输出记零。还明确 2.2B 口径不含独立输出头，所有存储权重含 MTP 共 2.68B。这是**评测口径和参数计数澄清**，不是模型退化或新训练。昨日记录的卡/报告页数冲突得到局部修正。[固定卡](https://huggingface.co/ibm-granite/granite-docling-v2-2b/blob/1a542535d21bf6cc423f9b0fa96e94641b65217a/README.md)
- **Clipstral（12 月 1 日）：**新增正式 arXiv `2611.40240` 与 Sentence Transformers 图像/视频/文本统一 `encode()` 支持；此前权重已报，今日不重发相同性能数字。工程价值是接入成本下降，仍需 `trust_remote_code=True`。[固定卡](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/blob/bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff/README.md)
- **CUGA（IBM，12 月 1 日）：**固定 GPT-OSS-120B，加入原生逐步函数调用、可配置工具候选筛选和最终答案管线；VAKRA multihop 为 52.8%，同模型 ReAct 为 27.9%。首轮 19%来自任务样本，不能视为完整同划分的严格消融；每项只跑一次，三改动未单独消融。可作 Harness 设计经验，不能归因模型进步。[官方技术文](https://huggingface.co/blog/ibm-research/cuga-lessons-from-vakra)
- **RightNow-Mini（12 月 1 日）：**沿用 Inkling 2 Mini 原权重，以 DFlash2 草稿和多次尝试选 patch；同机单流作者测得 729.6 对 plain vLLM 257.7 token/s，对已有公开 fast recipe 548.0 仅为 1.33×。100 题 SWE-bench Verified 子集，单次 75/100，32 次尝试投票 92/100，计算量随尝试增加；GPU 型号未在已读结果文档明确。194/200 测试提示与 plain 路径非逐 token 一致，不能声称比特一致加速或新权重提分。[固定卡](https://huggingface.co/RightNowAI/RightNow-Mini/blob/7c3bd43e96c3a03e2d0a63182c910d842aceed62/README.md)
- **CodonFM 5B（NVIDIA，12 月 1 日公告）：**两档 4.85B 编码模型权重可查，分别为均匀与密码子频率加权掩码，属于 RNA 序列研究模型；卡所链 19 页预印本仅覆盖至 1B，不能拿旧报告作为 5B 的直接验证。许可证为 NVIDIA Open Model License，性能与具体 5B 训练报告继续追踪。[固定卡](https://huggingface.co/nvidia/CodonFM-Encodon-5B-v1/blob/c36a0edf163c5122e60f3e8e45f5fcb728c99c14/README.md) · [现有预印本](https://research.nvidia.com/labs/dbr/assets/data/manuscripts/nv-codonfm-preprint.pdf)
- **发布状态提醒：**NVIDIA Nemotron 4 Super 计划 **2027 年初**，Nemotron 3.5 Decision 计划 **12 月中旬**，GR00T 2 仅预告 early access。新闻稿中的“最高 5×”缺少完整模型/精度/服务负载对照，今天不能写成三者已发布权重。[官方状态](https://nvidianews.nvidia.com/news/nvidia-open-models-advance-frontier-for-enterprises-and-industries)

<a id="topic-2"></a>
## 预训练与架构

### InfiX-V1-base：渐进扩容与数据难度共同调度

本轮通过 HF 主题/榜单发现 **12 月 1 日初始发布**的 InfiX-ai/InfiX-V1-base（`d2547889`）。固定卡披露 **209B 总参数／14B 激活、13.36T 预训练 token**，四次逐步增加深度或专家规模；数据随扩宽引入长尾知识，随加深提高数学/代码复杂度。42 层采用滑窗/全局混合注意力与 learnable sinks，288 路由专家选 13 个，加一个共享专家；卡称通信感知专家并行负载均衡比 force balancing 提高约 8% 吞吐。

**实践与建议：**MIT 基座权重适合继续预训练和后训练研究，价值在扩容时机、数据—模型协同与通信负载三者共设计。“8× intelligence per compute”不是标准单位，来自作者内部评测与其计算成本估计，不能推广为等质训练成本节省 8×。技术报告文件可见，但固定 PDF 在网页工具未展开；暂以固定卡为披露证据，完整扩容消融、硬件与实际训练预算保留待读。

来源：[固定模型卡](https://huggingface.co/InfiX-ai/InfiX-V1-base/blob/d2547889ecc81e0650f3b09eacb811ad78f6f8a5/README.md) · [技术报告文件](https://huggingface.co/InfiX-ai/InfiX-V1-base/blob/d2547889ecc81e0650f3b09eacb811ad78f6f8a5/InfiX_V1_Tech_Report.pdf)。

### SwaFlow：开放流式语言模型训练状态，并检验干净前缀分布缺口

**原文基线：[2611.38244v1](https://arxiv.org/html/2611.38244v1)，提交 2026-11-27T20:03:07Z；12月1日目录。** 核读：§2–3、§5.1；Table 1–5。

这套超球面流语言模型用每序列一个噪声水平训练；作者提供从150M到3B名义规模的状态和数据顺序，并以最高1B的同网络、同数据顺序自回归模型作对照。关键诊断是：无条件目标随规模和数据改善，遇到部分干净前缀时能力却不随规模自然补齐；在相同后续100B token上仅改变干净前缀训练安排，才改善条件行为。作者称释放386个完整训练状态，训练基于torchtitan、全分片数据并行FSDP2，最多256张H200。

流模型交叉熵不是下一token困惑度，不能把两目标原始loss直接排高低；3B标签实际总参数为3.741B。对照最高仅1B，未比较生成速度，最终流模型的选择题能力仍低于自回归对照；续训状态不含随机数发生器状态，语料遗漏网页split标记的后缀数组去重，安全未评估。代码仓库及Apache-2.0元数据可读，权重/386状态未逐文件核对。

**关注点：** 研究资源与受控训练分布诊断，比宣称新架构已胜过自回归更有信息量。

### TALA：把循环Transformer的token基础记忆与阶段记忆拆开

**原文基线：[2611.39694v1](https://arxiv.org/html/2611.39694v1)，提交 2026-11-29T14:18:28Z；12月1日目录。** 核读：§3–4、Table 1；Appendix A–C。

Token-Anchored Latent Attention（TALA）从每个token的初始表示生成跨所有层及循环共享的base latent，每次层执行另存较窄的stage latent，再由各层投影加和成键值。FineWeb-Edu、4096上下文、4次循环、约450M参数和20B token的等token比较中，作者报告约12倍KV缓存压缩、训练浮点运算量少28.4%，并改善验证负对数似然与平均任务分。

12倍是持久BF16 KV容量核算，不是实测服务吞吐；在4个算力预算上拟合的57.2%等损失训练算力节省及“无交叉点”是拟合推断，不能推广为无限规模定律。Table 1在两个大预算标注LPT-MLA任务样本等价性未验证。当前证据规模仍小，长期上下文和大模型部署未证实。官方Apache-2.0仓库可读，未审实现。

**关注点：** 有价值的记忆组织方案，先区分共享表示带来的容量收益与kernel执行成本。

### MoTA：为下一轮注意力显式写一个紧凑检索目标

**原文基线：[2611.39477v1](https://arxiv.org/html/2611.39477v1)，提交 2026-11-29T09:15:56Z；12月1日目录。** 核读：§4–6；Table 1–6；Appendix B。

Moment-Tilted Attention（MoTA）让同一次注意力同时读出内容与下一轮的低维目标；后续循环以来源特征的均值、完整协方差和目标偏差，解一个带ridge的小系统，给原注意力logits做指数倾斜。默认每头只增加2个递归坐标，仅替换共享核心第一层注意力。140M–1.3B、平均8次循环的预训练及数学中训表格支持若干任务收益，完整协方差优于部分简化。

不是免费新增状态：被替换层需两次注意力读取，K层核心每轮调用数K→K+1，还需求来源方向范围；收益并非所有模型/任务单调，较大state或替换全部层也未普遍更好。本轮未取得实现基线及大型部署延迟证据，不能把低参数增量当低延迟。

**关注点：** 适合循环模型的显式检索控制研究，需补整步代价。

<a id="topic-3"></a>
## 后训练

### DR Tulu 2 / DR-Anything：把搜索环境移到本地，扩大长轨迹 RL

Ai2 于 **12 月 1 日**发布 DR-Tulu2-4B、三域训练数据及代码。方法从文档和种子任务构造问题、验证器和本地语料，再按可能查询挖掘干扰文档，使用 BM25 检索训练。它从 Qwen3.5-4B 直接做强化学习（RL），没有新增监督微调（SFT）或教师轨迹蒸馏，训练上下文 128K、每轨迹最多 150 次工具调用。

报告的十基准均分为 **49.3**，对照 Tongyi-DR+摘要器为 39.6；除 BrowseComp-Plus 用固定语料外，其余以实时网页搜索评测。模拟搜索将作者设定下的搜索等待从 186 秒降至 0.8 秒，搜索 API 费从 4,548 美元降至 17.52 美元；这是**搜索部分**，不是总训练成本下降 260 倍。语料难度与检索器本身是干预变量，“模拟到真实无差距”仅限三个域的对照。

**实践与建议：**价值在可控搜索环境与任务合成，而非把 4B 当通用大模型替代品。Apache 2.0 模型和训练配方、ODC-BY 三域数据已可查，但存在复现冲突：报告 §4/5 与 HF 卡写 Web→Science→Finance，固定 GitHub README 写 Web→Finance→Science；复现前须核训练配置和 checkpoint 衔接。评测使用模型裁判、工具及封锁列表，不能与裸模型测分混排。

来源：[32 页报告](https://allenai.org/papers/dr-tulu2) · [固定模型卡](https://huggingface.co/allenai/DR-Tulu2-4B/blob/bde87918a2252548660c1ed7cdb46bc87fc341d9/README.md) · [固定代码入口](https://github.com/allenai/dr-tulu2/blob/b2ab734c3dc6c3a3925002249b392cd0c769aedc/README.md)。

### Sampler Replay：把采样器的中间状态带回训练前向

**原文基线：[2611.41862v1](https://arxiv.org/html/2611.41862v1)，提交 2026-11-30T18:45:22Z；12月1日目录。** 核读：§3–6、§8；Fig.4–6、Appendix 10–11。

训推不一致（Train–Inference Mismatch，TIM）会让量化采样器与训练器产生不同的中间状态。作者把训练器视为采样器梯度的近似器，用直通估计回放采样时的隐藏状态、logits和专家路由；完整logits回放等价于Score Centering。Activation Trust Weighting（ATW）按最差层的激活方向差异降低token权重。Qwen3-4B-Instruct-2507／Sokoban、W8A8权重激活与INT4 KV缓存、三seed下，600步验证成功率为55.9%，Score Centering为45.6%。

回放不是免费：256条、8192-token上限的Sokoban批可产生370GiB隐藏状态，依靠本地内存/磁盘与双缓冲隐藏搬运。30B／1024上下文对照中Score Centering更早达到同峰；未实现真正异步RLVR，ATW缺少强理论依据，staleness收益也可能混有有效学习率下降。仓库可读；本次未审实现或复现训练。

**关注点：** 值得异步RL系统核读，尤其关注回放带宽、节点存储与状态版本生命周期。

### FP4训练：消除梯度准备与跨微批累加的中间显存搬运

**原文基线：[2611.39032v1](https://arxiv.org/html/2611.39032v1)，提交 2026-11-28T18:35:12Z；12月1日目录。** 核读：§III–VI；Fig.3–6；Appendix B–C。

作者分开处理两个边界：用历史全局scale让梯度生产核直接生成NVFP4两个布局；待若干微批的操作数到齐后，在一个kernel中按原顺序执行各次矩阵乘法，把FP32权重梯度累加器留在寄存器。RTX PRO 6000 Blackwell Server Edition的94-SM、2g.48gb多实例GPU（MIG）分区，Llama-3.2-3B、1024上下文、每步4微批，对Transformer Engine 2.21原生NVFP4，GPU kernel时间降9.28%、CUDA Graph整步吞吐升9.63%；20M token续训维持9.7%提升。

这是对NVFP4参考的执行优化，不能说已消除FP4相对BF16的质量差距。延后wgrad要保留操作数；全投影两微批窗口以约三分之一额外操作数存储取得四微批时间收益的69%，2048上下文时后者在该MIG分区内存不足。MI210的30.9%来自BF16 GEMM软件模拟MXFP4准备优化，寄存器累加并未带来可测整步收益，不能当原生AMD FP4加速。

**关注点：** 优先关注FP4反向的scale可用时机、操作数保留预算与有序累加。

### T-Rex-V2：Ascend上的训推差异诊断、轨迹复用与MTP边界

**原文基线：[2611.38571v1](https://arxiv.org/html/2611.38571v1)，提交 2026-11-28T06:32:43Z；12月1日目录。** 核读：§4系统研究、Table 9/13、Fig.17/22/23；结论与Appendix C。

报告在64张Ascend 910C上按层余弦扫描、再以同输入递归回放，区分SwiGLU裁剪和MoE路由偏置精度不一致与后续路由放大。另一组运筹建模强化学习对照，在80次更新内以最多4次同批轨迹复用及优势重算，减少82.5%新生成响应token；这不是82.5%整步加速。将每次已验证kernel候选形成轨迹前缀，再配共享经验，24小时内完成12次参数更新，对同步整轨迹为4次。

原生多token预测（MTP）1.583–1.715倍是并发1的离线OR token吞吐，不是高并发在线RL总加速；MTP与主干分阶段训练的三token一致率也只是复用开发面板指标。kernel前缀实验的留出AscendGYM复测仍属未来工作。公开诊断工具可读，但不等于完整训练栈、权重及所有实验已可复现；本条仅收录系统证据，完整模型报告仍需另行核读。

**关注点：** 关注训练/推理误差定位与复用样本的控制变量，勿把组件吞吐相加。

### Token Hypothesis：保留完整前向，只在选定位置保留反向图

**原文基线：[2611.40111v1](https://arxiv.org/html/2611.40111v1)，提交 2026-11-29T22:15:30Z；12月1日目录。** 核读：§3–5；Table 1；Appendix H、J.8、L。

方法把token位置分为可训练与冻结两组，完整计算前向，但让少量选中位置承担反向激活。作者以神经正切核（NTK）的局部线性近似解释：位置几何对齐时信息冗余，因果模型后段位置通常更有利。Table 1中Qwen3-VL-8B图像问答全量微调，4张H100-80GB、100个可训练位置，把总GPU峰值之和从168.07降到136.82GB，平均准确率0.728→0.736。

显存数字为多卡峰值相加，不能说单卡节省31GB；训练仍保留完整前向。定理依赖强预训练初始化和lazy NTK条件，不能推广到从零预训练、MoE或状态空间模型。预算随监督长度变化；视频LoRA所有测试位置预算仍低于全量基线。8张A100、8192上下文与梯度检查点组合时，2500位置的节省仅193.1→182.9GB，较小预算损伤困惑度。仓库可读，未审实现。

**关注点：** 适合显存受限微调的候选，但应按任务监督跨度选预算。

### SuffiCE：用后续行为兼容性给上下文摘要提供局部奖励

**原文基线：[2611.41420v1](https://arxiv.org/html/2611.41420v1)，提交 2026-11-30T15:37:05Z；12月1日目录。** 核读：§4–5；Table 1–3；Limitations。

摘要生成后先暂缓替换，继续在原始上下文执行3步；再把同一后缀放入压缩上下文，比较其对数似然，并加摘要长度惩罚，单独监督摘要而非只继承终局成败。Qwen3-4B与Qwen2.5-7B-Instruct、8张H100、150步、每题8条轨迹；4B的ALFWorld成功率81.0→87.6%（相对含压缩GRPO），WebShop成功率63.1→74.0%，为三seed均值。

单个后缀估计方差可能高；必须提前压缩并保留延迟窗口，降低有效上下文上限。推理保留延迟摘要，但关闭兼容性打分，所以“不增打分开销”不代表无额外上下文成本。论文链接的xxyQwQ/SuffiCE在本轮GitHub API与网页均404，当前不能确认公开实现可取得。

**关注点：** 局部信用分配有价值，先看长轨迹中的保留窗口与摘要长度成本。

### 在线学习系统小对照：省掉回放，代价是保留可微激活

**原文基线：[2611.41091v1](https://arxiv.org/html/2611.41091v1)，提交 2026-11-30T12:50:23Z；12月1日目录。** 核读：§3–5；Table 1。

Qwen2.5-1.5B冻结BF16骨干、rank8 FP32 LoRA、6条SQuAD录制交互，逐请求更新。相同顺序token的对照中，在线端保留prefill/decode可微激活后原位更新，离线端重新读取文本、顺序前向、checkpoint再返回adapter；两台A10G对一台在线服务机，16/64响应token总时长少33.2%/32.5%，权重更新逐位一致。

只是极小串行系统测量：服务端峰值内存3.04→16.06GiB，离线端额外提供耐久checkpoint，在线端不写。未让离线利用已知答案并行或跨用户批量训练，未测并发和行为学习效果；延迟反馈、修改后的前缀都可能迫使重放。不能据此推断在线学习生产吞吐或质量更好。

**关注点：** 作为保留计算图与内存/耐久性取舍的对照，不作为生产选型结论。

### RAR²：把可区分性与重复裁判噪声一起纳入rubric奖励

**原文基线：[2611.39795v1](https://arxiv.org/html/2611.39795v1)，提交 2026-11-29T15:51:22Z；12月1日目录。** 核读：§3–4；Table 1–2；Fig.5–6。

每条评分准则对同一响应重复打分，Beta–Binomial模型分离响应间差异与裁判内噪声，再以可靠性后验决定是否用于奖励；推理评估恢复全部准则，规范性条款可fail-open保留。Qwen3-4B/30B-A3B、gpt-oss-120b高思考裁判、每题16条rollout、每条准则5次判断、三次训练，五个评估列均值从RaR的30.62/43.85提升到33.71/47.51。

相对RaR的1.6%–2.9%墙钟开销来自可并发裁判调用，不代表5次判断没有额外推理/资源成本；基线也平均K次判决。可靠性是稳定区分响应的能力，不保证评分规则正确，也不能拿约100条抽样的专家一致率当普遍效度。未审发布实现或复现。

**关注点：** 适合rubric奖励噪声治理，需连同裁判用量和规范性保护核算。

### Multi-Head ProbeRM：离线rubric监督，在线一次编码读五维分数

**原文基线：[2611.38668v1](https://arxiv.org/html/2611.38668v1)，提交 2026-11-28T09:03:24Z；12月1日目录。** 核读：§3–5、§7；Table 1；Appendix E。

先用95017条偏好对LoRA适配Qwen3奖励骨干，再冻结骨干，对9400条双教师标注偏好对缓存表示，训练准确、遵循、清晰、覆盖、忠实五个有界线性头，在线不再生成评分文字或调用教师。4B/8B在四个奖励评估的均值为66.02/68.06%；双V100-32GB固定计时协议、教育集1000对上，相对OpenRubric快4.48/4.23倍。

骨干并非从始至终冻结；速度相对生成式裁判，不等于比标量奖励模型更快。最长4096 token采用前512加尾部截断，固定rubric来自70对一般领域样本；教师包含闭源GPT-6.1-Sol，标签随API版本不易重建，四基准均值也不是校准后的通用裁判能力。本次未核对公开权重。

**关注点：** 一次编码的多维反馈有实际用途，先看长文本截断和维度效度。

### TAP：以尾部风险重加权奖励，保留执行前检查

**原文基线：[2611.39004v1](https://arxiv.org/html/2611.39004v1)，提交 2026-11-28T17:43:50Z；12月1日目录。** 核读：§2–4；Algorithm 1、Table 1；Appendix A.5。

良性工具任务也可能在隐含环境状态下造成损害；TAP对组内标准化reward施加负温度softmin，把差轨迹放大为负优势，避免均值奖励掩盖少见失败。Qwen3-8B、SafeTask中，GRPO条件损害率99.7%、TAP66.5%，安全世界任务完成率99.7%与99.0%；CAPE-Bench对应损害率86.3%与0%，完成率85.9%与94.9%。三种模型均使用beta=-2。

数字依赖可检查隐藏状态、确定奖励及任务构造；SafeTask残余损害仍很高，不能泛化为真实工具部署安全保证。Appendix A.5澄清Harm是风险世界条件损害率，而Harm@16按部署风险发生率采世界；两列不能按同一条件概率直接互换；本次未核对完整公开训练实现。

**关注点：** 看风险目标与观察动作的激励变化，勿以单列零损害宣称安全。

### Δ-OPD：用参考答案readiness判断哪一轮需要教师纠偏

**原文基线：[2611.40952v1](https://arxiv.org/html/2611.40952v1)，提交 2026-11-30T11:33:48Z；12月1日目录。** 核读：§3–4；Table 1–2。

用学生在各实际访问状态对训练参考答案的似然评估已取得进展：有进展保留反向KL；低进展且未准备好回答时改用前向KL，把教师支持但学生低估的行为拉回来；已准备好而无进展的继续交互则不加蒸馏损失。Qwen3.8-27B教Qwen3.5-4B、2156条OmniGAIA任务、关闭thinking，四次评估均值45.4%，标准OPD40.8%；三个评估集均值55.5%对50.7%。

需要训练参考答案以及额外状态打分，不能当无标签自蒸馏；readiness并不证明真能即时生成正确答案，因此没有直接替换为停止标签。和外部已发表智能体的比较不是统一受控实验，主要证据是内部同设置对照。公开实现未核实。

**关注点：** 关注按回合改变蒸馏方向的信用分配与额外打分成本。

### FrontierSD：先定位行为边界，再局部内化经验规则

**原文基线：[2611.40408v1](https://arxiv.org/html/2611.40408v1)，提交 2026-11-30T04:23:32Z；12月1日目录。** 核读：§4–5；Table 1–2。

先以动作熵召回5个决策点，每点额外采8次而不执行分支，再用替代动作相对支持度定位教学位置；当前策略从轨迹写规则，用规则条件分布对局部轨迹蒸馏，并保留完整轨迹GRPO。Qwen3-1.7B/4B、150更新、每批16任务×8rollout；4B相对最强报告基线OCSD的WebShop/ALFWorld成功率分别高4.3/10.8个百分点，测试移除规则指导。

不是完全无外援的递归提升：初始化规则生成用了GLM-5.3 SFT标签，训练仍用环境反馈、ALFWorld标签/PDDL条件。定位最多每轨迹40次额外短生成；三seed是固定checkpoint的重复评估，不等同三次独立训练，部分基线沿用原报告协议。Apache-2.0仓库可读，未审实现。

**关注点：** 设计对照时应分开教学位置、规则质量、额外采样与纯GRPO收益。

### 教师越强未必越适合OPD：同起点换教师会改变推理轨迹

**原文基线：[2611.38593v1](https://arxiv.org/html/2611.38593v1)，提交 2026-11-28T07:13:07Z；12月1日目录。** 核读：§3–7；Table 2–3；Limitations。

Qwen3.5-9B代码学生从同一checkpoint、相同rank64 LoRA与十次OPD更新出发：用其124步RL后的future-self教师，172道FrontierCS、每题5次部分分均值7.10→13.55（三seed）；换更强Flash或27B教师则降至3.07–3.71（各两seed），伴随思考长度坍缩。作者据此讨论师生分布接近度，而非仅比较教师单独得分。

不能推广成“小教师普遍更好”；已测试学生少，数学future-self教师看过蒸馏prompt，换另一代码学生也未见明确收益。所谓十步转移成本不含造教师：已有RL教师约747M训练token、1243 GPU小时（估算），学生约56.6 GPU小时；教师评分也需另算。更远教师的超参尚未充分搜索，闭环机制证据并非全支持。

**关注点：** 对蒸馏选教师应测实际学生轨迹上的差异，并计入造教师成本。

### verl默认开启去padding、动态批与按硬件选择融合头

[verl-project/verl #8944](https://github.com/verl-project/verl/pull/8944)（2026-12-01T08:52:48Z，`ad1bc16836ad`）；[verl-project/verl #8926](https://github.com/verl-project/verl/pull/8926)（2026-12-01T06:32:31Z，`287c1614fbf5`）。

两项breaking变更将actor/ref/critic及rollout logprob动态批、去padding默认改为true；actor/ref模型默认启用融合kernel，但critic.model.use_fused_kernels仍为False。auto线性交叉熵后端仅在相关包可用时为NVIDIA与Ascend950选择TileLang；Ascend还必须具有tilelang.ascend，否则回退Triton。Ascend910/AMD/XPU等选Triton，保留显式后端覆盖。同步修改YAML、四种engine数据类及生成配置，提供CPU选择/配置回归，未证明所有硬件默认后端均比旧配置快。 **实践与建议：**升级先显式固定旧实验开关、token预算和后端，再逐项放开；静态microbatch用户需关闭actor动态批并设置相应微批参数。

### verl保留早期工具轮的专家路由

[verl-project/verl #8721](https://github.com/verl-project/verl/pull/8721)（2026-12-01T06:35:33Z，`6d8eb08c5f09`）。

ToolAgentLoop跨generate调用时不再用后一次re-prefill的完整路由覆盖历史；保留原前缀并只拼新后缀，使路由重放对应此前已保存的rollout logprob。固定权重、无请求回缩也能复现旧问题，因而不能仅归因到权重更新或单次generate恢复。 **实践与建议：**多轮MoE强化学习核验路由、logprob和工具占位在每轮后保持同一token坐标。

### verl新增Ascend与单节点多P多D rollout布局

[verl-project/verl #8686](https://github.com/verl-project/verl/pull/8686)（2026-12-01T05:48:38Z，`ca6f15b2663b`）。

vLLM后端支持N个prefill（预填充）/M个decode（解码）engine，例如16设备、TP4的2P2D，外部路由注册所有P入口，trainer rank对应engine与IPC端点。Ascend必须显式MooncakeConnectorV1，NIXL在创建engine前报错；D选择仍是每P round-robin。当前CPU契约回归覆盖拓扑/中止/生命周期，不能当真实NPU RDMA吞吐验证。 **实践与建议：**先验证同节点布局、末桶权重同步及所有D先sleep后P的顺序；不把此变更称负载/缓存感知D调度。

### verl把MXFP8训推贯通MI350/MI355，整步收益较小

[verl-project/verl #8880](https://github.com/verl-project/verl/pull/8880)（2026-12-01T05:48:22Z，`72aa254ecafa`）。

gfx950配方修E8M0 scale存储和TE HipKittens专家256-token padding，提供ROCm10.3完整镜像；actor/ref及rollout线性与专家用MXFP8，router/lm_head/embedding留BF16。Qwen3-30B-A3B、DAPO-Math-17k、4×MI355X，50步取2–50均值：step339.3→334.2秒，generation150.6→138.2秒，actor update111.1→113.2秒，tokens/s/GPU2314→2327；train-rollout KL反而0.0029→0.0077。 **实践与建议：**将它视为可运行的低精度集成；整步、同步与失配同时评估，不以rollout局部降时推导训练整体加速或质量改善。

### verl TPU actor可选图训练，保留模型与拓扑条件

[verl-project/verl #8771](https://github.com/verl-project/verl/pull/8771)（2026-12-01T01:39:01Z，`d5fd63521bca`）。

Qwen3-30B-A3B与Qwen3.5-35B-A3B配方可选TpuGraphTrainer，并默认BF16 FSDP梯度reduce-scatter。GSM8K GRPO稳态中位：Qwen3.5在v7x训练/rollout各2×2×1、graph split2、moe/kda/lce融合、64×4及每rank两批28K token时actor update8.1秒，模型FLOPs利用率（MFU）0.111，相应最佳eager0.011；Qwen3在v5p/v7x增幅较小。 **实践与建议：**按配方逐项复用图分层、token budget与插件版本；该MFU是actor阶段，不能作全RL任务十倍提速。

### TRL纠正sequence级KL梯度并补重要性采样诊断

[huggingface/trl #8664](https://github.com/huggingface/trl/pull/8664)（2026-12-01T22:16:53Z，`ef5301799291`）；[huggingface/trl #7778](https://github.com/huggingface/trl/pull/7778)（2026-12-01T22:55:39Z，`824212f7dead`）。

GRPO在use_bias_correction_kl=True时始终用逐token exp(log_ratio)乘KL，而非sequence均值，修sequence级、beta>0下有偏reverse-KL梯度；token级保持逐位一致。三位置/四词元的完整枚举将sequence相对梯度误差49.25%降至数值精度。另记录原始重要性比率及截断/屏蔽比例，帮助区分训练失配和截断掩盖。 **实践与建议：**sequence级KL用户优先核此修正，比较新旧优势/梯度；toy精确梯度回归不能替代长训练质量证据。

### TRL on-policy重要性采样省一次前向

[huggingface/trl #5413](https://github.com/huggingface/trl/pull/5413)（2026-12-01T17:57:00Z，`4427d8c58207`）。

生成与优化对齐时old logprob可取当前logprob.detach，GRPO不再为vLLM重要性采样额外全批no-grad forward，诊断移到compute_loss按microbatch记。1×H100、Qwen3-0.6B、colocate、每步64条256-token completion、两轮步骤3–8均值3.36→2.95秒。分开两次BF16前向约0.003 nats/token噪声消失，sequence_mask不保证位一致。 **实践与建议：**仅在on-policy对齐条件下期待省前向，核sequence_mask边界样本和监控粒度变化。

### TRL修复多进程工具轮结果错位及collective死锁

[huggingface/trl #6673](https://github.com/huggingface/trl/pull/6673)（2026-12-01T17:43:57Z，`86588ad5366c`）。

server模式按各进程实际prompt数计算回传切片，不再用rank×本地长度；GRPO与蒸馏工具循环所有rank共同判定完成，已完成rank继续以空prompt参与。修复不同工具轮数下结果错位和Gloo collective mismatch/NCCL挂起。 **实践与建议：**用各rank不同工具调用数做端到端回归，特别覆盖某rank已无活跃请求的轮次。

### TRL把ZeRO-3 EMA teacher建立和聚合放到正确生命周期

[huggingface/trl #6829](https://github.com/huggingface/trl/pull/6829)（2026-12-01T18:08:10Z，`22a11ab9efb4`）。

SDPO/SDFT的PEFT指数移动平均（EMA）teacher在DeepSpeed prepare前创建，避免on_train_begin读空adapter shard；ZeRO-3同步始终聚合student/teacher adapter，在rank0更新后由gather退出同步，不聚合冻结基座。 **实践与建议：**ZeRO-3蒸馏核对teacher初值非零、EMA=1时两步后与student相等；不将此扩成VLM或非PEFT路径支持。

### TRL在生成后保留checkpointing模式，并补PEFT输入梯度

[huggingface/trl #8299](https://github.com/huggingface/trl/pull/8299)（2026-12-01T05:29:17Z，`2f3c3afab2af`）；[huggingface/trl #8663](https://github.com/huggingface/trl/pull/8663)（2026-12-01T05:27:54Z，`339a7745cab9`）。

PEFT采用可重入gradient checkpointing时，任何Transformers版本均显式启用输入梯度；Online DPO/SDPO/SDFT/IW-OPD/A2PO生成临时关闭checkpointing后，按用户kwargs恢复，避免第二步悄然回默认reentrant模式。 **实践与建议：**版本升级与ZeRO-3组合核连续多步反向，记录use_reentrant实际值；不是新增默认训练算法。

### TRL收紧异步lookahead并打散KTO单标签批

[huggingface/trl #8677](https://github.com/huggingface/trl/pull/8677)（2026-12-01T10:24:51Z，`16cd21aa9a4b`）；[huggingface/trl #7707](https://github.com/huggingface/trl/pull/7707)（2026-12-01T22:55:02Z，`a991335d6d1f`）。

异步GRPO/蒸馏的step_tokens在丢弃stale样本之后统计，防止丢得越多、允许生成超前越远的正反馈；KTO对map-style训练集按seed只打散一次后再构造KL completion，修paired数据unpair后长段chosen/rejected导致单标签批。评估集不打散。 **实践与建议：**异步运行同时观察被丢样本及lookahead，KTO回归不要再假定处理后行号等于原始数据行号。

### TRL为Blackwell树打包调整FlexAttention反向tile

[huggingface/trl #8694](https://github.com/huggingface/trl/pull/8694)（2026-12-01T07:16:25Z，`e75e4cde2098`）。

Inkling2树attention在计算能力10设备使用更小BLOCK_M/N反向tile，绕开head_dim128、相对bias score_mod超过共享内存上限的问题；forward和其他架构默认配置保持。上游给出任务结果，但训练/检查点条件并非只改tile的独立性能对照。 **实践与建议：**B200/B300树打包先验可运行性和梯度；不由任务分数变化归因tile选择改善质量。

### Miles修DeepSeek-V4.1 THD跨样本泄漏与长序列短卷积越界

[radixark/miles #4488](https://github.com/radixark/miles/pull/4488)（2026-12-01T08:07:44Z，`794491185a9e`）；[radixark/miles #5055](https://github.com/radixark/miles/pull/5055)（2026-12-01T18:04:38Z，`a07a5d2a5698`）。

V4.1 packed THD把attention/滑窗/压缩/indexer与Engram hash按样本边界隔离；8×H200四层代理固定rollout重放，旧THD KL1.133，修后0.002977，BSHD0.003005。另给仍固定FLA0.5.2的CUDA镜像补int64 row offset，GLM5.3-Flash D=24576时旧int32在87382行溢出；ROCm镜像未一并修。 **实践与建议：**长上下文MoE先查packed边界与整数地址，不能拿这两个正确性修复推算整任务性能；FLA0.6包含上游修复后应移除补丁。

### Ergo联合实录同时给出AgentX口径与16GB300 LoRA边界

[联合原文](https://www.lmsys.org/blog/2026-12-01-amazon-ergo)（2026-12-01，`lmsysorg/sgl`）。

12月1日联合帖：GB300 NVL72、MXFP4/FP8 KV/DSpark、AgentX coding trace、并发64时43,874 tokens/s/GPU与80.6 tokens/s/user；吞吐含缓存输入，交互性是1/p90 token间隔，各点独立选优且p90首token<10秒。另16GB300共置LoRA、BF16训练/MXFP8 rollout、DAPO、每步8prompt×8response/4096输出上限，前80步约6分钟/步（含每10步AIME评估），奖励10步均值0.45→0.63。30题AIME单样本及短程运行不能证明普遍质量提升。 **实践与建议：**采用专用镜像并记录digest；不要将全处理token吞吐当输出吞吐，也不与synthetic单请求延迟混比。 **证据局限：**publication_date_only; exact first-public seconds unproven; official measurements not independently reproduced.

### NeMo RL默认排除基础设施失败对组优势的污染

[NVIDIA-NeMo/RL #4968](https://github.com/NVIDIA-NeMo/RL/pull/4968)（2026-12-01T12:04:31Z，`36785812c69e`）；[NVIDIA-NeMo/RL #5092](https://github.com/NVIDIA-NeMo/RL/pull/5092)（2026-12-01T05:32:15Z，`3a276d5aa9b4`）。

masked_reward_policy新增并默认exclude_infra：基础设施原因或无failure_kind的masked rollout不进group baseline/std，policy自己造成的失败仍可计入；例有效[1,1]加infra0不再得到虚假的正优势。另可选全有效组sample std、逐sample max_new_tokens上限与prompt占位检查。 **实践与建议：**迁移记录reward masking语义，新默认会改变训练；full_group_std需leave-one-out及normalize_rewards，不与默认混称。

### NeMo RL支持privileged critic与更宽Dynamo专家组

[NVIDIA-NeMo/RL #4959](https://github.com/NVIDIA-NeMo/RL/pull/4959)（2026-12-01T13:04:02Z，`934131a7fa4d`）；[NVIDIA-NeMo/RL #5437](https://github.com/NVIDIA-NeMo/RL/pull/5437)（2026-12-01T03:44:51Z，`51275cf10475`）。

SingleController PPO可选仅给critic前缀加ground truth或SWE golden/test patch，policy输入不变；价值row按增加后的长度规划再切回trajectory。Dynamo adapter去掉EP>TP禁令，按真实vLLM DP rank注册KV事件、负载和端点，修rank>0被router忽略。 **实践与建议：**privileged value仅选定controller路径，验证critic长度/环境builder；EP>TP部署核每rank实际流量，不能只看启动不报错。

### NeMo RL按ModelOpt导出schema做真实量化rollout

[NVIDIA-NeMo/RL #3945](https://github.com/NVIDIA-NeMo/RL/pull/3945)（2026-12-01T22:52:48Z，`f399c4bb98f7`）。

从已校准policy导出quantization_config构造vLLM，用Bridge流式packed权重及格式sidecars、vLLM原生layerwise reload，替代NeMo RL私有NVFP4模式表；支持逐层/混合schema但只有ModelOpt能导出且固定vLLM loader匹配的组合才合格，保持NVFP4 scale storage与图引用。导出tensor默认留GPU以省GPU-CPU-GPU往返。 **实践与建议：**固定ModelOpt/Bridge/vLLM组合，逐格式核重复refit数值与地址稳定；默认GPU驻留有瞬态显存成本，不能解释为所有低比特格式自动可用。

### PrimeRL减少高并发长轨迹的主机多份副本

[PrimeIntellect-ai/prime-rl #4865](https://github.com/PrimeIntellect-ai/prime-rl/pull/4865)（2026-12-01T20:32:51Z，`15da710d971a`）；[PrimeIntellect-ai/prime-rl #4867](https://github.com/PrimeIntellect-ai/prime-rl/pull/4867)（2026-12-01T20:33:23Z，`eca2a95d905d`）；[PrimeIntellect-ai/prime-rl #4870](https://github.com/PrimeIntellect-ai/prime-rl/pull/4870)（2026-12-01T20:33:03Z，`d7b9effcbe0b`）；[PrimeIntellect-ai/prime-rl #4872](https://github.com/PrimeIntellect-ai/prime-rl/pull/4872)（2026-12-01T20:33:15Z，`e2920c5c0243`）；[PrimeIntellect-ai/prime-rl #4869](https://github.com/PrimeIntellect-ai/prime-rl/pull/4869)（2026-12-01T20:33:29Z，`ea200ba6ebf9`）。

SampleBody fetch/decode移入评分并发gate并丢raw blob；构造microbatch逐批释放body/样本，全长路由切片直接复用；per-token advantage以ndarray传到writer，避免event-loop先tolist再转回float32；指标records缓存和sampler state只拷必要容器。tracemalloc的1000个32K MoE样本/gate32估算49.02GB→0.78GB，属于主机序列化负载而非GPU整步测量。 **实践与建议：**按实际算法与并发验证内存：无评分流程、标量advantage的GRPO等不享对应节省，不能把多个微基准倍数相乘。

### PrimeRL新增Inkling2 CP并修P/D路由输出坐标

[PrimeIntellect-ai/prime-rl #4771](https://github.com/PrimeIntellect-ai/prime-rl/pull/4771)（2026-12-01T06:59:35Z，`0771f592e39d`）；[PrimeIntellect-ai/prime-rl #4850](https://github.com/PrimeIntellect-ai/prime-rl/pull/4850)（2026-12-01T17:41:12Z，`1a480dcd3f4a`）；[PrimeIntellect-ai/prime-rl #4874](https://github.com/PrimeIntellect-ai/prime-rl/pull/4874)（2026-12-01T20:26:32Z，`e65447bd220b`）。

Inkling2 Small/Mini用Ulysses attention与短卷积边界halo支持CP，树mask按tile而非密集矩阵；改block residual避免编译器SDPA反向临时张量，6层Small、单8H200节点、262K/CP8代理75.0GiB与15秒（旧122.1GiB/25秒），不等于全模型数据。P/D回退滑窗prefill后按实际截短prompt长度对齐专家行，并回移vLLM aux-output修复。 **实践与建议：**CP query/KV heads整除条件及编译依赖必须一起固定；路由捕获核prefill backoff，不仅看生成文本。

<a id="topic-4"></a>
## 推理与部署

### SparseRepairer：高熵时重算KV历史，单次切回稠密还不够

**原文基线：[2611.38285v1](https://arxiv.org/html/2611.38285v1)，提交 2026-11-27T21:07:37Z；12月1日目录。** 核读：§3–5；Table 5–6；Algorithm 1。

稀疏解码的误差会写进历史KV，因此关键步只读取整个旧缓存仍可能错。SparseRepairer以稀疏预测熵触发，从上次修复边界起用完整因果注意力重算已生成后缀、原位替换KV，再从稠密分布采下个token。Qwen3-8B、Math87（由稠密轨迹超过8000 token选择）、RTX PRO 6000、最大并发14、上限32768 token、两次均值：2048读取预算下准确率与稠密同为75.86%，总时长45.89→35.07分钟，少23.6%。

比相同预算的周期ReSA-16快7.9%，并不代表所有任务普遍加速；87题为长生成子集，广域表格主要使用估算KV流量。修复不改已生成token，不能声称纠正语义推理错误；最小修复间隔8，阈值按既有Quest轨迹匹配修复预算。未核实完整公开推理引擎。

**关注点：** 关注历史状态误差与按需重算，比单步attention加速更贴近端到端。

### 混合Gated DeltaNet量化：KV可降位，递归状态要防更新冻结

**原文基线：[2611.38968v1](https://arxiv.org/html/2611.38968v1)，提交 2026-11-28T16:46:08Z；12月1日目录。** 核读：§4–8；Table 1；Fig.3–5。

Qwen3.5 0.8B–9B的KV和递归状态联合量化研究发现两者敏感度不同：Qwen3.5-4B的4-bit KV几乎不增负对数似然，而4-bit state增加约0.825 nats。更关键的是200题GSM8K、thinking、4096生成上限、单seed下，仅把state存8-bit就使正确率0.600→0.345；保存量化残差再反馈到下一写入可避免微小更新被舍弃。Falcon-H1的Mamba-2对照不呈相同state脆弱性。

这是A100上的BF16 store-time fake quant，量化后再反量化计算，只证明精度行为；未测低位kernel吞吐。KV4+S8的40%缓存体积不包含每活跃请求16|S|位误差反馈残差，该联合格也未直接测GSM8K；“未显著下降”不能当等价性证明。4B/512-token容量与长上下文比例不同，不能照抄配方。MIT仓库可读。

**关注点：** 部署前必须同时核算state残差内存并用长推理任务测精度。

### ZenMargin：用双limb NVFP4与在线margin细化取代FP16备份

**原文基线：[2611.39144v1](https://arxiv.org/html/2611.39144v1)，提交 2026-11-28T23:02:29Z；12月1日目录。** 核读：§4–5；Table 2/7/8；Conclusion and Limitations。

方案将查询、键、值表示为共享scale的两个NVFP4 limb，便宜分数接近当前最大值时才读取第二limb细化，再把同一KV布局用于prefill和FlashDecoding；centering和正交Hadamard变换降低相关误差。RTX5090、SM120、head维128的真实31K–128K激活，论文报告含变换/打包的attention吞吐867–967 TFLOPS；32层、32K–64K服务吞吐相对FlashInfer XQA FP8仅1.13–1.15倍，比对BF16的倍数更大。

每key总288字节，比FP8的256字节还大12.5%，短于8K时另一宽键方案更快更小；不支持维64/256和数据中心SM100的结论，teacher-forced逐token匹配也未完全达到BF16。论文GitHub链接wrencanfly/ZenMargin在API及网页均404，当前实核与复现实验不可取得。

**关注点：** 必须把准确率、实际KV容量与生产FP8基线一起比较。

### NestMSQ：一个INT8存储代码，校准四种权重/激活精度模式

**原文基线：[2611.39201v1](https://arxiv.org/html/2611.39201v1)，提交 2026-11-29T01:11:04Z；12月1日目录。** 核读：§4–7；Table 1–2；Fig.3–5。

共享的8-bit权重上半字节提供4-bit子模型；校准时让W4A4、W4A16、W8A8、W8A16各自保留输入流与临时working weights，避免不同模式的GPTQ补偿相互冲突。Llama-3.1-8B-Instruct的W4A4 WikiText-2困惑度由共享工作状态的9.141降到8.791，专用GPTAQ为8.496。作者在RTX4090/vLLM中按迭代是否含prefill、以及decode token数切换精度，共用一个驻留checkpoint。

KV与attention仍为16-bit；测试只覆盖两个8B模型，速度仅Llama/单张24GB RTX4090，32个decode token的边界是该配置实测保守阈值。四路校准3小时8分钟、共享流2小时34分钟，还需各模式当前层的临时副本；不能推作Hopper/Blackwell浮点低位格式的直接方案。本次未审发布代码。

**关注点：** 关注嵌套表示与不同负载的模式调度，勿把单GPU分界固定到别的平台。

### SelfQuant：冻结本体用工具搜索固定字节预算的自身量化

**原文基线：[2611.40586v1](https://arxiv.org/pdf/2611.40586v1)，提交 2026-11-30T07:08:12Z；12月1日目录。** 核读：PDF §3–6；Table 2–3（p7–8）。

冻结的Qwen3.8-27B并行8个会话提出2/3/4/8/16-bit混合配置，固定代码导出真正GPTQ checkpoint，以其自身256条推理轨迹上的KL差异选优，连续5代；预算含scale、zero-point和未量化tensor，为17.38GiB。Table 3的AIME24/25各30题、每题16次、上限32768 token，平均准确率80.11%，统一GPTQ为79.27%、BF16为82.19%；8张H20承担搜索与打分。

这是固定本体能力上限内的压缩搜索，不是本体能力持续自我增长；3.88 bits仅指线性权重均值。KL采用top20加其余桶代理；只做一个模型、两个小数学集，未报告部署时延或搜索总成本，本次未验证公开配置及实现。

**关注点：** 可追踪真实字节约束与自生成校准，优势需要更多模型和任务检验。

### 遗忘后量化反弹：先检查BF16写回是否把更新冻住

**原文基线：[2611.38614v1](https://arxiv.org/html/2611.38614v1)，提交 2026-11-28T07:47:16Z；12月1日目录。** 核读：§2–6、§8；Table 1–4。

作者审计7个公开遗忘仓库后，把问题定位到部分trainer直接以BF16 round-to-nearest写回：小于半单位末位的更新被吞掉，使83%–95%权重不动，剩余更新集中在宽零区量化易丢失的近零区域。Llama-2-7B／MUSE-News、NPO+GDR、学习率1e-5、10epoch、3seed的单轴对照，仅改随机舍入写回，FP4逐字记忆指标30.21→0.09；仅把优化器moment升到FP32不解决。

不等于随机舍入保证遗忘或隐私：保留集效用和隐私指标仍有权衡，需要共同调学习率与早停；结论主要针对wide-gap FP4及per-channel GPTQ，不包括所有4-bit方案。group128 GPTQ/AWQ不同，NVFP4、70B+、MoE未覆盖，若干消融seed很少。本次未复审其引用代码。

**关注点：** 对低精度后训练有直接诊断价值：记录权重实际移动，再归因目标函数。

### Ergo day-0实现仍在未合入PR，专用镜像与主线须分清

[sgl-project/sglang #54467](https://github.com/sgl-project/sglang/pull/54467)（2026-12-01T17:45:03Z，未合入，`f27c133cb24d`）；[radixark/miles #5102](https://github.com/radixark/miles/pull/5102)（2026-12-01T18:26:42Z，未合入，`e978c15299b7`）；[radixark/miles #5103](https://github.com/radixark/miles/pull/5103)（2026-12-01T18:26:59Z，未合入，`577ec0d49232`）；[sgl-project/sglang #54468](https://github.com/sgl-project/sglang/pull/54468)（2026-12-01T17:55:03Z，`4a1526a4c3d4`）；[vllm-project/vllm #71113](https://github.com/vllm-project/vllm/pull/71113)（2026-12-01T18:06:17Z，`42e38d2eea6c`）；[vllm-project/vllm #71118](https://github.com/vllm-project/vllm/pull/71118)（2026-12-01T19:40:20Z，`d98eaeac8a03`）。

SGLang实现#54467与Miles实现#5102/文档#5103在核查时仍open；SGLang cookbook及vLLM配方已合入。SGLang代码含FP32 residual、逐expert输出norm和混合KV池；Miles分支加BF16 trainer、MXFP8 rollout及逐expert LoRA。使用lmsysorg/sglang:ergo、radixark/miles:ergo；vLLM官方amazon-fmr-ergo镜像commit7fd7b0f9，模型支持另PR，未进正式release。 **实践与建议：**把专用镜像固定到digest/源码版本再验证；当前SGLang公开release目录最新仍v0.5.23，docs改1.0.0不能充当发布证明。

### vLLM修KV离载布局与复制GQA头的canonical持久化

[vllm-project/vllm #69883](https://github.com/vllm-project/vllm/pull/69883)（2026-12-01T18:27:22Z，`6b013f57739f`）；[vllm-project/vllm #62160](https://github.com/vllm-project/vllm/pull/62160)（2026-12-01T20:23:50Z，`683e390ccc35`）。

LHBNC一个block仅单head连续，旧connector误按整页stride拷贝导致CPU恢复后静默错字；现按head注册。canonical存储在TP大于KV heads时按唯一head而非物理副本计容量，format version升2。前者有H100/Qwen3-4B重置前缀后恢复回归，后者Mac CPU测试不能代替Linux共享区或设备跨TP完整验收。 **实践与建议：**持久化缓存按格式版本失效处理，覆盖TP超过KV头和LHBNC多head恢复，不能只测冷请求。

### vLLM CPU缓存接受可过期保留租约

[vllm-project/vllm #70151](https://github.com/vllm-project/vllm/pull/70151)（2026-12-01T18:26:18Z，`94aad7755bf2`）。

cpu.retain在请求结束后将resident chunks置为优先保留，LRU/ARC先驱逐未保留项；cpu.release和TTL释放，evict后重存可恢复活租约。它是best effort：只剩保留项仍可驱逐，未知/坏hint跳过，tiering转发到CPU primary。 **实践与建议：**多轮agent缓存可用短租约表达复用意图，不能依赖它保证命中或当强引用。

### vLLM修MoE LoRA批次无关，并分开专家slot rank

[vllm-project/vllm #70791](https://github.com/vllm-project/vllm/pull/70791)（2026-12-01T14:57:53Z，`4c936b1141b8`）；[vllm-project/vllm #70286](https://github.com/vllm-project/vllm/pull/70286)（2026-12-01T06:05:13Z，`cce6e6b3fb39`）。

batch invariant（批次无关）模式禁用依batch变化的one-shot/small-batch路径，统一shrink/expand；CUDA RTX PRO5000与XPU Arc ProB70各16个回归。max_expert_lora_rank可低于全局rank，tiny两层BF16专家buffer rank16→4从576→144KiB，dense/attention仍rank16；超rank adapter拒绝。 **实践与建议：**稳定logprob用户核BI开关；slot显存数字属于tiny fixture，不能乘到整模型而不核层数/TP/专家分片。

### vLLM补单rank IPC同步，并经gRPC报告权重版本token区间

[vllm-project/vllm #68578](https://github.com/vllm-project/vllm/pull/68578)（2026-12-01T07:24:49Z，`ead386adb95c`）；[vllm-project/vllm #70674](https://github.com/vllm-project/vllm/pull/70674)（2026-12-01T02:34:59Z，`e8cd1fc5d121`）。

未打包IPC发送先同步trainer stream，再汇总并发送handles，修单rank因all-gather早退而读到未完成写入；Rust gRPC FinishInfo补半开输出token区间的weight_versions，含暂停/abort之前已采样token。 **实践与建议：**训推异步系统同时核真正写入完成与返回token的版本归属；版本label自身不能证明数值同步正确。

### vLLM修量化MTP命名与Lightning attention状态递推

[vllm-project/vllm #68632](https://github.com/vllm-project/vllm/pull/68632)（2026-12-01T07:25:45Z，`b57aaeacdd35`）；[vllm-project/vllm #61735](https://github.com/vllm-project/vllm/pull/61735)（2026-12-01T06:33:56Z，`6d2e073c8e28`）。

DeepSeekV3.2 MTP独立loader主动应用量化checkpoint mapper，修W4AFP8专家packed参数KeyError；GLM5.3 W4AFP8、8×H20 TP8/EP8已跑MTP，非仅加载。Lightning attention prefill给跨block incoming KV补一次decay，修新prompt超过256token及有缓存续写的偏差。 **实践与建议：**量化drafter需验实际acceptance；线性attention检查full/chunked prefill与cached state对照，不只比较零状态短prompt。

### vLLM修Inkling2 mbarrier协议，旧硬件未见错结果

[vllm-project/vllm #70200](https://github.com/vllm-project/vllm/pull/70200)（2026-12-01T12:21:11Z，`c98998bb4eaf`）。

SM100 relative-attention decode观察每个o_done phase，并在零key split等情况下等o_final的异步MMA提交，消除PTX规范违反；Lean验证不再依赖这两处额外假设。上游明确现有硬件未观察错输出，较早revision B200测试位一致但慢0.3–1%，最新base完整回归正文仍标进行中。 **实践与建议：**作为同步协议正确性修复采用，保留最终revision性能待核，不将它包装成已实测输出bug或加速。

### vLLM ShardQ覆盖Hopper原生稀疏FA3并可融合SP通信

[vllm-project/vllm #69125](https://github.com/vllm-project/vllm/pull/69125)（2026-12-01T07:17:45Z，`452e4f4e2d03`）；[vllm-project/vllm #66041](https://github.com/vllm-project/vllm/pull/66041)（2026-12-01T06:01:07Z，`217c2e30eac0`）。

原生FLASH_ATTN_MLA_SPARSE可读取ShardQ打包query；8×H200、GLM5.3 FP8/BF16 KV、TP4×PP2、预热后8组交替A/B、greedy输出8token，4K/16K/32K单请求TTFT下降9.1/17.3/21.0%。另一fuse_sp模式保token序列分片，交换紧凑KV/indexer输入并复制Q权重；8×H20 TP4×DP2/EP、GLM5.3-Flash整模型单请求输出1token，32K–128K TTFT降3.77–4.06%。 **实践与建议：**两条是不同条件与通信策略；fuse_sp有复制权重成本且要求PP1等条件，不合并成统一吞吐提升。

### vLLM减少Humming专家主机开销，但部分场景仍落后Marlin

[vllm-project/vllm #69504](https://github.com/vllm-project/vllm/pull/69504)（2026-12-01T03:26:08Z，`f7a0cc37c283`）。

缓存buffer布局/heuristics并移除重复主机工作；Qwen3-30B-A3B W4A16、单A100、Humming MoE与Marlin对照，MoE调用host约483→409微秒，enforce-eager TPOT降5–6%。128token/c1 TTFT相对Marlin仍1.16倍（旧1.24），512in/128out/c1 TPOT仍1.14倍（旧1.22）。 **实践与建议：**优化只覆盖vLLM侧CPU开销，Humming内部仍有工作；默认后端选择需要实测目标负载。

### vLLM Rust多模态可只传metadata，Mooncake控制连接有界

[vllm-project/vllm #68274](https://github.com/vllm-project/vllm/pull/68274)（2026-12-01T09:48:04Z，`4ea24b5122c0`）；[vllm-project/vllm #70459](https://github.com/vllm-project/vllm/pull/70459)（2026-12-01T07:53:10Z，`1a71c5098687`）。

Rust render的mm_payload=metadata输出CPU侧metadata而不发processed tensor，generate仅在有EC transfer参数时接受metadata-only项；Mooncake控制端改专用I/O线程每peer一个REQ连接，失败/断连回收，连接池与拓扑LRU有界。 **实践与建议：**多模态拆分部署验证embedding外传与metadata坐标一致；Mooncake证据含真实ControlClient隔离smoke，不等同完整服务压测。

### SGLang DFly支持grammar与custom logit processor校验

[sgl-project/sglang #54409](https://github.com/sgl-project/sglang/pull/54409)（2026-12-01T22:29:04Z，`98ef99e6ef13`）。

按需为DFly candidates建HostVerifyTree并传VerifyStep.adjust，补此前strict-thinking grammar被跳过、自定义processor读prefix触发assert；按accept_lens-1提交最后接受行状态，并解除显式grammar参数禁用。 **实践与建议：**结构化输出+推测解码需验切断首行、bonus token和状态提交，不将grammar支持扩大到未经核查的其他算法。

### SGLang DFlash KV ring接入FA3和NIXL传输

[sgl-project/sglang #48842](https://github.com/sgl-project/sglang/pull/48842)（2026-12-01T06:23:11Z，`e45b059ac8b8`）。

复用上游request-private draft ring，FA3可按滑窗容量而非target KV容量存drafter；NIXL在P/D之间传draft ring与request window floor，含无draft的PP空组件。两侧需启用SGLANG_ENABLE_DFLASH_DRAFT_KV_RING；与KV checksum组合主动拒绝，因为checksum尚不覆盖环及窗口。 **实践与建议：**对齐prefill/decode开关、页布局和attention TP；节省draft KV不代表target KV或所有模型峰值同比下降。

### SGLang HiCache新增KVCR L3及peer reuse

[sgl-project/sglang #51381](https://github.com/sgl-project/sglang/pull/51381)（2026-12-01T02:00:02Z，`46d37041c47c`）。

可选kvcr后端把host pages缓存在每rank私有DRAM，并消费请求级kv_hints直接从peer KVCR读页；启动验证版本、内存分池与端口，首次操作注册memory。真实residency事件接Dynamo router在后续#52402，peer Mamba/SWA确认及I/O batching也未完成。 **实践与建议：**先做显式hint的受控peer复用；当前不能称KVCR驻留感知路由已全栈闭环。

### SGLang修HND KV写入及HiCache搬运

[sgl-project/sglang #53186](https://github.com/sgl-project/sglang/pull/53186)（2026-12-02T00:34:30Z，`e2eb414ab83a`）。

SGLANG_USE_HND_KVCACHE把KV改为pages/heads/page_size/head_dim，旧slot-row writer写错字节，Muse Spark+DFlash出现GSM8K约0.09；现CUDA/Triton writer按page与head stride寻址，HiCache支持HND页搬运。Helion仍NHD-only，NHD传page_size1维持原地址。 **实践与建议：**HND从性能选项变成可正确贯通的布局组合，验带HiCache冷热恢复及DFlash，不只看attention kernel时间。

### SGLang跳过attention DP padding token的专家路由

[sgl-project/sglang #48072](https://github.com/sgl-project/sglang/pull/48072)（2026-12-01T15:08:33Z，`4f705e351be7`）。

CUDA DP attention的MAX_LEN gather中每rank填充行以真实行数屏蔽，避免idle rank伪造行也调度专家；GLM5.3-Flash、8×H20、DP8、单请求，旧每层decode记录64次选择/35个不同专家，修后只真实行8个。旧未初始化padding偶然集中专家不是合法性能基线。 **实践与建议：**小并发MoE核真实token/路由计数，不通过恢复未初始化数据追回旧速度；ROCm路径范围另验。

### SGLang多rank FlashInfer autotune改按条目一致性持久化

[sgl-project/sglang #53116](https://github.com/sgl-project/sglang/pull/53116)（2026-12-01T10:57:48Z，`3bff3ac1ad66`）。

单节点、PP1、无DP attention/elastic EP的SM90/SM100多rank可用FlashInfer≥0.7.3 managed v2 store，每rank独立store，TP组按profile协调命中和winner；旧全文件hash任一分歧清所有rank缓存导致全量重测，现只重profile缺失/争议条目。 **实践与建议：**部署先核eligibility，其他拓扑继续JSON；持久化策略减少重启调优，不直接等于稳态token吞吐提升。

### SGLang BCG保留Qwen3-VL DeepStack并修stream归属

[sgl-project/sglang #33726](https://github.com/sgl-project/sglang/pull/33726)（2026-12-01T15:36:37Z，`8139fbd23884`）；[sgl-project/sglang #49854](https://github.com/sgl-project/sglang/pull/49854)（2026-12-01T21:22:32Z，`b0d8a0361b76`）。

breakable CUDA graph（BCG）给request-specific DeepStack中间视觉embedding稳定输入slot，修回放像zero-DeepStack的静默语义缺失；另无overlap/PP时scheduler与forward stream统一，避免等待一个空闲stream，保PP Mamba fence特例。H200单图greedy回归token一致但logprob仍有BF16差异。 **实践与建议：**多模态图捕获验中间视觉特征真实进入replay，非只验请求完成；LoRA unload与PD搬运核实际forward stream。

### SGLang限制整请求编码媒体总量并清理P/D abort状态

[sgl-project/sglang #52984](https://github.com/sgl-project/sglang/pull/52984)（2026-12-01T06:58:58Z，`cdd7330b41f9`）；[sgl-project/sglang #54264](https://github.com/sgl-project/sglang/pull/54264)（2026-12-01T02:54:57Z，`a37297f8e0f0`）。

Python MLLM/Diffusion跨并发读取器累计URL/文件/inline等编码媒体，以整请求1280MiB封顶，与Rust保持；这是解码展开前文件字节，不是像素/帧上限。P/D在prefill_complete预分配队列丢失败请求时清deferred-abort tracker，堵每次abort一条状态泄漏。 **实践与建议：**多媒体服务测试多文件合计与并发读取边界，另保解码后预算；P/D超时/abort核内存与tracker稳态。

### SGLang shared-KV verify部分和改FP32保留消去残差

[sgl-project/sglang #44466](https://github.com/sgl-project/sglang/pull/44466)（2026-12-01T02:32:34Z，`8977d8332704`）。

split partial原存BF16会在最终合并前丢掉正负相消残差，现仅scratch改FP32，Q/K/V/输出及tile不变；H20八项回归通过。H20 bs128、Q16/KV1、3query，kernel成本约+0.1–4.7%，head_dim512 scratch256→512MiB。 **实践与建议：**按正确性收益接受显存/时延成本，不能称FP32改动免费提精度或整服务提速。

### LMCache 0.5.9rc3打包缓存生命周期修复，SGLang heartbeat更早开始

[LMCache/LMCache #7007](https://github.com/LMCache/LMCache/pull/7007)（2026-12-01T03:13:09Z，`cd4984b6d523`）；[LMCache/LMCache #7055](https://github.com/LMCache/LMCache/pull/7055)（2026-12-01T01:51:40Z，`10648b9de836`）；[LMCache/LMCache #7061](https://github.com/LMCache/LMCache/pull/7061)（2026-12-01T04:37:46Z，`1f3b3a4732d9`）；[LMCache/LMCache #7057](https://github.com/LMCache/LMCache/pull/7057)（2026-12-01T19:34:31Z，`05f4c0745657`）；[LMCache/LMCache v0.5.9rc3](https://github.com/LMCache/LMCache/releases/tag/v0.5.9rc3)（2026-12-01T05:17:35Z，`1f3b3a4732d9`）。

rc3于12-01 05:17:35Z公开，包含LOOKUP未消费即END_SESSION时回收job/锁、hybrid APC前缀按chunk-major触摸避免驱逐整组、CacheBlend先消重叠match并扣除本lookup已持锁字节，修自等300秒死锁。后续当日#7057在KV注册成功就启动SGLang heartbeat，尚不能因rc3已发而视为包含此后合入项；已query未retrieve的abort仍等TTL。 **实践与建议：**锁/缓存用户优先验中止路径、稀疏prefetch和空闲worker保活；RC与main修复分别固定，不以release wrapper证明设备性能。

### TurboQuant落地冷页：容量收益来自存储边界，活跃GPU注意力保持原类型

TensorRT-LLM原型把可复用前缀的Host／Disk存储压到2、3或4位，面向冷层容量与搬运量；不是直接替换GPU注意力核。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [NVIDIA/TensorRT-LLM #22095](https://github.com/NVIDIA/TensorRT-LLM/pull/22095)；2026-12-01T10:33:47Z；`67576aaf4a46` | 采用固定随机正交旋转、Lloyd-Max码本和BF16逐向量尺度；最终配置与schema明确只允许整数2/3/4，拒绝2.5/3.5，PR自动摘要的分数位描述已过时。D128计入尺度时2位实际2.125位，BF16页约7.5倍压缩，仅为编码存储比。DSA索引、循环状态等保无损；要求原生KVCacheManagerV2，热KV为FP16/BF16/FP8，拒绝热NVFP4、暂不支持Helix；SM80/90准入但未充分硬件验证。重复迁入迁出选择mse版本，排除误差会累积的prod版本。 |

**实践建议：** 考虑对有真实冷层压力和前缀复用的负载复现；先验证反复编解码质量、实际复用命中和冷层字节数，不沿用理论压缩比推断吞吐。

### 原生KV V2休眠：保留图地址并释放物理页，失败恢复有严格组边界

V2不再为sleep/wake退回V1；内存转换必须先关准入、排空执行，再恢复有效缓存与图相关状态。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [NVIDIA/TensorRT-LLM #21221](https://github.com/NVIDIA/TensorRT-LLM/pull/21221)；2026-12-01T22:53:40Z；`2f5bde79d21e` | 保留稳定存储接口和已捕获CUDA图，重建padding／guard缓存；Ray要求全组release/resume，拒绝逐rank或绕过组门控的sleep。组内执行失败可能已有rank释放内存，不能承诺全组自动回滚；永久failed需新建worker组。配置预检不预留冷层容量；外部KV transceiver等所有权仍有限制。 |

**实践建议：** 训推共置与权重切换团队深入阅读兼容性变更、全组完成信号及冷层容量不足时的故障行为。

### Helix整块复用与Kimi置信调度扩展，支持域须逐项固定

上下文并行的缓存身份与变长验证布局分别扩展，两个特性不能自动推定可任意组合。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [NVIDIA/TensorRT-LLM #22577](https://github.com/NVIDIA/TensorRT-LLM/pull/22577)；2026-12-01T06:43:20Z；`2773d73512f6` | 聚合Helix以tokens_per_block×CP大小的ledger整块统一复用决策，无额外协商；KDA快照也对齐该块。拒绝基于duration_ms的保留策略，拆分P/D Helix复用仍受限；GB300有作者GSM8K及卸载/抢占证据，但贪心本身非逐词元确定，不能用分数相近证明字节等价。 |
| [NVIDIA/TensorRT-LLM #22400](https://github.com/NVIDIA/TensorRT-LLM/pull/22400)；2026-12-01T05:53:40Z；`df16faeaaf1b` | Kimi K3独立DSpark复用DeepSeek-V4的置信头与成本表，变长验证元数据下沉通用MLA层，KDA补至编译期窗口。仍是prototype：需已验证目标、填充CUDA图、PP=CP=1；DeepSeek-V4.1及V1混合缓存不因此支持。 |

**实践建议：** 长窗与投机服务团队考虑复现；缓存复用、置信头权重、成本表和目标模型白名单应分别验收。

### FlashInfer批不变能力扩展到树掩码、稀疏MLA及MXFP8，并修正组合回归

批不变指同一词元计算不随批拼接变化；不是任意后端或完整训练反向的全局逐位承诺。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [flashinfer-ai/flashinfer #9750](https://github.com/flashinfer-ai/flashinfer/pull/9750)；2026-12-01T22:17:38Z；`53b8783ba290` | 统一mask_mode支持自定义布尔掩码、因果加双向key ranges及CUDA图重规划，可承接树投机验证；草稿仍可用常规核。 |
| [flashinfer-ai/flashinfer #10228](https://github.com/flashinfer-ai/flashinfer/pull/10228)；2026-12-01T22:21:47Z；`66ffc36862a4` | 滑窗第一tile中窗前V即使权重为0仍会经0×NaN污染输出；新增zero_v_outside同时清窗前及尾部无效行。 |
| [flashinfer-ai/flashinfer #10257](https://github.com/flashinfer-ai/flashinfer/pull/10257)；2026-12-01T23:26:52Z；`b7beaf2fa7a5` | 前两项合并一度使StaticPlan.causal属性消失导致所有批不变attention编译失败；本修复改读mask_mode，区分causal与key sets/ranges的首可见key。必须包含此修复，不能只拣两项feature。 |
| [flashinfer-ai/flashinfer #9796](https://github.com/flashinfer-ai/flashinfer/pull/9796)；2026-12-01T19:20:50Z；`25878c037bdd` | page1/2/4的批不变attention改用更合适索引预取与gather decode布局，保持已有bits/fingerprint；针对词元粒度池，性能不能外推大page。 |
| [flashinfer-ai/flashinfer #9666](https://github.com/flashinfer-ai/flashinfer/pull/9666)；2026-12-01T23:09:09Z；`09978c6bc832` | SM100/103/107的稀疏MLA新增batch_invariant开关、D512/D576及BF16/E4M3固定schedule类别；支持训练形状前向不代表反向已提供相同保证。 |
| [flashinfer-ai/flashinfer #10175](https://github.com/flashinfer-ai/flashinfer/pull/10175)；2026-12-01T21:04:58Z；`71a348207cce` | 统一MoELayer新增MXFP8×MXFP8及MXFP4权重×MXFP8激活的批不变后端；普通DeepSeek block-scale FP8组合仍是后续范围，不能与MX格式互换。 |

**实践建议：** 训推一致性团队深入阅读并固定包含组合修复的commit；先验证mask、KV布局、目标精度和前向保证覆盖。

### MoRI跨tray共享KV：fabric通路与缓存租约分别落地

统一内存缓冲池（UMBP）增加可选UALink共享及明确淘汰语义，默认RDMA/IPC行为仍各有适用范围。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/mori #1024](https://github.com/ROCm/mori/pull/1024)；2026-12-01T16:08:46Z；`9102b07fdccb` | UMBP_TRANSFER_MODE默认rdma，auto/fabric_strict可用fabric；跨tray一跳要求至少一端是可导出的HBM，普通hipMalloc或host到DRAM不能因此直连。 |
| [ROCm/mori #1074](https://github.com/ROCm/mori/pull/1074)；2026-12-01T15:19:08Z；`797896f9c99a` | opt-in L1跨tray导入owner FABRIC HBM直接复制至consumer持有KV槽；读pin、writer和incarnation保护复用，活动读授权不按时间失效，IPC仍默认；copy完成未知时必须保留pin/资源并进入停服drain，不能将超时当安全释放。 |
| [ROCm/mori #1050](https://github.com/ROCm/mori/pull/1050)；2026-12-01T11:03:35Z；`31781379758e` | lookup从刷新LRU改为默认5秒read lease，避免查询到但未真正加载的巨型循环checkpoint常驻LRU顶端；不支持lease的介质仍Touch回退。 |
| [ROCm/mori #1039](https://github.com/ROCm/mori/pull/1039)；2026-12-01T08:15:51Z；`8e8c3343e6e4` | BatchRemove尽力删除本节点可释放副本，read lease/pin/迁移中副本保留；master管理模式和旧server返回0，不能当全局强制删除确认。 |
| [ROCm/mori #1107](https://github.com/ROCm/mori/pull/1107)；2026-12-01T02:30:08Z；`bac59d59a10b` | L1多part共享槽表，最后HBM副本可写回已有UMBP backing store；支持驱逐写、后台冷写和publish直写，不自动推到其它空闲HBM。 |
| [ROCm/mori #1111](https://github.com/ROCm/mori/pull/1111)；2026-12-01T03:34:09Z；`6a685c244505` | store自身淘汰通知L1并优先处理L1持有对象，避免两层容量与最后副本生命周期脱节。 |

**实践建议：** 缓存系统团队深入阅读所有权、租约和失效路径；分别验证链路可达、最后副本保护与故障恢复，不能仅依据目录命中判断可读。

### 昇腾混合KV池补齐分片身份、replay边界及写完成协议

循环状态与attention页并非同一种token分片；修复必须覆盖scheduler、worker和外部对象身份。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [vllm-project/vllm-ascend #23873](https://github.com/vllm-project/vllm-ascend/pull/23873)；2026-12-01T06:31:17Z；`938761f5696b` | PCP/DCP下token对象按DCP rank隔离，循环state保真实PCP head分区；新Memcache CP layout身份覆盖模型、dtype、草稿、PP和span，非法可达mask直接拒绝，不再宽松fallback。 |
| [vllm-project/vllm-ascend #23565](https://github.com/vllm-project/vllm-ascend/pull/23565)；2026-12-01T16:41:24Z；`6432389a6770` | layerwise Memcache与KVPP/PP/PCP组合，只访问本rank实际注册层；未注册层不再回退执行层索引，避免offset越界。 |
| [vllm-project/vllm-ascend #23643](https://github.com/vllm-project/vllm-ascend/pull/23643)；2026-12-01T08:42:37Z；`c7c458fe6646` | 普通prefill chunk在最后完整replay页边界停下，先物化checkpoint再复用scratch；14,757词元/2,944页示例在14,720分割，37词元另chunk，spec verify窗口保持原早退。 |
| [vllm-project/vllm-ascend #23540](https://github.com/vllm-project/vllm-ascend/pull/23540)；2026-12-01T02:39:36Z；`a0f797cca115` | DSpark K=0仍更新context KV却不走attention hook，现以step边界restore/save补齐最终draft写和write_finish；独立companion cache排除并按物理layer去重hook。 |
| [vllm-project/vllm-ascend #23945](https://github.com/vllm-project/vllm-ascend/pull/23945)；2026-12-01T15:08:20Z；`8409f73f8374` | MultiConnector所有子项收到实际分配blocks，仅外部token计数不同；恢复offloading在block重分配时flush在途store jobs的上游约定。 |
| [vllm-project/vllm-ascend #23218](https://github.com/vllm-project/vllm-ascend/pull/23218)；2026-12-01T02:03:49Z；`815340a85539` | GLM-5.3-Flash opt-in Mooncake layerwise offload按request/token端点持有快照并等待store保存/Push读完成；indexer、tail及原生MTP缓存仍常驻，不能当全模型状态卸载。 |

**实践建议：** KV池部署优先回归跨请求复用、抢占及混合并行，不能用无缓存准确率替代缓存生命周期测试。

<a id="topic-5"></a>
## 开源工程

### Transformers 5.25.0正式发布，默认启用Hub kernels

[huggingface/transformers v5.25.0](https://github.com/huggingface/transformers/releases/tag/v5.25.0)（2026-12-01T18:05:19Z，`9bb706e3f2e0`）。

2026-12-01 18:05:19Z正式发布v5.25.0：kernels成为基础依赖，from_pretrained默认use_kernels=True，支持设备可在未装flash-attn时加载Hub FlashAttention内核；同时打包Ergo、Kolibri1.1、MiniCPM5 MoE、Param2MoE等实现。此为版本集成事件，不能把各模型的论文指标或内核存在当作全负载提速。 **实践与建议：**生产升级先核离线下载、Hub内核版本和支持设备；需要旧行为可显式use_kernels=False。

### Molmo2视频采样与批内索引改变，预处理缓存需迁移

[huggingface/transformers #51325](https://github.com/huggingface/transformers/pull/51325)（2026-12-01T14:16:12Z，`911076cca2aa`）；[huggingface/transformers #51309](https://github.com/huggingface/transformers/pull/51309)（2026-12-01T13:26:11Z，`3ce91f592f18`）。

视频采样改为检查点Hub处理器语义，9.72秒/25fps示例从19帧变21帧；image/video pooling索引改为每个输入自身偏移，由模型加回批偏移，修复单项缓存后重新拼批的错图/越界。5.20–5.24多项处理缓存和手写全局偏移与新模型不兼容，新处理器也不能直接配旧模型。 **实践与建议：**预处理器和模型同版本升级，重建多图/多视频缓存与golden输出；单图/单视频索引本身不受此偏移变化影响。

### Transformers可续用线性注意力缓存，并修自混合精度mask溢出

[huggingface/transformers #51518](https://github.com/huggingface/transformers/pull/51518)（2026-12-01T16:34:21Z，`4d486205a390`）；[huggingface/transformers #51481](https://github.com/huggingface/transformers/pull/51481)（2026-12-01T08:51:43Z，`870024d9c4bc`）。

解除纯线性注意力模型从已有Cache继续generate的旧门控，支持完整或增量input_ids，补齐辅助解码对assistant缓存的需求；SDPA position-bias mask则取key与bias两种dtype都可表达的最小值，修FP32权重/BF16 autocast时填充值溢出。 **实践与建议：**长期会话和assisted generation用户加入已有缓存续写回归；混合精度测试应覆盖FP32权重加autocast，不能仅测试BF16权重。

### Megatron的GDP训练默认迁至cuDNN Frontend

[NVIDIA/Megatron-LM #8282](https://github.com/NVIDIA/Megatron-LM/pull/8282)（2026-12-01T21:36:13Z，`c27e73bf7a22`）。

Gated Delta Product（GDP）及chunkwise上下文并行（CP）替换CuTeDSL集成，要求cuDNN Frontend1.33.0，参数改为gdp_backend={cudnn,fla}且默认cudnn；FP32状态checkpoint间距由gdp_checkpoint_every_n_tokens控制，默认192个展开子token行。推理路径与训练后端选择独立。 **实践与建议：**旧gdp_cutedsl_kernel参数与依赖一起迁移，区分训练状态重算和推理核；此补丁未给可泛化整模型加速数。

### Megatron将MLA上投影反向梯度直接产成MXFP8

[NVIDIA/Megatron-LM #9424](https://github.com/NVIDIA/Megatron-LM/pull/9424)（2026-12-01T21:17:48Z，`308dea35a46d`）。

在TE提供对应kernel且满足BF16、MXFP8 E4M3与相应MLA融合条件时，Q RoPE及KV split反向直接写行/列量化梯度和GEMM swizzle scales，供上投影反向使用，避免先写BF16再量化；Q前向RoPE/量化及attention所需scale布局也可融合。TP/CP>1、THD、重算等仍走回退路径。 **实践与建议：**按TransformerConfig条件与TE符号可用性核命中率，不能只开一个flag就假定所有MLA训练启用。

### Megatron RL复用logits存储作为选择性logprob梯度

[NVIDIA/Megatron-LM #9859](https://github.com/NVIDIA/Megatron-LM/pull/9859)（2026-12-01T12:07:16Z，`9fdc9f7e1fc7`）。

选择性词表logprob反向在logits为本算子拥有的中间结果时写回原storage，省empty_like梯度和logits[:,:-1]切片反向再分配的两个同级大张量；通过移位标签和最后丢logprob代替预先切logits。非拥有输入保留分配路径。 **实践与建议：**大词表RL关注峰值logits显存，核共享/leaf输入的保守路径；未给完整训练step对照。

### Megatron修动态batch schedule下学习率迭代边界

[NVIDIA/Megatron-LM #8411](https://github.com/NVIDIA/Megatron-LM/pull/8411)（2026-12-01T12:07:03Z，`ac0481e18d9a`）。

train_iters与step_batch_size_schedule并用时，按每迭代实际消耗样本换算warmup、cosine/WSD衰减及weight decay期限；100步、batch8后16的CPU复现，旧warmup/decay在2/13步结束而配置为10/100步，修后命中配置。 **实践与建议：**有batch schedule的续训核累计样本和学习率轨迹，并修旧GPT3示例同时指定schedule/global batch的非法组合。

### Megatron修MFSDP残差回放边界与DSA分网格梯度范数

[NVIDIA/Megatron-LM #8422](https://github.com/NVIDIA/Megatron-LM/pull/8422)（2026-12-01T12:06:49Z，`b8feb3bf45c6`）；[NVIDIA/Megatron-LM #9370](https://github.com/NVIDIA/Megatron-LM/pull/9370)（2026-12-01T09:39:49Z，`2fefdb325a3d`）。

逐层残差回放在所属FSDP层权重gather后完成，Shortcut-MoE配对不拆；公开72GPU回执相对无回放每卡省10.31GiB、policy时间+2.18%，模型/硬件细节在内网，不能泛化。另DSA indexer/非indexer范数分别依梯度DTensor布局归约，修dense与expert混网格导致MFSDP v2首步失败。 **实践与建议：**MFSDP用户先验证首步与回放重算边界；内网性能回执保留证据不足，不新增估计。

### Megatron Bridge进入维护期，归档日期改为12月21日

[NVIDIA-NeMo/Megatron-Bridge #7211](https://github.com/NVIDIA-NeMo/Megatron-Bridge/pull/7211)（2026-12-01T18:32:01Z，`0f833248ae78`）。

12月1日合入正式迁移指引：独立Bridge仅接关键修复，预计2026-12-21归档；新模型/转换功能转Megatron-LM。模型bridge已迁入不等于训练recipes/data/PEFT全部完成，现有训练继续用Bridge直到对应支持可用；standalone v0.8为最后独立版的计划，而主干0.9/ MCore0.22 version bump本身不是发布。 **实践与建议：**避免独立megatron-bridge与Megatron-LM同时安装造成同名megatron.bridge冲突；按工作负载核迁移tracker，并实际验证checkpoint save/resume。

### Bridge在NVFP4常驻专家上训练Beam LoRA

[NVIDIA-NeMo/Megatron-Bridge #7199](https://github.com/NVIDIA-NeMo/Megatron-Bridge/pull/7199)（2026-12-01T16:53:40Z，`f7ad5722c9be`）。

冻结专家保持ModelOpt NVFP4 packed存储，GEMM前逐expert解量化成BF16，反向重解量化，无FP4 tensor-core计算。Beam501B、4×8H200、EP32、4K Tulu3 packs、rank128 LoRA、同seed100步：74.13→53.31GiB/卡，12.17→13.34秒/步，末验证loss1.4590/1.4597。单seed且量化基座不同，不是质量等价证明。 **实践与建议：**仅plain DDP、ETP1、BF16且不混FP8/FP4 recipe；只存adapter，DoRA/FSDP/合并全量导出不支持，先核checkpoint布局。

### Bridge修Inkling2变长重编译与Nemotron导出层序

[NVIDIA-NeMo/Megatron-Bridge #7148](https://github.com/NVIDIA-NeMo/Megatron-Bridge/pull/7148)（2026-12-01T06:23:51Z，`254f1a6065c7`）；[NVIDIA-NeMo/Megatron-Bridge #7168](https://github.com/NVIDIA-NeMo/Megatron-Bridge/pull/7168)（2026-12-01T11:59:35Z，`2e30e74c4dc0`）。

Inkling2相对attention按128/1024-token桶编译并提高重编译上限，避免长度变化八次后回eager物化平方attention；padding词表logit用有限负值以免熵0×-inf变NaN。Nemotron-H原生HF导出保留checkpoint的decoder/MTP层pattern，避免拿参考模型层序重建导致缺键和错网络。 **实践与建议：**变长RL核编译桶与熵梯度；导出验证tensor、logits与续训配置，HF权重导出不能替代优化器恢复。

### TorchTitan异步读取训练指标，torchft保留自身同步边界

[pytorch/torchtitan #6132](https://github.com/pytorch/torchtitan/pull/6132)（2026-12-01T19:05:14Z，`9a03490a06bf`）；[pytorch/torchtitan #6468](https://github.com/pytorch/torchtitan/pull/6468)（2026-12-01T19:28:05Z，`5b5553f47fc6`）。

log_async启动非阻塞主机拷贝，在下一步设备工作入队后flush；token/FLOP/aux loss归约保持tensor，计时用设备event，减少log_freq=1每步.item阻断数据准备。torchft在下一轮forward前flush，避免zero_grad重配quorum进程组；其有限性检查仍每步同步，不能期待同幅性能收益。MetricsProcessor.log移除。 **实践与建议：**适配日志API并接受step N日志延后一轮，确保validation/结束flush；使用设备计时对齐新旧吞吐口径。

### TorchTitan DistMuon支持TP与FSDP多轴存储

[pytorch/torchtitan #5678](https://github.com/pytorch/torchtitan/pull/5678)（2026-12-01T05:52:31Z，`6def70fd6aec`）。

FlexShard可将DP/TP分片沿组合transport group聚成完整矩阵做Newton–Schulz，再还原原DTensor布局；显式caller-owned transport meshes、strided/不均匀分片与交换buffer偏移检查避免返回片段覆盖未读输入。Kimi K3取消旧TP guard并给多并行组合验证。 **实践与建议：**迁移BucketConfig.mesh等API，核组合rank集合和连续存储约束；非整除strided分片等仍拒绝，不等于任意布局均可。

### TorchTitan HybridEP将路由分数吸收到W2前

[pytorch/torchtitan #5976](https://github.com/pytorch/torchtitan/pull/5976)（2026-12-01T18:54:31Z，`fb7a104dd059`）。

在无输出norm专家中把s×W2(h)改为W2(s×h)，bias另乘s，HybridEP复用DeepEP的router梯度路径；有output norm时仍在norm后乘，FP32乘再cast改变BF16舍入。默认完整激活重算仍回放W2，省回放是后续工作。2×H800、83M模型200步只支持短程稳定性，最终FP32 post-norm分支GPU复测仍待补。 **实践与建议：**按输出norm、bias和checkpoint组合验梯度，不把此实现描述成已消除全部W2重算。

### TorchTitan新增64GPU Muse Spark变长配方，内存边界需保留

[pytorch/torchtitan #5882](https://github.com/pytorch/torchtitan/pull/5882)（2026-12-01T07:09:32Z，`2492504af371`）。

816B BF16 Dist-MoE配方用DP8/CP8/EP64、TP1、32K序列、host Adam moments，接入varlen KV all-gather并设max_num_documents=128，避免旧64槽在C4约10.7% padding。最终128槽的64真GPU结果来自含其他改动的整套stack，单独本commit只完成fake-PG等验证；早期真GPU只余约4GiB。 **实践与建议：**配方是可复用内存策略，不保证最终孤立提交能稳态放下；吞吐须区分padding token与有效token。

### VeOmni绕开ExtraParallel BF16 PreMulSum零梯度

[ByteDance-Seed/VeOmni #1506](https://github.com/ByteDance-Seed/VeOmni/pull/1506)（2026-12-01T08:30:43Z，`54c0f79a5fc1`）。

ExtraParallel组大于1且全局gradient_divide_factor不同于FSDP reduce-scatter组大小时，PyTorch走NCCL PreMulSum，host FP32 scalar按BF16解释可被截成0，静默清零梯度；改用SUM通信再本地ATen除法，限定多rank ExtraParallel单元。 **实践与建议：**MoE专家并行加FSDP2优先核梯度非零和归一化，不能只用loss有限判训练正确。

### VeOmni按模块有效token做梯度累积归一化

[ByteDance-Seed/VeOmni #1505](https://github.com/ByteDance-Seed/VeOmni/pull/1505)（2026-12-01T08:30:32Z，`237d58990a01`）。

可选loss_reduction=token_mean以模块上报_loss_tokens为权重，逐microbatch将loss乘token数反向，累积窗口总token数归一化后再clip，避免变长多模态microbatch等权带来的目标偏移；同时加强无效grad跳步及观测。 **实践与建议：**多任务/多解码模块先核各模块token计数与loss定义，不能把token_mean当不改变优化目标的纯提速开关。

### Automodel按pipeline边拆通信器修PyTorch2.15回退

[NVIDIA-NeMo/Automodel #4972](https://github.com/NVIDIA-NeMo/Automodel/pull/4972)（2026-12-01T22:14:06Z，`0915ab7b6614`）。

新增并默认pp_p2p_per_edge，在支持的PyTorch构建中为有向pipeline边分独立两rank NCCL communicator，避免同一个PP queue串行发送/接收。H100同镜像、相同旧workflow仅改此项，DeepSeekV3 256GPU6.937→5.370秒，KimiK2 14.577→8.512秒。最终recipes还叠加批量/布局/重算等，不能全归此项；DeepEP EP64跨节点访问错误未解决。 **实践与建议：**升级训练栈先用同workflow隔离P2P回退，区分Mamba修正、MTP工作量和recipe优化；不把历史有dead Mamba的速度当正确模型目标。

### KAI发布0.19.1与0.16.19，另修主线DRA与循环队列

[kai-scheduler/KAI-Scheduler #2763](https://github.com/kai-scheduler/KAI-Scheduler/pull/2763)（2026-12-01T21:48:28Z，`76a16beddcae`）；[kai-scheduler/KAI-Scheduler #2773](https://github.com/kai-scheduler/KAI-Scheduler/pull/2773)（2026-12-01T21:45:40Z，`f80e3233d636`）；[kai-scheduler/KAI-Scheduler #2726](https://github.com/kai-scheduler/KAI-Scheduler/pull/2726)（2026-12-01T21:39:38Z，`9e9da0cbb97e`）；[kai-scheduler/KAI-Scheduler v0.19.1](https://github.com/kai-scheduler/KAI-Scheduler/releases/tag/v0.19.1)（2026-12-01T08:05:34Z，`45ceacdcfa38`）；[kai-scheduler/KAI-Scheduler v0.16.19](https://github.com/kai-scheduler/KAI-Scheduler/releases/tag/v0.16.19)（2026-12-01T17:51:10Z，`bf1734d85131`）。

12-01两个正式发布分别带NvFraction memory/fraction限额、Memory Manager NUMA建模等及旧线关键回移；当日晚主线修DRA（动态资源分配）extended resource node-fit、跨session pending allocation恢复，以及父队列成环导致scheduler无穷循环。这些晚间PR晚于两个release，未核tag包含性，不能写成0.19.1已带。 **实践与建议：**集群升级区分release分支和主线补丁，DRA租用与队列层级用户加入重启/预占/成环配置回归。

### TensorRT-LLM修复流水线热身死锁和嵌入图中的NaN扩散

两项修复的主价值是稳定性：分别约束通信等待顺序和未写padding行的数值可见性。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [NVIDIA/TensorRT-LLM #22047](https://github.com/NVIDIA/TensorRT-LLM/pull/22047)；2026-12-01T12:33:47Z；`244709acdce3` | PP热身先交接autotuner缓存再等待GPU，避免tied embedding的集合通信与激活接收形成循环依赖；LoRA额外warmup同样安装作用域内handoff。证据为8×L40S、Qwen3-0.6B、TP2×PP2；不外推A100传输已验。 |
| [NVIDIA/TensorRT-LLM #22951](https://github.com/NVIDIA/TensorRT-LLM/pull/22951)；2026-12-01T12:33:47Z；`ad096b8bbdcf` | padded encoder token模式图replay设置zero_fill_attention_output并用new_zeros，防止未覆盖行的NaN进入Qwen3-Embedding池化。实际触发字段不是旧描述的max_context_q_len_override；feature模式和常规decode不因此全量清零。 |

**实践建议：** 相关部署考虑升级并回归热身/重放；这是指定路径正确性修复，没有统一端到端提速结论。

### ATOM处理闲置DP、插入prefill与投机verify的状态边界

本轮修复并行组中没有请求的rank仍可能参与真实专家和通信工作的问题，并减少符合条件的采样launch。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/ATOM #4025](https://github.com/ROCm/ATOM/pull/4025)；2026-12-01T13:43:54Z；`ec6f404a3d89` | 闲置DP的prefill LM-head保留一条padding投影、sampler零行则不发kernel；避免空batch GEMM/采样挂起，作者在gfx1250 DEP4及MI355X DEP8有请求完成证据。 |
| [ROCm/ATOM #3544](https://github.com/ROCm/ATOM/pull/3544)；2026-12-01T06:53:26Z；`d0a5da6b2e57` | 每步都询问attention builder使DeviceRound知道插入的prefill，避免两次verify间夹chunk后错误沿用设备轮次并杀死TP worker。 |
| [ROCm/ATOM #3564](https://github.com/ROCm/ATOM/pull/3564)；2026-12-01T14:40:05Z；`2b40c34b2212` | MiniMax DSpark按每rank多个KV head扩展block行映射，允许TP1/TP2等合法GQA分片；不是取消所有attention整除约束。 |
| [ROCm/ATOM #3863](https://github.com/ROCm/ATOM/pull/3863)；2026-12-01T16:33:37Z；`227df9bfac91` | 无top-k/top-p过滤的温度采样verify与bonus picks合为一条aiter.spec_verify_pick，保持旧噪声形状/次序；直接import依赖AITER#8708，不能搭旧wheel。 |

**实践建议：** AMD投机服务团队优先回归混合prefill/verify及空闲DP，按AITER依赖配套升级。

### ATOM提供gRPC、缓存成本路由及独立发送进程组件

这些是服务控制面和搬运组织变化；组件合入与上线启用不同。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/ATOM #3673](https://github.com/ROCm/ATOM/pull/3673)；2026-12-01T13:25:32Z；`83e13c966d84` | 新增atom.grpc.v1协议，Generate/Abort及信息接口复用HTTP准入/engine，request_id必须唯一；Abort以CANCELLED结束，取消预处理/部分提交也须清理已派生序列。 |
| [ROCm/ATOM #3406](https://github.com/ROCm/ATOM/pull/3406)；2026-12-01T05:45:38Z；`0b2754f11fb0` | agentic路由按inflight_prefill_tokens + uncached_tokens + 等价请求权重选择worker，KV event index贡献只减真正覆盖的前缀，避免纯命中率或纯排队量失衡；成本模型非通用SLA证明。 |
| [ROCm/ATOM #3865](https://github.com/ROCm/ATOM/pull/3865)；2026-12-01T06:49:08Z；`805933ed780d` | 把Mooncake producer发送运行体放独立进程，HIP IPC传pool内视图，注册仅staging，等待READY和credits；此PR明确无caller，后续#3866才启动，默认关闭，不能写成现成启用优化。 |

**实践建议：** 路由/服务团队深入阅读取消和队列身份；独立发送进程继续观察集成状态。

### 昇腾P/D数据路径减CPU描述符成本，并修正投机和负载统计

这些改动分别控制搬运布局、编译replay大小与真实专家工作量，不能混成一个吞吐倍数。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [vllm-project/vllm-ascend #23091](https://github.com/vllm-project/vllm-ascend/pull/23091)；2026-12-01T08:56:23Z；`f15acf833c70` | Mooncake≥0.3.14的连续uint64数组接口替代tolist装箱，旧版本自动回退list；消除Python包装并非网络本体零拷贝保证。 |
| [vllm-project/vllm-ascend #23415](https://github.com/vllm-project/vllm-ascend/pull/23415)；2026-12-01T02:23:00Z；`c67d73eb457d` | 整块AscendStore传输地址/长度模板按cache group缓存并在注册变更失效；部分块仍走clip，返回列表保持独立。 |
| [vllm-project/vllm-ascend #22582](https://github.com/vllm-project/vllm-ascend/pull/22582)；2026-12-01T01:09:29Z；`28f3077e97c5` | 同storage/stride的K与scale视图合并包围字节span，包含内部padding但不含尾stride空白；最后访问字节边界保证不因多余backing容量误判。 |
| [vllm-project/vllm-ascend #23630](https://github.com/vllm-project/vllm-ascend/pull/23630)；2026-12-01T09:14:55Z；`a7c55a342d72` | DCP interleave从全局cache grouping后最终block size自动解析，worker初始化前应用，显式值仍校验对齐。 |
| [vllm-project/vllm-ascend #23776](https://github.com/vllm-project/vllm-ascend/pull/23776)；2026-12-01T09:17:23Z；`f31c8ce0d00e` | PCP bounded SWA replay按本rank等宽slot分片而非全局保留窗扩输入，避免MegaMoE容量超限并统一restore stride。 |
| [vllm-project/vllm-ascend #23774](https://github.com/vllm-project/vllm-ascend/pull/23774)；2026-12-01T10:17:23Z；`bca75e4f6bca` | FP8 indexer共享大cache临时复用显式stride K/scale写，绕开A5 ScatterNdUpdate SIMD stride dtype问题；是operator未修前workaround。 |
| [vllm-project/vllm-ascend #23193](https://github.com/vllm-project/vllm-ascend/pull/23193)；2026-12-01T02:49:35Z；`40fcc14443ad` | DFlash2 grouped conv按实际num_query_tokens而非1+K常量，修复anchor-first布局跨相邻请求混入hidden state。 |
| [vllm-project/vllm-ascend #23826](https://github.com/vllm-project/vllm-ascend/pull/23826)；2026-12-01T05:22:55Z；`6e8696370916` | GLM DSpark兼容元数据lookup传draft revision，与实际固定checkpoint一致，防止MLA权重走Qwen GQA loader。 |
| [vllm-project/vllm-ascend #23178](https://github.com/vllm-project/vllm-ascend/pull/23178)；2026-12-01T05:10:15Z；`eb730e74f93d` | 闲置DP rank的专家仍处理其它rank token，MRV2 non-AllGather负载需全EP组保留；A3 DP4×TP4实录旧代码丢76% token-expert计数，不是那些rank真的闲置。 |
| [vllm-project/vllm-ascend #22911](https://github.com/vllm-project/vllm-ascend/pull/22911)；2026-12-01T06:15:16Z；`0ff8972a876e` | 符合A3/A5条件的softmax/renorm sigmoid gating融合逻辑→物理EPLB映射；无logical-ID callback才准入，非renorm sigmoid及部分grouped路径仍排除。 |
| [vllm-project/vllm-ascend #23799](https://github.com/vllm-project/vllm-ascend/pull/23799)；2026-12-01T08:49:57Z；`d4e8497948ba` | xlite按TP/DP/EP最大collective payload申请HCCL缓冲，代替全部使用进程默认200MB；消息估计与0=未用的约定须和xlite依赖配套。 |

**实践建议：** 框架团队按实际connector和speculator配置复现；数字为作者特定A3诊断，不代表所有MoE丢相同比例。

### PyTorch的TMA选择与通信重排：避免把局部核收益当训练提速

PyTorch采用默认分支实际commit作交付证据：相关PR在GitHub为closed、merged=false，不能据此写成常规PR合并；本轮已打开默认提交及patch确认。

| 默认分支提交／时间（UTC） | 已核机制与边界 |
|---|---|
| [pytorch #199818](https://github.com/pytorch/pytorch/commit/a9cdad7af1abc201611a1018228e4d5d22a8f5db)；`a9cdad7af1ab`；2026-12-01T23:34:07Z | Inductor在pointwise/reduction间对TMA和pointer loads做受控autotune，默认off，大静态核>2^23元素且≥20微秒才使用新增pool。GH200/GB200、4,977 shape的2.15/2.32倍是对旧TMA路径；旧TMA约为pointer的0.43–0.46倍，不能表述为比现有最佳路径普遍快两倍。本PR在11月28日落地、29日revert后，本日新commit再次落地，属于重落地增量。 |
| [pytorch #205804](https://github.com/pytorch/pytorch/commit/428e18cd25398e3fbffe4c011d8b7fd1bdf3312b)；`428e18cd2539`；2026-12-01T12:31:25Z | 按process group建FIFO通信时间轴，sink-wait与hoist考虑排队延迟及grouped compute，不交换同组collective顺序；不模拟跨组资源争用和CPU launch成本，组名未解析时退回独立stream估计。 |

**实践建议：** 编译器团队深入阅读估计条件；复现同时记录编译预算、后端选择与真实训练关键路径。


### AOTAutograd重落地输入重叠guard：正确性依赖成本修复先到位

PyTorch采用默认分支实际commit作交付证据：相关PR在GitHub为closed、merged=false，不能据此写成常规PR合并；本轮已打开默认提交及patch确认。

| 默认分支提交／时间（UTC） | 已核机制与边界 |
|---|---|
| [pytorch #206571](https://github.com/pytorch/pytorch/commit/c5dbe6145f35226cc3224c4a3a10ac0676c7d785)；`c5dbe6145f35`；2026-12-01T02:51:44Z | 按storage分桶、合并重复tensor并排序区间后扫描，常见不相交view接近线性；全区间交叠时仍可平方，不能声称复杂度完全消除。 |
| [pytorch #206572](https://github.com/pytorch/pytorch/commit/e9ef8fa8923332afa3b69236d2b9638fa8632398)；`e9ef8fa89233`；2026-12-01T02:51:44Z | 有Dynamo source且抑制guard的重叠检查改用hinted meta布局，省动态符号逐pair成本；unbacked/nested/export等保符号路径。 |
| [pytorch #206573](https://github.com/pytorch/pytorch/commit/06aa69b3930cd58f274344109fde05901d496de4)；`06aa69b3930c`；2026-12-01T02:51:44Z | StorageOverlapPartition除重叠连通组，还检查原共享storage组未变；该提交本身只安装guard类型，后续才发出使用。 |
| [pytorch #206517](https://github.com/pytorch/pytorch/commit/c3090f6f1ea2d20c9cbd4589e0ac686d6cf6dea7)；`c3090f6f1ea2`；2026-12-01T02:51:44Z | 输入有mutation时发分区guard，重叠模式变化则recompile，含静态shape；重复输入被AOTDedupe丢弃后source错位场景不装该guard，不能称全部别名输入都已保护。历史Shampoo回退原因99→2422秒为旧实现编译成本，不是本次训练时长。 |

**实践建议：** 训练编译/优化器团队按完整提交栈升级，对大量view及输入mutation回归编译时间和别名语义。


### PyTorch修正autocast缓存身份、subclass view及autotune共享bias

PyTorch采用默认分支实际commit作交付证据：相关PR在GitHub为closed、merged=false，不能据此写成常规PR合并；本轮已打开默认提交及patch确认。

| 默认分支提交／时间（UTC） | 已核机制与边界 |
|---|---|
| [pytorch #207152](https://github.com/pytorch/pytorch/commit/5bc40a977cd753a6084119def3b3d74f7eabe45f)；`5bc40a977cd7`；2026-12-01T02:20:40Z | nested_compile_region缓存及identifier纳入各device的autocast enabled/dtype，避免内外autocast复用同子图使float32错成BF16；每状态保独立reuse budget。 |
| [pytorch #205172](https://github.com/pytorch/pytorch/commit/4c37daeb579c4906d762919b110c77e368de5f57)；`4c37daeb579c`；2026-12-01T06:09:19Z | strict export重放autocast时实际应用上下文，解决SDPA混dtype拒绝或错误dtype元数据；与前项相互配套。 |
| [pytorch #203366](https://github.com/pytorch/pytorch/commit/192f70c27afeb6920ee6ec9d4369f26ee5c21bfa)；`192f70c27afe`；2026-12-01T02:36:28Z | subclass view的dtype转换移到as_strided路径，view replay使用自身转换，修正compile语义。 |
| [pytorch #205740](https://github.com/pytorch/pytorch/commit/f18c9c7811cfd7e5d9558e3f0df8e01e2e8d8a3b)；`f18c9c7811cf`；2026-12-01T08:50:53Z | addmm非连续bias在所有autotune候选前只物化一次，避免ATen候选读已被DCE丢弃buf而NameError；普通非autotune路径不变。 |

**实践建议：** 混合精度和export流水线优先回归真实dtype、子图复用及非连续bias，不能只检查形状正确。


### HostMemPool开放Python分配回调，NUMA pinned内存策略可显式接入

PyTorch采用默认分支实际commit作交付证据：相关PR在GitHub为closed、merged=false，不能据此写成常规PR合并；本轮已打开默认提交及patch确认。

| 默认分支提交／时间（UTC） | 已核机制与边界 |
|---|---|
| [pytorch #206673](https://github.com/pytorch/pytorch/commit/92a68877570042e8e9a8a4e91442ad522326eabb)；`92a688775700`；2026-12-01T04:50:25Z | HostMemPool.from_py_allocator接受alloc(size)/free(ptr,size)，并验证返回确为pinned host memory；可用于NUMA节点池。free可能更晚在另一线程调用，alloc失败不自动重试；不是允许任意Python内存作为CUDA异步传输缓冲。 |

**实践建议：** 大规模CPU卸载与数据加载团队考虑采用，验证回调生命周期、失败行为及NUMA局部性。

<a id="topic-6"></a>
## 硬件软件协同

### Trainium3SR：以SRAM芯片承接解码，当前为有限预览；Trainium4新增CPTC披露仍是路线图

**机构／日期／状态：Amazon，12月1日；Trainium3SR有限预览，Trainium4计划2027年下半年。** 新系统把Trainium3的预填充与SRAM芯片的解码连接到同一扩展网络和Neuron软件栈，针对逐词元权重读取受带宽限制的问题。官方以Ergo声称从400+到最高2,200输出词元/秒、接近5倍；未给芯片数、并发、输入输出长度和尾时延，无法判定等资源收益。Trainium4目标从早期6倍算力／4倍带宽修订为10倍／5倍、显存2倍；本次正文未说明10倍的精度口径。新命名的Computed Permutation Trellis Coding（CPTC，计算置换网格编码）声称KV缩小3.5倍且保质量，但算法、任务和误差协议未披露。**建议继续观察**架构资料和可运行配方；这些是发布状态与设计方向的实质变化，尚不足以采用峰值作容量规划。[官方技术公告](https://www.aboutamazon.com/news/aws/aws-trainium3sr-ai-inference-chip)


### EC2 P7 Rubin进入正式供给，网络新规格不能直接换算LLM吞吐

**机构／日期：AWS／NVIDIA，12月1日。** 双方官方材料确认P7-Rubin实例正式可用，并介绍Vera Rubin NVL72的P7 UltraServer形态；区域、配额与具体SKU需另查。Amazon同时披露Nitro v7每卡最高1.6Tb/s、消息率10倍、第五代EFA（弹性网络适配器）全加密网络。这些是网络规格，不能当集合通信有效带宽或训练扩展效率。NVIDIA公布Ergo高交互下相对GB300最高10倍，应结合工程节的AgentX负载曲线解读，不能与SRAM的2,200输出词元/秒直接比较。**建议基础设施团队深入阅读并等待目标负载验证**。[AWS正文](https://aws.amazon.com/blogs/aws/aws-builds-for-more-ambitious-agents/) · [NVIDIA公告](https://blogs.nvidia.com/blog/aws-vera-rubin-general-availability-amazon-ec2-agentic-physical-ai/)


### TensorRT-LLM新增融合MoE与跨请求编码，硬件验证和数值约束仍在

本轮将减少launch与数据搬运的几个独立路径合并阅读，避免把微核设计改写成模型统一加速。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [NVIDIA/TensorRT-LLM #21707](https://github.com/NVIDIA/TensorRT-LLM/pull/21707)；2026-12-01T13:53:40Z；`3fa72ce291ae` | MXFP8 fused FC1+FC2新增SM100/103端口并保留SM107路径；hidden_size须512对齐、BF16输出、受限SwiGLU，无expert bias/EPLB。Blackwell使用单独输入量化launch，不能套用Rubin的量化重叠；PR未建立充分SM100/103硬件验证。 |
| [NVIDIA/TensorRT-LLM #21206](https://github.com/NVIDIA/TensorRT-LLM/pull/21206)；2026-12-01T18:43:13Z；`203e14f7f3df` | 门控RMSNorm按行宽与元素字节数选择tile高，BF16 N128取8行、N64取16行；大batch分组条件另为M≥65536且tile4。更高tile会改变归约舍入，不能声称与旧四行逐位一致。 |
| [NVIDIA/TensorRT-LLM #21052](https://github.com/NVIDIA/TensorRT-LLM/pull/21052)；2026-12-01T02:33:44Z；`921ec5a63bba` | 兼容请求媒体可共用tower调用并按processor item边界还原embedding；准备后的媒体需LLM.preprocess及完整item_refs。共享GB200的GLM视频两个请求由两次降一次调用是作者功能/数值证据；未知cost、缺少长度、PP回退等仍限制混批。 |

**实践建议：** 内核团队按shape与精度复现，服务团队按模型的processor元数据和批预算验证；新路径不等于所有组合已通过CI。

### Transformer Engine扩展逐行NVFP4与编译，并修复尺度和设备缓存

低精度可训练性与训练状态更新同时推进；下表版本为已合入源码，未宣称已进入正式包。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [NVIDIA/TransformerEngine #3776](https://github.com/NVIDIA/TransformerEngine/pull/3776)；2026-12-01T22:11:13Z；`a2dfc801164f` | GroupedLinear新增row_scaled_activation前反向，Linear/LayerNormLinear/MLP/GroupedLinear新增逐行权重尺度。BF16权重维度须32整除，grouped快速路径另有128对齐；FP32中间输出再施行行列尺度，部分GELU/梯度仍逐组fallback，te.ops.GroupedLinear明确不支持；sequence parallelism和Userbuffers overlap也不支持，逐行权重尚无完整E2E训练证据。 |
| [NVIDIA/TransformerEngine #3534](https://github.com/NVIDIA/TransformerEngine/pull/3534)；2026-12-01T07:28:13Z；`44f02f2abfea` | LayerNormLinear/MLP全图compile覆盖反向、动态batch和norm输出，FP8权重缓存按首microbatch更新；GPU控制缓存更新及融合wgrad累加仍走eager。forward try/finally里的graph break还依赖Dynamo修复，不能仅升级TE就视为关闭所有编译缺口。 |
| [NVIDIA/TransformerEngine #3825](https://github.com/NVIDIA/TransformerEngine/pull/3825)；2026-12-01T09:41:10Z；`d535a1b475fa` | FusedAdam.update_param替换参数及FP32 master而保留Adam历史；支持remainder、量化和DTensor，先校验参数身份/mesh/placement/shape再修改，适合只加载模型权重后的状态协调。 |
| [NVIDIA/TransformerEngine #3966](https://github.com/NVIDIA/TransformerEngine/pull/3966)；2026-12-01T09:30:23Z；`b17f6ce5a929` | unfused DelayedScaling在当前amax=0时保留原history和scale，与fused对齐；NaN窗口差异仍保留。RTX4090、torch2.14.1/TE2.21补丁测试由作者报告，非本轮运行。 |
| [NVIDIA/TransformerEngine #3969](https://github.com/NVIDIA/TransformerEngine/pull/3969)；2026-12-01T17:33:25Z；`a9a1103f771d` | 每线程norm plan cache再按CUDA device分区，避免多GPU同进程cuDNN handle和stream设备不匹配；包含切换设备显式stream的LayerNorm/RMSNorm前反向回归。 |

**实践建议：** 训练框架团队深入阅读；数值修复优先回归，再按优化器状态、量化recipe和编译fallback逐项采用。

### 同步修复集中于数据可见性：cluster、TMA重填和PDL偏置读取

这些问题可能只在并发、非默认stream或特定pipeline调度下出现，单流短测通过不足以排除。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [flashinfer-ai/flashinfer #9799](https://github.com/flashinfer-ai/flashinfer/pull/9799)；2026-12-01T21:33:41Z；`187c7a39c518` | split-K远端CTA写mailbox后，owner需cluster作用域acquire；CTA作用域mbarrier wait不足以建立跨CTA可见性；本修复证据主要为编译/PTX/IR核查，未独立运行硬件长压。 |
| [flashinfer-ai/flashinfer #9868](https://github.com/flashinfer-ai/flashinfer/pull/9868)；2026-12-01T20:41:44Z；`e7f17d09a50d` | SM120 Sage K/V单共享stage复用前加async-view fence与warp同步，防止TMA提前覆盖仍未完成的ldmatrix读。 |
| [flashinfer-ai/flashinfer #9769](https://github.com/flashinfer-ai/flashinfer/pull/9769)；2026-12-01T01:55:16Z；`aefbb234f414` | SM90 MXFP4/NVFP4 pull MegaMoE五处stage release前加proxy fence，显式排序普通scale读与下一次TMA refill。 |
| [flashinfer-ai/flashinfer #9145](https://github.com/flashinfer-ai/flashinfer/pull/9145)；2026-12-01T20:45:03Z；`1b56f38de45e` | tinygemm的bias读取移至每线程PDL等待之后；静态权重TMA仍可提前，不能把所有操作都粗略串行化。 |
| [flashinfer-ai/flashinfer #10194](https://github.com/flashinfer-ai/flashinfer/pull/10194)；2026-12-01T08:50:14Z；`5f58894e8780` | 五个CuTe参考辅助核传入当前CUDA stream，避免非默认stream的NVFP4权重准备/激活staging静默错值。 |
| [NVIDIA/cudnn-frontend #3056](https://github.com/NVIDIA/cudnn-frontend/pull/3056)；2026-12-02T00:04:07Z；`f8902420e373` | 对应split-K barrier修复迁入cuDNN前端批不变GEMM；前端develop合入不等于nightly已成为支持的稳定版。 |

**实践建议：** 相关硬件部署优先核对版本；验收包含并发独立stream、图replay和长时间压力，不能仅看平均吞吐。

### FlashInfer性能派发继续缩小到测过的设备与shape

性能增量主要来自少量launch、量化融合和受测shape的后端选择；本日报不把它们累加成统一模型收益。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [flashinfer-ai/flashinfer #7442](https://github.com/flashinfer-ai/flashinfer/pull/7442)；2026-12-01T18:36:59Z；`ffb23b4df747` | SM10x、256专家top8的1–48词元routing改为一次launch，覆盖规定sigmoid/group条件及预计算topk；重复expert id是逐位等价声明的例外。 |
| [flashinfer-ai/flashinfer #9583](https://github.com/flashinfer-ai/flashinfer/pull/9583)；2026-12-01T20:37:43Z；`60bd0445261e` | SM90 M≤24的BF16激活/FP8 block权重GEMM提供显式specialized后端，内融合1×128激活量化；不是所有Hopper GEMM默认替换。 |
| [flashinfer-ai/flashinfer #10235](https://github.com/flashinfer-ai/flashinfer/pull/10235)；2026-12-01T17:46:20Z；`521f5fa823c7` | B200/B300 paged causal prefill用实测规则选择cuDNN，D64/128/256、page16/32/64、精度与head条件均受限，短query另加门槛；不外推其它设备。 |
| [flashinfer-ai/flashinfer #10237](https://github.com/flashinfer-ai/flashinfer/pull/10237)；2026-12-01T17:38:43Z；`5e91620b5da8` | GB300、BF16、两query行、长KV增加wide split-KV候选与auto记录；其它行数/设备不变。 |
| [flashinfer-ai/flashinfer #7781](https://github.com/flashinfer-ai/flashinfer/pull/7781)；2026-12-01T22:07:44Z；`68d372cb053d` | GDN pretranspose decode按B×HV状态数及V整除选blocks_per_state；新断言拒绝此前会漏写列的非法V，BF16-state核及SM107原有规则不变。 |

**实践建议：** 考虑按生产shape做微基准和完整服务复现，记录auto选择命中率及后端fallback；不要只照抄最佳测点。

### FlashInfer新增RDMA MoE和低精度后端，实验路径明确保持显式选择

接口交付为跨设备/精度实验提供入口，部分实现仍需调用方拥有编码、通信和workspace生命周期。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [flashinfer-ai/flashinfer #9449](https://github.com/flashinfer-ai/flashinfer/pull/9449)；2026-12-01T08:17:43Z；`20ca93798dac` | SM120纯RDMA AlltoAll用NCCL GIN/GDAKI，跨rank即使同机也走RDMA；BF16/FP8/NVFP4 codecs可分别选，opaque布局由调用方保证编码尺度正确。 |
| [flashinfer-ai/flashinfer #9320](https://github.com/flashinfer-ai/flashinfer/pull/9320)；2026-12-01T09:53:44Z；`25fab9d956e1` | SM90 WINT4×AFP8 MegaMoE以PRMT/XOR寄存器查表转换权重，附预处理、自动配置和离线调优；H200单卡测试不替代公开多rank用例独立验证。 |
| [flashinfer-ai/flashinfer #9005](https://github.com/flashinfer-ai/flashinfer/pull/9005)；2026-12-01T23:32:05Z；`b385cc9722e0` | SM103 Nemotron局部专家megakernel放experimental，固定两种hidden/intermediate与expert/topk几何；显式打包权重、FP32路由贡献写调用方缓冲，无auto路由或AOT注册。 |
| [flashinfer-ai/flashinfer #10072](https://github.com/flashinfer-ai/flashinfer/pull/10072)；2026-12-01T23:52:29Z；`283e69ad4c52` | experimental SM120 DSA indexer新增V4.1 candidate blocks及混长ragged prefill设备调度，行长相关决策留设备；基于固定candidate语义的相等不能外推任意稀疏选择质量。 |
| [flashinfer-ai/flashinfer #9777](https://github.com/flashinfer-ai/flashinfer/pull/9777)；2026-12-01T02:34:32Z；`363fb9f7d835` | Rubin NVFP4 GEMM/MoE共享准备后的shuffle权重布局，整合TMA参与和barrier ownership、FC2 finalize及autotune候选；PR未提供可直接引用的统一服务收益。 |

**实践建议：** 算子及通信团队深入阅读，优先核对应硬件、NIC、NCCL与编码依赖，实验模块按原型采用。

### MoRI用HIP GEM分配器绕过RDMA显存重复计账

被NIC pin的hipMalloc大KV在特定amdgpu驱动上会被KFD算两次，随后分配或加载kernel失败；这是内存计账问题而非KV真实翻倍。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/mori #1051](https://github.com/ROCm/mori/pull/1051)；2026-12-01T11:09:02Z；`575f65254da5` | HipGemAllocator在render node建GEM BO、dma-buf导入并以HIP VMM映射，避免KFD对导入BO重复计账；一页dma-buf MR仅在ionic/bnxt_re等具pin能力NIC保持驻留；mlx5的动态attach不会pin，只warning，仍可能evict，hipMemGetInfo也不覆盖这些buffer。该buffer无HIP IPC支持、仅用于dma-buf RDMA，禁止回退ibv_reg_mr。报告影响amdgpu-dkms30.x的dma-buf及31.10–31.60全部注册；不代表公开驱动已修复，需按驱动/虚机/peer-memory/NIC组合验收。 |

**实践建议：** AMD大KV及P/D部署优先深入阅读并考虑复现错误209；该分配器不能被误用为所有HIP OOM的通用解决方案。

### MoRI通信bitcode按架构预构建，减少在线编译部署条件

此前首用bitcode按GPU架构×NIC×CCQE×code-object组合编译，准备镜像也依赖目标环境。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/mori #1117](https://github.com/ROCm/mori/pull/1117)；2026-12-01T10:05:31Z；`a6b9a61bb5d1` | 改为每GPU架构一个LLVM bitcode，NIC等小分支在kernel link时确定，可仅凭hipcc无GPU/NIC预构建并装入wheel；仍支持首用构建，不把IR预编译等同于所有最终机器码已AOT。 |

**实践建议：** FlyDSL/Triton通信集成团队考虑采用并核对链接器与ABI边界。

### AITER修复多split注意力sink与gfx942系统舍入偏差

这两项直接影响模型数值，尤其旧测试容差可能掩盖持续偏差。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/aiter #8852](https://github.com/ROCm/aiter/pull/8852)；2026-12-01T18:56:12Z；`78e7ea63b949` | mla_gluon多KV split时sink此前在每split重复进入softmax分母；改为merge后每sequence仅加一次，单split仍原位完成，覆盖decode及bh64 sparse prefill。 |
| [ROCm/aiter #8653](https://github.com/ROCm/aiter/pull/8653)；2026-12-01T06:37:16Z；`acadfad0e8ee` | gfx942 mHC模块默认FP32→BF16从截断改nearest-even；旧截断每次缩小残差，作者观察同checkpoint的MI300X/MI355X NLL差。ASM seam仍截断，因此测试改与截断参考比较，不能宣称所有mHC路径逐位统一。 |

**实践建议：** 已有低精度部署优先回归；报告的NLL变化属于作者观测，未将局部修复推成整体能力提升。

### AITER的KDA、路由和通信融合按硬件精度精确开放

融合重点是消除中间写回或launch；源码可核的条件比统一百分比更有采用价值。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/aiter #8488](https://github.com/ROCm/aiter/pull/8488)；2026-12-01T16:34:42Z；`e1bc1420fd36` | gfx942/950 Lamport all-reduce-add融合x+y，以FP32加后回原dtype，保原一/两阶段dispatch；其它通信分支不因此融合。 |
| [ROCm/aiter #8043](https://github.com/ROCm/aiter/pull/8043)；2026-12-01T14:05:53Z；`85f4f667f87a` | FlashKDA prefill在gfx950/1250增加pass C gated RMSNorm、中途checkpoint写入与host cu_seqlens计划缓存；设备epoch和per-stream workspace支持图replay，不需要设备到host读长度。 |
| [ROCm/aiter #8840](https://github.com/ROCm/aiter/pull/8840)；2026-12-01T11:58:05Z；`ca48ac131a6a` | gfx950两项默认精确替换：384/top6或128/top3 sqrtsoftplus FlyDSL路由，及H5120、9–128词元Mega-MHC launch；逐位声明只针对对应原核/shape。 |
| [ROCm/aiter #8202](https://github.com/ROCm/aiter/pull/8202)；2026-12-01T06:28:20Z；`f7c608962bca` | gfx1250 B0+、256CU无mask的H5120/Sinkhorn20启用ASM Mega-MHC，AITER_MEGA_MHC_ASM=0可关；仅交付code objects及wrapper，不能把二进制当已读到的kernel源码。 |
| [ROCm/aiter #8189](https://github.com/ROCm/aiter/pull/8189)；2026-12-01T03:52:12Z；`e18203bb64ec` | gfx1250 EP8/16调优并修正tile_m不整除flag粒度的stage1融合；EP16来源位图拓宽，某些tpr未改善，不能声称全域提速。 |
| [ROCm/aiter #7137](https://github.com/ROCm/aiter/pull/7137)；2026-12-01T02:08:36Z；`7787b39d0b7e` | gfx950 sampled top-k新增stable，边界tie取低列、输出按列序，允许deterministic/tie=low走快路；确定性与NaN顺序是接口约定而非任意topk排序。 |
| [ROCm/aiter #7532](https://github.com/ROCm/aiter/pull/7532)；2026-12-01T14:05:01Z；`7745af7d1287` | gfx1101在Triton软件模拟FP4下开放未shuffle的A16WFP4/A8WFP4及调优配置；preshuffle仍要求原生FP4，功能支持不等于硬件FP4吞吐。 |

**实践建议：** 算子团队按具体设备、launch配置及bitwise范围复现；随包更新的二进制需保留hash与驱动条件。

### ATOM的MLA融合：默认优化与显式原型分开验收

不同融合路径对dtype、缓存布局及新AITER接口有不同要求。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/ATOM #2903](https://github.com/ROCm/ATOM/pull/2903)；2026-12-01T08:57:12Z；`ce3d06fb0a7c` | V4.1的合适MXFP8 attention复用AITER fused_norm_rope_attn_rope_cast：BF16 Q、平面KV、Q RoPE/量化、稀疏注意力、逆RoPE/输出量化。需public support query、groups×8=heads和相应权重；专门GPU CI job已从最终diff移除，历史绿色结果不能当当前head门禁。 |
| [ROCm/ATOM #3498](https://github.com/ROCm/ATOM/pull/3498)；2026-12-01T12:12:19Z；`a5891dede30d` | gfx1250 B0、FP8 KV、DCP1、纯decode M≥64且无query replication的K-up+q_pe RoPE+KV写用persistent Gluon核，默认off；A0无BF16 WMMA且flag未自动拦，不能直接开。 |
| [ROCm/aiter #8809](https://github.com/ROCm/aiter/pull/8809)；2026-12-01T14:46:38Z；`6cce30764462` | gfx1250 H64/D512 A8W4 ASM从FP8-Q/BF16-O改为BF16-Q融合RoPE/量化→attention→FP8-O逆RoPE/量化，ABI和caller缓冲重叠校验随之变化；属于二进制接口证据，非可读ASM机制全核。 |

**实践建议：** 考虑复现时固定ATOM/AITER版本、硬件stepping与缓存布局；手动验证最终head，不沿用已撤销CI覆盖。

### TPU稀疏MLA DCP与通信替换：容量、通信和编译模式是三个口径

解码上下文并行（DCP）分片latent cache而复制indexer，容量不会线性扩大到全部状态的DCP倍数。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [sgl-project/sglang-torchtpu #2350](https://github.com/sgl-project/sglang-torchtpu/pull/2350)；2026-12-01T02:59:17Z；`8fb40d76fc76` | GLM-5.3-Flash TPUv7x8作者记录同每rank约46.7GB KV下逻辑容量7.92M→35.64M、4.50倍；正文另有“4 chips”吞吐表，硬件表述不统一，不能混用为同一测点；其8K输入/1K输出表的c1/c16输出吞吐相对TP-only分别下降约13%/50%，容量收益不保证更快。 |
| [sgl-project/sglang-torchtpu #2471](https://github.com/sgl-project/sglang-torchtpu/pull/2471)；2026-12-01T21:51:10Z；`51c97f1bca2e` | eager/SPMD direct-compile以query/LSE All-Gather和输出Reduce-Scatter替代零填充All-Reduce；Dynamo原生AG仍有数值问题，保留AR回退。理论通信减少不能直接称端到端两倍。 |
| [sgl-project/sglang-torchtpu #2468](https://github.com/sgl-project/sglang-torchtpu/pull/2468)；2026-12-01T07:08:05Z；`55acf92f3ff7` | EP1、至少两词元的FP8 MoE以四槽VMEM ring每个命中专家只流一次；静态成本模型依赖均匀路由假设，逐expert计算相同但FP32 combine次序可不同。 |
| [sgl-project/sglang-torchtpu #2522](https://github.com/sgl-project/sglang-torchtpu/pull/2522)；2026-12-01T06:14:51Z；`a2924abb3737` | 默认off的DFLASH_DRAFT_KV_RING仅在草稿各层都是SWA时，以每请求ring保存window加验证余量；floor按prefix hit重置，防止新请求读到前一占用者KV。 |
| [sgl-project/sglang-torchtpu #2523](https://github.com/sgl-project/sglang-torchtpu/pull/2523)；2026-12-01T02:53:06Z；`186e72526678` | TP采样token用eager广播避免deferred in-place污染/挂起，XGrammar各采样后端转eager掩码，避免latent-tail列表变形触发recompile；多host功能证据不自动是性能提升。 |

**实践建议：** TPU长窗服务深入阅读，分别测试逻辑容量、compile后端、真实acceptance及prefix复用。

### 昇腾950新增原生block-FP8，保留checkpoint的128×128尺度

旧加载方案会转量化到MXFP8；新native路径直接消费原始权重和尺度，避免以“同为8位”掩盖表示变更。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [vllm-project/vllm-ascend #21817](https://github.com/vllm-project/vllm-ascend/pull/21817)；2026-12-01T02:06:38Z；`51275a51b132` | additional-config fp8_mode=native，仅Ascend950，动态block激活配npu_quant_matmul/npu_grouped_matmul，显式拒绝dynamic EPLB、fused MC2和MegaMoE组合；测试针对指定GLM/DeepSeek配置，不能扩展成910B或所有FP8模型支持。 |

**实践建议：** 950推理团队考虑复现质量/加载成本/吞吐三组对照；本轮未运行NPU实验。

### Triton修正FP8 WGMMA拆分与同步分析

Hopper矩阵累加的舍入边界与use_acc不是可任意重排的编译细节。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [triton-lang/triton #13037](https://github.com/triton-lang/triton/pull/13037)；2026-12-01T21:03:30Z；`a17b26574e77` | K维拆分只落在原FP32 partial-sum边界，保留原max_num_imprecise_acc间隔；否则不拆，修复间隔变0编译错和初始大acc下丢加数。 |
| [triton-lang/triton #13036](https://github.com/triton-lang/triton/pull/13036)；2026-12-01T19:52:00Z；`21ac87e73a44` | FP8 WGMMA软件partial累加首步尊重use_acc=False，不再混入初始acc；后续partial仍累加，H200有作者回归。 |
| [triton-lang/triton #13020](https://github.com/triton-lang/triton/pull/13020)；2026-12-01T14:06:48Z；`982dae0e5c7f` | 异步global→shared copy拒绝跨CTA布局并在pipeliner避免不合法cp.async，保留转置dot operand的source CTA布局。 |
| [triton-lang/triton #13014](https://github.com/triton-lang/triton/pull/13014)；2026-12-01T17:41:34Z；`e98a47f568b2` | AMD等待计数纳入冗余warp发出的async loads，避免一概wait到0把后续预取也排空。 |
| [triton-lang/triton #13012](https://github.com/triton-lang/triton/pull/13012)；2026-12-01T21:43:57Z；`fff4684b6af9` | warp/CTA/cluster共用SHMEM模型，cluster barrier处理跨allocation lifetime复用；同一lifetime内部排序仍由程序员负责。 |

**实践建议：** 自定义低精度核与编译器团队优先核对生成码和数值回归；合入main不意味着当前安装Triton稳定wheel已含修复。

### cuDNN前端把Hopper批不变前向与paged ragged入口做成显式类别

按numerical note选择执行类别，同时在Blackwell将实测占优的量化反向放到受限默认派发域。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [NVIDIA/cudnn-frontend #3017](https://github.com/NVIDIA/cudnn-frontend/pull/3017)；2026-12-01T23:47:37Z；`f33cdd123588` | BATCH_INVARIANT选择单一SM90前向类别，固定绝对64-key tile和512-key归并chunk，使相同词元跨训练前向/分块预填充/解码保持bits；不是完整后向与任意图的保证。 |
| [NVIDIA/cudnn-frontend #2983](https://github.com/NVIDIA/cudnn-frontend/pull/2983)；2026-12-01T18:48:31Z；`776ca55a7876` | SM90 three-warpgroup支持THD Q/O/Stats+页式K/V，含PackGQA/splitKV，补原serving_prefill无执行计划路径；只改forward。 |
| [NVIDIA/cudnn-frontend #3028](https://github.com/NVIDIA/cudnn-frontend/pull/3028)；2026-12-01T18:28:02Z；`98602f674904` | SM100/103 D64/D128 FP8/MXFP8反向在实测shape域优先于backend，域外仍trail/fallback；placement变化不是新增所有硬件通用内核。 |

**实践建议：** 训推数值一致性团队深入阅读数值note和支持矩阵；nightly自称不受支持，不宜把每日构建标签当长期稳定基线。

### MLX修复量化尾部越界和scatter梯度，服务端少一次隐式同步

小改动可能直接影响训练梯度和交互速度；这里只引用可核前后行为。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [ml-explore/mlx #4993](https://github.com/ml-explore/mlx/pull/4993)；2026-12-01T09:32:55Z；`f2a32fd9e499` | Metal sorted gather_qmm的K%64尾块不再读取权重/scale列外地址，防止0×NaN传播，覆盖affine/MXFP4/MXFP8/NVFP4。 |
| [ml-explore/mlx #4997](https://github.com/ml-explore/mlx/pull/4997)；2026-12-01T07:11:55Z；`2c4038260076` | 块状scatter_add反向按实际update块宽gather，2×2示例旧grad只有左上1值，新grad恢复整块1/2/3/4；前向loss相同不能证明反向正确。 |
| [ml-explore/mlx #5023](https://github.com/ml-explore/mlx/pull/5023)；2026-12-01T04:05:24Z；`4abf3c55eb80` | CUDA GDN chunked prefill以两阶段预取和TF32 MMA，面向SM80+及较长序列；作者表缺明确GPU，且大倍数对通用fallback，不能作同级优化核端到端比较。 |
| [ml-explore/mlx-lm #1950](https://github.com/ml-explore/mlx-lm/pull/1950)；2026-12-01T07:50:16Z；`3c5fda5c25b7` | 无logprobs请求不再每词元.item()等待设备，Response.logprob改optional；M1 Max/Qwen3.6-35B-A3B作者c1记录59→70词元/秒，缺精度和长度，需目标负载复现。 |

**实践建议：** Apple部署与MLX训练分别优先回归尾维/梯度、再考虑去同步；不要用CUDA核结果推断Metal性能。

### ROCm训练与国产GPU新配方：保留弱扩展和算子依赖的界线

新硬件适配需要能定位的配方和依赖；系统性能不能从“支持”直接推导。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [AMD-AGI/Primus #1568](https://github.com/AMD-AGI/Primus/pull/1568)；2026-12-01T12:26:23Z；`07853fb1d90d` | MI455X配方集成DeepSeek-V3 MXFP8、Kimi FlyDSL KDA、MiniMax MSA及Muse融合；依赖Primus-Turbo对应接口，四GPUEP代理配方不是完整大模型多机训练证明。 |
| [AMD-AGI/Primus #1557](https://github.com/AMD-AGI/Primus/pull/1557)；2026-12-01T01:25:11Z；`4d5670781f57` | ZAYA1 8B在MI325X/355X给32/64GPU数据并行BF16/FP8配方，global batch随GPU增长、无梯度/参数gather重叠；作者报告是弱扩展，不是固定全局batch强扩展，两设备统计量/轮次不同。 |
| [MooreThreads/vllm-musa #391](https://github.com/MooreThreads/vllm-musa/pull/391)；2026-12-01T10:24:15Z；`fcd1f6d162c8` | S5000将12项优化rollup到v0.32.0-dev，含FP8 MoE W2、旋转原生路由及通信等；按该rollup配置和端到端验证看组合，不能把各PR峰值相乘。 |
| [Dao-AILab/flash-attention #3199](https://github.com/Dao-AILab/flash-attention/pull/3199)；2026-12-01T16:42:32Z；`a135446e42dc` | CK后端增加gfx1250前/反向和KV attention，更新wrapper与workspace API；PR正文说submodule c9d63a48而实际patch为6ea412f8，采用应固定最终树而非复制描述。 |

**实践建议：** 对应硬件团队考虑按recipe复现；未复现前仅确认为源码和配方交付。

### ROCm库修正大张量寻址和持久预取，并推进AlltoAll与GEMM融合

底层库的寻址/同步约束会在大模型尺寸和多tile时暴露，不能以小tensor单测替代。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/rocm-libraries #16845](https://github.com/ROCm/rocm-libraries/pull/16845)；2026-12-01T22:16:42Z；`733e18003560` | hipTensor CK在plan阶段以64位计算含stride的span，拒绝≥2^31字节等超32位寻址tensor；rocKE后端不套此限制。由静默错误改显式unsupported，并非扩展CK容量。 |
| [ROCm/rocm-libraries #13774](https://github.com/ROCm/rocm-libraries/pull/13774)；2026-12-01T03:57:27Z；`25628d480912` | gfx1250 persistent multicast预取增加cluster handoff，避开StreamK部分尾K越界及LocalSplitU覆盖prefetch bank；需多tile压力验收。 |
| [ROCm/rocm-libraries #16606](https://github.com/ROCm/rocm-libraries/pull/16606)；2026-12-01T10:53:09Z；`4bd8ad577099` | gfx950 A2AGemm让单个subtile软件pipeline跨K段运行，segment边界等ready并切地址，避免每段重做prologue/tail；拒绝不兼容swizzled输入。 |
| [ROCm/rocm-libraries #16608](https://github.com/ROCm/rocm-libraries/pull/16608)；2026-12-01T10:53:10Z；`9a922216ae9b` | A2AGemm将同序peer组排为连续token块，新增A2APeerGroups按shape调上限，改善A的L2共享；未在本轮独立测通信重叠收益。 |

**实践建议：** 大tensor与MoE通信团队深入阅读条件；plan拒绝可能使旧工作流更早报错，应把fallback/错误处理纳入升级。

### Gaudi与Neuron插件：接口正确性、新版硬件边界及contrib支持

后端对上游API的接纳不等于已经执行该语义；同时记录正式版与contrib源码的差别。

| 项目／合入时间（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [vllm-project/vllm-gaudi #2045](https://github.com/vllm-project/vllm-gaudi/pull/2045)；2026-12-01T12:06:32Z；`f27d25a34c92` | HPU真正执行thinking_token_budget，维护持久batch行、prefill/decoded padding与异步采样状态；旧代码接受字段但未限制思考长度。 |
| [vllm-project/vllm-gaudi #2044](https://github.com/vllm-project/vllm-gaudi/pull/2044)；2026-12-01T08:41:40Z；`d044fa216aec` | 把指定token ID logprobs传到采样metadata，解除生成评分、受限beam和请求字段的400拒绝；按真实采样行重映射，不能套用top-k结果。 |
| [vllm-project/vllm-neuron #133](https://github.com/vllm-project/vllm-neuron/pull/133)；2026-12-01T20:55:41Z；`9e66e522d572` | contrib新增Inkling2Mini文本循环MoE在trn2.3xlarge TP8；量化专家加载反量化到BF16、每次循环独立cache visit，短卷积占额外KV且明确禁prefix cache，不能泛化为全部多模态/原生低精度支持。 |

**实践建议：** Gaudi注意v0.33.0正式release仅支持Gaudi3、最后Gaudi2版为v0.30.0；新版依赖Intel软件1.24.3/PyTorch2.14.1并提供opt-in int4 WNA16 MoE。Neuron contrib按声明限制继续验证。[Gaudi正式版本](https://github.com/vllm-project/vllm-gaudi/releases/tag/v0.33.0)

<a id="topic-7"></a>
## 评估与可靠性

### Cooperation Bench：会调用工具，仍未必会与人协作

Scale **12 月 1 日**发布 Cooperation Bench。75 个任务放在同一家模拟物业公司，Agent 继承单个员工权限，需要询问同事、等待回复、通知受影响者，并应对执行中变化的需求；**25 个任务及环境公开，50 个 held-out 任务不公开**。22 个模型系统各跑三次，最高单次通过率 57.3%，三次全过的 **pass³ 为 38.7%**。

**实践与建议：**它让协调、等待和权限边界成为可观测行为，适合补充静态工具任务；公开数据为 CC BY 4.0，环境代码 Apache 2.0。但榜单包含不同模型、原生 Harness 与推理 effort，反映系统组合，不是纯模型归因。模拟同事和模型裁判不等于真实组织效度；接入前应读失败轨迹与惩罚条款，并保留公开/私有划分。

来源：[官方论文入口](https://labs.scale.com/papers/cooperation-bench) · [固定数据卡与环境](https://huggingface.co/datasets/ScaleAI/cooperation-bench/tree/2ce2f008355f4c0ce47a84be4c6845ba265bfdf7)。

### Operations Planning：把文档理解接到可执行经营策略

Reactive Labs **12 月 1 日**新增 Operations Planning：12 个虚构组织场景、171 份 PDF/CSV/DOCX/EML/XLSX 文件，Agent 交付 `policy.py`，在仿真决策点持续被调用。每任务用 12–40 个对 Agent 隐藏的种子情景评分，以当前方案与事后全知方案之间的成本改善比例归一化，违规、崩溃或超时记零。

**实践与建议：**比“读文件答题”多了一层策略的执行与约束验证。抽查机场任务源码确认 grader 在独立低权限进程运行策略并限制时间，隐藏是运行时隔离，测试文件本身在公开仓库可查。Apache 2.0；目前未见模型排行榜或独立技术报告，不能推断 Agent 已能可靠经营真实业务。适合研究文档→约束→策略接口，先审仿真假设和防泄漏设置。

来源：[固定数据卡](https://huggingface.co/datasets/reactive-labs/operations-planning/blob/1225c2919d532de229dd26b5cb449da4b0bb5e63/README.md) · [抽查的评分实现](https://huggingface.co/datasets/reactive-labs/operations-planning/blob/1225c2919d532de229dd26b5cb449da4b0bb5e63/tasks/airport-security-lanes/tests/grade.py)。

### DocGallery：把高分辨率文档的多跳推理拆成可核证据

蚂蚁与中科院等团队的 DocGallery 于 **11 月 30 日建库、12 月 1 日补齐数据卡**。120 页由程序生成的复杂文档，平均 7,655×6,106 像素；932 问题有程序计算的答案、证据框和中间推理步骤，828 问为中文。评测采用严格 JSON schema 与规范答案精确匹配，无须模型裁判；数据 CC BY-NC 4.0，手写样例另受源数据研究用途限制。

18 模型无工具准确率为 40.24%–88.72%，十跳以上最优仍为 81%。**局限与建议：**合成布局范围有限，视觉证据只人工抽查 10%，25,600 输出 token 上限会显著影响长推理模型。固定 HF 卡的工具结果为 93 题子集，当前项目页另列 932 题全量工具结果，两者不可直接混排；项目页未固定版本。适合作为定位视觉证据与多跳依赖的诊断集，应单列工具环境、分块方式和截断率，不当作一般 OCR 排名。

来源：[固定数据卡](https://huggingface.co/datasets/inclusionAI/DocGallery/blob/5d370d365b26e2c7e9ea18df96e528d96acac3c0/README.md) · [项目论文页](https://docgallery.github.io/)。

### Model Risk Bench：风险分类、评测映射和缓解案例应分开核验

NVIDIA 与 Microsoft 等 **12 月 1 日**推出 Model Risk Bench，覆盖网络安全、数据保护、内容、人机互动和偏差的共同分类，把评测与后训练案例映射到风险项。固定仓库 `2e32eced`（12 月 2 日 00:22 UTC）已可读，文件以 CC BY 4.0 发布；企业风险指南在另一仓库维护。

**实践与建议：**价值在风险口径与可追踪的评测映射，不能把几十家参与者名单等同于一个已统一复现的综合基准。可先按业务风险选择对应测试，同时测有害请求拒绝与合法请求可用性。Reflection Iris 昨日已报，今日仅 tag/链接更新，不重复包装为新模型。合作方各项数据/缓解实现仍需逐一查许可证、版本和实测条件。

来源：[官方说明](https://blogs.nvidia.com/blog/open-model-risk-management-framework/) · [固定仓库](https://github.com/NVIDIA/model-risk-bench/blob/2e32eced3f2c3d56cc952493ae9472cb5ba438a8/README.md)。

### 本轮补读的 Agent 任务集：可运行不等于全部可训练

- **UltraTerminal（harness-hub，11 月 30 日打包、12 月 1 日更名）：**2,597 个 Harbor 任务，885 coding、1,000 authorization、712 knowledge-work。仅 502 个 knowledge_work 任务通过九点质量审查；871 个 coding_baseline 仍标 `training_admissible=false / quarantine_only`，210 个 business_automation 只过三项检查。按任务混合许可，须按行读取来源和训练可用标志，不能当成 2,597 个统一合格 RL 样本。11 月 30 日已增加 Harbor 任务目录，12 月 1 日更名；不将此前构建的任务全称为今日新发。[固定卡](https://huggingface.co/datasets/harness-hub/UltraTerminal/blob/1eb1ecfed2a04e17e52a602134890b93cbcfe68a/README.md)
- **UXInteract 0.1（Lego-X，延后核实，12 月 1 日卡更新）：**141 个多轮编码任务，结合用户反馈、逐轮验证和交互质量；公开任务包可查，但多轮评测框架仍标 coming soon。卡的 Pass² 指两次都通过，与 Cooperation Bench 的三次全过不同；单轮可运行任务不能证明整套交互榜单已可复现。许可仅标 other，具体数据来源与条款待核。[固定卡](https://huggingface.co/datasets/Lego-X/UXInteract/blob/608b12ea61b0df2a003c26212d1ae5606d2c4211/README.md)

### MExAS：把检索找到几篇与穷尽所有相关文档区分开

**原文基线：[2611.41869v1](https://arxiv.org/html/2611.41869v1)，提交 2026-11-30T18:48:23Z；12月1日目录。** 核读：§2–4、Limitations；Table 1–2、Fig.3；Appendix B–D。

10种语料、4个领域构成100个query–corpus对，相关文档约占3.7%–8.4%，原语料规模4676–290956文档。三种完整模型+harness系统在相同数据上做穷尽检索，最强Opus5.5平均F1为64.4%；直接给100文档做分类则92.9%–94.0%，说明“能判断”不等于“能找全”。Codex系统recall62.8%/69.6%；一个遍历全文的GPT-6-Luna基线recall80.8%，对Opus81.9%，token量少约1.6倍。

均为离线隔离语料、extra-high思考；Opus子智能体限制为Haiku5.5。全量遍历成本表基于50%语料样本，不能换算成开放网页搜索保证。既有数据标注可能漏真答案，n-gram测“读过”也可能高估实际阅读。作者称数据和轨迹公开，本次未逐行审数据集。

**关注点：** 对自动监测尤其有用：目录枚举、关键词命中与语义核读必须分别记账。

### FrontierCowork：交付可继续使用的工作产物，而非只答对问题

**原文基线：[2611.41685v1](https://arxiv.org/html/2611.41685v1)，提交 2026-11-30T17:26:47Z；12月1日目录。** 核读：§2–3；Table 2；Appendix B、D。

120任务跨办公、沟通、研究、工程、业务、媒体，测试继承现有成果、动态要求与跨文件依赖。隐藏verifier在原生应用重算可检查内容；视觉等不可编程质量交给独立模型。十个完整模型+harness系统各任务只跑一次、各自最高思考档，六领域等权平均；GPT-6.2 Astra+Codex58.2，Opus5.5+Claude Code49.5，不能当纯模型差距。

任务通常20–180分钟，业务类以阶段限制且无总时限；媒体评分由GPT-6.1 Sol high完成。120任务/单次运行不能给出稳定的细小排名差异，工具与harness也是处理的一部分，受控事件系作者构造。GitHub可读但无可识别许可证元数据，本次未审任务打包/隐藏grader或复现。

**关注点：** 适合检查动态需求与可用原生产物的评估，下一步看评分有效性与重跑方差。

<a id="coverage"></a>
## 覆盖、补录、更正与续查

覆盖官方研究/技术报告/模型卡、HF模型与数据集、arXiv及正式发表入口、工业开源默认分支/release/PR、GPU/NPU/TPU硬件软件栈，并做中英文问题检索。**本轮仍为部分语义覆盖**；目录HTTP成功、分页完整、候选筛选、原文机制核读与独立设备验证分别记账。未搜到不能推出厂商没有发布。

**模型与工件：** 核查157个官方站点入口（135 HTTP200，23个短壳候选），205个HF组织的模型/数据410次枚举、415页；74个固定工件仓实际打开小文件。全局主窗创建目录发现4018模型、2683数据集，仅选择性核读，未覆盖全局72小时创建与全部更新。46个稳定版本事件；105项未裁决组织版本及全局候选继续排队，历史1052项引用保留。部分官网403/404/传输失败及4项工件401不能冒充无发布；权重仅核索引、卡和配置，未下载大权重。InfiX和CellGemma报告未完全展开，CUGA等仅报告/接口证据不代替完整实验复现。新增Amazon-FMR、t-tech、InfiX-ai等来源加入后续清单。

**硬件软件协同：** 检查33仓默认分支、38页／1535条提交（主窗636条），默认目录33仓分页完整；release目录33/33达到回溯边界，其余继续分页。113份PR正文与完整changed-file清单，加11份PyTorch PR及13份默认提交；PyTorch PR merged=false，按实际默认提交注明。74个官方入口62个旧入口及3个新增公告HTTP200（合计65），部分为动态壳，非语义完成。MLCommons、沐曦英文入口、Hyperloom、两篇昇腾技术页、SC26入口等失败留待补查；1086条未裁决commit候选保留，未报告的已打开PR另列。二进制CO只核接口/hash，不假装读过kernel源码。全部历史缺口保留，本轮不运行设备实验。

**论文补充：**

10个arXiv分类目录成功取得，共2218个唯一base ID，其中708个replacement目录条目；652个未历史报道、题名相关候选中已选择核读22篇，另从原始目录摘要补入题名未触发关键词的MExAS，共23篇；其余只入队。3篇已打开原文但关键语义仍待核读（Manifold Pretraining Engineering、Platonic Reasoning、循环模型权重改写），没有归为低价值或核读完成。

精确arXiv主窗/72小时API查询本轮403；OpenReview API与所选TMLR PDF仍403，TMLR列表只有月份，forum是空壳。ACL、PMLR、AACL与ICLR官方目录可读，未完成逐卷精确日期/版本核查；NeurIPS 2026 proceedings入口404。旧日期语义、替换稿比较及正式发表缺口继续继承。目录成功、检索无命中、未选择核读都不等于无新论文。

**开源工程补充：**

工程实际尝试39仓：默认分支目录38仓/44页，1452条唯一提交（主窗550）；六核心merged检索10页/589条，完整分页后逐条用metadata核入选合入秒。release当前目录41页，38仓到回溯点。读取105份PR metadata与103页patch，58组97事件；语义仅选择性核查，当前916条候选待核、237条仅标题筛除，旧1008候选及全局缺口保留。sgl-model-gateway目录与release连接器失败；未尝试仓不作无更新判断。THUDM/slime与OpenRLHF当前默认提交和release目录无主窗增量，不包含所有分支/issue。联合帖仅日期，精确窗归属未证实。未运行设备/训练/测试任务，所有测试数字均上游。

**补录与更正。** 论文按固定版本提交日与12月1日目录出现日分别记录，没有秒级首发证据时不强行归主窗；旧稿补读和旧权重新增报告/集成不是当日重发。本轮Docling卡对齐20,502页口径是对昨日冲突的新增澄清。TurboQuant自动PR摘要声称分数位，但最终配置及schema拒绝2.5/3.5，已按实际patch修正；FlashAttention CK子模块同样以最终树而非过时描述为准。Ergo实现、未来模型预告与正式版本分别标状态；PyTorch以默认分支真实commit证明落地，不将closed/merged=false PR伪称常规合并。来源冲突和代码缺口保留，未静默改写旧日报。

**持久化与同步。** 原始响应、来源检查、固定版本事件、独立复核及未审候选保存在本地`.monitor/research-2026-12-02/`。全局完整覆盖水位仍为空；历史缺口全部保留，下轮从2026-12-02 08:56:59上海时间继续并回溯72小时，同时续核未完成队列。`.monitor/state.json`分别记本地保存和远端同步，上传失败单列待补传；同日重跑更新本文件。本次只维护指定`tracker/llm-training-daily`日报和索引，未修改知识库wiki。
