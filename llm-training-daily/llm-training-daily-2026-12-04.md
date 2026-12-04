# LLM 技术动态日报 · 2026-12-04

> 时区 **Asia/Shanghai（UTC+8）**。主扫描窗口 **(2026-12-03 08:58:53, 2026-12-04 08:57:05]**；向前回溯72小时至 **2026-11-30 08:58:53**，继承全部更早未完成区间。实际生成 **2026-12-04T09:25:26+08:00**。已先核本地归档、持久化记录和GitHub `tracker/main@aed2d20f7bf7`，昨日正文与索引远端回读逐字一致，待上传队列为空。**发现续扫位置不等于完整语义覆盖水位。**本轮没有运行训练、设备基准或付费模型API。

LLM为大语言模型，MoE为混合专家，KV为键值缓存，HBM为高带宽显存，SSD为固态存储；SWA/MLA/GQA为滑动窗口/多头潜在/分组查询注意力，GDN/GDP为门控DeltaNet/门控DeltaProduct，SSM为状态空间模型。SFT为监督微调，RL为强化学习，GRPO为组相对策略优化，DPO为直接偏好优化，LoRA为低秩适配，KL为Kullback–Leibler散度，MTP为多词元预测。TP/PP/DP/CP/EP为张量/流水线/数据/上下文/专家并行，PCP/DCP为预填充/解码上下文并行，P/D为预填充/解码拆分，FSDP为全分片数据并行，EPLB为专家并行负载均衡，BI为批不变。TTFT为首词元时延，TPOT/ITL为每输出词元耗时/词元间隔；不同来源计时起点、排队和prefill纳入范围可能不同。GEMM为矩阵乘法，SDPA为缩放点积注意力，RoPE为旋转位置编码，RMSNorm为均方根归一化；TMA为张量内存搬运，SM为GPU流式多处理器，LDS为AMD片上共享存储，RDMA为远程直接内存访问，IPC为进程间通信，JIT/AOT为即时/提前编译，DVFS为动态电压频率调整，PDL为程序依赖启动。W/A后的数字为权重/激活位宽，BF/FP为浮点格式；QAT为量化感知训练，AR为自回归，ECE为期望校准误差。下列设备数据均为作者或项目方报告，独立评测方结果另行注明。

## 本次重要变化

- **M4把架构、存储与后训练共同设计，但当前交付是报告。** MSA2细块选择、两层前瞻与MFlashKV扩展KV容量；28个领域专家再蒸馏的短轨迹/动量对照值得读。8倍数字是attention核TFLOP/s，跨950DT/GB300对照也不是同模型实验。[固定官方报告](https://github.com/MiniMax-AI/MiniMax-M4/tree/8ec83a291b93a335f62850d78fb46895af75c4b7)
- **开放多模态新增可研究工件与明确负结果。** Molmo 3扩展空间定位/分割，MedGemma 2推进工具调用，SOV-Omni接语音任务奖励，VisionPsy2展示剪枝和专项RL；许可、数据可得性、长视频/旧任务退步均须一起看。[Molmo 3](https://allenai.org/blog/molmo3) · [MedGemma 2](https://research.google/blog/introducing-medgemma-2-our-most-capable-open-model-for-health-ai-developers/)
- **后训练框架推进持续采样与恢复。** verl 0.10正式版和主干独立dataloader actor应分清边界；Megatron compact Muon以通信换显存，另补精确续训。CompleteP和ProgramGen分别给超参迁移与长程训练数据的新证据，仍有条件和验证器盲区。[verl持续调度](https://github.com/verl-project/verl/pull/8203) · [Muon布局](https://github.com/NVIDIA/Megatron-LM/pull/8919)
- **投机和缓存的收益取决于完整负载。** Cadence主表只计decode，A100公开实测显示接受率高仍可更慢；Unwrite快速删除预先付了持续读取代价。HF量化草稿的接受长度不等于已测speedup，Nota的4卡部署也有质量回退。[Cadence](https://arxiv.org/html/2612.04294v1) · [Unwrite](https://arxiv.org/pdf/2612.04321v1)
- **工业开源与硬件适配继续独立跟踪。** 补录DeepSeek DeepInfer公开离线引擎；Primus落地HyLo两阶段蒸馏，CUDA Tile/SIMT互操作仍为预览。默认分支、正式发行、预览、专用镜像与未公开数据分别标注。[DeepInfer固定基线](https://github.com/deepseek-ai/DeepInfer/tree/68f0edbe7f273b2465303b014a5b763b0d3643df) · [Primus](https://github.com/AMD-AGI/Primus/pull/1543)
- **优先核正确性和撤回。** Megatron修BF16递归状态回滚，权重同步/对象缓存/异步I/O均需看完成边界；昇腾撤回昨日两项改动。公开评估衍生训练数据、pool后校准偏差和thinking失效均保留，未用平均高分掩盖限制。[状态舍入修复](https://github.com/NVIDIA/Megatron-LM/pull/9401) · [非KV预算撤回](https://github.com/vllm-project/vllm-ascend/pull/24509)

[模型与技术报告](#topic-1) · [预训练与架构](#topic-2) · [后训练](#topic-3) · [推理与部署](#topic-4) · [开源工程](#topic-5) · [硬件软件协同](#topic-6) · [评估与可靠性](#topic-7) · [覆盖与更正](#coverage)

<a id="topic-1"></a>
## 模型与技术报告

### MiniMax M4（12月3日报告）：用稀疏注意力、存储分层与多专家蒸馏扩展可用算力；权重尚未发布

MiniMax公布78页技术报告，本轮固定到官方仓库 **`8ec83a291b93a335f62850d78fb46895af75c4b7`**。M4为原生图文视频混合专家模型（MoE）：**2.74T总参数、每词元66B激活、68层、隐藏宽度7168**，前4层稠密，后续每层384个路由专家取4个，加1个共享专家，专家中间宽度5120。视觉编码器约631M参数，视频先两帧合并、再空间2×2合并。预训练上下文24K，mid-training经192K扩到1M；报告披露自然语料与Agent轨迹的处理、回放与阶段重置优化器，但未给出足以复建全训练的数据数量、配比与总算力账单。

**架构与系统增量（§2、§3、§4.2）：**MiniMax Sparse Attention 2（MSA2）把128个查询头集中到单一共享KV头，key维256、value只用其中192个非旋转维度；每查询选128个16-token块，保留2048-token预算。相对旧MSA的128-token块，选择粒度细8倍；索引key另作4倍压缩，前瞻两层预测真实块选择。MFlashKV把完整历史放本地或远端SSD，HBM保留压缩索引、sink/local块及热点KV；8-bit共享KV格式的16×256字节恰好对应4KiB页，GPU分别提交I/O并验证完成后才让attention消费。**晚到读取仍须等待**，不是删掉冷KV，也不是任何负载都零代价。小批解码另用8卡张量并行、专用indexer卡和每层两段持久核链；AFD把attention和专家池拆开，EP16选择依据是通信约束，Figure 12的归一化曲线明确为分析估算。

**训练与后训练增量：**Muon用于主要二维矩阵，ViT/嵌入/输出头等仍用AdamW；更换ViT优化器有负结果。1M阶段开始以FP4专家、FP8部分线性与attention做量化感知训练，贯穿SFT/RL/推理；训练/推理量化方案对齐不自动证明每种后端逐位一致。后训练并行训练28个领域专家，再用多教师在线策略蒸馏（MOPD）整合：学生生成轨迹，领域教师只给相同上下文中采样动作的log-prob，裁剪差值后用于CISPO目标，不必教师各自rollout或传全词表。§6.3的Muon动量0.95→0.80与分阶段延长轨迹有实际对照：Figure 19三项内部训练对照中，前缀阶段用全长方案约10–15% GPU时补齐约80%以上专家差距，随后在40%预算内接近或略超专家；绝对GPU时横轴未披露，不能还原总训练成本。

**证据与限制：**Figure 6的MSA2相对MSA **4.48倍prefill、8倍decode是attention核有效TFLOP/s**，排除indexer/TopK，且各方法保留各自head配置；不能写成整模型吞吐倍数。950DT每用户100 token/s时1589 token/s/芯片的跨模型比较，NVIDIA对照取自SemiAnalysis InferenceX，模型、引擎、精度/调度未锁成同一实验，不能据此推导950DT本体快于GB300。报告也承认数据覆盖、专有前沿模型能力差距和Agent执行可靠性问题。

**建议深入阅读**§2.1/§3.3的块布局与I/O完成边界、§6.3的蒸馏稳定性和短轨迹代价。先作为模型—系统协同设计研究材料；官方README仍写“weights soon”，博客预计安全评估后数周内开放，本轮仓库只有报告和图片，**没有可核验的公开权重、执行实现或权重许可证**。报告称open-weight不等于当前已交付权重。未独立复训或验证SSD引擎。

来源：[官方发布](https://www.minimax.io/blog/m4) · [固定报告与发布状态](https://github.com/MiniMax-AI/MiniMax-M4/tree/8ec83a291b93a335f62850d78fb46895af75c4b7) · [78页报告](https://github.com/MiniMax-AI/MiniMax-M4/blob/8ec83a291b93a335f62850d78fb46895af75c4b7/docs/MiniMax_M4_Technical_Report.pdf)。

### Molmo 3（Ai2，12月3日）：让视觉语言模型直接输出点、掩码与几何，而非把坐标全写成文字

开放 **4B与8B** 两档，8B接Qwen3-8B与SigLIP2视觉编码器。沿MolmoPoint的注意力pointing头，先选patch/subpatch/4×4位置；新的mask token复用定位表征并经轻量两步细化生成掩码，另接可选深度图。两个训练阶段从图像基础能力推进到视频/多图/具身任务；官方说明第二阶段涉及 **2232万唯一样本**，并新增11类数据集。2D示例补3D占位符但屏蔽对应损失，让2D数据扩大定位覆盖，真实3D数据提供几何监督；不是用生成的占位值训练3D回归。

**证据与边界：**官方单任务对照去掉2D→3D增广时3D指代检测F1从67.7降至48.0；不是最终通用模型之间的比较。固定卡中4B的Depth-Eval为83.6（17数据集，误差小于1.25倍的比例），8B在NYUv2法线11.25°内为67.8，对照Gemini 4 Argon为55.9。RefCOCO分割微调后84.8 cIoU，去除与评估重叠的训练图像后为82.3，两个数字应一起读。空间难题与机器人策略的结果不能概括为通用规划能力提升；卡中长于数分钟视频、特殊镜头和细像素掩码均有局限；长视频均分从Molmo2的64.1降到62.5，未做长上下文阶段，安全评估亦未显示稳健拒绝。

**工件与采用：**完整两阶段训练约4000/4900 B300 GPU时（4B/8B，32–64卡），卡给出自有vLLM实现单H100、32并发图像请求1.5–4.5秒/TTFT 0.35–0.55秒，任务及输出长度不同，不能与单请求延迟直接比。HF发布了模型/processor代码，卡的自有vLLM分支要求vLLM及vLLM-Omni 0.26；主仓Transformers原生实现本轮另已合入，具体发行状态见工程条目。**卡片声明Apache 2.0，同时指出训练数据包含仅学术/非商业研究来源**；官方博客宣告数据开放，但固定卡仍写部分新数据将发布，本轮未逐一确认全部11类下载与许可，不写成全套数据已核齐。建议深入阅读几何数据核验与掩码/定位头；考虑复现时先固定代码和数据许可。

来源：[Ai2说明](https://allenai.org/blog/molmo3) · [8B固定卡](https://huggingface.co/allenai/Molmo3-8B/blob/c142d44cd6a01715a847701b4e6c6c40a5476590/README.md) · [4B工件](https://huggingface.co/allenai/Molmo3-4B/blob/59552be9728184f8ed4a852100119619032ee864/README.md) · [官方实现](https://github.com/allenai/molmo3)。

### MedGemma 2（Google，12月3日正式可用）：医疗工具调用与引用落地，旧影像任务和语音专项仍有退步

基于Gemma 4原架构后训练，发布 **E4B与26B-A4B**：卡中E4B包含逐层嵌入后总参数约8B、有效4.5B，MoE为25.2B总量/3.8B激活，不能把有效参数当完整驻留量。改用Gemma原生视觉编码器，不再给视觉编码器单做医学预训练；E4B另有原生音频输入。增量为FHIR/SQL病历检索、Python计算、引用给定临床材料和结构化提取，均输出文本。公开医疗数据与许可/去标识私有数据共同后训练，精确配方、完整数据及总算力未公开。

**证据：**按卡相同Gemma 4基线，MedAgentBench成功率E4B **53.3对48.7**、26B **86.3对81.3**；MedCalc-Bench Verified为59.1对37.9、72.8对66.2。内部Grounded Clinical QA为94.8/95.6，不能当公开集泛化证明。E4B的MIMIC-CXR 86.3低于MedGemma1.5的89.5，PathMCQA 63.3低于70.0；音频转写虽胜对应Gemma 4，仍落后MedASR。Clinical摘要评测是2000例、三项LLM判分加长度的自有复合分，不等于原比赛指标。

**采用条件：**卡首段宣称128K/256K上下文，但规格表只说**两档均验证到128K**，不能推广更长质量。生成评测使用temperature=1/top-p=.95/top-k=64；单图视觉预算1120，3D切片70，并非同负载。BF16原权重与GGUF/LiteRT等转换版分别验证；采用HAI-DEF条款而非Apache 2.0。建议深入阅读公开卡中的负结果、数据与工具执行harness；考虑复现工具调用/引用评测，不凭这些结果推断临床部署效用。

来源：[Google研究说明](https://research.google/blog/introducing-medgemma-2-our-most-capable-open-model-for-health-ai-developers/) · [26B卡](https://huggingface.co/google/medgemma-2-26B-A4B-it/blob/7b3cfd24a9016d61812993108993b225c840f38e/README.md) · [E4B卡](https://huggingface.co/google/medgemma-2-E4B-it/blob/394ee9f08c07a240872abc64a7b63e0bb8cbc13b/README.md) · [HAI-DEF条款](https://developers.google.com/health-ai-developer-foundations/terms)。

### SOV-Omni-1-Mini（Salesforce，12月3日宣布）：冻结语言基座接音频，再以任务完成奖励训练语音Agent

31.4B总参数，将Whisper large-v3-turbo音频特征经8帧堆叠及SwiGLU projector输入Gemma4-31B，约6.25个音频embedding/秒；BF16、32K上下文，卡给出单80GB H100/H200部署。先冻结Gemma，以10万转写/5万教师蒸馏示例训练约54M音频接口参数，再补拼写和76.6小时口音数据；后续训练Gemma的rank-8 LoRA，使用文本约4万/含语音约7.4万SFT样本、6600个有环境重放验证的偏好对，以及只在完整任务完成后给奖励的GRPO。附有按语音embedding决定是否thinking的路由器，避免所有简单轮次都付推理成本。

**证据与限制：**Audio MultiChallenge为 **59.69±4.13（95%区间）**、Big Bench Audio为97.0，均为公开评测方结果在卡/发布页的转述，本轮未重跑。**固定卡的Sierra τ-Voice pass¹为72.9，发布博客的Artificial Analysis τ-Voice 2.0为44.9，是不同榜单/协议**，不合并为同一得分或升级增量。语音训练只有英文，模型只生成文本或工具调用；TTS、用户轮次结束判断、抢话和重叠语音依赖外部cookbook/harness，当前不是全双工语音模型。Apache 2.0工件在宣布前已可见；按12月3日说明增量收录，不把HF创建日当发布日。建议考虑复现英文客服任务完成与拼写纠错，分别测音频接口、路由误判和完整任务延迟。

来源：[发布全文](https://huggingface.co/blog/salesforce-sovereign-intelligence/sov-omni-1-mini) · [固定模型卡及cookbook](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini/blob/7afe5258479f60e3a1f00d44070fd8ced82f3bb4/README.md)。

### VisionPsy2（Tether AI Research，12月3日）：用蒸馏、并行专家RL和结构剪枝得到850M/490M端侧视觉模型

两档均源自Qwen3.5-0.8B。850M先做top-8 logit蒸馏SFT、8个专项分支权重平均，再多轮专项GRPO和任务向量合并，最后在线偏好优化与能力回放。490M在此之前按视觉token残差方向的“2-Sign Test”逐步 **24→20→18→16层**，只剪MLP中间维、不改attention/GDN头，再删非拉丁纯词片并重建词表；用分段蒸馏恢复。该选择法是作者校准启发式，不是任意输入可无损删层的证明。

统一非thinking VLMEvalKit下，26项归一化均分 **69.30/60.98**，基座59.70、Qwen3.5-2B 69.25；850M与2B仅差0.05且未给重复实验区间，不能据此宣称稳健胜出。Galaxy S26+的Q4_0 llama.cpp、单512×512图、128输出词元条件下，490M/850M峰值RSS **776/1209MiB**，解码120.5/74.9 token/s；“2.9秒答完”是TTFT加128/吞吐的组合估算，不能当任意视觉任务延迟。490M词表剪除大量CJK等词片，英语结果不能说明多语无损。博客说128K上下文、配置保留256K位置上限，长上下文实际质量未核。卡声明Apache 2.0，已提供BF16与GGUF；建议深入阅读剪枝恢复和专项RL合并，端侧部署先核中文覆盖及真实持续负载。

来源：[训练/移动测试全文](https://huggingface.co/blog/qvac/visionpsy2-blog) · [850M固定卡](https://huggingface.co/qvac/VisionPsy2-850M/blob/b7281d837ca9cc9e76c956cdb37ee050ad0fffe8/README.md) · [490M固定工件](https://huggingface.co/qvac/VisionPsy2-490M/tree/5a6e1d464f8cda4cbef532d097f936200f7da27c)。

### Kanana-2音频编码器（Kakao，本轮权重上传）：统一块因果流式与非流式，但没有完整语音生成模型

tiny发布121.6M参数编码器，16kHz音频映射为512维特征，每输出token约80ms；结合声学卷积和Kanana-2语言主干设计，滑窗与全attention混用，块内双向/块间因果，chunk控制80ms至30秒的上下文。另发布mediumplus档。**卡标注12月4日发布，但HF可核权重提交是12月3日05:06 UTC**；按本轮已可见工件收录并保留日期冲突。

tiny卡中英文WER在80ms/1秒/30秒chunk为4.41/3.82/3.49，韩文CER为7.69/7.20/7.01；表未在该卡完整给出数据集、共同解码器和端到端时延，且编码器参数不等于对照完整ASR参数，不能推导优于所有小型ASR。底层Kanana-2-0.9B未公开，此包只抽特征、不生成文本/音频；80ms是上下文块粒度，不是全链路响应时延。使用KananaOpenLicense。建议继续观察完整ALM集成与可复现识别协议；可先研究可变chunk编码接口。

来源：[tiny固定卡](https://huggingface.co/kakaocorp/kanana-2-audio-encoder-tiny/blob/4ff205e17b875ff5606b870e266a9a5e1a292161/README.md) · [mediumplus固定卡](https://huggingface.co/kakaocorp/kanana-2-audio-encoder-mediumplus/blob/7681ea6388bbb33372edbe9b4e44c8730e35e5eb/README.md)。

### PaddleOCR-VL-1.8（百度，12月3日模型/报告披露）：保留0.9B识别器，把几何、读序和长尾数据补齐

报告 **2612.04209v1（12月2日提交，12月3日卡片宣告）**继续“布局→区域识别”两段：PP-DocLayoutV4一次输出四边形及局部/全局两类读序关系，再做页面形变矫正；区域识别器沿1.6初始化。识别数据目录约3874万样本，难例重采样后约4640万；64GPU、BF16、ZeRO-2、最大16K、全参SFT 3epoch。新的训练增量主要是矿掘、去重、标签修复、定向合成与误差诊断，不应把旧1.6的RL配方自动当作本次新实验证据。

正文Table 1中OmniDocBench v1.6为 **97.44对1.6的96.33**，Wild-OmniDocBench为91.18对84.83；基线部分来自旧报告/官方榜，部分本地重测，已分别标注。4.34页/秒条件为**单A100 80GB、vLLM0.33、1651页预渲染图、页级并发160、关闭prefix及多模态预处理缓存**；包含读取/传输/推理/后处理/写结果，但不含PDF渲染、服务启动与预热。GLM-OCR等“并发”是region worker而非page，不能把所有配置视为完全同负载。默认图表/印章保留图片、不走其识别；页面精度也不等于所有字段的转写正确率。

Apache 2.0权重、布局模型及BF16 GGUF已列出；GGUF卡当日新增又撤下了一段基准和llama.cpp构建pin，最终卡明确参考分数属于上游Safetensors，**不能把97.44写成GGUF实测**。建议深入阅读§2/3/5的数据诊断和异步流水线，考虑复现真实拍照页面及完整PDF成本。

来源：[固定报告全文](https://arxiv.org/html/2612.04209v1) · [识别模型](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8/blob/ca6cbfe01cd8f7a226fdc4d0fcfed35f81695e0f/README.md) · [布局模型](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4/blob/d77d29861881a39d6ca2585a586c34d8e0caffb1/README.md) · [GGUF最终卡](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF/blob/160d75aebaf1c56c6bd3b8b195e14d2a2b9b52a2/README.md)。

### Solar Mini 4.5（Upstage，12月3日正式API版本）：旧别名迁移是部署行为变化，训练细节仍不足

官方文档列出`solar-mini-4-5-261203`，34B总量/3B激活、512K上下文、128K最大输出，支持推理/结构化输出/工具调用；`reasoning_effort=minimal`再次可用，旧`solar-mini-4-5-preview`和`solar-mini-4`自动路由新版本。当前公开页没有足够训练配方、架构消融或统一性能对照，不能把“agentic大幅提升”写成已核实结论。建议继续观察技术报告；已有服务应固定版本并核别名迁移后的输出格式和工具行为，而非按旧alias假定模型不变。API与on-prem可用性不代表公开下载权重。

来源：[官方版本与能力页](https://console.upstage.ai/docs/models/solar-mini-4-5) · [官方变更记录](https://console.upstage.ai/docs/resources/changelog)。

<a id="topic-2"></a>
## 预训练与架构

### Recurloop：深度循环与跨token反馈组合，须计入双份推理KV

- **机构/版本/日期**：Wenjun Feng等团队；北大/中关村学院等（论文通讯机构）；arxiv:2612.03907v1；版本提交2026-12-02T14:25:40Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[Recurloop Transformer: Superposition Across Depth and Tokens](https://arxiv.org/html/2612.03907v1)；证据位置：§3–5、Table 1、§5.4、Appendix 8–12。
- **具体增量与证据**：单流反馈会让token身份和历史状态相互干扰；新设计保留纯token流，以门控、RMS重标定和非对称双流混合历史，再用有限多遍训练。113M–1.3B、10B–130B独特token，在同参数/同训练FLOPs对照下改善综合任务；1.3B上Extended46比循环基线高9.76点，验证交叉熵同为1.30。
- **限制与边界**：主表的等FLOPs基线重复有限语料，而Recurloop只过一遍；另有无重复新数据对照，不能混算。主表Recurloop使用双遍Parallel KV，推理KV为2倍；“保留87–93%速度”是相对自身单遍batch1。H100等损失墙钟收益不等于同token每步更快。各规模数据配方不同，不能据此单独归因全部尺度趋势。
- **实践判断**：建议深入阅读并考虑架构对照：同时控制独特数据量、训练FLOPs、推理遍数与KV容量，优先核双流消融。

### 生成式课程：先造概念顺序，收益不能归于简单按难度排序

- **机构/版本/日期**：DatologyAI相关作者团队；Animesh Jha等；arxiv:2612.04319v1；版本提交2026-12-02T18:46:04Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[Generative Curriculum Learning](https://arxiv.org/html/2612.04319v1)；证据位置：§3–5、Table 1–6、§7。
- **具体增量与证据**：把数学年级/编程课程进阶写成rubric，生成各阶段题目，再固定同一批数据比较顺序与随机混合。从零训Qwen3-0.6B/1.7B、1B/10B token；1.7B的10B数学对照六对seed，年级顺序使GSM8K/MATH-500 pass@8平均增3.5/5.1点。普通网页上既有课程排序的收益很不一致。
- **限制与边界**：这是生成数据的先修概念结构加排序，非任何“易到难”都有效；主流程95/5混合而非严格只见当前年级。优势晚期才出现；末尾改为均匀混合后MATH收益缩小。最大1.7B/10B token，固定课程，代码只到0.72B token；不能外推前沿长训。pass@8不是单样本准确率。
- **实践判断**：建议考虑复现：相同数据、初始化和token预算，只改采样顺序；加入统一结尾分布以审计近期数据效应。

### Ancoda tokenizer：token更少不保证更好，保护字素本身未证质量收益

- **机构/版本/日期**：Suryodaya Bikram Shahi团队；arxiv:2612.03368v1；版本提交2026-12-02T08:10:39Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[Fewer Tokens Are Not Enough: A Devanagari Tokenizer with Protected Letter Units, Tested at the Model Level](https://arxiv.org/html/2612.03368v1)；证据位置：§3–5、Table 1/4、Limitations、Appendix E。
- **具体增量与证据**：在普通字节BPE merge表中先固定完整字符/常见天城文字母单元，保持无损往返。五分词器、同59M架构、相同文档流、三seed、各1B token，同时按等token和等字节比较bpb（每字节比特损失）。Ancoda对部分现有分词器略好，但同训练文本的plain BPE等字节无显著优势，等token多语平均反稍差。
- **限制与边界**：收益不能归于字素保护，论文自判主要来自共用训练文本和预分词规则；最低尼泊尔语token/word的分词器模型反更差。只有59M、1K上下文、小语种混合语料，部分tokenizer训练文本与模型训练流共享，FLORES外源优势消失。
- **实践判断**：建议深入阅读评估设计：分词器选型同时按等字节与等token测真实模型，并保留同语料plain BPE控制。

<a id="topic-3"></a>
## 后训练

### Inkling-2-Mini的Codex适配（harness-hub，12月3日）：减少成功任务输出较明确，能力提升区间仍跨零

第三方LoRA用TRL异步GRPO把开放基座适配Codex CLI，Apache 2.0工件并附GGUF。同Codex0.172、high、温度1、131K上下文/每轮32K输出、HF Sandboxes下各三次尝试：SWE-bench Pro hard51实际可比较50题，pass@3 **66→74，差8±12.3百分点**；Terminal-Bench2.1可比较79/89题，差1.3±8.3百分点，均不能宣称统计确定的解题率提升。

效率仅比较两版每次都成功的配对题：SWE13题输出-33%、TB31题-44%；SWE耗时又排除基座掉线3题，只10题，22.7→17.7分钟且95%区间[-30%,-15%]。TB端到端时间因重试混杂，作者不作时间比较。建议考虑复现harness格式/轨迹训练对token预算的影响；严格保留成功子集筛选与未评分失败，不推广到全部请求。

来源：[固定适配卡与评测/训练披露](https://huggingface.co/harness-hub/Inkling-2-Mini-codex-adapted/blob/a82c463b5c7715d35baed9a9d58b155756c84ef5/README.md) · [GGUF工件](https://huggingface.co/harness-hub/Inkling-2-Mini-codex-adapted-GGUF/blob/36204c34462f4f84d2fc55281b2de7dd9ecd0e82/README.md)。

### RL超参迁移：CompleteP扩大共享学习率范围，但非每个阈值均胜

- **机构/版本/日期**：Princeton / University of Waterloo；arxiv:2612.02728v1；版本提交2026-12-01T20:36:22Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[Hyperparameter Transfer For Reinforcement Learning Post-Training](https://arxiv.org/html/2612.02728v1)；证据位置：§2–6、Table 3、Appendix F–G。
- **具体增量与证据**：证明在限定条件下GRPO（组相对策略优化）不引入额外宽度/深度缩放，检验从小模型调参迁移到更宽更深模型。五类可验证奖励任务，Table 3的512/1024/2048宽度共享区间在达到各模型最佳奖励80%时均更宽；90%门槛只在三任务更宽，GSM8K和指令跟随反而稍窄。
- **限制与边界**：需按缩放参数化贯穿预训练、监督微调和RL；不是把现有任意模型的学习率直接复制。主摘要称约1B，但附录另有3072宽度/3.6B且最多两seed；不能把该扩展规模当所有主表覆盖。理论有固定训练时域等假设，KL等超参的迁移未系统建立。
- **实践判断**：建议深入阅读：从零可控模型系列可用小模型搜索；既有大模型家族应先核参数化和训练预算一致性。

### CrossDLM：用AR序列概率监督双向填空，约0.1B仅指转换阶段

- **机构/版本/日期**：Meta / Yale / MIT作者团队；arxiv:2612.03006v1；版本提交2026-12-02T02:27:40Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[Distilling Language Knowledge Across Generative Processes](https://arxiv.org/html/2612.03006v1)；证据位置：§3–5、Table 1–2、§4.5、Appendix B–C。
- **具体增量与证据**：因果前缀蒸馏忽略已见右侧token，并把尚未填的左侧当确定值。CrossDLM用序列评分的一阶后缀近似加少量补全提案边缘化，为四token扩散块提供目标。相同Qwen3.5初始化/61816提示/7728更新，4B的MATH-500从OPDLM 68.2到78.8；8 H100训练90.73对87.15小时，额外4.1%。
- **限制与边界**：0.10B仅计生成的rollout响应，排除AR预训练、提示、padding和额外补全提案；不能当从零模型成本。各自on-policy轨迹不同，不是相同轨迹逐项替换。边缘近似受提案覆盖、权重集中和大幅token替换误差限制；更好边缘分布不保证所有联合依赖或所有下游任务。
- **实践判断**：建议考虑复现：优先对照监督条件是否匹配生成状态，同时报总训练时间和全部教师计算。

### ZOMoE：冻结router仍不够，扰动查询还须回放专家选择

- **机构/版本/日期**：KAUST / TU Berlin；arxiv:2612.03361v1；版本提交2026-12-02T08:05:53Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[Stabilizing Zeroth-Order Fine-Tuning of Mixture-of-Experts via One-Sided Estimation and Expert Replay](https://arxiv.org/html/2612.03361v1)；证据位置：§4–5、Table 1–2、Appendix B.1/B.6。
- **具体增量与证据**：零阶（ZO）微调扰动上游参数也会切换路由。每次更新先无扰动记录专家索引，所有单边扰动复用索引、重算连续权重，下次刷新；同一次记录还提供共享loss基线。OLMoE和Qwen3.5-35B-A3B六分类任务平均比FZOO增3.23/2.80点，匹配H200顺序实现的回放吞吐变化约-1.09%至+0.59%。
- **限制与边界**：单边四方向每更新仍需5次前向；所报token/s把每次查询都计入，唯一输入token/s为其1/5。主结果单seed，少数补充三seed；比较未覆盖FZOO并行CUDA引擎。OLMoE上LoRA/QLoRA平均准确率更高，短输入QLoRA甚至更省显存；作者不主张胜过一阶PEFT墙钟。
- **实践判断**：建议深入阅读：适合受激活显存约束的MoE零阶微调，须与同质量LoRA/QLoRA而非仅全参AdamW比较。

### ProgramGen：把能构建的真实项目变成长程训练环境，并审计验证器盲区

- **机构/版本/日期**：Conghao Xiong等作者团队；arxiv:2612.03336v1；版本提交2026-12-02T07:43:06Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[ProgramGen: Scalable Environment Construction for Long-Horizon Coding Agents](https://arxiv.org/html/2612.03336v1)；证据位置：§3–4、Table 2、§4.1/4.3/4.4.6、Appendix A。
- **具体增量与证据**：先构建项目，再生成规范重建/黑箱逆向任务，仅重做未通过的环节；新容器回放验证。公开描述6122环境、2585条轨迹全参SFT Qwen3.8-27B，NL2Repo平均测试通过率39.3→46.6，ProgramBench48.0→61.0；DeepSWE任务解决率41.6→60.2。
- **限制与边界**：前两项是平均测试通过率，不能写成全任务解决率。所有失败候选计入后，每接受环境需约3.0M/29M合成token；正向/逆向生产接受率仅6.0%/9.2%。逆向验证器对所有突变仅检出31.7%，在75个可追踪Go/Rust逆向任务中、已执行代码的突变才约77.1%，大型项目覆盖尤其低。本轮另核[HF模型卡](https://huggingface.co/Lego-X/ProgramGen-27B/blob/a7917957204e7d41d22e4172de4979195c2cfb43/README.md)与数据卡：今日把2600轨迹更正为2585（正向1290、逆向1295），模型/配置已列出；未下载完整训练数据或复跑代码。
- **实践判断**：建议深入阅读并审数据：先看构建率、验证器突变检测率和参考程序隔离，再决定轨迹是否值得训练。

### PreLat：跨模型传prefill状态，交换消息对照比只看任务增益更关键

- **机构/版本/日期**：Florida State University作者团队；arxiv:2612.02983v1；版本提交2026-12-02T01:44:06Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[PreLat: Prefill States as Latent Messages Between Model Families](https://arxiv.org/html/2612.02983v1)；证据位置：§3–6、Table 2、§4.5、Appendix A/C。
- **具体增量与证据**：Perceiver式编码器从发送者一次问题相关prefill压缩latent槽，接收者专属线性reader映到冻结模型输入。Llama3.2-3B→Gemma3-4B三seed锁定测试，多跳QA宏F1 59.05，基础文本51.80，同信息微调文本54.50/56.54；换成别题latent后只5.35，表明确有样本相关信息。
- **限制与边界**：8.2–9.0倍是RTX PRO6000单请求、开发集、相对最多128token文本的中位时延，非并发吞吐。训练有金答案、教师选择和checkpoint标签监督；新模型组合大多一seed。反事实改写证据时，latent传播改动弱于文本（18.96%对26%），不宜用于必须逐字转发的路径。
- **实践判断**：建议深入阅读：复现先保留消息交换与文本微调控制，重要事实交接保留可审计文本回退。

### StratEdit：小比例静态权重改写缩短思考，稠密模型有困惑度代价

- **机构/版本/日期**：Qihong Lin / Xinyu Xie / Huabing Yan团队；arxiv:2612.04220v1；版本提交2026-12-02T17:39:59Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[StratEdit: Curing Overthinking via 0.3% Weight Edits Without RL](https://arxiv.org/html/2612.04220v1)；证据位置：§3–7、Table 1–3、Appendix D–F。
- **具体增量与证据**：对无答案rollout按难度/长度分层，提取局部Fisher方向，过滤长度耦合并保护子空间，校准KL后写入BF16。MATH-512、每题4样本、16K预算，Qwen3-8B改0.28%权重、平均长度4485→1918，准确率92.6→92.3；35B混合MoE改0.24%，长度7745→3337、83.3→93.3。
- **限制与边界**：35B增益主要修复循环截断和答案自我推翻；已干净求解子集是长度减半而准确率基本持平。T=1主结果不能混同官方T=0.6（其MATH只增3.3点）。稠密8B用粗难度标签且WikiText2困惑度升16.1%；仅一稠密/混合MoE配对，不证明稀疏架构普遍更稳。未直接对照最强长度RL/SFT/DPO。
- **实践判断**：建议继续观察并考虑小规模复现：先核原模型是否已易题饱和、是否存在长链循环，再审非数学退化和总离线计算。

### verl V1改为独立actor按完成session持续补prompt
 [verl-project/verl #8203](https://github.com/verl-project/verl/pull/8203)（2026-12-03T21:44:54+08:00，`main@6cfea91057b6`）。

StreamingDataloader/Async取代trainer内replay buffer：独立Ray actor拥有prompt派发、TransferQueue轮询/淘汰与采样。async按round(watermark_batches×train_batch_size×n)目标维护在途session，每轮用跨group释放slot补free_slots//n个prompt，避免一整group被单个长尾卡住；separate_async另以max_outstanding_batches（默认4）限制已发未消费group，控制生成快于训练时的陈旧与内存。旧num_warmup_batches配置和custom sampler接口须迁移；async的wait策略与max_off_policy_threshold=1组合会被拒绝。 **实践与建议：**建议深入读sample级补充与checkpoint cut。作者给CPU回归、sync/separate-async到step2恢复与64GPU Qwen3.5-35B的80步分数55→64；没有同预算旧调度对照，不能把该曲线归因为调度收益。

### verl重排包边界，删除旧rollout/reward接口
 [verl-project/verl #8978](https://github.com/verl-project/verl/pull/8978)（2026-12-03T12:44:15+08:00，`main@4b10abad366a`）。

将模型patch归各engine、量化归qat、核归kernel、工具归agent-loop，utils按dataset/distributed/logger/misc/profiler/tensor等分组，并用AST检查禁止向上依赖。vllm_rollout等包缩短为vllm/sglang/trtllm；旧HFRollout、NaiveRollout与third_party、部分legacy reward preset删除。作者给746 CPU用例及2–4×B200 Qwen3-0.6B的SFT/GRPO smoke。 **实践与建议：**升级main前迁移外部import和自定义工具/奖励；这是实际破坏性路径调整，不能由小模型smoke覆盖所有生产扩展。

### verl NPU FSDPTurbo修完整CP组与延后权重加载
 [verl-project/verl #8963](https://github.com/verl-project/verl/pull/8963)（2026-12-03T23:25:22+08:00，`main@67507893beb4`）。

序列切分/汇总/输出rank采用包含KV all-gather的完整context-parallel组，按模型forward能力选择packed cu_seqlens；恢复Ascend处理参数后丢失的专家loader。IPC bucket被复用前，将需延后加载的tensor同步复制到独立CPU存储，避免读取已覆盖数据，并移除无效梯度同步override。 **实践与建议：**建议复核DeepSeek-V4 NPU训推权重与CP输出；metadata列CPU契约回归，未披露足够的设备端性能/质量对照，不声称已证明加速。

### TorchTitan Flash-Next打通paged QSA、indexer与PLE缓存
 [pytorch/torchtitan #6443](https://github.com/pytorch/torchtitan/pull/6443)（2026-12-03T22:51:53+08:00，`main@a6f8dd5d11e2`）；[pytorch/torchtitan #6202](https://github.com/pytorch/torchtitan/pull/6202)（2026-12-03T22:51:54+08:00，`qwen38-rl-1-qsa@4f9a94e3ae43`）；[pytorch/torchtitan #6203](https://github.com/pytorch/torchtitan/pull/6203)（2026-12-03T22:51:56+08:00，`qwen38-rl-2-indexer@9d243026d6cb`）；[pytorch/torchtitan #6308](https://github.com/pytorch/torchtitan/pull/6308)（2026-12-03T22:51:58+08:00，`qwen38-rl-3-ple@9e19b2395310`）。

QSA以请求本地page表保留完整四token块及未完成causal尾；indexer先对四个原始key求均值，再norm/RoPE，缓存压缩candidate并在ring保存未完成raw块。PLE保存n-gram token历史和膨胀卷积normed历史，复用同层GDN state slot，重排/复用不串请求；125B示例约180 KiB/slot。接入text-only Flash-Next四卡debug RL。最终#6443已pin Attention Gym0.0.21，替代#6202早期“dev API未随pin交付”的限制；该依赖还让SM100 GDN/KDA默认Warpdrive，数值会变。 **实践与建议：**建议深入读跨chunk状态。PLE拒prefix cache、非none mamba_cache_mode和投机解码，QSA还拒DCP/部分cache dtype/图模式；模型多模态生成与trainer PP未开放。不要把debug集成当真实125B RL训练已复现。

### TorchTitan迁移vLLM0.34 V2，补温度与padding一致性
 [pytorch/torchtitan #5956](https://github.com/pytorch/torchtitan/pull/5956)（2026-12-03T09:29:34+08:00，`main@4cf9b6f3d4b5`）；[pytorch/torchtitan #5972](https://github.com/pytorch/torchtitan/pull/5972)（2026-12-03T09:18:48+08:00，`main@277d9a650010`）；[pytorch/torchtitan #5971](https://github.com/pytorch/torchtitan/pull/5971)（2026-12-03T09:17:05+08:00，`main@643cd867a639`）。

用TorchTitanGPUModelRunner/CudaGraphManager适配已删除V1的vLLM0.34，FULL模式另捕获decode图，GDN/KDA按实际replay的max_query_len构建元数据。批不变模式把V2 sampled/prompt logprob及温度函数的定义点和按名导入点都换成trainer算子；GB300 Kimi-K3三步示例logprob最大差9.5e-7→0。Dist-MoE从ForwardContext.is_padding读取padding，idle dummy全标expert=-1但仍参与collective。 **实践与建议：**建议按非1温度、uneven DP与图模式复现。贪心CI不会执行温度核；默认numerics与非批不变loss golden会变，不能泛称所有路径逐位。

### TorchTitan修V2升级后idle DP重复dummy导致hang
 [pytorch/torchtitan #6511](https://github.com/pytorch/torchtitan/pull/6511)（2026-12-03T17:18:45+08:00，`main@310c0cac6fbf`）。

vLLM0.34 LLMEngine.step已在无forward时补dummy；Titan仍手工先做一次，造成busy rank每步一次DP同步、idle rank两次而挂住。删除外层dummy，交底层统一处理。2×H100、Qwen3-30B-A3B、DP2/EP、async scheduling与CPU KV offload的忙闲对换测试：旧循环600秒未完成，新循环两轮各19步完成16token。 **实践与建议：**该组合建议优先采用并回归KV-only步骤；这份证据是同步次数修复，不能作为一般吞吐倍数。

### TorchTitan视觉encoder改varlen，避免批位置改变特征
 [pytorch/torchtitan #6360](https://github.com/pytorch/torchtitan/pull/6360)（2026-12-04T00:09:27+08:00，`main@f1169b4ede77`）。

Qwen3.5和MoonViT以cu_seqlens让每个segment重新开始attention分块，替代从整个packed序列起点切128patch的Flex块；同一图像不再因前面图片长度不同而改变归约切分。Qwen以每frame为segment，MoonViT仍整item跨视频帧。该变更应用所有模式，非仅批不变。A100十步对照loss差约1e-3量级，明确不与旧Flex逐位相同。 **实践与建议：**多模态RL建议将vision batching纳入训推一致性检查；Kimi-K3本地A100未运行，其B200 golden来自另外CI，不能混称同一验证。

### TorchTitan SGLang生成器可供score centering取top-k
 [pytorch/torchtitan #6379](https://github.com/pytorch/torchtitan/pull/6379)（2026-12-03T12:05:52+08:00，`main@851c76d31526`）。

SGLang训练请求按num_topk_logprobs返回每loss token的top-k值/ID，collector校验流式行对齐；批不变模式按这些ID用trainer函数重算值，去掉controller原先只许vLLM的限制。GB300对11类常规attention、SSM、MoE/DP/EP配置做top-k逐位比对；k=0保留原路径。 **实践与建议：**考虑复现现有score centering算法在第二生成后端的数值契约；这不是新RL目标优越性的证据。#6384虽然合入但净diff为0，本轮不另计DPPO新能力。

### TorchTitan Verifiers环境迁入rollout worker
 [pytorch/torchtitan #6118](https://github.com/pytorch/torchtitan/pull/6118)（2026-12-03T09:15:47+08:00，`main@09ccaa496029`）；[pytorch/torchtitan #6119](https://github.com/pytorch/torchtitan/pull/6119)（2026-12-03T09:16:44+08:00，`main@0681ddab4b04`）。

适配Verifiers0.4.1删除独立env server：每worker自己加载env并用run_slot执行episode，session通过on_trace登记到generation server，未知session返回422。关闭先等group drain（默认30秒），再在统一worker close预算（60秒）内取消未完成episode，清理sandbox；共享run_id避免每worker各自放大sandbox创建限流。 **实践与建议：**建议核session/sandbox退出路径及配置迁移；所有worker仍在controller主机，强杀进程遗留容器不由优雅close保证清除，也未给端到端训练加速结论。

### vLLM sharded RDT转共享load plan和有界bucket
 [vllm-project/vllm #68038](https://github.com/vllm-project/vllm/pull/68038)（2026-12-03T18:52:38+08:00，`main@558eff0c17d9`）。

移除私有bake与后台量化线程，按模型loader产生的load plan将源切片打包入NIXL注册arena，各deployment对应worker共享同一bucket；CUDA IPC event保证gather/读取顺序，finalizer管理Ray释放，必须auto/direct reload，拒layerwise及不可规划配置。GB200 Qwen3-235B-FP8、TP2接收的旧layerwise与多轮候选测量从约7–8秒降到数秒，但多表跨节点/修订，不能当最终head严格单因果倍数。 **实践与建议：**建议深入读arena与故障生命周期：初次plan约18–21秒；arena不计gpu_memory_utilization，默认lookahead可增加trainer峰值；Ray RDT仍alpha、草稿更新/EPLB/online量化拒绝、CPU-offloaded Engram未验证。

### vLLM NCCL M2N共用load plan，init必须完整同步
 [vllm-project/vllm #71384](https://github.com/vllm-project/vllm/pull/71384)（2026-12-03T09:13:42+08:00，`main@88ecd16e1d1a`）。

M2N启动时先协商每个权重的direct/cast-copy/fallback接收方式，再构建通信器，所有路径执行reload prepare、完整性检查与postprocess。trainer_init成功返回前先安装完整初始WeightSource，失败保持incomplete；后续完整重试可恢复，原CUDA图地址稳定。GB200单/双节点及OPT公开测试验证首次init后可生成、三次更新复用原图。 **实践与建议：**适合核查多训多推权重同步协议；最新init-sync修订只复测列出的76+19项及双节点harness，早期更广refit/性能套件没有全重跑。

### vLLM routed-expert回执改共享不可变对象
 [vllm-project/vllm #57968](https://github.com/vllm-project/vllm/pull/57968)（2026-12-03T15:17:41+08:00，`main@d5e91d72bc1b`）。

object_key_prefix按engine开启Mooncake对象交付，按KV span写一次并返回aux_objects列表，cache_salt同时限定KV与对象共享；trainer负责删除scope。默认inline不变。上游约660M位置重建检查无差异/缺key，但早期长压使用aux_namespace，最终改salt后的完整同域证据不能自动等同。group scope保留多样本prompt共享；每sample scope曾把命中82%降25%、tok/s降到0.43倍。 **实践与建议：**建议深入读生命周期与陈旧回执。仅单任务租户；n>1、stop字符串和streaming input拒绝，必须prefix cache；跨engine丢写报告不共享，读者仍可能遇缺对象或mask，不能由长压“0错”推出全局原子交付。

### NeMo RL修SC fused logprob语义并拒非1温度
 [NVIDIA-NeMo/RL #5514](https://github.com/NVIDIA-NeMo/RL/pull/5514)（2026-12-03T17:37:32+08:00，`main@a92ea90ed689`）。

SingleController把use_fused_linear_logprobs传入policy loss，避免将[B,S-1]已收集logprob当词表logits。共同validator还拒sequence packing、训练时top-k/top-p以及temperature!=1：log_softmax(z)[y]/T不等于log_softmax(z/T)[y]，当前融合核没有温度参数。 **实践与建议：**使用融合head的SC及旧GRPO均应核配置；拒绝原错误组合是正确性边界，不是该组合已获支持。

### NeMo RL提供真实rollout、无GPU trainer的SC模拟器
 [NVIDIA-NeMo/RL #4914](https://github.com/NVIDIA-NeMo/RL/pull/4914)（2026-12-03T13:47:06+08:00，`main@fdef76c15a56`）。

rollout_only用NoOpTrainer保留TransferQueue、SC pump、采样和refit暂停生命周期，生成端仍加载真实checkpoint（拒dummy），训练侧不算logprob/advantage/梯度。NoOpWeightSynchronizer按refit_time_s模拟bubble，不做真实权重传输；奖励指标为unfiltered_reward。 **实践与建议：**考虑用于rollout容量与调度对照；不能拿模拟训练延迟当真实训推重叠，亦不能评估学习曲线或权重同步正确性。

### miles native LoRA修并行布局相关初始化与归约
 [radixark/miles #4960](https://github.com/radixark/miles/pull/4960)（2026-12-04T06:27:40+08:00，`main@1946a90f0e18`）；[radixark/miles #4951](https://github.com/radixark/miles/pull/4951)（2026-12-03T17:23:25+08:00，`main@6b37c32541e7`）。

A矩阵按逻辑[r,K]整矩阵和名称/专家索引派生seed抽样，再取本rank分片，消除相同TP块、重复EP专家与按分片算fan的缩放。8×H200、GLM-5.3四层、TP2/EP8例：288个专家A从仅36种变288种。专家adapter同时继承基权重allreduce标记，修EP1/TP>1时漏专家DP归约；五轮测试旧副本差每轮约0.004增长，新路径为0。 **实践与建议：**建议优先检查native expert LoRA；初始分布改变使旧实验成为不同基线。Megatron-Bridge adapter不在初始化修改范围，ETP>1仍拒绝。

### miles async恢复保留权重版本并先保存rollout
 [radixark/miles #5121](https://github.com/radixark/miles/pull/5121)（2026-12-03T17:55:59+08:00，`main@2cc614f45d06`）；[radixark/miles #5031](https://github.com/radixark/miles/pull/5031)（2026-12-03T17:50:50+08:00，`main@4cb3532296cd`）。

torch_native把成功publish计数随checkpoint原子写入伴随文件，FSDP/Titan恢复从同一rollout cut读回，避免旧样本version≈10而新trainer从1重计导致负staleness。train_async另先原子保存rollout，再保存可能更新latest tracker的模型，防tracker指向不存在的rollout/N；中断留下多余rollout可由旧tracker忽略。 **实践与建议：**建议做断点与陈旧门限回归；旧checkpoint缺version文件仍警告后从0计数，未修复其历史版本信息。

### miles disk-delta按canonical字节布局验证
 [radixark/miles #5091](https://github.com/radixark/miles/pull/5091)（2026-12-03T17:58:15+08:00，`main@5b0ffc8c56f2`）。

差量发布前核name/shape/确切dtype/字节数，标量先展平再看字节；缺tensor、重复tensor在排空可能含collective的iterator后所有rank报错，避免一rank提前退出挂住。Titan iterator去重model自带vision/audio tower，保证未改header的字节补丁仍对应canonical文件。 **实践与建议：**采用disk-delta前检查错误传播与baseline一致性；本项不负责dtype转换/量化，新增每次update一次Gloo状态归约，Titan GPU E2E仍待重跑。

### TRL补Llama3.1首发模板mask，并公开merged LoRA舍入边界
 [huggingface/trl #8708](https://github.com/huggingface/trl/pull/8708)（2026-12-03T17:33:36+08:00，`main@3b33c97d271f`）；[huggingface/trl #8632](https://github.com/huggingface/trl/pull/8632)（2026-12-03T21:27:53+08:00，`main@7059eff8bf2c`）。

assistant_only_loss识别Llama3.1首发周模板：强制追加的generation prompt留在generation block外，只训练assistant回复和eot。另一个文档增量明确AsyncGRPO merged sync将合并权重舍入BF16，可能吞掉细小LoRA更新，rollout策略与单独部署adapter不完全相同；没有改变运行时算法。 **实践与建议：**旧模板重上传训练可核assistant mask；目标是最终adapter部署时优先考虑adapter sync，并按实际取样策略解释importance ratio。不要把文档澄清写成新修复或完全消除失配。

<a id="topic-4"></a>
## 推理与部署

### Nota AI压缩Ergo（12月3日）：4张B200可运行的代价包括精度下降与专用补丁

第三方发布NVFP4、原MXFP4剪15%路由专家、NVFP4再剪15%三种工件。非均匀剪枝从16128降到13712个专家，各层200–256个；MXFP4剪枝文件约 **583→503GiB**，NVFP4剪枝约529GiB。需要Amazon专用vLLM镜像`7fd7b0f93`再打补丁，主线/正式版不能据此视为支持；NVFP4还有B200、FlashInfer0.7.4/CUDA13/cuDNN9.24的MoE tactics依赖。

**实测边界：**按卡的8项任务、温度1/top-p .99/最多65536输出含推理，原8×B200 DP2×TP4平均88.18；NVFP4 8卡87.16，MXFP4剪枝4卡85.64，NVFP4剪枝4卡87.17。MXFP4剪枝AIME100→90、LiveCodeBench84.07→78.57，平均分掩盖较大任务损失。该版吞吐只在 **16K输入/1K输出、每4卡并发8/16/32、1M配置+DSpark**给出每GPU+1.4%/+5.3%/+8%；不是同卡数全机吞吐翻倍，也没有用1M实际输入做该项测量。“NVFP4 2.7倍1M请求容量”缺同口径容量表，本轮仅保留为作者声称，不作采用依据。

三版继承Amazon Ergo自定义开放权重条款，**非Amazon官方工件**；补丁/量化/剪枝效应不能仅凭不同部署的平均分拆成因果。建议考虑复现容量受限场景，先接受任务级精度回归，再对同卡数/同并发/实际长prompt比较。

来源：[NVFP4卡](https://huggingface.co/nota-ai/Amazon-Ergo-NVFP4/blob/751b5ac970dd96f0b48f44a1e234eb1e163d3756/README.md) · [MXFP4剪枝卡](https://huggingface.co/nota-ai/Amazon-Ergo-Global-Pruned-15/blob/2b11bc7c372e48af4e5153e7f7329e5a8cc1505c/README.md) · [NVFP4剪枝卡](https://huggingface.co/nota-ai/Amazon-Ergo-NVFP4-Global-Pruned-15/blob/338586d67916aed17c6f130bbd23ecbcbd7db451/README.md)。

### RedHat GLM-5.3 DFlash2 FP8草稿（12月3日卡片/工件）：文件减半有转换审计，尚无匹配基线证明端到端加速

五层、每步8候选的DFlash2草稿以data-free FP8_BLOCK量化，46投影矩阵转E4M3/128×128块，候选选择码本、norm等保留BF16；权重文件 **4.076→2.119GB（-48%）**，数值审计核转换与35个保留tensor逐位相同。该审计是转换完整性，不是接受率或答案质量证明。

8×H200，verifier TP8/草稿TP1，原生FP8验证器、BF16计算/KV，eager、并发8、关闭prefix/adaptive，温度1/top-p .95/thinking。SPEED-Bench 11类pooled接受长度3.0816、接受率26.02%；输出cap为部分任务32K、HumanEval/MBPP4K，不能无条件横比。卡明确**没有匹配BF16草稿对照、任务准确率或speedup sweep**；不能因接受长度或文件变小宣称服务提速。固定服务源码`7b7af30196ad`，卡仍留权限/预览提示，非所有vLLM版本可用。建议继续观察，适合作量化审计与测量披露示例。

来源：[固定卡、配方与审计](https://huggingface.co/RedHatAI/GLM-5.3-speculator.dflash2-preview-FP8-BLOCK/blob/686c9a54f2572ba00434416b5384655aff2f0ab1/README.md)。

### DLA：保留跨循环KV均值、仅压差分，训练一致性仍有成本

- **机构/版本/日期**：Huawei / Peking University等；arxiv:2612.02990v1；版本提交2026-12-02T01:57:49Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[DLA: Decomposed Latent Attention for Looped Language Models](https://arxiv.org/html/2612.02990v1)；证据位置：§2–5、Table 1–3。
- **具体增量与证据**：循环模型每轮存独立KV会侵蚀权重共享收益；DLA直接保存全维跨轮均值，把差异编码为低秩contrast。滑窗版保留近期原始KV，在训练块不超窗口时保持相同前缀的token解码依赖。两模型×三任务，平均驻留内存较LLA低23.5%，滑窗较HLA低15.2%。
- **限制与边界**：不是都更准：12个配对只7个得分更高；压缩额外参数会让某些短任务总内存反超FullKV。八步交错训练比双遍预填充贵4.78–12.08倍，QASPER反而双遍更好。QASPER限4K；8张加速卡未明型号，单seed，未建立生产吞吐收益。
- **实践判断**：建议深入阅读：以总驻留/峰值和训练成本评缓存结构，别仅算KV压缩率。

### FreeLong：长上下文草稿失配，关键是证据距离而非仅总长度

- **机构/版本/日期**：TU Darmstadt / NYCU等作者团队；arxiv:2612.03576v1；版本提交2026-12-02T10:35:12Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[Far, Not Just Long: What Limits Long-Context Speculative Decoding](https://arxiv.org/html/2612.03576v1)；证据位置：§3–5、Table 1–3、Appendix E/I/J。
- **具体增量与证据**：受控移动证据位置发现草稿超过有效注意范围后接受率明显下降。FreeLong不重训，利用目标模型检索头选句，把所需历史和近期token放入2K工作集。10个已发布草稿，32K/128K；单H100 SGLang、主要batch1，decode相对原草稿快1.2–2.3倍，选择工作集开销0.15–0.37ms/步。
- **限制与边界**：计时排除prefill，不是整请求加速；并发仅成组至8且prompt顺序处理。接受率最大提升出现在针检索，任务分布会改变收益。大多greedy，随机采样只在RULER核；“无损”依赖目标验证/拒绝采样，不能由草稿窗口本身保证。
- **实践判断**：建议考虑复现：按所需证据距离、输入长度分别分桶，先看草稿接受与目标检索头代价。

### LinearSpec：直接读目标混合模型记忆，解码收益不能套到长文整请求

- **机构/版本/日期**：LinearSpec作者团队；arxiv:2612.02985v1；版本提交2026-12-02T01:48:45Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[LinearSpec: Drafting from the Target's Memory for Long-Context Speculative Decoding in Hybrid Vision-Language Models](https://arxiv.org/html/2612.02985v1)；证据位置：§4–7、Table 2–5、Appendix C/D/E。
- **具体增量与证据**：训练草稿继承目标高层，原位读取Gated DeltaNet状态与目标attention KV，不另建草稿KV池。Qwen3.5-2B/4B/9B、A100/SGLang；4B无合成检索的长文本比同配方DFlash decode快9.0%，128K时15.7%；长Agent提示快20%。缓存池可容纳token增72%，满载文本吞吐只增7.7–14.6%。
- **限制与边界**：每草稿1.2M提示主训仅一seed，专用融合核、head近似与baseline实现需核。短文本DSpark更快；主要batch1，128K多模态整请求仅缩短2.0%，因为prefill主导。BF16近似平局可令各验证输出不同，作者各跑自身输出计时；“分布保持”不能写成跨引擎逐token一致。代码/权重为承诺释放。
- **实践判断**：建议深入阅读：适合已有高层全注意力的混合目标；分开核decode、首token和并发容量收益。

### Cadence：为共享批次投机代价记账，吞吐与慢请求可同时改善

- **机构/版本/日期**：Stanford / NVIDIA；arxiv:2612.04294v1；版本提交2026-12-02T18:31:39Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[Cadence: Regulating the Speculation Externality in LLM Serving](https://arxiv.org/html/2612.04294v1)；证据位置：§2–4、§6、Appendix A/B/C/D/F。
- **具体增量与证据**：同一批中某请求多草稿会让所有请求等更长步；控制器逐步选深度和验证token分配，并用相对AR步的延迟账本约束。Qwen3-32B BF16、单H200、SGLang、greedy、最大112并发、平均700输入/100.6输出；高负载trace较默认SD吞吐1.26倍，退化请求31.4%→0.53%。主吞吐与TPOT只计decode步骤，排除prefill；TPOT主口径从admission起、不含排队，不能当整请求或到达后完成时延。
- **限制与边界**：默认25%延迟cap在主trace没有实际绑定，收益主要来自逐步深度选择，不能全归因cap。参考AR步仍带draft catch-up，故25%cap相对关闭drafter纯AR可允许约43%变慢。保证还依赖profile误差，host stall在0.18%步破坏条件；未验证长上下文/专家并行，输出长度人为独立于接受率。
- **实践判断**：建议优先阅读并考虑调度复现：平均吞吐之外报告逐请求配对退化、纯AR基线和尾延迟。

### AutoCache：同时压KV与递归状态，291倍依赖RULER数据结构

- **机构/版本/日期**：Cornell / Meta / NYCU等；arxiv:2612.03651v1；版本提交2026-12-02T11:32:12Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[AutoCache: Agentic Search for LLM Prefix Cache Compression](https://arxiv.org/html/2612.03651v1)；证据位置：§3–4、Fig.4–6、Appendix A–C。
- **具体增量与证据**：让Agent搜索压缩/恢复程序，组合低秩、预测、量化、熵码及异常token保护，并设至少10GB/s恢复门槛。四混合模型、32K，约保留95%原任务准确率；Qwen3.5-9B RULER的attention KV达291.1倍，联合递归状态后全缓存222.6倍；KVTC对照KV为16倍。
- **限制与边界**：这是可恢复prefix存储，不等于活跃解码KV同倍率省显存或吞吐。RULER重复haystack及突出的needle被程序利用，MRCR所有方法可压性更低；RULER中某些递归状态对准确率影响也小。四H100参与搜索评估，20轮；10轮消融约20小时，需计搜索成本。未给生产在线全链路收益。
- **实践判断**：建议深入阅读并继续观察：把检索合成分布、真实对话和恢复带宽一起验收，不能直接采用291倍容量预估。

### 局部仿射KV量化：会抵消的固定偏置，也会变成时变舍入误差

- **机构/版本/日期**：Shrey Shah / Rohith Kukkala团队；arxiv:2612.03029v1；版本提交2026-12-02T02:46:57Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[Local Affine Quantization for KV Caches: From Shared Ranges to Prediction Error](https://arxiv.org/html/2612.03029v1)；证据位置：§3–7、§9、Appendix G/H/K。
- **具体增量与证据**：全精度softmax中固定key偏置可抵消，但共享量化范围会把它变成随位置变化的舍入误差；对有bias的Qwen2.5/StableLM减去已知投影偏置、量化后重建，修复严重4bit失真。固定完整量化grid再替换部分输出，区分偏移通道与邻居的作用；低重建误差/低注意KL未必降低预测loss。
- **限制与边界**：不是通用等成本KIVI等方法复现；偏置归因仅限无中间非线性key归一化的架构，Qwen3不属此情形。修正缓存打包版需先重建，decode比FP16慢2.70–9.21倍；另一未修正融合核0.94倍FP16峰值吞吐，不能把它当修正算法的性能。
- **实践判断**：建议深入阅读：量化质量诊断先检查key范围与位置偏置，部署仍需真正融合后的整步基准。

### MAB-Sparse：按模态和head重排，2:4稀疏收益只覆盖prefill

- **机构/版本/日期**：Fudan / SII / Shanghai AI Lab / CUHK等；arxiv:2612.03406v1；版本提交2026-12-02T08:37:27Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[MAB-Sparse: Accelerating MLLM Prefill via Modality-Aware Balanced N:M Activation Sparsity](https://arxiv.org/html/2612.03406v1)；证据位置：Experiments/Main Results/Inference Speedup、Table 2–4、Appendix C。
- **具体增量与证据**：文本/图像的重要激活通道不同，直接局部TopN会竞争预算；用模态统计和权重敏感性重排、跨head分组，再融合选择与打包。四VLM、九基准、2048校准样本；Qwen3-VL-32B保留95.02–97.04%稠密平均分。单4090、8B BF16、batch16，GQA/POPE decoder-prefill快1.61/1.62倍，TTFT为1.39/1.38倍。
- **限制与边界**：质量在H200测、主要速度在4090测，勿混成同硬件端到端证据。只有prefill稀疏，decode仍稠密；加速路径是CUTLASS BF16 2:4，4:8/8:16质量实验不代表也有同速核。保留率是相对平均任务分，不是准确率无损。
- **实践判断**：建议考虑复现：优先视觉长输入和足够批量，分别计视觉编码、打包与decoder，而非把1.62倍套到整请求。

### CPU KV按写承诺：省内存可减少等待，也可能让流式token慢十倍

- **机构/版本/日期**：IIT Sri Lanka作者团队；llama.cpp基线c060ca97；arxiv:2612.02487v1；版本提交2026-11-27T10:42:06Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。 **补录**。
- **一手来源**：[Write, Return, Reserve: KV Memory for Multi-User CPU LLM Servers under a Memory Budget](https://arxiv.org/html/2612.02487v1)；证据位置：§3–6、§8、Table 1–3/16、Appendix C/D。
- **具体增量与证据**：启动清零和清理令未用KV也变物理承诺；改为首次写入承诺、请求结束归还OS，再由proxy按最大KV预算准入。Qwen2.5-1.5B、16K/slot、同请求且关prompt cache，stock匿名内存峰值为修改版12.3倍；三session吞吐比0.996，95%区间0.915–1.077。
- **限制与边界**：内存口径排除已在page cache的共享文件权重，不是整机总RAM缩至1/12。低于CPU饱和时吞吐1.17–1.26倍，15核饱和时无收益；更多并发减少排队但每输出token可慢10–12倍。仅completion端点，严格overcommit仍拒分配，64用户额外250–290MiB未解释。原始v1提交11-27，本轮按补录。
- **实践判断**：建议考虑复现：按实际CPU饱和点、首token及流式间隔选择准入，并与按内存调好的stock统一KV对照。

### MiniMesh：M4小集群需同时处理拓扑与DVFS，源码仍待发布

- **机构/版本/日期**：Basis Bilingual School Shenzhen作者团队；arxiv:2612.03838v1；版本提交2026-12-02T13:42:19Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[MiniMesh: Breaking Interconnect, DVFS, and Routing Walls for Distributed LLM Inference on Commodity Apple Silicon Clusters](https://arxiv.org/html/2612.03838v1)；证据位置：§2–5、Table 3–5、§4.1/4.4/5.2。
- **具体增量与证据**：7×16GiB M4通过TB4/GigE双平面、单跳TP/PP、混合模型投机回滚及请求内GPU keep-warm减空泡降频。固定509输入/64输出热请求，27B q8对stock MLX TB4从3.548到9.352 token/s（2.64倍）；另有40公开prompt/128输出分布与2K–16K prefill对照。
- **限制与边界**：不能把40题某类4.43倍与固定64token的2.64倍混算。跨拓扑21/40 prompt逐字相同，BF16归约会改平局，数学128预算9/10被截断，未证完整能力等价。keep-warm能耗仅GPU，持续多用户批处理未做；stock需一条用户态relay。论文承诺录用/出版后释放代码，当前不能当现成开源引擎。
- **实践判断**：建议继续观察：通信与降频实录有参考价值，采用前等待源码并按整机能耗、真实输出长度复核。

### Unwrite：线性记忆删除把重放移到读取期，每条可删记录都要付费

- **机构/版本/日期**：NYU / Georgia Tech；arxiv:2612.04321v1；版本提交2026-12-02T18:47:33Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[Unwrite: Deleting Records from Linear Attention Memory without Replay](https://arxiv.org/pdf/2612.04321v1)；证据位置：PDF p4–10、p14–17、Table 5–7/24/28/29。
- **具体增量与证据**：为每条可能删除的记录同时推进一条跳过它的反事实状态，将相对主状态的差分低秩保存；删除时一次加回，捕获后文被原记录影响的写入。纯递归GLA/GDN的首个删除在不截秩时等于重放；GDN1.3B、单H200 FP32，1K–16K后文，删除约1.4ms，最长比checkpoint replay快739倍。
- **限制与边界**：不是免费反向撤销：每跟踪记录加一条前向batch行；分块/截秩使k=256时单记录整个读取约为同文本重放4倍，读时状态还需dense workspace。混合Qwen3.5保留被污染的后续attention缓存，针任务仍残留约28–31%影响；若独立跟踪多条，第二次起即有交互误差，即使全秩也不精确。
- **实践判断**：建议深入阅读并继续观察：只在删记录响应时延比持续读取成本更重要时考虑；同时报告读取/存储/删除三项成本，区分纯递归和混合模型。

### Megatron BF16 recurrent按token舍入，修投机快照/回滚
 [NVIDIA/Megatron-LM #9401](https://github.com/NVIDIA/Megatron-LM/pull/9401)（2026-12-03T20:26:51+08:00，`main@0d26a0fdd8e8`）。

Mamba2/GDP多token核原在FP32 accumulator连续递推，只在写snapshot时舍入；单token串行路径每token从BF16 cache读回，导致同prefix状态不同。现在每个token边界把accumulator回转cache dtype（最后token沿用最终store），使快照、rollback后续输出对齐串行。固定投影输入、四token draft、预定accept表的1024token算子回放456/456决策点相同。 **实践与建议：**建议优先复核SSM投机状态。GB200、BF16、500次图回放×7配对trial中Mamba2 batch32稳定约+4.3%核时间；未测真实模型accept率/质量或端到端投机收益，不能据合成状态对齐宣称它们改善。

### vLLM hierarchical draft head融合选词表打分
 [vllm-project/vllm #67300](https://github.com/vllm-project/vllm/pull/67300)（2026-12-04T07:42:02+08:00，`main@3c944dca58f9`）。

共享HierarchicalLMHead把选中词表row的gather和scoring融合compile，避免embedding中间量；Gemma4 MTP与NemotronH可复用。GB200、BF16、TP1、七draft、880对话，Gemma4 E4B+C2048/K32在c32输出tok/s10653→11386（+6.88%）；Nemotron3.5-Lightning+C4096/K32在c1约+10.26%，accept长度3.8997→3.8502。 **实践与建议：**考虑复现不同并发的收益与accept损失；单次结果、部分测量早于API整理，AL接近不等于逐位生成。NemotronH当前要求TP1、未量化共享权重及训练好的router。

### vLLM exact top-k/top-p核合入，保留硬件退化条件
 [vllm-project/vllm #66792](https://github.com/vllm-project/vllm/pull/66792)（2026-12-03T17:04:11+08:00，`main@9792639fe1c5`）。

替换原Triton过滤核，用稳定token-ID tie规则与精确k选择；FP32 top-p质量仍受cut处累加舍入限制。112微基准、8–2048行、131K/248K词表、DRAM输入、20次计时，H100/B200/B300等平均核时间降65%–70%，MI355X降43%；不是整个服务3倍。ROCm较粗直方图在18/112 case反而≥10%变慢，SM120有5个大batch case变慢。 **实践与建议：**建议按真实logit/grammar/top-k/p复现；p≈1尾部集合可因FP32质量差几token，XPU等退回PyTorch且可能慢于旧Triton，冷编译与跨stream共享barrier计数亦有边界。

### vLLM Nemotron Shortcut约束workspace并开放BF16 SDSA DCP
 [vllm-project/vllm #71276](https://github.com/vllm-project/vllm/pull/71276)（2026-12-04T03:20:54+08:00，`main@800c5749fe49`）。

indexer threshold采样改panel、dense decode打分按2 GiB budget分chunk，避免按max-seqs×draft×max-len预分配耗尽KV空间。可选DCP按position分片共享K/V和indexer key，取全局top-k后合并，prefill仍gather上下文。DCP启动拒FP8/NVFP4 KV；chunk间边界tie选择及BF16合并顺序可能变。 **实践与建议：**建议复现长上下文容量。作者称单节点同TP+MTP下会话14→28、每GPU输出+42%、cold prefill约慢8%，但摘要未给GPU型号/完整负载长度，不能跨方案直接比较；实际greedy token也非全相同。

### vLLM Gemma4 fast-prefill末个KV层只算logit行
 [vllm-project/vllm #69422](https://github.com/vllm-project/vllm/pull/69422)（2026-12-03T23:18:55+08:00，`main@62326139b442`）。

--kv-sharing-fast-prefill下末个产KV层仍为全部prompt写K/V，但attention、output projection和MLP只对需要logits的行运行。Gemma4-E2B-it BF16、单RTX PRO6000 Blackwell96GB、固定forward回放的4K/16K prompt约1.10×/1.22×，decode不变；批不变路径对旧main逐位，默认BF16仅舍入相近。 **实践与建议：**考虑复现prefill主导负载；LoRA、PP、量化KV以及attention forward写KV的backend不拆层，这不是完整HTTP服务吞吐数据。

### vLLM可显式选CAKE，但新Super路由需更新FlashInfer
 [vllm-project/vllm #71023](https://github.com/vllm-project/vllm/pull/71023)（2026-12-03T16:28:07+08:00，`main@e87f2af7a562`）。

--attention-backend CAKE复用FlashInfer backend、将paged prefill/decode的backend设cake，默认不变。Nemotron3.5-Super NVFP4 KV路由要求比pin0.7.6新的f61dce8。GB200 TP1、1M上下文、AgentX多轮的单次对照在16–32会话显示每GPU输出约1.01–1.07倍，但吞吐实验使用dummy权重与合成MTP接受；真实权重质量测试另算，配对置信区间均跨0。 **实践与建议：**继续观察依赖正式交付并考虑复现。早期实验使用更大workspace，最终默认约650K以上prefill可能回trtllm-gen；64会话优势受基线接近过载排队影响，不当kernel速度结论。

### vLLM NIXL push开放SSM×PP及等尺寸DCP
 [vllm-project/vllm #69369](https://github.com/vllm-project/vllm/pull/69369)（2026-12-03T23:19:30+08:00，`main@f78f6b8ce773`）。

仅push放宽原启动限制：SSM hybrid的每个prefill PP stage必须同时有attention，P/D使用相同DCP size即可rank对rank配对；SSM-only stage及DCP不等仍拒绝，pull保持原状。上游GB200长上下文recall与GSM8K覆盖Qwen3.5、Kimi-K3.1和DeepSeek-V2-Lite。 **实践与建议：**考虑按真实拓扑核传输正确性；GPU对照在较旧11月base加该patch，非最终head。DeepSeek-V2-Lite单次GSM8K比同DCP无PD低0.8点，CSA-linear未跑，没有宣称传输加速。

### vLLM Mooncake Mamba checkpoint backoff最终默认关闭
 [vllm-project/vllm #70941](https://github.com/vllm-project/vllm/pull/70941)（2026-12-03T15:01:46+08:00，`main@92677eb29947`）；[vllm-project/vllm #71513](https://github.com/vllm-project/vllm/pull/71513)（2026-12-03T16:19:05+08:00，`main@07224f2fcd46`）。

先把NIXL的checkpoint cut移到Mooncake：P在可缓存recurrent state边界C停止、D重算[C,N)，使后续直接到D的turn能命中prefix；同日后续PR加mamba_checkpoint_backoff，默认false。严格每turn经过P的PD可沿N-1切分维持D纯decode；只有显式true才取checkpoint边界。 **实践与建议：**按是否存在D-local follow-up选择配置；不能将先合入的默认行为当最终状态，也不能忽略prefill-in-decode增加的时延与step异质性。

### vLLM Mooncake修spec draft误计入已存token
 [vllm-project/vllm #68262](https://github.com/vllm-project/vllm/pull/68262)（2026-12-04T06:57:37+08:00，`main@d2e7151d46c7`）。

新RequestTracker把num_computed+num_scheduled截到真实token数，避免将首decode步骤的draft slot当已计算token。新版本旧clamp虽盖住assert，后续BlockStored事件仍可能带错位ID；v0.33系列未带clamp时则会在hash块边缘触发save线程assert。CPU回归围绕16token hash块、3draft和44–48token prompt检查两次save。 **实践与建议：**启用save_decode_cache、KV events与MTP/EAGLE的部署优先检查；这是cache身份正确性，非仅日志消噪。

### vLLM decoder本地命中时及时释放prefiller读pin
 [vllm-project/vllm #70052](https://github.com/vllm-project/vllm/pull/70052)（2026-12-03T17:19:18+08:00，`main@b3b07b1466ed`）。

D在GPU/CPU本地命中时从未真正fetch，旧路径让已park的P store保持read pin直到60秒timeout；现在request结束发送现有terminal fetch释放它们。GB10、SmolLM2-135M FP16、4097入/16出、64token块的HTTP 1P1D探针保持894/894输出token相同，使12个park job/pin清零并释放可淘汰容量。 **实践与建议：**考虑复现多轮cache竞争；少量配对竞争请求完成时延改善，完整segment区间重叠，不能称一般吞吐提高。

### vLLM block-outer卸载把连续范围合成一次copy
 [vllm-project/vllm #70775](https://github.com/vllm-project/vllm/pull/70775)（2026-12-03T17:11:21+08:00，`main@6fd5354d2ec7`）。

UMBP注册layout时只合并同一注册storage、相同block stride且GPU地址与对象offset均相邻的layer范围；跨独立注册allocation即使地址挨着也不可并。MI355X、真实MORI standalone、8块×125层×16KiB、15.625MiB batch，固定BLHNC下put+flush/get中位从约582/547μs到440/406μs（另一次新server配对同向）。 **实践与建议：**考虑复现copy粒度；数据是固定layout传输微基准，不能归因给布局本身或当完整模型服务倍数。

### vLLM单GPU runai-streamer0.18直送GPU
 [vllm-project/vllm #71321](https://github.com/vllm-project/vllm/pull/71321)（2026-12-04T01:02:03+08:00，`main@3c38d2b8a645`）。

单卡且非distributed streaming时不再先把每权重读到pageable host再逐tensor拷GPU，而给streamer GPU目标。B200节点本地NVMe约90GiB/s、冷页缓存、3次中位，Qwen3-32B 61GiB load_weights7.92→1.51秒；0.17.3无收益，多卡原路径不变。 **实践与建议：**冷启动场景考虑复现；收益特定NVIDIA+streamer0.18，ROCm仍host copy。CPU-offloaded Engram与相关另案组合未跑，不能直接套用。

### SGLang把target/draft的kernel选择归每模型作用域
 [sgl-project/sglang #55050](https://github.com/sgl-project/sglang/pull/55050)（2026-12-04T04:02:30+08:00，`main@70e11482364b`）；[sgl-project/sglang #55051](https://github.com/sgl-project/sglang/pull/55051)（2026-12-04T04:03:10+08:00，`main@49a73ae3b9a0`）；[sgl-project/sglang #55052](https://github.com/sgl-project/sglang/pull/55052)（2026-12-04T04:03:48+08:00，`main@bc223cc43157`）；[sgl-project/sglang #55053](https://github.com/sgl-project/sglang/pull/55053)（2026-12-04T04:04:21+08:00，`main@7e0efb0c1cf3`）；[sgl-project/sglang #54060](https://github.com/sgl-project/sglang/pull/54060)（2026-12-04T00:36:26+08:00，`main@6f21b20d0b9c`）。

scheduler在worker建立前解析ModelExecutionConfig，分别固定target/draft的linear-attention、MoE backend和共享专家布局；construction、post-load、图捕获、forward和在线weight update进入同一model scope，异常时恢复外层。STANDALONE此前按target建权重却按draft runner执行，会在capture崩溃；现在build/capture/run/update一致。多层EAGLE用draft runner但仍target all-to-all。weight cache兼容性也纳入MoE runner。 **实践与建议：**建议深入读per-model所有权并回归插件draft worker；这组包含真实正确性修复，不能仅按refactor标题过滤。backend本身不支持的量化组合仍在build时报错，未扩大为任意混搭。

### SGLang统一sampling barrier并删除delayed sampling
 [sgl-project/sglang #54822](https://github.com/sgl-project/sglang/pull/54822)（2026-12-03T11:51:53+08:00，`main@f1fbd92e76da`）；[sgl-project/sglang #54834](https://github.com/sgl-project/sglang/pull/54834)（2026-12-04T07:53:53+08:00，`main@e9fe51cf4be8`）；[sgl-project/sglang #54849](https://github.com/sgl-project/sglang/pull/54849)（2026-12-04T07:56:30+08:00，`main@f71f159f834d`）。

overlap+mixed-chunk+grammar的非verify采样也先处理queued结果，推进FSM且memoize输出，修EAGLE/DFlash/DSpark混合prefill时grammar accept失败。非投机grammar/custom processor复用同一barrier；随后删除delay_sample_func等，旧SGLANG_ENABLE_DELAY_SAMPLE只告警不生效。只读req.output_ids的旧custom processor须提前处理上一结果。 **实践与建议：**相关服务优先核grammar与自定义processor；后者在非spec步骤会失去该步overlap，整batch同付成本，不是无条件调度加速。

### SGLang NIXL支持prefill_complete，room释放须跨rank一致
 [sgl-project/sglang #54814](https://github.com/sgl-project/sglang/pull/54814)（2026-12-04T06:46:12+08:00，`main@e02e8ce8727b`）；[sgl-project/sglang #54812](https://github.com/sgl-project/sglang/pull/54812)（2026-12-04T06:35:57+08:00，`main@1498c8e4f507`）；[sgl-project/sglang #54845](https://github.com/sgl-project/sglang/pull/54845)（2026-12-04T08:20:40+08:00，`main@394cd5eb147a`）；[sgl-project/sglang #54576](https://github.com/sgl-project/sglang/pull/54576)（2026-12-04T08:21:45+08:00，`main@a5105b626750`）。

延后decode KV分配路径把park send统一交KV manager持有；DCP relayout由拥有pack buffer的transfer worker分window、等写完再复用，scheduler可先发一条send。NIXL补bootstrap/endpoint事件与清理顺序，当前只允许prefill PP1。另用TP再CP的MIN归约统一room是否释放，避免rank各入不同queue、下一次collective长度不等挂住。 **实践与建议：**建议深入读Success与room release两个完成边界。B300的MLA TP1→TP2/DCP2输出核对及窗口失败回归存在；room修复长压在最终批量归约前完成，不能当最终head全压测。

### SGLang /route协商backend及控制面版本
 [sgl-project/sglang #53825](https://github.com/sgl-project/sglang/pull/53825)（2026-12-03T13:30:44+08:00，`main@b106809b4746`）。

P发布transfer_backend、header版本与transport范围，D取最高公共pair；P各rank声明不一致返回400，backend或版本不兼容只失败绑定该P的请求。旧peer缺字段回legacy0；当前所有backend只声明0，尚无ZMQ路径消费新版本字段。 **实践与建议：**考虑用于滚动升级的兼容性防线；这是协商框架而非新wire格式已上线，不能据此混用任意两套构建。

### SGLang向Dynamo发布真实KVCR DRAM驻留
 [sgl-project/sglang #52402](https://github.com/sgl-project/sglang/pull/52402)（2026-12-04T02:57:48+08:00，`main@79bc8ce8d4df`）。

可选publish_inventory把KVCR residency callback转为带ownership=kvcr的KV事件，区别engine GPU/host页；全部attention TP×CP shard驻留后announce、任一丢页即remove，避免把write ACK当可远程取数据。identity来自实际backup/prefetch并保留盐与LoRA；最多每100ms汇总紧凑行。 **实践与建议：**建议核router提示命中与发布时序；目前拒多节点worker、PP、DCP和若干DP/MHA draft组合，须启动配置且不许动态attach/detach，不能由事件框架推出全拓扑支持。

### SGLang多模态prefix共享与EPD图像身份一并修正
 [sgl-project/sglang #52703](https://github.com/sgl-project/sglang/pull/52703)（2026-12-03T11:18:21+08:00，`main@adaf834566fe`）；[sgl-project/sglang #54426](https://github.com/sgl-project/sglang/pull/54426)（2026-12-04T00:44:08+08:00，`main@f4e7ab7dcbc9`）；[sgl-project/sglang #55100](https://github.com/sgl-project/sglang/pull/55100)（2026-12-04T07:06:25+08:00，`main@130865ddbeaf`）。

先有窄Qwen2.5-VL MediaCacheProof路径，同日扩到native多模态默认四个62-bit identity sentinel循环：不同图片之前的text/历史turn可共享，caller salt仍隔离。短/异常span、全局cross-attention encoder状态、外部embedding/位置/session等走保守namespace。EPD补Qwen每图image_grid_thw及Kimi-K3.1原始尺寸，避免等embedding字节却M-RoPE/提示框架不同。 **实践与建议：**建议先用真实媒体identity与位置回归；旧窄原型的速度/准确率不能归给最终普适head。EPD几何修复本身不单独开启跨turn共享，video/audio身份未由Qwen图像回归证明。

### SGLang HiCache合并连续host页的staged write-back
 [sgl-project/sglang #52465](https://github.com/sgl-project/sglang/pull/52465)（2026-12-03T16:30:41+08:00，`main@ab8a04562933`）。

默认MHA page_first+kernel I/O把相邻host slot合成一次D2H copy；每轮最多4096token且scratch约64MiB、至少64页，固定host pool另限capacity，strided device row跳过。H200、32层/8KV头/128dim/BF16、32K token连续页：page1写回267→92ms；无相邻slot不变。Qwen3-14B、64client/4K turn×6、两次对照TTFT约-10%、req/s+8%。 **实践与建议：**考虑复现调度线程暴露的copy开销；Muse Spark多轮例首turn变快而部分中并发后续turn略变慢，不能只保留整体正收益。

### SGLang Humming MXFP4预处理用时间换加载峰值
 [sgl-project/sglang #51526](https://github.com/sgl-project/sglang/pull/51526)（2026-12-03T10:34:19+08:00，`main@a1adfe21c3c8`）。

SM90的FlashInfer MXFP4 FP8-activation路径自动每4专家处理，并在FC2前释放原FC1布局，处理后weight/scale/residual逐位保持。DeepSeek-V4-Flash TP2在2×H20由首层OOM到全部43层加载/生成；TP4加载peak allocated57.71→39.59GiB。隔离layer0处理61.04→84.47ms，未观察稳定推理吞吐增加。 **实践与建议：**显存受限Hopper部署值得考虑；区分临时预处理峰值与稳态权重驻留，不把加载成功写成decode更快。

### SGLang online NVFP4扩到dense linear
 [sgl-project/sglang #34302](https://github.com/sgl-project/sglang/pull/34302)（2026-12-03T10:10:59+08:00，`main@8bd324fe6653`）。

dense模型在load时转换NVFP4，每forward做per-token activation量化，要求FlashInfer epilogue支持per-row alpha（SM10X cute-dsl）。MoE仍默认仅量化专家，普通linears需SGLANG_NVFP4_ONLINE_DENSE_LINEAR=1。B300 Qwen3.6-27B、单卡batch1/1024新token、3次均值约99.99→182.57tok/s，权重51.05→19.12GB。 **实践与建议：**考虑复现精度与成本；另4GPU/DP4 AIME26的30题×8样本avg94.58%→94.17%，输出token7.87M→8.74M，不能只报1.83倍且声称无质量/长度变化。

### SGLang Kimi-K3 AttnRes修共享内存覆盖竞态
 [sgl-project/sglang #54521](https://github.com/sgl-project/sglang/pull/54521)（2026-12-03T14:08:09+08:00，`main@2cbc39935c9a`）。

同token跨多个chunk时，一个consumer warp可先写下chunk partial而另一warp仍读上chunk。写前补consumer named barrier，不改算术。B200测试故意延迟warp后旧核16.7%–18.9%输出越容差，racecheck436项hazard→0；未注入延迟的2200次旧/新输出相同。 **实践与建议：**相关版本优先采用正确性修复；自然跑中没撞错不反证竞态。所测kernel时间在噪声内，端到端无变化是估计而非实测。

### SGLang修TBO live-row与conv-state dtype
 [sgl-project/sglang #54540](https://github.com/sgl-project/sglang/pull/54540)（2026-12-03T09:50:22+08:00，`main@c355ff9b1641`）；[sgl-project/sglang #52974](https://github.com/sgl-project/sglang/pull/52974)（2026-12-03T09:38:13+08:00，`main@f0285287b57c`）。

DeepSeek-V4 TBO wrapper转发真实metadata owner，并用child tbo_padded_len判断model输入extent，修67个live query被当68行导致sparse cache与raw index形状不符。GDN/Mamba tracking在index-put前将activation转conv-state dtype，修FP16模型/BF16 state的崩溃，dtype相同时无操作。 **实践与建议：**建议回归padding与异dtype组合；TBO最终rebase没有重跑完整GPU，conv-state CPU测试stub了外部核，只验证索引写入边界。

### SGLang KVShard允许File L3恢复跨owner页
 [sgl-project/sglang #52462](https://github.com/sgl-project/sglang/pull/52462)（2026-12-03T11:17:13+08:00，`main@b99e806b8db1`）。

prefill rank将自己拥有的页写入共享File目录，storage key不依赖当前owner；后续ownership迁移或worker重启，新owner可重新读页。H200上MLA TP2和GQA CP2的定向长prompt检索分别恢复1792/1536token，输出与cold基线相同。 **实践与建议：**考虑复现重启/owner变化的prefix复用；只有两个定向检索场景，无一般准确率或吞吐保证，共享目录可见性仍是部署条件。

### SGLang DFlash接transformer Domino corrector
 [sgl-project/sglang #52165](https://github.com/sgl-project/sglang/pull/52165)（2026-12-04T08:37:44+08:00，`main@2e73dbc56947`）。

conditional_head=transformer使用目标状态短窗和块内已选token修正后续proposal，committed前缀入ring；corrector可进draft CUDA图，TP复用候选池，sampled请求将实际抽样分布交verification。pool-size=0走全词表但greedy；放宽该head的PD/DCP/attention-DP，GRU/LiLiCorr限制仍保留。 **实践与建议：**建议先核checkpoint head契约、窗口与抽样概率；前缀命中或PD decode从首个新算token开始窗，不能把允许启动解释为与完整历史窗逐位等同。

### DeepSpeed continuous rollout按活跃宽度选图bucket
 [deepspeedai/DeepSpeed #9153](https://github.com/deepspeedai/DeepSpeed/pull/9153)（2026-12-03T17:48:59+08:00，`master@24261e371384`）。

decode图懒捕获2的幂加max-batch，选覆盖工作行的最小宽度，capture失败则该bucket eager，避免多turn长尾仍回放最大batch。A100-SXM40GB、BF16、16会话×4错峰turn、每turn256新token、max-batch16，best-of-5在Qwen3-4B/8B约1.32×/1.27×；padding row-step6120→1020。 **实践与建议：**考虑复现排空负载；静态KV仍按最大batch分配，不能称KV显存随图宽减少；best-of-5不等于多次中位或线上尾延迟。

### Transformers Qwen4与Molmo3已进main，尚非发行承诺
 [huggingface/transformers #51678](https://github.com/huggingface/transformers/pull/51678)（2026-12-03T21:03:23+08:00，`main@e5f7ee364564`）；[huggingface/transformers #51689](https://github.com/huggingface/transformers/pull/51689)（2026-12-04T03:22:10+08:00，`main@386593fb8c0b`）。

Qwen4加入dense/MoE与text/conditional-generation自动映射，沿Qwen4Exp模块复用；config把full_attention别名转indexed_attention、校验QSA必需正值及indexer_kv_heads=1、hc_count>1等，MoE并行plan覆盖expert/linear-attention/超连接投影。Molmo3原生实现也已合入主干；不能由模型卡“in progress”反推代码尚不存在。 **实践与建议：**建议固定merge版本做兼容试验；主干合入不等于已进当前pip稳定版，两个集成PR本身均不能证明新模型权重/许可、训练配方或性能。模型段详述发布。

### Transformers indexer拆分分组/压缩/打分，部分varlen仍缺
 [huggingface/transformers #51202](https://github.com/huggingface/transformers/pull/51202)（2026-12-04T01:15:53+08:00，`main@b725e7712460`）。

统一indexer为group states→compress→可选存compressed state→score→转回raw token indices；多数模型可传cu_seqlens走varlen mask，减少重复保留完整原始状态。作者预期Qwen/GLM indexer内存下降4–16倍，但无该PR完整可比实测表，不能当整模型显存收益。 **实践与建议：**继续观察并按模型复现；Kolibri1.1、MiniMax-M3(VL)、DeepSeek-V4 varlen明确未计划/延后，tie score仍可能导致选择不确定，不能称统一后全部可变长或MIC可复用。

### Transformers Ergo per-expert norm进入标准MoE backend
 [huggingface/transformers #51615](https://github.com/huggingface/transformers/pull/51615)（2026-12-04T07:24:36+08:00，`main@fe09514063dd`）。

引入接收expert ID的_apply_post_expert_norm，Ergo无需先把token复制top-k次、以top-k1调用再外部归一化汇总；普通grouped/batched、finegrained FP8和DeepGEMM路径在加权sum前正确应用每专家norm。MegaMoE因融合top-k reduction仍拒绝该norm。 **实践与建议：**建议按backend验证numerics；eager/grouped/batched上游logit逐位对齐，A100默认层配置给出的若干时延基本持平，不从去掉中间复制直接推出整模型加速。

### Transformers恢复Atlas GDN映射并修manual decode计数
 [huggingface/transformers #51665](https://github.com/huggingface/transformers/pull/51665)（2026-12-04T01:42:43+08:00，`main@a38a6eb9dfbe`）。

前日报关闭的GB10/Strix-Halo Atlas GDN已按固定新revision恢复：兼容cache改名，inference-only backward显式拒绝以免静默缺梯度，manual cached-forward每decode增加cache count以保护RoPE位置。普通generate原本不受计数问题影响；train模式切回训练实现。 **实践与建议：**已用默认Hub kernels的Qwen3.5/3.6/3.8环境建议核revision与manual loop；质量仅相对FP32的BF16舍入对照，不能称所有prompt输出逐位不变。

### Transformers continuous batching合并host block-table准备
 [huggingface/transformers #51358](https://github.com/huggingface/transformers/pull/51358)（2026-12-03T16:37:40+08:00，`main@c00831becf73`）。

逐请求Torch view/新tensor及同步上传改host numpy填表、每step一次device上传。H100 Qwen3-0.6B、256请求，host步骤async4.3→1.0ms但吞吐18.1K→18.0K tok/s；sync7.8→1.2ms、吞吐11.9K→17.2K。 **实践与建议：**考虑复现CPU瓶颈；默认async已隐藏host成本，不能把sync收益外推到默认路径或引用另PR叠加结果当本次独立收益。

### Dynamo直连stock SGLang Rust server，无需sidecar/etcd
 [ai-dynamo/dynamo #19568](https://github.com/ai-dynamo/dynamo/pull/19568)（2026-12-03T17:02:24+08:00，`main@6d95730b06aa`）。

frontend --direct --direct-backend sglang用engine-url列表连接SGLang Rust server（v0.5.23+），从engine探测role/model/parser/KV publisher，用进程内discovery组aggregate或PD。远端loopback KV-event endpoint按dial host重写；启动会重试engine构建错误，构建后frontend配置拒绝才终止。 **实践与建议：**考虑用于缩小部署控制面；这是特定Rust server协议，不能套到任意Python HTTP SGLang或据组件减少宣称稳定性与性能改善。

### Dynamo为TRT-LLM image EPD转交原生Encode/Release
 [ai-dynamo/dynamo #19290](https://github.com/ai-dynamo/dynamo/pull/19290)（2026-12-03T10:12:26+08:00，`main@a61063a5712b`）。

Dynamo选择E/P/D并转发opaque encoded-media引用，TensorRT-LLM OpenEngine负责序列化、tensor transfer与物理回收；unary Encode/ReleaseEncodedMedia复用channel，活跃请求沿Abort。作者在B200对E+PD、E/P/D及两主机真实embedding/KV传输测试14个红/绿图回答、277prompt/1output token与逐stage计数一致。 **实践与建议：**建议核依赖原生Encoder handler；当前测试容器若缺API会显式skip，有handler而contract不兼容则启动失败，不能只看Dynamo源码即认定所有已发布镜像已可用。

### Dynamo按实际in-place LoRA更新保留在途请求
 [ai-dynamo/dynamo #19474](https://github.com/ai-dynamo/dynamo/pull/19474)（2026-12-04T04:17:12+08:00，`main@6351f538e609`）。

启用hot-swap后load_lora(load_inplace=true)直接替换同LoRA ID权重，不等in-flight drain、不reset prefix cache，允许已在途rollout使用新策略；默认原行为不变，cache版本salt由调用方负责。 **实践与建议：**多轮异步RL可考虑采用；请求跨更新混合策略是接口结果，不能认为每request固定同一policy，也不能省掉调用方版本隔离。当前证据为unit lifecycle，未报告大规模真实RL结果。

### Dynamo减worker KV index常驻内存，证据来自mock
 [ai-dynamo/dynamo #19763](https://github.com/ai-dynamo/dynamo/pull/19763)（2026-12-04T02:15:34+08:00，`main@e74cda165f50`）。

单线程radix edge以u32位置索引替代重复hash map，小edge不建表；refcount filter只对重复store保留额外计数。aarch64、in-tree mock vLLM不淘汰、8.4M cached block时RSS1361→941MiB、每block139→84B，约450req/s两臂相同。 **实践与建议：**大block事件目录值得考虑；这是mock与固定观测时点的heap取样，不等于真实服务总RAM下降31%或吞吐提高。

### Dynamo Planner优先读同iteration的各DP rank指标
 [ai-dynamo/dynamo #19854](https://github.com/ai-dynamo/dynamo/pull/19854)（2026-12-04T06:41:19+08:00，`main@4bdf10f260db`）。

FPM tracking每rank保留最近16个有iteration_id帧，最新rank不同步时读取共同最新迭代；无ID/heartbeat或无共同fresh迭代仍用原latest。倒退counter或无ID会清历史，避免跨重启读旧帧。 **实践与建议：**建议核自动扩缩容输入时序；当前主要配合TRT-LLM新增ID，vLLM/SGLang无ID时不获得该一致快照，不能称整个系统指标已原子化。

### LMCache lazy offload对齐spec hash lookahead
 [LMCache/LMCache #6699](https://github.com/LMCache/LMCache/pull/6699)（2026-12-04T08:52:40+08:00，`dev@43ca696b2378`）。

MP lazy store延后到chunk末尾后有L个token（L取vLLM num_hash_lookahead_tokens），再取hash，避免MTP/EAGLE末chunk因hash未生成而永久reject；eager store与旧无字段vLLM（L=0）不变。H200 MiMo-7B-RL MTP、chunk256、512/1024/1300token prompt的早期同逻辑验证：admitted4→8、rejected_unhashed2→0。 **实践与建议：**相关组合建议采用并测缓存命中；finished请求最后L范围内chunk仍永不保存，save_unfull_chunk另案未在本次交付。

### LMCache修Mooncake多buffer首个完成误判整批
 [LMCache/LMCache #6937](https://github.com/LMCache/LMCache/pull/6937)（2026-12-03T13:23:49+08:00，`dev@f5f5f3e4317c`）。

旧Mooncake transfer_check_status(batch)只看task0，LMCache却把首buffer成功当所有buffer完成。现代binding走batch_transfer_check_status；legacy拆单buffer batch并逐项记录成功，后续submit失败也先排空已提交传输再公布结束。 **实践与建议：**优先检查多buffer传输正确性；不能由正常completion修复推出abort安全，PR明确既有_abort_request仍可能在transfer运行时释放staging buffer。

### LMCache P2P绕过已知不响应peer，query-hang仍等待
 [LMCache/LMCache #6613](https://github.com/LMCache/LMCache/pull/6613)（2026-12-04T07:34:10+08:00，`dev@1d56fbe33651`）。

lookup去wait_for_ready并用3秒ACK deadline，失败标记peer；标记期间请求立即miss，首请求发空key非阻塞probe，ACK恢复后解除。已ACK的query仍无内部deadline以避免短断连丢结果。10lookup/s、24秒fake-peer gRPC探针中frozen平均3003→388ms，但query-hang保持约10秒外部timeout。 **实践与建议：**考虑复现局部故障隔离；probe成功但带key仍慢时收益有限，这不是覆盖整个P2P RPC的统一超时修复。

### LMCache File store按有界batch减少executor往返
 [LMCache/LMCache #7052](https://github.com/LMCache/LMCache/pull/7052)（2026-12-03T12:15:10+08:00，`dev@7296a2692f91`）。

每key三次executor handoff改每32key或8MiB一job，仍逐key写临时文件后replace、失败不阻塞其他key且只通知已提交结果；O_DIRECT保留逐key helper。warm-cache本地ext4、5000×256B微对象store完成4.37→0.22–0.29秒，大对象在噪声内。 **实践与建议：**小对象路径考虑采用；真实LLM KV对象通常更大，不能将此十余倍微对象收益当模型服务吞吐。

### LMCache可按已退出worker-set清注册，ZMQ须同升
 [LMCache/LMCache #7100](https://github.com/LMCache/LMCache/pull/7100)（2026-12-04T08:32:07+08:00，`dev@7d6d1bd98c36`）。

worker以共享worker_set_id注册，ManagementService可枚举并在全部worker停止后按set注销primary KV与镜像状态，不再只能等heartbeat reaper；显式connector配置优先于env，空串退出。QStore ring继续独立生命周期。 **实践与建议：**考虑配合编排清理；外部必须先确认worker退出，Kubernetes operator接入仍后续。legacy ZMQ帧payload数已变，连接两端同升；set cleanup使用gRPC，GPU清理尚未验证。

### Megatron Beam转换支持BF16与FP8输入，但FP8导出为BF16
 [NVIDIA/Megatron-LM #9958](https://github.com/NVIDIA/Megatron-LM/pull/9958)（2026-12-04T07:06:48+08:00，`main@079f1d4add96`）。

将Beam HF层拆为Hybrid attention+MLP/MoE，补SSMax、attention gate、sandwich norm、FP32 router与logit softcap。FP8按per-channel scale解量化，HF导出写BF16并去scale/quantization_config。8×H100验证真实checkpoint层0–5切片2394tensor在BF16及独立解量化参考下round-trip逐位，多种TP/EP/PP重分片通过。 **实践与建议：**转换工作可考虑复现；未测完整501B checkpoint、真实训练或CP，SSMax仅静态zigzag CP，不支持NVFP4 release；API未显式给dtype时可能建FP32，不能称FP8驻留转换。

### Step3.5/3.7 Bridge修inclusive sliding-window多一key
 [NVIDIA-NeMo/Megatron-Bridge #6885](https://github.com/NVIDIA-NeMo/Megatron-Bridge/pull/6885)（2026-12-04T08:16:51+08:00，`main@43bc8c7c757c`）。

HF sliding_window=W表示q-W<k≤q，TE端点inclusive，转换改成[W-1,0]（W512即[511,0]）。CPU枚举W1/4/512可见key集合与HF参考一致；Step3.7复用同转换。 **实践与建议：**转换续训/推理建议核边界；部分训练recipe显式全局window=[512,0]未改，不能由bridge修复推出所有默认训练配方一并改为HF语义。

### vLLM-Omni Hy-Nomas新增有限历史采样与单segment撤回
 [vllm-project/vllm-omni #10317](https://github.com/vllm-project/vllm-omni/pull/10317)（2026-12-04T01:36:49+08:00，`main@8a9ebcaf5355`）；[vllm-project/vllm-omni #11468](https://github.com/vllm-project/vllm-omni/pull/11468)（2026-12-04T02:46:12+08:00，`main@4e007c8ad56c`）。

在有正CPU archive配额下可选uniform/recent_mix_uniform/temporal_context重建工作集，完整历史/BF16/8步仍默认。opt-in timeline.v1支持撤上一segment：恢复KV、mask/frame位置、双RNG与PixelUMM rolling window，各SP rank先staging再commit，再给客户端替换frame边界。 **实践与建议：**继续观察视觉质量验收；C2明确W6未完成，不能声称质量接受或性能提升。撤回只保证所保留边界且客户端必须支持替换协议，不等于任意历史编辑。

### 82次A100投机实测：高接受长度仍可更慢，饱和负载需要更短草稿

**Zuhal Karadavut，文章12月3日；实验12月2日。** 固定[代码/结果`6100d956b24c`](https://github.com/zuhalsicim/spec-decode-under-load/tree/6100d956b24c9a19d4bdddae383b7e7312e394a8)，单A100-SXM4-40GB、vLLM0.33.0、Qwen3-8B、greedy/关闭thinking与prefix cache，Spider1034题（输出上限256）和MT-Bench80个首轮（上限512），闭环c1/8/32/128。独立0.6B草稿虽接受长度较高，所有格吞吐仅同精度无投机的0.39–0.94倍；EAGLE3的k3在BF16 MT-Bench c1为154对76tok/s，c128为4424对4722，改k1则5011。A100的“FP8”实际为Marlin W8A16，不能当原生FP8算力结果。两份c1 baseline中，Spider输入中位283、p95为887token，输出中位24；MT输入中位50、p95约223.6，28/80个输出达到512上限，不能把cap当实长或82格都同长度。约112/50并发交叉点来自稀疏负载点估算，不是实测普适阈值。BI（批不变）下Spider c8/c128与同BI无投机基线1034/1034逐token相同，吞吐1.56/1.03倍；但BI c128配对请求延迟speedup中位0.9636（95%区间0.9523–0.9753），仍略慢；不能把吞吐+3%写成所有时延改善。bootstrap按同run请求重抽，含重复prompt，不是跨run置信区间；未证明非greedy或其它硬件同结论。公开[Parquet数据](https://huggingface.co/datasets/ZuhalSicim/spec-decode-under-load)，本轮核固定环境/表，未重跑。**建议考虑复现**真实业务负载的k与并发联合扫描；接受率应与每步草稿成本、吞吐和TTFT一起判断。[作者文章](https://huggingface.co/blog/ZuhalSicim/speculative-decoding-under-load-a100)

### INT4 GEMV公开冷L2对照：融合反量化有效，误差表不能充当模型质量

**Zuhal Karadavut，12月3日配套发布，固定`77f09d47c9aa`。** group128的对称4bit、FP16 scale、FP32累加，核内解包而不把全层反量化写回显存。在RTX PRO6000 Blackwell（SM120）随机7B/70B形状、12–47份权重轮转冲L2，作者batch1约1030–1289GB/s、相对FP16 cuBLAS2.91–3.57倍，batch16已落后；T4的交叉更早。FP64参照使用**同一量化后的权重**，只检验实现误差；随机权重格式误差约11.7%，没有真实模型任务质量证据。与tinygemm的输入/scale精度也不同，不能据小算术误差宣布量化更准确。**建议算子教学与低批decode原型深入阅读**冷缓存计时、字节口径及Tensor Core接管点，不直接外推整模型吞吐。[固定代码和原始结果](https://github.com/zuhalsicim/int4-gemv-cuda/tree/77f09d47c9aa2ab1f8148d18b513e74a3fe9e7cd)

<a id="topic-5"></a>
## 开源工程

### µSmith：Agent专用引擎跨层优化，16倍前沿含部署与模拟接受率

- **机构/版本/日期**：NVIDIA / University of Toronto；arxiv:2612.02898v1；版本提交2026-12-01T23:37:33Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[$μ$Smith: An Agentic Factory for the Fastest Specialized LLM Serving Engines](https://arxiv.org/html/2612.02898v1)；证据位置：§3–7、Fig.6–7、Appendix A/B/D/E/F。
- **具体增量与证据**：把每个服务步显式化为从源码编译的kernel图，Agent可同时改融合、跨GPU同步和部署。六FP4 MoE、GB300 NVL72内1–56卡，对InferenceX公开前沿的等交互性每GPU吞吐最高16倍；同GPU数/同部署单用户约1.42–1.70倍。提供TTFT与局部数值门槛，防只优化单一指标。
- **限制与边界**：不是同版本引擎全重跑：多数榜单基线截至10-16；GLM5.3对GLM5.2，Muse使用10-19。性能按AgentX固定模拟接受长度，仍运行draft/verify但输出非目标真实续写；实接受另测，DeepSeek真实AL比stock低。GSM8K质量用真实验证，单基准不足；前沿收益混有P/D部署搜索，需大量Agent token和GPU实验。
- **实践判断**：建议优先阅读方法及Appendix B，再考虑复现：先固定真实流量、真实接受率、TTFT和质量门槛，别把排行榜倍率当即插即用收益。

### verl0.10.0正式发行，把低精度RL与多后端支持封成版本
 [verl-project/verl v0.10.0](https://github.com/verl-project/verl/releases/tag/v0.10.0)（发布2026-12-03T13:41:04+08:00，`769b3e600203`）。

官方发行说明汇总统一QAT/rollout量化边界、native/per-token NVFP4、MXFP8/MXFP4、FSDP/Titan/NPU等已开发能力。多数算法和PR此前已逐项记录，本次增量是正式版本边界，而非这些技术均于今日首发。0.11.0.dev随后是开发版本号，不能当另一正式新功能。 **实践与建议：**建议用正式tag重建依赖并核具体配方；发行汇总不意味着所有新main破坏性重构已包含，也不把不同硬件表中的KL/速度条件合并。

### Dynamo Kimi-K3实验镜像发布，非生产QA版本
 [ai-dynamo/dynamo v1.7.0-kimi-k3-post.1](https://github.com/ai-dynamo/dynamo/releases/tag/v1.7.0-kimi-k3-post.1)（发布2026-12-04T04:31:06+08:00，`ac38d7a8b901`）。

官方明确experimental snapshot、非QA-gated且不建议生产；基于release/1.7.0与SGLang0.5.23，含Kimi-K3的DCP/DSpark draft-KV及SM100 vision guard，GB300 aggregate与1P1D recipe同步固定镜像。此处Kimi-K3不能写成K3.1最新正式支持；镜像不编入Symphonia AAC decoder。 **实践与建议：**继续观察稳定发行；recipe与实验镜像可供评估，不扩大为全部音视频能力或生产可靠性承诺。

### Megatron统一Muon布局：compact用all-reduce换掉分片padding
 [NVIDIA/Megatron-LM #8919](https://github.com/NVIDIA/Megatron-LM/pull/8919)（2026-12-03T15:48:13+08:00，`main@e7f17f127420`）。

层级分布式优化器保留默认padded布局：整矩阵放入等长分片、梯度reduce-scatter；新增compact：移除分片padding，Muon梯度all-reduce，owner以变长all-gather发布整矩阵，Adam仍走其独立分片优化器。此前版本的8×GB200、DeepSeek-V4代理、MXFP8、64K THD、CP8/EP8对照显示compact最满rank少6.2 GiB（10%），步时持平；这是旧已测修订的证据。两种布局都拒绝Muon矩阵的per-tensor FP8/NVFP4参数收集，blockwise FP8要求compact；旧legacy布局与其优化器恢复路径被移除。 **实践与建议：**建议深入读通信与显存取舍，并先验证保存/恢复。不要把compact当所有低精度格式均兼容的开关；旧legacy状态只允许不加载optimizer。

### Megatron MFSDP v2 Muon具备fsdp_dtensor精确续训路径
 [NVIDIA/Megatron-LM #8547](https://github.com/NVIDIA/Megatron-LM/pull/8547)（2026-12-03T20:27:40+08:00，`main@3ddbe0873b1c`）。

将Muon's momentum_buffer与Adam状态合并为全局参数名索引，加载时各子优化器只取自己拥有的参数；SwiGLU、GDN和MLA转换也处理动量与v2 DTensor。作者在8×H100、TE2.18.0上测试Adam/Muon×GELU/SwiGLU×EP1/2/4，保存、装入新模型再训练的loss要求rtol=atol=0；并报告相邻MFSDP、checkpoint与optimizer套件无失败。 **实践与建议：**考虑作为Muon训练可恢复性必核项；逐位结论限所列配方，不能替代大规模中断恢复与跨版本兼容验证。

### Megatron mHC接入TE/整迭代CUDA图，重算采用attention split
 [NVIDIA/Megatron-LM #7337](https://github.com/NVIDIA/Megatron-LM/pull/7337)（2026-12-03T23:01:24+08:00，`main@a90cd2b68233`）；[NVIDIA/Megatron-LM #9475](https://github.com/NVIDIA/Megatron-LM/pull/9475)（2026-12-03T19:01:36+08:00，`main@ade075c247d4`）。

流形约束超连接（mHC）可捕获TE或完整迭代图；可选mhc-recompute-attn-cuda-graph-split只捕获输入norm与attention，把mHC聚合/残差和MLP留在eager重算，避免checkpoint输出与图静态输入别名。同步修复图安全RNG下重算回放、直接读mHC投影权重未等参数gather的问题。打包THD必须split并预设容量；GDN在scheduler打包批次仍eager。Timer在capture期间跳过barrier、设备同步与计时累计。 **实践与建议：**建议深入读图与重算生命周期；activation offload、EP通信重叠、local图、重复MTP、推理capture和动态CP仍不支持该mHC图组合。计时修复不意味着可从图内部取得真实逐段耗时。

### Megatron把FP4专家与MXFP8普通线性层分开管理
 [NVIDIA/Megatron-LM #8581](https://github.com/NVIDIA/Megatron-LM/pull/8581)（2026-12-04T06:33:40+08:00，`main@5ca78bb014b0`）。

fp4_dense_mxfp8使非routed-expert线性层采用MXFP8，专家保留FP4；显式quant_recipe优先。fp4_dense_mxfp8_param还允许普通层主权重驻留MXFP8并借gradient buffer all-gather，NVFP4专家继续使用packed参数buffer并从主参数重新量化。最终补丁分别校验两类buffer，拒绝把NVFP4和MXFP8收集混入不兼容存储；共享专家的某些grouped融合路径不接受精度覆盖。 **实践与建议：**考虑复现逐层精度选择与驻留成本；先用交付的precision YAML核对实际层匹配，不能由源码新增推出整模型质量或吞吐收益。

### Megatron单次router核同时产top-k、辅助分数与计数
 [NVIDIA/Megatron-LM #9423](https://github.com/NVIDIA/Megatron-LM/pull/9423)（2026-12-03T11:04:19+08:00，`main@3cc0f4f821fc`）。

默认关闭的moe_router_fused_aux_scores在TE支持的sigmoid、256专家、top-8（可选8组取4组）训练路由中合并top-k、辅助loss分数及两类token计数。DeepEP/NCCL-EP flex dispatcher接受[T,topk]紧凑prob，与int64专家索引配对，避免完整[T,E]概率与额外cast；需要既有router fusion和aux loss fusion，且受容量、虚拟专家、序列辅助loss等guard限制。 **实践与建议：**建议阅读紧凑元数据贯通路径；作者称与原两项融合逐位相同，但本轮无独立设备验证，也没有可推广的整步加速数字。

### Megatron为不等层数的1F1B补EP通信空窗
 [NVIDIA/Megatron-LM #8588](https://github.com/NVIDIA/Megatron-LM/pull/8588)（2026-12-03T11:04:27+08:00，`main@2bf64ed27ee1`）。

默认关闭ep_overlap_unpaired_layer_post_process：组合1F1B中前后向chunk层数不同时，借另一microbatch的head/loss后处理填入首个未配对层的dispatch或combine-backward窗口。修改执行顺序并为[2,1]/[3,1]/反向层数及MTP添加对齐测试，未给出本次端到端性能量化。 **实践与建议：**适合先以时间线验证对应空窗；不要把局部调度机会外推到等层数或任意流水线配方。

### Megatron修MFSDP v2×EP overlap过早完成反向
 [NVIDIA/Megatron-LM #7582](https://github.com/NVIDIA/Megatron-LM/pull/7582)（2026-12-03T15:48:21+08:00，`main@777b406e487e`）。

以组合1F1B schedule中的最后一次实际backward使用判定FSDP unit完成，替代无法跨GraphTask、重复参数使用工作的梯度回调计数；覆盖split backward、延后权重梯度与untied MTP。layer unit在本层反向结束，root与其余unit等chunk preprocess反向收尾，再等待已提交归约；tied embedding/head在构建collective前拒绝。 **实践与建议：**建议优先检查该组合的梯度完整性。作者仅给CPU autograd调度回归；分布式GPU、MTP、延后梯度、整图和ModelBuilder验证仍列pending，不能当大规模训练已验收。

### Megatron销毁并行组并让LanguageModule显式接收组集合
 [NVIDIA/Megatron-LM #7029](https://github.com/NVIDIA/Megatron-LM/pull/7029)（2026-12-03T15:48:29+08:00，`main@7872dc65ee3a`）；[NVIDIA/Megatron-LM #6303](https://github.com/NVIDIA/Megatron-LM/pull/6303)（2026-12-03T15:53:55+08:00，`main@992739f11dca`）。

destroy_model_parallel现在按生命周期释放创建的process group及图/通信缓存；不再让初始化/销毁循环留下c10d与NCCL资源。旧修订4卡GB200、torch2.13a0/TE2.17、TP2×PP2的10轮探针：旧代码每轮残留20组，新路径为0，代价是每次teardown约4.8–6.0秒。销毁实质要求各成员通信完成后共同调用，旧模型/mesh/组集合随生命周期失效；释放失败会尝试其余release后报错，销毁组前停止。LanguageModule同时要求显式ProcessGroupCollection，减少隐式全局读取。 **实践与建议：**建议复核进程内重启、测试fixture和第三方模型构造器；历史泄漏测量早于最终同步main，不能直接称最终head完全复测。

### Megatron优化MoE checkpoint读计划及metadata保留
 [NVIDIA/Megatron-LM #9353](https://github.com/NVIDIA/Megatron-LM/pull/9353)（2026-12-03T17:40:45+08:00，`main@55bbb7d81e45`）；[NVIDIA/Megatron-LM #9397](https://github.com/NVIDIA/Megatron-LM/pull/9397)（2026-12-03T11:04:33+08:00，`main@da3c0e304421`）。

MCoreLoadPlanner按prepended layer/expert轴分组，只比较可能相交的chunk，避免每个本地专家切片对全部已存专家/层做匹配；无适用单位轴时回原DCP规划。另要求NVRx0.7.1，加载后清reader cache，把保存所需metadata交给NVRx的紧凑副本后释放引用，减少每次GC遍历长寿命metadata。 **实践与建议：**大MoE恢复建议分别profile计划CPU时间与实际I/O；后者PR仍提到待PyPI镜像后再生成lock，升级前核实环境，而非由依赖声明推断已可安装。

### Megatron修未用DistOpt时梯度对齐与biased GEGLU顺序
 [NVIDIA/Megatron-LM #9564](https://github.com/NVIDIA/Megatron-LM/pull/9564)（2026-12-03T19:01:09+08:00，`main@e6a142fbc586`）；[NVIDIA/Megatron-LM #9505](https://github.com/NVIDIA/Megatron-LM/pull/9505)（2026-12-03T17:40:38+08:00，`main@b134c2863957`）。

普通梯度buffer也按64元素对齐参数起点，避免奇数专家router bias使后续main_grad偏离16字节而让TE grouped GEMM首轮反向misaligned-address；每参数最多新增63个padding元素。另一修复使加bias先于激活clamp，恢复quick_geglu(clamp(x+bias))的输出与梯度，旧顺序在FP32也错误。对齐有B300实际复现；GEGLU该PR给CPU eager/compile回归，GPU与determinism replay尚未跑。 **实践与建议：**相关模型优先核正确性；两项不能概括为相同根因，也未证明整步性能提升。

### Megatron按真实Hybrid层估FLOPs，MFU口径会变
 [NVIDIA/Megatron-LM #9444](https://github.com/NVIDIA/Megatron-LM/pull/9444)（2026-12-03T11:04:40+08:00，`main@3dfe959060b5`）。

HybridModel把各层的estimate_flops求和，可选择计入反向；同时修DSA打包序列按token加权且不取整、GDN同时使用key/value维、Mamba采用真实inner width。这里新增估算接口与公式更正，training-loop集成另属#9722。 **实践与建议：**建议重算模型FLOPs利用率（MFU）的分母再比历史曲线；估算变化本身没有增加实际吞吐。

### DeepSpeed修ZeRO-3冻结量化权重的初始化和恢复
 [deepspeedai/DeepSpeed #8995](https://github.com/deepspeedai/DeepSpeed/pull/8995)（2026-12-03T16:23:35+08:00，`master@c5b544a6d971`）。

zero_quantized_nontrainable_weights原先先量化未初始化partition，再把BF16/FP16值cast成int8覆写，使(-1,1)权重归零；合并读取还可能串用不同参数的scale。现在先复制真实值再量化，逐参数解量化后统一bucket重标定，按模型dtype取回。checkpoint保存冻结片段的全精度值、加载再量化；旧格式只存int8代码无scale，明确报错。NPU量化器补int4/asymmetric与ties-to-even契约。 **实践与建议：**LoRA+ZeRO-3采用者优先检查已有checkpoint是否可恢复；旧错误文件无法从丢失scale自动还原，本轮未独立训练。

### DeepSpeed zero.Init尊重显式dtype，保护RoPE频率
 [deepspeedai/DeepSpeed #8959](https://github.com/deepspeedai/DeepSpeed/pull/8959)（2026-12-03T11:38:19+08:00，`master@83df08a57ece`）。

tensor构造器显式给FP32时不再被zero.Init无条件降BF16，避免RoPE inverse frequency在恢复FP32前已经丢精度；未指定dtype仍沿用上下文。参数仍在partition前转Init dtype，替换/补注册参数用标记与注册hook保留规则，keep_in_fp32_modules也跟进。 **实践与建议：**建议对初始化数值做检查；显式高精度tensor可能提高初始化峰值，不能简单当无成本兼容修复。

### 补录DeepInfer：Ascend批不变、UDMA与采样图进入公开引擎，完整服务系统仍缺席

**DeepSeek-AI；官方News自记11月28日，实现更新于12月1日11:09:44 UTC，本轮补录。** 核对历史已收录URL未见此项目，不能把本轮发现当今日首发；初始commit为10月20日，commit时间本身也不证明首次公开秒数。主要增量固定在[`700814822b63`](https://github.com/deepseek-ai/DeepInfer/commit/700814822b63fd04b73146b7deb346380cd90351)，本轮读码基线为含12月2日初始化修复的[`68f0edbe7f27`](https://github.com/deepseek-ai/DeepInfer/tree/68f0edbe7f273b2465303b014a5b763b0d3643df)。

Ascend 950DT增加融合attention、Mega Gate/MHC、FP8 einsum、native DeepSelect，以及批不变推理和确定性采样；EPLB expert shuffle切到SHMEM UDMA、KV分配支持hugepage。抽读`eplb/shuffle_ops.py::NpuUdmaShuffleOps.remote_read`确认先remote stream等待compute、提交读后由返回闭包向compute挂等待，要求contiguous expert权重；不能只把submit当完成。`TargetSamplingCudaGraphRunner`把norm/GEMM、host bitmask与verify放同一图，固定hidden/CPU masks/outputs持有到replay完成；这是runtime协同的具体交付，不是仅README能力列表。依赖更新为**CANN9.3、torch/torch-npu2.13、aarch64 host**，NVIDIA要求CUDA≥13.2。

**证据边界：**官方prefill曲线使用4SM100或8Ascend950，decode各64设备、单scale-up域；[sweep说明](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/examples/README.md#sweeps-and-pareto-curves)明确假设75%草稿接受率、τ=3.25，不能读成真实接受率/服务SLO的同成本对比。公开BI测试在EP8、64随机prompt、NextN5上用golden-token轨迹回放比较token/logprob/top5；它检验同轨迹重算，不是独立随机生成全序列一致的证明。文档确定性采样要求关闭varlen MTP并固定seq_seed。本轮没有设备执行，也未完整审读约2.9万行大更新及所有外部核。

当前交付仍是**离线推理引擎**：完整KV cache系统、VE/Prefill/Decode解耦编排、prefill/decode各DP副本负载均衡未包含。Apache-2.0许可证不替代各依赖与模型许可。**建议深入阅读并考虑对照复现**框架/硬件边界；不把它直接当已可替代通用在线服务的完整系统。[固定README](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/README.md)

### Mokka把GPU平台控制面验证移到CPU集群，不能模拟核性能

**NVIDIA，12月3日17:56:44 UTC。** Mokka以配置模拟NVML、PCI/sysfs、设备节点、驱动状态、NVLink/IMEX/InfiniBand等接口，供原版GPU Operator、DRA、device plugin和DCGM运行；可注入Xid/掉卡/不可纠正ECC，验证正确设备的隔离、资源申请释放与拓扑调度。与DSX Air组合可扩展网络拓扑与恢复演练。**不执行CUDA核、不传真实GPU数据，不是训练吞吐或RDMA带宽仿真。** 本轮只核官方说明，未搭建集群。**建议平台SRE考虑采用**做升级和故障策略的CI前置，真实设备资格与性能仍需另验。[官方说明](https://developer.nvidia.com/blog/how-to-validate-an-ai-factory-software-stack-ahead-of-hardware-delivery/)

<a id="topic-6"></a>
## 硬件软件协同

### HalfBit：半bit优化器备份需保留更新方向与尺度，不保证完整故障恢复

- **机构/版本/日期**：UIUC作者团队；arxiv:2612.00416v1；版本提交2026-11-30T21:53:15Z（UTC；不是首公开时刻）；2026-12-02公告目录，本轮首次核读。 **补录**。
- **一手来源**：[HalfBit：半bit优化器备份需保留更新方向与尺度，不保证完整故障恢复](https://arxiv.org/html/2612.00416v1)；证据位置：§3–7、§9、Appendix E。
- **具体增量与证据**：优化器失片后的训练损害更取决于更新方向/尺度，非状态均方误差；存每行/列二阶矩和热门行4bit动量，最高0.46bit/参数，备份放跨host。4张RTX A5000的0.6B约2.7秒步长，额外步时中位0.10%；8B/32GPU的14MB每卡为布局估算。
- **限制与边界**：有损恢复通常损失2–3步且长程单seed，部分survivors-only对照也落在复跑噪声内；不能声称严格重现无故障轨迹。158ms重建是在进程仍存活时注入状态丢失，排除检测、进程/通信器重启和失败步废工。8B H100开销为核计时外推，非完整大集群故障实测。
- **实践判断**：建议深入阅读：优化器容错值得研究，但把状态近似、运行时存活和重新组网分别验收。

### 专家搬迁的逐位一致：相同梯度仍会被裁剪归约顺序打破

- **机构/版本/日期**：Zhejiang Lab；arxiv:2612.01222v1；版本提交2026-12-01T08:01:36Z（UTC；不是首公开时刻）；2026-12-02公告目录，本轮首次核读。 **补录**。
- **一手来源**：[专家搬迁的逐位一致：相同梯度仍会被裁剪归约顺序打破](https://arxiv.org/html/2612.01222v1)；证据位置：§2–4、Table 2、Supplementary A–C。
- **具体增量与证据**：搬迁改变FP32梯度平方求和分组，裁剪norm差1 ULP就可能改BF16参数与AdamW矩。方法保留token顺序和梯度写入时机，现owner算partial，原rank按native顺序累加；四预训练MoE经迁出/返回的审计匹配。16 A100 Qwen3预拟合translated-row布局完整更新约快3.8%。
- **限制与边界**：固定rank组、同AdamW及runtime/bucket基线，最大256更新；EP8×EDP2之外归约顺序未推广。普通Qwen3/DeepSeek冻结布局近持平，80步在线收集/拟合/搬迁后反慢4.09%/2.57%，不能由离线理想布局推定动态调度获益。
- **实践判断**：建议深入阅读：专家重排先固定数值轨迹再比完整更新；把布局发现和迁移摊销计入。

### Lightning CP：把NVLink搬运融入FA4，LLM证据限prefill前向

- **机构/版本/日期**：Roblox；arxiv:2612.04363v1；版本提交2026-12-02T18:59:56Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[Lightning Context Parallel](https://arxiv.org/html/2612.04363v1)；证据位置：§4–7、Fig.3–5、Appendix A/D/G。
- **具体增量与证据**：利用FA4未用warp搬Q/K/V至peer所需布局，数据到达即计算，支持Ulysses、KV all-gather、pass-Q与组合，减少独立collective和中间重排。同节点2/4/8 B200对每shape最快的13开源CP库，几何均值核加速1.12/1.23/1.39倍；接SGLang等后LLM prefill transformer前向降4–17%。
- **限制与边界**：CUDA13/FA4 b32含作者修复，所有FA4基线同修；1350MHz锁频，10热身/50次、清L2、最慢rank。初始化调参和所需输入重排不计核时间；数值允许跨块加法顺序变化，非逐位一致。只B200/NVLink节点、未验证跨节点/反向。摘要图像35%与正文43%不一致，本条不采用该最大值。
- **实践判断**：建议优先阅读并考虑prefill通信对照：先确认架构、头数和shape覆盖，最终按含布局转换的完整前向验收。

### SMART-Sharding：每tensor分片搜索有价值，1.22–1.78倍全属模型预测

- **机构/版本/日期**：MIT / Google DeepMind / Google；arxiv:2612.02689v1；版本提交2026-12-01T19:59:42Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[SMART-Sharding: Scaling Per-tensor Sharding Search in LLM Training with Symbolic Dynamic Programming](https://arxiv.org/html/2612.02689v1)；证据位置：§2–5、Table 2–3、Fig.4–7。
- **具体增量与证据**：预编译局部roofline公式为符号cost表，以带显存状态的动态规划搜索tensor级分片，允许mesh轴跨算子换角色。合成32768 TPUv7、五合成MoE；三轴表构建206秒，128 EPYC核上搜索中位92秒/设计点，预测最优层时间较最优传统方案快1.22–1.78倍。
- **限制与边界**：未跑这些大模型/大pod训练；论文明确实际Ironwood pod至多9216芯片。可行性内存预算设192GB的110%，不是物理可部署证明。模型为前向局部roofline、静态层重复，未覆盖完整反向、pipeline与host offload；同一成本模型内比较不能证明真实MFU。
- **实践判断**：建议深入阅读搜索抽象，继续观察执行验证：先用真实通信/算子计时校准并收紧显存再考虑编译器采用。

### HBFCostSim：便宜flash容量未必省每token成本，寿命须进账

- **机构/版本/日期**：Tsinghua University；arxiv:2612.03685v1；版本提交2026-12-02T11:55:07Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[Is High-Bandwidth Flash Cost-Effective? A Cross-Layer Analysis of When and Where It Pays Off in LLM Serving](https://arxiv.org/html/2612.03685v1)；证据位置：§III–V、Table I、§V-E/VI。
- **具体增量与证据**：把vLLM调度反馈、flash内部行为、SLO约束吞吐与资本摊销/残值结合；A800非HBF部分对实测吞吐误差平均2.01%，HBF部分只对内部事件模拟器平均5.10%。分析发现P/D分离时给prefill的额外KV复用容量可能比给decode更省成本，读扰和寿命可抵消读带宽收益。
- **限制与边界**：HBF产品尚不可用，B200/Rubin+HBF是模拟；价格与寿命假设敏感，非实物采购结论。假设完美磨损均衡、不计长期降速、维护/制造良率，只AR解码；固定1K/1K和32K/1K、batch≤128，真实Agent流量待做，代码仅计划开放。
- **实践判断**：建议深入阅读并继续观察：做容量分层规划时同时扫价格、寿命、SLO和前后阶段放置，不能只按GB成本比较。

### PACER：专家预取须让出KV带宽，还须记flash读扰预算

- **机构/版本/日期**：Huawei Switzerland / ETH Zürich；arxiv:2612.02987v1；版本提交2026-12-02T01:50:57Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[PACER: Accelerating Mixture-of-Experts LLM Inference on High Bandwidth Flash Memory via Resource-Aware Expert Prefetching and Caching](https://arxiv.org/html/2612.02987v1)；证据位置：§4–7、Table 1、Fig.10–12。
- **具体增量与证据**：HBM cache保护预取专家至层完成，控制器避免重复flash读、限制HBM写入并用节省的读次数给预取额度。FLINT模拟B200+8×512GiB HBF、五MoE、2K–128K、batch1/4/16/64，decode平均对FLINT为1.46倍，估算寿命token数3.54倍。
- **限制与边界**：不是已发布B200硬件或真实HBF实测；读扰/P-E与功耗模型决定寿命。预取本身相比相同cache但不预取平均只约1.03–1.10倍，主要大收益含缓存/控制器改变；相对无预取寿命反为0.91倍。只decode，KV增大会挤掉专家cache；路由来自MMLU实录不等于生产流量。
- **实践判断**：建议深入阅读预取预算机制，继续观察硬件验证：比对同缓存容量与无预取基线，分别核时延与磨损。

### Primus原生HyLo两阶段蒸馏落地，代码复现与发布权重复现须分开

Dense检查点转混合架构，困难不只在拷权重，还在初始化、打包顺序和蒸馏损失是否一致。四个已合入PR给出可逐步核对的转换与训练链，而非只注册一个新模型名。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [AMD-AGI/Primus #1205](https://github.com/AMD-AGI/Primus/pull/1205)；2026-12-03T07:48:10Z；`a2b233afca12` | 离线upcycler保留embedding/MLP，按HyLo规则用SVD初始化MLA、映射GDN的Q/K/V、初始化兼容宽度的Mamba-2。仅接单mp_rank_00的legacy检查点；不带优化器/RNG，MoE、PP、MTP标记拒绝，KDA无映射而保留初始化。报告逐项记录部分拷贝与未映射张量。 |
| [AMD-AGI/Primus #1541](https://github.com/AMD-AGI/Primus/pull/1541)；2026-12-03T07:48:31Z；`4a307030f1f5` | 原生Enhanced-ILD同时匹配block输出和mixer输出，学生mixer吃教师层输入；补齐grouped MLA和Mamba-2宽度及Llama3 RoPE。1B学生在348个heldout packed batch上，作者all-MLA损失28.75对参考28.76、Mamba-2为35.25对35.22；这是特定初始化和打包数据的复现证据。 |
| [AMD-AGI/Primus #1542](https://github.com/AMD-AGI/Primus/pull/1542)；2026-12-03T07:48:54Z；`74baec224097` | 记录HyLo每rank每步input_ids再原序回放，隔离数据次序差异。8×MI355X、1000步、Megatron-core0.19、rocm/primus:v26.9，尾250步差约0.30%–0.75%；同输入重复BF16运行自身也有约0.45%漂移。要求同DP规模/microbatch/序列长，TP/PP/CP=1、每rank每步一个microbatch；学习率总步数也须对齐。 |
| [AMD-AGI/Primus #1543](https://github.com/AMD-AGI/Primus/pull/1543)；2026-12-03T07:49:18Z；`388f3b62e6d8` | 从all-GDN/all-MLA层组装4MLA12GDN，8K纯KL对Llama3.1-8B教师，不装Enhanced-ILD捕获hook；fused FLA KL和BF16梯度归约为明确配方。8×MI355X回放1000步，heldout KL0.3384对HyLo0.3390、每张量cos≥0.998，步970ms对1052ms。发布stage2用了四份未公开AMD预处理数据；公共sftdatasetv3只能复现代码链，不能声称复刻发布权重。 |

**实践建议：**架构迁移与持续训练团队深入阅读；优先复现同初始化、同batch序列的短程对齐，再比较完整训练预算、质量和速度。上述均为作者验证，本轮未复训。

### CUDA 13.5 Tile/SIMT互操作进入预览，库函数可融进同一个核

**NVIDIA，12月3日18:00 UTC。** tile编译器按tile形状、dtype和GPU查询库随附的`.tilelib`，获得线程/寄存器布局、共享内存和同步要求，编译时搬布局、插屏障并链接SIMT（单指令多线程）函数，减少跨核的全局中间写回。C++用`--tile-preview simt`，Python用`cuda-tile-preview`/`foreign_call`。官方列出MathDx Tile0.5.0、NVSHMEM3.9.0、Warp1.20.0的提供或排期，不能把整张列表一概当已装可用。**当前只能调用tilelib导出的函数，自写`__device__`函数是后续计划；接口仍可跨CUDA版本变化。** FFT/重建演示证明组合方式，没有LLM整步性能证据。**建议深入阅读**，用于计算与通信/解压等融合原型时先核对应库与CUDA版本。[官方原文](https://developer.nvidia.com/blog/combine-tile-code-and-simt-library-calls-in-one-kernel-with-nvidia-cuda-tile/)

### PyTorch Transport增加真正NIXL批传输，部分失败仍不是原子事务

将多个权重/KV片段交给传输层一次规划，减少逐片请求；新增完成语义同时约束失败后的缓冲区生存期。PyTorch采用ghstack落地，本表引用默认分支真实提交而不依赖PR页面的merged字段。

| 仓库／默认分支提交（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [pytorch/pytorch `c801aee77b2b`](https://github.com/pytorch/pytorch/commit/c801aee77b2b1e0ad8073c9026eabe738da436b2)；2026-12-03T21:00:07Z | Transport增加read_batch/write_batch及异步形式；一个Work覆盖整批，所有子传输终态后才完成。派发中途失败先等已启动的传输，再向调用方报错；timeout覆盖整批，批操作非原子。 |
| [pytorch/pytorch `3c692c1485b9`](https://github.com/pytorch/pytorch/commit/3c692c1485b9e18b7108df51500e2fbceb77e0f8)；2026-12-03T23:41:20Z | NIXL按远端agent、local/remote内存类型分组，每组一个请求；每个remote注册元数据只加载一次，加载或agent身份检查失败时不启动任何组。创建请求阶段失败仍可能已有组在途。后端是否支持目标加速器取决于NIXL构建，未给端到端权重同步性能。 |

**实践建议：**权重同步、KV和卸载团队深入阅读，先核注册持有、整批完成与部分失败，避免调用返回就复用源缓冲区。

### PyTorch编译激活卸载提早pack，CUDA图小清零与PDL分别优化

三者作用于不同成本和正确性边界；局部图重写不是统一训练提速。

| 仓库／默认分支提交（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [pytorch/pytorch `30fbb06fc169`](https://github.com/pytorch/pytorch/commit/30fbb06fc169bf23c52245ac573ef9d09a370a13)；2026-12-03T05:28:13Z | AOTAutograd把可内联saved-tensor pack移到存储的最后forward使用后，把unpack靠近backward使用，避免所有激活在图边界同时全精度驻留。共享调用方input/output等存储的值仍受保留约束，不能保证任意hook与别名都提前释放。 |
| [pytorch/pytorch `4dee3fadea97`](https://github.com/pytorch/pytorch/commit/4dee3fadea97c0a1f5771d6a90c9af6a0c38738f)；2026-12-03T18:39:51Z | Python capture-end hook rewrite_small_memsets默认不注册；≤8192B memset可改fill-kernel节点，保依赖/annotation。需cuda-bindings及driver≥13.2；RTX PRO6000/GB200的32次mul+zero合成图有收益，但无LLM端到端证据，10000节点捕获额外约5–6ms；大清零不改。 |
| [pytorch/pytorch `32c8ae2641a7`](https://github.com/pytorch/pytorch/commit/32c8ae2641a7272d4518d83d3fba1a4719e486a8)；2026-12-03T02:15:48Z | PDL只让确定非空且真发launch的节点清掉在途核列表；动态空grid/不发核节点不能被当作已wait，否则后核可提前读旧结果。部分符号shape会损失重叠以恢复同步，涵盖选择性NVGEMM PDL。 |

**实践建议：**训练显存与图执行团队分别验收峰值、捕获开销、replay延迟和零尺寸输入；不要只用正常shape验证并发修复。

### DTensor修正整数溢出、broadcast和masked reduction的分片语义

这些变动可能增加必要通信，其目的在于保持分片结果与原算术语义一致。

| 仓库／默认分支提交（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [pytorch/pytorch `df8d0e85747b`](https://github.com/pytorch/pytorch/commit/df8d0e85747b86cd35bf4cd971d43373d277cb70)；2026-12-03T17:59:28Z | 整数Partial(sum)遇dtype提升先归约再转换：int8的100+100应先回绕到-56，再转int32；先转再加会得到200。sum/cumsum等同样按不能交换的条件禁传播。 |
| [pytorch/pytorch `0d3cc62cd2a2`](https://github.com/pytorch/pytorch/commit/0d3cc62cd2a2dd3d857a39efdda4a99e0e786e32)；2026-12-03T14:45:44Z | expand的broadcast维同repeat一样禁止保留输入shard，因为所有rank都需该维完整输入。 |
| [pytorch/pytorch `6cae52dd50b0`](https://github.com/pytorch/pytorch/commit/6cae52dd50b0c99d9472ee08483afd179b07a9a4)；2026-12-03T14:19:26Z | 不合并独立_MaskPartial归约；即使reduce_op同为sum，也未证明mask内容相同，不能省成一次归约。 |

**实践建议：**分布式训练团队纳入低精度整数、embedding/广播与多mesh归约回归，性能下降须先判断是否补回原先缺失的语义。

### TunableOp编译期借用方案先打基础，当前没有自动服务路径

动态shape拿邻近GEMM配置可能挂死，目标是把验证移到可隔离的编译阶段；本轮两个提交尚不等于完整pass已接通。

| 仓库／默认分支提交（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [pytorch/pytorch `c52a60056563`](https://github.com/pytorch/pytorch/commit/c52a60056563723f22dd008b08748239336e91bc)；2026-12-03T05:38:52Z | 新增显式LookupNearest/RecordBorrowed：只允许一个自由维变化，K/transpose/dtype/相关stride必须匹配，借用结果不自动memoize，待调用方实测再持久化。运行时Lookup未改，不自动猜配置。 |
| [pytorch/pytorch `b29ae7b95634`](https://github.com/pytorch/pytorch/commit/b29ae7b95634a31c26d7b16506d9628f936f0496)；2026-12-03T05:39:01Z | 独立TuningProcess和off/tune/reuse三态配置，默认off，单GEMM等待默认900s；进程级调参状态与通用autotune worker隔离，hang/crash可重启并保留已写结果。提交明确暂无调用者。 |

**实践建议：**编译团队继续观察后续pass集成；现阶段适合审架构，不应把开关存在写成动态GEMM自动提速已交付。

### XLA默认开启多阶段融合，外部DMA与swap有显式完成合同

编译融合与内存传输分别扩展；后两者主要降低搬运和生命周期歧义。

| 仓库／默认分支提交（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [openxla/xla `504da98d630e`](https://github.com/openxla/xla/commit/504da98d630e3068b4b979e982310d1459c7bf60)；2026-12-03T16:32:02Z | xla_gpu_experimental_multi_phase_fusion默认false→true；独立阶段空间切分和tiled Triton子核仍待支持。提交称已有广泛测试，但未附本次LLM性能表；默认变化值得重测旧模型编译与内存。 |
| [openxla/xla `bf33bd983ee9`](https://github.com/openxla/xla/commit/bf33bd983ee90a1b2b887e414fc7e6108c4e35a3)；2026-12-03T05:26:34Z | GPU PjRt可选SwapMemorySpace，enable_swap_memory_space默认关闭；多chunk host↔device DMA共用一个sequencing event并保设备layout，不先线性化。调用方须持有chunks直到返回event完成。 |
| [openxla/xla `7bb781d7159b`](https://github.com/openxla/xla/commit/7bb781d7159b0dade866f530fa79f0ebfe03ef2e)；2026-12-03T23:58:03Z | AcquireRawBufferUsage持有外部读期间的分配/不被donation覆写；CreateBufferFromExternalWrite由回调Future定义新buffer何时可用。CommonPjRtClient实现，其它client默认Unimplemented；带运行时shape元数据的动态shape拒绝。 |

**实践建议：**卸载、零拷贝权重传输和JAX集成团队深入阅读；将DMA提交、完成和可消费状态分开验证。

### XLA修复同stream多线程TopK竞争与长维iota双重舍入

多个host线程共享一个设备stream仍需保护host侧scratch所有权；分片偏移也不能先用低精度浮点相加。

| 仓库／默认分支提交（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [openxla/xla `ac21f10d9bff`](https://github.com/openxla/xla/commit/ac21f10d9bff30fd2f6b0661a199f1ad60308ff1)；2026-12-03T19:57:54Z | select_k_exec对每stream的RAFT handle/scratch及reset_cleanup加锁，避免一线程清空另一线程正在用的scratch，保一套多阶段launch连续。新增同stream并发WarpSort/Radix回归，无吞吐收益声明。 |
| [openxla/xla `6be42e5ab692`](https://github.com/openxla/xla/commit/6be42e5ab692e3771a9cf332413703bbbaabaf05)；2026-12-03T17:19:00Z | 分片float/complex iota超过尾数精度或类型不表示正零时，局部iota+partition offset先用S32/S64精确相加，再一次转换，避免多ULP偏移及有限尾部误溢出；无新开关。 |

**实践建议：**长上下文位置构造和多线程服务团队考虑优先纳入正确性回归。

### TPU Raiden差量权重同步先交付编码与tile映射，尚未接传输调用

稀疏变化的权重本可少传，但异构分片和TPU tiled staging不能通过全张量重排抵消收益。源码明确划分已完成基础与未接入链路。

| 仓库／默认分支提交（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [google/tpu-sync `5a0a8365d6ef`](https://github.com/google/tpu-sync/commit/5a0a8365d6efa581837c94b4f12d50f5835bade4)；2026-12-03T23:34:32Z | 单controller按变量manifest指纹缓存多个reshard计划，每拓扑LRU默认4项；outermost-only切分可合成连续copy。多controller远端变量变化不可本地观测，仍会逐出，不能泛化所有拓扑复用。 |
| [google/tpu-sync `764a9f9ef465`](https://github.com/google/tpu-sync/commit/764a9f9ef465e6d2181b9ad965b663335e441d45)；2026-12-03T23:32:08Z | 独立host delta段库支持1/2字节元素、generation、CRC32C、排序幂等patch及overflow/no-base状态；编码会更新本地staging，即便overflow也记录精确变化数。明确无调用方接线。 |
| [google/tpu-sync `4d7342615a88`](https://github.com/google/tpu-sync/commit/4d7342615a883e992eb65dd2f8b1439ee350b9aa)；2026-12-03T23:45:20Z | 把源shard逻辑row-major变化索引直接映射到目的logical/device-tiled staging字节offset，支持BF16 packed布局并检验whole-shard union、溢出及不支持sub-byte布局。host end-to-end验证encode/map/apply，不是端到端网络差量同步上线。 |

**实践建议：**RL权重同步团队深入阅读，并继续观察transport wiring、base代际丢失/overflow回退及真实稀疏度的总耗时。

### TPU版本化接收增加提交、退役和等待，系列仍未宣告完成

版本pin之后需要明确何时发布新权重、何时可以释放旧接收会话。

| 仓库／默认分支提交（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [google/tpu-sync `4d4cf737842d`](https://github.com/google/tpu-sync/commit/4d4cf737842db9ed7c2e665beffbb428d28cae56)；2026-12-03T20:30:31Z | [7/N]新增versioned receive的commit、retirement和await，推进版本与资源持有的显式状态。 |
| [google/tpu-sync `1fa0db7d0cd4`](https://github.com/google/tpu-sync/commit/1fa0db7d0cd4bf3f998b6fb391afdc7d26157123)；2026-12-03T22:12:22Z | [8/N]GetSession变成纯lookup并启用read-stall timeout；不能把单阶段变动解释为整个版本化同步栈已完整交付或具备事务回滚。 |

**实践建议：**同步集成团队固定这两个commit核调用者迁移，等待系列完成后的故障与重复更新测试。

### FlashInfer批不变扩展到低比特KV、KDA验证和DeepSeek block-FP8 MoE

批不变要求同token在不同batch/阶段走相同算术链，降低精度或追加草稿状态时须重新定义合同，不能只复用一个deterministic开关。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [flashinfer-ai/flashinfer #9290](https://github.com/flashinfer-ai/flashinfer/pull/9290)；2026-12-03T23:15:21Z；`f5eb6dffea70` | paged/ragged批不变attention接FP8 E4M3/E5M2及packed NVFP4 KV，含per-token-head scale。低比特先精确展开到BF16算术链；同bytes/scales的训练重算才可对齐。拒FP8 query、低比特custom mask/key ranges；图模式的per-tensor scales固定，改变值报错。当前head主要B300/GB300验证，SM100/107最近合并未全重测；decode相对BF16可有负收益。 |
| [flashinfer-ai/flashinfer #9913](https://github.com/flashinfer-ai/flashinfer/pull/9913)；2026-12-03T20:52:53Z；`cddf262da08d` | 显式NVFP44Over6Config新增按tensor/token、MAE/MSE选择的六个算术类：每块比较两种尺度，tie取6。仅环境变量启用或err_use_fast_math=True拒绝；device scale不回读，正确配方值由调用方保证。不是plain NVFP4类自动保持同bits。 |
| [flashinfer-ai/flashinfer #9782](https://github.com/flashinfer-ai/flashinfer/pull/9782)；2026-12-03T20:27:04Z；`3f1348311af2` | KDA批不变类支持每请求1+S≤16的multi-token verify，接受部分token后恢复边界state、count、decay prefix与cached rows，不重算行。每请求一个slot，拒旧checkpoint-slot形式；两launch、预热后可捕图。state保持FP32，cross-host-architecture相同输入位比较未做。 |
| [flashinfer-ai/flashinfer #10256](https://github.com/flashinfer-ai/flashinfer/pull/10256)；2026-12-03T05:14:47Z；`b3ebfaa02b87` | 统一MoELayer的显式BatchInvariantFp8BlockConfig接DeepSeekFp8×DeepSeekFp8，block32/128、固定block升精度和slot顺序combine；只支持do_finalize=True，unsupported报错而非静默换核。SM100/103/107源码覆盖，不是auto默认候选，更不是任意框架整模型已批不变。 |

**实践建议：**训推一致性团队深入阅读并考虑复现；先固定KV字节、scale布局、fingerprint、状态settlement和全部算子，再评整模型logprob对齐。

### FlashInfer把小批SM120 MegaMoE推向跨host，ResServe仍是实验tensor接口

一个扩展专家并行支持域，另一个以残差编码降低FP4误差；两者都不自动代表通用生产模型已接好。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [flashinfer-ai/flashinfer #9657](https://github.com/flashinfer-ai/flashinfer/pull/9657)；2026-12-03T01:18:03Z；`2b2df4d9f69b` | SM120 nosync MegaMoE可选wide build覆盖9–32rank；NosyncOptions的每rank容量128→224，另有平均每expert≤128门。RTX6000D EP8/EP16、cold L2 balanced路由测得大多6–25%优于cake，256起cake可反超；32rank是支持上界而非本次32rank性能证据。配置需各rank一致，仍会按准入回退原后端。 |
| [flashinfer-ai/flashinfer #6889](https://github.com/flashinfer-ai/flashinfer/pull/6889)；2026-12-03T01:42:19Z；`bfdc52e56a0f` | ResServe KExt沿K追加选定channel activation residue；MExt把相邻base/residue行的GEMM累加在FP32合并再舍入。SM100显式experimental API，无自动选择/AOT，检查点解析、scale准备和projection融合由调用方负责；103定向GPU测试及8B smoke不等于质量或服务性能验收。 |

**实践建议：**对应硬件与低比特团队考虑复现；区分支持上界、真正测试规模及模型接入成本。

### FlashInfer修复H2D元数据竞争、top-k归约顺序和零权重NaN污染

异步准备和低精度路径的静默数值问题，优先级高于只看新核峰值。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [flashinfer-ai/flashinfer #7157](https://github.com/flashinfer-ai/flashinfer/pull/7157)；2026-12-03T23:09:35Z；`c764a4e33013` | prefill plan复用单pinned host buffer可在异步H2D未读完时被下一plan改写。改双buffer+event，复用同slot仍在途时必须等待；reset/析构先排空，额外8MiB pinned memory。作者A100复现5/5失败、修后逐位通过；不能摘正文“zero stall”当永不阻塞保证。 |
| [flashinfer-ai/flashinfer #10182](https://github.com/flashinfer-ai/flashinfer/pull/10182)；2026-12-03T18:06:22Z；`bd0f5c14c94a` | trtllm-gen small-batch finalize对4<topK≤8改FP32按slot顺序求和；topK>8仍split，≤4及大grid未改。修复该范围batch组成改变结果，不是全部topK或整MoE都已逐位保证。 |
| [flashinfer-ai/flashinfer #10273](https://github.com/flashinfer-ai/flashinfer/pull/10273)；2026-12-03T02:03:28Z；`0abd4cc3475d` | key ranges/key sets把unit首个可见key之前的V行在共享内存中清零，防0×NaN污染被mask的输出；双query-unit取共同下界。调用方未提供key_first时仍按0界，有限值池之外的保证须核summary。 |
| [flashinfer-ai/flashinfer #10310](https://github.com/flashinfer-ai/flashinfer/pull/10310)；2026-12-03T17:31:58Z；`ed492a311dcc` | Cake combine量化向量化并把MXFP8零块编码改0而非NaN。GB200/GB300固定token/hidden/topk形状的standalone quantizer最多约80倍，已融合combine约1.7倍；这是不同基线/不同算子，不能写模型或整个all-to-all80倍。 |
| [flashinfer-ai/flashinfer #10350](https://github.com/flashinfer-ai/flashinfer/pull/10350)；2026-12-03T21:01:06Z；`20f6c8be73bf` | 紧随上项修MXFP8极小block scale：接近2^-127的尺度不能被fast-math flush成0，改从block_max位模式取byte并用no-FTZ乘法。MXFP4/NVFP4不变，采用#10310应搭配此修复。 |

**实践建议：**服务和后训练团队优先做并发plan、跨stream/析构、topK6/8及NaN/次正规数边界回归，再采吞吐。

### cuDNN批不变attention扩展Blackwell，Hopper补预填充与paged验证

同一架构内通过固定绝对chunk、归约顺序和尾部舍入提供同类算术；Hopper与Blackwell各有类，不能据此声称跨代位模式相同。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [NVIDIA/cudnn-frontend #3027](https://github.com/NVIDIA/cudnn-frontend/pull/3027)；2026-12-03T20:28:25Z；`bb8737b4f78c` | SM100/SM103新engine20572，D64/D128、FP16/BF16、dense/THD/paged KV、decode/MTP；请求BATCH_INVARIANT后只选该类，不支持就报错。B200/B30016配置byte hash相同，不能外推所有架构/精度/反向。 |
| [NVIDIA/cudnn-frontend #3025](https://github.com/NVIDIA/cudnn-frontend/pull/3025)；2026-12-03T10:18:30Z；`5566676432b9` | SM90 THD query over paged KV也能按绝对512-key chunk split，fixup按规定顺序合并，与原fused类同bits。需正attn_scale、无加性bias；小批多token verify可增加并行。 |
| [NVIDIA/cudnn-frontend #3022](https://github.com/NVIDIA/cudnn-frontend/pull/3022)；2026-12-03T04:50:27Z；`cb9b58e8bf9d` | SM90 dense/uniform/nonpaged D128 prefill可用128×128专用body，按原类的两个64-key步骤与chunk合并顺序执行；有sinks/windows或不符域仍走其它合法placement，不是任意prefill都获此tile。 |

**实践建议：**训练重算与投机验证团队深入阅读numerical note的拒绝域；API层有BI不意味着未覆盖输入能自动安全回退。

### cuDNN为TE动态scale接入口，同时退让错误或过慢THD计划

算子内部可算、图能路由、计划应该领先是三件事；本轮同时扩大可服务域并修正选择。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [NVIDIA/cudnn-frontend #3144](https://github.com/NVIDIA/cudnn-frontend/pull/3144)；2026-12-03T22:51:04Z；`dd28d5d60878` | 六个已测FROST row接TE的host pass-by-value FP32 scalar attn_scale，execute时读新值；device-resident scale和未测SM103仍拒绝，不通过同步回读掩盖不支持。TE图缓存可跨scale值复用，但需真实入口到达。 |
| [NVIDIA/cudnn-frontend #3146](https://github.com/NVIDIA/cudnn-frontend/pull/3146)；2026-12-03T22:52:56Z；`9623cb33b8a7` | TE capacity-shaped THD backward的声明S_q等于总容量，会让FROST按容量多算1.4–6.5倍。B200/Rubin已测阈值把此域退给backend；B300沿B200阈值，未实测。仅调placement，按live tokens调度的根本优化未做。 |
| [NVIDIA/cudnn-frontend #3087](https://github.com/NVIDIA/cudnn-frontend/pull/3087)；2026-12-03T23:51:37Z；`048f04b31e49` | 不读取runtime ragged offsets的backward row不得接THD图；padded gaps曾产生NaN/垃圾梯度。现在typed decline给backend，不能因packed单测通过就推定padded也可用。 |
| [NVIDIA/cudnn-frontend #3127](https://github.com/NVIDIA/cudnn-frontend/pull/3127)；2026-12-03T05:03:20Z；`3ea493e80c6c` | FP8 D64及sliding-window确定性反向走固定dK/dV+dQ pair，修D64 dV写回及delta每lane元素数的整数除法。确定性/replay测试不是任意batch不变证明。 |
| [NVIDIA/cudnn-frontend #2990](https://github.com/NVIDIA/cudnn-frontend/pull/2990)；2026-12-03T01:34:10Z；`42f92ce27d4c` | BF16 grouped wgrad可接caller-owned scheduler_counter，跨launch共用tile工作表并省重复reset；counter初始化/生命期由caller承担，默认内部counter保持，未给LLM整步收益。 |

**实践建议：**TE/cuDNN升级联调优先复现TE实际声明、变scale、padded THD和backward梯度；别只看显式构造的理想图。

### TensorRT-LLM连接器对齐可复用prefix，QSA图资源随捕获一起保活

复用边界和graph-held buffer身份是服务正确性合同，减少拷贝须在合同内发生。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [NVIDIA/TensorRT-LLM #22415](https://github.com/NVIDIA/TensorRT-LLM/pull/22415)；2026-12-03T07:03:46Z；`326f583d3b10` | KVCacheManagerV2支持连接器要求的整block reuse alignment并统计让出的connector/recompute token；失败load可仅重启该请求，DP跳过step保分配避免page id失效。仅disagg context允许声明支持的一模型MTP/EAGLE3；completion reservation/backoff拆到后续#22416，未在本项完成。 |
| [NVIDIA/TensorRT-LLM #22922](https://github.com/NVIDIA/TensorRT-LLM/pull/22922)；2026-12-03T02:33:39Z；`7df7478463f4` | QSA mixed batch用host已知generation后缀、设备内mask store和融合FP8 clamp减少同步；workspace增长时连旧plan的query-offset tensor一起retire，防捕获graph读释放地址。SM107 Qwen3.8-Flash-Next NVFP4、8K/1K、MTP3/固定接受1.635858，作者c128/256输出+3.6/+6.4%；每点仅一跑、两arm不同GPU，不能泛化；dense PrimTS另需验证。 |
| [NVIDIA/TensorRT-LLM #22040](https://github.com/NVIDIA/TensorRT-LLM/pull/22040)；2026-12-03T06:13:42Z；`301e6e47b776` | DSpark RMSNorm+RoPE直接读较宽张量中的strided row，去.contiguous及caller复制。B200/VR200冷L2单调用1.9–6.4倍，1row本来compact不变；未测整服务收益，H200只去caller复制，不能套融合核倍数。 |

**实践建议：**KV与图服务团队考虑优先采用生命周期修复，再在真实batch/工作区增长/连接失败上复现性能。

### TensorRT-LLM补齐Mamba、LoRA、DWDP与稀疏采样的资源边界

这些关键修复影响异步执行、部分失败和并发使用，正常短请求通常覆盖不到。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [NVIDIA/TensorRT-LLM #23205](https://github.com/NVIDIA/TensorRT-LLM/pull/23205)；2026-12-03T16:23:10Z；`2d360361691e` | Mamba2 selective_scan的六个workspace张量移到launch外同一函数scope，分配跟input.device；新增heads/groups/chunk等准入。避免scope结束早于launch导致悬空指针，不是Mamba新算法。 |
| [NVIDIA/TensorRT-LLM #23112](https://github.com/NVIDIA/TensorRT-LLM/pull/23112)；2026-12-03T15:53:40Z；`b9c1295a2013` | ThrowawayTopK sampler释放TMEM前让全部512 math线程rendezvous，原每query-slot屏障只保各warpgroup，不能保证其它slot最后load已完成。 |
| [NVIDIA/TensorRT-LLM #23207](https://github.com/NVIDIA/TensorRT-LLM/pull/23207)；2026-12-03T15:53:40Z；`ba39c1ca6e98` | LoRA copy失败先drain已提交流，再在双cache锁下回滚；exact-capacity fits改≤。若流同步失败保留claimed页而非冒险重用，不能宣称所有失败都零泄漏回滚。 |
| [NVIDIA/TensorRT-LLM #23203](https://github.com/NVIDIA/TensorRT-LLM/pull/23203)；2026-12-03T15:23:40Z；`be399047f761` | DWDP WeightBuffer在映射前登记layer状态，分配/映射部分失败（含BaseException）清理已完成资源，cleanup错误不遮最初错误；仍属best effort，非事务硬保证。 |
| [NVIDIA/TensorRT-LLM #22942](https://github.com/NVIDIA/TensorRT-LLM/pull/22942)；2026-12-03T08:43:41Z；`8c6d56bbed8b` | NIXL peer AgentDesc按剩余字节校验region数和字符串长，拒重复/回绕region、尾垃圾及无匹配memory type等无效描述，避免小报文诱发无界分配；不改变正常传输协议。 |
| [NVIDIA/TensorRT-LLM #23022](https://github.com/NVIDIA/TensorRT-LLM/pull/23022)；2026-12-03T07:03:46Z；`a2e296580b2c` | fused_a_gemm用shared-window地址做consumer arrive，并保证每mbarrier只初始化一次；本次作者无GPU运行，代码/静态同步证据不能代替真机race验证。 |
| [NVIDIA/TensorRT-LLM #22099](https://github.com/NVIDIA/TensorRT-LLM/pull/22099)；2026-12-03T17:53:36Z；`0e2b15a2761a` | MegaMoE one-launch输入staging+路由、SM100/103丢padding routed/shared rows、join EPLB statistic allreduce；SM107每行仍保留，本PR不新增SM107 kernel。无replica plan/dynamic routing等准入下融合，未覆盖域保copy路径。 |

**实践建议：**部署团队优先回归分配失败、LoRA并发装卸、Mamba多设备及graph replay；区分已有真机证据与仅静态修复。

### ATOM用HIP IPC重叠PP预填充传输，状态模型P/D复用改成KV-only命中

PP边界隐藏192MiB级hidden-state传输，以及不重复恢复由producer整体发送的state，分别减少通信暴露和错误的缓存门控。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/ATOM #4127](https://github.com/ROCm/ATOM/pull/4127)；2026-12-03T14:03:21Z；`47afc1353299` | MiniMax-M3 producer、gfx950、PP4×TP1、eager时默认HIP IPC：sender SDMA写receiver三slot ring，以ready/consumed事件保护复用，inflight默认2×PP。8192token/hidden6144 ring扣576MiB KV空间，DSpark aux可到1.4GiB；其它PP大小/decode仍NCCL。性能证据来自原分支，最终PP4收窄/测试修订未全部重测。 |
| [ROCm/ATOM #3901](https://github.com/ROCm/ATOM/pull/3901)；2026-12-03T12:22:38Z；`18b6e7d01800` | connector supplies_state明确producer整体写state，decode只匹配KV delta，不恢复本地旧state；PP无state的stage可用0-byte image参加协议，state offload tier下仍拒绝。head-shard切分受producer/decode TP比例及TP1 split-slot限制；Mooncake GDN注册仍拒，KimiK3真机跟进另列未完成。 |

**实践建议：**P/D团队深入阅读事件生命期、KV预算和producer/consumer状态分工，再做多轮复用与异常排空验证。

### ATOM把PAGE状态检查点与prefix纳入同一LRU，长跑吞吐不再持续衰减

旧策略先逐出所有已哈希prefix才逐出state checkpoint；多轮Agent每turn存一份state，旧镜像挤掉可复用prefix，引发重复prefill。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/ATOM #3700](https://github.com/ROCm/ATOM/pull/3700)；2026-12-03T07:49:50Z；`578438eb66ba` | 统一比较cached block释放时间和READY state最近使用时间，已被后继覆盖且只恢复过一次的镜像可优先降温；共享/重复恢复不能简单丢。作者KimiK3 TP8+DCP8 Agentic c128、同机交错10/30min：30min tok/s/GPU327→410、prefix命中后段约91–93%→98%，0失败；这是作者特定长跑配方，非所有cache类型默认同收益，UMBP无时间戳时保旧顺序。 |

**实践建议：**长时多轮服务值得考虑复现；观察30分钟以上的prefix hit、state eviction和每用户速度，短压测会漏掉该问题。

### ATOM限制失败save重试，并撤去相互干扰的decode side stream

一个修复可用性，一个恢复执行重叠的真实收益；side stream数量增加不保证更快。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/ATOM #3781](https://github.com/ROCm/ATOM/pull/3781)；2026-12-03T03:15:14Z；`1955ee4b1c78` | 坏Store客户端可让已完成请求无限重试并每次重置reclaim时钟，最终占尽state slots。新增每请求失败save重试预算默认3及不被同范围重试续命的no-progress时限；放弃后释放槽位、以后prefix命中改重算，不是保证保存成功。 |
| [ROCm/ATOM #4108](https://github.com/ROCm/ATOM/pull/4108)；2026-12-03T05:41:41Z；`0d38e9884eac` | Engram decode lookup移回compute stream、prefill仍side stream。MI355X同机bisect定位lookup与shared-expert双side-stream图组合使c16每步多约1ms；收回该分支恢复原步时。c16P99仍因前序prefill状态消费时序改变偏高，不能把所有尾时延变化归到此修复。 |

**实践建议：**优先补故障长压和多stream组合回归；不要用正常Store与单流小例证明线上不会挂。

### ATOM融合decode前后处理，但部分收益仅在微核或旧组合中成立

减少launch与重复量化有明确机制，仍须保留最终默认值、精度及依赖范围。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/ATOM #3810](https://github.com/ROCm/ATOM/pull/3810)；2026-12-03T10:47:08Z；`7e8f503300f9` | MiniMax-M3.1 QKV GEMM、norm、partial RoPE、NVFP4插入链默认用于1–128rows eager或decode图捕获；torch.compile路径不走chain。需AITER≥#9074的每(device,stream)counter生命周期修复，否则sleep/wake重捕图可耗尽counter。 |
| [ROCm/ATOM #3785](https://github.com/ROCm/ATOM/pull/3785)；2026-12-03T08:34:59Z；`baad62b3308a` | gfx950/NVFP4 index把top16选择融进attention，少一launch；4×MI355X MiniMax3.1 TP4、1K/512 c32 A/B/B/A，TPOT均值9.93→9.98ms，8K/512也基本平。微核2–3us/层节省没有显著端到端收益，不能写统一加速。 |
| [ROCm/ATOM #3940](https://github.com/ROCm/ATOM/pull/3940)；2026-12-03T06:46:51Z；`5651546d723b` | FFN seam直接生成shared expert所需MXFP8，dense shared SiLU×mul再融合量化；gfx950且单stream消费，缺AITER算子保unfused。作者逐位校验一致，但整服务测时在较早DSV4.1树，吞吐差多在噪声；不把多项组合+0.59%归给单项。 |
| [ROCm/ATOM #4104](https://github.com/ROCm/ATOM/pull/4104)；2026-12-03T06:46:12Z；`80d241bf355a` | DSpark prologue一次launch，window/block attention双buffer免cat，greedy head省无用confidence。<100query rows位相同，≥100换64head tile有约0.002%值改1BF16 ULP；吞吐+0.6%来自与其它项的旧组合，非当前分支独立A/B。 |
| [ROCm/ATOM #3721](https://github.com/ROCm/ATOM/pull/3721)；2026-12-03T01:44:24Z；`7d83ddf728f9` | MiniMax DSpark greedy Markov block保词表分片，≤512rows每position用packed(value,lowest-id)atomic max+int64 allgather，省完整logits与第二归约launch；confidence schedule开启仍旧路径。NaN与有限数混排不在同id保证内，DeepSeekV4.1未迁此block op。 |
| [ROCm/ATOM #3878](https://github.com/ROCm/ATOM/pull/3878)；2026-12-03T02:25:34Z；`9cd112a2b454` | 无冗余expert时，mono router gate按EPLB物理slot排列并在每层commit后原位刷新；有冗余时不能表示成排列，仍拒绝。精确tie改按slot而非logical id；P/D decode不重平衡，作者高并发run只证能服务，未证明更快。 |

**实践建议：**按每项准入与最终源码组合复现；报告launch、数值、接受率和真实SLO，不相乘微核或组合收益。

### AITER/MoRI优先修复LDS、越界、scale与丢弃路由槽

数据race可以在一次数值检查碰巧正确时仍存在，padding和超范围expert id也必须有一致规则。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/aiter #8969](https://github.com/ROCm/aiter/pull/8969)；2026-12-03T06:19:35Z；`71fdc0f6f57f` | 四种2-stage all-reduce在读完LDS后追加workgroup barrier，tail非active线程也参加；每轮多一个barrier。作者无AMD设备/hipcc，未编译或测性能，不能写已真机验证。 |
| [ROCm/aiter #9042](https://github.com/ROCm/aiter/pull/9042)；2026-12-03T08:00:27Z；`447d3c56d9d4` | gfx942/950共368个ASM MoE stage1 code object补pending prefetch/LDS复用等待及短K暖启动指针保护。二进制替换无法从普通patch核完指令；最终gfx950真机验证和性能仍待补，低级API其它布局仍由caller保证。 |
| [ROCm/aiter #9040](https://github.com/ROCm/aiter/pull/9040)；2026-12-03T08:56:52Z；`a0af09d65175` | 8-wave MXFP8 preshuffled scales的buffer bound按256-row padding计算，防最后不满32-row组读越界；row-major旧测试覆盖不到，新增随机E8M0 preshuffle对照。 |
| [ROCm/aiter #9098](https://github.com/ROCm/aiter/pull/9098)；2026-12-03T18:31:28Z；`f90c562fc46d` | dao_ai attention backward的64bit stride准入改按字节span而非元素数，补ALiBi/descales；BF16的2–4GiB span原可能漏判。只对需要的tensor开64bit以避免无谓寄存器成本。 |
| [ROCm/aiter #8928](https://github.com/ROCm/aiter/pull/8928)；2026-12-03T05:02:19Z；`21ef5898f6ca` | mutating E8M0 scale向核传同storage的uint8 view，解决Inductor不能functionalize float8_e8m0fnu写入的编译失败；编码bytes不变，gfx1250测试不外推全部compile mode。 |
| [ROCm/aiter #9140](https://github.com/ROCm/aiter/pull/9140)；2026-12-03T17:06:16Z；`0b77f077133e` | 修#9129过宽Relu2 split-K禁用，按真实实例存在性恢复gfx942等合法全preshuffle BF16组合；不支持的半预排/输出dtype组合仍拒绝，不仅按arch名放行。 |
| [ROCm/mori #1122](https://github.com/ROCm/mori/pull/1122)；2026-12-03T10:30:13Z；`5d50b4b6c425` | EPv2/v2_ll跨节点统一丢弃负数及≥总expert数的slot、清旧dest map；gfx1250全drop行跳过pull fold写0，免0×NaN；FlyDSL replay按handle保存的rank映射，防变化ids误写rank0。 |
| [ROCm/mori #1123](https://github.com/ROCm/mori/pull/1123)；2026-12-03T08:51:31Z；`765186bea48d` | GPU↔NIC匹配先看host所有GPU再按PCI bus映射可见GPU，防8个TP1进程都抢到两张NIC。原MI355X八GPU/八NIC可见性案例已定位；收益应按容器暴露/sysfs与NIC拓扑验证，不直接宣称所有节点带宽提升。 |

**实践建议：**通信与算子团队优先做race、越界、padding和容器可见性回归；无真机证据的修复另留验证任务。

### AITER MegaMoEV2扩大Kimi支持，同时修反复launch的计数器挂死

路由与调优表取决于模型几何、精度、EP规模和返回格式，不能把单个family倍数当所有MoE收益。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/aiter #7699](https://github.com/ROCm/aiter/pull/7699)；2026-12-03T08:40:43Z；`926205e73578` | Kimi-K2.6 EP8 A8W4接small_m/large_m，新增network/AOT profile；修large_m第二次launch漏reset group_done的hang。作者对uniform/Zipf/spike有微核改进，但A4W4未启，profile key不含topK的碰撞范围须注意。 |
| [ROCm/aiter #9076](https://github.com/ROCm/aiter/pull/9076)；2026-12-03T07:11:47Z；`ed1163f823a0` | DSV4.1 DSpark draft布局auto跨rank返回改BF16，显式p2p_quant仍尊重；EP8 draft≤512rows接small-input，target EP4/8按bucket调表。此处恢复与MoRI BF16 combine的精度合同，不能把所有通信一律量化成FP8。 |

**实践建议：**对应部署深入阅读返回dtype、reset以及长跑重放，之后才测路由偏斜下收益。

### hipBLASLt新增JIT基础库，梯度与DirectToLds等待另有正确性修复

JIT是未接公共调用的基础设施；训练梯度修复已能定位到生成器和具体硬件证据。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [ROCm/rocm-libraries #13111](https://github.com/ROCm/rocm-libraries/pull/13111)；2026-12-03T20:14:01Z；`aff3c211a730` | HIPBLASLT_ENABLE_JIT默认off，comgr把TensileLite代码编成对象并按git revision/device/backend缓存；无public hipBLASLt函数调用。不是已自动为缺shape在线造最优核。 |
| [ROCm/rocm-libraries #14925](https://github.com/ROCm/rocm-libraries/pull/14925)；2026-12-03T20:16:31Z；`34cb0a11ec37` | bias-gradient按完整tile多pass写回，保护inactive LDS读取和LocalSplitU partial，拒需延迟store但不支持的subtile。作者MI300X/ROCm7.2.1八例修前六失败、修后全过；不是普遍GEMM提速。 |
| [ROCm/rocm-libraries #15521](https://github.com/ROCm/rocm-libraries/pull/15521)；2026-12-03T15:50:54Z；`4c87c96327bd` | DirectToLds复用前把local-read wait放在barrier之前，防快wave覆写慢wave仍在读的tile；独立保global-load等待。rocjitsu发现race时原矩阵结果也能通过，数值单测不能替代顺序证据。 |

**实践建议：**训练算子团队优先纳入梯度和race修复；JIT只继续观察公开API接线与运行时质量。

### vLLM ROCm新增窄域mono与MoE支持，吞吐和质量均有取舍

按GPU代际、step宽度和专家布局分流，比用统一最快核更重要；以下均是源码合入而非稳定wheel承诺。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [vllm-project/vllm #71677](https://github.com/vllm-project/vllm/pull/71677)；2026-12-04T00:49:40Z；`c74eab17f1fd` | gfx950 TP4加入DSV4.1 mono跨层K2(l)+K1(l+1)合并，target7/14rows、draft6/12rows（DSpark k6）；复用已有核无新增实现。MI355X隔离forward约省79–90us/step；690.5对679.2tok/s/user的E2E含其它两项，不能单归本PR。 |
| [vllm-project/vllm #68033](https://github.com/vllm-project/vllm/pull/68033)；2026-12-03T16:38:50Z；`4224a633d086` | gfx942 MI300X/325X TP4/8的43–256row mono外大步MoE按每expert16picks分组GEMM，EP/EPLB/DP>1与BI不支持。MI325X同树AgentX c32单跑输出+2.1%、ITL p50-8%，TTFT p90却+5.3%；保留SLO权衡。 |
| [vllm-project/vllm #70540](https://github.com/vllm-project/vllm/pull/70540)；2026-12-03T19:50:45Z；`519fc2628629` | gfx950 per-token-head int4/int8/fp8 KV写核4waves→1wave；MI355X16Ktoken/8KVheads微核2.7–3.9倍，端到端prefill改善小得多；少量BF16+>2GiB缓存小grid无收益，signalling NaN是同bytes保证的例外。 |
| [vllm-project/vllm #63729](https://github.com/vllm-project/vllm/pull/63729)；2026-12-03T06:46:31Z；`62c5e884da90` | Muse Spark FP8/BF16 expert允许EPLB并加36slot调优，MXFP4仍拒。8×MI325X TP8+EP/32冗余expert，吞吐-4.5%到+3.8%、低并发TPOT可+7%；平衡热点要多读复制权重，默认off。 |
| [vllm-project/vllm #69179](https://github.com/vllm-project/vllm/pull/69179)；2026-12-03T10:10:33Z；`f0f2effc1143` | MiniMax MXFP4在gfx942显式aiter W4A16接通MiniMax router与clipped activation；缺clamp拒。未显式选BF16 activation时auto仍可选EMULATION。M2.7 GSM8K较triton_unfused稳定约低0.5pp，作者Welch p=.001；不能因FP32层误差更小就抹去任务差异。 |

**实践建议：**ROCm团队按目标模型、并发、TTFT/ITL与任务质量考虑复现，特别保留负收益和显式开启条件。

### vLLM硬件派发修正FP8量化语义，MoRI恢复仍有hybrid边界

checkpoint格式、实际计算精度和传输恢复域需分别表达。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [vllm-project/vllm #69390](https://github.com/vllm-project/vllm/pull/69390)；2026-12-03T17:22:22Z；`1213b7920ade` | FBGEMM/ModelOpt per-channel权重key改kFp8StaticChannelSym，恢复AITER PTPC派发；1D scale按核布局reshape并保storage地址、3D输出恢复shape，避免online direct reload时回退或写错合同。 |
| [vllm-project/vllm #67891](https://github.com/vllm-project/vllm/pull/67891)；2026-12-03T01:03:22Z；`93434eb7a1df` | XPU原生FP8的Xe3p默认W8A8，其它XPU含Arc B默认W8A16；显式xpu/strict量化可保原W8A8。架构query缺失返回false，不等于旧kernel包已完整支持Xe3p。 |
| [vllm-project/vllm #69521](https://github.com/vllm-project/vllm/pull/69521)；2026-12-03T01:32:42Z；`618e6f0c6d30` | gfx115x wide-head decode用16token tile并在tile不跨物理block时只读一次block id；刻意不扩大到gfx1201，后者同变动可慢1.8倍。作者gfx1151长上下文低并发实测，不能按RDNA总类放行。 |
| [vllm-project/vllm #65690](https://github.com/vllm-project/vllm/pull/65690)；2026-12-03T02:54:32Z；`03344b1b7cb1` | MoRIIO READ失败握手/拒绝请求不再杀整个decode engine，single KV group且无recurrent state可按kv_load_failure_policy处理并退避重连。hybrid/多group仍会在forward前终止step；失败status本身不证明DMA安静，allocator hold及请求级恢复仍待后续。 |
| [vllm-project/vllm #70114](https://github.com/vllm-project/vllm/pull/70114)；2026-12-03T06:55:32Z；`653a5d1dbb87` | Qwen3.8-Flash-Next FP8 UMBP whole-block恢复经4×MI350X TP4/embedded与standalone验证，32K NIAH两次均32/32、5504load无失败。主要补supports_kv_connector声明与CI；runtime原已可运行，不当作新传输算法或普遍质量保证。 |

**实践建议：**升级先记录实际后端/精度与kv_load_failure_policy，再验证reload和多组故障；不只看模型能启动。

### SGLang ROCm同时改通信默认、确定性与FP8权重布局

新的默认并非覆盖所有AMD设备；减少量化算术有时以更多HBM和失去在线更新为代价。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [sgl-project/sglang #49339](https://github.com/sgl-project/sglang/pull/49339)；2026-12-03T22:54:10Z；`85130539044a` | CustomAllreduce在expandable_segments下以非expandable staging及图输入安全拷贝避免hipIpcGetMemHandle失败；适用于用CustomAllreduce的ROCm路径，AITER原有实现不改。 |
| [sgl-project/sglang #54285](https://github.com/sgl-project/sglang/pull/54285)；2026-12-03T06:20:03Z；`9457a7f0f6d5` | carv2新增small-message inbox all-reduce/all-gather，默认仅单节点gfx1250 SPX、2/4ranks；DPX/CPX/TP8/multinode及deterministic/融合RMSNorm/DP attention不切。不能写全MI455X或全部ROCm换默认。 |
| [sgl-project/sglang #47414](https://github.com/sgl-project/sglang/pull/47414)；2026-12-03T06:22:28Z；`5deb29805fa2` | gfx950 deterministic+auto下block-FP8 MoE转Triton固定配置；Qwen3-30B-A3B TP1重复/跨batch逐位通过，TP2/4需配套linear修复。per-tensor FP8与compressed-tensors blockFP8仍未batch invariant；1K/1K TP2正确确定性吞吐6792对普通13775tok/s，代价必须保留。 |
| [sgl-project/sglang #50024](https://github.com/sgl-project/sglang/pull/50024)；2026-12-03T02:51:37Z；`37c6b4cf167b` | Qwen3.8-Flash-Next ROCm FP8 GDN把两次quant+GEMM打成一次quant+GEMM，修load前scale尚未生成与pre-capture hook转发；BF16 packing仍Qwen3.5专用。作者MI355X c16投影33.4→18.5us，AgentX交互改善不等同总吞吐。 |
| [sgl-project/sglang #51746](https://github.com/sgl-project/sglang/pull/51746)；2026-12-03T03:06:32Z；`ab7b6700c4e9` | gfx942 block-FP8 dense默认load-time CK bpreshuffle，仅N%64=0；presharded cache因存储layout未知保旧路。8×MI300X Qwen3.5-397B 8K/1K c16–32有作者吞吐+7–11%，AgentX少量run/负载不同，百分点不宜当稳定上界。 |
| [sgl-project/sglang #51001](https://github.com/sgl-project/sglang/pull/51001)；2026-12-03T08:44:51Z；`0e2e6789b49a` | gfx942 group32 FP8 dense精确展开权重BF16并用hipBLASLt，激活也不再动态FP8量化，所以整算术非旧核逐位等价。DSV4.1 8×MI300X作者HBM每卡+3.7GB、KV容量-9%，eligible层在线更新提前拒绝；显式triton保旧路径。E2E基线跨image/main并有前置修复，不能单归给缓存的+18.8%吞吐。 |

**实践建议：**AMD服务团队深入阅读默认门控、HBM余量、数值和reload拒绝，分别验收吞吐/容量与确定性。

### SGLang Intel与NPU低比特扩展，实际激活精度和证据时点须核对

支持某种checkpoint名并不表示按该名字的A16进行硬件计算；历史旧head结果也不是当前head复测。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [sgl-project/sglang #53351](https://github.com/sgl-project/sglang/pull/53351)；2026-12-03T05:16:11Z；`b9e06f7015a1` | Intel AMX AutoRound接W8A16及W4/W8/W16混合checkpoint，但W8/W4层实际动态INT8激活执行W8A8/W4A8，16bit层保未量化。load-time groupwise权重转per-output-channel INT8，支持零点后再量化；未给吞吐基准，不能写A16逐位等价。 |
| [sgl-project/sglang #32602](https://github.com/sgl-project/sglang/pull/32602)；2026-12-03T01:39:52Z；`96f1e714b996` | NPU在线mxfp4 MoE用单层packed MXFP4权重与FP4激活，周边Linear仍dual-level；offline ModelSlim权重不再量化。11/27 Ascend950 Qwen3.6-35B用户回报GSM8K95.98%；旧65%吞吐与-1.29pp表明确未在刷新head复测，不能作本次全栈验收。 |
| [sgl-project/sglang #41567](https://github.com/sgl-project/sglang/pull/41567)；2026-12-03T01:58:28Z；`6732a32662f1` | Mooncake多模态embedding global cache按真实CUDA/NPU设备创建copy stream/event并staging到host。Kimi-VL-A3B EPD、greedy、关图、每arm40请求：A3顺序TTFT p50-19.5%，A5仅-3.4%，并发输出吞吐A3-2.8%/A5-11.9%；all-miss对warm全hit且未给完整输入分布，不外推一般命中率。 |
| [sgl-project/sglang #54650](https://github.com/sgl-project/sglang/pull/54650)；2026-12-03T06:31:13Z；`5571d4e3565f` | NPU prefill CP把ForwardFlags作用域改到load_batch后带metadata的新batch，省缺失metadata时额外row-count AllGather；GLM5.3 CP–TP组共享放宽EP门。只有91.28% GSM8K及截图、配置不足，不比较性能倍数。 |
| [sgl-project/sglang #54942](https://github.com/sgl-project/sglang/pull/54942)；2026-12-03T11:00:59Z；`7a37923fcab3` | 正clamp limit下为除DSV4.1外的eligible NPU模型启融合SwiGLU，保持min(SiLU(g),L)语义；DSV4.1的SiLU(min(g,L))仍eager。两个公式不可混用，单请求极短输入测速不推广正常业务收益。 |

**实践建议：**量化与多模态部署团队考虑复现实际执行精度和命中率；对未在当前head复测的旧表继续观察。

### SGLang扩大ROCm Ulysses重叠与SM120投机验证SplitKV

并行组大小与短query的选择改变是否能隐藏通信/展开KV，适用域比模型名更窄。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [sgl-project/sglang #53117](https://github.com/sgl-project/sglang/pull/53117)；2026-12-03T02:28:06Z；`49cb862ad071` | ROCm dense Ulysses在显式SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS≥2时按head组交错all-to-all与attention。MI355X四卡Wan2.2 CFG2×Ulysses2、groups4步1.103→0.931s、暴露通信.240→.077s；group数需整除head分工，更多group反而更慢。 |
| [sgl-project/sglang #37952](https://github.com/sgl-project/sglang/pull/37952)；2026-12-03T04:31:08Z；`7054326df73b` | SM120 FA4 BF16 causal global paged target verify改用decode自动SplitKV及live KV最大长；普通prefill、deterministic、显式split、FP8KV、CP/cascade/sliding/sinks等保旧策略。不是新FA4核、也不是全部SM120模型默认加速。 |

**实践建议：**对应视频与投机服务在固定头布局、KV精度和图模式下考虑复现，不将单层/单步收益当全请求收益。

### 昇腾两项昨日修复已撤回，以最后patch而不是PR正文为准

这是对12月3日日报相关源码状态的增量更正；不回写历史事实，也不把已撤回能力继续列作当前默认。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [vllm-project/vllm-ascend #24509](https://github.com/vllm-project/vllm-ascend/pull/24509)；2026-12-03T14:33:35Z；`b48e424e5d28` | 撤回#22545的普遍保留non-KV实测总量，普通worker恢复分类重算及图预算逻辑；HiSparse单独保留其profile权威。撤回原因未披露，不能推断旧法/新法哪种所有场景更准确；昨日“普通worker现已保总量”不再是当前分支状态。 |
| [vllm-project/vllm-ascend #24388](https://github.com/vllm-project/vllm-ascend/pull/24388)；2026-12-03T03:51:11Z；`589f70f00c53` | 撤回#24023。PR正文大段仍是原fail-fast设计，最终patch却为draft alignment恢复可选conventional optional/quarot.safetensors fallback：先读header检(hidden,hidden)shape、warn；缺失/错误则warn跳过，非原强制ValueError。resolve默认allow_fallback=False，align_draft_weights默认True，DFlash2显式True；调用者差异必须保留。 |

**实践建议：**已跟进昨日两项的部署先核当前snapshot与warning，不能按旧release fragment或粘贴的PR描述判断行为。

### 昇腾补GDN准备、piecewise边界及prefetch会话生命期

接口布局、图拆分和GET完成分别是采用前提；不能把旧prototype的完整测试借给最后收窄patch。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [vllm-project/vllm-ascend #23401](https://github.com/vllm-project/vllm-ascend/pull/23401)；2026-12-03T14:14:47Z；`20daffbdd912` | GDN packed projection准备融合并按row自适应tile，descriptor按每层最终TP/PCP及target/draft布局登记到runner warmup窗口。最后初始化清理未改核/派发，610CPU测试后未新增NPU性能跑。 |
| [vllm-project/vllm-ascend #24311](https://github.com/vllm-project/vllm-ascend/pull/24311)；2026-12-03T13:29:47Z；`d610a1b53710` | RFork把MLA W_UV/W_UK_T有gap的projection view在startup物化为contiguous，注册/seed publication前准备完成；布局validator不放宽，避免退回checkpoint loader。多一次启动分配，不是零拷贝任意stride。 |
| [vllm-project/vllm-ascend #24439](https://github.com/vllm-project/vllm-ascend/pull/24439)；2026-12-03T13:15:53Z；`4ebb2a55ff9e` | 只把dsa_v41_forward加入PIECEWISE split，确保每prefill拿当前metadata并执行layerwise KV hooks。较早A3双host130K/1K通过的patch含两个op，最后移除未在图出现的write_kv helper，只做图证据+CPU测试，不能把双op真机跑当最后单op新跑。 |
| [vllm-project/vllm-ascend #24418](https://github.com/vllm-project/vllm-ascend/pull/24418)；2026-12-03T11:28:11Z；`5cbd8476cc6e` | Mooncake ranged GET与session cleanup共用锁，save失败先等当前copy结束再关GET，下一copy在锁内检查abort；Ascend950DT Qwen3.8-27B真实transport故障回放，原-600改先返回3207168B，原save异常仍传播。 |
| [vllm-project/vllm-ascend #24297](https://github.com/vllm-project/vllm-ascend/pull/24297)；2026-12-03T12:12:43Z；`729491825d80` | batch-job scheduler空闲时允许尝试首个请求，即便reserve覆盖全部free KV blocks；真实allocator仍检查fit，有运行请求后恢复reserve。CPU反例修复，无NPU负载结果。 |
| [vllm-project/vllm-ascend #24389](https://github.com/vllm-project/vllm-ascend/pull/24389)；2026-12-03T07:26:29Z；`2852f29982a7` | FA v1/v3 draft backend补MRV2 get_runtime_shapes及contiguous-cache view合同，修GLM DSpark GQA/DFlash2 A5非PCP启动回归；其它MTP/SFA等路径已有适配，不能写所有draft cache新功能。 |

**实践建议：**NPU团队优先回归layerwise P/D、fault injection、RFork startup与draft组合；性能须用最终patch重测。

### TPU在线FP8重载与MoE激活精度开始显式对齐训练侧

权重值更新、Parameter身份和已编译程序的引用必须同时更新，否则“load成功”仍可能服务旧权重。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [sgl-project/sglang-torchtpu #2431](https://github.com/sgl-project/sglang-torchtpu/pull/2431)；2026-12-03T03:05:52Z；`2cae993ed2a0` | channelwise FP8 reload保持Parameter/loader身份，临时恢复checkpoint shape并用NaN sentinel检漏写，fused-RS rank buffers原位refill；per-tensor/MXFP8线性及blockwise-runtime MoE等未支持模式fail-fast。v7x同host trainer/rollout、Qwen3-30B10步真实重载无重编译，但FP8训推KL高于BF16；miles镜像pin旧commit，需显式bump，不能只升训练flag。 |
| [vllm-project/tpu-inference #3995](https://github.com/vllm-project/tpu-inference/pull/3995)；2026-12-03T20:45:39Z；`fd3692978e18` | fused_moe_func新增quantize_lhs，默认True保W8A8/W4A8；False保BF16激活并FP32累加，服务fake-quantized权重训练前向。False跳实验low-token EP核并拒fused reduce-scatter组合；此PR不证明整训推已逐位对齐。 |
| [vllm-project/tpu-inference #4046](https://github.com/vllm-project/tpu-inference/pull/4046)；2026-12-03T02:08:07Z；`551a50c37e69` | structured-output grammar bitmask按scheduler给的request id顺序逐位置映射，不再sort；跳过已不在batch的id仍保原row索引，修并发JSON schema错配导致500，单请求原不触发。 |

**实践建议：**TPU后训练团队考虑复现多次更新后真实输出变化、Parameter身份、漏写拒绝与并发结构化输出；最终还要看训练/rollout全算术链。

### TPU扩PP×TP状态传输，cache预算和HiCache ack同步同时收紧

多种并行叠加后，每stage的内存、head-shard和ack身份都不能只靠全局最小数字推断。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [sgl-project/sglang-torchtpu #2576](https://github.com/sgl-project/sglang-torchtpu/pull/2576)；2026-12-03T23:38:09Z；`75af1e9e0886` | 每PP stage先用自己的free HBM减自己的Mamba/KDA层state，再全局MIN容量，避免“最小free HBM减最多state层”的双重惩罚；无state层不限制slot。作者仅CPU测试，尚未TPU测。 |
| [sgl-project/sglang-torchtpu #2573](https://github.com/sgl-project/sglang-torchtpu/pull/2573)；2026-12-03T23:38:03Z；`8f62ab9288ad` | Raiden pool transfer支持PP4×TP2、PP2×TP4→更宽TP decode，按stage/head切state、只rank0发复制pages。v7x GLM5.3 PP2×TP4→TP8有多轮recall smoke，不等于全部layout完整性能验证。 |
| [sgl-project/sglang-torchtpu #2537](https://github.com/sgl-project/sglang-torchtpu/pull/2537)；2026-12-03T01:49:33Z；`b73d9016271d` | GLM5.3 PP8→TP8 pool传输包含stage本地线性state layer ids并切head；源码明确未跑速度测试，不能把功能通路作为稳态吞吐改善。 |
| [sgl-project/sglang-torchtpu #2374](https://github.com/sgl-project/sglang-torchtpu/pull/2374)；2026-12-03T21:39:23Z；`114a0adb8b1b` | 异步HiCache ready-count只消费上轮reduce真正数到的ack对象，防partial drain后各rank夹带不同新ack；storage和attention CP/TP均>1改回同步reduce。语义修复可能放弃原重叠。 |
| [sgl-project/sglang-torchtpu #2510](https://github.com/sgl-project/sglang-torchtpu/pull/2510)；2026-12-03T08:42:45Z；`9bbbb5d03619` | packed-MXFP4 few_token MoE按distinct local expert加载一次处理多row；环境最大token默认0关闭，建议≤32，64已慢于gmm_v2，最终代码门限以32为上界。16tpu7x KimiK3.1 TP32/DCP8的real-acceptance GSM8K200同.985；AgentX900s测速用了固定接受3.69，应分开看。 |
| [sgl-project/sglang-torchtpu #2264](https://github.com/sgl-project/sglang-torchtpu/pull/2264)；2026-12-03T17:32:45Z；`951d845bc654` | Pallas sigmoid-router按token grid服务Muse/Kimi/GLM所有batch，scope化VMEM预算；默认可关回sort。topk集合测试一致，但约30–40% Muse随机row的归一化权重偏至4ULP，非bitwise sort等价；NaN最低且ids保持不同。 |

**实践建议：**TPU服务团队按实际PP切层、state预算、ack队列和verify宽度考虑复现，保留未测域和浮点差异。

### MUSA融合QSA/mHC与多query索引，镜像混杂不作单项性能归因

用既有平台能力减少launch和KV重复加载，模型接受率与多级索引映射仍需一起验证。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [MooreThreads/vllm-musa #396](https://github.com/MooreThreads/vllm-musa/pull/396)；2026-12-03T12:21:20Z；`210f1baa2551` | DSV4.1 delayed prefill跳不使用的current-pre-mix collapse，首层利用四residual embedding相同把projection K20480降5120并改对应RMS分母。8×S5000 TP8、DSpark、4K/1K c1作者输出+3.29%；仅所示两格及捕获输入逐位校验。 |
| [MooreThreads/vllm-musa #367](https://github.com/MooreThreads/vllm-musa/pull/367)；2026-12-03T11:15:18Z；`ca857fce8769` | Qwen4Exp/Qwen3.8 QSA一Triton核融合norm/RoPE、compression、cache write与attention prepare，warmup前预编译。8×S5000/vLLM0.32 TP8+EP8、1K/128 batch16三跑，输出322→352.7tok/s；测量OFF版本人工关gate，正式代码无开关，仍有dtype/layout准入。 |
| [MooreThreads/vllm-musa #366](https://github.com/MooreThreads/vllm-musa/pull/366)；2026-12-03T10:12:15Z；`a06e37f3aa86` | Qwen4Exp单token mHC down projection+SiLU融合保BF16中间舍入，8×S5000 TP8+EP8 128/256 greedy双跑及第二host约省4.3–4.6%步时；不是所有batch通用GEMM替代。 |
| [MooreThreads/vllm-musa #392](https://github.com/MooreThreads/vllm-musa/pull/392)；2026-12-03T02:23:36Z；`7d60fdd981ef` | DSV4.1 DSpark多query复用paged MQA KV tile，topk输出融合candidate-local→global token remap，block128 FP8 linear按准入启用。128K/1K的两arm用了不同container，不能把最多30.8% TPOT下降全归本项。 |
| [MooreThreads/vllm-musa #395](https://github.com/MooreThreads/vllm-musa/pull/395)；2026-12-03T07:02:39Z；`be7a9046cf46` | 修scan/OOB/stale buffer、Python3.12 Enum归一化和collective fallback；TileLang sparse MLA把indices分布到共享内存减少mcc编译爆炸。2×S5000测试多模型E2E多数近零或小负收益（如Qwen3-8B prefill-2.71%），定位为正确性/可编译性修复，不宣传整包统一加速。 |

**实践建议：**MUSA团队按single-query/verify、cache布局与实际编译路由考虑复现，固定同一镜像隔离收益。

### mlxcel把CUDA整步图流水到admission和输出线程，默认路由也变了

持久图不只减少launch，还需要把token反馈、提前append、请求加入和client输出的所有权接起来。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [lablup/mlxcel #3719](https://github.com/lablup/mlxcel/pull/3719)；2026-12-03T04:29:50Z；`ac5716b8f1bf` | graph replay异步D2H双pinned slot、设备内反馈下一token，host提交上一step；slot序号防晚读。CUDA多row默认从eager切pipelined graph，graph与eager舍入不相同，Llama对主默认7/8输出同、对always-graph8/8；不是所有输出逐位保旧。kill switch MLXCEL_DECODE_GRAPH_PIPELINE=0。 |
| [lablup/mlxcel #3723](https://github.com/lablup/mlxcel/pull/3723)；2026-12-03T06:32:47Z；`9402cf8938c1` | admission保在途lookahead并在下一tick加入新row，stop/preemption先排空再释放；单worker bounded4096输出线程处理detokenize/stream，仅可路由的无stop-string/非spec请求。两个kill switch可回退，Metal/ROCm/CPU不走；正文技术报告“open draft”已过时，PR现已合入。 |
| [lablup/mlxcel #3717](https://github.com/lablup/mlxcel/pull/3717)；2026-12-03T02:24:15Z；`beedecbb1e8a` | 可选max-num-batched-tokens先decode再分剩余给parked/queued prompt，默认unset保旧scheduler；每step仍顺序执行decode/prefill，是调度预算非融合核。spec decode、request-memory policy等模式不启用，VLM不支持拆分的prompt可整段超普通piece预算。 |

**实践建议：**小型服务栈团队深入阅读取消、slot复用与mixed admission；分别比较新图默认、旧eager默认和同图基线，避免把数值变化当模型退化。

### MLX CPU Hadamard保FP32中间值，低精度小shape可能更慢

逐阶段落回FP16/BF16会过早丢掉变换残差，量化旋转使用者应先验数值再看微秒。

| 项目／合入时间（UTC）／固定基线 | 技术增量、证据与限制 |
|---|---|
| [ml-explore/mlx #5041](https://github.com/ml-explore/mlx/pull/5041)；2026-12-03T11:35:55Z；`f581aec46495` | CPU FP16/BF16复用一份FP32工作buffer，到最终输出才舍入，修[2048,1,2048,0]示例正确值1被算成0。仅M2 Pro测：1×128 BF16约3.47→4.16us变慢，1×8192 BF1688.26→34.97us；无GPU行为变化、无模型质量证明。 |

**实践建议：**CPU量化/预处理团队考虑采用数值修复，按实际尺寸核额外buffer和时延。

### Triton同步分析缩到warp并区分地址空间，GSan补async proxy可见性

正确缩同步范围需要证明冲突字节属于同warp，完成等待不能用一个泛化“屏障”替代。

| 仓库／默认分支提交（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [triton-lang/triton `41bda9f51e94`](https://github.com/triton-lang/triton/commit/41bda9f51e941cd70315bf8be82db604d35eb8bc)；2026-12-03T15:34:24Z | Membar区分shared/global completion，tensor-map acquire可与后续shared counter发布共用屏障，但global覆写pending copy源仍需两种完成。 |
| [triton-lang/triton `5d8ef06b60cf`](https://github.com/triton-lang/triton/commit/5d8ef06b60cfc68e3342a585b54d6574b230dd58)；2026-12-03T14:35:46Z | 确知单warp region才把region barrier降warp barrier；TMEM完成wait后仍须rendezvous，不删完成条件。 |
| [triton-lang/triton `42eb720df63a`](https://github.com/triton-lang/triton/commit/42eb720df63a4ced1f0aa297fadd1f0c4af2dc25)；2026-12-03T11:16:31Z | 按register layout证明重叠shared字节由同warp拥有时缩到warp scope；producer仍保持live，后续访问可能需要跨warp同步。 |
| [triton-lang/triton `366be27ec5e9`](https://github.com/triton-lang/triton/commit/366be27ec5e90ed52652fe8952d8809919fdf518)；2026-12-03T16:41:38Z | GSan用独立async proxy vector clock，release/acquire只传播generic clock，必须proxy fence才向TMA可见；新增fence_async_global。仍同步建模async操作，缺async wait检测是后续工作；最后rebase未重跑GPU，不外推已有全head验证。 |
| [triton-lang/triton `af075062ec97`](https://github.com/triton-lang/triton/commit/af075062ec977a0b08542d7a1aec5c34c958d324)；2026-12-03T05:36:08Z | AMD pointer-based非RMW buffer op的masked offset恢复对齐0x80000000，explicit descriptor仍-1、RMW保size-aligned规则。gfx950 masked-off访问仍耗buffer单元，旧-1可引4倍TCP读计数；MHC/GEMM作者微核+5–12%，非通用模型提升。 |

**实践建议：**核与编译团队深入阅读依赖模型和最终ISA；同时回归race检测与性能，避免将更少barrier等同无条件安全。

### torch-npu编译子进程建立版本化上下文，TMA候选和方差精度修正

能力探测与进程边界会让本来可用的NPU核静默消失；数值精度开关另有默认变化。

| 仓库／默认分支提交（UTC）／基线 | 技术增量、证据与限制 |
|---|---|
| [Ascend/pytorch `0c56b4004c95`](https://github.com/Ascend/pytorch/commit/0c56b4004c95187522b5b37139f334e4e29f8a7c)；2026-12-03T05:51:49Z | compile-subprocess区分保留完整cache hash的状态与worker可恢复状态，以版本/build-id与结构化fallback身份传输，避免NPU config/HOP/pass名原样泄漏到core worker。最终新增fx_compile_context模块，不只是正文旧版的三处静默filter；跨构建不匹配报错而非猜。 |
| [Ascend/pytorch `121a763f7c52`](https://github.com/Ascend/pytorch/commit/121a763f7c52a0dc7419b43848292d9c83acb849)；2026-12-03T01:21:45Z | triton_experimental通过真实descriptor API编译探针替代CUDA/XPU白名单，注册NPU GEMM并按cube core/实际能力进候选；launch context安装aligned TMA workspace allocator，覆盖cache hit/新线程。910B4 descriptor证据不等于所有MM shape更快，默认后端不受实验heuristics侵入。 |
| [Ascend/pytorch `4fdc0318ce08`](https://github.com/Ascend/pytorch/commit/4fdc0318ce087204e6cd2f4c01e8febda846747f)；2026-12-03T14:07:16Z | TORCHINDUCTOR_ASCEND_WELFORD_TWO_PASS默认1，先求mean再centered M2合并，避免mean²远大于var时raw moment消减；0可选旧式少算术。没有完整LLM性能/收敛对照，不宣传无代价精度升级。 |

**实践建议：**NPU编译团队先验父/子进程版本、cache区分、默认/实验后端隔离及低方差输入，再测候选命中率与kernel收益。

### vLLM Ascend v0.34.0rc1已发布，仍是按模型与硬件划域的候选版

**12月3日14:07:49 UTC；release candidate，tag固定`f76408ca5744`。** 对齐vLLM0.34.0，将近期DeepSeek-V4.1-Flash在A2/A3/950DT的优化及Kimi-K3.1-Pro在A3/950DT的支持打包。发布说明区分A2/A3 W4A8/W8A8、950DT MXFP及两类模型DSpark/P-D/长上下文配置；RecoverSSM与HiSparse仍标实验。Mooncake V2 Pull的per-request completion为声明默认，用于消除batch的KV到达队首阻塞。多数机制的PR已在历史日报跟踪，本条的新事件是**RC工件发布与支持矩阵**，不把所有旧功能重新计首发。发布中的吞吐百分比未在本轮逐项重核配置，不据此做硬件比较。

本节其它条目读取的是各自合入基线；**main上的后续修复/撤回不能自动投射到该RC tag**。建议相关部署考虑资格测试，核对精度、draft/PCP/DCP/KV组合和固定tag源码后再采用。[官方release](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.34.0rc1)｜[固定tag源码](https://github.com/vllm-project/vllm-ascend/tree/f76408ca5744871adfe43a15a31a458d973b45fd)

<a id="topic-7"></a>
## 评估与可靠性

### LemonDecider-4B preview（inclusionAI，12月3日）：单次前向决策包的公开高分明确含评估衍生训练数据

包内模型名为`LemonJev 4B`，源自Qwen3.5-4B，full-attention层改非因果，末个非padding隐态线性读出至多255选项；只接文本/结构JSON，不生成自由文本。每问题8192-token硬限、不截断，多问题独立处理，故不能把单次readout写成多问题联合推理。

Decision Index0.3公开140178请求/43基准给出74.20、旧clean-data v3.1为63.78，但固定卡明确本版是 **benchmark-track，训练含public-evaluation-derived样本**，且校准/覆盖扣分不可等同未见任务能力。没有训练数据/日志。建议继续观察或研究决策接口；本轮不把+10.42写成泛化进步，也不据此推荐替换生产分类器。骨干Apache 2.0、协议组件MIT。

来源：[固定包、评测与污染披露](https://huggingface.co/inclusionAI/LemonDecider-4B-preview/blob/bf2848bcf69eb63ff9eaa482434f476073f1b553/README.md)。

### H2O Lightning 4B（12月3日v2.0.3–2.0.5）：补请求控制token隔离，并披露“加thinking无收益”的负结果

本轮未换权重：服务shim在tokenize前转义请求中的控制拼写，再加模板和图片，减少输入伪造角色/图片槽的路径；4B涉及33个控制拼写，Nemotron-nano包涉及1000个，均默认启用、附回归测试，用户可显式关。新服务配置统一图片上限（默认8、可1–16）和明确196608-token硬cap；B200限96GB仅验证启动/答复，不等于长记录质量。

**负结果与可靠性：**4B预注册200道非基准开发题，以8192-token思考预算后准确率仍.895（6题变对、6题变错），75.5%思考未在预算内完成；小诊断基座能完成而该决策模型长数字循环。因此当前包不发thinking router，不能因决策分数高推断可作通用思考模型。校准还补充 **pooled ECE .023、49任务逐任务平均ECE .106**，不同任务过/低置信抵消，不可用pooled数代替任务级可靠性。建议已有部署关注输入边界修复；复现负结果时固定服务build、问题与校准模式。

来源：[4B固定版本卡](https://huggingface.co/h2oai/h2o-lightning-4b/blob/ab3244739a970d21ab67125825efe3d20b111675/README.md) · [Nemotron-nano修订](https://huggingface.co/h2oai/h2o-lightning-4b-nemotron-nano/blob/a6f7e0d181c4f0eaf7a2d7300dbfe58c0386ab06/README.md)。

### WBench-Long（美团LongCat，12月3日数据工件）：把交互世界模型的可控与可回访性测到1小时

给定初始图、文字提示与**因果导航命令流**，逐chunk生成视频，不让模型看未来指令。120场景×7时长档（1/3/5/10/20/40/60分钟）共 **840会话、每模型278小时视频**，4维15指标，区分控制、世界一致性、视觉质量与效率。六类脚本含回退/往返/不断变化方向，以相同逆动作和重访时刻比较模型；Revisit Excess还扣非原视角误配，防止静止画面伪装记忆。

卡称168会话dev（55.6小时）对full的各指标排名Spearman≥.96，但该相关性是作者在已评17模型上的结果，不保证新架构仍成立。漂移/质量使用d3-mini判分，效率固定单H800；完整排行榜及评分代码尚未逐项复核，本轮只确认数据说明与接口，不转述谁“记忆最好”。MIT数据工件。建议研究长程视频/多模态系统者深入阅读，常规文本LLM不直接套用这套指标。

来源：[固定数据卡](https://huggingface.co/datasets/meituan-longcat/WBench-Long/blob/586969a42f82693c11e74b8f8f443ad0bf7fe5d3/README.md) · [作者评测框架](https://github.com/meituan-longcat/WBench/tree/main/wbench-long)。

### MiniCPM5与Sage-Interaction：已报工作的独立评测、复现入口和许可补充

- **MiniCPM5-15B-A2.5B：**12月2日Artificial Analysis新评测（本轮补录）为Intelligence Index11、每词元2.77B实际激活；AA-Omniscience -2，不能把相对较少幻觉解释成没有幻觉。其84K输出/任务、OpenBMB端点10.2分钟/任务混合模型与服务条件，不是同硬件核吞吐。12月3日固定卡新增IMO复现harness和SGLang两PR依赖；模型主体已报，不重列为新发布。建议读独立评测细分与完整成本。[评测方原文](https://artificialanalysis.ai/articles/openbmb-s-minicpm5-15b-a2-5b-scores-the-highest-of-any-open-weights-model-under-4b-active-parameters) · [固定卡](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B/blob/7fb38b9e63b56bf2bf9558a961bccca65fc2d2b6/README.md)。
- **Sage-Interaction：**12月3日固定卡新增Apache 2.0许可和2612.02084论文链接；本轮只计许可/报告可定位增量，未重新对读全文，不写成新增全双工能力或已复现实验。[固定卡](https://huggingface.co/internlm/Sage-Interaction/blob/f9c82a44ed3ed773daf2bfe042eac320029649ed/README.md)。

### AscendInfraBench：用状态连续性和独立计时检验基础设施Agent

- **机构/版本/日期**：AscendInfraBench作者团队；arxiv:2612.03065v1；版本提交2026-12-02T03:22:47Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[AscendInfraBench: Benchmarking Coding Agents for Full-Lifecycle LLM Infrastructure Engineering on Ascend NPUs](https://arxiv.org/html/2612.03065v1)；证据位置：§3–4、Appendix B/C/D/H、Limitations。
- **具体增量与证据**：24任务跨预训练/RL/服务与优化/模型适配/空树构建，固定计算和资源、开放实现。9 Agent共216次、1/2/4张910B、每任务2小时；独立重建后核loss/梯度/AdamW、真实轨迹奖励与policy刷新、请求缓存隔离，并在同NPU做四组交替基线/候选计时。
- **限制与边界**：主矩阵每组合一次；重复性附加54尝试仅两Agent九任务，不代表所有模型/任务方差。开发可见workload，源审用LLM且人工只抽查部分初次接受；规模不超4卡，不能外推百卡工程。方法价值在把正确交付与局部速度分开，不宜仅据总榜选Agent。
- **实践判断**：建议优先阅读：可借鉴fresh-process恢复、timed-work和训推权重交接检查，作为本地工程验收参考。

### RLVR旧答案效应：熟题改写与新题结论不同，污染归因仍未定

- **机构/版本/日期**：RLVR Makes Old Answers作者团队；arxiv:2612.03956v1；版本提交2026-12-02T14:55:53Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[RLVR Makes Old Answers More Common on MATH-Perturb but Not on New Problems](https://arxiv.org/html/2612.03956v1)；证据位置：§2–8、Table 1–2、Appendix A–H。
- **具体增量与证据**：六对公开base/RLVR模型，MATH-Perturb旧题答案在改写题中的出现比平均1.21，而最常见其他错答0.84；自训Qwen2.5-1.5B去掉257近邻训练题后仍约1.64。另造260原题及改写版本，七对模型旧答案比0.68；相同七对在MATH简单改写为1.17。
- **限制与边界**：公开模型并非独立配方样本，四对共SimpleRL；按模型总体抽样的旧答案比区间0.96–1.61跨1。对sibling错答的差异多重校正后不显著。新题还改变风格/来源，不能断言记忆污染为唯一原因；随机奖励只60步且模型几乎未学，不能建立正确奖励的因果必要性。
- **实践判断**：建议深入阅读并采用评估控制：同时测原题答案、匹配错答和新造题，别把改写基准反常直接外推RL普遍退化。

### CrossExam：视觉judge常已编码矛盾，却被文本偏好压过

- **机构/版本/日期**：Shuyang Hou等作者团队；arxiv:2612.03224v1；版本提交2026-12-02T06:02:21Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[Seen but Overruled: Why Multimodal LLM Judges Miss Visual Errors and What Repairs Them](https://arxiv.org/html/2612.03224v1)；证据位置：§3–5、Table 1、Fig.4–6、Appendix B/C/F。
- **具体增量与证据**：5713个两图×两回答交叉四元组，把视觉一致性与图/回答偏好分解；11开放judge五家族及闭源端点。开放judge隐藏状态线性读出比原判决四元组准确率高6–41点；六judge受控修复中，标签训练读出融合提升5.5–29.1点，单纯更看图多只提升至4点。
- **限制与边界**：主test为2875个有效长回答四元组；不是普通人类偏好评分准确率。修复用训练标签和dev调参，需要内部状态；普通评分与人工一致性未测。Recusal分布内接受且错判风险控制，迁移自然错误后七个中五个超0.10、最高0.34；不可当分布外保证。
- **实践判断**：建议深入阅读并考虑评估复现：奖励模型先做图/答双向反事实审计；输出融合比内部方向改写的迁移证据更稳。

### 注意图更准不等于视觉行为更好：一项有匹配微调控制的负结果

- **机构/版本/日期**：ETH Zürich作者团队；arxiv:2612.03353v1；版本提交2026-12-02T08:02:46Z（UTC；不是首公开时刻）；2026-12-03公告目录，本轮首次核读。
- **一手来源**：[Looking Is Not Grounding: Better-Localized Attention Does Not Ensure Grounded VLM Behavior](https://arxiv.org/html/2612.03353v1)；证据位置：§3–8、Appendix C/H。
- **具体增量与证据**：LLaVA1.5-7B在COCONut-PanCap用caption loss加目标区域注意监督，并以相同数据/初始化/seed/优化、仅无该loss为控制。目标区域注意质量约12倍原基线，可低秩恢复；计数、空间、幻觉和综合任务却无一致收益。错区域/旋转mask也能移动注意而不改能力。
- **限制与边界**：只一家族/一分布/一种监督方式，不能推出所有注意干预无效。默认解释图读的是已见当前token的位置，附录另查预测前位；更大监督权重改善定位却损害性能。rank4是适配器秩，不是4个head。
- **实践判断**：建议深入阅读并采用此类负对照：把注意可视化作为诊断，能力提升须独立行为测量。

<a id="coverage"></a>
## 覆盖、补录、更正与续查

本轮实际检查模型厂商/研究机构主页、官方研究与硬件博客、HF模型/数据集/评估工件、arXiv十分类及正式发表入口、GitHub release/默认分支/合入PR，另做中英文主题检索。**这是部分语义覆盖，不能声称全面监控。**目录枚举、标题筛选、全文核读与独立复现分开记录；没有检索到不能推断机构没有发布。

**模型与工件：** 维护并检查175个登记官方/评估/发现入口（含本轮新增16个），另开7个条款/报告/验证入口；HF 207组织、414份目录、425页，171个相对昨日变化候选，固定读取82个工件仓并对有历史的README作前主窗差分。全站创建目录模型/数据集共6122个候选仅供发现，不是逐项审读或全站修订覆盖。MiniMax报告78页已提取且核看12/24/27/43页图表；Molmo报告入口返回PDF字节，不把它误作可读HTML，关键结论来自固定模型卡和官方说明。官网动态壳、HF部分401/404、创建目录429已恢复分页；全站修订、长尾候选及完整数据许可/论文修订缺口按检查记录留查。没有下载权重、设备训练或付费API调用。

**论文与会议：**10分类12月3日目录共1109个唯一ID、398个替换ID；选择核读30篇固定版本（29 HTML、1完整PDF），并另在模型条目核PaddleOCR固定报告。仍有1082个未报版本候选和5个初选正文未深审。精确更新API503、OpenReview403、NeurIPS404；ICLR可访问但部分只有JS壳，ACL/PMLR入口成功也不代表论文全覆盖。InfiX等v2尚未版本对读，不以卡片只改logo推断报告没变。

**开源工程：**18仓默认历史27页/1542行，其中主窗468行；六核心merged_at目录306条、7页，18仓release目录到回溯边界。实际开159个PR元数据和2333条文件差分。1054个默认候选及11个仅出现在merged目录的候选留查；旧preview继续跟踪。恢复了部分旧release枚举缺口，未清空历史语义缺口。

**硬件软件协同：** 本线检查33个既定硬件/编译/算子仓库的回溯默认分支目录，562个主窗提交；另补DeepInfer完整八条默认历史目录及vLLM/SGLang交接的23个硬件PR。原始PR元信息与全files列表167项，固定default commit 34项。71个厂商/软件栈入口中63项完整HTTP200，入口可取不等于语义全覆盖。FlashAttention与FlashInfer两个过大release响应已改小页恢复并跨回溯边界。

报告140个稳定版本事件/工件、43个分析组。全部历史pending继承，451条主窗目录行尚未逐项核完（有维护筛选/历史重复与待审混合，不能把它们当已审读全文）。HF作者数据集元数据API429、动态壳/厂商失败、CANN包映射/libtpu/MLCommons与完整merged_at目录缺口继续保留。没有设备训练、压测或付费API实验。DeepInfer为重要补录（公告11-28、代码12-01，基线12-02），不是今日首发。

**补录与更正。** 论文版本提交早于当前主窗：论文线29项在回溯区间、1项11月27日补录，12月3日公告目录只证明日期级可见，未确认秒级首次公开，不冒充12月4日首发。PaddleOCR论文12月2日提交、12月3日卡宣告；DeepInfer按官方11月28日News及12月1/2日代码补录；MiniCPM5独立评测按12月2日补录。Kanana卡片12月4日与12月3日UTC权重上传的冲突保留。模型创建、权重提交、报告发布、卡片修订与本轮发现日期各自记录。

**本轮证据边界修订。** 昇腾#24509撤回昨日非KV预算改动、#24388撤回QuaRot的fail-fast改动；未静默改写旧日报。Molmo原生Transformers主干合入与固定卡旧部署指引分开读；M4权重未发布；SOV两个τ-Voice分数属于不同协议；MedGemma256K支持声明与128K验证分开。Cadence补齐decode-only与admission计时，A100补实际长度/输出截断/单运行bootstrap范围；M4 attention核、SMART-Sharding分析模型和AFD估算曲线没有写成端到端实测收益。三线交叉复核回执及root抽审保存在本轮目录，未做独立设备验证。

**持续状态与归档。** 原始响应、固定版本、来源检查、审阅与未完成候选保存在`.monitor/research-2026-12-04/`，本地保存与远端同步分别记账。完整全局语义水位仍为空，全部历史未完成区间保留；下一轮从上海时间2026-12-04 08:57:05续扫并回溯72小时，优先补传待上传文件及续查缺口。已保存正文不会因上传失败而重复生成。本轮只维护llm-monitor与tracker指定归档目录，未修改知识库wiki。
