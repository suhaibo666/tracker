# LLM 技术动态日报 · 2026-12-08

扫描主窗口：**(2026-12-07 10:11:42, 2026-12-08 08:56:47]，Asia/Shanghai**；72小时补漏窗口自 **2026-12-04 10:11:42** 起。实际生成时间：**2026-12-08T09:19:07+08:00（Asia/Shanghai）**。本地状态、59篇历史日报与GitHub最新归档共同确认续扫位置。Beam 2在截止后首次可见，按单项延伸注明观察/核读时间，不推进全局水位。此前来源失败、未审候选和版本缺口继续保留，发现截止不等于全来源核实完成。

## 本次重要变化

- **预训练与架构有值得细读的新披露。** Beam 2公布839B/39B、MuonH、残差流和系统恢复配方；2.03倍为等loss算效、92.4%为保留步goodput，两者都不是整机吞吐翻倍。MSA2的共享KV、lookahead训练与通信消融补充M4报告，权重仍未核到交付。[Beam 2](https://reflection.ai/blog/pretraining-beam2) · [MSA2](https://arxiv.org/html/2612.07395v1)
- **开放模型与工件更新需要分版本读。** Cohere Transcribe2/Nano给出34页报告、ASR/词时戳共编码器及同机长音频吞吐；Ling3.2-Flash开放FP8混合架构工件，百万上下文依赖外推配置。Qwen4更新MTP，主模型未变仍是作者说明，文件级检查不能替代逐tensor核验。
- **训练系统重点是显存和目标语义。** Megatron对称池减少整块权重副本，峰值显存下降但整步基本持平；TRL修正全优化步token归一化，按长度重排可能改变部分微批目标。verl转为packed-only，SGLang1.0权重更新有会话迁移边界。
- **推理优化保留适用域和负结果。** StateTier区分精确运行态与压缩休眠状态；DWC用不同蒸馏目标和较少观测换墙钟，不能单归因输出头。投机批级调度、低比特KV、动态专家放置均有基线/负载条件；部分调优相对另一原生后端仍更慢。
- **先核查可能静默算错、挂起或失效的组合。** TE参数dtype、PrimTS依赖等待、AITER专家ID/K尾部/旧metadata、cuDNN窗口外页与plan guard、Ascend候选scratch和共享专家TP均有具体修复。编译验证与真实硬件回归在各条分开；合入不自动等于稳定发行已包含。
- **评估与成本结论需要反证。** GRPO题数与每题回答数不能互换；CASE把评测反馈用于任务生成，不能当独立测试。CENT$成本估算有内部冲突，科研Agent随机对照、音频门控和verifier纠错也保留负结果与局限。

本轮收录 **300个稳定版本事件**，按技术问题合并为主题条目；数量由证据与价值决定。性能和质量数字均为作者、维护者或明确标注的第三方结果。本轮未运行设备实验、训练、压测或付费模型API；公共工件结构/哈希核对不构成独立模型复现。工程解释固定到各条所列PR/commit，论文区分提交、目录公告与本次补录。

## 目录

- [模型与技术报告](#topic-1)
- [预训练与架构](#topic-2)
- [后训练](#topic-3)
- [推理与部署](#topic-4)
- [开源工程](#topic-5)
- [硬件软件协同](#topic-6)
- [评估与可靠性](#topic-7)

<a id="topic-1"></a>
## 模型与技术报告

### Beam 2预训练披露（Reflection，官方标12月8日；本轮单项延伸）：算效、有效训练时间与跨模型loss比较须分开读

模型为839B总参数、39B激活的混合专家（MoE），60层局部/全局注意力，256专家选8，32K上下文训练30.7T词元；四条固定L2范数残差流、MuonH与精确分位数路由平衡共同构成新配方。作者称相对Beam Base达到**2.03倍等loss计算效率**，依据私有代码、截止后论文及网页的等权bits-per-byte（每字节比特数）验证集与缩放拟合，**不是训练吞吐翻倍**；代码格式/邻文件上下文能改变名次，原始单文件对照中Amazon Ergo领先，缺Base的对手还先做base recovery。[官方原文及图1–8](https://reflection.ai/blog/pretraining-beam2)

GB300集群goodput从76.9%到92.4%，分母是总墙钟时间、分子为最终保留的训练步用时，不能当硬件算力利用率。中断195次、Agent诊断160次；恢复中位9.5→6.3分钟、零回退仍容许故障。GLAD-MTP回到主模型四流、携带前步隐态并固定首步KV，作者报告rollout快30–50%，未给足负载条件。**建议深入阅读、等待实现后复现**；mid-training/后训练仍在进行，本轮未核到Beam2权重、完整训练代码与许可交付，页面链接仍指向Beam1。入口首次见新文链接为12月8日08:57:59+08:00，正文实际核读09:02:06+08:00；官方日期未给时区，故单项延伸收录，主窗截止保持不变。

### Cohere Transcribe 2 / Nano（Cohere，12月7日正式说明）：同一声学编码支持转写、词时间戳与强制对齐

2B与450M双档从头训练，支持14语言、自动语言识别及逐字/清理两种转写。相对3月版，FastConformer改RoPE、QK归一化、SwiGLU和RMSNorm，轻量解码器用分组查询注意力（GQA）；先用监督交叉熵训练ASR，再冻结骨干，用**15,000小时子集**训练Bayes-risk CTC和词边界头；该数不是总ASR训练语料。80ms CTC粗对齐可选10ms边界细化，共用编码器；总训练数据和算力未充分披露。两档Apache-2.0权重及推理工件已核，仓库创建12月4日不等于当天正式公告。[2B固定卡`48365bd7`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/blob/48365bd792a8542f8a833ee468c261106a9dc80d/README.md) · [Nano固定卡`5c711e69`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/blob/5c711e69110b7a9759876fe2e1ad4d831ab7bdc8/README.md) · [34页固定技术报告`d01b47c6`，§2](https://github.com/Cohere-Labs/cohere-transcribe-2.0-tech-report/blob/d01b47c68b70f90ba7725f67b82da52a177034a6/cohere_transcribe_2_0_report.pdf)。

报告中英语Open ASR九集词错误率（WER）为4.97/5.77%，旧2B为6.72%；FLEURS14语言2.99/4.51，中文/日文/韩文用字符错误率，不能称统一WER。在线测试为**单H10080GB、16vCPU、128并发、128条约20分钟Earnings-22音频共41.2小时**，最多八次新启动server测量；同vLLM构建与设置旧2B 2,735→新2B 4,310 RTFx（音频总时长/整轮墙钟，1.58倍）。带80ms词时间戳2B/Nano为3,969/6,115RTFx。打包有效音频帧省padding，异步拷贝CTC分数与解码重叠；将Viterbi改为释放全局解释器锁（GIL）的Numba核，避免前端事件循环阻塞。[报告§2.4、§3.3、Appendix B](https://github.com/Cohere-Labs/cohere-transcribe-2.0-tech-report/blob/d01b47c68b70f90ba7725f67b82da52a177034a6/cohere_transcribe_2_0_report.pdf)

**建议考虑复现语音Agent前端。** 这些是离线长音频整轮吞吐，不能替代首包或在线流式延迟；H200离线榜单、B200单条0.14秒结果属于另一协议。模型无原生流式、无说话人分离、无自由文本提示，vLLM只提供80ms头；10ms时间网格也不代表10ms误差。短于4秒自动语言识别更易错，词时戳只评过英/法/荷语。卡片仍写Transformers“下次发行”，本轮工程线已核12月7日[v5.27.0正式版](https://github.com/huggingface/transformers/releases/tag/v5.27.0)包含原生ASR v2；专用vLLM镜像与普通稳定包要分别固定。

### Ling-3.2-Flash（蚂蚁inclusionAI，12月7日工件）：7:1线性/MLA混合架构开放FP8权重

模型卡称560B总参数、25B每词元激活，72层为63层Kimi Delta Attention（KDA）与9层门控多潜变量注意力（MLA），512路由专家选8并加共享专家，前4层为Dense；支持文本、图片、视频。当前配置原生最大位置262,144，**百万上下文启动需要YaRN四倍外推覆盖**，不应直接写成配置默认1M。发布工件是动态FP8、128×128分块权重且部分模块保留高精度，Hub张量登记总量约572.6B；部署仍须装载全模型，不按25B激活估显存。[固定卡/配置`2c2bc8b2`](https://huggingface.co/inclusionAI/Ling-3.2-flash/tree/2c2bc8b2842ac6668912601b190fd2e3416519e8)

卡片同表DeepSWE 59.7→72.1、GDP.pdf all-pass 12.6→24.8，AA Intelligence Index v5.0.2为33，但未提供足够训练token、算力、消融及完整脚手架控制，不能把提升单独归因混合层配比。MIT权重与remote code已出现，最新提交修复Transformers动态processor导入；SGLang推荐专用镜像，MTP默认关闭，百万上下文需覆盖配置。**建议深入阅读并复现自己的长文/工具流**，先检查解码器、量化、KV状态和上下文外推契约；目前没有足够证据给出等质量速度或缓存优势倍数。

### WorldGround3D-2B（香港理工VCLab等，12月7日工件版本；原始发布日期仅记12/2026）：VLM隐态接并行三维集合解码器

固定Qwen3.5-2B骨干，在视觉/语言塔加LoRA，融合五层隐态，再由6层DETR式解码器并行给出所有目标的米制三维框；额外LoRA/解码器约167M。训练用45.2M行多源监督混合一轮，再2,000步重平衡；“WorldGround3D-1M”指其中VLM验证的指代表达/推理查询，不能混成总样本量。相同图片的因果前缀可缓存完整注意力KV、递归/卷积状态和图像隐态，各问题只算后缀与集合头。[固定卡与代码`59ff7b74`](https://huggingface.co/VCLab-PolyU/WorldGround3D-2B/tree/59ff7b74a34dc1d897cb4053f28e3b73fa4bda4d)

作者在17,371人工复核查询、9,262保留帧上报告ODS56.31对WildDet3D-Agent42.06；零目标拒绝准确率77.98，尚非稳健无幻觉。笔记本RTX4070、1920×1440图片、10问、无可选核，缓存3.1秒对逐问全前向8.3秒；不是单问延迟或完整服务压测。BF16峰值5.6GB的单图10问配置不能外推所有分辨率。Apache-2.0工件/推理代码可见，但卡片仍标private preview、技术报告“coming soon”；数据全量、训练硬件与基准外部复核未齐。**建议继续观察，考虑复现前缀复用**；无相机内参时尺度依赖预测，远小物体/复杂多跳和序列化top100均是明确边界。

<a id="topic-2"></a>
## 预训练与架构

### MSA2：低FLOPs之外，把索引、KV搬运和特殊函数成本一起移出关键路径

**机构／作者团队：MiniMax、北大等。** 12月4日12:44 UTC提交、12月7日目录公告，`2612.07395v1`，补录。此次专门报告补足M4总报告之后的注意力消融：主分支128个查询头共享一份256维KV，值只取无旋转的192维；索引分支用16头原始logit最大值、训练期跨头log-sum-exp约束代替推理期指数归一化，四词元Softmax Pool压缩索引键；提前两层生成索引，为选中16词元块的搬运留出窗口。[论文§2–4](https://arxiv.org/html/2612.07395v1)

关键负对照比单一倍率更有用：共享KV在128维时损害质量，增至256维才消除该小规模对照中的损失；未再训练就启用两层lookahead时，32K多键检索81.8→70.2%，之后训练才恢复，不能视为任意现成模型的无损开关。MagiSparse在CP=64、1,000份512K训练打包样本上按因果掩码少传68.7% KV，再用节点聚合与网卡均衡；这些是通信量而非整步提速。§4.2.4的FP8 decode 8倍是各自模型头配置下的有效注意力TFLOP/s，不是服务吞吐。[消融Tables 1、5及Figures 17–18](https://arxiv.org/html/2612.07395v1)

**建议深入阅读并设计分项复现。** 适合研究“更宽MQA如何提高算术强度、索引训练如何匹配执行、CP如何与EP争用网络”。本轮固定[M4仓库`d9eb072e`](https://github.com/MiniMax-AI/MiniMax-M4/tree/d9eb072eccf724f68ad96c53d0a57cd887d4843c)仅有报告/说明等7项，README仍称权重将发布；未核到MSA2完整实现或可下载M4权重，不能将论文机制写成已交付推理插件。

### Procrustes embedding初始化：复用多模型词表知识有小幅收益，终局证据仍是单种子

**机构／作者团队：Deloitte Consulting LLP。** 12月3日提交、12月7日目录公告，`2612.06578v1`，补录。对17个开放权重模型按解码后的token字节匹配词表，用正交Procrustes对齐后按模型评分加权平均，再匹配随机初始化的幅度；解决直接平均不同坐标系、不同分词器embedding不可比的问题。新模型其余参数从零训练，输入/输出embedding绑定。[方法§3、结果Table 3及Appendix A](https://arxiv.org/html/2612.06578v1)

约0.6B稠密模型、FineWeb-Edu约12B词元、2048长度、BF16、两GPU且同数据顺序：最终验证loss随机2.6835、直接复制2.6883、对齐共识2.6704，困惑度14.636→14.446，约1.3%。完整91,500步每条件只有一个seed；额外三个seed只跑10,000步，支持早期排序而非证明最终差额稳定。embedding约占参数26%，硬件型号和完整初始化工件未充分给出，也没有测等质量训练时间。

**建议小规模考虑复现。** 对更换主干但复用词表有实用研究价值；先核源权重许可、匹配率、绑定输出头与尺度控制，不把小loss差解释成大模型训练提速。

### ReAnchor：自回归转块扩散时，只保留一行自可见查询以保护原有attention sink

**机构／作者团队：ReAnchor作者团队（Haibo Feng等）。** 12月4日12:04 UTC提交、12月7日目录公告，`2612.07364v1`，补录。块内双向可见性会把自回归模型原有首词元吸收作用分散到整个首块；ReAnchor让指定锚点的查询行只看自身，同时其KV仍供后续位置读取，以一行mask干预保留该角色。它需要在转换训练中使用，不是为所有扩散模型通用的采样后处理。[论文§2–3](https://arxiv.org/html/2612.07364v1)

16B Ling稀疏MoE在相同500B持续预训练加SFT配方下，六项主指标均值63.40→65.47；默认首块调度不同，Table 5再用相同首块几何控制，RULER-16K仍高。完整700B转换训练用128张B200约11天，后续SFT32张约9小时；这是整套转换成本。100B时MMLU-Pro反降0.97点，收益随训练预算和锚点位置改变，不能只报最终正向格。[Tables 1、5–6](https://arxiv.org/html/2612.07364v1)

**建议深入阅读，等待代码与权重确认后复现。** 价值在于把mask变化引起的路由漂移与知识保留联系起来；论文结果尚不证明同质量端到端生成更快，本轮未核到官方实现入口。

### 扩散掩码的收益归因：先分清平均掩码率、权重离散程度与词元级信号

**机构／作者团队：Övgü Özdemir、Erdem Akagündüz作者团队。** 12月4日16:04 UTC提交、12月7日目录公告，`2612.07723v1`，补录。为词元加权掩码提出三类匹配控制：统一常数权重、打乱词元对应、去掉平均偏移而保持离散度；避免把较少掩码造成的优化变化归于语义信号。[方法§3–4、Table 1](https://arxiv.org/html/2612.07723v1)

80.1M DiT、WikiText-103、长度256、50,000步约1.64B位置、每主臂三seed；统一同一MDLM均匀目标上界计算困惑度。BERT加权将平均掩码0.500降至0.462，测试困惑度43.46→42.26；无词元信息的常数控制42.51，复现79.1%的差额。去均值后43.68，域内差额落入seed波动；但LAMBADA仍保留59.3%收益，按词频加权甚至损害罕见词，**不能概括为所有词元信号都无效**。训练梯度噪声未测，平均权重控制也并非严格相同掩码率。

**建议优先采用其对照设计。** 这是小模型负结果与归因修正，适合审核已有扩散数据配方；尚不足以迁移为大规模训练结论，原文未给可核官方代码链接。

<a id="topic-3"></a>
## 后训练

### GRPO临界批量：增加prompt与增加每题rollout的样本效率不能互换

**机构／作者团队：Harvard Kempner Institute。** 12月4日09:05 UTC提交、12月7日目录公告，`2612.07110v1`，补录。把梯度噪声分成题间与题内两项：增加prompt数会降低两者，增加同题回答只降低后者；以达到目标准确率所需步数拟合临界批量（Critical Batch Size，CBS）。[论文§3–5](https://arxiv.org/html/2612.07110v1)

Qwen2.5-Math-1.5B-Instruct、DAPO、AIME1983–2024 mean@1目标50%，BF16全on-policy GRPO每批一次AdamW更新、输出上限3072；各批量独立扫学习率，250多配置约26K GPU小时。K=16时prompt轴CBS约3.6K题/58K序列；B=128时rollout轴约60回答/7.7K序列。在相同16,384序列预算，(B,K)=(1024,16)用21步达标，(128,128)需62步。每run四张H100/A100/H200，跨实验硬件不统一，不能据步数比例直接推训练墙钟收益。[Figure 1、§4及Appendix B](https://arxiv.org/html/2612.07110v1)

**建议深入阅读并在自己的任务上复现批量/学习率联动。** 其理论是局部曲率约束SGD，实测却为AdamW；主要证据仅一个模型任务，CBS还随目标准确率增长，58K不是通用最佳批量，也不是无需额外资源的加速承诺。

### DWC：词表子集监督、窗口提前提交与同步边界终止要一起计成本

**机构／作者团队：中国科学技术大学。** 12月4日16:21 UTC提交、12月7日目录公告，`2612.07748v1`，补录。Distillation Without Completion不等完整回答：在学生抽样16候选上做受限前向KL，512词元窗口提前提交、随机终止长尾并复用重算前缀；actor每四次更新换权重，切换时终止未完轨迹，避免跨版本KV重建。其目标与Full OPD的全词表反向KL不同，候选一致性不代表相同有限训练梯度。[论文§3–5](https://arxiv.org/html/2612.07748v1)

单H10080GB、Qwen3-4B-Instruct-2507→1.7B、非思考模式、12,800 DAPO-Math题、8192训练上下文：Full OPD5.36小时/六数学集53.41%，DWC3.32小时/55.02%；监督观测吞吐2814→3634 obs/GPU-s。该吞吐把重用前缀重复监督也计入，且总观测54.27M→43.39M；1.61倍墙钟收益同时含少做数据与每观测更便宜。STOPD更早结束3.06小时但51.75%；仅加候选监督的消融反而5.93小时，不能单因归功于少算输出头。计时不含评估，未给多训练seed验证。

**建议考虑复现。** [Apache-2.0实现`afd53fd7`](https://github.com/dwe-lab/DWC/tree/afd53fd7176366207b86e6708128c2dae1b638e0)已核；`dwc/modeling/kway.py::KWayHead.selected_logits`仅投影候选行，`dwc/rollout/controller.py::RayRolloutBackend.generate`校验窗口长度和权重版本。完整候选捕获仍使用actor正常抽样分布，不能写成生成过程也免全词表计算；未运行其训练。

### VISTA：保留主专家教师，用少量反事实教师查询近似多教师目标

**机构／作者团队：香港大学、独立研究者。** 12月4日14:15 UTC提交、12月7日目录公告，`2612.07534v1`，补录。每题保留所属域教师80%权重，其余两教师各10%；以主教师为控制变量，按历史残差抽样一名辅助教师并做重要性修正。它近似的是固定路由保持混合目标，区别于把全部教师平均或只保留最强单教师。[方法§3–4](https://arxiv.org/html/2612.07534v1)

Qwen2.5 7B→1.5B、60K题三epoch、LoRA、输出512、四张A10080GB、固定教师驻留：每rollout查询3→1.5021，训练8.0→6.3小时，仅21.3%减少；保留97.3%的归一化恢复率（0.4576→0.4454），**不是97.3%原始准确率**。Hard MOPD只查询一教师，5.6小时；VISTA以多0.7小时换更高恢复。三训练seed，指令域由gpt-3.5-turbo互换位置裁判，数学/代码另有客观评分。[Table 2及Appendices C–E](https://arxiv.org/html/2612.07534v1)

**建议深入阅读并考虑三教师对照。** 实验限同族、兼容tokenizer、已知域标签三教师；更大池只给理论/冷启动估计，异构分词器和冲突教师未验证。本轮未核到论文提供的官方实现链接，不将查询减半说成训练速度翻倍。

### 跨来源OPD：benchmark一起涨，输出行为仍可能朝不同方向移动

**机构／作者团队：Idiap、EPFL、CNRS/LORIA。** 12月3日提交、12月7日目录公告，`2612.06556v1`，补录；本轮打开29页PDF。固定教师、共同冷启动与训练步骤，只改变数学、代码或聊天prompt（含各自系统指令）；两对模型为Qwen3-8B→1.7B-Base、Gemma3-12B-it→4B-pt，每源300步、两seed、teacher top20前向KL监督。[论文§3–5、Table 2](https://arxiv.org/pdf/2612.06556v1)

Gemma3的HumanEval从冷启动18.8%，代码prompt加23.6点、聊天加22.8点、数学仅加4.2点；数学源在两家族都增加无关数字的提及，格式遵守与回答长度也分化。Qwen三个copy-head消融让错误继承伤害少8.6点，却未提高MATH500（-0.8±1.0点）；行为相关性不能替代能力提升的因果解释。附录另披露各源监督词元量差很大，Gemma数学早期重复至16K上限；固定步数不是等token/等算力，来源还与system prompt绑定。

**建议深入阅读并把行为验收加入蒸馏对照。** 域内prompt优势取决于师生差距，不足以推出任意无关prompt都同样有效。论文称代码/数据待接收后发布，本轮未获得公开实现；未披露足够硬件条件支撑训练成本比较。

### CASE：把持续失败转为已验证中间练习，评估反馈进入训练闭环须单独记账

**机构／作者团队：CASE作者团队（Yilei Zhao等）。** 12月4日提交、12月7日目录公告，`2612.06757v1`，补录。每轮保留8次试答有成有败的边界题，再由教师诊断反复失败、生成200个可执行验证的中间练习；参考答案仅做验证，学生仍用自己的rollout做组相对策略优化。选择现有任务和生成新练习的消融可分开评估。[方法§3、Tables 3–4及Appendix A](https://arxiv.org/html/2612.06757v1)

Qwen3.5-9B、APPS起始池、六轮每轮15步、batch64×8回答、四H100，五次独立运行；跨教师及有无错误定向生成有对照。但APPS-test、LiveCodeBench和BigCodeBench均参与每轮检查点选择，且其错误驱动下一轮生成，**其结果属于开发闭环，不是完全独立测试**；数学/金融不参加该循环。部分教师/筛选组合在AIME等任务仍退步，不能只取整体正向均值。

**建议考虑复现闭环任务构建。** 实用增量是将“全错、无GRPO组内信号”的题用于生成更近的学习台阶；应另留从不反馈的代码测试集并单计教师诊断/验证成本。本轮未核到论文官方完整复训工件，不把教师生成质量当自动保证。

<a id="topic-4"></a>
## 推理与部署

### Qwen4-35B-A3B更新MTP（阿里，12月7日）：草稿头版本需要单独固定

BF16与FP8仓均更新多token预测（MTP）模块；作者明确称主模型权重不变、目的是提高生成速度，本轮没有新速度或质量测量。BF16固定`e45bb952`相对12月4日版本，仅最后三块safetensors的LFS对象及README变化，配置和权重索引不变；三块同时混装主模型与MTP张量，**这一文件级核验不能独立证明所有主模型张量逐字不变**。因此“主模型不变”保留为作者说明。[BF16更新commit](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d) · [FP8固定版本](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c)

**建议采用前做配对复现。** 将新旧草稿头、推理框架、采样协议和acceptance一起固定；不能把仓库更新写成新一轮全模型训练，也不能直接沿用旧MTP速度。混装分片意味着更新仍要重新取得含未变张量的文件。

### Duplex-Text-2（Trelis，12月6日建仓、12月7日修订）：在80ms文本时钟内交织思考与异步工具结果

在Qwen3.5-4B文本塔上新增流向量和EmitHead，每80ms先接收新输入，再决定发声token、工具调用或最多8个静默思考token；工具调用在同一frame位置原子输出，结果随后入流，允许思考中途接收纠正。它是**文本流骨干**，完整语音对话还需自动语音识别（ASR）和文本转语音（TTS）。[固定卡/实现`dc3a0bdf`](https://huggingface.co/Trelis/Duplex-text-2/tree/dc3a0bdf12ce6ff155039e8d435963c272cb2df5)

作者单H200 NVL实测BF16/FP8/INT4平均每tick15.9/32.4/17.9ms、显存7.84/12.57/7.64GB；**较小FP8文件反而更慢且显存更大**，格式不能替代实测。实时喂入Big Bench Audio文本转写得83.6对旧版34.9，非原始音频能力；工具准确率789次94.42%与旧版持平，中途思考打断仅4探针75%。训练数据与算力未齐。**建议继续观察并小规模复现时钟/打断协议**，测单tick尾延迟和ASR/TTS链路；PolyForm Small Business限制适用资格，不是普遍商业自由许可。

### Jev Tiny SDK0.6（QwenAudio，12月7日14:49 UTC正式发行）：缓存减少GPU等待，也会改变阈值决策

`use_cache=True`可选复用流式解码器，首窗prefill，后窗只进新声学token与决策token；默认仍重算因果前缀。单L20Z、BF16、每模式新进程、模型已加载但无warmup，首录音40窗中160ms截止达标0→30窗，中位lag955→104ms；后两段热录音89→41ms。120窗VAD概率最大差0.196519，0.5阈值有2窗翻转；四线程M4 FP32原型后续窗处理1.99→2.47秒，CPU没有同样收益。[正式release](https://github.com/QwenAudio/Qwen-Audio-Jev/releases/tag/sdk-v0.6.0) · [固定测量与协议`eb94fc57`](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/eb94fc5767e202cf586567df8dbbdc2bd91b831c/benchmark/streaming_vad/latency/decoder-cache.md)

**建议考虑复现，按生产路径重新标阈值。** 比较只覆盖三段6.4秒AMI、一个GPU、每模式一个进程；warmup与缓存效果不同，40窗预热还需4.94/8.93秒。相同top-choice不保证概率逐位或决策门限一致，不能写成无损通用加速。

### StateTier：运行状态保留FP32，只有休眠检查点压INT8，解除混合模型预留槽位限制

**机构／作者团队：UIUC、图宾根大学等。** 12月4日14:57 UTC提交、12月7日目录公告，`2612.07603v1`，补录。运行中的递归状态每token重写，低精度误差会累计；前缀/暂停快照只量化一次，沿值轴压INT8。每请求仅留一份FP32运行态，运行态、检查点和KV共享弹性字节池，并按价值淘汰快照，区别于单纯缩小运行态或只统一分配器。[§3–5](https://arxiv.org/html/2612.07603v1)

Qwen3.5四规模/家族及Nemotron Nano9B，MATH500每题两样本、最多16K输出和每请求从6K共享前缀恢复两种协议，差额在0.7点内；GPQA仍为-2.2±1.0点，约等于两次FP32之间差额，不能称逐位相同。48GB RTX6000Ada上的多轮Nemotron最高约2.2倍最佳精确SGLang0.5.23吞吐；9B agent默认分配比1.30倍，调优SGLang内存配比后缩至1.16倍。无复用的0.8B数学负载则vLLM更快。[Tables 1–3、§5.5](https://arxiv.org/html/2612.07603v1)

**建议优先考虑同机复现。** 只验证单GPU、GPU内前缀缓存、Gated Delta/Mamba2，未包括投机解码或主存/SSD层；精确运行态仍有带宽成本。原文未给StateTier独立实现链接，参考文献FlashStates不应当作其代码交付。

### LoD Attention：低权重KV保留摘要，注意力核加速仍伴随检索下降与动态状态成本

**机构／作者团队：Featherless AI、EleutherAI、OpenMOSE。** `2612.06330v1`在12月7日目录中出现，**提交历史与HTML标11月4日，和2612编号存在日期冲突**；本轮补录，未据此认定首发时刻。LoD将相似KV组织成区域，精确打开高权重区域，闭合部分仍以计数校正摘要参与softmax；递归三级实现可只解压选中INT4页，不需要改原权重。[方法§2–3、实验§4及Appendix A](https://arxiv.org/html/2612.06330v1)

vLLM0.27.1/MI325X、Qwen3.8-27B-FP8与K2-Horizon32B-FP8：128K的4–13倍是通过“全模型减无attention模型”估计的attention部分，decode计1024步并包含状态更新摊销，不是整服务倍率。LongBenchV2503题关闭思考、截至128K（分别205/181题被截）；三级INT4相对全注意力，64KRULER Qwen96.17→93.42、K2 93.06→89.03，不能只用困惑度/聚合选择题宣称无损。

**建议考虑复现真实长文与前缀复用。** [实现`8a47a311`](https://github.com/featherless-ai/LoD-paper/tree/8a47a3117d659138d0f8b20f1170ccb4b0b6db00)有149项文件，12月7日01:44UTC初始提交（早于主窗起点）；README声明Apache-2.0，专用AMD核和vLLM插件已核。`runtime.py::VLLMLODRuntime`明确拒绝DCP，图捕获还须避免请求缓存行别名；这是外部插件，未证明上游正式发行已集成。

### CoRe-Draft：每批联合选草稿长度，收益应与最佳固定策略而非单一Draft16比较

**机构／作者团队：CoRe-Draft作者团队（Zezhen Ding等）。** `2612.06332v1`，12月7日目录公告；abs历史标11月5日而编号为2612，日期冲突保留，补录。用批状态拟合验证延迟、用drafter token置信度估接受前缀，最大化整个批的预期推进量/延迟；分式优化分解成每请求长度选择，避免独立请求局部收益忽视共享验证代价。[§4–5及Appendix A](https://arxiv.org/html/2612.06332v1)

单A10040GB、vLLM0.20.1、四个4B–30BA3B目标（稠密FP16、30B AWQ4）、DFlash-family草稿、八数据集、batch32、每设置十满批试验：相对固定16长度平均吞吐+12.2%–44.6%。仅在批始终满时计时，不按stop token停、最多2048新词元，尚非有到达/离开和排队的在线服务。30B数学单格2345→2325tok/s仍退；另两数据集batch sweep才与每批量最佳固定策略比较，收益5.1%–29.9%等。

**建议深入阅读并考虑静态批复现。** 延迟/接受估计器按迭代切分，未证明跨硬件、跨负载迁移；在线连续批、尾延迟、内存压力都需重测。论文未给可核官方代码入口，不能将表中收益当作vLLM已发布功能。

### DepthPivot：按层移动prefill交接点，让decode闲置计算接手突发prompt

**机构／作者团队：米兰理工、特伦托大学、NVIDIA。** 12月4日10:20 UTC提交、12月7日目录公告，`2612.07221v1`，补录。传统prefill/decode分离等最后一层才交接；DepthPivot在中间层传隐状态和已生成KV，decode侧继续剩余prompt层；控制器按两池负载选分界，按活跃解码请求的输出词元时延余量切chunk。[§3–6](https://arxiv.org/html/2612.07221v1)

四A10080GB/NVLink单机与四A30分机200GbpsRoCEv2两平台，4B–24B、1P1D/2P2D、生产派生及合成trace、三次重复；19组设置跨请求率平均后，相对最强基线全局SLO达标率中位+23、最多+44个百分点。SLO为同时满足TTFT与TPOT：TTFT按请求无负载估计的3/18倍，TPOT50/125ms；不是一般吞吐提高44%。Qwen3-8B Synthetic的8req/s点落后TaiChi7.1点，保护TPOT可能让长prompt错过TTFT。

**建议深入阅读，等待工件再复现。** PD/Kairos同引擎比较较强，TaiChi基于vLLM0.6.4、另两基线0.26.0仍有实现差异。原文承诺将发布源码，当前未给可核仓库；不要写成上游已合入的动态调度。

### FlashInfer PrimTS：统一PDL开关，同时封住无活跃CTA和NVFP4的等待漏洞

程序化依赖启动（PDL）不只影响重叠，也定义前驱写入何时可见。最终PR让attention、dense和MoE核共用`enable_pdl`（默认None，按设备解析），并把该值纳入编译和调优key。NVFP4 QKV/QKNorm/RoPE的store任务此前可在等待前读positions和norm权重；MoE第二层所有CTA都无本地token时可提前结束、使后续finalize的等待失去传递性；batched GEMM权重/路由读取也补等待，MLA reducer补释放后继。作者提供B200上延后写入的错误重现和回归。旧版标题中的2-CTA MLA wait及默认scale修复已由另一PR先合入，不能算本次新增。**建议启用PDL的推理栈优先核查**空专家rank及前驱晚写，不能以常规随机输入通过代替并发验证。

一手来源与固定基线：[flashinfer-ai/flashinfer #6605，2026-12-07，`24e93115c`](https://github.com/flashinfer-ai/flashinfer/pull/6605)。

### FlashInfer MoE：过滤会挂起的tactic，向量化finalize同时检查地址对齐

TRTLLM-Gen BMM runner过滤已知随机挂起的2-CTA/Static+TMA-OOB组合，并拒绝主机未接完成barrier的C-multicast cubin；固定manifest中受影响的51组仍各有安全Persistent备选。finalize此前只看行宽整除，连续但首地址偏移的view仍会触发128bit未对齐访问；现在检查输入、输出及打包索引/权重地址，可回退标量的路径回退，单专家无标量路径在主机明确拒绝。**建议优先采用或复核同等过滤**，覆盖auto-tune候选和非16字节对齐view；过滤不是所有硬件/所有tactic不挂起的证明。

一手来源与固定基线：[flashinfer-ai/flashinfer #10369，2026-12-08，`0598cc9d3`](https://github.com/flashinfer-ai/flashinfer/pull/10369) · [flashinfer-ai/flashinfer #10368，2026-12-08，`27a63e0bd`](https://github.com/flashinfer-ai/flashinfer/pull/10368)。

### FlashInfer：批不变GDN改写成显式舍入DSL；权重refit保留图地址

`gdn.bf16.c64`解码/多token span由手写CUDA改成CuTe DSL显式`.rn`算术，减少“靠编译选项模拟prefill收缩顺序”的脆弱性。作者报告通常保持原输出bits；有意例外是衰减为subnormal时改与该类prefill一致，因此不能承诺所有旧bits不变。GB200/GB300/Rubin所测核时下降3%–9%，span最高17%，属于核级条件，非整服务收益。

实验性Nemotron MXFP8 refit先打包一份替代层，再原地拷回旧权重/尺度，保留既有CUDA图地址；调用方必须先结束所有读者，再给后续重放排序，临时峰值多一层打包权重。GB300 Nano/Super原图重放与独立参考在1.5%相对L2内吻合，非逐位保证。**建议需要批不变或训推换权重的团队深入阅读并分别复现数值、地址和生命周期约定**。

一手来源与固定基线：[flashinfer-ai/flashinfer #10357，2026-12-07，`bfa5e056a`](https://github.com/flashinfer-ai/flashinfer/pull/10357) · [flashinfer-ai/flashinfer #10411，2026-12-07，`b35a78f2b`](https://github.com/flashinfer-ai/flashinfer/pull/10411)。

### FlashInfer：Hopper长KV自动后端扩域有实测，也保留对原生FA3的负结果

D256、16位、原生planner选FA3且满足既有head/page/query约束时，causal paged auto的KV上限从32K扩到131072，并放行132-SM H200；非causal仍限H100/32K，H100 PCIe与H200 NVL未测不放行。作者以1511形状的训练/留出及追加确认决定域，原预注册holdout八格中有一格失败（H100-dev graph最差1.26倍时间，2/90项>1.10），两点属原≤32K域且clean node未稳定重现；作者另做冻结后的240shape移动域确认。部分计时漂移/失卡shard未计分。H100 80GB、Qwen3.5-9B BF16、vLLM 0.34.1rc1.dev475、FE1.33/cuDNN9.28.1.4、8192 chunk、无prefix cache、4输出token，A B C C B A顺序：64K/120K提示相对旧FlashInfer平均TTFT约少5.3%/12.4%；**相对vLLM原生FA3仍慢2%–5%**。**建议已有FlashInfer Hopper部署考虑复现**，不能把auto内部改善解释为胜过另一引擎默认路径。

一手来源与固定基线：[flashinfer-ai/flashinfer #10353，2026-12-07，`21ad39979`](https://github.com/flashinfer-ai/flashinfer/pull/10353)。

### FlashInfer：Cake递归注意力按门控和状态dtype派发，优势并非覆盖所有基线

Gated Delta Product（GDP）对所有head检测衰减、调整工作负载阈值并预取后续chunk，避免混合快慢门控误选慢程序。B200/GB300的147目标形状，混合门控相对旧Cake几何均值约1.066–1.073倍，单形状可到约2.6倍；全部187形状仍有最差0.969倍，不能只报最大值。Kimi Delta Attention（KDA）将适合的无界门控/FP32池prefill送prepared launch，补齐原先拒绝的无界FP32状态组合；门限随架构、workspace、tokens×heads和packed/fixed布局不同。GB300有核级及20层eager证据，但同FP32状态下cuDNN在部分小head和短序列仍更快；有state checkpoint的调用保持旧路线。**建议按实际状态格式和序列分布复现**，而非切一个全局“快后端”。

一手来源与固定基线：[flashinfer-ai/flashinfer #10449，2026-12-07，`dca8a52f3`](https://github.com/flashinfer-ai/flashinfer/pull/10449) · [flashinfer-ai/flashinfer #10457，2026-12-07，`1bcab8726`](https://github.com/flashinfer-ai/flashinfer/pull/10457)。

### FlashInfer：专用MoE与Colonels融合落地，需要把模型几何和后端选择一起固定

SM103专用BF16 decode仅服务GLM-5.2 EAGLE草稿层的256本地专家、top8、H6144/I256及1/2/6/10 token allowlist；另一FP8 block-scale prefill专用路径面向Qwen3.5-397B、512本地专家/top10/H4096/I1024、T1792–32768、无EP。两者是默认specialized候选优先，但图捕获仅接受相同token count已在eager选定/编好的tactic，否则回退；显式强制后端可能拒绝。PR分别给核级1.2–1.9倍、1.1–1.78倍及约1%整服务、TTFT−27.9%/输出吞吐+2.6%的作者结果，但简短正文未给足全部负载，不能作为通用MoE预期。

Colonels新后端把专家up、激活、可选量化、down和专家累加融合，routing/准备/all-reduce仍在外部；小intermediate保留共享内存，大intermediate另有分段/全局中间存储路线。后续ceil改用整数逻辑，修正fast-math浮点除法导致的行分配错误。**建议深入阅读并在对应模型几何考虑复现**；选择是否自动、dtype和tactic的真实可用域以固定catalog与runner为准，不按“融合五步”外推整服务倍数。

一手来源与固定基线：[flashinfer-ai/flashinfer #9615，2026-12-07，`8b48bee9f`](https://github.com/flashinfer-ai/flashinfer/pull/9615) · [flashinfer-ai/flashinfer #9616，2026-12-07，`178ed65e2`](https://github.com/flashinfer-ai/flashinfer/pull/9616) · [flashinfer-ai/flashinfer #9662，2026-12-07，`c90ce8881`](https://github.com/flashinfer-ai/flashinfer/pull/9662) · [flashinfer-ai/flashinfer #10485，2026-12-08，`b145406a3`](https://github.com/flashinfer-ai/flashinfer/pull/10485)。

### FlashInfer：NVFP4稀疏注意力和MXFP8输出把量化/反量化移入真正消费点

SDSA新`core_attention_nvfp4`直接读NVFP4页并用FP8计算，服务SM100/103、CUDA≥13.4、32Q头/D256、64token页、top2048等明确几何；不适用时复用compact-to-FP8+TRTLLM-Gen。QToken稀疏另提供SM100/103/107、BF16-Q/NVFP4-KV、D256、block4的direct primitives实现，包含动态split-KV与DSMEM合并，不能混为同一cache ABI。PrimTS context/decode的MXFP8输出新增`(out,out_scale[,lse])`，尺度为128×4 swizzle，padding尺度不写，消费者必须接受同一布局。

TP MoE finalize+RMSNorm扩到H2048–8192的256倍数及每专家FP32 scale，宽度由各rank共同校验；新约定走CuTe DSL，显式Cake仍只服务旧H4096共享BF16。稀疏MLA trusted run独立缓存零拷贝view但追踪实时指针、释放回调与必需元数据。**建议算子/引擎集成人员深入阅读**布局、无效行mask和所有权；本轮不把局部融合表当同一整服务速度。

一手来源与固定基线：[flashinfer-ai/flashinfer #10448，2026-12-07，`6414571fb`](https://github.com/flashinfer-ai/flashinfer/pull/10448) · [flashinfer-ai/flashinfer #10362，2026-12-07，`c6fea0b78`](https://github.com/flashinfer-ai/flashinfer/pull/10362) · [flashinfer-ai/flashinfer #9618，2026-12-07，`3a382d1c6`](https://github.com/flashinfer-ai/flashinfer/pull/9618) · [flashinfer-ai/flashinfer #10474，2026-12-07，`dcd476e13`](https://github.com/flashinfer-ai/flashinfer/pull/10474) · [flashinfer-ai/flashinfer #9767，2026-12-07，`371cd5c48`](https://github.com/flashinfer-ai/flashinfer/pull/9767)。

### FlashInfer：小batch路由消除spill，MegaMoE改流水；均需保留原测量口径

合作block路由让多个warp处理一token，避免512–1024专家、T≤4时单warp寄存器溢出；只对逐元素预处理policy和实际胜出的子域自动派发，softmax等保留原路。B200、15 warmup/100次CUPTI中位，E1024/K22/BF16/T1为16.75→8.00µs，T4仅17.15→15.01µs，是路由核时。MegaMoE BF16×MXFP8改调度、显式转换、MMA和流水深度，B200 EP16、512token/rank、均匀路由的两模型主核约少23%–24%；偏斜和global-token负载另列，不是整步提升。**建议用实际专家分布复现**，不要把不同campaign中最优stage/旧baseline表拼成累计收益。

一手来源与固定基线：[flashinfer-ai/flashinfer #10414，2026-12-08，`1517811eb`](https://github.com/flashinfer-ai/flashinfer/pull/10414) · [flashinfer-ai/flashinfer #10075，2026-12-07，`1c4f52944`](https://github.com/flashinfer-ai/flashinfer/pull/10075)。

### TensorRT-LLM：校准路由必须像真实输入，融合router还要约束驻留CTA

MoE调优dummy在DeepSeek/MiniMax路由用随机修正bias时，sigmoid分数被bias支配，384专家只激活约11–26个，容易选错tactic；现在bias置零、每个token桶用本地确定随机种子且不扰动全局RNG，真实模型bias未改。GB300四卡W4A8微基准有改善，但修的是调优代表性，不是模型路由算法本身。

DeepSeek-V4的SM103融合router GEMM+topk+量化仅在BF16、H5120/E384、M≥8192、相同输入view及可融合上下文启用；按驻留上限限制2-CTA cluster并修PDL释放，避免后继占据SM使前驱死锁。GB300冷L2图重放40次中位：M16384 NVFP4为133.25→69.73µs，500次链式replay无挂；仍是router/量化段，不是整MoE。**建议深入阅读并考虑复现真实路由分布、占用和长压**。

一手来源与固定基线：[NVIDIA/TensorRT-LLM #23368，2026-12-07，`c66fb9296`](https://github.com/NVIDIA/TensorRT-LLM/pull/23368) · [NVIDIA/TensorRT-LLM #23184，2026-12-07，`1056875fd`](https://github.com/NVIDIA/TensorRT-LLM/pull/23184)。

### TensorRT-LLM：在线专家漂移是显式可选，默认值以最终patch为准

在warmup累计直方图之外加入按轮增量指数平均（EMA）及分布一阶外推，并可在冻结后有限次数重新适配；单副本必须双射、有复制时必须覆盖所有专家，非法placement在collective前拒绝。**最终`step_ema=0.0`、`drift_alpha=0.0`、`max_readapts=0`，三者默认均关闭**；自动review仍残留“drift默认0.4”的旧描述，不能采信。在线平滑/再适配也会引入归约、广播和迁移，作者有GB300四卡及图回归；未独立测量持续漂移生产负载。**建议有热点漂移证据时考虑对照复现**，先比较迁移量、尾延迟和稳定期退步。

一手来源与固定基线：[NVIDIA/TensorRT-LLM #23186，2026-12-07，`8bf5020ec`](https://github.com/NVIDIA/TensorRT-LLM/pull/23186)。

### TensorRT-LLM：缓存预算和动态编译边界成为可观察的服务成本

Qwen4-Exp预算把QSA index-K/position页一起计入target/draft拆分，避免只计主KV。混合V2 cache manager的`is_disagg`统一放在extra kwargs，防止重复关键字或遗漏，V1不接收。GDN状态promotion不再按num_gens、记账stride和索引切片对齐生成变体，状态指针/stride/count仍专门化保向量化；作者在GB300变batch/offset验证复用一份编译核。FP4 MLA chunked prefill复用已有KV expansion，减少宽投影view保活，但所核环境的实际FP4 GPU参考测试跳过，不能据代码路径量化显存收益。**建议对应模型和有在线JIT尖峰的部署优先核查**，分别记录预算、编译次数与实际峰值。

一手来源与固定基线：[NVIDIA/TensorRT-LLM #23386，2026-12-07，`46996d2d6`](https://github.com/NVIDIA/TensorRT-LLM/pull/23386) · [NVIDIA/TensorRT-LLM #22720，2026-12-07，`405a51db7`](https://github.com/NVIDIA/TensorRT-LLM/pull/22720) · [NVIDIA/TensorRT-LLM #23388，2026-12-07，`f0fcb44ea`](https://github.com/NVIDIA/TensorRT-LLM/pull/23388) · [NVIDIA/TensorRT-LLM #23360，2026-12-07，`be5e66053`](https://github.com/NVIDIA/TensorRT-LLM/pull/23360)。

### AITER：重捕图内存复用与跨节点通信器容量查询补齐生命周期

无显式capture context时复用每设备一条capture stream，避免每次重捕图创建新stream并留下按handle索引的MoE/GEMM scratch；DeepSeek-V4.1 TP4作者定位约0.25GiB/rank/次增长，受PyTorch stream池约32条限制，并非无限泄漏。跨节点MegaMoE新增`required_vmm_bytes`，让多capacity/target/draft实例共用预先定容的CCO communicator；先构建本地SDMA资源，再占调用方rail VMM，防止缺队列fallback重建吃掉不能回收的预算。后者在两节点MI355X验证资源路径，未报告性能。**建议有sleep重捕或多实例通信器耗尽的部署优先考虑采用**。

一手来源与固定基线：[ROCm/aiter #9196，2026-12-07，`8669c82fd`](https://github.com/ROCm/aiter/pull/9196) · [ROCm/aiter #9294，2026-12-07，`f3f7f029a`](https://github.com/ROCm/aiter/pull/9294)。

### AITER：小M融合路由与NVFP4索引是不同优化域

gfx950融合biased topk、排序和MXFP4输入量化，把四短核缩为一/两核；当前限制BF16/H4096/≤512专家/单组等，Solar-Open2作者称低并发端到端最高9%，但所示M sweep为profiler核忙时，不能直接推导服务收益。gfx950 MXMOE另把BM16 GEMM1沿K分组，DeepSeek-V4 Flash TP8、1/2/4 token的完整MoE图核时1.20–1.29倍，Kimi-K3 EP8/8token约3.05倍；L2逐调用flush、三次trial中位，CSV热输入列不是同一口径。

gfx1250 MiniMax-M3.1新增直接读NVFP4索引页的prefill block scorer/fused top16和decode scorer+selector，保持pin、tie-order及稀疏page-table约定，避免完整K扩宽；仅新增op不等于所有引擎自动采用。**建议按模型/硬件/真实量化误差考虑复现**，不混合AMD两代芯片的结果。

一手来源与固定基线：[ROCm/aiter #5150，2026-12-07，`5353593cd`](https://github.com/ROCm/aiter/pull/5150) · [ROCm/aiter #9123，2026-12-07，`c65146527`](https://github.com/ROCm/aiter/pull/9123) · [ROCm/aiter #8458，2026-12-07，`edbe62c1b`](https://github.com/ROCm/aiter/pull/8458) · [ROCm/aiter #8817，2026-12-07，`3b93c8a38`](https://github.com/ROCm/aiter/pull/8817)。

### ATOM：NVFP4 MLA已形成可计容量的R1路径，当前主动排除prefix/PD/投机组合

gfx1250的DeepSeek-R1 MLA缓存由FP8每token/layer576B变384B，保留打开16token tile的BF16原值以重算尺度，尾缓冲和CSR在profile前计入预算（1536序列约1.6GiB/GPU）。仅native AITER、page64、每rank128Q头；prefix cache、chunked prefill、P/D与offload、投机、PP/CP等明确拒绝。4×MI455X、TP4+DP attention/EP、1536序列、12288 batched tokens的MLPerf offline 70208样本，输出吞吐88804.5→92431.2token/s；池容量约8.5M→12.8M token/GPU。4388题准确率FP8 80.6974、NVFP4 80.7201，但NVFP4重复运行也有两种输出，不能宣称逐位或质量提高。decode attention少1.454ms、准备段反多0.593ms，整步中位少1.489ms。**建议容量受限且符合窄支持域的offline负载考虑复现**，不要用于未支持的Agent部署。

一手来源与固定基线：[ROCm/ATOM #3491，2026-12-07，`43ef299b4`](https://github.com/ROCm/ATOM/pull/3491)。

### ATOM：专家交换在无收益时冻结；prefill粘性路由改按在途工作量

无冗余专家的`swap`策略每层最多16次跨rank交换，联合prefill行数、预计decode tile和decode行负载，首轮无有益交换就永久冻结；没有新prefill则不规划，纯D节点不会启用。需AITER tile查询接口，当前证据单机DEP8/V4.1-Flash/MegaMoE。MI355X、AgentX c512/900s，interval200相对naive的P90交互率约+1.5%、吞吐+0.2%在波动内；interval800未收敛且略退，单次主机规划还会停顿0.6–0.8s。

ATOMesh `dp_sticky`对新prefill session按未完成提示token+每请求512等价token选worker，旧session命中只计提示增长；完成/失败/取消释放负载。已建session迁移另显式可选，可能丢prefix复用。**建议深入阅读并对自己的请求长度分布做对照**；不能把更合理的负载代理等同无条件吞吐提升。

一手来源与固定基线：[ROCm/ATOM #3883，2026-12-07，`2aaec2ffc`](https://github.com/ROCm/ATOM/pull/3883) · [ROCm/ATOM #4089，2026-12-07，`73af0ad89`](https://github.com/ROCm/ATOM/pull/4089)。

### ATOM：超时输出必须在交付前拦截，状态重建不能越过真实历史边界

gfx1250 mono decode原固定256常驻CTA，在192CU设备或受mask/ISA不匹配条件下可能轮询超时仍返回token。最终host gate查询实际code object、wave、加载和occupancy，全rank同意后才运行；读到本step超时则在postprocess交付前报错，不再晚一轮只记日志。MiniMax-M3.1草稿window则把ring随P/D send-process传输，并允许Store命中超过最近状态图像后，从足够早的边界重跑prefill重建ring；后续checkpoint floor须覆盖真实draft读取窗口。真实一小时AgentX有334次重建，但相对历史参考decode仍慢2%–3%；GSM8K那次未触发重建，不能拿它单独证明重建正确。**建议相关mono/P-D状态部署优先核查，继续验证故障与跨轮恢复**。

一手来源与固定基线：[ROCm/ATOM #4126，2026-12-07，`6b80c7b35`](https://github.com/ROCm/ATOM/pull/4126) · [ROCm/ATOM #4243，2026-12-07，`afd9fd095`](https://github.com/ROCm/ATOM/pull/4243)。

### ATOM：保持打包权重地址不等于训推整链已支持热更新

gfx950 V4.1 mono登记源参数及所有派生副本，in-place更新后用`after_weight_update()`重建hi/LK打包、EPLB gate与draft相关缓冲，图地址不变；作者按字节审计并给TP2/4/8重建成本，模型greedy本身非确定。**最终PR明确整链仍被MXFP4/per-1x32 FP8 reload policy及KV清理接口阻断**，gfx1250和weight-cache daemon也仍拒绝，不能写成“V4.1 rollout已支持在线同步”。新增extensions入口只在native `ModelRunner`初始化加载，纳入compile cache key，未扩到vLLM/SGLang插件模式或diffusion；改权重值的扩展还要自行处理weight-cache安全。**建议集成人员深入阅读，整链继续观察**。

一手来源与固定基线：[ROCm/ATOM #3950，2026-12-07，`92baea3f3`](https://github.com/ROCm/ATOM/pull/3950) · [ROCm/ATOM #3960，2026-12-07，`431fe35f0`](https://github.com/ROCm/ATOM/pull/3960)。

### ATOMesh：单token prefill须保证以长度结束，才能触发Mooncake KV发送

vLLM Mooncake只在`FINISHED_LENGTH_CAPPED`发送KV；prefill即使max_tokens=1，先命中EOS/stop token仍以stopped结束，D端会一直等不到KV。router现只在P腿设min_tokens=1、ignore_eos=true并去stop设置，D腿保留客户端结束语义。作者有实际hang/smoke修复和placement/dispatch回归；共享batch函数测试不代表当前vLLM实际会走batch路径，源端引擎修复PR当时仍open。**建议混用router/引擎版本的PD部署优先核查**，这属于完成状态契约而非多等一会即可恢复。

一手来源与固定基线：[ROCm/ATOM #4240，2026-12-07，`fce1aa5f3`](https://github.com/ROCm/ATOM/pull/4240)。

### vLLM Ascend：KV池命中、sleep注册和派生权重reload分别补齐

whole-block Memcache/Mooncake与MTP共用lookahead hash约定，修复hybrid checkpoint边界掉页、重复扣lookahead及事件遗漏；P/D需相同hash/drafter配置，旧池条目将miss重建，layerwise和其它backend不自动得到同一支持域。Memcache副本可读性检查从只看第一个GVA改为any有效地址，SSD描述在前/DRAM在后不再误miss；删去的框架SSD rewarm和原生SDK带宽不应算该两行判定的性能收益。store自有Mooncake engine在sleep前释放、wake后重新注册KV物理页，支持部分失败重试；GlobalTE是另一所有权路径。

Kimi K3.1 Pro KDA把conv打包移动到layer级post-load hook，源权重加载后重建派生布局并保留storage地址；四张950DT、四层合成模型、同checkpoint reload的六组输出/logprob吻合，不代表完整大模型全部重载协议。量化PWAL同时改用`replace_parameter/refill_derived`保持Parameter身份、loader metadata和图地址。**建议sleep/训推换权重、KV池与MTP组合优先做生命周期回归**。

一手来源与固定基线：[vllm-project/vllm-ascend #23957，2026-12-07，`2674a9dc5`](https://github.com/vllm-project/vllm-ascend/pull/23957) · [vllm-project/vllm-ascend #23875，2026-12-07，`643831e6a`](https://github.com/vllm-project/vllm-ascend/pull/23875) · [vllm-project/vllm-ascend #24005，2026-12-07，`530e913bb`](https://github.com/vllm-project/vllm-ascend/pull/24005) · [vllm-project/vllm-ascend #21554，2026-12-07，`f18d1589a`](https://github.com/vllm-project/vllm-ascend/pull/21554) · [vllm-project/vllm-ascend #24013，2026-12-07，`30516c457`](https://github.com/vllm-project/vllm-ascend/pull/24013)。

### vLLM Ascend：混合缓存几何与C8传输由真实page布局决定

MiniMax-M3.1在A2/A3可用C8 sparse KV/index cache的MooncakeV2直传，INT8 K/V和FP32每token K尺度共置page，按真实stride暴露组件view；需C8 checkpoint的V校准，draft仍BF16，A5/310P不启用。早期A3硬件与901项测试早于A2 capability及最终per-layer packed layout追加；最终追加仅CPU/AST核实，没有新的A2/NPU重跑。P/D两侧`--kv-cache-dtype`要配套。combined dense attention view改按独立V head宽度拆页，并在reshape处验证共享backing跨度；hybrid coordinator公开各组resolved block size，使DCP target与replicated draft保持不同几何，不能用一个全局block size替代。

C8 V-scale block回收从逐block切片/copy改每entry一次索引写，device index复用、先完整校验再写；Qwen3.5-397B W4A8C8、128K/1输出、160请求c16、DRAM pooled P/D作者报告相对HBM前缀基线的吞吐损失−16.3%缩至−1.7%，但原文未充分给卡型/卡数，不能跨部署比较。**建议长上下文C8池部署考虑复现**，先确认page比例、scale补写及命中语义。

一手来源与固定基线：[vllm-project/vllm-ascend #24090，2026-12-07，`e7c43c608`](https://github.com/vllm-project/vllm-ascend/pull/24090) · [vllm-project/vllm-ascend #23672，2026-12-07，`645045911`](https://github.com/vllm-project/vllm-ascend/pull/23672) · [vllm-project/vllm-ascend #24179，2026-12-07，`ab67c11bb`](https://github.com/vllm-project/vllm-ascend/pull/24179) · [vllm-project/vllm-ascend #24792，2026-12-07，`baf1ebcf6`](https://github.com/vllm-project/vllm-ascend/pull/24792)。

### vLLM Ascend：layerwise主机准备减负，Push/Pull对照不能冒充优化前后

MooncakeV2把block映射、地址准备向量化为uint64数组，共享group偏移并合并连续段；metadata POST改一个async事件循环，超过旧32线程上限，同时保留失败/不确定发送/关闭drain约定。最终额外预分配相对已含早期优化的中间revision，131K prefix/44假定full-attention层、mock transport、单CPU七次中位，64/128固定请求batch的地址准备少15.0%/15.6%；**不是整PR对main的NPU加速**。真实A3 Qwen3.6-35B BF16的512突发、64K/32输出比较同候选Push与Pull：前者完成较快但总server CPU更高，小样本尾延迟未证显著。

例子proxy另减少重复deep copy并默认四worker/port9000；多worker callback需9001–9004等对应端口，worker重启不会恢复中断请求。所示+2.62%是mock P/D、单worker对优化四worker组合。**建议主机瓶颈明确的PD服务深入阅读并分项复现**，将架构模式、worker数与代码优化分开对照。

一手来源与固定基线：[vllm-project/vllm-ascend #24305，2026-12-07，`fa0963370`](https://github.com/vllm-project/vllm-ascend/pull/24305) · [vllm-project/vllm-ascend #24456，2026-12-07，`ae51b78c2`](https://github.com/vllm-project/vllm-ascend/pull/24456)。

### vLLM Ascend：空闲DP仍执行远端专家，EPLB计数不能被dummy标签抹掉

算子计数的MC2/FusedMC2/All2All路径中，空闲数据并行（DP）rank依然执行忙rank发来的专家token；旧dummy suppress清门禁导致这部分真实工作不进专家负载均衡（EPLB）。AtlasA3、Qwen3-30B W8A8、DP4×TP4/EP16、单请求旧实现中12个idle rank做了76% token-expert对却被丢弃。最终仅给idle dummy recording开窄窗口，预热/capture的合成路由仍不记，step仍抑制；不是恢复之前已撤回的全局旧机制。token_repeat监测另把连续阈值从逐token改每step末判一次，MTP一次多accepted token不再误消耗多步告警额度，默认1也不再捕中间已消退的峰值。**建议启用EPLB或MTP runtime guard的部署优先核查**，计数单位会改变运维观测。

一手来源与固定基线：[vllm-project/vllm-ascend #24348，2026-12-07，`09ffc5b75`](https://github.com/vllm-project/vllm-ascend/pull/24348) · [vllm-project/vllm-ascend #24706，2026-12-07，`2030d0815`](https://github.com/vllm-project/vllm-ascend/pull/24706)。

### Ascend Engram：worker贡献共享DRAM，容量收益与远端访问代价并存

`engram_config`统一本地HBM、Host UVA、embedded MemFabric pool与独立owner；worker可贡献DRAM，D-only持表、P零容量消费。A2为AICPU/RDMA、A5为AICPU/URMA，A3有映射时融合查表/反量化。DeepSeek-V4.1无池host offload默认由部分A3旧local-VMM路线变HostRegister UVA，这是真实行为迁移，不能当纯配置重排。

A3两节点的共享池移除一整表副本、逐行检查通过，decode TPOT几乎持平；单次8K prefill trace的gather/dequant核0.645→1.583ms，remote更慢但不等于整体关键路径倍数。A5另有功能与较低TTFT/TPOT作者数据，缺throughput/graph/准确率条件，不能混用A2/A3配置；所核完整生成**不是完整分离P/D KV传输链**。**建议容量受限的Engram部署深入阅读，先做容量/访问/拓扑三项对照**。

一手来源与固定基线：[vllm-project/vllm-ascend #23117，2026-12-07，`ae56f4084`](https://github.com/vllm-project/vllm-ascend/pull/23117)。

### cuDNN BI：split和调度受工作集、workspace约束；D256这次有意改bits

BI默认plan按decode swap-AB、prefill PackGQA和长KV小grid split选择，再按整体KV是否进L2、每chunk活跃query行数细化。gathered small-page split只在D64/D128、足够chunk及FP32 partial≤1GiB时扩域；D256 page2/4实测慢4%–17%，故没有照搬。≤32chunk的fixup改warp内按原顺序折叠，保原bits。

D256绝对chunk由2048改512key，提高短KV并行度，**本次有意一次性改变该未正式发行BI类的bits**；B300 BF16/32Q8KV/page16/CUDA图，B1 KV8K 23.7→11.9µs，但KV32K 45.8→53.2µs、B1 4K prefill221→276µs。不能把“批不变”当跨版本bits不变，或把8K收益泛化全部长度。**建议需要BI的引擎按完整长度/批量网格复现并固定版本**。

一手来源与固定基线：[NVIDIA/cudnn-frontend #3195，2026-12-07，`3bf257105`](https://github.com/NVIDIA/cudnn-frontend/pull/3195) · [NVIDIA/cudnn-frontend #3273，2026-12-07，`de5e9575a`](https://github.com/NVIDIA/cudnn-frontend/pull/3273) · [NVIDIA/cudnn-frontend #3274，2026-12-07，`70e257471`](https://github.com/NVIDIA/cudnn-frontend/pull/3274) · [NVIDIA/cudnn-frontend #3258，2026-12-07，`98c6a5c9b`](https://github.com/NVIDIA/cudnn-frontend/pull/3258) · [NVIDIA/cudnn-frontend #3205，2026-12-07，`90ed387e9`](https://github.com/NVIDIA/cudnn-frontend/pull/3205)。

<a id="topic-5"></a>
## 开源工程

### Molmo3与KLM兼容修复（Ai2/Minima Labs，12月7日）：生成接口升级也会影响状态和结构化空结果

Molmo3的4B/8B remote代码更新：空坐标“found none”标签现在解析为带空列表的typed元素，保留可供后续轮次回传的文本，并支持自闭合tracks/box3d标签；modeling代码同时适配Transformers5.26。8B固定`b00d957b`的README、配置与权重对象未变，本轮是运行代码修复。[8B处理器](https://huggingface.co/allenai/Molmo3-8B/blob/b00d957bc9516a4483c7ee83d63718c25a53c108/processing_molmo3.py) · [4B版本](https://huggingface.co/allenai/Molmo3-4B/tree/652d8f8166420a34bab1cde0a841290eb1c43f4d)

KLM1.6/Chat修复Transformers5.24之后`past_key_values`→`cache`契约：按返回类型字段选择名字，同时接受新旧输入，并用实际cache长度只截取未处理token。已核1.6前后树只有`modeling_klm.py`变化，不能写成新权重。[KLM固定实现`9290c15c`](https://huggingface.co/MinimaLabs/KLM-1.6/blob/9290c15c1bcff3f72c23ed63d2d1305b6f1c46a6/modeling_klm.py) · [Chat版本](https://huggingface.co/MinimaLabs/KLM-1.6-Chat/tree/8fb7672abf4334913d92627c1bd2b568e0c7e5c1)。**建议使用remote code且升级Transformers的部署考虑采用并回归**空结果、多轮缓存和长输出；本轮未执行模型推理，未报告速度收益。

### H2O-Lightning-4B v2.0.6（H2O.ai，12月7日）：公开评测的原始概率与默认服务门限重新对齐

同一v2.0权重的新服务版本在`decision_index`模式关闭0.801 yes/no commit floor，`aa`与`jevbench`保留，并在`/health modes.<mode>.noul_floor`披露。此前公开63.91文本/69.98视觉分数来自**加入该floor之前的原始reads**；v2.0.6让该模式直接重现原始返回语义，而不是报告一次新训练或新基准提升。已有校准拟合包含这些公开题，文本/视觉分数仍为in-sample；本次改动没有消除污染。[固定卡/服务`0035e3cf`](https://huggingface.co/h2oai/h2o-lightning-4b/tree/0035e3cf8c9945d227c49a55e5eef725090cd0e5) · [逐行评测披露`62419246`](https://huggingface.co/datasets/h2oai/h2o-lightning-4b-decision-index/blob/624192469d279987e380c7b8d0066695a2a3dbbe/README.md)

**建议考虑采用此版本做复现**，固定专用vLLM`a36449a1`、双向读取与mode，复核门限前后概率。旧v2.0评测每分片环境/状态未保存，只有两台server起始health记录；stock vLLM会走不同的单向fallback，不可视为同协议。

### OCRia-nano v1.5.0（LlamaIndex，12月7日工件）：多模态LayoutNet与识别器已换，旧卡片指标未随之刷新

固定`ed2c3847`提交注明multimodal LayoutNet768、axial table head及h=48多语种v5；前后文件树确认检测器、拉丁/CJK/RTL/world识别器、LayoutNet ONNX对象变化，并新增`tablenet_axial.bin`。**README与config未变**，仍保留旧8.1M参数、ParseBench59.2和16vCPU27.8页/秒说明；不能把这些自动当成v1.5.0重测结果。[固定版本及变更](https://huggingface.co/llamaindex/OCRia-nano/commit/ed2c3847a05b3e3294244d3efa2b027dcdae8c02)

**建议继续观察版本匹配和新验收。** 对采用LiteParse作为RAG/Agent文档入口的团队，这是会改变解析输出的工件更新，应把模型bundle和解析器同时固定。模型许可仍有企业收入/融资及竞争产品限制，不能由运行器Apache-2.0推定权重许可相同。

### Twinkle论文：共享基座和操作级API节省多租户显存，同时串行化租户更新

**机构／作者团队：阿里ModelScope、中国招商银行。** 12月4日09:37 UTC提交、12月7日目录公告，`2612.07153v1`，补录技术报告而非新项目首发。把forward/backward、优化器步和采样作为远端操作，客户端组合SFT/DPO/GRPO；每租户持有独立adapter及优化状态，共用常驻基座。Transformers/Megatron与GPU/Ascend后端使用相同操作合同。[§3–5、§9](https://arxiv.org/html/2612.07153v1)

三个租户共享284B DeepSeek-V4-Flash-0731、32NPU：单设备54.09GiB专属部署对55.40GiB共享部署，65.9%节省是相对**三套专属部署的总量**；每update8.70→9.13s，但单租户更新间隔26.82s。副本内操作串行，不能将4.9%均摊开销当每租户只有4.9%降速。四租户9B200步loss差与两次单租户重复噪声相当，尚非任意工作负载隔离证明；GRPO对verl只看30步reward范围。

**建议深入阅读并考虑部署协议复现。** [固定代码`708d538a`](https://github.com/modelscope/twinkle/tree/708d538ac8f7cfc3d7204506c3eaba2c94937c25)的README与教程已打开；本次价值为论文披露的共享、时延、隔离取舍。本轮未全面审计其算子或多租户状态，NPU具体型号等按报告Appendix G复核；论文平台成本不可直接对比外部服务售价。

### Nacra：把环境试验的租约、故障归因与可追溯轨迹独立成控制面

**机构／作者团队：华盛顿大学、Impossible AI、MIT等。** 12月3日21:39 UTC提交、12月7日目录公告，`2612.06559v1`，补录。轻量单进程守护程序用SQLite WAL和追加事件链持有trial状态；epoch fencing拒绝失效worker提交，op_id幂等去重，基础设施失败和模型失败分离。worker对外连接、环境适配Harbor/OpenEnv/NeMo Gym，轨迹用可寻址压缩包和可重建列式目录归档。[§3–7、§10](https://arxiv.org/html/2612.06559v1)

六worker槽、三个1Hz读者加事件跟随器下约344 commits/min；八槽约350即单进程Python CPU瓶颈。这是控制面归档率，**不是LLM rollout或RL训练吞吐**。705.9MB合成轨迹存储测试在热页缓存、单线程下比较随机读与训练扫描；长期吞吐、海量logprob列式主存储、全适配器沙盒覆盖仍列为后续工作。故障注入和2144次HTTP/15角色MCP授权检查是作者测试，非独立安全审计。

**建议考虑复现故障协议与轨迹格式。** [Apache-2.0代码`e910b12f`](https://github.com/mendotaAI/nacra/tree/e910b12f4bd14f4213273764e4c76ef14d2540f0)及README已核（该head的12月6日依赖维护不是单独技术事件）。应先量真实任务环境启动、评分和每token数据量；未证明替代成熟多节点RL控制栈即能加速训练。

### SKS：保留复合优化中的可执行备份，有收益但还没有等同廉价自动调优

**机构／作者团队：湖南大学。** 12月4日提交、12月7日目录公告，`2612.07459v1`，补录。一次LLM生成同时给主要实现与至多一个核心改动备份；主要方案没达局部门槛时保存可单独测试的备份，选择评分把剩余预算与备份后续价值计入，允许先过短期回退再组合。[§3–5、Appendix A](https://arxiv.org/html/2612.07459v1)

同RTX4090、gpt-6-luna high、59个共有KernelBench任务、每题最多20候选槽、同checker/计时：几何均值相对PyTorch eager2.196倍，最强Greedy2.136倍；达1.05倍的任务37对29。133份备份75通过正确性、11改进当前最佳、4题首次由备份达标。每测试备份仍消耗完整槽，失败生成也计槽，预算并非免费；比较只是这59个单算子任务，原始60题有一题因各方法结果不齐排除。

**建议观察并借鉴备份评估机制。** 需看独立seed、生成API成本、计时噪声及真实融合负载，不能把2.196倍归因备份（该数对eager而非其他搜索法）。本轮只核论文未核项目可运行交付，不当作已成熟的生产编译优化器。

以下按本轮打开的官方release、PR正文/最终文件patch筛选；commit目录覆盖的是默认分支，不是所有分支merged-at历史。日期为UTC，默认**已合主干不等于正式发行**；Transformers v5.27另按tag界定。PyTorch ghstack以观察到的主干commit认定；作者实验未由本轮独立重跑，历史头、组合对照和未验证条件保留在段内。

### Megatron-LM：对称池少留整块权重，BAGEL峰值显存下降而整步基本持平

**项目/日期/固定版本：**NVIDIA/Megatron-LM；[#10140](https://github.com/NVIDIA/Megatron-LM/pull/10140)（2026-12-07，[`5a5cd566b6`](https://github.com/NVIDIA/Megatron-LM/commit/5a5cd566b671e56948e65d60378e51e09795bf42)）。

MFSDP初始化临时未分片权重时不再进入对称内存池，防止后续小而持久的shard复用并占住完整权重块；实际all-gather仍在所需位置重新进入对称池，未删通信对称内存能力。贡献者的8×B200、BF16 BAGEL ZeRO-3快照中，前3步、所观测rank0–3峰值allocated从100.05降至76.36GB，rank0活跃池块27.40→3.71GB；配对运行各15步，末两步均时4.830→4.828s。

这是**显存改进，尚无整步加速证据**。Nsight里累计reduce-scatter核时间反而700→921ms/GPU/步，大部分差额在最后一张可见GPU进入前；不能单据累计核时判断通信变慢。建议考虑复现对称池碎片与持久分片占用，保留模型、rank覆盖及采样区间条件。

### Megatron-LM：TE权重梯度直写reduce-scatter输入，MCore适配开关尚未放开

**项目/日期/固定版本：**NVIDIA/Megatron-LM；[#10156](https://github.com/NVIDIA/Megatron-LM/pull/10156)（2026-12-07，[`a3ce7355d8`](https://github.com/NVIDIA/Megatron-LM/commit/a3ce7355d88bbcf97de59f959c2daf112c275e71)）。

MFSDP v2根据TE模块的`fuse_wgrad_accumulation=True`识别融合组，把参数`main_grad`绑定到reduce-scatter输入视图。反向前在内层归约流分配清零，并提前一层准备下一组；计算流等待对应event，避免TE先写后清。bias/LayerNorm等仍走autograd梯度拷贝；无需DP-inner归约的专家直接累积到main_grad，最后统一缩放。

关键边界是**MCore adapter仍拒绝v2的`gradient_accumulation_fusion`**，配套#9467另行跟进；不能把底层库接口已合入写成常规MCore训练已可打开。作者只跑1/2张H200，4卡HSDP和GB200 MXFP8用例未跑。建议深入阅读流间等待及多microbatch生命周期，当前未给整模型速度百分比。

### Megatron-LM：MXFP4导入同时限制解码临时量和分组缓存寿命

**项目/日期/固定版本：**NVIDIA/Megatron-LM；[#10064](https://github.com/NVIDIA/Megatron-LM/pull/10064)（2026-12-07，[`84d1f6c57b`](https://github.com/NVIDIA/Megatron-LM/commit/84d1f6c57b2aa7a60e2198a380ea44540ed30aaf)）。

GPT-OSS导入用256项双值查表替代每字节两个int64 nibble索引，默认最多262,144行一块转换；同时按最后一个本地消费者释放已解码的分组权重，避免全部层常驻。DGX Spark的20B发布权重、首层32专家gate/up：CPU附加RSS 5636→1036MiB，GPUallocated 5905→1300MiB；仅把旧路径改成同小chunk也已降到1170/1419MiB，应分开计算分块和解码实现的收益。

单独换decoder仍触及74GiB cgroup限制，配合缓存寿命修复才完成53.2s导入，进程RSS峰56.8GiB/cgroup峰64.1GiB。作者对全部1536专家投影逐BF16位比较，并通过后续有界writer导出核对411张量；后者依赖另PR，不能全归本次。建议导入大MoE时考虑复现主存峰值，别把转换速度当服务性能。

### Megatron-LM：检查点尊重RNG保存策略，TP转换保留目标序列分片

**项目/日期/固定版本：**NVIDIA/Megatron-LM；[#10147](https://github.com/NVIDIA/Megatron-LM/pull/10147)（2026-12-07，[`141be9aabb`](https://github.com/NVIDIA/Megatron-LM/commit/141be9aabb8fefa0e771e02d46a8c75e0d617ed1)）；[#9251](https://github.com/NVIDIA/Megatron-LM/pull/9251)（2026-12-07，[`c7601db20c`](https://github.com/NVIDIA/Megatron-LM/commit/c7601db20cc4b4721f9cac67396da4b46ebb6152)）。

保存/加载随机数生成器（RNG）状态现在分别受`checkpoint.save_rng`及`load_rng`控制，避免禁用时仍收集或要求RNG键。转换器另把`tensor_parallel_num_sequence_shards`和`gtp_remat_num_sequence_shards`留在目标侧，防止TP1源参数覆盖TP>1的sequence-parallel目标，导致写文件前即因1不能整除4而退出。

建议恢复训练或转换MoE检查点时优先核对。转换PR有直接参数回归，完整Mixtral TP4多GPU转换未跑；RNG变更也不构成跨拓扑逐位恢复保证。

### Megatron-LM：推理内部socket改为本机默认，并对跨连接资源设限

**项目/日期/固定版本：**NVIDIA/Megatron-LM；[#7846](https://github.com/NVIDIA/Megatron-LM/pull/7846)（2026-12-07，[`5d4a05481d`](https://github.com/NVIDIA/Megatron-LM/commit/5d4a05481de2dd28022c63f76c183156e8dbae71)）。

前端客户端/引擎socket默认localhost，远端绑定需显式配置；全连接共享请求数/字节限制，超限返回retry，同时校验可进入checkpoint的输出文件名，并拆清HTTP host与引擎coordinator地址。解决的是内部通信暴露与跨连接累计占用边界，不是新增模型能力。

作者1KiB/256KiB/8MiB dummy请求对照中大部分区间跨零，不能据吞吐表宣称加速。建议采用动态推理服务的团队阅读地址/限额迁移，跨主机部署须显式核对新默认。

### TorchTitan：MTP重排FSDP gather，约1GiB换更短embedding驻留与通信

**项目/日期/固定版本：**pytorch/torchtitan；[#6248](https://github.com/pytorch/torchtitan/pull/6248)（2026-12-07，[`52afce3e11`](https://github.com/pytorch/torchtitan/commit/52afce3e11fcac19f541513f2fb742916972d397)）。

多token预测（MTP）循环让输入embedding保持展开至最后预测深度，再reshard；最后主干层预取embedding与首MTP层，最终norm移到MTP后，避免输出head在整个循环中过早驻留。无chunked loss时改为拼接各深度hidden后只调用一次head，减少反向重复gather；DeepSeek-V4 MTP也可用chunked loss。

前一版embedding单项在16B、3预测深度、4节点×4GH200上吞吐+1.4%–1.6%，峰值约+1GiB，**不是最终全部改动的独立收益**。head一次调用改变梯度求和顺序，单步grad norm约1e-6相对变化，10步loss至7e-5；非chunked路径还有hidden/logits梯度拼接开销未测。建议考虑复现通信次数与驻留，不要求全路径逐位相同。

### TorchTitan：DistMuon局部Triton核约快2.5%，完整训练步未显示稳定改善

**项目/日期/固定版本：**pytorch/torchtitan；[#6029](https://github.com/pytorch/torchtitan/pull/6029)（2026-12-07，[`32010338b2`](https://github.com/pytorch/torchtitan/commit/32010338b2a7e9cc7ae5b234d659c4b3cd1fb018)）。

实验性私有`optimizer._set_kernels("triton")`只替换动量/Nesterov准备、Newton–Schulz归一化除法、weight decay/update，默认仍PyTorch；NS矩阵乘、归约和分布式通信均未改。核显式保留FP32/BF16舍入。

2×H800、裁剪6层/8专家top4 DeepSeek-V4 Flash、FSDP2+EP2，各15步、取6–14步最慢rank中位数，两次运行优化器205.6→200.5ms，但整步约4.70–4.73s未稳定改善；首次优化器调用0.9→6.0s，含初始化/JIT。建议继续观察或在优化器占比更高负载复现，不能把局部2.48%当训练收益。

### TorchTitan：同一融合router覆盖训推，padding路由也从四次launch缩到一次

**项目/日期/固定版本：**pytorch/torchtitan；[#6445](https://github.com/pytorch/torchtitan/pull/6445)（2026-12-07，[`4d07871da2`](https://github.com/pytorch/torchtitan/commit/4d07871da2df73512d1e0b754404d20610a74ead)）；[#6527](https://github.com/pytorch/torchtitan/pull/6527)（2026-12-07，[`ccb31f61f4`](https://github.com/pytorch/torchtitan/commit/ccb31f61f411634785483fa67c008512c8a7a1a3)）。

可选override将softmax/top-k/gather/重归一化及routing map融合，训练另有反向核并复用保留的routing decision，训练器/生成器选择同类，避免只换推理router形成失配。仅精确`TokenChoiceTopKRouter`、CUDA非ROCm、softmax、专家≤1024/top-k≤32；DeepSeek等子类保持原路由。16token/512专家top10示例由约12核/19µs到单核约4.7µs，不能直接当整步提速。

普通模式尽力复现stock逐位；batch-invariant模式虽融合router自身跨batch一致，但stock重归一化被改写，4096token例约21%权重差≤2ULP，不能笼统称对stock逐位。另Dist-MoE推理的padding专家ID=-1/score=0由两组masked_fill四次launch合成一次，训练仍eager。建议深入阅读路由顺序和重计算保持的合同，再复现整个RL步。

### TorchTitan：微批和权重迁移统一transport，资源寿命成为关键边界

**项目/日期/固定版本：**pytorch/torchtitan；[#6163](https://github.com/pytorch/torchtitan/pull/6163)（2026-12-07，[`b1fb9467b3`](https://github.com/pytorch/torchtitan/commit/b1fb9467b362d9cb593070dcbb6426d371bd39ca)）；[#6393](https://github.com/pytorch/torchtitan/pull/6393)（2026-12-07，[`f02b24fcae`](https://github.com/pytorch/torchtitan/commit/f02b24fcae85b82e2f7caa6fc418edaec3ccfb5b)）。

微批从Monarch RDMABuffer迁移为NIXL `torch.distributed._transport`：大张量16字节对齐拼入注册一次、只增长的CPU池，读者每微批一次read，成功gather后才还range；失败直接结束run，避免仍在途读访问已复用range。代价是CPU memcpy、无上限池增长、进度线程占一核；不再支持Mooncake微批后端。

3节点×4GB300、Qwen3-30B-A3B DAPO-Math、8步的跨主机读取约119→50ms/步，**基线Monarch禁用了ibverbs、走TCP，候选NIXL/UCX走InfiniBand**；不能解释成同网络API优胜，训练前反向每微批1.143s相同。权重同步另用`read_batch_async`合并288范围，2GB200主机read 9.17→0.76ms、stage/read/load 14.17→5.75ms，需12月4日起nightly。建议深入阅读池地址注册和成功释放边界，并按实际网络重做对照。

### TorchTitan：稀疏indexer训练热点分四步优化，层数乘法仍是估算

**项目/日期/固定版本：**pytorch/torchtitan；[#6551](https://github.com/pytorch/torchtitan/pull/6551)（2026-12-07，[`d3cd016bb6`](https://github.com/pytorch/torchtitan/commit/d3cd016bb63ae9bffb6543a871793611f4093cf2)）；[#6552](https://github.com/pytorch/torchtitan/pull/6552)（2026-12-07，[`b90e1b5113`](https://github.com/pytorch/torchtitan/commit/b90e1b5113054dd3d32019e520e0e65d23baaef7)）；[#6553](https://github.com/pytorch/torchtitan/pull/6553)（2026-12-07，[`70b0358e22`](https://github.com/pytorch/torchtitan/commit/70b0358e22f4844c3ae9a032e517a772a43bf121)）；[#6578](https://github.com/pytorch/torchtitan/pull/6578)（2026-12-07，[`db0c39bf01`](https://github.com/pytorch/torchtitan/commit/db0c39bf0126863c53184d0b230fb8db8cf1a391)）。

teacher分块scale/LSE/exp/head-sum、score加权ReLU归约及KL loss进入独立local_compile区；CUDA BF16/FP16 teacher用低精度输入、FP32输出bmm替代双输入FP32 einsum；索引gather保持int32，避免转int64。只涉及训练的indexer loss，不改善decode/prefill。

GB300局部测量中teacher bmm的Kimi K3.1-Pro 4K例约快62%、调用峰少906MiB，但相对FP64误差3.26e-7→9.21e-7；batch-invariant/CPU/FP32保留旧路。score核DeepSeek-V4 Pro 8K约少3.95ms/调用、峰少2GiB；int32组合模块16K少1.618ms、**实际层峰**少492MiB。PR表中的×24/30层微批节省均为外推，未给整步，不可相加宣称整机收益；另付出若干秒冷编译。建议考虑按此四步做有数值检查的局部复现。

### TorchTitan：注意力输出门融合减少中间舍入，整层收益远小于算子收益

**项目/日期/固定版本：**pytorch/torchtitan；[#6550](https://github.com/pytorch/torchtitan/pull/6550)（2026-12-07，[`e4768e6395`](https://github.com/pytorch/torchtitan/commit/e4768e6395b950576051071e82e70cd4602d4efb)）。

Kimi MLA/DSA的sigmoid×output进入batch-invariant local_compile，省掉完整BF16 sigmoid中间张量。GB300、T=16K、BF16门算子前反向0.564→0.310ms；但早版整MLA层同T prefill 5.2173→5.2068ms，未测整模型。融合将两次BF16舍入变一次，FP64最大误差反而下降，仍非逐位。

某些无graph短decode微基准慢约20%，新区域也有冷编译成本。建议有大token训练门控热点时考虑复现，不能用45%局部减少代表网络提速。

### verl：训练engine删除BSHD路径，只接受packed/remove-padding输入

**项目/日期/固定版本：**verl-project/verl；[#9077](https://github.com/verl-project/verl/pull/9077)（2026-12-07，[`e48b74c56b`](https://github.com/verl-project/verl/commit/e48b74c56b61b1b7e4be33a40e2a4689b717d5e5)）。

FSDP、Megatron、VeOmni、TorchTitan和Automodel engine移除`use_remove_padding=False`分支，初始化及输入/输出路径遇False直接ValueError，Megatron统一THD并清理对应CI。属于有实际兼容影响的主干变更，不能描述为纯重构或仍保留开关回退。

作者Qwen3-0.6B在多engine测了logprob参考、训练与False拒绝，CPU226过/10跳，GPU4过；不构成所有VLM/并行组合通过保证。建议升级前检查旧BSHD配方和自定义engine适配，采用应以packed路径为验收基线。

### verl：SGLang 1.0权重更新加管理会话，嵌套HF配置可递归合并

**项目/日期/固定版本：**verl-project/verl；[#9078](https://github.com/verl-project/verl/pull/9078)（2026-12-07，[`4f35088dd0`](https://github.com/verl-project/verl/commit/4f35088dd0e9ff4b914a42db3f6b1ba05e07628e)）；[#9081](https://github.com/verl-project/verl/pull/9081)（2026-12-07，[`8fe1cc2a81`](https://github.com/verl-project/verl/commit/8fe1cc2a81fb97858342081de4aec0ecb7b3f3cd)）。

rollout固定SGLang1.0、torch2.14.1/vision0.29.1、Transformers5.18，cu130统一torch2.14 wheelhouse；begin/end weight-update session以try/finally封闭，传播admin key，并在end时完成量化重处理与graph地址保持，删除旧兼容shim。单机Qwen3-0.6B验证启动、sleep/wake、指标及权重同步，不能外推多节点失败原子回滚。

另`update_model_config`对dict递归合并，None/缺失属性用深拷贝初始化，修复`rope_scaling`/`quantization_config`等Hydra嵌套覆盖的AttributeError，并测不与调用方dict别名共享。建议按整套依赖复现更新/休眠生命周期；这是管理协议迁移，不只是版本号提升。

### TRL：AsyncGRPO改为全优化步token归一化，错误裁剪区间直接拒绝

**项目/日期/固定版本：**huggingface/trl；[#8729](https://github.com/huggingface/trl/pull/8729)（2026-12-07，[`ddadb307b5`](https://github.com/huggingface/trl/commit/ddadb307b55c8b358d12a8c9d6034bb278f4f705)）；[#8822](https://github.com/huggingface/trl/pull/8822)（2026-12-07，[`84aac86777`](https://github.com/huggingface/trl/commit/84aac867778bee7e6057af5bfc5ffc7ee21d5a32)）；[#8820](https://github.com/huggingface/trl/pull/8820)（2026-12-07，[`4e40efbafb`](https://github.com/huggingface/trl/commit/4e40efbafb532dd205fbd3373f8b50815d4ef17e)）。

过去每微批按本批token归一化再平均，100与900token两批均值2和0.5时得到1.25，而全步token均值应0.65；AsyncGRPO/AsyncDistillation现在累加已有`global_n_tokens`，除以全步计数并补偿分布式梯度平均，不额外通信。teacher缺信号的token仍按completion计数，PR明确有轻微欠缩放的例外。

另重要性采样上下界倒置会使所有token被mask、loss=0却继续跑，现在初始化拒绝；AsyncGRPO也补齐单进程多GPU误用nn.DataParallel的拒绝。建议优先复核已有梯度累积RL结果与配置，升级改变实际目标权重，不能从训练loss走势直接延续旧对照。

### TRL：按全步内长度排序与逐微批裁padding，部分目标的语义会改变

**项目/日期/固定版本：**huggingface/trl；[#8737](https://github.com/huggingface/trl/pull/8737)（2026-12-07，[`e3ebfda0cb`](https://github.com/huggingface/trl/commit/e3ebfda0cb789fb357f238d0f4a02fc20df85487)）。

GRPO/RLOO/Distillation仅在每个优化步拥有相同样本集合的范围内稳定按completion长度排序，再裁掉本微批全部为空的尾列，尊重`pad_to_multiple_of`及多轮重用归属。Qwen3-0.6B/GSM8K/4096tokens/H100作者报告训练部分每步-56%、含生成-30%，是该负载结果。

DAPO、GRPO、Dr.GRPO及蒸馏主loss梯度只受舍入影响；**BNPO、entropy bonus、top-entropy quantile<1、MoE aux按微批计算，分组变化会改变结果**。建议考虑复现padding减少，同时逐项核对训练目标，不能概括为所有loss完全等价的无损加速。

### TRL：蒸馏backbone回到autocast，offload的LM head在投影前显式物化

**项目/日期/固定版本：**huggingface/trl；[#8739](https://github.com/huggingface/trl/pull/8739)（2026-12-07，[`1b3f26e639`](https://github.com/huggingface/trl/commit/1b3f26e639cdd80f81e1f9878d8f3dd22e9bd166)）；[#8762](https://github.com/huggingface/trl/pull/8762)（2026-12-07，[`ee5dab7366`](https://github.com/huggingface/trl/commit/ee5dab7366f44c37d49af9858fbe23f9886498af)）；[#8741](https://github.com/huggingface/trl/pull/8741)（2026-12-07，[`ef29184f3a`](https://github.com/huggingface/trl/commit/ef29184f3a814d4bad8db00922a8f435a339f68a)）。

直接调用学生backbone绕过Accelerate挂在总forward的autocast，导致`bf16=True`仍FP32训练；现包入`accelerator.autocast()`。蒸馏也不再把只属于causal-LM的`logits_to_keep`传给backbone，修复旧Transformers PhiMoE组合。

融合head及teacher loss直接读权重时，CPU/disk offload参数可能仍为meta；用`align_module_device`在投影作用域加载并恢复，H100新增失败前/通过后测试覆盖。建议检查蒸馏精度/显存记录和offload teacher，属于实际执行精度/可用性修复，未证明质量提升或普遍提速。

### TRL：奖励前向不留KV，服务logprob上限避免挤占缓存预算

**项目/日期/固定版本：**huggingface/trl；[#8766](https://github.com/huggingface/trl/pull/8766)（2026-12-07，[`3c2a8de24d`](https://github.com/huggingface/trl/commit/3c2a8de24d2385f5c37d1c93a712993cdfb75eeb)）；[#8799](https://github.com/huggingface/trl/pull/8799)（2026-12-07，[`244a1e88a0`](https://github.com/huggingface/trl/commit/244a1e88a0c9e5228b46b8fdfa5bf0a0c64b6aeb)）。

GRPO/RLOO/OnlineDPO/SDPO对模型型奖励在text config禁用无后续用途的KV；H100 BF16、8条×4096随机token，0.6B奖励峰5.5→2.0GiB/209→197ms，8B为21.9→17.4GiB/1104→1088ms，评分逐位相同，非整RL步测量。

`trl vllm-serve`不再强制`max_logprobs=-1`，默认cap100，纯生成例用20，避免vLLM0.34 extensible KV按全词表prompt-logprob预留。H100/Qwen3-0.6B/8192预算/50%显存例reserve12.22→0.89GiB，KV229376→343552token；超过cap的蒸馏top-k需显式配置。建议优先采用并复核自己的logprob合同。

### TRL：权重同步尊重服务端保留表，但训练侧gather尚未省掉

**项目/日期/固定版本：**huggingface/trl；[#8793](https://github.com/huggingface/trl/pull/8793)（2026-12-07，[`a8559290f7`](https://github.com/huggingface/trl/commit/a8559290f7154c9222bf619e38dc29aaaf03e0d8)）。

AsyncGRPO、AsyncDistillation及GRPO/RLOO server模式从`/server_info`读取`sleep-preserve-parameter-names`并跳过发送。Qwen4-35B-A3B/H100例保留41GB n-gram表，sync22.6→1.75s；**当前各进程仍先gather这些权重，再由客户端丢弃**，不能写成训练通信和内存也同步节省。

建议考虑保留不变大表，但服务端保留数据是否与当前训练版本一致仍由配方保证；PR支持省传输，不证明更新语义自动正确。

### TRL：补Qwen2助手loss边界，空工具列表不再注入工具提示

**项目/日期/固定版本：**huggingface/trl；[#8759](https://github.com/huggingface/trl/pull/8759)（2026-12-07，[`d2edcfd6a2`](https://github.com/huggingface/trl/commit/d2edcfd6a26023ce4c4e8db1a60a1ab40105c0cf)）；[#8800](https://github.com/huggingface/trl/pull/8800)（2026-12-07，[`307919c058`](https://github.com/huggingface/trl/commit/307919c05860e4347a229e6a03c02cbbc733a24e)）。

Qwen2/Qwen1.5训练模板单独标注assistant内容及turn-end，基座只有endoftext时补入im_end停止条件，模板不支持tool calling。另SFT/DPO/KTO/Reward直接tokenize把空`tools=[]`改为None，避免Llama3模板误加IPython环境和function-call指令。

建议复核训练实际input_ids与loss mask：这会改数据处理语义，不能把模板兼容修复当新能力训练；非空工具和独立tool schema仍需各自验证。

### TRL（补录12月4日）：Qwen4-Exp树打包沿分支寻址，避免相邻分支串历史

**项目/日期/固定版本：**huggingface/trl；[#8604](https://github.com/huggingface/trl/pull/8604)（2026-12-04，[`d6eb43ae3d`](https://github.com/huggingface/trl/commit/d6eb43ae3dff889fb9123ea849fe66d776e2d5fe)）。

AsyncGRPO共享prompt树打包新增n-gram shift、PLE短卷积、indexer token selection的tree-aware实现，三者通过`tree_path_sources`沿当前样本祖先取历史，而非取平面行的前一token。要求Transformers≥5.25；FP32 tiny-model测试对单样本loss/梯度，BF16近似并列index选择仍可能翻转。

PR明确树打包的SDPA关闭cuDNN以避head256/bool-mask反向NaN，tree-aware indexer核尚待后续。建议深入阅读此类非attention历史算子的packing合同；这是回溯补录，不作今日论文或当日首发。

### vLLM：KV卸载把命中承诺、共享前缀和页面重用顺序补成完整生命周期

**项目/日期/固定版本：**vllm-project/vllm；[#71363](https://github.com/vllm-project/vllm/pull/71363)（2026-12-07，[`025fef082a`](https://github.com/vllm-project/vllm/commit/025fef082a7791d391c0943b8f0bce1fbe327cf4)）；[#72328](https://github.com/vllm-project/vllm/pull/72328)（2026-12-07，[`477c8cb898`](https://github.com/vllm-project/vllm/commit/477c8cb898a3ba4782b9663878bec5df12e827f3)）；[#72220](https://github.com/vllm-project/vllm/pull/72220)（2026-12-07，[`ff259e1a4a`](https://github.com/vllm-project/vllm/commit/ff259e1a4abdf602ebfd05dbfc469e94a8fd94c4)）；[#59410](https://github.com/vllm-project/vllm/pull/59410)（2026-12-07，[`aa151b4092`](https://github.com/vllm-project/vllm/commit/aa151b40925e42a20c79475660c3d84555687af9)）。

tiering `commit_hits` pin住确切计划直到load消费，延迟drain的已接受load继续持pin，未调度无在途来源的计划步末释放；abort/删key及时解pin，CPU manager尚未同样pin。CPU ARC另从每key单owner改为多owner，驱逐共享前缀前先沿各请求排完高位置尾块，原writer结束不再破坏仍运行sharer。

滑窗cache reset从scheduler重取有效block ID，避免从零重存时读过期页；RSWAManager仍被旧配置当full-attention，未覆盖。V2 runner还在request update/zero/copy复用前drain connector preemption，**具体后端仍负责安全结束传输，无全局GPU同步保证**。建议运行CPU/tiering offload的团队优先回归并发命中、reset、抢占/abort，而非只测平均命中率；最新GPU整套证据不齐，PR保留历史与本轮CPU回归差别。

### vLLM：NIXL push按router transfer_id配对，旧router会回退本地prefill

**项目/日期/固定版本：**vllm-project/vllm；[#59758](https://github.com/vllm-project/vllm/pull/59758)（2026-12-07，[`45efe472b5`](https://github.com/vllm-project/vllm/commit/45efe472b59f4a474c84309c32c5d33ed7db78d4)）。

P/D配对不再依赖可重复请求ID，而用每次dispatch及每条batch prompt独有的`transfer_id`，connector版本升18。缺ID时跳过转移，P释放block、D自行prefill；需要配套router#338，不能把相同request-ID兼容看作默认仍在。

106条单测和拓扑测试支持新协议；2×RTX PRO4000/小Qwen的重复ID20/20正确对0/20来自**移除fallback前的早版**。建议升级router/引擎一起验收retry/cancel，当前证据不等于最终头全部多机压测。

### vLLM：canonical_kv是显式部署声明，开启ROCm快路前须保证字节布局相同

**项目/日期/固定版本：**vllm-project/vllm；[#71196](https://github.com/vllm-project/vllm/pull/71196)（2026-12-07，[`eadede43a8`](https://github.com/vllm-project/vllm/commit/eadede43a8c60aba933b6b8d9753f6276adcab3a)）；[#71862](https://github.com/vllm-project/vllm/pull/71862)（2026-12-07，[`0370af5d05`](https://github.com/vllm-project/vllm/commit/0370af5d05760ef920155f5d7f782f1629a3f1e9)）。

Mooncake和CPU-backend的SimpleCPUOffload新增仅JSON布尔true有效的`canonical_kv` opt-in；MultiConnector所有子项都声明才放行，disk backend不因此获准。可让ROCm DeepSeek-V4/V4.1继续使用AITER sparse MLA和FP8 KV。

Mooncake握手只查区域大小，不能自动证明生产/消费端build、dtype、blocksize和attention语义相同；这是操作者声明。MI355X P/D+CPU offload以等价classmethod构建做过启动/工具/长文smoke，非最终PR头独立广域验收。建议在同build同布局部署考虑采用；误声明不能靠此flag纠正外来字节。

### vLLM：DCP补回attention sink，跨完整KV头的宽组仅向模型显式开放

**项目/日期/固定版本：**vllm-project/vllm；[#67206](https://github.com/vllm-project/vllm/pull/67206)（2026-12-07，[`04493a5832`](https://github.com/vllm-project/vllm/commit/04493a58325153c58b373ef0546ddc87a6ef036a)）；[#72222](https://github.com/vllm-project/vllm/pull/72222)（2026-12-07，[`4ac1cfd5f7`](https://github.com/vllm-project/vllm/commit/4ac1cfd5f78a3001f3e2edb614398617417ac2e8)）。

FlashAttention DCP的新token分区补传sink、cached分区不传，使LSE合并只计一次sink。2×H800/FA3/BF16/eager确定性小Granite夹具的raw-logprob最大差旧为0.942，四种sink/chunked组合现在通过；不是发布模型准确率结果。

另模型类可声明`supports_multi_kv_head_dcp=True`，如TP16/8KV头允许DCP8，仍须满足完整replica组，stock GQA上限未普遍放宽。只有注册/配置16用例，downstream TPU分布式生成未验。建议按模型自己的attention/KV实现核对，不能把新能力声明理解成所有GQA都已支持。

### vLLM：草稿上下文边界不再写旧KV，概率草稿温度归一化也受保护

**项目/日期/固定版本：**vllm-project/vllm；[#71874](https://github.com/vllm-project/vllm/pull/71874)（2026-12-07，[`9141342719`](https://github.com/vllm-project/vllm/commit/9141342719b712493102f2455b2a2c683a6666c7)）；[#72219](https://github.com/vllm-project/vllm/pull/72219)（2026-12-07，[`ea1e6f65f2`](https://github.com/vllm-project/vllm/commit/ea1e6f65f2fec8acafa150f4bea697fbee75bb61)）。

DFlash/DFlash2/DSpark/XPress到`max_model_len`后的query改用PAD_SLOT，防止clamp到末block覆盖较早位置；对这些独立drafter主要影响接受质量，target verify不读取其KV，不能声称原来必污染target。复用相同准备路径且共享target KV的SoloSpec另有风险边界，但该模型PR尚非本次交付。

可配置`draft_temperature_scale`与验证使用同一温度，正值下限0.01、零为greedy，防极小温度溢出；作者前序SPEED-Bench接受长度+3.27%–13.09%并非当前头吞吐保证。建议优先复现近上下文上限与mixed-temperature统计，避免只看接受率最高点。

### vLLM：索引复用和PCP草稿支持均有并行边界

**项目/日期/固定版本：**vllm-project/vllm；[#72213](https://github.com/vllm-project/vllm/pull/72213)（2026-12-07，[`ed962278a1`](https://github.com/vllm-project/vllm/commit/ed962278a18bc75db255201350eecedf09047158)）；[#71571](https://github.com/vllm-project/vllm/pull/71571)（2026-12-07，[`cbe3a905e9`](https://github.com/vllm-project/vllm/commit/cbe3a905e9e3ad7ad86a8e91447435aee4d4f2db)）。

Nemotron Shortcut可在一次target验证前复用首MTP步SDSA选择，后续跳过indexer而仍写KV；加入新draft key，满时替换最老项。MTP index sharing与DCP>1启动拒绝。历史接受长度报告约-0.9%，新表在指定DL7/K2048/T1/c32近持平；当前头GPU三模式回归待跑，不能认定复用总是无损或更快。

DFlash/2另允许MLA target在PCP>1、DCP=1固定draft长度，每PCP rank eager草稿并广播。H20、Mistral-Small4 FP8、TP2 PCP1(2卡)对PCP2(4卡)GSM8K92.87/92.95%，不是同卡数性能比较。建议深入阅读topology，再按单独机制做速度/质量对照。

### vLLM：Nemotron Shortcut refit保留graph地址，ordered专家求和另付吞吐代价

**项目/日期/固定版本：**vllm-project/vllm；[#71541](https://github.com/vllm-project/vllm/pull/71541)（2026-12-07，[`c1cfda79fa`](https://github.com/vllm-project/vllm/commit/c1cfda79fab0edf9994f48a5124dc504430925d8)）；[#71540](https://github.com/vllm-project/vllm/pull/71540)（2026-12-07，[`9bc64da0e3`](https://github.com/vllm-project/vllm/commit/9bc64da0e383ab5017a8cca47e4264ec0dc8317f)）；[#71546](https://github.com/vllm-project/vllm/pull/71546)（2026-12-07，[`956f8ff941`](https://github.com/vllm-project/vllm/commit/956f8ff941cc3027e7efd71a6314a28b9a3926ea)）；[#71542](https://github.com/vllm-project/vllm/pull/71542)（2026-12-07，[`b942cd2306`](https://github.com/vllm-project/vllm/commit/b942cd2306bcaa0116495e8337051f604c8ce4d7)）；[#71555](https://github.com/vllm-project/vllm/pull/71555)（2026-12-07，[`3d1e3872dd`](https://github.com/vllm-project/vllm/commit/3d1e3872ddfab8eb73205499c3a8d95c4323581e)）。

MXFP8派生scale原地refill、alpha只分配一次，防CUDA graph继续读旧地址；packed专家走注册loader，以保layerwise重载；reload session允许稀疏bucket，目标持有的shared embedding/head不再要求draft重复上传，但自有权重缺失仍报错。

另`nemotron_mxfp8_ordered_finalize`默认关，只固定专家combine求和顺序，**不保证全模型确定性**。4×GB300/TP4+EP/无MTP/512入64出，c1/8/32吞吐下降2.3/5.4/9.7%，128题smoke122→120不能建立质量中性。建议在线refit优先回归scale地址和owned/shared清单；ordered模式作为复现控制独立权衡。

### vLLM：DeepEP展开行可直达DeepGEMM，非展开基线仍更快更省显存

**项目/日期/固定版本：**vllm-project/vllm；[#68224](https://github.com/vllm-project/vllm/pull/68224)（2026-12-07，[`6a7636cd46`](https://github.com/vllm-project/vllm/commit/6a7636cd4600fc6807288a63a57a744bee35a7da)）。

DeepGEMM直接消费DeepEP v2展开的FP8/FP4行，省expert permutation/unpermutation，FP4准备15核融合为1，扩展及CPU-sync两开关默认均关；无sync可graph，CPU-sync须eager且所有EP rank一致。

8×B200/DeepSeek-V4.1-Flash、TP1DP8EP8、8K入1K出、32请求/c8/三轮固定镜像overlay复测，non-expanded 764.6tok/s、TPOT9.85ms，对expanded no-sync650.5/11.71ms；helper融合约6%只相对未融合展开路径，不能当胜默认。最终runtime-row/64位索引补丁有GPU核回归，**整服务数字来自此前头，rebase后GPU套件未重跑**。建议研究布局/去置换时深入阅读，当前不以性能推荐默认开启。

### vLLM：DiffusionGemma减少self-conditioning小核和逐请求主机串行

**项目/日期/固定版本：**vllm-project/vllm；[#60663](https://github.com/vllm-project/vllm/pull/60663)（2026-12-07，[`3348df71ee`](https://github.com/vllm-project/vllm/commit/3348df71ee3a895a5c5cf85fb3cfb6f1ccee9003)）。

融合RMSNorm、GELU×分支、residual+norm，并批量处理连续/非连续slot及异长canvas，减少Python逐请求切片和同步。A100-SXM4-80GB局部self-conditioning可1.85倍，但多请求组件最高34倍不是服务收益；64输出、8–16扩散步、batch16整block-diffusion1191.1→1048ms（约1.14倍）。

种子42的所测token相同不代表所有tensor逐位：大M GEMM及scatter/gather有1ULP以上差，最高max_abs0.0312。建议考虑复现短canvas并发服务，保留扩散轮数、batch和token一致性范围。

### vLLM：GLM-ASR打包有效音频token，质量漂移和多声道预算分别验收

**项目/日期/固定版本：**vllm-project/vllm；[#71298](https://github.com/vllm-project/vllm/pull/71298)（2026-12-07，[`7a967d47bd`](https://github.com/vllm-project/vllm/commit/7a967d47bdc930d87d274d823095d929332478dd)）；[#72071](https://github.com/vllm-project/vllm/pull/72071)（2026-12-07，[`a3e7c0ea8d`](https://github.com/vllm-project/vllm/commit/a3e7c0ea8db0c365f0c971466d0e15040be426c4)）。

GLM-ASR保留卷积原padded布局，attention按每30秒chunk的有效token构建varlen，RoPE各chunk从零开始，默认启用且本次仅此模型。RTX5090 BF16、300条LibriSpeech/300请求三轮，c32 TTFT347.5→133.7ms、55.72→106.29req/s；WER1.525%→1.638%，**原encoder没有padding mask，裁padding改变softmax域，因此非逐位无损**。c128基线OOM，只能说候选完成，不能报速度倍数。

多声道audio request预算另按downmix前完整PCM字节结算，返回mono仍同字节，防多段音频累计低估。新增CPU回归只实际跑soundfile，PyAV/torchcodec缺依赖未跑。建议分别验收转录质量与请求内存上限。

### vLLM：Phi-4视觉encoder可capture，但大图bucket padding可能更慢

**项目/日期/固定版本：**vllm-project/vllm；[#69223](https://github.com/vllm-project/vllm/pull/69223)（2026-12-07，[`41b506ea7a`](https://github.com/vllm-project/vllm/commit/41b506ea7a163f15621f5fa62463bb07580064ef)）。

Phi-4-reasoning-vision加入encoder CUDA graph，28默认bucket约占0.79GiB，超预算走既有fallback。作者标称RTX4090（48GB）、BF16/TP1、20预热100图：256²均时13.99→5.40ms，而896²因bucket padding39.25→41.88ms，p99更差；小图收益不能外推所有分辨率或整请求。

建议按实际patch分布考虑复现，报告硬件显存配置为来源原文、非标准24GB板卡条件；capture成本与额外显存也须计入。

### vLLM：encoder CPU热命中绕过重算，缓存pin与key构建也补齐

**项目/日期/固定版本：**vllm-project/vllm；[#71228](https://github.com/vllm-project/vllm/pull/71228)（2026-12-07，[`4a5af92730`](https://github.com/vllm-project/vllm/commit/4a5af92730c77064ca90174b69af91d4fd3b9a05)）；[#70242](https://github.com/vllm-project/vllm/pull/70242)（2026-12-07，[`643dfc8a61`](https://github.com/vllm-project/vllm/commit/643dfc8a61e2060e9ea1d5d1fb9a7cd5af959fbd)）；[#71493](https://github.com/vllm-project/vllm/pull/71493)（2026-12-07，[`2d6691427b`](https://github.com/vllm-project/vllm/commit/2d6691427b32f99c8308463f2593ff19e3591bc1)）。

仅独立encoder-only ECCPUConnector P2P producer在GPU miss、CPU ready且embedding数量匹配时直接发布CPU数据，不做ViT或H2D；publication pin按request/media保护到descriptor，容量不足可释放部分pin，独立NIXL READ pin仍保护。两H100/Qwen3-VL8B/eager的DRAM-hot三次交替配对TTFT p50少23%–25%，混合/cold控制并非普遍改善；encoder-only高并发p50有退步。

scheduler零token重排队释放encoder cache hit pin，保留encoder-decoder和mismatch排除，只有CPU回归、未证多GPU服务。CPU offload key另按访问懒构造，2000prefix/3group从6003000到6000次，记录传输微基准0.806→0.730s；旧prototype TTFT1.92→0.73s未在最终头复测。建议围绕真实缓存层命中分布复现，不合并三个百分比。

### vLLM：graph/eager诊断纠错，非对齐Mamba state行也纳入索引边界

**项目/日期/固定版本：**vllm-project/vllm；[#72570](https://github.com/vllm-project/vllm/pull/72570)（2026-12-08，[`9b9723511f`](https://github.com/vllm-project/vllm/commit/9b9723511fb83fc29c0ed3b76bdd6e02770cb46b)）；[#72413](https://github.com/vllm-project/vllm/pull/72413)（2026-12-07，[`bbcedd664a`](https://github.com/vllm-project/vllm/commit/bbcedd664a8d158f06dab28dffe542323a24c7ec)）。

`bench forward`把eager参考计算挪到capture上下文外，避免custom all-reduce在capture期间返回placeholder被误当正确eager；MI300X/Llama3.1-8B/TP2例relative-RMS从1.8e11变0，是**基准误报修复，并非模型数值改善**。

Kimi K3 Mamba state gather另处理非对齐行，避免向量化地址假设失效。建议使用新基准核实已有graph误差结论；该state修复建议对对应hybrid模型回归，不引入未披露的服务速度结论。

### SGLang：确定性MXFP8改用有合同的batch-invariant量化与GEMM

**项目/日期/固定版本：**sgl-project/sglang；[#52696](https://github.com/sgl-project/sglang/pull/52696)（2026-12-08，[`be94dd16ec`](https://github.com/sgl-project/sglang/commit/be94dd16ec4c1fcc5d67ba2fe558cbe932ab76f7)）。

固定CuTe tactic并不固定跨batch归约顺序：SM107所测56shape中19种行值随邻居变，Qwen3-8B online MXFP8单prompt50次出现4种输出。确定性/rl-on-policy模式现调用FlashInfer≥0.7.4的batch-invariant quantizer/GEMM，SM100/103/107支持，env默认开可退出；不支持shape由依赖启动时抛错，FP32输出及trtllm仍走既有路径。

SM107测试16/16 prompt batched/alone同token，但不能外推MoE全模型所有算子；小窄GEMM与旧pin结果可变，模式开关会禁部分融合producer。建议训推一致性项目优先深入阅读，保证的是所选算子合同，非“pin一个核就天然批不变”。

### SGLang：Hopper GDN直接更新state pool，端到端收益来自去搬运

**项目/日期/固定版本：**sgl-project/sglang；[#55288](https://github.com/sgl-project/sglang/pull/55288)（2026-12-08，[`4a498f4680`](https://github.com/sgl-project/sglang/commit/4a498f4680cac10341d3ea371288e75d4c67a1ce)）。

SM90 FlashInfer GDN decode去掉gather→kernel→scatter/mask，向依赖传state pool与index原位更新；padded lane只碰slot0 sink，prefill/MTP verify未改。H200/Qwen4-35B-A3B-FP8/TP1无spec、约1K入512出、热缓存，每臂4次交错启动：c1/64/128步时5.80→5.08、21.35→12.06、34.14→16.10ms，c128输出3303→6156tok/s。

基线已叠必需Qwen4支持#55182，非裸main直接运行；kernel冷L2与服务热缓存是两套协议。GSM8K多次97.0%–97.4%交叠，不声称质量提高。建议优先考虑复现Hopper混合模型的state搬运占比，收益机制比单核算术加速更明确。

### SGLang：PP prefill可提前发最后KV块，Mooncake控制面开始版本协商

**项目/日期/固定版本：**sgl-project/sglang；[#50958](https://github.com/sgl-project/sglang/pull/50958)（2026-12-07，[`3b46a0cd30`](https://github.com/sgl-project/sglang/commit/3b46a0cd305c8be236f2ba04abe935b184670266)）；[#53950](https://github.com/sgl-project/sglang/pull/53950)（2026-12-07，[`e45658d490`](https://github.com/sgl-project/sglang/commit/e45658d4900567ffe3923630adc608661b35a4a8)）。

早发默认开但仅Mooncake、PP>1、UnifiedRadixCache、无MLA且无转移请求状态等已验布局；非最后stage等forward event后读KV，最后stage还等首token D2H。radix可先发布，dedup产生的device frees延至传输成功/失败统一释放；PP-matched decode通常只有最后stage能提前发。不能把“发出/发布/释放”当同一完成点。

另Mooncake按(header ver,transport ver)协商v1 MessagePack array帧，legacy不变，`SGLANG_DISAGGREGATION_MAX_HEADER_VER=0`可回退；Ascend/NIXL/MoRI仍legacy。H100小Qwen测试混旧新/断流恢复，非大规模滚更可靠性保证。建议深入阅读多stage资源寿命和混版本部署，精确校验禁用条件。

### SGLang：MegaMoE的TP2对称push与norm epilogue分别减少通信/访存

**项目/日期/固定版本：**sgl-project/sglang；[#51605](https://github.com/sgl-project/sglang/pull/51605)（2026-12-07，[`5d59910751`](https://github.com/sgl-project/sglang/commit/5d59910751782a8fae08f106c17a601c261bb02d)）；[#55423](https://github.com/sgl-project/sglang/pull/55423)（2026-12-07，[`5966359b2d`](https://github.com/sgl-project/sglang/commit/5966359b2deb7ed894268e7ca440a5d2c8bd4421)）。

TP2 attention all-gather/reduce-scatter自动走peer-store+双barrier复用槽，只在CUDA、MegaMoE、单NVLink域、DP attention、二维BF16至4096gather行等条件使用，否则NCCL。8B300/MiniMaxM3.1 DEP8、90K入1K出、DSpark K7、**模拟接受3.7**的隔离表吞吐+4.4%–4.5%；PR另列15%–20%来自组合分支，不能归本项，实GSM8K两seed略低也须保留。

sgl-deep-gemm升0.3.0把KimiK3.1 routed expert norm、MiniMax residual/RMSNorm/下游MXFP8放combine epilogue，DeepSeekV4.1四流mHC不适用。整服务Kimi几乎持平，MiniMax512/256,c16约+1.3%吞吐，且该对照关闭shared-expert alt-stream重叠。建议按通信微基准及模型路径分别复现，不乘算两个收益。

### SGLang：HiCache按真实C2C链路加并行度，Mooncake范围构建减少Python对象

**项目/日期/固定版本：**sgl-project/sglang；[#55753](https://github.com/sgl-project/sglang/pull/55753)（2026-12-07，[`8c64c435cd`](https://github.com/sgl-project/sglang/commit/8c64c435cdcc5aba98bf384ae1a36c8ddb31eb67)）；[#53255](https://github.com/sgl-project/sglang/pull/53255)（2026-12-07，[`9b73353868`](https://github.com/sgl-project/sglang/commit/9b73353868d303ff2fa7882c7f7fe844254bb860)）。

paged NVFP4 host pool page-row搬运按host页表设备属性判NVLink-C2C，配额从2到8CTA；PCIe保持2、ROCm32，不能只看SM/ARM。4GB300同取64Ktoken页，单GPU带宽约78→173GB/s；TP4、40session超过设备池、8并发host-hit，新128/512token TTFT p50约188.5→170.5/198.5→175.5ms，4K/16K几乎不变，不能按2.2倍带宽推整服务。

Mooncake普通KV发送把连续range分组改NumPy三数组，避免散页产生大量Python列表/GC；DCP专用发送未改，负index显式拒绝。建议有host restore/散页CPU热点时考虑复现，copy-engine虽快但每页提交约1.2µs CPU也是已披露取舍。

### SGLang：结构化输出语法准入同步覆盖attention CP，避免rank分叉卡死

**项目/日期/固定版本：**sgl-project/sglang；[#53515](https://github.com/sgl-project/sglang/pull/53515)（2026-12-07，[`a4d93b2ee0`](https://github.com/sgl-project/sglang/commit/a4d93b2ee0dbb79705671c45e234af869832b46a)）。

原同步只含DP内TP、不含同batch的CP peers，编译future完成/异常/timeout差异可使不同rank放行不同请求。现ready取交集、失败取并集并剔除ready，经TP再CP传状态，memoize一次future结果、排序释放，PP后续stage也统一缓存/异常，防retry走不同分支。

新增8进程Gloo覆盖DPA2×CP4和DPA2×CP2×TP2，最新头4B200 TP4/CP1结构化流测试全有效；8B200真CP只在初始头测8请求，不能当最终头完整高并发CP压测。建议CP+constrained生成优先回归，额外CPU collective仅grammar队列非空时出现。

### SGLang：注意力合并、递归与ShortConv状态的静默错边界集中修复

**项目/日期/固定版本：**sgl-project/sglang；[#55524](https://github.com/sgl-project/sglang/pull/55524)（2026-12-07，[`b7c51d4cfe`](https://github.com/sgl-project/sglang/commit/b7c51d4cfe829c4ea4303f53c4b9e1eaba819035)）；[#53630](https://github.com/sgl-project/sglang/pull/53630)（2026-12-07，[`3e473e3402`](https://github.com/sgl-project/sglang/commit/3e473e3402d85fe3f77ba634faa7f2aaa96626a9)）；[#54336](https://github.com/sgl-project/sglang/pull/54336)（2026-12-07，[`bdc4c858c6`](https://github.com/sgl-project/sglang/commit/bdc4c858c63e92fa7aaf6b5c793847e97085f234)）；[#52417](https://github.com/sgl-project/sglang/pull/52417)（2026-12-07，[`4ff96cbf37`](https://github.com/sgl-project/sglang/commit/4ff96cbf372c0fcb12aa08acde5f11eee5926dff)）。

`merge_state_v2`补输出shape/dtype/device/contiguous与16字节对齐检查、空grid跳过及launch检查；切片输出曾越界覆盖，作者只用独立shim构建而非完整wheel，159例与144数值shape通过，非整模型验收。

Jet-Nemotron unified memory不再被input_guard偷偷contiguous复制而丢原位写回，并拒绝每slot内部不连续状态；LFM ShortConv长于32token续算改由首tile读旧history后barrier再写尾状态，避免末tile抢写，单看最终cache会漏旧错。DeepSeekV4 PD复用接收行的clear还排在旧owner forward之后、peer transfer之前。建议hybrid/PD项目优先验逐步输出与复用竞态，不以“最终状态看对”替代中间输出检查。

### SGLang：Mamba预算、chunk边界备份和量化scale重载补齐

**项目/日期/固定版本：**sgl-project/sglang；[#48838](https://github.com/sgl-project/sglang/pull/48838)（2026-12-07，[`aa16f90b09`](https://github.com/sgl-project/sglang/commit/aa16f90b0962db5a88c2da8d5cd5144698d5695b)）；[#39745](https://github.com/sgl-project/sglang/pull/39745)（2026-12-07，[`bac9d64d82`](https://github.com/sgl-project/sglang/commit/bac9d64d822b7fe8264631c7a1c624d69954b9c4)）；[#51579](https://github.com/sgl-project/sglang/pull/51579)（2026-12-07，[`fc22d8c1eb`](https://github.com/sgl-project/sglang/commit/fc22d8c1eb8d26f04722a45b9655ec0571e561cb)）。

PD decode及role-switch的Mamba预算按实际额外预分配slot、tracking槽及ReplaySSM/PP-spec条件计价，并用adaptive最大draft宽度，防留给KV的钱超出真实剩余而启动OOM；不是增加物理显存。

短末prefill没有新Mamba checkpoint时重新touch仍带设备state的已保护前缀，恢复L2/L3 write-through；若state已驱逐则不把无跟踪ping-pong槽入树。Qwen3.5 VL MoE融合专家scale单独一批到来时改按substring映射，防update成功却仍旧scale。建议分别回归预算与实际allocation、chunk-boundary多轮命中以及分块权重更新。

### SGLang：草稿window表、零草稿dtype与文本MIS位置都按消费者校正

**项目/日期/固定版本：**sgl-project/sglang；[#53257](https://github.com/sgl-project/sglang/pull/53257)（2026-12-07，[`fe7807659c`](https://github.com/sgl-project/sglang/commit/fe7807659cef5e5e0aa3c4a7891d4fe593a71e60)）；[#53285](https://github.com/sgl-project/sglang/pull/53285)（2026-12-07，[`63e25a8c85`](https://github.com/sgl-project/sglang/commit/63e25a8c85f952c4eac74cd5a5f5c061b553a54e)）；[#46755](https://github.com/sgl-project/sglang/pull/46755)（2026-12-07，[`b5df806cdd`](https://github.com/sgl-project/sglang/commit/b5df806cddeadbecdb2634775742efcc6445e485)）。

TRTLLM MHA ENCODER_ONLY verify按全window草稿读swa page table，混full/window层因一张表无法表达而启动拒绝，eager/graph同处理。adaptive steps=0的bonus token显式转int64，修复关闭overlap时直接verify核崩溃；默认overlap本来已通过FutureMap得到int64。

Qwen3.5文本multi-item scoring把各item的局部标量位置同步到三轴MRoPE，避免前项长度改变后一项旋转位置；真实多模态空间坐标不改、空query仅clamp消费索引。建议按三种精确触发条件回归输出，不能概括为所有模型的通用RoPE或投机质量改进。

### SGLang：图像输入对齐checkpoint处理器，JPEG解码补流顺序与EXIF

**项目/日期/固定版本：**sgl-project/sglang；[#55648](https://github.com/sgl-project/sglang/pull/55648)（2026-12-07，[`91c1c89e03`](https://github.com/sgl-project/sglang/commit/91c1c89e03141d602cc0e50a66d7857b4ed410d3)）；[#55535](https://github.com/sgl-project/sglang/pull/55535)（2026-12-07，[`e8acff9e2e`](https://github.com/sgl-project/sglang/commit/e8acff9e2e533bc855a7ce6f285dbf08ca43fb81)）；[#46123](https://github.com/sgl-project/sglang/pull/46123)（2026-12-07，[`011488691a`](https://github.com/sgl-project/sglang/commit/011488691a2de9b7fa8b6421aa5e303ee28175f9)）。

KimiK2.5/K3及GLM GPU resize/normalize复现各自CPU/Pillow/torchvision整数与舍入规则，补alpha/palette等模式；Kimi CUDA与参考188例原本均不同，改后对齐。H200/12MP K2.5约48.5→24.2ms、GLM额外内存314→60MiB，但小图每张可多0.1ms；Kimi ROCm改CPU参考处理，不是AMD GPU快路上线。

通用JPEG从torchvision转torchcodec0.17，按当前stream解码、强制RGB并按EXIF摆正，PIL也对齐；**KimiK3/EmbeddingGemma2显式opt-out保原方向**。普通无EXIF RGB JPEG仅15照片集核对，未做模型评估；torchcodec每图速度基本同前。建议多模态训推先核输入张量与方向合同，避免把这些正确性变化混作模型能力提升。

### SGLang：GPU图像OOM默认CPU重试，缓存逐图计费会增加实际主存占用

**项目/日期/固定版本：**sgl-project/sglang；[#55647](https://github.com/sgl-project/sglang/pull/55647)（2026-12-07，[`0f657524ff`](https://github.com/sgl-project/sglang/commit/0f657524ff33958b853b36d74ddaebf6e22299d3)）；[#55604](https://github.com/sgl-project/sglang/pull/55604)（2026-12-07，[`7c09df24c6`](https://github.com/sgl-project/sglang/commit/7c09df24c6812079ad37f46afbd9d533ea1c4cfe)）。

BaseMultimodalProcessor默认在GPU预处理OOM后CPU重试，可显式关闭；不覆盖KimiK3自有preprocess-cache/video路径，Muse无CPU开关，DeepSeekV4.1主体原本CPU。H200/GLM4.6V-Flash、仅余2GiB、8图/c8的32请求由全500变全200，因scheduler主导，CPU重试未损该吞吐，不能外推预处理受限业务。

媒体artifact缓存让每图拥有独立storage，防一张slice按整批像素计费/驱逐不释放。Qwen3.6-35B-A3B-FP8、H200、32GiB预算/c96命中0→0.69，但tokenizer峰RssAnon27.8→35.3GiB，吞吐2.22→2.26req/s；16GiB/c96仍几乎无命中。建议采用前重算主存预算，正确计费让缓存更充分填满，并不意味着RSS下降。

### SGLang：DFlash2选择链融合与小显存graph上限，各保留负对照

**项目/日期/固定版本：**sgl-project/sglang；[#50621](https://github.com/sgl-project/sglang/pull/50621)（2026-12-07，[`640918b71b`](https://github.com/sgl-project/sglang/commit/640918b71bead6507132498b96428d88f2bbd459)）；[#53433](https://github.com/sgl-project/sglang/pull/53433)（2026-12-07，[`a4b868efa5`](https://github.com/sgl-project/sglang/commit/a4b868efa59c29753bf7ea8c66c9d1389fb6abc0)）。

SM100 DFlash2把head GEMM、分rank top-k多播、lattice merge/walk收为三核，启动合并head权重；无DP attention、非量化vocab head、支持multicast与shape/verify模式才启用，否则原selector。TP8/cold-L2局部约3倍，2×4GB300/KimiK3.1+DFlash2整AIME输出1713→1758tok/s，仅约2.6%；采样成绩与接受率也有差，不能把3倍当整服务且称数值逐位。

20–35GiB NVIDIA且TP<4的默认decode graph ceiling48→128，RTX4090/Qwen2.5-7B/20rps示例p95 TTFT大降，但饱和c192吞吐3345→3318几乎持平。旧版同时cap max_running_requests=128的方案因饱和-11.6%已删，**最终只提高graph覆盖**，多约0.14GB及0.5–1s capture。建议按到达率与batch分布复现。

### SGLang：PD模拟器加入转移排队，CPU等待和pin能力改按运行平台

**项目/日期/固定版本：**sgl-project/sglang；[#48858](https://github.com/sgl-project/sglang/pull/48858)（2026-12-07，[`1307a393e7`](https://github.com/sgl-project/sglang/commit/1307a393e723eecbed896b832338b9c46515235a)）；[#54328](https://github.com/sgl-project/sglang/pull/54328)（2026-12-07，[`fe253b8ceb`](https://github.com/sgl-project/sglang/commit/fe253b8cebe13b9225d27436ff9f34b7ab43d233)）；[#55238](https://github.com/sgl-project/sglang/pull/55238)（2026-12-07，[`85484dbc27`](https://github.com/sgl-project/sglang/commit/85484dbc277ed10d83891711510734bf08313696)）。

新PDDisaggBenchmarkRunner用原生P/D队列配dummy transport，在OFFLINE/early-allocation下按page波次共享带宽，以alpha+bytes/bandwidth及外部网络profile模拟未隐藏的KV等待，可回放固定分配；没有实际KV数据/模型质量验证，也不重现cache-aware在线准入和完整session生命周期。未内置实机标定，不能把示例10Gbps当测量。

DP controller空闲改bounded ZMQ poll（最多100ms、受watchdog缩短），MLP token-count主机buffer是否pin改查device-aware能力，避免无pinned allocator平台启动失败。建议模拟器用于经过实测标定的拓扑对照；两项CPU修复有实际资源/适配价值，但未给整模型加速。

### SGLang：MiniCPM-V修正视觉与模板，Mistral Large 4落地共享KV和原生loader

**项目/日期/固定版本：**sgl-project/sglang；[#55849](https://github.com/sgl-project/sglang/pull/55849)（2026-12-07，[`d48456e66d`](https://github.com/sgl-project/sglang/commit/d48456e66dfd26713fcc0edf71f0e479e031e2f1)）；[#47271](https://github.com/sgl-project/sglang/pull/47271)（2026-12-07，[`1a44597600`](https://github.com/sgl-project/sglang/commit/1a4459760000d4858b097537cd64127289f4f25b)）。

MiniCPM-V4.5 resampler把2D位置从value移回key，并尊重checkpoint的Qwen3 thinking模板。A100-40GB/BF16/greedy/thinking=False、MMMU900题raw47.2→54.7%，think泄漏90.44%→0.89%，平均输出418.9→20.6token；这是两项适配联合效果，不是新模型训练或纯核加速。

Mistral Large4新loader识别Mistral-native权重/tekken布局，要求mistral-common[image]≥1.13，处理layer35供后续层共享latent KV、NVFP4及DSpark；窗口/DSA精度/HiSparse组合明确校验。4GB300测NVFP4 TP4/BF16 KV/FlashMLA sparse+TRTLLM decode GSM8K双seed96.89/97.04%，**非AMD支持或1M上下文完整验收**；共享KV时provider/consumer须同PP stage，PCP+DCP及KV-cache sharding拒绝；Rust reasoning另依赖#49674。建议对模型采用者深入阅读共享cache写入所有权与部署cookbook，模型报告本身不重复展开。

### PyTorch：transport原生注册文件/对象/块存储，超时后不能假设I/O已停

**项目/日期/固定版本：**pytorch/pytorch；[#207367](https://github.com/pytorch/pytorch/pull/207367)（2026-12-07，[`705ec1ebd1`](https://github.com/pytorch/pytorch/commit/705ec1ebd14ff9d112af9cf1b7a1c6c94ca97e90)）；[#206364](https://github.com/pytorch/pytorch/pull/206364)（2026-12-07，[`d58c1e3f72`](https://github.com/pytorch/pytorch/commit/d58c1e3f72f9daf4bd639cba389c1519f545ce42)）；[#206377](https://github.com/pytorch/pytorch/pull/206377)（2026-12-07，[`45c224a198`](https://github.com/pytorch/pytorch/commit/45c224a19884137d7be35b2579a76c2ac5d9752c)）。

固定主干提交新增`register_storage/unregister_storage`及本地StorageView，FILE/OBJ/BLOCK不走可传给peer的RemoteBuffer，防序列化描述符伪造存储目的。NIXL接POSIX/GDS/对象等plugin和batch，忙传输/graph仍引用时拒绝注销；Mooncake仅TENT文件路径并加etcd/redis/http metadata。

Mooncake TENT超时可能仍写文件，因此pin住registration、拒继续传输，close对该fd保留而非承诺撤销；TENT不支持notification。建议检查点/KV分层存储工程深入阅读资源合同，当前是experimental transport主干落地，不据此宣称特定设备吞吐或GA稳定性。

### PyTorch：NCCL注册恢复opt-in，冻结权重避免无谓FP32常量副本

**项目/日期/固定版本：**pytorch/pytorch；[#208215](https://github.com/pytorch/pytorch/pull/208215)（2026-12-07，[`72b9a816b9`](https://github.com/pytorch/pytorch/commit/72b9a816b90e0325ee2bf4a1a59410dd8a3c7b42)）；[#207802](https://github.com/pytorch/pytorch/pull/207802)（2026-12-07，[`ef3864328d`](https://github.com/pytorch/pytorch/commit/ef3864328d6bd96519086650e269f38fc62685d5)）。

nccl2 default-pool allocator hook重新尊重`TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK=1`（默认0）；expandable segments忽略该开关，private MemPool仍按注册合同处理。旧版每segment每communicator在allocator锁内注册，影响分配串行；本次是兼容/开销边界修复，不提供普遍训练加速数字。

Inductor freezing对可融入pointwise消费者的廉价view/拓宽cast不提前常量折叠，BF16权重不再常驻一份FP32副本；只在限定op/用户路径及非runtime-constant-folding启用，含中间窄化的cast链舍入可随非冻结compile语义改变。A100八层Llama1B式MLP曾1536对768MiB权重占用，不能当所有冻结模型显存减半。建议按实际图和精度对照复现。

### PyTorch：DTensor归约/频率梯度与自定义原地算子身份修正

**项目/日期/固定版本：**pytorch/pytorch；[#207766](https://github.com/pytorch/pytorch/pull/207766)（2026-12-07，[`d97be803c2`](https://github.com/pytorch/pytorch/commit/d97be803c2e8104b36434df55d99abfd22efe3c0)）；[#207901](https://github.com/pytorch/pytorch/pull/207901)（2026-12-07，[`c254950328`](https://github.com/pytorch/pytorch/commit/c2549503282fe731f6c157f1f5ad5ff68a348e78)）；[#207579](https://github.com/pytorch/pytorch/pull/207579)（2026-12-07，[`01f5ee9bb5`](https://github.com/pytorch/pytorch/commit/01f5ee9bb5236d05d1d89da118f768929248670d)）；[#208320](https://github.com/pytorch/pytorch/pull/208320)（2026-12-07，[`44abe63184`](https://github.com/pytorch/pytorch/commit/44abe631842950b0c408d100ae9950ab2c0e841b)）；[#207806](https://github.com/pytorch/pytorch/pull/207806)（2026-12-07，[`186c856b7a`](https://github.com/pytorch/pytorch/commit/186c856b7a68774f495510be1cf2e55344c17009)）。

argmin/max及min/max.dim按sharding cost选择重分布；Partial max/min遇窄化cast先reduce后cast，防int16的130转int8=-126导致极值逆转；custom sharding cache把dim/bool等scalar也入key，防不同参数误复用布局。replicated embedding+batch-sharded indices且scale_grad_by_freq时禁用按rank先频率缩放再sum的策略，token跨rank三次出现例梯度10修成全局均值4，可能引入更完整indices的通信代价。

AOTAutograd原地custom op功能化更新并返回同一个FunctionalTensor，保可见输入身份/alias。建议分布式模型及自定义核集成优先验收；这些固定default-branch commit通过ghstack落地，API merged_at为空不当作普通open PR。

### PyTorch：B200微矩阵BMM可小成本试一个Triton模板，默认仍关

**项目/日期/固定版本：**pytorch/pytorch；[#207890](https://github.com/pytorch/pytorch/pull/207890)（2026-12-07，[`98de32e535`](https://github.com/pytorch/pytorch/commit/98de32e535d9688a12f84f47ba798db170289836)）。

`bmm_small_template`只在SM100、BF16/FP16、静态M/N/K及小K/矩阵字节限制、总体≥约1MiB时提供候选；默认模式局部benchmark胜cuBLAS才选，无需开启整个max-autotune。deterministic/batch-invariant禁用，非该GPU不提供，编译会暂存benchmark输入输出，OOM可使编译失败。

批10000个128×16乘16×8等微基准可2–3.5倍，B200 ConvBert整推理约-15%、Swin-3%至-5%，DLRM几乎无收益，主机共享有波动。建议小BMM热点研究者考虑复现；缺直接大LLM整网证据，不把局部形状收益外推常规大GEMM。

### DeepSpeed：识别Hub包装的RoPE，避免Transformers升级后融合悄然失效

**项目/日期/固定版本：**deepspeedai/DeepSpeed；[#9213](https://github.com/deepspeedai/DeepSpeed/pull/9213)（2026-12-07，[`61bd305cff`](https://github.com/deepspeedai/DeepSpeed/commit/61bd305cff2423e05a45582d179ee871c4e751ed)）。

Transformers引入kernels装饰器后RoPE函数变Module实例，旧按`__code__`匹配无法识别，8种支持架构全不再patch。现在只从kernels模块的Python wrapper closure取原函数供匹配，并替换实例forward、保留wrapper及pickle后的私有副本；不支持输入仍回旧forward，结构变化则警告后不patch。

单T1000/WSL2、torch2.14、Transformers5.26.dev+kernels0.19.1回归8/8可patch，35过/2多GPU跳过；ROCm与多GPU未验证。建议组合Hub kernels与DeepSpeed fused RoPE的项目优先读兼容边界，不能把恢复融合写成新算法加速。

### Transformers v5.27.0正式发行：默认MoE选择、mask拒绝与连续批处理进入发布边界

**项目/日期/固定版本：**Hugging Face Transformers，12月7日17:05:26 UTC发布；[官方release](https://github.com/huggingface/transformers/releases/tag/v5.27.0)，tag指向`dbe0f7546e32e2dc3fdc19123b303289908d2e90`。新增Cohere ASR v2支持，详情由模型卡条目展开；下面区分本tag所含修复和发行后的main增量。建议版本采用者优先读breaking changes，而非把发布后每条主干PR一并当v5.27能力。

### Transformers：MoE auto按实际token形状选择，CPU/XPU MXFP4回到MegaBlocks

**项目/日期/固定版本：**huggingface/transformers；[#51523](https://github.com/huggingface/transformers/pull/51523)（2026-12-07，[`73c4584a83`](https://github.com/huggingface/transformers/commit/73c4584a8303526f352dac1c937c3b8f39d759d5)）；[#51614](https://github.com/huggingface/transformers/pull/51614)（2026-12-07，[`ca4581c442`](https://github.com/huggingface/transformers/commit/ca4581c4421db872b9d94e3bcbde7a08def16718)）。

v5.27内默认experts="auto"，每forward用带宽/复制字节和launch成本估算batched_mm与grouped_mm：少token小专家常选前者，训练/导出/适用编译路径强制grouped；特殊graph下避免会sync的grouped。没有在线对两候选全量测速，估错只移动交叉点。

A100/80GB、eager每点5轮×32decode，GPT-OSS20B batch64约165→1323tok/s，但batch1约28.2→27.8；旧版强切batched的高batch劣势不能外推batch1。MXFP4 CPU/XPU另选Hub MegaBlocks，缺kernels/build明确ImportError；CUDA不因该分支改变。建议按prefill/decode/batch分布复现，保留专家复制的显存代价。

### Transformers：Flash Attention不再静默丢mask overlay，非对称窗口传给核

**项目/日期/固定版本：**huggingface/transformers；[#51564](https://github.com/huggingface/transformers/pull/51564)（2026-12-07，[`15d244ae6a`](https://github.com/huggingface/transformers/commit/15d244ae6ae760b6f8c7b426c65a9e06eacd5cfe)）；[#51559](https://github.com/huggingface/transformers/pull/51559)（2026-12-07，[`b6600ef5da`](https://github.com/huggingface/transformers/commit/b6600ef5dabf98e6d111f61d195863d0133fc928)）。

v5.27的mask helpers对FA+or/and overlay或block_sequence_ids显式报错；EmbeddingGemma改用真正bidirectional/window mask并统一半径，runtime config可257→256但保存值不变。UnlimitedOCR只在已证明等价的prefill/单后续token免overlay，多token续算现在拒绝而非输出错误。

MoonshineStreaming的(前15,后3或0)窗口以tuple传给FA；H100 BF16原来转录明显错，修后与SDPA参考一致，encoder差4.6→0.06仍非全tensor逐位。建议remote-code及packing用户优先核mask语义，拒绝运行是避免静默失真，不能仅改回旧版本绕过。

### Transformers：分片、offload和位置适配修复影响实际权重驻留与输出

**项目/日期/固定版本：**huggingface/transformers；[#51680](https://github.com/huggingface/transformers/pull/51680)（2026-12-07，[`1fe189c0a7`](https://github.com/huggingface/transformers/commit/1fe189c0a71497891ec86fcd2a3d16d6756e0cb4)）；[#51715](https://github.com/huggingface/transformers/pull/51715)（2026-12-07，[`e814abe910`](https://github.com/huggingface/transformers/commit/e814abe910680a233bdf6be4892c45b4a2015185)）；[#51774](https://github.com/huggingface/transformers/pull/51774)（2026-12-07，[`e42188fddd`](https://github.com/huggingface/transformers/commit/e42188fddd16a63b62cf5c9b35aa1d3aa1f95f64)）；[#51805](https://github.com/huggingface/transformers/pull/51805)（2026-12-07，[`88595e6d40`](https://github.com/huggingface/transformers/commit/88595e6d40b57e518bc51ba1cc19949b7ae0b482)）；[#51634](https://github.com/huggingface/transformers/pull/51634)（2026-12-07，[`8834a25df2`](https://github.com/huggingface/transformers/commit/8834a25df285a8ff015437cc80ec5f5985e32f17)）。

v5.27补Qwen3-VL/Emu3/LFM2/3 decoder TP plan，原来只分embedding导致每rank加载全部decoder；Qwen3-VL32B BF16/TP8权重每rank59.6→8.7GiB，是权重口径，非全部显存。LFM ShortConv仍复制。Qwen4 PLE直接调conv核时强制执行Accelerate子模块hook、Molmo3 RoPE改传patch activation而非meta权重，恢复CPU/disk offload。

另Qwen4 MTP清空不应存在的PLE层列表、重映射MHC权重名，Qwen2-VL/2.5-VL/Ernie4.5-VL视频后文本位置从视频末位置继续。建议有相应模型的部署按加载、position_ids和输出逐项回归；这些修复不代表所有并行/offload组合已完整验收。

### Transformers：连续批处理区分varlen/decode，pause可暂存KV让出设备

**项目/日期/固定版本：**huggingface/transformers；[#51769](https://github.com/huggingface/transformers/pull/51769)（2026-12-07，[`4f428dd6e4`](https://github.com/huggingface/transformers/commit/4f428dd6e41c4f76c9229084236006475246fbf7)）；[#51483](https://github.com/huggingface/transformers/pull/51483)（2026-12-07，[`81ebcb6fe7`](https://github.com/huggingface/transformers/commit/81ebcb6fe79ae221d8f138d08b60112e68d9ef9f)）；[#51670](https://github.com/huggingface/transformers/pull/51670)（2026-12-07，[`28d74aaa4c`](https://github.com/huggingface/transformers/commit/28d74aaa4c8f155d356125b3a83d18bfa2eabef8)）。

v5.27按每序列单token与多token区分decode/varlen，graph key加入max_seqlen_q并跳过异步fork产生的空batch；未来MLA调度策略不是本PR既成收益。过大请求在cache不可能容纳时拒绝，不让其长期阻塞队列。

最终API是`pause(release_memory=True)`，把KV复制到持久pinned host缓冲并释放device storage，退出恢复；任一TP rank地址改变则全部丢graph重捕，所有rank必须共同进入。不是公开两条独立release/restore方法，也未报告零成本切换。建议训推共享权重场景考虑复现主存和拷贝成本，保留在途请求不等于无停顿。

### Transformers（发行后main）：按cache限制调整compile配置，不能混写进v5.27

**项目/日期/固定版本：**huggingface/transformers；[#51827](https://github.com/huggingface/transformers/pull/51827)（2026-12-07，[`4d3c8dcf90`](https://github.com/huggingface/transformers/commit/4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0)）。

12月7日**晚于v5.27 tag**的main增量让cache自己限制compile：StaticSlidingWindow遇dynamic=False改True，linear/indexer记录past会改变地址时禁cudagraph mode，copy配置后返回compiled call，并放宽可crop cache的延后stop检查。保留是否允许override的内部控制。

建议混合注意力/assisted decoding使用者继续观察下一发行或固定本commit复现；本次没有足够整服务速度证据，不能用“best defaults”标题声称自动最优或已在v5.27可用。

### Primus：MaxText接入Turbo DeepEP，跨节点主结果是节点内EP×跨节点FSDP

**项目/日期/固定版本：**AMD-AGI/Primus；[#1604](https://github.com/AMD-AGI/Primus/pull/1604)（2026-12-07，[`df6e930023`](https://github.com/AMD-AGI/Primus/commit/df6e930023c39f3226db5e4f2e50fd8b8ce0bb62)）。

JAX MaxText用Primus-Turbo DeepEP dispatch/combine替代XLA ragged-all-to-all，一GPU一进程，支持FP8 dispatch、sender容量丢弃及完整receive缓冲初始化；remat命名保存dispatch避免反向重跑，需Primus-Turbo#754及更新镜像。正式配方包含节点内EP8×跨节点FSDP，**不等于DeepEP跨节点更快**；后者实验性、需rocSHMEM/mlx5、≤32CU，已披露反而更慢。

MI325X/Qwen3-235B-A22B/BF16，2节点EP8×FSDP2对FSDP16的3000步C4，末训loss3.994/3.991、验证3.999/3.992，real tokens/s/device1196/954；不同布局每batch打包的real token少7.7%，须保此条件。MI355X的16配方标题速度在修FP32 attention-backward atomics和保存dispatch前测，**修后未重测，rebase后单测也未重跑**；DeepSeekV2有双侧梯度尖峰、Gemma4双侧训练差。建议深入阅读并考虑多节点对照复现，同时计saved activation内存，不照抄配方头旧吞吐。

### Primus：去逐步日志host同步是opt-in，日志窗口修复则默认改变第二步

**项目/日期/固定版本：**AMD-AGI/Primus；[#1597](https://github.com/AMD-AGI/Primus/pull/1597)（2026-12-07，[`c55c456b41`](https://github.com/AMD-AGI/Primus/commit/c55c456b41d6f8043720f78f7ce81e9a3174d251)）；[#1629](https://github.com/AMD-AGI/Primus/pull/1629)（2026-12-07，[`cce11b72a4`](https://github.com/AMD-AGI/Primus/commit/cce11b72a4be44a2fb0c9cccec0cf5b29893a234)）。

`light_log_sync`默认False，将interval计时的world NCCL barrier换Gloo、device-wide sync换compute-stream sync，日志转发也走Gloo，其他Timer保持旧语义。`light_log_sync_events`另默认关，把n步日志延至n+1，保call-time benchmark hook；MoE/MTP/DSA loss/RL因tracker会覆写而拒绝，异常退出不flush以防rank-local崩溃变collective hang。**时间口径从全设备结束变compute stream结束**。

8卡Llama3.1-8B BF16 ABBA没有可测收益；较大收益只在另有head-bucket all-gather链的12B diffusion配置出现，数字未公开，不应宣称LLM日志通用提速。独立#1629默认修首次恰逢log step未reset窗口，改变迭代2及resume后N+2的loss/time显示，训练不变，首步dashboard time仍跳过。建议比较训练日志时先核版本与计时定义。

### Primus：Energon可非fork启动，默认去掉巨型virtual epoch也改变恢复链

**项目/日期/固定版本：**AMD-AGI/Primus；[#1598](https://github.com/AMD-AGI/Primus/pull/1598)（2026-12-07，[`78ffd68916`](https://github.com/AMD-AGI/Primus/commit/78ffd68916c9fff1f4e8e75bca51b34c138529b5)）。

dmabuf注册GPU内存后fork会崩；新路径对固定Energon7.3.2/Python≥3.11改造lambda/closure与WorkerConfig pickle，配置spawn/forkserver时设置整个进程start method并预启动forkserver；可选并发反序列化还改CPython私有Popen，默认关，源码形状不符即拒绝。

**所有Energon运行的virtual_epoch_length默认从1e9变0**，去掉会构造巨型range列表的EpochizeDataset；旧链保存的dataloader state不能直接在新链恢复。seed_offset默认0，只有训练可改，验证保持固定。CPU真实loader比对样本次序/Flux张量支持功能合同，未给此PR的新GPU吞吐。建议RDMA+多进程数据工程深入阅读版本锚定和检查点迁移，不能只视作可选spawn开关。

### Primus：CUDA graph字段跟随Megatron迁移，MXFP4不再强制AITER pin

**项目/日期/固定版本：**AMD-AGI/Primus；[#1625](https://github.com/AMD-AGI/Primus/pull/1625)（2026-12-07，[`0f1dfe0dda`](https://github.com/AMD-AGI/Primus/commit/0f1dfe0dda4c4510e812c1e18f193fa8f7f33304)）；[#1595](https://github.com/AMD-AGI/Primus/pull/1595)（2026-12-07，[`41043ab297`](https://github.com/AMD-AGI/Primus/commit/41043ab297752591d4173ce11620639631844848)）。

`cuda_graph_scope`默认null避免与新`cuda_graph_modules`冲突，hybrid/Mamba把旧scope=None按空处理。8MI355X/seq2048/30步，Mamba370M local graph可训练且48.7对无graph159ms，但GDN300M反而56.4对54.0ms；Zebra-Llama仍在后续fused-residual unpack失败，不能称hybrid全面可用。

MXFP4 local-spec未pin AITER时原先构造即拒绝，现在用canonical code/scale交给FlyDSL/hipBLASLt/auto等配置后端，仅明确AITER pin才preshuffle；选择在构造时缓存。单MI355X46用例支持有限数值/梯度验证，无整LLM收敛。建议按模型和后端核可用性，解限制不代表所有后端同速同误差。

### TensorRT-LLM：新family目标与FMHA选择边界更明确

modeling_v2新增DeepSeek-V4.1 Flash NVFP4目标，覆盖TEP/DEP、MegaMoE、路由/Engram及DSpark相关组件，目录分目标、family与refusal契约；四卡pre-merge准确率门槛与八/三十二rank的post-merge/QA计划分层，不能把计划矩阵全算成已通过。更一般的FMHA可在layer创建时传有序registered backend列表，量化重建manager时保留，环境变量支持精确列表及前置/删除覆盖，layer可显式不读环境。

Rubin Kimi-K3.1 Pro EP32 generation-phase仅改特定192–512token/rank tactic表，单shape性能不代表所有EP32模型；pre-quant scale另补行/valid-token尾mask和64位地址，最新追加GPU尾用例仍待跑。**建议新增模型集成人员深入阅读固定family/支持矩阵，已有部署按精确shape考虑复现**。

一手来源与固定基线：[NVIDIA/TensorRT-LLM #22792，2026-12-07，`3404171f8`](https://github.com/NVIDIA/TensorRT-LLM/pull/22792) · [NVIDIA/TensorRT-LLM #22616，2026-12-07，`6b1b56602`](https://github.com/NVIDIA/TensorRT-LLM/pull/22616) · [NVIDIA/TensorRT-LLM #23404，2026-12-07，`934d7ccce`](https://github.com/NVIDIA/TensorRT-LLM/pull/23404) · [NVIDIA/TensorRT-LLM #23011，2026-12-07，`c5035e819`](https://github.com/NVIDIA/TensorRT-LLM/pull/23011)。

### AITER维护发行把已报短KV修复带给wheel，不能由main标题推断全部包内容

12月7日`v0.1.31.post1`在维护分支回移此前已报道的#9101：gfx950 BF16、128head非persistent MLA的stage2只合并stage1实际写过的split，32token两核改对应merge粒度，causal多query仍16。此次新增是**维护发行可用性**而非新算法；重点GPU验证通过，额外FP8 sweep仍有四个既存不匹配，完整downstream CI当时待续。wheel列出gfx942/gfx950及各ROCm/Python组合，不能因此认为本日报所有main改动都在该发行。**建议受影响稳定包用户核对维护版本考虑采用**。

一手来源与固定基线：[ROCm/aiter #9347，2026-12-07，`42154d8ee`](https://github.com/ROCm/aiter/pull/9347)。 [维护发行及wheel列表](https://github.com/ROCm/aiter/releases/tag/v0.1.31.post1)（tag固定`42154d8ee`）。

<a id="topic-6"></a>
## 硬件软件协同

### CENT$：CXL混合内存以完成事件回收staging，成本倍数存在报告内冲突

**机构／作者团队：SK hynix、Virginia Tech。** 12月4日18:09 UTC提交、12月7日目录公告，`2612.07902v1`，补录。真实CXL-HM把SSD容量映射为内存地址；软件按KV前缀预取、显式管理128GB设备DRAM staging，并在RDMA发送完成后才回收，减少地址查找往返与重复保留。用户侧仍通过RDMA连接远端池，不要求GPU直接接CXL fabric。[§3–6](https://arxiv.org/html/2612.07902v1)

Dynamo1.3.1/vLLM0.23.0、四服务节点八H200、400Gbps，聊天对照四GPU；Opus4.5/Kimi-K2命名的是编码Agent输入轨迹，目标为Qwen3-Coder30BA3B，聊天用Llama3.1-8B。相对远端DRAM吞吐保留82.7/95.2/75.5%，相应尾TTFT更差，两个Agent p99高20.61/16.90%。**成本口径存在内部矛盾：**§6.1明确按每个CXL-HM控制器5K美元估算，Table2的10.98K+4Cd即30.98K，对所测1.5TB远端DRAM的108K约少71.31%，同时提供8TB SSD容量；但§2及§6.2仍称约十分之一。前者是含该控制器假设的远端池组件成本，均不含相同GPU等整服务成本，不能混用成单一整机节约倍率。

**建议深入阅读、继续观察工件。** 价值在真实硬件上的staging生命周期与尾延迟取舍；软件管理DRAM/SSD对照E-CMX由CPU模拟，不能等同实测BlueField4 CMX。原文未提供完整可复用代码/硬件工件，采购或采用前必须澄清成本假设并重跑同负载。

### Rank-Provenance Gap：先核worker实际rank映射，再解释网络拓扑性能

**机构／作者团队：Weicheng Xue作者团队。** 12月4日00:31 UTC提交、12月7日目录公告，`2612.06664v1`，补录。报告审计16种启动路径：PyTorch2.11的torchrun c10d最终按参与者名称排序，显式node-rank仅对static合同生效；历史verl Ray又按IP字符串排序。启动成功、成员数正确不保证实际rank-to-host布局符合操作者意图。[§3–6、Appendix A](https://arxiv.org/html/2612.06664v1)

Ascend910C双机框128die、同节点和权重refit设置，保持机框连续排序的稳态步178.65→156.70s（12.3%）；相同跨机框次数的另一均匀排列又比历史默认快17.46s，跨界计数并不足以解释全部性能。另三对机框大报文AllGather完全交错时约98–101降到48–55GB/s；单机框actor更新差<2%，A800/InfiniBand排序差与重复波动相当。作者的固定分配对照，不是跨平台普遍拓扑收益。

**建议优先采用启动自检思路。** 把声明host manifest与worker实际rank映射、并行组一起记录，先验证再归因。本文链接固定PyTorch/verl代码与上游改动；本轮核的是报告证据，未重新执行启动或全审16路径，历史缺陷不代表当前版本仍相同。

### Transformer Engine：保持参数dtype与量化图的身份，修正单卡专家并行路径

`IdentityQuantizer.update_quantized`在无显式dtype覆盖时改为沿用目标dtype：此前`FusedAdam(master_weights=True)`把FP32主权重写回HybridQuantizedTensor内的BF16副本，会把副本升成FP32、占用翻倍，并触发FSDP2下一轮all-gather的dtype一致性检查。JAX专家并行（EP）大小为1时改走本地置换；MXFP8的尺度随token一起置换，填充行使用单位尺度，因为E8M0没有零。前者有优化器回归，后者有单卡/量化分派测试；均不是吞吐结论。**建议受影响训练栈优先核查并考虑采用**，尤其要在一次优化器更新之后再验证参数和通信布局。

一手来源与固定基线：[NVIDIA/TransformerEngine #4045，2026-12-08，`61ba2b3f7`](https://github.com/NVIDIA/TransformerEngine/pull/4045) · [NVIDIA/TransformerEngine #3884，2026-12-07，`c00be5d15`](https://github.com/NVIDIA/TransformerEngine/pull/3884)。

### Transformer Engine：让XLA消除重复MXFP8量化；CuTe DSL变成默认依赖

JAX量化原语只为会写amax的tensor-scaling路径保留输入输出别名；MXFP8不再给常量amax捐赠缓冲，同时把`jnp.empty`占位改为可合并的确定值，使公共子表达式消除（CSE）能合并同张量的量化。作者在DeepSeek-V4 MaxText/GB300/MXFP8栈报告输出、输入/权重梯度逐位一致，8层四卡代理每步少4.85ms，量化核440→344、copy核602→164；8节点×4卡约少25ms，但未给完整步时分母，不能转换为整机加速比例。

同日CuTe DSL核默认开启，并声明`apache-tvm-ffi`构建依赖及`nvidia-cutlass-dsl`运行依赖；缺少构建支持和运行包有不同报错/警告路径。NVFP4另统一量化API、弃用非融合入口，迁移时应核对调用而不只升级wheel。**建议深入阅读并在固定编译栈复现**；最终已删除`NVTE_WITH_CUTEDSL`构建开关，运行时关掉DSL不免TVM-FFI构建依赖；仅部分MXFP8尝试DSL并保native fallback。默认开启也会改变安装和编译条件。

一手来源与固定基线：[NVIDIA/TransformerEngine #3917，2026-12-07，`ffbc8d9ed`](https://github.com/NVIDIA/TransformerEngine/pull/3917) · [NVIDIA/TransformerEngine #3997，2026-12-07，`8b6c6bafb`](https://github.com/NVIDIA/TransformerEngine/pull/3997) · [NVIDIA/TransformerEngine #3944，2026-12-07，`269df2696`](https://github.com/NVIDIA/TransformerEngine/pull/3944)。

### Transformer Engine：融合SwiGLU接受自然gate/up布局，检查点转换仍由框架负责

`glu_interleave_size=None`可把每个专家的`[gate | up]`权重直接交给grouped MLP融合，32路交错布局仍可选。最终派发同时检查cuDNN核的自然张量布局、GLU通道顺序、精度和架构能力；自然布局要求FFN维度为128倍数，支持域为SM100/103/107及相应BF16、MXFP8、NVFP4配方，SM107确定性块缩放融合不支持。改变开关不会转换既有权重或优化器状态，NVFP4单组权重等组合也有额外限制。**建议框架作者深入阅读**最终`grouped_mlp.py`能力检查和checkpoint约定；未在此声称通用训练加速。

一手来源与固定基线：[NVIDIA/TransformerEngine #3851，2026-12-07，`052e9dfb6`](https://github.com/NVIDIA/TransformerEngine/pull/3851)。

### TensorRT-LLM：Rubin三处同步修复有编译证据，仍待硬件重放

MXFP8融合FC1+FC2的多CTA scheduler槽改cluster作用域acquire/release；Kimi K3.1 router/push GEMM读取peer DSMEM mailbox前补cluster acquire；paged MQA-logits在释放TMEM前增加所有256个math线程的barrier与load fence。它们分别约束“别的CTA写入已可见”和“别的warp读完才能释放”，单CTA或同warp验证不足。三个PR均已合入，但作者仅报告sm_107a编译，未在硬件执行本次修复；依赖helper和其它同族核不因此得到覆盖。**建议受影响Rubin路径优先安排硬件回归，当前继续观察验证**，不能把主干合入写成已证无竞态。

一手来源与固定基线：[NVIDIA/TensorRT-LLM #23211，2026-12-07，`7d6e2c023`](https://github.com/NVIDIA/TensorRT-LLM/pull/23211) · [NVIDIA/TensorRT-LLM #23210，2026-12-07，`1630830bc`](https://github.com/NVIDIA/TensorRT-LLM/pull/23210) · [NVIDIA/TensorRT-LLM #23209，2026-12-07，`446547a9f`](https://github.com/NVIDIA/TensorRT-LLM/pull/23209)。

### AITER：三类静默错误分别来自专家ID、K尾部和跨rank旧消息

有效专家少于topk时，旧`topk_gating/topk_softmax`可重复ID；即使权重为零，下游仍排队同一token/专家对，能超过每专家最多一条/token的队列预算。新marker区分无效专家与已选槽，输出互异ID/无效权重零，有限输入保持逐位。gfx950 BF16 OPUS GEMM在K不整tile时同时清零A/B寄存器尾部，防止padding/下一行甚至NaN污染；host仍限制偶K、特定流水tile数为偶数，不能写成任意K都支持。MegaMoETP small-M与LB两种metadata格式共用arena，旧expert ID可碰巧等于epoch；新高位tag使旧格式不能伪装完成。作者TP8 MI355X混合LB/small-M复现由错值/超时恢复，136项多卡测试通过。**建议相关路由/小M/非整K负载优先核查采用**。

一手来源与固定基线：[ROCm/aiter #8385，2026-12-07，`e62e1a7e3`](https://github.com/ROCm/aiter/pull/8385) · [ROCm/aiter #8826，2026-12-07，`5da4714f3`](https://github.com/ROCm/aiter/pull/8826) · [ROCm/aiter #9293，2026-12-07，`5daccf6e6`](https://github.com/ROCm/aiter/pull/9293)。

### AITER：精度、RoPE配对与GPU stepping不可由“同架构”替代验证

GDN prepare的非对角逆块乘法把输入/中间值保持FP32，修复“只有累加FP32仍丢失BF16残差”；最终送WY阶段仍转BF16。强相关key、beta≈1、弱衰减是所示压力条件，不能据此承诺所有序列精度提升。NeoX partial rotary用lane±offset取配对，替代仅在offset为2次幂时正确的XOR；96/192/48旋转维等原host已接受输入会静默配错，当前已知生产模型多为2次幂，影响域需先核实。gfx1250 A0不再加载B0 PS1 MLA code object，改FlyDSL JIT并恢复loader硬门禁；A0另一个BF16 JIT全零问题仍被skip，并未在此解决。**建议把实际维度和stepping加入验收矩阵**。

一手来源与固定基线：[ROCm/aiter #6911，2026-12-07，`d53764d95`](https://github.com/ROCm/aiter/pull/6911) · [ROCm/aiter #8649，2026-12-07，`80687b49e`](https://github.com/ROCm/aiter/pull/8649) · [ROCm/aiter #9108，2026-12-07，`d30a96ed4`](https://github.com/ROCm/aiter/pull/9108)。

### MoRI：SDMA批量搬运默认关闭，独立harness收益尚未变成整服务证据

UMBP `HbmCopyEngine::Submit`可用ROCr批量API发送分散片段，不占计算单元；每op≤1024片段、独立完成signal并等待，未启动可fallback，已在途超时则失败并熔断，防止重写目的地。`UMBP_HBM_COPY_HSA=1`显式启用，`HSA_SDMA_LINEAR_B2B=1`必须早于首次HIP初始化。MI355X/ROCm7.14、xGMI、hipMalloc+peer、30次p50的8448B×793片段：ROCr127µs、HIP批量176–299µs，单连续122µs；未设前置变量反为6078µs。**并非同一集成代码的端到端结果**，HIP-IPC池、多rank并发和decode收益未验证，L1 CopyBatch尚未接入。**建议继续观察，确有CU竞争再考虑复现**。

一手来源与固定基线：[ROCm/mori #1128，2026-12-07，`28eafd841`](https://github.com/ROCm/mori/pull/1128)。

### TPU：GDN更换上游核仍需状态适配，异步H2D修复保证host源存活

tpu-inference GDN改调用固定`tokamax==0.0.18.dev20261116`，把分立state适配为tuple，非FP32 conv_state在入口提升、出口转回；并非上游核原生接受BF16 state。TPU v6e-8/TP8、8192token的GDN层微基准704.06→392.89µs（1.79倍），48层累计估算少14.93ms，不是整服务实测。DeepSeek-V4 cache子类另透传`bounded_replay`，修复LKG更新后初始化失败，作者用同夜测命令验证MMLU。

TorchTPU在延后H2D回调前同步持有pinned host指针，到StartTransfer接手后释放，防止等待event期间源内存已回收；不能直接依赖device-ready future，因为donation可能抢先改变buffer。flex_attention新增按forward block表累加dQ，反向开始返回dq/dk/dv；未据此声称所有Flex mask与训练组合齐备。**建议TPU服务/训练栈优先核查版本契约和异步生命周期**。

一手来源与固定基线：[vllm-project/tpu-inference #4023，2026-12-07，`1d8efe387`](https://github.com/vllm-project/tpu-inference/pull/4023) · [vllm-project/tpu-inference #4092，2026-12-07，`3c49e0fa3`](https://github.com/vllm-project/tpu-inference/pull/4092) · [google-pytorch/torch_tpu@`73f282706`，2026-12-07](https://github.com/google-pytorch/torch_tpu/commit/73f2827068f83baa0f0e3b5b089eacdcda8d05f5) · [google-pytorch/torch_tpu@`d2fb6760f`，2026-12-07](https://github.com/google-pytorch/torch_tpu/commit/d2fb6760f1b85470959dd32bf61989942e3b8e41)。

### Tunix：后台线程补mesh上下文；大检查点直达TPU有格式边界

server-mode后台线程缺JAX thread-local mesh时，Qwen3 MoE可静默退回无分片dense专家循环；ModelRunner在JIT外设置配置mesh，并改用当前/抽象mesh解析。MaxText rollout新增显式unscanned checkpoint路径、eval清掉in-flight weight-update配置；Pathways persistence默认关闭，启用后plain Zarr v2可经Orbax直接恢复到TPU worker，避开曾在397B检查点上OOM的120G controller容器。OCDBT/Zarr3仍经host staging，不能套用收益；训练raiden和直接load路径也不能混配。**建议大模型RL和异步服务部署深入阅读并考虑恢复对照**，所核commit提供配置/线程回归而非新吞吐榜。

一手来源与固定基线：[google/tunix@`9e09d0636`，2026-12-07](https://github.com/google/tunix/commit/9e09d0636620c5d707587df0439795bd6c32a40f) · [google/tunix@`f57d91434`，2026-12-08](https://github.com/google/tunix/commit/f57d914341843f18a981f573c9c354b6c2b894dd)。

### XLA/JAX：用显存换解除注销死锁；压低重复host与编译工作不等于已测加速

XLA默认在独立共享CUDA context注册host内存，避免primary-context注销锁与在途collective/待提交copy互锁；首个注册设备额外约390MiB，其它设备不另付，变量可退回旧行为。command buffer动态allocation索引只算一次，但地址仍每次比对，变化仍重录，benchmark尚待；LatencyHidingScheduler先串接上一轮的0.9倍内存预算重排，不满足再从原序列重启，全部失败保留估算最低内存试次，并未改变估算器。

cuDNN runtime-compiled fusion默认至多保留一个NVRTC候选，以免逐plan编译；显式runtime fusion或determinism/TF32/graph/tensor-IR过滤条件下规则不同。JAX Mosaic非collective tcgen05.commit改predicated inline PTX保uniform地址，避免ptxas寄存器退化/spill；collective仍走旧intrinsic规避另一个编译器问题。**建议编译/通信栈深入阅读并在真实图复现**，不把这些机制变化折算为未经测量的百分比。

一手来源与固定基线：[openxla/xla@`7dbebed6f`，2026-12-07](https://github.com/openxla/xla/commit/7dbebed6faf5ed001a789c6b42107662c35fecd3) · [openxla/xla@`859b15c62`，2026-12-07](https://github.com/openxla/xla/commit/859b15c6247597edcbe9f09b3ba4e7ba49422df3) · [openxla/xla@`51f4a0f5b`，2026-12-07](https://github.com/openxla/xla/commit/51f4a0f5b199f11968a4652bc00be1945cf458a8) · [openxla/xla@`8039f775a`，2026-12-07](https://github.com/openxla/xla/commit/8039f775a988bdd8b9756556f62c4b8af85c1601) · [jax-ml/jax@`cc2ff885b`，2026-12-07](https://github.com/jax-ml/jax/commit/cc2ff885b5961529b994e65af158269b79092664) · [jax-ml/jax@`0bf67ad73`，2026-12-07](https://github.com/jax-ml/jax/commit/0bf67ad737ebe1594bc372ce931ddfd9a2206b7b)。

### Triton：Rubin TMA validity改按dtype推断，AMD单分区加载修正等待计数

Gluon Rubin TMA把显式per_16B_fp4等字符串改为none/auto/full；auto根据descriptor dtype选择采样sentinel，FP4须使用`float4e2m1x2`，不能继续把uint8缓冲当作隐含FP4。Rubin attention示例可选packed FP16 exp2和混合精度row-sum，理论指令吞吐翻倍不能直接写成attention两倍。

AMD允许TDM load写partitioned shared buffer的单片视图，store/gather/scatter仍有更窄支持域；异步wait数从descriptor布局计算，与lowering实际指令数一致，修复按目标partition布局多算导致wait过早结束。**建议DSL/编译器作者深入阅读并核查升级兼容**，关注dtype语义和指令计数，不只是否通过verifier。

一手来源与固定基线：[triton-lang/triton #13146，2026-12-08，`2e85e2cd9`](https://github.com/triton-lang/triton/pull/13146) · [triton-lang/triton #13148，2026-12-07，`1122fb573`](https://github.com/triton-lang/triton/pull/13148) · [triton-lang/triton #12943，2026-12-07，`059536592`](https://github.com/triton-lang/triton/pull/12943)。

### FlashAttention：稀疏块前向动态领取tile，避免通信占SM时静态分配长尾

Flex causal block mask抵达FA接口时没有dense causal标志，旧heuristic误判为dense noncausal静态persistent。**最终patch不只是改成SingleTile**：SM100家族、非varlen、单split的block-sparse前向默认使用cluster launch control（CLC）动态领取，并排除静态persistent与仅在dense测过的global LPT。GB300 BF16、3头/1M token、D192/128，另一路8CTA各占200KB共享内存0.5秒模拟重叠all-gather：旧1.043–1.063s，新0.613–0.621s；独占0.613–0.622→0.604–0.608s。真实FSDP收益仍需整步验证，backward未改。**建议长上下文且通信重叠的Flex训练考虑复现**，避免用独占核时选调度器。

一手来源与固定基线：[Dao-AILab/flash-attention #3277，2026-12-07，`0fe4615ff`](https://github.com/Dao-AILab/flash-attention/pull/3277)。

### Ascend：QLI改用已修复CANN核；共享专家的TP选择必须独立

36-Cube Ascend950DT的候选QLI旧arena分配72个scratch槽、四个view只覆盖64，部分候选未写而长度有效，下游QSLI可越界。适配层将候选核和metadata builder一起切到`cann_ops_transformer.ops`，依赖CANN9.3.0.P257的动态scratch-view修复，并转换MXFP4枚举/E8M0载体dtype；不能只换单个kernel。作者两台36-Cube节点有候选bounds/unique和下游执行及30分钟P/D回归，条件与普通32-Cube不同。

细粒度dense-MLP TP此前可误选共享专家weight切片，融合W8A8 runner又绕过dense collectives，算出单分片文本错误；最终共享专家分支提前返回，按自己的TP/DP或标准TP分组。旧revision A3真实算子中未修单rank相对L2约0.968–1.074，修后八个逻辑rank与完整权重控制逐位；当前头有dispatch/构造回归，不能把逻辑rank注入当完整八卡服务证明。**建议相关A5候选注意力和细粒度TP部署优先核查采用**。

一手来源与固定基线：[vllm-project/vllm-ascend #24632，2026-12-07，`b99e809f5`](https://github.com/vllm-project/vllm-ascend/pull/24632) · [vllm-project/vllm-ascend #24735，2026-12-07，`db161311b`](https://github.com/vllm-project/vllm-ascend/pull/24735)。

### Ascend融合交付：32-Cube BF16 MegaMHC与A2共享专家都有版本门槛

Ascend950打包固定DeepGEMM-Ascend0.1.6和JIT headers；符合32-Cube、四HC route、hidden等条件且runtime安装时，DeepSeek-V4.1 target/draft正常forward自动选BF16 MegaMHC，融合上层post、延迟pre和RMSNorm，Engram/PP/变row replay仍保物化与顺序。当前头实际32-Cube M8/H5120五输出对独立参考通过；与另PR组合的两节点性能不能隔离本PR增益。A5 standalone wheel/editable需deepgemm extra。

A2 `enable_fused_mc2=3`开放MegaMoE共享专家融合，依赖CANN对应routed-W4A8/shared-W8A8签名，不能只打开capability。A5 grouped-matmul+OAI SwiGLU+MX输出量化另支持MXFP4 scale_alg2和有限NZ/MXFP8 scale_alg1，后者平均每本地专家≥513行；上游base的NPU回归仍待、速度来自原型revision。A3共享专家row padding改一Triton核，历史同机16卡TP16长prompt结果有3.79% TPOT降低，但MTP接受率/样本数不同，不能作严格因果。**建议按交付版本考虑复现，避免叠加组合收益**。

一手来源与固定基线：[vllm-project/vllm-ascend #24151，2026-12-07，`49be7159d`](https://github.com/vllm-project/vllm-ascend/pull/24151) · [vllm-project/vllm-ascend #24640，2026-12-07，`4320bd804`](https://github.com/vllm-project/vllm-ascend/pull/24640) · [vllm-project/vllm-ascend #22756，2026-12-07，`906a3cfda`](https://github.com/vllm-project/vllm-ascend/pull/22756) · [vllm-project/vllm-ascend #24253，2026-12-07，`d260e82cb`](https://github.com/vllm-project/vllm-ascend/pull/24253)。

### torch_npu：flatten后的launch轴、分配顺序和数值边界一同修正

Inductor坐标flatten后同步更新split/tiling轴并废弃旧grouped autotune计划，防止launch grid与loop体按不同坐标分块；C++ launcher与同步锁的参与block数按mix_mode选择Vector/Cube物理核上限。FXRT给新输出alloc加前一launch控制边，避免几乎全部分配排在首kernel前，alias/view跳过防成环。T5作者无profiling、30预热/200同步计时、两轮交替22.127→21.157ms，但所核正文未充分给硬件，不能跨平台推广。

ComboKernel对同成员源码复用编译产物，调优时间按输入布局/实参与完整配置复用，最终仍实测整核；slice-cat对共享embedding输入预物化，避免别名与dtype转换读错。A5 DVM GELU对齐分段erf的FP32系数bits及FMA，训练归约修复还包含**指定模型benchmark的sum fallback**与DVM submodule更新，不能宣称所有DVM归约已改善。**建议编译栈维护者深入阅读固定commit及其测试**；不将源码重用折算为未测模型速度。

一手来源与固定基线：[Ascend/pytorch@`3958ed6f8`，2026-12-07](https://github.com/Ascend/pytorch/commit/3958ed6f878da727ddc7547d64aef695e156c9fb) · [Ascend/pytorch@`aae70079f`，2026-12-07](https://github.com/Ascend/pytorch/commit/aae70079fc669c61211644ff2e44c5c3530844f1) · [Ascend/pytorch@`264a95b90`，2026-12-07](https://github.com/Ascend/pytorch/commit/264a95b909db1160c8f5459339fd449851f26e1c) · [Ascend/pytorch@`5e22fe452`，2026-12-07](https://github.com/Ascend/pytorch/commit/5e22fe45220ecc43888029aacb7d7bafe15f1d32) · [Ascend/pytorch@`0e11a74b2`，2026-12-07](https://github.com/Ascend/pytorch/commit/0e11a74b2cb8c84ee972f5f38012acc74dd7a31e) · [Ascend/pytorch@`e393be37a`，2026-12-07](https://github.com/Ascend/pytorch/commit/e393be37a25ae4e563543d9dc047491a379ee466)。

### cuDNN前端：逐查询key mask与低比特KV缩放补接口，支持域并非任意组合

SM100/103批不变（BI）类新增每query row的int32位图`key_mask`，与causal/window/padding相与，服务D64/D128、dense/padded Q、FP16/BF16 KV的single-Q/swap-AB；THD、D256、mixed-FP8 KV不支持，FlashInfer自身mask重打包与plan序列化还未验证。mixed低比特KV另在`graph.sdpa`接正有限标量`descale_k/v`，Q/O仍16位、KV为FP8存储，K倍率并softmax scale、V倍率在最终输出舍入前乘；不是FP8 MMA的`sdpa_fp8`。multi-Q、quadrant及后端engine对这些输入拒绝。

THD backward允许实际buffer小于声明token capacity，按live offsets的端口跨度绑定、检查所有gradient对的部分重叠，Stats物理head stride仍须完整。Hopper ragged score_max/sum_exp另有FROST临时计划，规避当前被guard的后端SM90。**建议框架集成人员深入阅读并回归tree verify、packed训练和缩放**，不把新增接口理解为所有engine/类/架构的共同保证。

一手来源与固定基线：[NVIDIA/cudnn-frontend #3212，2026-12-07，`a3ca29ee5`](https://github.com/NVIDIA/cudnn-frontend/pull/3212) · [NVIDIA/cudnn-frontend #3245，2026-12-07，`4a438b66d`](https://github.com/NVIDIA/cudnn-frontend/pull/3245) · [NVIDIA/cudnn-frontend #3219，2026-12-07，`df32f5da3`](https://github.com/NVIDIA/cudnn-frontend/pull/3219) · [NVIDIA/cudnn-frontend #3120，2026-12-07，`0d9357e86`](https://github.com/NVIDIA/cudnn-frontend/pull/3120)。

### cuDNN前端：窗口外整页与尾行的NaN污染分别修，后端仍有独立缺口

FROST half与FP8/MXFP8 paged loader跳过滑窗之前的完整页，防止即便softmax权重为零仍由`0×NaN`污染输出；BI小page gather（1/2/4token）单独补first-page。最终FP8追加还修三份此前遗漏的half核，作者在多个真实架构有红→绿回归。**活页内masked行仍要求有限值，每个page-table槽仍要合法**；不是承诺所有masked数据都不读取，也没有修cuDNN后端engine。旧1.34.1-b2未含新gather，所以不受其中那一项影响。

D128 single-Q把paged V尾部清零扩到非BI，mixed-FP8KV排除；multi-Q及D256 swap-AB尾部仍有gap。被拒绝的swap-AB清零原型有4%退步，不在最终patch中。**建议有SWA/padded KV和复用内存的部署优先核查**，按实际engine/版本复现poisoned页和尾行，不能只跑随机有限输入。

一手来源与固定基线：[NVIDIA/cudnn-frontend #3207，2026-12-07，`4b23d6083`](https://github.com/NVIDIA/cudnn-frontend/pull/3207) · [NVIDIA/cudnn-frontend #3244，2026-12-07，`04aced4ef`](https://github.com/NVIDIA/cudnn-frontend/pull/3244) · [NVIDIA/cudnn-frontend #3287，2026-12-07，`6d012440e`](https://github.com/NVIDIA/cudnn-frontend/pull/3287) · [NVIDIA/cudnn-frontend #3220，2026-12-07，`da9a42c88`](https://github.com/NVIDIA/cudnn-frontend/pull/3220)。

### cuDNN前端：guard会静默算错的plan，并覆盖反序列化绕过入口

engine8 streamK decode在execute-time KV shape override上可忽略新长度，9.21–9.30均有错O；前端在支持/构建及execute处拒绝，反序列化plan也不能绕过，后端修复当时仍审核中。另一guard覆盖SM100/107 paged dense single-Q、GQA≥17、D65–128、KV>256的engine10/18错误输出，与旧THD guard共用版本阈值。`update_cuda_graph`面对foreign/错误节点类型在修改前拒绝，并清理CUDA错误状态，避免一次失败污染后续调用。**建议保存/恢复plan或动态override的服务优先核查**；这是选择层绕行，不等于已修所有发行后端。

一手来源与固定基线：[NVIDIA/cudnn-frontend #3225，2026-12-07，`354fc6339`](https://github.com/NVIDIA/cudnn-frontend/pull/3225) · [NVIDIA/cudnn-frontend #3217，2026-12-07，`4e3a49fbb`](https://github.com/NVIDIA/cudnn-frontend/pull/3217) · [NVIDIA/cudnn-frontend #3197，2026-12-07，`75354a18f`](https://github.com/NVIDIA/cudnn-frontend/pull/3197)。

### cuDNN前端：warp子集barrier已有硬件检查，另外三项同步还仅编译核验

block-scaled MoE的warp-role等待改为unaligned subset named barrier，全CTA barrier仍保持aligned。作者在GB200与Rubin真实synccheck观察旧dGLU/quant/wgrad错误归零，非仅通过编译；这组没有速度测量。另三项分别给多CTA chunk-scheduler广播补cluster acquire、SM100 MoE epilogue退出前排空最后TMA store read、Hopper NSA selection退出前排空TMA读：最终只提供CPU `cute.compile`/IR验证，没有设备错误复现或长压，FlashInfer导出模板还需独立匹配。**建议优先区分已实测修复与待硬件验证修正**，不要用同一“已解决同步”措辞合并证据层级。

一手来源与固定基线：[NVIDIA/cudnn-frontend #3181，2026-12-07，`81f621c65`](https://github.com/NVIDIA/cudnn-frontend/pull/3181) · [NVIDIA/cudnn-frontend #3096，2026-12-07，`f57dc2ab8`](https://github.com/NVIDIA/cudnn-frontend/pull/3096) · [NVIDIA/cudnn-frontend #3094，2026-12-07，`8e1d6b263`](https://github.com/NVIDIA/cudnn-frontend/pull/3094) · [NVIDIA/cudnn-frontend #3095，2026-12-07，`6f09dfad2`](https://github.com/NVIDIA/cudnn-frontend/pull/3095)。

### cuDNN融合训练：Rubin分块发布与重算h闭环，JAX KL目标需显式选择

SM107 MXFP8 grouped quant支持完成一个D列chunk就发布signal，供EP combine提前消费，另有PDL入口释放；generate_c不在该signal覆盖域，组合会拒绝。GLU允许不产column-quantized D；dGLU可同时重算并列量化activation h，减少FC2 wgrad前独立SwiGLU+quant。Rubin16项TE overlap backward来自包含该commit的验证栈，不是当前单分支独立证明。SM100 epilogue优化在GB200五模型EP4/8共15格的dGLU核几何均值时间0.942倍，无column GLU0.973倍；未改完整调度器，不能叠加历史栈速度。

JAX packed THD sparse indexer backward支持局部ID/显式prefix，`clip_log=False`另提供稳定未裁剪KL梯度，旧True仍默认；FP32 dK原子加无普遍逐位保证。BI residual-add+RMSNorm保持先按输入dtype舍入sum、再fold norm的类契约，只有相同行布局/元素大小允许特定原地覆盖，其他overlap拒绝。**建议低精度MoE/稀疏训练集成人员深入阅读目标、输出和发布边界**，不得把局部determinism当多设备整步保证。

一手来源与固定基线：[NVIDIA/cudnn-frontend #3154，2026-12-07，`8082217b1`](https://github.com/NVIDIA/cudnn-frontend/pull/3154) · [NVIDIA/cudnn-frontend #3159，2026-12-07，`7d161c403`](https://github.com/NVIDIA/cudnn-frontend/pull/3159) · [NVIDIA/cudnn-frontend #3185，2026-12-07，`5ffd63eda`](https://github.com/NVIDIA/cudnn-frontend/pull/3185) · [NVIDIA/cudnn-frontend #2909，2026-12-07，`205b088d6`](https://github.com/NVIDIA/cudnn-frontend/pull/2909) · [NVIDIA/cudnn-frontend #2893，2026-12-07，`1592ad629`](https://github.com/NVIDIA/cudnn-frontend/pull/2893) · [NVIDIA/cudnn-frontend #3111，2026-12-07，`52f738d17`](https://github.com/NVIDIA/cudnn-frontend/pull/3111)。

<a id="topic-7"></a>
## 评估与可靠性

### SubQ Snap1.3独立评测（Artificial Analysis，12月7日）：决策分提升同时包含校准和弃答行为

AA Decision Index v2.1为77，对1.2的73；忽略confidence的headline64对59，Brier0.17→0.14。AA-Symmetry一致性53%→69%，但HLE-MultiChoice尝试率50%→22%、准确率9%→2%，该子项增益主要来自弃答，不能写成解题准确率上涨。定价不变，AA给每百万Decision Index任务137美元；不是单百万输入token成本。报告未给足运行硬件/置信区间，77对其他76的差距不可视为显著胜出。[评测方原文](https://artificialanalysis.ai/articles/snap-1-3-scores-77-on-the-decision-index-v2-1)。**建议深入阅读并复现任务校准/覆盖率权衡**；训练架构和数据未披露，现有证据是独立评测方报告，不是本轮独立复跑。

### Jev音频决策的两项负对照（FunAudioLLM，12月7日）：偏好顺序与应用门控都可能掩盖模型能力

台湾华语TTS盲听快照74票、71对、25句，其中66票明确选一段。两种录音顺序×两种候选顺序平均后，完整Jev与人票一致42/66、Tiny33/66；**恒选B已达43/66**。完整Jev71对中没有一对在四种顺序下始终同赢家，Tiny为9对。完整模型BF16/L20Z，TinyFP32/M4CPU，每模型284次请求；句子/录音复用、独立听者数未知，不能把此小样本外推所有语言或偏好。[固定数据与协议`07f5354d`](https://huggingface.co/datasets/FunAudioLLM/Jev-TTS-Listener-Preference-zh-TW/tree/07f5354d228f1078dcdfbd54030cccf0bd46e219)

另一套23段配对重放固定同波形和原应用策略，只切avatar-speaking布尔状态：6人说“stop”，空闲时全发包，发声时6段全零包；策略把短话压为backchannel。AMI还有幅度门限未开turn与显式suppression两种不同路径。它**没有播放avatar声音或模拟重叠讲话**，故不能声称测得真实打断准确率或用户意图；它定位的是门控组合行为。[固定重放`87930998`](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Voice-Turn-Replay/tree/87930998c0c36d81cec0da1c3008eab71a019bbd)。**建议考虑复现顺序交换与策略开关对照**，把模型分数、门限和实际转发动作分别验收。

### Jev Tiny语音质量头（FunAudioLLM，12月7日工件）：小头适配优于直接把原生分数当MOS

原Tiny在232段德语NISQA LiveTalk上平均绝对误差1.748 MOS分，平均预测4.48而人均2.76；Base排序相关0.626高于Tiny0.328。新研究用1,020段英语训练Score头、另200段选检查点，再测同232德语：BF16误差0.438，对英语训练集线性标定0.659；同转换器Q8误差0.431，原Q8为1.767。此处是头适配与原模型/标定的对照，不能当未知录音上的通用MOS保证。[固定逐录音数据、原始人票与研究链接`9b2c22f7`](https://huggingface.co/datasets/FunAudioLLM/Jev-NISQA-LIVETALK-Evaluation/tree/9b2c22f769b7cfd3bed996f6f739ed5918c83115)

**建议考虑复现跨语言校准和低质量召回。** 232段仅八说话者、58条件，含32参考录音；released base的训练重叠未知，新增设备/语言仍需独立验证。本轮只读公开记录，未重训该头。

### 编程Agent科研RCT（Anthropic/MIT作者，12月7日）：使用率和项目启动增加，六个月论文产出未检出提升

在960名此前未用编程Agent的美加定量社科研究者中随机400人获两个月Claude Code，560人为对照，另248早期自选使用者单独观察。六个月时处理组启动项目约多14%，但发布/投稿数量和论文质量未检出差异；“早采用者论文更多、更好”是选择相关，不能当随机干预结果。质量由Claude Opus5.5对匿名稿件六维打分，主模型/结局预注册，六个月回复率82%对79%；质量度量不是同行最终认可。[官方研究与working paper入口](https://www.anthropic.com/research/social-science-rct)。

**建议深入阅读负结果与测量方法。** 干预主要改变编码、清洗和稳健性检查，数据获取/写作仍是约束；这解释为何局部任务便利不必转成整条科研流水线产出。六个月、有限订阅暴露、问卷与LLM评分的范围，不能推断长期无效或其他学科同效。

### AutoLogi errata：程序verifier同样可能漏全局规则，纠正标签不等于已完成人工真值审计

**机构／作者团队：Lehigh University，Ziqian Zhang。** `2612.06329v1`在12月7日目录中出现；提交历史与正文标11月4日/November而ID为2612，日期冲突未解决，本轮补录。对AutoLogi English固定数据`7ea3583`中698项校准/测试任务、93个基准谜题，逐行读官方verifier另写文本驱动checker；38谜题展示与至少一个完整任务矛盾，错误包括漏全局规则、约束误编码和无解变体。[§2–7、Appendix A](https://arxiv.org/html/2612.06329v1)

三Qwen3模型13,262输出中改695个标签，总通过率净-2.68点；小模型多被下调、8B上调，属于这批输出，**不是整个AutoLogi的错误率**。159样本158一致是模型裁决而非人工，其中两例还用于开发；checker自身也用AI辅助、未独立人工核验。含模糊阅读和11项indeterminate，去掉它们净差-3.12点；不同合理解读改变幅度。

**建议优先审计自己的奖励/评估器。** [作者checker与标签](https://huggingface.co/datasets/red-flag-research/autologi-independent-checker)称Apache-2.0；原输出不在交付内，不能仅凭包重建所有争议。其意义是定位可检查的verifier缺陷与边界，不应把新checker立即升为无误真值。

### KV trace回放：身份保真只保证固定事件序列，聚合命中率接近仍可逐请求不同

**机构／作者团队：北京大学、UC Berkeley、同济等。** 12月4日16:41 UTC提交、12月7日目录公告，`2612.07778v1`，补录。每请求“已知父前缀+新块数”可重建完整块身份；在相同初态、touch序列、边界和标签等变策略下，串行回放命中/淘汰一致。并发时还需记录admission、pin/unpin、失败分配等会改状态的事件顺序，只有到达时间和输入长度并不足够。[§1–6](https://arxiv.org/html/2612.07778v1)

六公开trace的12对历史严格回放按policy累计111万请求/12.94亿完整块一致；但Grace/GB300、Qwen3-0.6B、16-token页、131072token缓存、每请求只生1token的SGLang pilot里，FreeInference留出窗口聚合误差≤0.36%，逐请求仅91.13%–92.33%一致。客户端与模拟器顺序本就不同，不能据此断言某引擎有错。served-block命中率上升也可能伴随更多拒绝、offered-block命中率下降。

**建议深入阅读并采用双分母/事件记录。** [配套`68333c32`](https://github.com/zixinzenith/kv-cache-replay/tree/68333c32786af374c0ab5d43bc4558df20f9fb86)只提供部分CPU计数、尺寸和表格算术复核；精确历史x86构建、并发矩阵和逐请求join原日志未交付，不能称全链可复现。此身份编码也没有形式化隐私保证。

### 连续潜推理坍缩：逐latent监督与pause-token对照比“余弦更相似”更能判因

**机构／作者团队：波恩大学、Fraunhofer IAIS、Lamarr Institute。** 12月3日19:16 UTC提交、12月7日目录公告，`2612.06444v1`，补录。GPT2-small124M在已知中间值的四/六步模100算术上比较压缩、隐藏态递归、投影递归和soft token；增加pause tokens与去掉逐latent loss的控制，区分通道被忽略、生成错误和混合平均造成的几何相似。[§4–6](https://arxiv.org/html/2612.06444v1)

每条件3–5seed，训练10K/测试2K题；四步压缩带逐latent监督99.2±0.6%，去掉后22.5±3.3%且不依赖latent。原始隐状态递归用四倍训练才60.7%，六步34.8%；六步监督压缩仍有一seed明显失败。3.2倍延迟是单RTX3080Ti、batch64的此小任务对显式思维链（Chain of Thought，CoT），不是大推理模型等质量服务提速。全测试集统计的方差检测AUROC0.89不覆盖潜生成器写错内容，不能仅监几何量。

**建议考虑诊断复现。** [实现`e5a3afcc`](https://github.com/khashalavi/representation-collapse-continuous-reasoning/tree/e5a3afcc7c4ca854c994535c8ba05fcdf574bd1c)已核README和`methods.py`的Pause/Projection等最小实现。结论局限微调小模型、合成短算术，不能推出所有latent reasoning必须逐步监督。

### 扩散并行解码质量损失：低温时陈旧条件分布可比位置间相关性更关键

**机构／作者团队：Jipeng Li、Yanning Shen作者团队。** 12月3日22:39 UTC提交、12月7日目录公告，`2612.06600v1`，补录。同模型、同选位规则下，将并行一轮与逐位置更新条件的顺序解码比较，把分布散度拆成位置协同缺口与条件陈旧缺口；温度趋零前者消失，不代表贪心输出就一致。[理论§2–3、预注册实验§4](https://arxiv.org/html/2612.06600v1)

CoDA1.7B/LLaDA8B、HumanEval每次4或8位置，贪心并行相对对应顺序解码少22.5–27.5点pass@1；作者按其分解归于conditioning。在LLaDA GSM8K，输出都变了却仍解同样多题，说明“更接近顺序分布”和任务质量不可等同。验证草稿可复现所查贪心顺序输出、减少调用阶段，但未给足共用硬件/每轮成本，不能用1.08/1.64阶段当端到端加速倍数。

**建议深入阅读并用顺序同模型作为对照。** 值得检查输出读位与mask合同、低温下条件变化；这是分解与预注册测量，未提供可核公开实现链接，也不证明所有扩散模型的质量差都来自同一项。

### AVP：翻译和文化适配过人工检查，也不保证benchmark分数可直接跨语言比较

**机构／作者团队：TU Dresden/ScaDS.AI、Alexandra Institute等。** 12月3日提交、12月7日目录公告，`2612.06498v1`，补录。对原题和文化适配题先做来源配对，再用同一84模型面板、差异项目功能（Differential Item Functioning，DIF）检验版本效应，分“检出差异、未检出、不可检验”三态。[§3–5、Appendices I–P](https://arxiv.org/html/2612.06498v1)

32个版本比较：可检验BBQ单元63.1%、HolisticBias78.6%检出DIF；RTP-LX47.1%的匹配对因反应变化稀少不可检验，不能将较低检出率解释为更可比。检出指向行为变化，不判定适配错误或文化原因；面板及参考倾向构造会影响个别flag，未检出也不是等价证明。BharatBBQ重分析的小英语差额随是否含flag反号，较大Hindi差额仍正向。

**建议采用其可比性筛查与敏感性分析。** [作者分析代码/配对工件入口](https://github.com/beyond-translation/beyond_trans)在论文中声明公开，本轮未完整代码审计。跨语言模型排名、偏见/毒性分数应同时报可检验覆盖和flag敏感性，不把三家族检出率合成统一质量评分。

### 等信息量长上下文：证据要联合几份与干扰类型，比长度本身更能预测可用性

**机构／作者团队：Shu Zhou等作者团队。** 12月4日提交、12月7日目录公告，`2612.07339v1`，补录。用带已知噪声的secret-sharing任务固定上下文对答案的预测信息量，再独立改变联合证据阶数、距离和干扰；把模型实际获得的信息与可获得信息的差称利用缺口。[实验设计、Results与Tables 3–5](https://arxiv.org/html/2612.07339v1)

20M–310M控制模型在相同一bit信息、长度等条件下，证据从一份改八份，利用缺口分别增加0.64/0.33bit；外层留出预测里包含证据结构的RMSE0.094，长度单变量0.251，但这不是现成大模型统一缩放定律。自然语言carrier和Qwen3等外部任务只提供方向验证：真实任务的精确信息量和最低证据阶数不可得。另对隐藏表示作可逆变换、补偿输出头，logit几乎不变但有效秩/熵大变，提醒表示统计不自动对应行为容量。

**建议深入阅读其对照构造。** 适合长上下文数据与评估设计；不能由合成任务直接预测生产RAG收益。原文未给可核官方实现链接，未核到独立复现；资源和选择器不同的结果应分开比较。

## 覆盖范围、补录与待续查

归档检查：先读取持久状态和历史正文，回读tracker/main最新ref、树、索引及上期日报；59篇既有日报与索引共60个blob与本地逐项一致。远端根目录没有AGENTS.md/CLAUDE.md；本轮只维护日报和日期索引，不改写llm-knowledge的wiki。

| 来源类别 | 本轮实际检查 | 覆盖限制 |
|---|---|---|
| 模型/机构 | 175官网入口，140次HTTP200；207个HF组织、415目录页、335更新候选；45固定仓目标、19版本历史差分及5代码/树比较，Cohere34页报告 | 35入口非200、重定向和动态壳待恢复；HTTP200不代表全文。全站创建目录主窗枚举4721模型/2285数据集，不覆盖全站72小时全部修订 |
| 论文/评估 | arXiv十分类12月7日公告枚举931唯一ID，24篇固定v1原文（23HTML、1PDF）及方法/实验选读；补查会议与主题来源 | 24篇均按补录，未证明主窗首次公开。Atom1251行的lastUpdated请求被改写为submittedDate，不能关闭全局修订水位；目录枚举不是全部论文语义审核 |
| 工业开源 | 12仓19页1062默认分支commit、383主窗行，124PR正文/873文件patch，11个release目录；含六核心和Primus规范仓恢复 | 814目录候选保留（含维护/可能重复）；非全部分支merged_at扫描，非每文件完整正确性审计。Primus旧路径失败已恢复，不写成无更新 |
| 硬件/编译/算子 | 30仓路径尝试、32页1084commit目录；116PR/1545文件patch、19固定commit、27release目录及12个官方页面/入口 | FlagGems仅首100未翻完；候选选择核读。Intel跳通用搜索、华为JS/空壳、Google/AWS目录壳、Gaudi/libtpu/CANN分组件与wheel映射等旧缺口保留。官方入口只部分复核，不声称全厂商无新增 |

**补录、增量与纠正。** Beam 2是截止后的单项延伸，原文与权重交付分开；MSA2为补充机制报告，不当M4新权重。论文三篇提交历史日期与2612编号冲突，保留来源所显示日期与目录日期，未自动改写。AITER维护发行的短KV修复区分已报main机制与本次维护包可用性；NVIDIA TFU/NIM旧文回读后不重复收录。Cohere卡片“下次发行”与Transformers5.27真实tag分开核对；tag后main改动没有写进正式版。CENT$原始成本公式、控制器估价及“十分之一”说法的矛盾按正文保留。

**证据不足与待查。** 只见private-preview卡或未来报告时，保留已验证工件事实、不推测训练。Beam2/M4完整实现与权重、StateTier等论文的完整复现交付、若干第三方评测协议以及所有未审版本继续跟踪。cuDNN部分同步修正只有CPU编译/IR，另一些已有GB200/Rubin synccheck，不能相互替代；Ascend部分性能来自早期组合头且最终布局追加未重跑。上述边界在条目和本地台账分别记录。

四线交付经过交叉抽审，修正了最终默认值、指标分母、实际dispatch与实验版本差异；不构成所有代码/证明的完整审计。历史3868组待查完整保留，新增失败/候选另入.monitor。下一轮从本次截止继续、回溯72小时，并处理旧缺口；本地保存和远端同步状态分开，上传失败不会使正文重复生成。

<details>
<summary>同组工件/版本补充索引</summary>

- [hf:model:CohereLabs/cohere-transcribe-2.0 @ 48365bd792a8](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/48365bd792a8542f8a833ee468c261106a9dc80d)
- [hf:model:CohereLabs/cohere-transcribe-2.0-nano @ 5c711e69110b](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/tree/5c711e69110b7a9759876fe2e1ad4d831ab7bdc8)
- [hf:model:Qwen/Qwen4-35B-A3B @ e45bb9529f2e](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/e45bb9529f2e6c3f4c2c91984926a3e1619f296d)
- [hf:model:allenai/Molmo3-8B @ b00d957bc951](https://huggingface.co/allenai/Molmo3-8B/tree/b00d957bc9516a4483c7ee83d63718c25a53c108)
- [hf:model:MinimaLabs/KLM-1.6 @ 9290c15c1bcf](https://huggingface.co/MinimaLabs/KLM-1.6/tree/9290c15c1bcff3f72c23ed63d2d1305b6f1c46a6)
- [hf:dataset:h2oai/h2o-lightning-4b-decision-index @ 624192469d27](https://huggingface.co/datasets/h2oai/h2o-lightning-4b-decision-index/tree/624192469d279987e380c7b8d0066695a2a3dbbe)
- [hf:model:llamaindex/OCRia-nano @ ed2c3847a05b](https://huggingface.co/llamaindex/OCRia-nano/tree/ed2c3847a05b3e3294244d3efa2b027dcdae8c02)

</details>
