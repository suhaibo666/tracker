# LLM 技术动态日报 · 2026-12-05

> 扫描主窗口：**2026-12-04 08:57:05 → 2026-12-05 08:58:16（Asia/Shanghai，左开右闭）**。72小时回溯起点：**2026-12-01 08:57:05**。实际生成：**2026-12-05T09:18:55+08:00**。
>
> 从上轮持久化截止续扫；已回读GitHub归档及索引，与本地归档一致。本轮为**部分覆盖**：批量官网/Hugging Face请求失败后进行了定点原始来源补核；论文目录、默认分支commit清单和原文审读分开记录。历史未完成区间全部保留，不能把本期视为全域无遗漏扫描。发布日期、版本日期和本轮发现日期按条注明；只有日期的公告不推断秒级首发。

## 本次重要变化

- **Qwen4交付可下载模型，完整驻留远高于3B激活量。** 混合GDN/QSA、四路残差与大容量PLE查表一起落地，需核分词器与训练/推理输入一致性；Prelude提供多语预训练检查点和配方，但退火数据与第三方语料权利仍有边界。[Qwen4固定卡](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/README.md) · [Prelude](https://openeurollm.eu/blog/prelude-announcement)
- **新训练路线有实物，也有明确代价。** FLUNG的并行语言流、TRIP的可学习思考、NoteTaker的笔记策略值得研究；前向次数、带思考似然和任务分数不能替代总计算与完整延迟。[FLUNG](https://arxiv.org/html/2612.06003v1) · [TRIP](https://arxiv.org/html/2612.05253v1) · [NoteTaker](https://arxiv.org/html/2612.06319v1)
- **投机与KV量化进入更完整的训推对照。** DStreamer报告同步RL完整训练收益；SealKV的decode峰值改善同时伴随prefill成本，短输出可能接近持平。HeadStart和融合采样同样要计目标核竞争与质量。[DStreamer](https://arxiv.org/html/2612.04814v1) · [SealKV](https://arxiv.org/html/2612.02036v1)
- **开源框架把训推分布与状态完成边界做实。** TorchTitan回放真实top-k/top-p支持集，slime修教师请求错配和指标暗改梯度，Megatron移除dummy梯度并修MFSDP首次累加；Primus融合router修复显示吞吐正常仍可收敛异常。[TorchTitan](https://github.com/pytorch/torchtitan/pull/6406) · [slime](https://github.com/THUDM/slime/pull/2593) · [Primus](https://github.com/AMD-AGI/Primus/pull/1495)
- **SGLang1.0与Transformers5.26正式发布，主干进展另看固定提交。** SGL迁移中的管理鉴权/依赖要求值得先读；缓存、量化LoRA、PP与NPU/TPU的新修复不自动属于同日发行。[SGLang1.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) · [Transformers5.26](https://github.com/huggingface/transformers/releases/tag/v5.26.0)
- **性能证据的纠正与负结果同样收录。** 融合核大幅加速不等于服务倍增，TTFT和接受率可能反向；TFU适合监控而非替代有效吞吐，CPTC的98%编码精度不是任务准确率，Trainium4仍是2027路线图。[TFU](https://developer.nvidia.com/blog/measure-gpu-compute-efficiency-at-scale-with-nvidia-tensor-flop-utilization/) · [CPTC新解读](https://www.amazon.science/blog/aws-trainium4-delivers-the-full-value-of-4-bit-ai-with-almost-nothing-wasted)

[模型与技术报告](#topic-1) · [预训练与架构](#topic-2) · [后训练](#topic-3) · [推理与部署](#topic-4) · [开源工程](#topic-5) · [硬件软件协同](#topic-6) · [评估与可靠性](#topic-7) · [覆盖、补录与更正](#coverage)

正文常用缩写：SFT为监督微调，RL为强化学习，RLVR为可验证奖励强化学习；MoE为混合专家，GDN为门控DeltaNet，QSA为Qwen稀疏注意力，PLE为分层嵌入；TP/PP/DP/CP/EP分别为张量/流水线/数据/上下文/专家并行，DCP为解码上下文并行；KV为注意力键值缓存，MTP为多词元预测，MLA为多头潜在注意力。TTFT为首词元时间，ITL为词元间时延，HBM为高带宽显存；BF16/FP8/FP4为浮点格式，W/A数字为权重/激活位宽；BI指批不变。全部新性能数字均为论文作者/项目方的报告，本轮未训练、压测、采集设备时间线或调用付费模型服务。


<a id="topic-1"></a>
## 模型与技术报告

### Qwen4-35B-A3B（阿里Qwen，12月4日）：将混合注意力、四路残差与大容量查表带到可下载的小激活量模型

**版本与工件：**官方仓库12月4日宣布开放，模型卡固定到 **`849378c8db0d4537b7c6731738147378729d8920`**，Apache 2.0许可已实际打开。名称中的35B是主干口径：卡另列约20B的n-gram嵌入表及2B的多词元预测（MTP）模块；HF文件信息约57B参数、BF16工件114GB，不能按“3B激活”估算完整权重驻留量。[官方发布记录](https://github.com/QwenLM/Qwen4/blob/a2d8b7b6ebc9500b13725877f2cefacae5e72e25/README.md) · [固定模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/README.md) · [许可](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/LICENSE)。

**技术增量：**沿Qwen3.8-Flash-Next已预告的设计，40层每四层为三个门控DeltaNet线性注意力层加一个Qwen稀疏注意力（QSA）层；混合专家（MoE）每层选256个路由专家中的8个，加一个共享专家。QSA先按四词元成块打分，选512块，读取至多2048个已选词元及当前未满块；四路门控残差分别控制子层的读写。第二层约20.5B参数的分层嵌入表（PLE）只查当前二元/三元词组的少量行，以表容量换取局部知识，后接门控与短卷积。原生图像/视频输入、文本输出，标称1,048,576上下文。[HF与Qwen合作的架构说明](https://github.com/huggingface/blog/blob/fd5da82198e2367fbc1e8173683aeb6e2478ac7b/qwen4.md)。

**证据与限制：**这是已交付权重和配置的模型，未披露本档完整训练数据配方、token账单与总算力。卡片的部分Agent结果转引Artificial Analysis或Mercor，Work360为内部基准，不把汇总图都归作独立复现。HF部署示例使用专用`qwen4`镜像、H200、BF16权重、低精度KV/索引和MTP；330 token/s等数字未同时给出输入/输出长度，不能用来横比引擎或推导百万上下文性能。**建议深入阅读并考虑复现**PLE搬运和QSA负载边界，以完整任务质量、显存与端到端时间评估采用价值。

**复现先核tokenizer：**官方参考编码器使用`tiktoken`并区分控制token与普通内容；兼容Jinja模板即使渲染文本相同，也可能产生不同token ID。含字面`<think>`的用户内容已有具体差异示例；参考编码、兼容模板和训练输入须固定，不能将格式相同视为训推一致。[固定tokenizer说明](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/README-tokenizer.md)。

### Ash-DROID / Ash-LIBERO（Multiverse Computing，12月4日）：压缩后的VLA部署有实测，能力增益主要来自额外训练

**版本：**12月4日模型卡，Ash许可Version 1.0；DROID许可提交`bd15b5b8b9059a754461065ed65029837cae2054`、LIBERO许可提交`638395c53eb59069f942f62ce61944e383cffc00`。将π0.5发布检查点从3.62B压到1.51B/1.46B，经过组件压缩、教师恢复和专项微调。属于视觉—语言—动作（VLA）模型；压缩算法的完整可复建配方未公开，不能只凭“张量网络分析”标签推断内部实现。[发布原文](https://huggingface.co/blog/MultiverseComputingCAI/ash-a-compact-robot-model) · [DROID卡](https://huggingface.co/MultiverseComputingCAI/Ash-DROID) · [LIBERO卡](https://huggingface.co/MultiverseComputingCAI/Ash-LIBERO)。

**证据与边界：**作者同harness下MolmoSpaces 30.8%对原π0.5的20.5%，但用作教师、补训PolaRiS的全尺寸π0.5已有29.9%，所以大部分涨分来自数据与训练。LIBERO-PRO 10,000回合/模型中，仅压缩恢复为53.9%，原模型53.7%；再微调才到58.1%。这些是仿真任务和作者自测，第二团队复验仍在同一公司；按评测选检查点，缺少独立留出集。

**系统证据：**batch 1、两张224×224图、64-token指令、10次去噪、BF16、TensorRT与CUDA graph，H200上DROID每决策17.1ms对30.2ms、峰值显存3.6GB对7.3GB；8GB Jetson Orin Nano Super约230/221ms。原模型未装下只针对JetPack6.2.1和相同栈，官方也说明更新的ExecuTorch/TensorRT分拆方案能运行，不能写成π0.5绝对不能上该板。

**建议考虑复现**同数据教师与压缩模型的质量/时间，先解决许可与工件访问：模型为gated下载，列有权重和openpi/LeRobot适配代码，未代用户接受访问条款。自定义许可按年营收2000万美元设商用门槛，并有竞品训练限制；§12的“non-commercial use only”与§2授权文字并存，采用前需发布方澄清，不能当Apache 2.0工件使用。[DROID许可原文](https://huggingface.co/MultiverseComputingCAI/Ash-DROID/blob/main/LICENSE) · [LIBERO许可原文](https://huggingface.co/MultiverseComputingCAI/Ash-LIBERO/blob/main/LICENSE)。

### MAI Transcribe 2.5（Microsoft AI，12月3日发布，补录）：长关键词表与说话人识别有新工件，速度缺少硬件条件

发布说明为12月3日，模型卡标12月1日修订；本轮补录。支持65种语言、最多10,000个关键词偏置和逐词时间戳，可区分逐字/去口吃转写。对语音Agent数据构建、专业词汇转写和会议归属标注有实际价值，提供服务接口，未公开权重、架构及完整训练配方。[官方发布](https://microsoft.ai/news/mai-transcribe-2-5/) · [模型卡](https://microsoft.ai/pdf/MAI-Transcribe-2.5-Model-Card-Memo.pdf)。

**证据限制：**FLEURS给定语言、test split、按样本平均词错误率（WER）4.5%，覆盖64语且排除塞尔维亚语脚本差异；不要与65语支持数量混同。模型卡的说话人分段错误率（DER）为21.23%，上代22.85%，而发布文的复杂会议词级归属错误率（WDER）降66%是另一指标/负载，不能互换。卡中21语均值还混用日/韩/泰/中文的字符错误率。作者称一小时音频不到6秒，但未给硬件、并发和完整服务边界。**建议继续观察并用自有领域数据评估**关键词偏置的误触发、漏词及说话人归属；当前证据不足以外推部署成本或所有语言优势。

### Nex-N3-266B-Base（上海创智学院，12月2日代码披露，补录）：可核架构规格，报告与权重仍待发布

官方仓库固定 **`aaed82379b459a36d231b8713e6a0ab601221b83`**（12月2日10:04:37Z）：265.4B总参数/13.8B激活，43层（3稠密+40 MoE），每层256路由专家取6个加共享专家；两层窗口128的滑动窗口注意力后交替使用仓库标记为CSA/HCA的层，另列64头indexer、top-512与4路Identity HC。当前README未解释CSA/HCA的完整算法，不能据缩写推断细节。[固定官方规格](https://github.com/sii-nex/Nex-N3-266B-Base/blob/aaed82379b459a36d231b8713e6a0ab601221b83/README.md)。

**状态与建议：继续观察。**仓库仅有README/图片，模型、Tiny-SFT数据和技术报告均写Coming soon；标称1M上下文未伴随可核评测、消融、训练token/算力、权重许可证或执行代码。本条保留可验证架构与交付状态，不写成权重已开源，不转述二手性能排名。

<a id="topic-2"></a>
## 预训练与架构

### Prelude 9B（OpenEuroLLM，本轮补录）：公开多语预训练的中间工件，退火数据尚未全部交付

**日期与版本：**官方公告和卡片未给可核验的首发时间，本轮于12月5日发现，不将二手报道中的12月2/3/4日任选一天当确定首发。模型卡固定 **`590d0d3a842cad9a61685767dc32b4dc4e6582c0`**；数据集合固定 **`62b1b63aed85ce6d92cf7a83ff6a5d9266f5704e`**（12月2日提交）。36层、隐藏宽度4096的Qwen3式稠密文本基座使用独立输入/输出嵌入，自训约262K词表；模型面向35种目标语言；数据仓列首阶段36种语言另加代码/数学，口径不同。[官方公告](https://openeurollm.eu/blog/prelude-announcement) · [固定卡](https://huggingface.co/openeurollm/prelude-base/blob/590d0d3a842cad9a61685767dc32b4dc4e6582c0/README.md)。

**具体价值：**披露约8T词元的warmup–stable阶段和2T退火阶段、数据预算与去污染/个人信息遮盖流程，链接中间检查点、Megatron配置和公开训练日志。Leonardo上256节点/1024 GPU、BF16、张量并行4路、全局batch 2048×4096；学习率warmup–stable–decay（WSD）在约8T处分支后做`minus_sqrt`退火。主预训练4K，后续再做上下文扩展，不能把256K写成全部10T训练的序列长度。公开配置为多语数据重配、分词器和退火实验提供可追溯起点。[训练与退火配置基线](https://github.com/OpenEuroLLM/oellm-autoexp/tree/fb7dd7acf259e6740ea718bbb5aecd88b34bf002/config/experiments/baby) · [数据配方与发布边界](https://github.com/OpenEuroLLM/training-data-collection/blob/62b1b63aed85ce6d92cf7a83ff6a5d9266f5704e/baby/README.md)。

**限制与建议：**公告称80%英文/数学/代码、20%其余语言，是顶层概述；实际复现应使用数据仓分阶段token预算，不能拿候选语料量充当训练采样量。warmup–stable数据可取，退火和长上下文所用新`flag`集合仍标待发布；本轮未下载或逐片校验约55TB数据。模型权重卡列Apache 2.0，数据仓只把打包组织与注释以CC0发布，并明确不主张大部分第三方正文的权利，**不能把原始数据一概写成Apache 2.0**。评测去污染只保证作者本方训练集，德/挪/芬专项未显式去污染。卡与当前配置的RoPE基数仍有口径差异，应用需固定检查点和实际配置。**建议深入阅读**分阶段数据预算与退火检查点；用于多语预训练研究，等待缺失数据补齐再宣称全流程复现条件完备。正式instruct版本仍为WIP。

### FLUNG 8B：从零训练语言流模型，收益是并行解码时更稳健，训练计算与许可仍有限制

**机构／日期／版本：Black Forest Labs；12月3日发布、论文 `2612.06003v1` 提交于12月3日16:17 UTC，属回溯窗。建议深入阅读并考虑研究复现。** 使用变分流匹配（VFM），在所有噪声级别以分类交叉熵恢复词元。关键修正是固定较小的词嵌入半径，并把噪声采样集中到词元不能直接从噪声输入解出的区域；否则嵌入范数增长会使训练任务变成近乎直接读取输入。按块半自回归训练随机首块长度，以接入任意长度提示；约0.82T预训练、200B mid-training和4.7B监督微调词元，再做引导／流映射蒸馏及离线、在线后训练。[方法与匹配对照](https://arxiv.org/html/2612.06003v1#S4)

1B同架构、分词器、数据和训练预算对照中，自回归模型在七项任务仍全面领先；流模型的价值是四／八词元并行时比离散扩散掉分少。8B在32步、128词元块下，早停后达6.5词元／前向，GSM8K 88.5、MATH 49.7；64步早停为4.8词元／前向。**“13倍”是相对完整模型的前向次数减少，不能当墙钟吞吐提升。** 干净／带噪文本双份输入使每个监督词元约需两倍自回归训练处理量；嵌入尺度消融也未完全排除噪声日程影响。[结果与限制](https://arxiv.org/html/2612.06003v1#S5)

公开卡为7.9B主体、含嵌入约9.0B，代码／权重采用 **CC BY-NC 4.0，仅非商业用途**；需要自定义代码、BF16和Transformers 4.57.6，未重分发完整训练集。实践优先复现匹配预算的质量—前向数—实际时延三条曲线，商业采用先核许可；没有独立运行。[固定模型卡 `38e2406e4850`](https://huggingface.co/black-forest-labs/flung-8b/blob/38e2406e4850e04e78f2032a7ad4c07e57ce81fe/README.md)

### TRIP：以冻结预测器的下一段似然奖励思考，三倍数据效率伴随额外测试计算

**机构／日期／版本：Stanford；12月3日08:40 UTC，`2612.05253v1`。建议深入阅读数据受限持续预训练（CPT）的对照设计。** Thoughtful Reinforcement Pretraining（TRIP）把同家族模型分成预测器和思考器：先让预测器经CPT学会利用思考，再冻结它，用下一段原文的对数似然训练思考器，最后用新思考重做CPT；训练思考器的文档与预测器CPT文档分开，每轮预测器从初始基座重启，避免把训练记忆当奖励泛化。[§3–4](https://arxiv.org/html/2612.05253v1#S3)

Qwen3-4B在40M独特stat.ML语料上，验证负对数似然对应标准CPT约1.94倍数据；8B为3.00倍，人文学术文本4B为1.56倍。基线调学习率、回放比例和轮数；方法每8词元插一次思考，验证仍调用独立思考器，报告的是带思考生成模型似然的Jensen上界。**不是减少三倍训练总计算，也未证明去掉思考后的模型能力或下游任务同步提升**；测试额外计算和下游迁移明确留待后续。适合研究数据稀缺时的可学习计算分配，复现应同时计入思考生成、RL和推理成本。[§5–6](https://arxiv.org/html/2612.05253v1#S5)

<a id="topic-3"></a>
## 后训练

### Commitment tuning／GARL：12月4日官方解读补录，冷启动收益依赖答案似然而非普通零一奖励放大

**机构／日期／版本：Google Cloud／Google Research；12月4日新官方解读；原论文 `2604.25907v3` 为10月30日，v1为4月28日，按旧研究补录。建议深入阅读估计器与冷启动协议。** 通过承诺度q连接最大化答案成功概率和对潜在推理轨迹边缘化的对数似然。梯度放大强化学习（GARL）采样推理轨迹后，**teacher-force规范答案，计算该答案的条件似然**，再按估计成功概率的负q次幂重加权；不能简化为对从未采到成功的二值GRPO组直接放大。[固定v3的§4–5](https://arxiv.org/html/2604.25907v3#S4)

FinQA／HotPotQA／MuSiQue无任务说明、无推理标注的冷启动，Qwen3-0.6B在q≥0.75、8B在q≥0.85后起步；0.6B的FinQA用q=.75时20%错答案干扰使各指标相对下降不超过3%，q=1的pass@1从21.9降至15.6。q按验证集选择，评估含16次采样；多数大模型结果单种子，提示输入下默认学习率仍可能崩溃，有限采样估计器有偏。**没有与SFT→RL完整流程比较，机器人等非文本泛化尚未验证。** 价值在无推理轨迹但有规范答案时提供替代冷启动方案。[官方12月4日解读](https://www.research.google/blog/commitment-tuning-training-reasoning-models-without-annotated-rationales/)

### NoteTaker：冻结解题Agent，训练笔记更新策略，并只归功于更新之后的任务

**机构／日期／版本：华盛顿大学／Ai2／JHU／CMU；12月3日18:59 UTC，`2612.06319v1`。建议深入阅读长期信用分配，考虑复现。** 独立笔记模型读已完成轨迹，重写固定容量文字笔记；先蒸馏Kimi-K2.6笔记更新，再在8次更新的短任务流做强化学习。每个更新只接收它可能影响的后续奖励，同位置跨rollout比较以控制任务难度；任务模型保持冻结。[§3–4](https://arxiv.org/html/2612.06319v1#S3)

Qwen3.5-9B任务模型与9B笔记模型，在AppWorld、ALFWorld、MiniGrid的40任务测试流上，最简未训练笔记均分33.6，SFT后42.1，SFT+RL后53.8；AppWorld新应用挑战集从0到25.8。各领域分别训练笔记模型，跨领域转移只有部分成功，不能当统一通用记忆模型。短流长度、任务顺序、笔记容量和反馈是实验条件，完整部署还要计笔记重写成本；本轮未审核发布实现或独立复现。实践意义是把“如何提炼可复用经验”作为训练对象，同时避免把当前任务奖励倒灌到事后笔记更新。[Table 1–2、§5–6](https://arxiv.org/html/2612.06319v1#S5)

### CARAT：按有效奖励对比／预计生成词元分配rollout，理论无偏结论有特定边界

**机构／日期／版本：Bristol／ETH作者团队；12月3日，`2612.05757v1`。建议深入阅读并继续观察公开工件。** 对二值可验证奖励，联合预测成功率及成功／失败条件长度，按新增奖励对比的边际价值除以词元成本分四波分配样本；自适应停止的基线只使用前波或同波留一奖励。它同时改变prompt选择、组大小与优势估计，不能只归为删全错组。[§4–5](https://arxiv.org/html/2612.05757v1#S4)

4×H100-80GB、FSDP+vLLM、batch128、输出上限4096，四个1.5B–7B骨干在与150步GRPO相同墙钟预算下，六项数学均分高5.00–6.10点；R1-Distill-1.5B达到GRPO六小时终点用2.49小时。主要消融显示词元归一化影响约2点。**无偏命题针对条件独立、on-policy、未裁剪估计器，不能自动推广到完整裁剪／筛选训练**；理论最优式还有连续松弛等条件。四波引入同步屏障，极长解容易低优先，连续奖励与32B以上／MoE未验证；本轮未确认公开实现。适合将rollout成本建模扩展到真实生成长度，采用前需核分配偏差及难题覆盖。[§6、Limitations](https://arxiv.org/html/2612.05757v1#S6)

<a id="topic-4"></a>
## 推理与部署

### DStreamer：共享目标KV的短窗投机，直接优化可接受前缀并在线跟随RL策略

**机构／日期／版本：Apple；12月3日，`2612.04814v1`。建议深入阅读并考虑复现服务与同步RL两种负载。** 共享目标模型键值缓存（KV cache）的单遍adapter先经掩码扩散／一致性蒸馏初始化，再以完整提议路径的可接受前缀作奖励；目标模型仍执行无损验证。DStreamer++在目标策略更新时持续训练adapter，避免草稿陈旧。没有独立草稿KV，但在线适配仍保留目标生成KV驻留GPU，并保存adapter及CPU重放记录。[§3](https://arxiv.org/html/2612.04814v1#S3)

单H100-80GB、Qwen3-4B、BF16、FA3、TP1、CUDA graph，无权重／KV量化，prefix caching开启、最大模型长度8192、显存利用目标0.85，并发64–1024；**最高3.8倍是相同单请求输出速率下的总吞吐前沿比较**，包含prefill与decode，排除初始化／捕获／预热／分词。同步8×H100、FSDP2、Qwen3-14B／8K、500步DAPO-Math，对自回归GRPO报告2.15倍完整训练加速，包含奖励、策略更新及草稿适配，三种子质量相近。收益目前限这些同步配置，不能直接外推到异步训推分离；公开实现与模型链接已给出，本轮未代码审计。[§4、App D/F/G](https://arxiv.org/html/2612.04814v1#S4) · [官方代码](https://github.com/apple-aiml-research/ml-dStreamer)

### SealKV：封存已完成KV块，去共享均值后做短trellis量化；prefill成本必须计入

**机构／日期／版本：Lijie Yang、Tri Dao、Ravi Netravali等团队；12月1日15:32 UTC，`2612.02036v1`，回溯补录。建议深入阅读算法与服务边界。** 已完成块共享通道均值，旋转后减去该均值，再逐词元缩放并作短窗口网格路径编码（trellis）；sink／recent保留BF16，注意力内查表解码、寄存器中重建，不把完整反量化KV写回显存。[§2–3](https://arxiv.org/html/2612.02036v1#S3)

实际编码区K4V2为3.41bit／value、K2V2为2.41，含均值与scale；完整缓存仍要加BF16首尾。Qwen3-4B／8B／14B六任务均分，三位量化距BF16不超过0.7点；**H100、64K的2.81–3.44倍是各方法峰值decode吞吐，包含能容纳更大batch的效应**，同batch约1.6–1.7倍。32K／batch1注意力核只有BF16的0.68倍。H200含prefill完整吞吐：输出1K为1.01–1.11倍，16K为1.98–2.53倍，首词元时间慢24–27%。集成fused路径为head_dim128及K4V4/K4V2/K2V2；GPT-OSS的64维头是reference quantizer，不能当同一服务核已覆盖。适合长输出、KV容量受限负载，短请求需实测总延迟。[§4.7、App C.1/H](https://arxiv.org/html/2612.02036v1#S4.SS7)

### HeadStart：提前预测验证结果启动下一轮草稿，实际比原投机快3%–11%

**机构／日期／版本：Georgia Tech；12月3日18:31 UTC，`2612.06227v1`。建议深入阅读同卡重叠的代价与正确性边界。** 从目标验证器约四分之三深度读取状态，预测首次拒绝位置及纠正词元，并为若干可能结果在另一CUDA stream预备下一块。完成的验证器才可提交词元，猜中才复用，猜错按顺序重算；近似早期上下文只影响草稿质量。[§3](https://arxiv.org/html/2612.06227v1#S3)

单H200、batch1、BF16贪心、CUDA graph、输出上限2048、三次重复；Qwen3-4B／8B／14B配DFlash／DSpark，在七任务49种配置中比顺序投机快 **1.03–1.11倍**，所有实测输出一致。标题54个百分点是相对自回归归一化加速比的差，绝不是再快54%；8+4分支固定预算的平均接受长度反而降1.7%，同卡竞争令验证器平均慢约4.6%。未证明随机采样路径的分布不变或大batch收益；JetSpec++另有H100引擎／一至两卡实验，应分别读。价值是小batch投机关键路径的调度优化，进一步采用需验证额外分支计算是否压慢目标核。[§4、App E–G](https://arxiv.org/html/2612.06227v1#S4)

### FlashInfer扩展专用核：通信和全FP8 MLA收益须对齐精度、路由与调用条件

下面是主干合入；specialized核的精度和适用区域各不相同，不能把一个核的auto行为推广到全部API。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [flashinfer-ai/flashinfer #9736](https://github.com/flashinfer-ai/flashinfer/pull/9736)；2026-12-04T17:48:32Z；`9c0b10500399` | GB300同节点两rank、连续BF16 hidden6144、513–5461tokens、fp32_acc=true及weight_bias=1.0，把all-reduce+residual+RMSNorm融成持久核；指数窗口满足时无损打包，否则原BF16。auto创建workspace满足所有rank一致条件才选，其他调用走原stock；每rank额外136.3MB。2048tokens约72.1→34.1µs，最差数据43.5µs，均为核级。vLLM0.27自己的auto解析到mnnvl，接此specialized仍需调用方修改；小shape fallback也可能换到比trtllm慢的mnnvl。 |
| [flashinfer-ai/flashinfer #9582](https://github.com/flashinfer-ai/flashinfer/pull/9582)；2026-12-04T01:16:00Z；`82900af343c0` | Hopper SM90 batch-MLA新增FP8 Q+FP8 KV原生decode，固定8Q头、CKV512/KPE64、page64、causal、uniform q_len≤6、标量Q/KV descale与BF16输出；auto按合同选择、显式specialized越域拒绝，先eager预热再capture。H200十行捕获shape/调用权重、合成Q/KV值，对FI0.7.4加权5.81倍的基线是BF16-Q/反量化KV；对同精度类FlashMLA为1.48倍且metadata不计时。不可外推整模型收益。前版大幅值失效曾撤回；最终head2b83c65另修短KV读取旧split partial、capture重plan几何与缓冲失效，H100/CUDA13.2为53适用case通过、双设备smoke未跑；上述H200性能没有在这次最终修复后重测。 |
| [flashinfer-ai/flashinfer #9587](https://github.com/flashinfer-ai/flashinfer/pull/9587)；2026-12-04T02:21:51Z；`13d807ad435d` | SM103把paged FP8块打分、确定性Top512与token索引扩展融合。functional只specialized、越域报错；实验wrapper有auto区域路由。wrapper仅full-prefill q_len=kv_len、unit K scale、正且每行恒head权重等已验证合同；plan主机同步不可capture，warmup后run可capture。不支持chunked prefill，原始4.57倍是11行核级对特定Triton管线，非服务吞吐。 |
| [flashinfer-ai/flashinfer #10154](https://github.com/flashinfer-ai/flashinfer/pull/10154)；2026-12-04T23:56:04Z；`1f83a4dd804c` | MegaMoE将packed激活、scale和routes一次staging，兼顾EPLB与无效行mask。Rubin EP4、H5120/I2304/top6，6rows staging6.00→2.63µs，但含通信combine的routed forward114.64→110.98µs；192rows256.77→252.12µs。stage级比例不能外推整个MoE或模型。 |

**实践建议：**深入阅读调用合同、fallback与同精度基线；接框架后再核服务收益和workspace峰值。

### DiffusionGemma融合采样尾部：核级约5倍，服务仅1–11%，GPQA还存在回退

softcap、softmax、Gumbel采样和entropy多遍读取词表，融合可减少带宽；采样算法与随机数对齐也会影响完整对照。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [flashinfer-ai/flashinfer #9997](https://github.com/flashinfer-ai/flashinfer/pull/9997)；2026-12-04T19:37:35Z；`067d584e908c` | 新增softcap_sampling_from_logits，限定BF16 logits、词表262144、≤65535行、softcap在[2^-16,64]、SM90/100/103、无top-k/top-p，无fallback；Philox可用device seed图重放。CUDA13.4/PyTorch2.15、冷L2核级约4.85–5.89倍。服务另用vLLM nightly1b7ddf0ef/PyTorch2.14/CUDA13.0接此分支：单卡TP1、thinking开、Triton attention和CUDA graph，DiffusionGemma26B-A4B、2K低熵输入、输出cap2K、c=1/2/4/8且每档512请求、canvas256/≤24去噪步，H200 BF16吞吐+2–5%、B200 NVFP4 +1–11%；对相同Philox的Triton只约0–6%。GPQA改为48去噪步、H200使用FlashAttention/B200仍用Triton、最多262144上下文内不另限输出，16采样/198题；H200−0.63±0.76、B200−1.07±0.75分（标准误），B200有3样本因allocation到期记无答。B300仅核与单测，无完整服务；vLLM正式集成另行跟进。 |

**实践建议：**扩散语言模型团队考虑复现完整延迟、相同随机数控制和质量，不能用sampler微基准替代服务与能力验收。

### FlashAttention的MXFP8 PV增加可选归一化，历史快配方因尾概率丢失被放弃

PV是注意力概率乘value。改变分母或归约顺序都会改变低精度计算，速度和数值合同需要一起读。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [Dao-AILab/flash-attention #3023](https://github.com/Dao-AILab/flash-attention/pull/3023)；2026-12-04T18:16:49Z；`4b540353edb4` | BlockScales.pv_normalizer=fp32可选，默认仍rounded_p：前者除FP32指数和，后者除PV实际读到的量化P和；两者都用2^8偏置及每步更新max。更快的旧2^4/滞后max方案在8191个小权重累计20%输出时返回0，已弃用。B200各自调参、量化不计、三次交错/轮换输入图重放，stack tip上FP32模式对rounded_p的hd64约1.11/1.17倍（非因果/因果）；含后续stack策略，不是本PR独立提速。FP32分母允许额外归一化误差，不能替代要求rounded-P语义的调用，也不是模型质量结论。 |
| [Dao-AILab/flash-attention #3024](https://github.com/Dao-AILab/flash-attention/pull/3024)；2026-12-04T18:16:50Z；`6570210cdcd0` | 默认rounded-P行和由softmax warp搬到P@ones MMA，SM100/103双Q-stage可复用死TMEM列，单stage保旧路径；SM107独立和累加器改变FP32求和次序，仅数值等价。历史0d002cd1→a96922e6、B4/S8192/H32/LSE，B200/B300非因果hd64/128核吞吐+6.0–14.8%；不是重基后默认调度实测。 |
| [Dao-AILab/flash-attention #3032](https://github.com/Dao-AILab/flash-attention/pull/3032)；2026-12-04T18:16:52Z；`66ccd813ad66` | SM107原生PV把split-P-K64、统计mbarrier/early signal与SMEM预算写入FwdConfig选择表；SM100/103编译不变及B200/B300回归仅兼容证据，未给SM107此项性能。 |

**实践建议：**低精度attention团队深入阅读概率尾、因果BF16带和分母定义；复现时固定完整stack tip与量化成本。

### ATOM的P/D与Store把页所有权、状态持久化和真实传输完成连起来

Prefill/Decode（P/D，预填充/解码）分离不只传KV；共享prefix、循环状态和超时的生命周期必须一致。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [ROCm/ATOM #4114](https://github.com/ROCm/ATOM/pull/4114)；2026-12-04T08:05:03Z；`43d62ba0443d` | 接收前将可复用hit降到receive真正保留的prefix，只向D独有新页写入并按真实页数做admission reserve。MoRI全量receive需private页，可能降低prefix节省；避免RDMA覆盖其他运行请求的共享页，也避免少计页后强制抢占。 |
| [ROCm/ATOM #4146](https://github.com/ROCm/ATOM/pull/4146)；2026-12-04T01:46:33Z；`d58d429dc2a3` | early handoff后仍有claimed reader的源不能按60秒空闲超时取消；等reader释放重启超时，已启动写另受transfer deadline。gpt-oss120B1P1D/TCP/c65旧153/1319请求abort、GSM8K0.7885，修复分支零abort/0.8939；不是模型能力增加，排队claim自身仍无独立时钟。 |
| [ROCm/ATOM #4119](https://github.com/ROCm/ATOM/pull/4119)；2026-12-04T07:49:41Z；`de6a716973e2` | Mooncake仅合并P和D两侧都连续且不过MR注册块边界的whole-block run，每region一个descriptor；DCP/head cut/SWA/staged路径不变。191MB NIC loopback微基准16000→16descriptor时17.2→8.1ms，不能当跨节点链路或整请求倍数。 |
| [ROCm/ATOM #3902](https://github.com/ROCm/ATOM/pull/3902)；2026-12-04T09:15:35Z；`f09a56583fab` | Mooncake Store新增按PP/TP/prefix哈希保存per-request state镜像，KV同一次exist RPC探image；PP joint load等state leg完成，pack元数据在消费stream分配。M3.1 TP4与后续#3903组合测试4次GSM8K200无错；Kimi-K3 Store路径尚未设备测。 |

**实践建议：**混合架构prefix缓存团队深入阅读，分别验收KV命中与状态可恢复性、页计账以及超时之后源buffer何时可释放。

### ATOM权重daemon提供原地切换，纯TP长prefill和逐步栅栏各自优化

热权重和长序列并行不应忽略请求中止语义与已有cache布局。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [ROCm/ATOM #3877](https://github.com/ROCm/ATOM/pull/3877)；2026-12-04T11:09:39Z；`21fcad08a7e6` | 实验ATOM_PRELOAD=1默认关闭；同模型原地load/stop/restore并保EPLB放置，先核safetensors名字/shape/dtype。写入时现存请求以503/stream error结束，不是无缝切换。mono/drafter/post-load-hook等拒绝load；PP/SP/在线量化/RL runner仍绕缓存，KV connector与stop/load有额外限制。早期重启38.8–39.8秒对56.9–57.4秒非最终头性能复测。 |
| [ROCm/ATOM #3511](https://github.com/ROCm/ATOM/pull/3511)；2026-12-04T01:32:47Z；`5102846e6e0b` | MiniMax-M3.1 pure TP>1的可选prefill sequence parallel取代长步每层TP all-reduce，接FlyDSL MXFP4链；DP/PP/PCP必须1，并非原先要求TP1的Ulysses。不足阈值、decode等保持原路径，是否分配完整o_proj也受量化/后端合同约束。 |
| [ROCm/ATOM #4221](https://github.com/ROCm/ATOM/pull/4221)；2026-12-04T14:59:04Z；`73442a394a4b` | peer base地址提早一次加载到VGPR，避免TP8每次push前读地址隐式等前次system-scope写，8个XGMI fence push可连续发。V4.1 DSpark/FP8 KV、133K/c1 served step_begin7.84→4.60µs，是每步启动段而非2倍整步；每256次wrap保持旧clear，作者有跨wrap与跳rank阳性控制。 |

**实践建议：**考虑复现高频小通信的真实关键路径；权重切换需先验证中断响应和不支持组合，不能用原地写入解释为事务性在线更新。

### 昇腾KV搬运减少中间复制，但TTFT与内存收益并不总同步

三个PR分别改host读描述、设备页拷贝与layerwise尾save，基线和验证版本不同，不合并相加。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [vllm-project/vllm-ascend #23751](https://github.com/vllm-project/vllm-ascend/pull/23751)；2026-12-04T10:24:24Z；`27bcc7755ef7` | HiSparse packed MLA、页stride匹配时按同方向连续run合并READ，保请求边界和split/padded逐页fallback。A3同机4P+4D TP4、20层GLM5.3 W8A8C8、583680输入/32输出/c1，D TP0计划+同步读445.984→269.934ms，但TTFT118.806→119.619秒，单请求无端到端收益；不是39.5%请求提速。 |
| [vllm-project/vllm-ascend #24261](https://github.com/vllm-project/vllm-ascend/pull/24261)；2026-12-04T09:20:48Z；`b7eca18dd81b` | 合法且src/dst IDs不相交、页span不重叠时直接copy，链/环/潜在别名保snapshot。BF1626对strided target页11.27→4.83ms、临时103.8→17.1MiB，18种底层storage对照一致；微基准未给完整服务改善，不能称所有copy零临时。 |
| [vllm-project/vllm-ascend #23986](https://github.com/vllm-project/vllm-ascend/pull/23986)；2026-12-04T15:28:27Z；`f816cc746c8d` | eligible eager MemCache layerwise最后本地save与attention重叠、row-sharded index metadata一次pinned非阻塞上传，store mask在drain后/发布barrier前预算且失败仍参加barrier。早期Qwen128K/c16/MTP5 TTFT−2.27%；GLM另组只切metadata有<1%或−2.76–3.34%。合并后的254项CPU测试不等于这些早版性能已在最终头重测。 |

**实践建议：**KV offload团队考虑复现分段耗时和完整TTFT；区分直接payload、元数据和publication barrier的等待。

### 昇腾扩展可恢复MoE与共享buffer，投机缓存对齐修复仍有负结果

缓存容量、草稿页与专家冗余是不同资源，必须按运行时配置验收。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [vllm-project/vllm-ascend #24393](https://github.com/vllm-project/vllm-ascend/pull/24393)；2026-12-04T13:10:39Z；`461941e7229f` | MegaMoe scale-down支持失效rank mask、冗余专家重分布、重试清通信buffer、同步后重放，W8A8 scale随权重原地重载。要求cann_ops_transformer支持rank mask、EPLB冗余专家以及所有可达batch的受支持通信方法；不是无冗余任意掉卡都恢复。 |
| [vllm-project/vllm-ascend #24124](https://github.com/vllm-project/vllm-ascend/pull/24124)；2026-12-04T09:25:01Z；`b1be8f23139c` | Qwen3.8-Flash-Next producer layerwise Mooncake Store共享buffer，planner按模型cache policy的supported_backends核验；需use_layerwise及共享数低于可复用层。复用已有块键/同步，未增加sparse Decode offload，主要CPU验证。 |
| [vllm-project/vllm-ascend #22089](https://github.com/vllm-project/vllm-ascend/pull/22089)；2026-12-04T07:17:04Z；`60b928fca481` | GLM5.3 packed MLA/KDA目标页由专用planner对齐，DFlash2 dense草稿独立分配，避免KDA1120B被generic padding到1MiB。P/D benchmark还需#22172，不能归因本PR单独收益；本修订CPU27项，之前16卡实验另含draft变化。 |
| [vllm-project/vllm-ascend #24560](https://github.com/vllm-project/vllm-ascend/pull/24560)；2026-12-04T02:39:10Z；`144699d66bdb` | EngineCore解出的hash_block_size/cache_hit_alignment_tokens同步到worker，避免MTP/GDN与scheduler边界不同。A3 TP2 Qwen3.5 BF16/MTP3、PMU128的早期3d2983d546实测接受率改善，但128K/1K整轮97.08→98.98秒（+1.96%）/吞吐−1.91%；性能未注明最终head78d66ad重测。原/新用不同卡对，20题GPQA且无prefix hit只是smoke，不能证明命中质量或稳定性能。 |

**实践建议：**优先核缓存布局和恢复前提，再评估显存、接受率与整轮速度；保留大输入退步，不能只报接受率提高。

### NIM公开延迟门槛下的调参流程：两倍收益相对默认配方，不能当引擎上限

**NVIDIA，12月4日，博客对应NIM2.1.6。** 搜索KV精度、token预算、图capture、核与投机组合；同检查点/TP/硬件/上下文，用NIM满足平均ITL≤20ms、TTFT≤10s的最高并发点，再在同并发测默认基线，错误率>1%剔除。AIPerf负载约64K入/400出或8K入/1K出，58个模型—GPU组合几何均值1.39倍，部分仅约3%。Gemma4-26B H200/TP1/BF16/c8约2倍，对照vLLM258token/s/GPU。**这不是同硬件最佳调优引擎对照**，未给所有逐profile完整recipe/质量分数；“精度固定”与候选含KV/激活格式的范围应逐项辨明。**建议深入阅读并考虑复现**同请求轨迹下的延迟—吞吐前沿及尾时延，平均门槛不是P99服务保证。[官方方法及条件](https://developer.nvidia.com/blog/how-nvidia-nim-tuning-delivers-2x-throughput-for-open-models/)。

<a id="topic-5"></a>
## 开源工程

### TorchTitan：采样支持集回放与 score centering 连成一条训推一致性路径

**项目/日期/版本：**PyTorch TorchTitan，12月4日 UTC 合入 `#6406 @ 15c169cfa951d194cd49eccbdecdf915d4b9785b`；配套 `#6507 @ 5c2c70fc`、`#6385 @ 4dd4b3a7`、`#6380 @ db5b283e`，均为默认分支变化。本轮增量不是重新发布 score centering 论文，而是接通受 top-k/top-p 截断的真实采样分布、降低训练端代价并接入 Verifiers。

**具体变化：**生成端保留每个采样位置实际留下的词元集合，训练端在同一个集合上重归一化，不把全词表概率与被截断后的采样概率直接相除。否则即便模型完全相同，保留概率质量为0.8时，重要性比率也会错误地落在0.8附近。保留集合复用已有 `[token,k]` 的ID/logprob传输，`-inf`作填充；batch builder检查采样词元恰好出现一次、有效概率质量在1e-3内为1，拒绝静默漏词元。为限制传输上限，top-p必须同时指定小于词表大小的top-k。训练的熵指标随之变成该支持集内的熵，语言模型头反向仍是稠密矩阵乘法。

**证据与代价：**作者在4张GB300、Qwen3-0.6B、训练TP2+生成TP2、固定seed、lockstep、10步alphabet-sort上报告：普通vLLM路径平均比率约0.9996–1.001，但仍有logprob差；专门batch-invariant路径才在vLLM/SGLang两端达到逐位相同。SGLang为精确捕获支持集改走PyTorch采样；batch256的全词表排序约3.5ms，对照FlashInfer约0.9ms，不能只报告一致性收益。每生成词元传输增加 `8×top_k` 字节。Verifiers 0.4.1、renderers 0.2.0的4卡/4步DAPO-Math实验接通了trace载体，尚不是长程收敛或大模型收益证明。

`#6385`复用标签的logprob和k+1个被选logit计算top-k概率，张量并行（TP）下用一次all-reduce取代原来的三次，避免再保留一份FP32全词表softmax。单GB300、4096词元loss chunk、151936词表、k32、无TP的编译loss区域，score centering从3.6降到2.7ms、峰值3.48降到2.32GiB；无centering基线仍为2.1ms/1.16GiB。这是loss微基准，且采用预热后4次中的次快值，不能当整步训练加速。`#6507`给DPPO接centering时把尾部权重按p=0近似，只有没有尾部词元越过divergence阈值时才精确；与支持集回放组合时无需建模集合外尾部。

12月5日00:21 UTC的`#6560 @ ac675444`进一步把recipe可设的SamplingConfig与控制器填充的RequestSampling分开，stop IDs、seed、top-k返回量成为请求必填字段。自定义recipe过去设置seed可被控制器静默覆写，现在会在错误类型构造时直接报错；生成函数不再接受None回退。无新增数值/性能收益，外部调用需迁移。

**建议深入阅读并考虑复现**支持集完整性、并列top-k规则、传输和稠密反向的成本；若目标只是提高训练效率，应把新增采样开销与loss节省同时计入。来源：[支持集回放](https://github.com/pytorch/torchtitan/pull/6406) · [选中logit重用](https://github.com/pytorch/torchtitan/pull/6385) · [DPPO边界](https://github.com/pytorch/torchtitan/pull/6507) · [Verifiers接入](https://github.com/pytorch/torchtitan/pull/6380) · [请求采样契约](https://github.com/pytorch/torchtitan/pull/6560)。

### slime：重试后教师 logprob 错配、指标改梯度、更新中断和共卡恢复得到明确修复

**项目/日期：**THUDM/slime，12月4日 UTC，以下五项均已合入默认分支；未据此宣称已有新正式发行。

| 增量及固定版本 | 机制、证据与采用边界 |
|---|---|
| `#2593 @ 238f6a2f` 教师请求错配 | Megatron教师的DP工作进程重试后，本地队列清空而SampleManager仍保存旧FIFO，后续200响应可能持续返回另一请求的logprob。改为batch ID索引，并给每次worker启动独立attempt；失联批返回500，旧attempt迟到调用被忽略，不自动重投可能导致OOM的输入。作者单GPU Qwen2.5-0.5B、每轮12请求、3次SIGKILL故障实验中，旧版每轮6–7个成功响应错配、2个悬挂；补丁后成功响应0错配、2个明确失败、inflight归零。不是任意Ray故障的完整恢复证明。 |
| `#2591 @ 7df01ea0` mismatch指标不再暗改策略梯度 | 内置vanilla TIS和IcePop只在`use_tis`开启时重加权；只开`get-mismatch-metrics`继续计算同一组指标而保留loss/梯度。该错误还影响允许指标、禁止TIS的`use-rollout-logprobs`组合。CPU回归覆盖非单位且发生裁剪的权重，避免用全1输入掩盖问题。自定义TIS函数仍须自行遵守接口。 |
| `#2592 @ 1b7af295` 磁盘权重更新脱离HTTP连接生命周期 | 更新以被持有的后台任务运行，等待空闲、加载、写回状态后再释放更新租约；调用者断连不再让推理恢复到尚未加载完成的权重中间态。读取/更新请求共享future，失败会明确返回；不等于跨进程事务或外部文件原子发布。 |
| `#2590 @ 83611437` 共卡引擎actor死亡后可回收 | 对已死Ray actor视为退出并清空槽位，后台健康检查不再因一次retire异常永久停止；活actor关停超时仍阻止GPU交还训练，避免两者重叠使用。仅杀HTTP子进程而Ray父actor存活不是此触发条件。 |
| `#2589 @ d3be5dc1` 教师启动恢复注册接口 | 补上`SampleManager.register_training_actors`，返回已配置的权重起始版本；解决保留serving重启改造后独立教师启动即AttributeError。新增真实调用链CPU测试，不能把它解读为教师也获得了完整serving-owner恢复机制。 |

**实践意义：**前两项可改变RL（强化学习）训练的真实梯度或污染教师信号，优先核对自己的pin；后几项关注更新和共卡交接的完成边界。**建议按触发条件考虑采用并做故障回归**，不只观察HTTP200。来源：[请求台账](https://github.com/THUDM/slime/pull/2593) · [指标/梯度](https://github.com/THUDM/slime/pull/2591) · [断连保护](https://github.com/THUDM/slime/pull/2592) · [actor回收](https://github.com/THUDM/slime/pull/2590) · [启动接口](https://github.com/THUDM/slime/pull/2589)。

### verl：融合语言模型头补齐真实模型的 bias、缩放与 softcap，避免强负 logit 下溢

**版本/日期：**12月4日 UTC，`#9009 @ a36088ec1cc5d5d7c5752876ce67df1a54da1adb`已合入。融合linear-cross-entropy原先绕开完整logits，但模型头并不总是简单的hidden×weight。此次把bias、投影后乘法缩放、tanh softcap及其精确链式梯度统一接入FSDP、VeOmni、Megatron；共享实现实际位于`verl/workers/engine/fused_lm_head.py`，TileLang/Triton CUDA与Ascend实现同步增加对应路径。Triton CUDA在线softmax的全局最大值从0改为负无穷，处理整行强负logit。

**证据与限制：**RTX PRO 6000 Blackwell的核/规格测试59通过、6跳过；两卡FSDP2验证bias+scale+softcap、混合精度、梯度累积与优化器更新3通过。两个依赖Megatron的TP测试因本地TE二进制接口不匹配被排除；NPU代码已更新不等于本轮设备验证通过。Liger遇bias/softcap明确拒绝；LoRA包裹的lm_head、某些额外bias/特殊输出头和tensor缩放仍拒绝，避免默默漏掉模型语义。没有可引用的端到端性能提升。

**建议考虑采用**于带softcap/输出缩放模型的融合loss路径，并先核对拒绝列表与目标设备。来源：[PR与实现/测试](https://github.com/verl-project/verl/pull/9009)。

### verl：mRoPE 序列轴、流式加载参数和已完成轨迹恢复一起补强

**版本/日期：**12月4日 UTC，`#8583 @ c32d2e927982eca01b98de06f6b892ceb2ba0644`、`#9036 @ b3be63074d09f54bdd7921e7a1b2cf6832caeab8`已合入。多模态旋转位置编码（mRoPE）的每样本位置张量是多轴数据，TransferQueue通用拼接后不能只改`_ragged_idx`元数据；补丁按序列轴`jagged_dim=2`重打包，并在动态batch恢复/输出拼接保留原ragged轴。VeOmni的公开配置仍叫`ep_sharded_stream_load`，传给所pin VeOmni的关键字改为其实际接受的`extra_parallel_stream_load`，修复此前被静默忽略的开关。

`#9036`的现代`verl-core`依赖固定TensorDict0.14.3，旧requirements/setup入口扩大至≤0.14.3，并非所有安装入口都强制同一精确版本。选择0.14.3是为保留3D jagged张量经consolidate/pickle后的轴信息，同时不引入0.15的更高PyTorch要求。持续采样恢复时按ready字段集合先查存在性、批量读取已完成轨迹，再映射session ID，取代逐轨迹读取；防止不同字段集合被批读时丢字段。作者提供协议/布局113项、Ray dispatch3项、在途重发13项CPU测试；mRoPE修订有5项测试，未重跑完整分布式训练，无恢复时延实测。

**建议考虑采用**于多模态动态batch、VeOmni流式加载或持续session恢复；先锁定实际安装入口的依赖。来源：[mRoPE与加载](https://github.com/verl-project/verl/pull/8583) · [TensorDict与恢复](https://github.com/verl-project/verl/pull/9036)。

### verl 接入 RL-Kernel 的零错配指南：Hopper LoRA 配方已合入，性能与收敛仍须独立判断

**版本/日期：**12月4日 UTC，`#9033 @ 60b4816db71ea890d50886d07c77895456a3421a`。新增文档/启动脚本通过既有扩展点接RL-Kernel，**没有新增verl或vLLM核心执行实现**。支持DeepSeek-V4/V4.1-Flash的LoRA GRPO配方，训练与rollout使用RL-Kernel覆盖稀疏attention、FP4专家、mHC以及V4.1的Engram/跨层KV；调度、缓存和采样继续由vLLM负责。

作者报告完整43/40层模型、各8张H200、DAPO-Math-17k奖励、100步每步logprob错配词元均为0；V4对照的Megatron actor配方平均约61.6万错配词元/步。这不自动证明最终能力、训练吞吐或成本优于对照。实验pin到verl `8c047f4d`、RL-Kernel `81e73146`，V4用`ISEEKYAN/vllm@1a6542cd`，V4.1用主仓`3f86db3b`；并非直接安装当前默认发行即可复现，CI仅检查示例命名/语法，8卡实测来自提交者集群。**建议深入阅读并考虑复现**统一核带来的数值一致性，分别计训练、采样和权重同步成本。来源：[已合入指南及固定组合](https://github.com/verl-project/verl/pull/9033)。

### TRL：异步权重同步覆盖冷启动的全部持久张量，异步工具调用跨 completion 并发

**日期/版本：**12月4日 UTC，`#8709 @ a7dd73c3`、`#8787 @ 4eb7f7ea`、`#8768 @ 041c3eab`、`#8782 @ f2e52326`均已合入。

vLLM0.35 direct reload要求每次更新重发冷启动加载的全部权重。AsyncGRPO/AsyncDistillation先补冻结参数，再补持久buffer（Qwen4 PLE表、Gemma4层标量等）；manifest与流遍历同一生成器，逐模块筛掉non-persistent buffer，避免调用FSDP1的state_dict触发all-gather。冻结视觉塔仍不训练，但现在会参与传输，通信成本可能增加。作者B300 tiny-Qwen4-MoE跑3次同步，并报告完整35B模型恢复权重后logprob逐位一致；这并未给AsyncGRPO增加图像训练支持，文档的文本数据限制仍在。

普通GRPO此前逐completion等待其异步工具，一组8个各耗1秒的调用被串行化；此次把所有completion的async任务一起gather，再按索引放回，同步工具依旧串行。作者H100/Qwen3-0.6B、8completion、每工具人工等待1秒、8步脚本取去掉首步后的中位数，步时9.7→2.7秒、峰值9.5GiB不变；这是工具等待密集的特定负载，不能泛化为模型训练3.6倍加速。

Qwen4 tree packing另将ngram、PLE短卷积和indexer沿每条样本自己的树路径执行，接通`qwen4_moe_text`；要求Transformers≥5.26.0，有tiny固定模型的parity用例，未提供本模型新吞吐表。**建议按权重同步和Agent工具负载考虑采用**，不要用冻结参数数量估算实际传输量。来源：[冻结参数](https://github.com/huggingface/trl/pull/8709) · [持久buffer](https://github.com/huggingface/trl/pull/8787) · [工具并发](https://github.com/huggingface/trl/pull/8768) · [Qwen4树打包](https://github.com/huggingface/trl/pull/8782)。

### Megatron：融合权重梯度不再依赖 dummy grad；收益需区分 Megatron 与 TE 两份补丁

**版本/日期：**12月4日 UTC，`#4680 @ dba2cd5039bc16c1f458f5c5e9bc6dfc370f2375`合入。融合wgrad实际已经写入`main_grad`，autograd返回None时DDP/FSDP仍触发真实梯度就绪处理，省掉绑定embedding/output层的零dummy及额外相加。要求PyTorch≥2.6；FSDPv1在2.6–2.7用AccumulateGrad node hook，2.8+用标准post-accumulate hook，延迟wgrad沿原完成回调。

作者11月30日同基线三臂GB200实验把A=旧Megatron+TE main、B=只加Megatron、C=再加TE#3759分开。GPT8B DDP在4节点×4GPU、TP4/DP4、跨节点梯度归约与参数gather重叠下，B吞吐仅+0.05%，C为+0.70%；DSV3 16专家proxy、TP1/PP4/EP4、dense DP组在节点内，BF16通信步时14.269→13.835→13.442秒，B/A -3.04%、C/A -5.80%。小GPT FSDPv1在4卡上B反慢0.67%，C反慢0.44%；不是每模型都有明显收益。GPT8B平均rank峰值已分配显存27.4322→27.1822→27.0804GiB；DSV3的B平均峰值反而略增，不能概括为全面省显存。

**状态更正：**PR正文尚保留TE#3759将合入的未来式，但本轮硬件线按GitHub API确认TE侧已于12月2日合入`eae39404`；TE3.0正式发行尚未核到。C使用的是测试merge `b1015f43`，不等于当前TE默认分支的整套组合。**建议考虑复现**目标拓扑的真实梯度就绪和通信重叠，独立计B与C。来源：[Megatron机制与三臂表](https://github.com/NVIDIA/Megatron-LM/pull/4680) · [TE侧变更](https://github.com/NVIDIA/TransformerEngine/pull/3759)。

### Megatron MFSDP v2：首次梯度覆盖旧缓冲，融合专家在实际模块边界 unshard

**版本/日期：**12月4日 UTC，`#10021 @ 5d3fa344`、`#9533 @ 50e518e2`。`main_grad`过期的条件统一为缺少sharded `.grad`视图，或finalize装入了不同优化器布局。ZeRO-1/混合FSDP中`zero_grad(False)`可能只清优化器拥有的部分，旧余值不能进新一步的和；首次贡献直接覆盖、后续microbatch才相加，缩放先用足够宽精度再收窄，省掉一次整缓冲清零。作者两张RTX A6000、每rank51项通过，3项MXFP8跳过，不覆盖全部低精度路径。

EP（专家并行）重叠调度调用融合`TEGroupedMLP`而不经过原FC线性模块，原线性pre-hook无法拉齐权重；新hook落在被调度的独立expert边界，只在没有嵌套FSDP单元时停止下探，保留reshard与梯度完成注册。CPU/import检查和先前测试不等于当前合入头的Blackwell融合训练已重跑；PR明确留有该项。12月3日已收录的`#7582`负责最后一次backward后的完成，不把此次unshard修复当成再次交付同一功能。**建议优先核正确性**于上述配置。来源：[过期缓冲](https://github.com/NVIDIA/Megatron-LM/pull/10021) · [专家边界](https://github.com/NVIDIA/Megatron-LM/pull/9533)。

### Megatron：packed DSv4 确定性与 fused MoE 路由概率梯度各有支持边界

**版本/日期：**12月4日 UTC，`#8194 @ a8eb6467`、`#7769 @ d6911a48`已合入。前者把确定性参数传入packed THD/static-CP的indexer top-k和attention反向，统一训练/无梯度前向的compressed-first顺序、padding和真实token归一化，移除对packed确定性的一刀切拒绝；不支持的backend/runtime仍报错。当前头主要有18项CPU wrapper/布局和6项数值/dispatch探针，外部核和collective被stub，不能据此宣布CUDA/NCCL、CP1/2/4或整模型确定性通过。

后者针对TE operation-fuser内跨CTA原子累加的路由概率梯度，将概率乘法搬到FC2输出，融合核接单位概率，概率梯度成为普通PyTorch归约；确定性模式拒绝NCCL-EP zero-copy和MXFP8 combine-backward。额外保留FC2输出并短暂分配FP32同形乘积，未测性能。在GB300、TE2.17、8个不均匀专家、H2048/FFN4096、MXFP8/SwiGLU的手动fused核实验中，12次回放概率梯度由多值变逐位一致；这不是全部环境结论。较新TE含#3407的构建可能对GLU在内部仍直接报错，此时须关闭operation-fuser；只设PyTorch全局确定性开关也不会启用Megatron这条重写。**建议深入阅读并针对所用TE版本验证**，不能只看配置名。来源：[packed路径](https://github.com/NVIDIA/Megatron-LM/pull/8194) · [概率梯度重写](https://github.com/NVIDIA/Megatron-LM/pull/7769)。

### Megatron 原生 config-only 预训练入口：复用训练循环，并公开尚未覆盖的配方

**版本/日期：**12月4日 UTC，`#9625 @ 9a82f19e4affa5fb8a77172477f64467e28284e7`。`scripts/run_recipe.py`直接加载原生配置工厂，支持受检查的dotted override和dry-run；`training.api.pretrain`复用现有训练循环，不再fabricate CLI args或依赖单独Megatron-Bridge包。GPT/Hybrid共用LLM forward step，VLM step也已抽取，但当前GPT dataset provider尚未接通完整VLM数据流水线。

作者在11月24日pin `21eca0e6`对Bridge `eea53e43`、同Core/NeMo26.10.rc5、Llama3 8B随机初始化、真实RedPajama2、4H100 TP2/DP2、BF16、seq2048、MBS1/GBS32、50步，loss/梯度范数/学习率日志完全一致。这是指定旧基线的短程入口对照，不证明当前合入头长期收敛或模型/优化器张量逐位一致。可直接运行的正式配方是Llama3 8B；本地Qwen/Nemotron候选与VLM端到端不自动获得相同验证。兼容性变化是`get_args()`允许None，调用者需用拥有该配置的对象；原生MoE upcycling和依赖checkpoint args的旧工具仍有限制。**建议考虑复现**配置驱动的训练部署，但先检查遗留全局args依赖。来源：[入口、配方与边界](https://github.com/NVIDIA/Megatron-LM/pull/9625)。

### Megatron：embedding 行约束、索引构造和布局缓存，分别修正确性与 CPU 成本

**日期：**12月4日 UTC，三类变化独立计，不相加性能收益。

| 变化与版本 | 证据和实践意义 |
|---|---|
| embedding约束recipe `#9750 @ a8eb36b1` | 既有`embedding-min-norm`规则抽成可复用行约束：成功优化器更新后，非零且范数小于τ的行提升到2τ，零行保持。完整行平方和按DP归约，TP/GTP副本只计一次日志；绑权embedding两端设置不一致提前拒绝，并对齐各rank归约顺序/owner。并非新nGPT实现；MFSDP仍拒绝该floor。重点是多副本统计、绑权一致性和分片归约安全。 |
| indexed dataset指针 `#9201 @ c6c470ff` | 将逐序列Python整数append变为预分配int64+cumsum，长度转int32一次后直接序列化，保留累计越32位的正确性。Xeon8352Y、Python3.12.16/NumPy2.5.4、500万长度、7次中位数，函数3.005→0.251秒、进程RSS465156→346580KiB，输出字节一致；12倍只针对CPU索引函数，不是训练加载12倍。 |
| MFSDP布局rank-range缓存 `#10014 @ fe25de4b` | 不反复扫描不变CPU DeviceMesh，缓存归每个GlobalLayout拥有并随其释放，避免全局方法缓存延长mesh生命。4rank Gloo布局/lifetime测试通过。另一个runtime-cache实验72卡proxy的22.36→16.25秒不是当前实现完整训练实测，本条不采作性能承诺。 |

**建议按实际瓶颈考虑采用**，embedding约束更应按算法配置核对。来源：[行约束](https://github.com/NVIDIA/Megatron-LM/pull/9750) · [索引构造](https://github.com/NVIDIA/Megatron-LM/pull/9201) · [布局缓存](https://github.com/NVIDIA/Megatron-LM/pull/10014)。

### Megatron ModelOpt 导出接上 KV 量化尺度，而非只导权重精度

**版本/日期：**12月4日 UTC，`#10084 @ 891fda89f687b8f4bf4dec013c1647f42e4c8c91`。`save_hf_pretrained_modelopt`此前直接拒绝启用的K/V BMM量化器；本次移植独立Bridge已有的导出路径，把`k_scale/v_scale`和`kv_cache_scheme`同权重保存。K/V scale须跨TP一致，Q取TP最大值；检查scale有限且正、拒绝部分KV量化、缺失QKV映射、旋转/预量化缩放/自定义backend等未覆盖形式。支持对称静态FP8，或带动态E4M3块scale的NVFP4，不代表任意KV格式。

作者2张RTX6000 Ada、ModelOpt0.49.0rc0、Transformers5.23，TP1/TP2单元137/138项通过；玩具Llama与Qwen3.5-VL-MoE的TP/PP/ETP多组合导出，和独立Bridge pin的config/safetensors字节相同。只证明这些导出布局，不证明各推理后端质量；GPT-OSS OpenAI-MXFP4导出不在此移植。**建议考虑采用**于量化训推工件流转，检查运行时实际读取的scale名称。来源：[导出实现与工件对照](https://github.com/NVIDIA/Megatron-LM/pull/10084)。

### TorchTitan NVFP4：冻结权重时只保存和计算实际需要的梯度

**版本/日期：**12月4日 UTC，`#6319 @ 668623c79d9fb0e34a6e4c4e7dd9770458204c3d`。按`ctx.needs_input_grad`决定保留权重holder、量化输入列及input/weight梯度GEMM；只有bias求导时仍量化输出梯度，维持随机舍入消耗的CUDA随机数序列，bias梯度用未量化值归约。作者B200上冻结3072×5120权重、16384行输入，单层saved tensors从53.4降到8.4MiB；全部梯度打开仍为53.4MiB。12次SGD更新逐位对照覆盖四种梯度组合，包含checkpoint与FSDP reshard测试；**没有完整模型峰值或吞吐结果**。建议考虑复现于LoRA/部分冻结微调，并检查随机数状态，而非只比较前向。来源：[PR](https://github.com/pytorch/torchtitan/pull/6319)。

### SGLang 1.0 正式公告：先看升级契约，主干的新 PR 另算

**项目/日期/固定发行：**SGLang `v1.0.0`，发布记录为12月4日22:25:32 UTC（上海12月5日06:25）；annotated tag `c7703591`指向`168f85b3a1d85935da845cef2dd7fdd777329db1`，tagger日期为12月1日，不能把本轮所有12月4日main改动统称为1.0能力。

正式公告把0.5积累的机制纳入1.x升级规则：已废弃CLI/env移除，显式无法满足的设置倾向启动失败/4xx；敏感管理接口独立要求`--admin-api-key`，普通API key不再放行权重更新/LoRA/profiling等。旧gateway改用`sgl-router`0.1.0，但其部分旧gateway功能仍缺，Docker镜像内的过时flag检查与PyPI独立0.1.0包也不同。FA3/FlashMLA分轮子交付、flash-attn-4不再默认装，NVIDIA PyPI要求CUDA13驱动和本机toolkit≥13.0；应按平台选择镜像而非直接重用旧依赖。

Rust frontend和统一内存池仍标**experimental**，Rust默认关闭；正式版没有等同于所有接口稳定，书面兼容性政策及废弃保留时长仍待补全。发布页列出多项硬件/吞吐数字，但负载各异，本条不归并为统一加速指标。**建议部署方优先深读迁移段并做原命令/管理API回归**，研究方再按具体已核PR选机制。来源：[v1.0.0完整公告](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) · [固定发行基线](https://github.com/sgl-project/sglang/tree/168f85b3a1d85935da845cef2dd7fdd777329db1)。

### SGLang 外部 KV 排队：排序阶段只查一次，admission 仍重新核实

**版本/日期：**12月4日 UTC，`#51502 @ a75edb3f140162849602fef387507b17949d0264`已合入main。同步external linker的`match_prefix`会远程探测并在attention组all-reduce；shortest-prefill-first每轮重排几百个排队请求，把GPU留在等待RPC/collective。新`external_hit_end`只缓存排序用的可恢复边界，后续轮次本地match加此前外部命中长度，退让时清除；实际入场仍新查，保持加载决策新鲜度。prefetch linker、PD decode和普通本地缓存不走该缓存。

作者DeepSeek-V4.1-Flash、GB300两卡实例、DP-attention2+EP2、DSpark、RDMA Mooncake、长上下文多轮固定并发：C256每GPU输出token/min约6.53万→16.84万，C512约3.48万→15.18万，命中率均0.97；旧/新重复次数不同且C512候选跨11.7–17.6万，C128改善约1.04倍在噪声内。收益是消除队列管理瓶颈，不是attention核普遍2.6–4.4倍。质量GSM8K仅200例且属于上一修订，不能当现合入头能力证明。**建议深入阅读并考虑复现**于远端KV+长排队，分别量调度CPU、RPC、admission和GPU空闲。来源：[PR](https://github.com/sgl-project/sglang/pull/51502)。

### SGLang Mooncake：layer-wise KV 的 PP 一致性与页面所有权分片分别落地

**版本/日期：**12月4日 UTC，`#53143 @ 66c52a19`、`#46943 @ f72f263f`已合入main。前者让PP0每接收轮次批量探测所有stage需要的键，再向后发布同一可恢复边界；其他stage不独自探测。首个覆盖存储边界的forward环传加载结果，一处失败全stage abort；offload ACK由PP共识后才释放节点，pause/flush也等在途offload完成。

**边界很具体：**PP linker仅PD prefill、Mooncake、无DP attention；prefetch模式和运行时attach/detach仍PP1。某些chunk可以跑在结果之前，但涉及overlap/staging/动态chunk/Mamba/dLLM/session时每chunk仍可能付一轮环等待。作者B300、61层DSA**dummy权重**、prefill PP2×TP2/decode TP4、约96%命中，两次短15K请求10.45/10.46req/s，对照无linker3.52；长105K为2.25/2.27对0.15。不是同模型真实权重质量证据；10%读失败注入验证108次失败均全stage退出而无hang。

KVShard项则按本地host行读写自己拥有的页，存储键包含attention head shard及页格式，预取/host插入携带chain rotation，保留原DCP写者选择；Mooncake路径拒绝`tp_lcm_size`拆头组合。已打开回归patch，作者未在正文给出可审计吞吐表，本轮不添加性能数字。**建议按拓扑考虑复现**，重点验证命中部分、owner迁移、flush/restart及读失败，而非只验热缓存。来源：[PP linker](https://github.com/sgl-project/sglang/pull/53143) · [KVShard Mooncake](https://github.com/sgl-project/sglang/pull/46943)。

### SGLang 多模态因果缓存键：追加图片保留此前前缀，未验证路径仍隔离

**版本/日期：**12月4日 UTC，`#54385 @ 537c99dbfba8d24a9b341a74d64a27ca797f858b`已合入main。过去用请求全部图片身份hash分区，第二轮新增B导致连A之前的KV也不可见。新方案保留独立cache_salt，在每张图首token位置绑定完整32字节身份；改A只从A处停止复用，追加B可保留A之前内容。页面对齐仍只重用完整页。

启用范围是已验证native Qwen2.5-VL、Kimi K3、Pixtral架构契约；媒体位置未知、未验证backend、PD拆分等保守回到请求级隔离，原生Qwen2.5-VL视频也从首span拦后缀。H200/Qwen2.5-VL-3B仅两种追加图片颜色做warm/cold一致性及命中检查，**不是Kimi/Pixtral完整权重验证**。旧贡献者14请求的5.7%→86.4%命中率属于原实现，不是当前修订；无本头AgentX吞吐/首词元时延结果。**建议深入阅读并考虑复现**多轮图片缓存与媒体替换边界。来源：[PR](https://github.com/sgl-project/sglang/pull/54385)。

### SGLang 量化 MoE LoRA 九段合入：格式、runner 和流顺序要一起核对

**版本/日期：**12月4日 UTC，九段`#51917/18/19/20/21/22/23/24/51994`全部合入；最终`#51994 @ 818dd69b04abb3de7b8f26849cf230290638d032`。旧总览`#48319`为closed/unmerged，不能当实际合入提交。`--lora-backend triton_v2`路径把row placement、量化格式和base GEMM provider解耦，增加SM90/100 row-scaled FP8、SM100 MXFP8/MXFP4/NVFP4 grouped GEMM及routed量化/激活/LoRA epilogue；Hopper的routed MXFP8可经Marlin W8A16/BF16激活，dense层仍独立backend。

runner启动按checkpoint量化和adapter目标选择，逐层再检查格式/厂商；lora_triton拒绝不支持的FP4/某些per-tensor FP8组合，static NVFP4 scale必须有限且正，ModelOpt W4A16走不兼容provider会报错。持有派生base权重的provider拒绝在线base-weight update；这对RL热同步是实质采用条件。Blackwell（计算能力major≥10）把Marlin down GEMM先排，再发side-stream LoRA，给其共享内存先占位机会；Hopper保留LoRA先行。

作者先前量化父树的单层64token decode，B300无expert adapter491.5→424.3μs，GB300有adapter491.9→420.1μs；部分调优在rank8/256token仍退化1.78%，Hopper先GEMM实验有混合负结果。各段多项GPU验证来自先前combined tree/重base前，当前九段revision并未逐一重跑，CPU测试在主仓精简时也删除一部分；不据此宣布当前整模型加速。**建议深入阅读并考虑复现**目标格式/LoRA rank/batch及CUDA graph回放，特别是线上权重更新限制。来源：[FP8核](https://github.com/sgl-project/sglang/pull/51917) · [量化/激活](https://github.com/sgl-project/sglang/pull/51918) · [块量化核](https://github.com/sgl-project/sglang/pull/51919) · [provider](https://github.com/sgl-project/sglang/pull/51920) · [格式变体](https://github.com/sgl-project/sglang/pull/51921) · [加载接线](https://github.com/sgl-project/sglang/pull/51922) · [自动选择](https://github.com/sgl-project/sglang/pull/51923) · [调优含退化](https://github.com/sgl-project/sglang/pull/51924) · [流顺序](https://github.com/sgl-project/sglang/pull/51994)。

### SGLang ShardQ：稀疏 prefill 从分头改分行，避免重复读同一组选中 KV

**版本/日期：**12月4日 UTC，`#53167 @ 246c3360bc1ccc391cb03f17805444ba2e96de3d`已合入main。DSA full-KV prims_ts prefill原先各DCP/attention-TP rank用不同head对全部行读top-k KV。2048以上活跃行时交换Q，让每rank持有自己行段的全部head，attention后再交换回分头；对称内存push合并all-to-all和转布局。DCP无对称内存可fallback NCCL，普通TP仅push可用时启用，因NCCL交换成本会吃掉收益；verify、图捕获、prefill CP等不走此分支。

若indexer按KV代价得到的行界对attention也在10%内均衡，可共享边界并去掉top-k all-gatherv；冷/短前缀可能不均衡，必须退回均匀行切分与indexer独立gather。子TP/DCP组不一致曾导致TP8/DCP4 hang，已用共享组检查限制。作者VR（代码标SM107）、8rank/2节点、每rank12head、topk2048、L2逐次flush的每层测量，候选/基线耗时比在2048无前缀0.86、16384行+112K前缀0.36；512行反约1.9倍更慢而被阈值排除。旧基线端到端serving改善仅约1–5%范围，当前头未重跑完整serving/精度；BF16核max abs diff≤1.2e-3。**建议深入阅读并考虑复现**内存重复读取和通信抵消，不把核级0.36直接换算为整服务2.8倍。来源：[PR与支持条件](https://github.com/sgl-project/sglang/pull/53167)。

### SGLang DeepSeek-V4.1 overlap：已合入，但历史吞吐/显存数据仍有来源边界

**版本/日期：**12月4日 UTC，`#51636 @ 29e531403c3b8d1178eedc7f0367b09cb91f8453`。将受支持decode/verify的Engram value和indexer Q投影放side stream，消费前join；DSpark复用目标的融合norm/RoPE/输出边界。row-bucket图按大到小捕获并复用兼容输出，文件映射Engram checkpoint按chunk复制后丢已复制页。`SGLANG_OPT_USE_MULTI_STREAM_OVERLAP=0`仍可退回逐层路径，不适用模式/attention DP/CP保留fallback。

作者`0097cb85c2`对`ae39f65932`、4B200、8K输入/1K输出的C1/C128输出吞吐+2.93%/+3.14%；交替graph bucket第一输出40/40、第二输出37/40对eager相同，后3处差异尚无同输入parent对照。最后头有H200 indexer、RTX5090 decoder-tail和两卡MI35x变更路径测试，但4/8卡AMD完整模型nightly无本头结果。更早C16总token/GPU约+3%、host峰值约359→245GiB的研究数据涉及旧base与尚未公开完整复现包，source-digest到提交映射未齐，原评价仍`needs_recheck/promote:false`；本日报不把它们当新头的已验收性能。**继续观察并考虑有条件复现**；合入状态与性能证据强度分开。来源：[PR及分版本证据](https://github.com/sgl-project/sglang/pull/51636)。

### SGLang：同步 GC、混合缓存刷新、E8M0 迁移和稀疏 DP graph 安全

**日期：**以下均12月4日 UTC合入main，Rust panic项为12月5日00:25 UTC。相互独立，不合并性能数。

| 版本 | 变化、证据及边界 |
|---|---|
| `#51350 @ b500bea1` | attention-DP的MLP-sync带full-GC投票，有rank到阈值后所有rank同一步全回收，避免32rank错时回收在collective上串成多次停顿。默认只对实际gather的attention-DP启用，CPython3.14.0–3.14.4例外关闭；轻载rank可能更频繁回收，约20%负载差时可达1.2倍。DEP32旧观测每周期约8.5秒全rank停顿说明动机，未给本补丁完整吞吐对照。 |
| `#53315 @ b584b00b` | hybrid SWA+循环状态请求结束时touch已有prompt checkpoint及支撑它的祖先窗口，短回复也保住复用。192token prompt/64页/128窗口跨两node回归，旧版full-KV虽命中192却可用前缀0，补丁后192；只测缓存语义，未测24session真实模型TTFT。 |
| `#50710 @ 3e0c3c36` | EPLB跨rank迁移用同字节宽、NCCL支持的dtype view传位模式，覆盖E8M0等无NCCL映射格式，不数值转换/额外分配。原始patch实际泛化至1/2/4/8字节映射；CPU/Gloo回归覆盖stride、复制专家和重复迁移，不能只写成重新量化scale。 |
| `#55022 @ 3f85a4d3` | Engram跨DP exchange在prefill graph捕获时标记其collective依赖；某DP rank空闲时全rank转eager，避免忙rank replay固定尺寸与闲rank可变尺寸all-to-all错配。12项CPU回归，原8B300 PD部署端到端复核仍待，不新增速度宣称。 |
| `#55122 @ da7c5400` | layer-boundary规划拒绝attention结尾无法与full hidden rows匹配的切片residual变体，防最终read/PP交接错误广播。3928规划场景只移除56个非法变体；CPU构造检查属先前修订，本次rebase未重跑，无新GPU数据。 |
| `#54644 @ 977cd488` | host_pool退让备份前新增pool `prepare_backup(reqs)`钩子，给请求行外状态写回页面的时机；当前树无pool覆写，默认no-op，不写成已有缓存恢复收益。 |
| `#55453 @ 4dde9dba` | 实验Rust frontend捕获线程panic：线程死亡永久health503，intake/dispatcher单例死亡经Python启动器终止进程树；单请求tokenizer/MM panic返回500并继续用worker。665项Rust测试通过；不重启线程、不主动drain，不改变Tokio连接task panic；无Python启动器的嵌入场景只报故障而不退出。 |

**建议按配置考虑采用**，关注进程仍存活但线程/缓存/collective已不可用的情况。来源：[同步GC](https://github.com/sgl-project/sglang/pull/51350) · [checkpoint刷新](https://github.com/sgl-project/sglang/pull/53315) · [迁移位模式](https://github.com/sgl-project/sglang/pull/50710) · [Engram graph](https://github.com/sgl-project/sglang/pull/55022) · [层边界](https://github.com/sgl-project/sglang/pull/55122) · [备份钩子](https://github.com/sgl-project/sglang/pull/54644) · [panic处理](https://github.com/sgl-project/sglang/pull/55453)。

### vLLM Mamba：把内部 prefill checkpoint 从请求块表拆出，修复位置别名

**版本/日期：**12月4日 UTC，`#70994 @ 436f5d674a70b9194e7188c3d0d65a26d9a09f61`已合入main。请求块槽i严格对应`(iB,(i+1)B]`；内部prefill checkpoint另分配独立block，由scheduler决定offset/blockID，经稀疏metadata传worker，不再借前一个槽存更晚状态。旧别名可在抢占/恢复后把state@80错误hash成state@64，或和投机scratch冲突。独立checkpoint沿既有step fence保活、同step抢占时回收，也纳入KV offload候选。

作者在refactor头`80f76df543`的核心prefix/scheduler/metadata测试578通过，合入main的中间merge全部变更套件1001通过；GB200/Qwen3-Next-80B FP8的真实前缀缓存、Qwen3.5-0.8B六段checkpoint/resume精度验证属于更早`5f5d51790b`，Olmo-Hybrid离线缺权重未跑。不据此宣布最新头全部模型已认证，也没有新吞吐量表。**建议优先核正确性并考虑采用**于linear-attention+prefix cache+抢占/offload组合。来源：[PR与位置不变量](https://github.com/vllm-project/vllm/pull/70994)。

### vLLM NIXL：connector 加入进程 checkpoint，恢复时重建身份与传输状态

**版本/日期：**12月4日 UTC，`#64371 @ 276401aa81037b7630dca04a20fe7e4606363b58`。connector新增prepare/restore生命周期，默认不支持；NIXL仅在`--checkpoint-prepare-on-startup`下支持，UCX/NIXL agent延迟到restore创建，避免捕获前的进程级UCX状态残留。每次restore以启动engineID+新随机后缀重建身份和peer handshake，后缀替换而非越接越长，prefill/decode（PD）可分别恢复、多副本共享快照。

不支持push模式、MultiConnector或in-process engine core；需要sleep/multiprocess。当前两GPU L4 CI用例测试生命周期与独立恢复，不实际跑CRIU，`vllm snapshot`尚未接此API生命周期。旧头B200/Qwen3-30B-A3B有真实CRIU/CUDA checkpoint多拓扑验证，捕获53–114秒、恢复到服务13–41秒且不含拉镜像；它们不构成最新头冷启动保证。**建议深入阅读并考虑复现**于弹性PD部署，先验证engineID、地址重绑定和UCX初始化时点。来源：[PR](https://github.com/vllm-project/vllm/pull/64371)。

### vLLM Mooncake Store：用全局层范围代替 PP rank 命名对象，跨分区复用 KV

**版本/日期：**12月4日 UTC，`#67532 @ 5d297d15e3090e845987d857ea54f71ffd123e35`。旧键只带PP rank，PP2 stage0和PP1可能同名却包含不同层，导致错误load。新键含全局层范围；显式`store_pp_size`把层切成固定对象范围，实例stage边界必须与范围边界对齐，否则启动拒绝。未设置时默认各stage一个对象，异PP自然使用不同键，不能自动共享。

作者B300节点、Qwen3-0.6B、RDMA store、128block、16个127–8192token输入，PP2→PP1旧版14个500，补丁双向均复用28032token且0失败；greedy输出15/16相同，与同PP热KV对照一致，不能写成严格逐位复用。Llama3.1-70B 32K命中1.691秒，对照同PP旧版1.715秒、重新算4.385秒，比较主因是命中vs计算，不是新布局普遍2.6倍；64并发对象拆分TTFT中位数差最高5.5%。**建议考虑复现**弹性PP/异层分区缓存，先统一对象范围与TP配置。来源：[PR](https://github.com/vllm-project/vllm/pull/67532)。

### vLLM KV 正确性：INT4 零点可表示范围与多短请求 sizing 是两类不同问题

**版本/日期：**12月4日 UTC，`#70427 @ c49bd75c`、`#69927 @ d54f62d7`。INT4 per-token-head旋转后的行若全同号，用`(max-min)/15`配限制在0–15的zero point会裁剪；新范围显式包含0，layout/read核不变。MI355X、Llama3.2-1B真实BOS异常V行误差约21–28%降为2.3–2.9%，其余40176行逐字节相同；GSM8K 1319题/5shot/greedy/12请求顺序平均25.35→26.02%，BF16单次32.0%，**INT4总体精度差距仍在**。写核快1–10%还包含后续指令/加载调整，不能全归零点修复或外推整服务。

extensible KV sizing原先仅跑少量长prompt，漏掉每sequence状态分配。新增一步把token预算摊到尽可能多request slot并预留draft slot；Qwen3.5-0.8B/GDN短请求burst可额外需要约1GiB。MI355X、1024个13token prompt、MTP3、2GiB floor，旧版burst/自适应验证OOM而新版本通过；代价是启动多一次full-budget step、瞬态预留2.92→4.5GiB，3GiB默认floor下KV容量约少0.5%。只验证一款GDN模型，吞吐在重复波动范围内。**建议按触发条件优先采用正确性修复**，不要将保留更多瞬态显存误报为更省显存。来源：[INT4](https://github.com/vllm-project/vllm/pull/70427) · [sizing](https://github.com/vllm-project/vllm/pull/69927)。

### vLLM：PP token 广播移到 copy engine，logprob 传输按整步批量化

**版本/日期：**12月4日 UTC，`#70919 @ 3aeab94e`、`#67506 @ 1dcf4c1e`已合入main。PP（流水线并行）最后stage向前广播采样/draft token可沿CUDA copy engine传输并用stream memory op等待，移除非末stage长期驻留的NCCL核，减少与GEMM争SM；不适用transport仍用NCCL。作者B300/NVLink、PP4×TP1、Rust frontend、NCCL/CE/CE/NCCL顺序同卡比较，8192输入/32输出/C64下R1-0528 NVFP4吞吐+2.5%、V3.2 FP8+3.0%，首词元平均约-2.5%；2048/512/C256混合负载输出吞吐仅+0.2%/+1.3%。低并发decode不变，跨进程重启仍有BF16并列logit导致输出不完全可重复。

logprob路径则在EngineCoreOutputs按step/client合并数组，前端按输出offset切回，兼容多token投机、stop裁剪和Python/Rust协议。CPU msgpack微基准768请求/步、top-logprobs0，decode5.46→1.27ms（best-of30），不是GPU解码4.3倍；原PR约14%端到端说法来自回移到v0.29的特定RL服务，不套到当前main。**建议定位CPU与SM争用后考虑复现**，以完整输入输出长度和并发记录收益。来源：[PP广播](https://github.com/vllm-project/vllm/pull/70919) · [logprob传输](https://github.com/vllm-project/vllm/pull/67506)。

### vLLM：共享 salt 的 RL 工件可逐样本释放，BYOG 目前只交付接口契约

**版本/日期：**12月4日 UTC，`#69771 @ 498ff929`、`#69645 @ 3e9232d4`已合入main。AuxSampleReleaser按一个salt下已注册且未释放样本对对象计数，私有对象可提前删除，共享prompt直到最后样本释放才删，保留GRPO组共享KV收益。限制是两个样本在声明共享区间外又相同一整span时，后注册者尚未登记的对象可能被提前移除，该样本会被mask；Qwen3.5-397B的上游吞吐比约0.97/0.98只说明对象路径仍有代价，负载条件不足不作通用性能比较。

BYOG第1/9项只新增RunSpec/ResolvedJob与benchmark/eval plugin、launcher、writer抽象：固定catalog defaults与可覆写参数分开，plugin不拥有server、cache reset不能静默fallback、每次执行应生成新attempt。**没有执行器/CLI/eval实现**，其余stack不能按这次合入写成完整发布能力。前者建议按样本释放时序考虑采用；后者继续观察，适合作为可复现实验契约设计材料。来源：[逐样本释放](https://github.com/vllm-project/vllm/pull/69771) · [BYOG契约](https://github.com/vllm-project/vllm/pull/69645)。

### vLLM 新模型支持：Ergo 从待合入变为 main，Qwen4 MoE 接原生渲染与低精度 KV

**版本/日期：**12月4日 UTC，`#71117 @ d6ee23fd`、`#71659 @ 937ab383`，本轮都是已合入main；Qwen4的模型发布与许可见本期模型条目；Ergo见[12月2日报](llm-training-daily-2026-12-02.md)，不从框架PR推断。

Ergo支持MXFP4/MXFP8以及加载时量化的BF16工件、独立DSpark draft、严格thinking与Python/Rust解析。实现保持FP32 residual/router/embedding/输出，逐专家norm后再加权；TP>1需要EP以拿到完整expert输出。Hopper只用MXFP4/Marlin，MXFP8/BF16路径要求Blackwell。上游记录16GB300和8H200 smoke/评测，但同一PR仍记录compute-sanitizer内存错误、旧`011a0885`在TP8+DSpark+expandable_segments时首decode崩溃，Rust completions/tokenize将字面控制piece按HF tokenizer编码成控制token，与Python/reference不同；后续Rust测试改善不自动抹去这些未关闭记录。**建议继续观察并在选定模式复现**，不要直接推广到全precision/parallel/前端组合。

Qwen4 MoE在既有Qwen4Exp实现上加架构/config别名，原生Qwen4 chat/reasoning/tool parser；QSA层NVFP4 KV按SM100/103选PrimTS、SM89/90走默认稀疏核，并有AMD indexer/GDN接线。PR的Result段没有完整新精度/性能数据，95文件仅做机制路线选择核读，不把“支持”升级为性能认证。来源：[Ergo主仓实现与限制](https://github.com/vllm-project/vllm/pull/71117) · [Qwen4 MoE](https://github.com/vllm-project/vllm/pull/71659)。

### Transformers 5.26：Qwen4/Molmo3 正式集成，MTP 状态回滚和 PLE packing 修复单独核版本

**发行/日期：**`v5.26.0 @ 29794f6f32e02c53c7ef47e0435fe51e5dd569cb`，12月4日02:09 UTC。正式说明新增Qwen4 dense/MoE、Molmo3、Liquid Codec；WeatherNext2为天气模型，不因出现在release就列入本线LLM重点。Indexer与RotaryEmbedding基类有破坏兼容的重构，应留意导出/下游扩展。模型报告与权重另由模型条目详述。

`#51701 @ 9b919172`已在发行前合入，给MTP（多词元预测）candidate generator接hyper-connection前hidden、三维位置切片、offload meta-device fallback，并修linear-attention历史列表共享/无conv状态裁剪、保存chunk/recurrent边界以支持全部draft被拒绝时回滚。PR正文仅“Add mtp”，本轮关键结论来自`cache_utils.py`、`candidate_generator.py`、`generation/utils.py`及回归patch；未提供新speedup。

`#51685 @ cff9901b`在发行前合入，**本轮再打开5.26固定tag的PLE与cache源码确认已含修复**。PLE（逐层嵌入）的dilated短卷积通过支持seq_idx/dilation的核隔离packed样本；旧普通conv1d跨样本泄漏。mamba-ssm Hub映射升v7，缺dilation实现fallback而不静默丢参，带seq_idx但不支持时明确报错。H100 staged v7的两模型padding-free parity通过，旧版495个logit有198个不匹配/max0.105；staged依赖的验证不替代实际环境的Hub核下载/加载检查。`#51713`虽标题提MTP，主要是导入/量化兼容修理，没有足够独立技术增量，不另立性能条目。**建议考虑采用并回归packed样本边界与全拒绝回滚**。来源：[5.26正式说明](https://github.com/huggingface/transformers/releases/tag/v5.26.0) · [MTP实现](https://github.com/huggingface/transformers/pull/51701) · [PLE边界](https://github.com/huggingface/transformers/pull/51685) · [发行tag中PLE实现](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py)。

### Primus修正融合MoE路由：选中专家的权重归一化会影响收敛，吞吐正常不能证明正确

这是训练语义修复。Mixture-of-Experts（MoE，混合专家）中，先对所有专家softmax再取top-k，与只对选中logit做softmax并不等价；专家权重之和改变，模型可能正常运行却学得更慢。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [AMD-AGI/Primus #1495](https://github.com/AMD-AGI/Primus/pull/1495)；2026-12-04T16:55:25Z；`c44bae7d103b` | sync-free阶段≥1或fused aux-score router开启、softmax且pre_softmax=false时，融合核原先仍对全专家归一化；现在FP32重归一化选中概率并补回scaling factor。group-limited top-k还会因组排序定义不同回落Megatron。MI355X、Turbo0.6.1.dev27/MCore0.19.2的Mixtral mock-data对照，step30损失6.424→1.239，参考1.238；吞吐变化在约±0.6%噪声内。固定补丁日志到step35即被文件系统截断，不能声称已有完整50步修复曲线；Qwen短程损失不分离，仅单测证明路由一致。 |

**实践建议：**相关训练配方优先核查并考虑采用；以路由概率、专家选择和logit梯度对齐验收，再做真实数据长程质量复测。

### Primus的FP8可编译线性与Mixtral配方：减少amax扫描、扩大batch，都有独立代价

FP8为8位浮点。下面两项已合入主干，开关、数据和比较口径不同，不能合成一个通用训练提速倍数。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [AMD-AGI/Primus #1584](https://github.com/AMD-AGI/Primus/pull/1584)；2026-12-04T21:43:21Z；`35f720f776ed` | AutoModel新增fp8_linear_impl=traceable，把quantize_fp8/GEMM及bias纳入block编译；延迟scale按训练forward计数刷新、同输入linear可共享scale。默认均关闭；两个refresh/非refresh图，scale保FP32。没有margin或amax历史，刷新间幅值长大会裁剪；梯度默认仍动态scale。配套实测是Wan扩散模型，不能当LLM收敛证据。 |
| [AMD-AGI/Primus #1496](https://github.com/AMD-AGI/Primus/pull/1496)；2026-12-04T17:40:26Z；`44c4deeb0158` | MI355X单节点EP8的Mixtral8x7B FP8、20步mock-data，15952→21234 token/s/GPU（+33.1%）包含microbatch2→4、global batch32→256，峰值HBM192.8→238.4GB。保持原batch时为+13.4%。50步第二节点+32.9%同样是改batch配方，不证明等token预算收敛。此配置没有采用#1495所修的融合router。 |

**实践建议：**考虑复现编译/scale刷新开销及固定batch收益；改全局batch须单独调整优化与训练预算。

### PyTorch FSDP2阻断跨microbatch误预取，检查点固定内存也修到wrapper子类

Fully Sharded Data Parallel（FSDP，全分片数据并行）的梯度累加保留forward次序时，预取边界和CPU缓冲属性都可能影响整步成本。PyTorch使用ghstack，以默认分支真实commit证明落地，不能仅看PR页面merged=null。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [pytorch/pytorch](https://github.com/pytorch/pytorch/commit/4de127580d4af748fccbab317df539b75399bad0)；2026-12-04T05:12:36Z；`4de127580d4a` | set_is_last_backward(false)累积多次forward时，原隐式backward预取可跨到前一microbatch最后一组，额外all-gather并留下未消费状态。现在记录每次root forward边界，反向预取到边界停止；重计算不误开新forward。显式用户预取仍由调用者负责。 |
| [pytorch/pytorch](https://github.com/pytorch/pytorch/commit/c2b7385cc8b8871e0df7b0685c9cd161cc150709)；2026-12-04T05:12:36Z；`c2b7385cc8b8` | 单组/多组参数统一按post_forward_order连续组切片找前一module，按param_group_index定位，避免逐模块扫描与分支漂移；不是新并行算法。 |
| [pytorch/pytorch](https://github.com/pytorch/pytorch/commit/ee227727b64307b13f95bd68a5d82e64271a154a)；2026-12-04T21:55:06Z；`ee227727b643` | DCP（Distributed Checkpoint，分布式检查点）CPU state_dict在wrapper子类无storage分支补pin_memory。作者Qwen3-30B-A3B每rank96个/14.5GB专家预取buffer，pageable约8.5GB/s、pinned51GB/s，hot-swap2.1→0.44秒；2×B200核实子类pin与回拷。share_memory与pin_memory同时开仍仅shared，拒绝_pin_memory的自定义子类可能新报错。 |

**实践建议：**梯度累加和RL权重热切换团队优先核查；统计真实all-gather次数、未消费buffer和本机pinned内存压力，不把copy倍数当训练步倍数。

### PyTorch确定性变成可限定线程的作用域，编译缓存同时修别名几何

确定性策略和输入别名都会进入编译/反向行为，不能只验证单次正常shape。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [pytorch/pytorch](https://github.com/pytorch/pytorch/commit/522c39c14a531670d2443a0898c788a9edec9339)；2026-12-04T12:03:48Z；`522c39c14a53` | torch.deterministic_policy(default/warn/error)新增线程局部覆盖；autograd节点记forward策略，未记录者采用backward调用点策略，线程状态随引擎任务传播。Inductor有效确定性为自身显式开关或PyTorch策略，config.deterministic=false不能覆盖全局/线程error；这是兼容性行为变化，不保证任何算子都有确定性实现。 |
| [pytorch/pytorch](https://github.com/pytorch/pytorch/commit/15c65a73efe74ca3a619d11484205894f8929900)；2026-12-04T21:39:13Z；`15c65a73efe7` | AOTAutograd将aliased mutated inputs合成base后会烘入具体storage_offset；现在Dynamo装等值guard、AOT缓存key包含相应offset，缓存命中也检查，避免不同重叠几何误复用。 |
| [pytorch/pytorch](https://github.com/pytorch/pytorch/commit/cf2737a1c7060839af036121acf62231c45febc7)；2026-12-04T08:11:26Z；`cf2737a1c706` | synthetic-base重建只切出实际MUTATED_OUT_GRAPH输入的mutation tangent，避免误删用户输出tangent；no_grad标志只聚合真正data-mutating aliases。set_回归在Dynamo仍跳过，不能概括所有storage mutation已支持。 |

**实践建议：**多线程推理、确定性训练和有原地更新的compile工作负载深入阅读；把策略作用域、缓存命中和别名offset变化一起验收。

### PyTorch补回动态GEMM调参调用方，低精度bias与输出scale保算术语义

昨日TunableOp只有worker基础，本轮出现首个编译期消费路径；另外两项是后端相关数值修复。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [pytorch/pytorch](https://github.com/pytorch/pytorch/commit/31fed672cd554afcc171dc1c7a8306a827c0879f)；2026-12-04T17:54:03Z；`31fed672cd55` | ATEN赢得单动态维GEMM的autotune后，可按symbol的合法范围做尺寸梯度调参，覆盖mm/addmm/bmm/baddbmm/_scaled_mm；不bucket归约K，也拒绝一个symbol同时改变两维。symbol和实际dim各有限额，避免96*s越界；仍须显式tune模式/ladder选项，不能写默认自动提速。 |
| [pytorch/pytorch](https://github.com/pytorch/pytorch/commit/1aa1ac4522f00cffb0a530d3701457631bf53629)；2026-12-04T15:25:29Z；`1aa1ac4522f0` | cuBLASLt旧SplitK的FP16/BF16 bias epilogue先舍入再加bias引入差异，改用适用条件下的C操作数路径/重选算法。版本判断保守到cuBLASLt>=13.6.1才视作已修；不能把局部numerics差异当模型质量提升。 |
| [pytorch/pytorch](https://github.com/pytorch/pytorch/commit/3e6e08ae048a7876362e8edc7a9e1035d494edfb)；2026-12-04T09:05:14Z；`3e6e08ae048a` | XPU _scaled_mm原忽略FP8输出scale_result；现在仅FP8输出传倒数给oneDNN的除法DST scale。不是CUDA普遍遗漏，也不把非FP8输出scale改变。 |

**实践建议：**考虑复现动态尺寸命中率与编译预算；数值验证包含溢出/偏置抵消和非单位输出scale。

### FlashInfer修正PDL归因、KDA并发等待与量化scale stride

正常单流或对齐shape能掩盖静默错值；本轮的证据含受控延迟、workspace污染与不规则宽度。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [flashinfer-ai/flashinfer #9752](https://github.com/flashinfer-ai/flashinfer/pull/9752)；2026-12-04T03:00:11Z；`2464c35d8c61` | 持续DS FP8 GEMM共享amax被下个tile提前重置才是根因，原routing barrier只是时序缓解。升级BMM cubin到389ee97后才可移除WAR，二者必须同时交付；B300同对照旧42/96000次错、新0/96000，非证明全负载无错。另启用SiTU LoRA的MXFP4权重/MXFP8激活/BF16 MN-bias，tile192因无匹配导出排除；上述DS FP8验证先于LoRA cherry-pick，LoRA旧结果用更早BMM build，合并分支的focused LoRA运行时验证仍待完成。 |
| [flashinfer-ai/flashinfer #9906](https://github.com/flashinfer-ai/flashinfer/pull/9906)；2026-12-04T08:48:59Z；`691630d05d31` | KDA chunked DV2状态投影读全state，但只等右半ready；新增左半barrier。B200共享SM/并发cuDNN旧3/10、green context8/10、split16/360错，新均0；最终state/checkpoint未受原问题影响，输出chunk≥1才坏。单流通过不能覆盖此竞争。 |
| [flashinfer-ai/flashinfer #10149](https://github.com/flashinfer-ai/flashinfer/pull/10149)；2026-12-04T01:00:37Z；`a99c60b89c7d` | CUTLASS MoE线性scale输入按原hidden_size读stride，写出仍用padding。NVFP4 hidden非64倍数、MXFP8×MXFP8 hidden为64非128倍数原可越界/有限错值或NaN；B200新增非对齐宽度复现并修正，MXFP8×MXFP4约束不同未受影响。 |

**实践建议：**相关生产路径优先考虑采用，固定源码与cubin配对；并发、幅值、padding和图重放都纳入数值对照。

### FlashAttention修空序列启动；MLA补等待属于合同修复，尚未复现错值

必须区分实际重现的缺陷与按指令语义补全的排序保证。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [Dao-AILab/flash-attention #3282](https://github.com/Dao-AILab/flash-attention/pull/3282)；2026-12-04T04:42:12Z；`ab8db3895087` | FA2在Q/K任一长度为0时不发零grid，空forward清out/LSE，空backward额外清dq；原来dq可含分配器旧值。GB10/SM121、CUDA13.0/PyTorch2.14重现启动报错，12项空序列用例通过；不是所有设备已独立测。 |
| [Dao-AILab/flash-attention #3288](https://github.com/Dao-AILab/flash-attention/pull/3288)；2026-12-04T22:48:41Z；`cee706055392` | SM100单CTA MLA correction_rescale的异步TMEM store在释放O stage前补tcgen05.wait::st，kb64继承同修复。作者B2002240次压力launch未见旧版错值，新旧逐位相同；证据是PTX所需排序原未明确，不能写成已重现错误被消除。 |

**实践建议：**空请求/packed数据和并发kernel团队考虑采用；对第二项保持“排序保证加固”的证据级别。

### cuDNN Frontend修TE分片视图绑定与THD梯度地址，尾块NaN有可控复现

THD是按token打包、head与head-dim组织的变长布局。不同port的ragged origin不能共用一个prefix。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [NVIDIA/cudnn-frontend #3174](https://github.com/NVIDIA/cudnn-frontend/pull/3174)；2026-12-04T20:57:12Z；`760d33de0b68` | TE packed QKV以BSHD/SBHD切片绑定BHSD图时，非连续view若地址集合相同现在按声明extent/stride重描述；同S/H长度也核stride，不仅shape。原FROST execute错误、backend可跑；不能泛化任意不同元素view的重绑定。 |
| [NVIDIA/cudnn-frontend #3128](https://github.com/NVIDIA/cudnn-frontend/pull/3128)；2026-12-04T17:24:18Z；`918ab7d5401a` | SM107 D256 MXFP8 backward使用13个port各自THD origin，含q_T/k_T/dO_T/dO_f16、Stats与GQA折叠；scale仍按长度tile布局。恢复原先保守no-plan的ragged路径，BF16-dS twin仍拒绝绑定offset，不能将支持范围混为一谈。 |
| [NVIDIA/cudnn-frontend #3170](https://github.com/NVIDIA/cudnn-frontend/pull/3170)；2026-12-04T08:58:30Z；`7e9b207b9e04` | D512 backward THD尾q lane曾读最后有效LSE和下一序列Q，exp2溢出后inf×0污染整个dK/dV块；pad lane改LSE=+inf。SM100四项受控旧失败新通过，SM107同模式修改仅待CI，dense布局不受原缺陷影响。 |

**实践建议：**packed长上下文训练和TE集成团队优先做有gap、极负LSE与相等轴长的回归。

### 昇腾custom op显式修别名和mutation合同，ModelSlim缺失V元数据不能泛放行

编译图根据schema推断buffer是否被写/别名，声明与实际行为不一致可产生验证失败或错误优化。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [vllm-project/vllm-ascend #23557](https://github.com/vllm-project/vllm-ascend/pull/23557)；2026-12-04T09:18:07Z；`c9d5ce6ec923` | LoRA/MLA/MoE输出buffer登记写入，RoPE保out-of-place并使FakeTensor返回新storage；集体通信绕过分支也按声明独立输出。CPU PyTorch2.15的62单测/24opcheck，NPU图执行和新增copy代价待验。 |
| [vllm-project/vllm-ascend #24142](https://github.com/vllm-project/vllm-ascend/pull/24142)；2026-12-04T06:49:47Z；`ce2ca3bb5e2b` | 从上述拆出的distributed部分保HCCL与INT8/MXFP8 fallback all_reduce输入，MoE TP显式in-place，EP/SP不通信时也返回独立storage；同一机制只展开一次，两个PR固定版本同时记录。 |
| [vllm-project/vllm-ascend #24164](https://github.com/vllm-project/vllm-ascend/pull/24164)；2026-12-04T10:27:27Z；`75fb78d87565` | 只有attention_k_eq_v=true且对应full-attention层才允许缺v_proj；独立V层直接报缺失。bare/mixed QK元数据仅合成测试，950DT TP4实测的是已发布Gemma4 W4A4 MXFP4的.weight键、Paris/4两条smoke，不证明bare键实际导出链或模型质量。 |

**实践建议：**PyTorch升级与量化接入团队优先核schema、FakeTensor、分支别名及exporter实际元数据。

### TensorRT-LLM修context logits采样行与DoRA误接入，NCCL恢复图混用也会变慢

功能正确和默认性能之间存在实际取舍。以下均main源码，非rc5自动包含。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [NVIDIA/TensorRT-LLM #22038](https://github.com/NVIDIA/TensorRT-LLM/pull/22038)；2026-12-05T00:23:40Z；`d3470a781850` | 无bounded context-logits plan的步骤，LM head输出所有prompt行，sampler却期待每请求一行；现在末PP stage抽取独立采样行，processor/guided mask不改返回的context logits，并修resume最后chunk识别。量化/LoRA/并行LM head等也可落入旧错误面，不能把错token只归一类模型。 |
| [NVIDIA/TensorRT-LLM #22737](https://github.com/NVIDIA/TensorRT-LLM/pull/22737)；2026-12-04T19:43:47Z；`6c3c2256b931` | load前拒use_dora，配置漏写也拒dense/MoE magnitude向量，避免不支持路径注册后才失败。普通LoRA保留；多adapter批加载并非事务，后者失败前者可已注册。 |
| [NVIDIA/TensorRT-LLM #23278](https://github.com/NVIDIA/TensorRT-LLM/pull/23278)；2026-12-04T05:23:45Z；`ab0da3a159e1` | NCCL>=2.29 shared communicator保默认graphUsageMode=2，去硬设1，以合法混用多图/eager。B300 TP4 Llama3.1-8B-FP8、captured NCCL时，默认对显式关mix估算decode步+11.94%(b1)/+22.62%(b8)；安全默认有launch成本。不能为追速度在真实混用同comm时无条件关NCCL_GRAPH_MIXING_SUPPORT。 |

**实践建议：**服务团队优先核context logits与processor混批结果，升级后解释NCCL graph开销时检查通信实际是否在capture内。

### 四项正式发行：注意力和KV稳定修复进入工件，维护分支不等于main

**下面均12月4日UTC正式发布；与当天main合入分别记录。** 发行是先前主干能力进入可安装工件的增量，不重复展开所有历史PR。

| 正式发行／固定tag或源码 | 实质增量与采用边界 |
|---|---|
| [cuDNN Frontend1.34.0](https://github.com/NVIDIA/cudnn-frontend/releases/tag/v1.34.0)；tag `a2e1aec95b07`，公告指定源码 `7ee1db15c5ae` | 汇总批不变attention/RMSNorm/GEMM/量化、Hopper GDN和paged MLA、Blackwell专家训练及JAX线性attention。NVFP4转换改用`nvfp4_block_scale_{quantize,dequantize}_forward`，旧公开plan类移除；AOT注意力库/header/namespace改名。tag `a2e1aec9`与公告指定source `7ee1db15`为分叉关系，不能用tag日期推断任意新PR已包含，应按公告的固定source核验。当天后续MoeEp/streaming/THD修复仍按各自源码条目看。 |
| [vLLM Ascend0.30.0.post1](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0.post1)；当前tag `dd74d9904561` | release note强调滑窗键不发布已释放slot、bulk save等所有reader完成、负载均衡scheduler传播同步KV加载；KV Pool依赖1.3.1，A5 UBX/PCIe有单独CANN镜像，不能只看总表9.2.1。vLLM仍0.30.0。已核tag在本日MegaMoe容错#24393之前2个commit，因此本期新FT条目不是此post1能力。 |
| [FlashInfer0.7.6.post1](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.6.post1)；tag `f0f9df2bc4f0` | 比0.7.6只有H100 SXM AOT选择修复及版本提交：已有generic fused_moe_90时不因toolchain存在就强制JIT H100-D变体，避免已装jit-cache仍冷启动编译；有H100 AOT优先，无两种artifact才JIT。代价是generic缓存用户暂不用尚未发行的H100-D核。CPU mock35项，不是实际wheel/GPU冷启动时间测试；本补丁只改选择逻辑，不改核实现；generic AOT用户暂不选择H100-D。 |
| [Primus26.10.1](https://github.com/AMD-AGI/Primus/releases/tag/v26.10.1)；tag `da3415917fe6` | release维护线包含Bridge的resiliency扩展pin0.7.0、MLPerf launcher seed/性能工具等。此tag与主干融合router修复#1495为分叉关系，公告没有列该修复；不能因版本日期同日就认定本日报主干router/FP8配方全在容器中。 |

**建议部署方考虑采用相应稳定修复，升级前核固定tag与实际镜像依赖。** 未运行安装、设备测试或付费服务。

<a id="topic-6"></a>
## 硬件软件协同

### ScaleWeave：在64卡昇腾scale-up域用二维专家／张量布局缩小通信组

**机构／日期／版本：复旦／UC Riverside；12月3日，`2612.04762v1`。建议深入阅读二维数据流与通信模型，继续观察实现。** 二维专家张量并行（2D ETP）将词元派发限制到网格列、权重分片集合限制到同行；与attention二维张量并行之间显式换布局。搜索先按通信／重分片成本缩小候选，再接现有planner；运行时提前搬下一层权重，并跨行重分配热门专家的词元，不动态迁移专家权重。[§IV](https://arxiv.org/html/2612.04762v1#S4)

摘要称64 GPU，正文明确是 **64×Ascend 910 NPU、每卡128GB HBM、UB互联**，CANN 8.3.RC1、MindSpeed-LLM／torch-npu适配。7B–32B结构变体对1D TP／EP，最高1.53倍为模型随卡数增长的弱扩展吞吐；对EP减步时40.6%为固定模型／数据强扩展，不能混为同一测量。跨行平衡在小hidden时会被额外All-to-All拖慢，说明通信优化有负载门槛。所核段未完整给出精度、序列长度、microbatch等可复建负载与发布代码版本，本轮无实现核验；价值是超节点上的数据／权重移动取舍，不能把实验表直接用于八卡或另一拓扑。[§V–VI](https://arxiv.org/html/2612.04762v1#S5)

### TPU Raiden差量同步接入运行时，但与版本化接收暂不能组合

昨日只交付线格式与tile映射，本轮新增WeightSynchronizerBase的可选接收/应用路径，属于明确增量；不能据此宣布默认训练框架已经发送差量。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [google/tpu-sync](https://github.com/google/tpu-sync/commit/02afc1e317089e67a0a4dde647f133d57e93e02a)；2026-12-04T22:55:05Z；`02afc1e31708` | CreateWithDelta默认不启用，追加host-only patch层，支持1/2字节元素；验证代际、布局、分片、CRC/segment状态后原地更新logical或device-tiled staging。auto_h2d按层验证/应用并与后续接收重叠，非auto模式等显式H2d；trainer/relay只有合法且匹配的RDLT头才裁到有效prefix，头不匹配时仍传整segment。溢出/无base/冲突拒绝，未提供自动full重传；失败须等已启动future/copy排空。delta开启时PrepareVersionedReceive返回Unimplemented；没有本次端到端网络/训练speedup表。 |
| [google/tpu-sync](https://github.com/google/tpu-sync/commit/51ce7f75f46816037b8f89ccaec597fca35e10d5)；2026-12-04T22:03:27Z；`51ce7f75f468` | [9/N]将版本化H2D接到统一H2d入口；是另一条模式的生命周期整合，不能与上述delta模式自动叠加。 |
| [google/tpu-sync](https://github.com/google/tpu-sync/commit/2363483699c7f3b0ee3e3c94c460f2b17de43db0)；2026-12-04T22:39:23Z；`2363483699c7` | raw H2D/D2H在派发任何异步copy前验证所有分片/段的负offset、负size、int64溢出和越界，避免上界检查漏掉buffer之前的地址；CPU回归，不是吞吐优化。 |

**实践建议：**RL权重同步团队深入阅读；先验证full→delta代际、出错排空、overflow回退与不可组合模式，再测稀疏度和网络总耗时。

### Transformer Engine主干移除C注意力接口、提高cuDNN下限，3.0迁移需先看依赖

本轮releases目录未见新TE正式发行。下面均为面向3.0的主干变化，不能当现有2.x wheel已经改变。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [NVIDIA/TransformerEngine #4020](https://github.com/NVIDIA/TransformerEngine/pull/4020)；2026-12-04T21:02:01Z；`45e6f2d3fdb7` | 删除2.22标记deprecated的C fused-attention API及无调用者的C++cuDNN实现。PyTorch/JAX已从Python frontend建图/缓存/执行，移除旧C入口不等于删除Python注意力能力；外部直接调用C API需迁移。 |
| [NVIDIA/TransformerEngine #4018](https://github.com/NVIDIA/TransformerEngine/pull/4018)；2026-12-04T22:24:55Z；`3eac4230a565` | cuDNN最低9.12.0→9.18.1，并删不可达旧版本门禁；nvidia-cudnn-frontend最低仍1.31.0，是独立版本线。 |
| [NVIDIA/TransformerEngine #3841](https://github.com/NVIDIA/TransformerEngine/pull/3841)；2026-12-04T16:16:27Z；`7fae79fda62d` | CuTeDSL新增grouped MXFP8量化：按shape/对齐选择BF16 GMEM→寄存器核或generic，支持row/column、1D/2D等合同，最多64组；dbias须共同末维，2D仅plain cast。PR性能链接为外部artifact，本轮未核其数值，不报统一倍数。 |
| [NVIDIA/TransformerEngine #3339](https://github.com/NVIDIA/TransformerEngine/pull/3339)；2026-12-04T19:11:21Z；`d9c216fdd3e2` | 原生QK/V维不同的MLA，分别探测padding与不padding的attention backend，选更优核才补齐；不是无条件将所有head补成同维，也非现场benchmark。 |
| [NVIDIA/TransformerEngine #4019](https://github.com/NVIDIA/TransformerEngine/pull/4019)；2026-12-04T18:50:55Z；`ef23ec11c7ba` | BasicOperation邻接quantizer默认返回None，仅BasicLinear/Quantize显式opt-in，防GroupedLinear首组quantizer被邻近activation当普通tensor量化误用。 |

**实践建议：**训练栈升级先固定TE、cuDNN与frontend组合，核C调用方与分组量化，避免只升级Python包名。

### cuDNN Frontend推进MoE训练与流式通信计算重叠，仍有实验和默认关闭边界

下面是develop主干项，实验MoE接口与图级批不变性各有适用范围；不自动等于v1.34发行内容。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [NVIDIA/cudnn-frontend #2890](https://github.com/NVIDIA/cudnn-frontend/pull/2890)；2026-12-04T03:18:52Z；`ada734ca4131` | MoeEp把既有SM107训练核扩展到Blackwell SM100/GB200，vendored上游1fd8c51f，按架构选forward/backward；token_back后补异步bulk copy drain，覆盖两架构。是MXFP8 MoE训练支持，不是所有精度/架构通用EP。 |
| [NVIDIA/cudnn-frontend #2888](https://github.com/NVIDIA/cudnn-frontend/pull/2888)；2026-12-04T08:07:09Z；`652a70e4129e` | 实验streaming signal从BF16扩到SM100 MXFP8 grouped GEMM/dGLU，可分tile等dispatch或通知combine；opt-in默认关闭，默认41/41配置PTX不变。若GEMM之前还需helper reset/descriptor kernel，use_pdl会拒绝不安全组合；不能仅打开PDL宣称全链可重叠。 |
| [NVIDIA/cudnn-frontend #3107](https://github.com/NVIDIA/cudnn-frontend/pull/3107)；2026-12-04T06:13:46Z；`f27d7bd74deb` | 图API批不变RMSNorm直接读QK norm的token_stride/head_stride二维行视图，省pack；X/Y分轴须一致，三种以上stride拒绝，token数量可覆盖但每token头数不变。相对先pack的2–4倍是norm路径，对FlashInfer为0.96–1.25倍；无整模型结论。 |
| [NVIDIA/cudnn-frontend #3034](https://github.com/NVIDIA/cudnn-frontend/pull/3034)；2026-12-04T18:56:53Z；`feeae094f4a3` | SM100/103 D256 prefill批不变lookahead以CAS claim scratch slot，不能把%smid当稳定/稠密所有权；每launch清锁并核extension capability。须正且build时已知attention scale，runtime scale拒绝；SM107不接受此BI record。 |

**实践建议：**通信重叠与批不变训练团队深入阅读；核signal生产/消费、scratch持有、重放清锁和默认开关。

### TPU服务以复制Q权重换通信，纠正草稿预算和host缓存冗余

三项都是特定模型/缓存合同；容量提升估算与设备实测分开。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [sgl-project/sglang-torchtpu #2588](https://github.com/sgl-project/sglang-torchtpu/pull/2588)；2026-12-04T22:14:53Z；`5691208c650c` | prefill/extend可开dcp-replicate-q-proj，复制Q projection与w_kc省all-gather，每core多0.60GB。TPU7x GLM5.3、TP8/DCP8、FP8、page128/chunk4096，45层dummy权重、已有约80K再2K/c1，客户端TTFT238.5→229.4ms（−3.8%）；stack含#2487/#2587，decode未见收益，不是全权重质量或通用DCP结论。 |
| [sgl-project/sglang-torchtpu #2597](https://github.com/sgl-project/sglang-torchtpu/pull/2597)；2026-12-04T18:13:30Z；`324c1af1b22f` | EAGLE/MTP草稿KV仅最后PP stage持有，预算也只最后计；避免早期stage虚算草稿拉低所有stage最小token预算。CPU单测，GSM8K/速度尚未跑，约2/3旧容量是布局分析。 |
| [sgl-project/sglang-torchtpu #2598](https://github.com/sgl-project/sglang-torchtpu/pull/2598)；2026-12-04T18:13:10Z；`56afefc83b6c` | pooled DSA要求page_size能被TOKENS_PER_ROW×kpool整除，HiCache只备份完整页，其pool已封闭，因此host页省raw key/gate，保留NoPE/RoPE及闭合压缩索引；1088→576 B/token/indexer层约少47.1%。device pool与P/D最后raw页保留，不能解释为整个KV减半；CPU测试，设备质量/吞吐待验证。 |
| [jax-ml/jax](https://github.com/jax-ml/jax/commit/a9a3d90b4482ec2b728a8f44d21d8e6fbc2b47ed)；2026-12-04T11:55:47Z；`a9a3d90b4482` | Pallas TPU paged attention非inline分支把m/l/o初始化移到长度guard之外，零长slot不再把旧VMEM写出；覆盖前后空slot，非空结果与参考比较。 |

**实践建议：**TPU推理团队考虑复现显存换通信和实际工作负载；容量修复优先核整页与草稿stage持有关系。

### AITER推进FP4 KV与多卡索引，主干允许域和调用方接线需分开

A/W分别指激活/权重位宽，K/V指注意力键值位宽；存储字节和误差测量只对各自模型/硬件有效。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [ROCm/aiter #8127](https://github.com/ROCm/aiter/pull/8127)；2026-12-04T21:30:10Z；`86f6e51617a4` | gfx1250 A8K4V4PT在V页尾每token/head放FP32scale，所述布局276对A8K4V8的400B。默认PV把token scale折入P，以FP8×E2M1 scaled WMMA免V上转，另可选BF16路径。Qwen3.5-35B-A3B-MXFP4/ATOM DP4+MTP3的GSM8K与MLPerf inline结果相近，非所有模型无损证明。 |
| [ROCm/aiter #9217](https://github.com/ROCm/aiter/pull/9217)；2026-12-04T16:23:58Z；`ca4e4c3bb0d3` | MiniMax-M3 gfx950 TP4索引score可显式split4，按block%4分工再xGMI推回head owner，长期低M填满MFMA；默认关，S=8、32–256requests及512–16384max_blocks等共同合同，首eager collective建IPC，capture不能临时建。ATOM opt-in另行提交，不能称服务已自动用。 |
| [ROCm/aiter #9235](https://github.com/ROCm/aiter/pull/9235)；2026-12-04T15:39:38Z；`5e8c44721b7d` | 已有fused top16 selector允许域256→512rows，覆盖64请求×8词元verify。MI355X单卡512rows/175K微基准30.10→26.73µs；TP4 MiniMax-M3.1/142K共享prefix、DSparkK7但强制接受4.04，三轮step约30.5→30.2ms。固定接受率隔离核代价，不能推出真实自然生成总收益。 |
| [ROCm/aiter #9059](https://github.com/ROCm/aiter/pull/9059)；2026-12-04T06:47:54Z；`81abf61db3ba` | MXMOE SwiGLU fused epilogue可用_bf16q先按两阶段路径舍入BF16再MXFP4并对齐alpha位置；4096/8192/16384tokens作者相同codes/scales。只有tuning row命名_bf16q才改变选择，默认与decode不会自动启用。 |
| [ROCm/aiter #9116](https://github.com/ROCm/aiter/pull/9116)；2026-12-04T14:57:06Z；`ab1d4e69031b` | MI355X MegaMoE EP v2的prefill/decode核和tuning改动；8卡DSV4.1 A8W4/A4W4，prefillEP2记录路由约1.37–1.64倍、EP8为合成路由，decode部分记录路由1.11–1.31倍。均routed MoE边界、部分含shared expert，不是端到端token/s。 |

**实践建议：**考虑复现实际精度和路由分布；新核接线、环境开关与热编译状态逐项固定。

### Triton修整数环绕、共享内存视图和首次多线程launch，Gluon扩展AMD原子操作

算术、别名与初始化发布都可能导致仅在边界或并发时触发的静默错误。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [triton-lang/triton #13026](https://github.com/triton-lang/triton/pull/13026)；2026-12-04T13:47:04Z；`ee43bb0b26b2` | SM80/89 INT8 MMAv2移除.satfinite，dot+accumulator融合后INT32溢出应环绕，不该饱和；与未融合加法及WGMMA语义一致，作者A100复现。 |
| [triton-lang/triton #13087](https://github.com/triton-lang/triton/pull/13087)；2026-12-04T02:02:46Z；`31392b547eda` | 同CompiledKernel首次两线程launch按kernel锁串行加载binary及hooks后再发布_run，防第二线程拿None function；已缓存launch不加锁。范围仅同进程初始化，非跨进程JIT缓存修复。 |
| [triton-lang/triton #13093](https://github.com/triton-lang/triton/pull/13093)；2026-12-04T18:29:06Z；`31f2a046f581` | shared subview原点可跨CTA，地址计算和Membar同样保issuing-CTA信息，避免把peer访问误当本地并过早释放storage。 |
| [triton-lang/triton #13092](https://github.com/triton-lang/triton/pull/13092)；2026-12-04T18:28:44Z；`5442af2af751` | memdesc_reinterpret重置view坐标到物理base、保allocation identity，防不同布局被误判不相交而漏barrier。 |
| [triton-lang/triton #13008](https://github.com/triton-lang/triton/pull/13008)；2026-12-04T06:12:42Z；`dcee7271bb19` | Gluon为CDNA3/4/5、gfx1250和RDNA4 descriptor buffer暴露atomic RMW/CAS，CDNA5另暴露load/store。普通Triton已有自动转换，Gluon不跑该pass，新显式API补可表达性；未给LLM性能。 |

**实践建议：**内核团队深入阅读编译器回归，整数极值、跨CTA子视图和并发首次调用都需单独覆盖。

### XLA保留低比特量化语义，通信前移量化还新增标量collective

把convert删掉可能破坏有意的量化误差；通信字节下降则未必抵销额外collective时延。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [openxla/xla](https://github.com/openxla/xla/commit/3f304daa93f13149f2ba4fd51b8b77124b3580ed)；2026-12-04T13:38:08Z；`3f304daa93f1` | SimplifyFPConversions对任意>8bit浮点端点保留经≤8bit的转换链，扩到FP16/FP64，避免FP8/FP4模拟往返被静默消除；allow_excess_precision的算术输出扩宽仍有独立规则。 |
| [openxla/xla](https://github.com/openxla/xla/commit/6c7b4b76ca8ac09447b8d31add44e55b31c092ae)；2026-12-04T13:22:21Z；`6c7b4b76ca8a` | all-gather结果还供全元素min/max/abs reduction时，也可先缩窄再传；用local reduction+标量all-reduce替换统计分支。须达到每新增reduction的最低节省字节门槛，该门槛是估算非测得交叉点；NaN传播可能与原图不同，无完整LLM加速表。 |
| [openxla/xla](https://github.com/openxla/xla/commit/c7b44ed678419e5307cc9fb5fdd2bbee3253e59c)；2026-12-04T01:39:01Z；`c7b44ed67841` | 并行fusion优先级估计对未覆盖opcode曾共享可变GpuHloCostAnalysis哈希表，可能assert或堆损坏；改局部fallback analysis、const共享对象并把reshape/reverse归零成本。新增并发测试，不是运行期kernel竞争。 |

**实践建议：**量化训练和JAX编译团队优先核量化合同、NaN以及小collective的总时延。

### torch_npu编译器修buffer身份、view几何和归约mask，动态scan保守回落

默认分支实际commit已固定；GitCode合并说明中的设备证据有明确候选环境边界，不代表本轮独立NPU验证。

| 原始来源／合入日期（UTC）／固定提交 | 具体增量、证据和限制 |
|---|---|
| [Ascend/pytorch](https://github.com/Ascend/pytorch/commit/4087a9277a83fe8902da09d39659cd8bf46555f8)；2026-12-04T09:57:13Z；`4087a9277a83` | AiCore binary cache由BinData地址改device/magic/length/content hash，func再按handle+entry失效，避免内存地址复用或跨设备误发旧核；只修其中一层仍会错。T5/MMOE及顺序graph作者验证，非性能新特性。 |
| [Ascend/pytorch](https://github.com/Ascend/pytorch/commit/e7a361bfccf82638f815f6a7d7787d2f090ac1ba)；2026-12-04T09:55:19Z；`e7a361bfccf8` | FXRT新增diagonal/unfold的函数/方法/aten形式走原生strided-view布局推断，避开不支持non-dense输出的fallback；Expand的shape-list元信息改用参数自身[rank]，广播目标维仅留host payload，删除仅该Expand分支用的旧tiling绑定。基本运行时as_strided省略/None offset继承输入offset，显式整数按底层storage绝对offset，修掉重复叠加。作者76项扩展view测试与T5/MMOE验证；不能泛称全部view/别名或动态shape已支持。 |
| [Ascend/pytorch](https://github.com/Ascend/pytorch/commit/1f7d17b917beccc9529ef3900238f055f99f9c39)；2026-12-04T09:30:31Z；`1f7d17b917be` | persistent reduction仅静态每根R轴；有界symbol也走运行时循环。静态无循环block用实际轴长如1536而非2048，才与省tail mask证明一致。950候选22项验证，目标工具链由CI验。 |
| [Ascend/pytorch](https://github.com/Ascend/pytorch/commit/23965d44f177d77de24b1e00e7b5516ca79c216d)；2026-12-04T02:48:33Z；`23965d44f177` | 融合r节点若表达式依赖内层lane则继承r-mask，避免softmax pad lane store越行污染SAM输出；不是把所有外层标量都强加向量mask。 |
| [Ascend/pytorch](https://github.com/Ascend/pytorch/commit/4f57da690ba9c8ab61bf8500a127e218e88867ee)；2026-12-04T03:26:13Z；`4f57da690ba9` | NPU实验Triton cumsum仅最内轴、xnumel>1且输入/有效输出均FP16/BF16/FP32走已验证codegen，其余extern；cumprod仍按既有黑名单extern，不能写新增scan全面支持。 |

**实践建议：**NPU编译团队考虑采用正确性修复，保守回落的潜在性能变化按模型单独测；不在分析中自行上机。

### TFU：用Tensor Core活动和频率辅助全舰队监控，不能替代有效训练吞吐

**NVIDIA，12月4日。** 新博客把早期OFU改名Tensor Flop Utilization（TFU，张量浮点利用率），用Tensor Pipe Activity乘实际/参考SM时钟比，再跨分配GPU和时间平均。无需每个模型手推FLOPs，适合定位异常；重计算、padding也会提高TFU，低精度加速却可能不提高它。作者6144张GB200、混合MoE/Mamba预训练约30天，174个job与应用MFU相关0.98、平均相差1百分点，非所有架构同精度证明。DCGM Exporter≥4.9的字段与时钟单位改为Hz，旧版为MHz，参考频率表是作者测量设置。**建议考虑采用为监控辅指标**，仍以步时、token/s和质量验收；不把低TFU直接诊断成某个算子瓶颈。[一手方法与版本字段](https://developer.nvidia.com/blog/measure-gpu-compute-efficiency-at-scale-with-nvidia-tensor-flop-utilization/)。

### CPTC补披露：98%是编码有效精度，Trainium4仍未交付现货性能

**Amazon，12月3日技术解读，回溯补录；原算法论文2611.22019v1为11月17日。** 相对12月2日报仅保留公告，本轮打开扩展说明及原始摘要：计算置换网格编码（CPTC）联合量化最多256个数，支持1–6bit，解码用两次乘法与64字节表，硬件内反量化。所谓4bit达98%是其信息论有效精度指标，**不是模型准确率98%、98%无损或所有任务质量保持**。论文摘要的Trainium4编码速度含cycle-level simulation，不能当已交付芯片实测；可用时间仍为2027年下半年，10倍算力缺少逐负载/精度统一条件。[新官方解读](https://www.amazon.science/blog/aws-trainium4-delivers-the-full-value-of-4-bit-ai-with-almost-nothing-wasted) · [原算法v1](https://arxiv.org/abs/2611.22019v1)。

**建议深入阅读但继续观察硬件工件。** 压缩KV的3.5倍有配套SealKV论文，本期在推理优化条目独立核其模型/硬件和prefill代价，不能将其软件GPU测量等同Trainium4整机收益。CPTC原论文HTML仍不可访问，本轮未完成38页PDF核读，保留旧全文缺口，不关闭该项待审。

<a id="topic-7"></a>
## 评估与可靠性

### Anthropic公开预训练loss曲线（12月4日）：loss能预测预训练进展，却不能充当完整能力上界

Jared Kaplan发布原始曲线并讨论其局限：Claude3.5/3.6/3.7 Sonnet预训练loss接近，而Anthropic内部能力综合指标（AECI，Epoch Capabilities Index的内部版本）分别130/133/140，展示后训练可在近似基座loss上增加能力。作者还指出，学习率收尾、辅助目标、数据格式变化均可让测得loss变差而不必降低最终能力；评估应合看预训练loss、后训练能力与具体风险任务。[12月4日原文](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier)。

**证据与建议：建议深入阅读曲线定义和反例。**双方loss分别在自己的代码数据上测量，纵轴不能跨厂排名；AECI中Claude用最佳内部设置、OpenAI用公开设置，也不是同配置对照。关于“更多预训练比更多RL更安全”的论证，作者明确称初步、间接证据，不能当受控实验定论；多数今年Claude训练少于10²⁶次浮点运算是作者声明，未附逐模型算力账单。本次增量是新的披露和测量边界，未提供独立复现。

### 权重编辑的预注册外部复核：修复thinking循环有效，但默认推理配置已回收大部分榜单差距

**机构／日期／版本：AI for Altruism／Theodore O. Cochran；arXiv 12月3日 `2612.05890v1`，报告自述首版11月8日，本次按补录与评估纠正处理。建议深入阅读，纳入推理模式基线检查。** 单A40约26 GPU时，MATH-500每题四种子，比较原始／编辑权重与thinking开／关，四个预注册条件各2000回答。thinking开启原始7.8%、编辑51.2%；默认非thinking配置原始43.4%、编辑45.0%。[方法与结果](https://arxiv.org/html/2612.05890v1#S2)

非thinking原始配置回收82%的thinking开关下编辑差距；编辑thinking仍领先7.85点，90%区间5.79–9.91，超过预注册5点差异界限，但生成词元21,671对3,702，约5.9倍。**剩余7.85点同时混合模式、温度、top-p、长度限制，不能单独归因权重编辑**；非thinking内编辑效果1.60点在预设等效范围内。只覆盖一个已公开编辑和MATH-500，不能否定其他任务或修复循环的机制价值，词元数也不是直接算力成本。作者发布输出／注册材料，本轮未再次执行其代码。[§3–6](https://arxiv.org/html/2612.05890v1#S3)

### 30次小模型RLVR对照：格式、提示词与种子足以掩盖训练退化

**机构／日期／版本：Louisville／Yongsheng Lian；12月2日19:40 UTC，`2612.04560v1`，回溯补录。建议深入阅读并采用其评估拆分。** 固定Qwen2.5-1.5B-Instruct、Countdown数据、0.9正确性+0.1格式奖励，PPO／GRPO／加宽上裁剪三种方法各十种子、300步；后者关闭动态采样和超长塑形，**并非完整DAPO算法比较**。同方法终点相差最高52点，未建立方法间显著优势。[§3–4](https://arxiv.org/html/2612.04560v1#S4)

GSM8K严格格式评分从33.3%到53.8–63.3%，灵活抽取正确答案则67.4–70.7%，低于基座72.8%；对基座仅加格式指令也能让严格得分约涨25点。早缩短检查点在常规提示词下与其他检查点接近，在训练wrapper下差距扩大；部分敏感性基座已有。22／30终点在64次采样内解决的MATH-500题少于五次基座采样的最低值，**五次范围不是置信区间，训练终点仅采样一次，也不证明能力被删除**。实践应同时报格式／正确性、训练／标准prompt、多种子及有限预算覆盖率，不能只看pass@1和熵。[§5–6](https://arxiv.org/html/2612.04560v1#S5)

### 顺序停止规则补查：统计证书认证输出众数，不能认证答案正确

**机构／日期／版本：Terence D. Agbeyegbe、Toneukarin G. Agbeyegbe；12月2日15:42 UTC，`2612.04034v1`，续查昨日未完成项。建议深入阅读适用假设，继续观察实现与难题实验。** 把Beta混合和分尺度下注过程用于随数据停止的检验，在规定零假设下控制第一类错误。形式保证适用于条件独立抽样的自洽投票及跨独立上下文的PaTH统计，**不直接覆盖同一推理链或单输入内相关证据**。[§1.1、§3–6](https://arxiv.org/html/2612.04034v1#S3)

Claude Haiku4.5、温度1、60道GSM8K、每题40样本，二者都认证59题，其中一题众数仍错；Beta平均7.2次决定性投票、分尺度方法10.1次。几乎一致的答案使它主要是可运行性示例，未测试弱信号难题；渐近速率更好不保证有限样本更快。PaTH实验使用随机未训练权重，跨上下文功效0.994不能写成训练模型准确率或逐请求停止保证。脚本和回答日志声明可索取、拟公开，尚未确认公开工件；采用前应固定候选选择、独立性和多重比较协议。[§6.5–7](https://arxiv.org/html/2612.04034v1#S6.SS5)

<a id="coverage"></a>
## 覆盖、补录与更正

本期按技术问题组织 **76个分析组、176个稳定版本事件**；事件不是独立新闻数，同一机制可能包含多个PR。筛选不设数量配额；尚未审完的候选明确留查，未按标题一律判低价值。主台账保存 **1128条来源检查记录**（包含失败和重试），计数不等于成功或完整覆盖。

| 实际检查范围 | 本轮结果与未完成部分 |
|---|---|
| 模型/厂商官方研究站、HF模型/数据集卡、许可与代码 | 原有175官网入口及207组织×模型/数据集目录共414次批量请求失败（共589次），代理拒绝连接，禁代理探测也超时；通过Web与GitHub连接器定点核Qwen、OpenEuroLLM、Anthropic、Microsoft、BFL等。共687条检查记录，收录6组/9事件；不能据此声称未恢复厂商没有发布。模型/数据集全局更新目录与缺失退火数据留查。 |
| arXiv及正式学术入口 | 打开10类new目录与选中原文，13篇固定版本选读、12篇入正文（100条检查记录）；目录条目有跨类重复，未建机器完整枚举，不能沿用昨日目录数冒充本轮覆盖。API/直连失败、替换版本与OpenReview/会议旧缺口保留；Lead into Gold的日期/摘要冲突未解，不写确定新指标。 |
| 六个重点工业仓库及扩展训练/服务库 | 10仓17页1138条默认分支commit、主窗276条；65PR原始元数据及950份完整文件patch，收录64 merged PR和2正式发行。915个扣除已报版本的候选留查。六核心均有本轮检查；DeepSpeed/OpenRLHF等扩展入口本轮不具完整语义覆盖，继续继承旧缺口。默认分支列表不是完整merged_at历史扫描。 |
| 硬件、编译器、通信和运行时 | 26仓39页、2095条默认分支commit，主窗526条；75PR/1398文件及21固定commit原文保存，选择82主干事件，加4发行/3官方技术解读。NVIDIA/AMD/Intel/昇腾/TPU/Neuron入口经Web打开，但昇腾公告只有JS壳、Neuron/TPU仅入口和选择项，不能写完整组件覆盖；CPTC38页PDF待核。Apple/MLX、NCCL/RCCL等有目录检查，无符合本期已核门槛者不填条目。 |

**补录与日期：**FLUNG、TRIP、DStreamer、NoteTaker等arXiv版本在12月3日提交、12月4日列表出现，正文保留提交日；SealKV为12月1日回溯补录。GARL为12月4日新官方解读、原v3在10月30日，CPTC原论文11月17日，不写当天算法首发。Prelude首发时间未可靠核定，按本轮发现补录；MAI Transcribe2.5、Nex规格按各自12月3/2日补录。顺序停止论文续查昨日待审项，单项核完不关闭更大来源区间。

**更正与验证边界：**TE#3759已于12月2日合入，旧PR未来式及此前“未合入”观察已过时，本期按API更正；TE3.0发行仍未核到。SGL1.0发布日期晚于其tag日期；cuDNN Frontend发布工件tag与公告指定源码分开固定。Prelude35目标语言与首阶段36种语言数据口径分开，第三方语料权利不能由数据打包许可覆盖。FlashInfer核微基准、服务和GPQA的软件/去噪配置、历史性能和最终修订验证均经交叉复核。原日报保留历史记录，本期只给新增证据与纠正，不重写旧档。

**尚未覆盖区间：**本轮[2026-12-01T00:57:05Z, 2026-12-05T00:58:16Z]的失败入口、未审目录/候选已逐源写入`.monitor`，下一轮继续补查；历史3733组pending原样保留。全域完整语义水位仍为空，不以日报截止替代来源完成水位。本轮新增41组待查；本地归档、GitHub同步分别记账，上传状态以独立回读回执为准。

本地复核材料位于固定归档下`.monitor/research-2026-12-05/`，含逐源ledger、固定事件、失败/候选、原始API或Web快照及独立复核记录。未改写llm-knowledge的wiki。
