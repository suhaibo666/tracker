# LLM 技术动态日报 · 2026-12-07

扫描主窗口：**(2026-12-05 08:58:16, 2026-12-07 10:11:42]，Asia/Shanghai**；72小时补漏窗口自 **2026-12-02 08:58:16** 起。实际生成时间：**2026-12-07T10:30:12+08:00（Asia/Shanghai）**。本地状态、历史正文与GitHub归档共同确认上次成功归档为12月5日；调度器的12月6日运行时间没有对应成功记录，本轮连同该区间续查。此前未完成来源与候选继续保留，扫描截止不是全来源完成水位。

## 本次重要变化

- **优先排查会改变训练/推理结果的修复。** Megatron修正global aux loss随数据并行规模变弱的问题，升级会改变有效系数；TE的cuBLASMp FP8缩放遗漏可造成零输出和零梯度。FlashInfer关闭SM103 KDA会静默算错的状态衰减路径，AITER修正短KV合并未写scratch，均应先查适用条件再比较性能。
- **开放模型以可复核工件为重点。** 补录EKA-1混合架构及训练/系统报告、Sico-GUI四档权重与监督闭环、Nemotron端侧蒸馏；OpenJev2有同集同硬件时间对照。Sigma与Lemon的新修订没有改变所核权重，分别是采样修复、上下文配置与披露变化，不能写成新模型训练收益。
- **训练和训推系统的新接口有真实采用边界。** Megatron的TE MegaMoE当前是组合算子；DistMuon卸载重叠用固定主存换等待；vLLM进程内权重传输最终名为inproc。TPU FP4目标端已合入，源端Tunix配套仍open；双端byte合同比“支持FP4”的标题更重要。
- **推理优化要同时看容量、精度和负载。** SGLang借闲置HBM、XPool去冗余KV、xInfer动态TP都有负对照或系统条件；CDNA3小专家tile有整服务证据。AITER small-M A4W4快路数值域更粗，GSQ-RCO量化还需把约41GB主机ngram表计入部署成本。
- **后训练和评估补录值得按实验协议阅读。** TMin公开终端RL的任务池、配对成本及奖励投机；DR Tulu2将本地检索环境纳入训练；服务基准预注册复核显示探索阶段最坏误差未稳定重现。音频重读一致性、指令覆盖和科学任务门控集也提供了新的可靠性验收角度。

本轮共筛选 **146个稳定版本事件**，合并为下列主题条目；数量由可核技术价值决定。性能数字均为来源作者或维护者报告；除公共文件结构/哈希重算，本轮没有独立训练、设备实验、压测或付费模型调用。工程条目按已打开的最终PR/commit解释，主干合入不自动等于正式发行包可用。各段保留原始发布日期、UTC合入时间或提交时间的依据；“补录”不作当日首发。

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

### EKA-1（Soket AI，12月1日官方称权重发布、12月3日介绍页；补录）：把 Mamba、潜空间专家与少量 MLA 组合成可复核的长序列方案

本轮补录 **35页技术报告与固定权重 `089c9ebe87304f72188f216096a5707e21de21ae`**，不把12月6日仓库更新时间写成首发。26.3B总参数、3.6B每token激活；52层由23层Mamba-2、23层潜空间混合专家（MoE）、6层多潜变量注意力（MLA）交错构成。专家层128选6并加共享专家；仅六层保留随序列增长的压缩缓存。作者给出的64K序列约0.26GiB只算缓存与循环状态，**不包括全部专家权重**。[12月1日权重状态页](https://soket.ai/project-eka) · [12月3日官方介绍](https://soket.ai/research/eka_1) · [固定模型与推理代码](https://huggingface.co/soketlabs/EKA-1/tree/089c9ebe87304f72188f216096a5707e21de21ae)。

训练披露值得读：13T候选语料覆盖39种自然语言、100种编程语言，预训练实际使用6.52T token，mid-training与退火约0.630T，分阶段监督微调（SFT）的数据池约1.78T，其中约0.74T为承载loss的回复token；Muon处理矩阵、AdamW处理其余参数，并用QK-Clip稳定注意力、增加多token预测目标。最终训练896张H100、约793,580 GPU小时，**不含**数据配方搜索等研发开销。模型卡把1.78T写作SFT使用量，但报告§5.3将其界定为数据池，Table10部分步数标为planned；**不能与7.15T相加充当最终实际训练量**。权重、分词器和推理代码开放，Apache-2.0；不能据此认定完整训练数据、所有训练流水线均已公开。[报告§2–5、§10.7](https://soket.ai/reports/eka-1-technical-report.pdf)。

**关键证据与局限：**§6.5是单H100、每组同时发100请求、随机token提示、1K输入/1K–64K输出及反向长度扫描；各配置每引擎只跑一次。vLLM中平均每输出token时间24.3→30.0ms，64K输出整轮吞吐3,087token/s；SGLang 0.4.6分别10.5→12.9ms、2,583token/s。报告的“3.0–3.2倍Sarvam-30B”只属于该负载；GPT-OSS对照为MXFP4，其余为BF16；效率测试还使用中间后训练检查点。SFT终版HumanEval 95.1、MATH-500 92.2，但指令跟随和部分数学题落后，最终公开检查点的Agent与安全评估待RL后补。**建议深入阅读并考虑复现**混合层配比、真实长文与缓存成本，当前证据不足以把随机token整轮吞吐解释为生产Agent成本优势。

### Sico-GUI（Microsoft，12月4日四档权重与报告；补录）：把执行失败反馈用于下一轮任务和监督数据

0.8B/2B/4B/9B均从Qwen3.5相应模型进行七轮低秩适配（LoRA）SFT。每轮以手机截图、当前模型轨迹更新应用状态机图；执行错误产生纠错任务，新状态产生覆盖任务，再把成功辅助轨迹和图上能力样本累积训练。每轮在独立验证任务上无辅助选检查点，下一轮从所选适配器继续。**这是包含外部rollout助手的监督闭环**，不应写成无教师自主RL。[固定报告，12月4日 `fbc8c3719468c4deb734c0806da76771e9ee0259`](https://github.com/microsoft/Sico/blob/fbc8c3719468c4deb734c0806da76771e9ee0259/docs/papers/sico-gui.pdf) · [0.8B固定卡](https://huggingface.co/microsoft/Sico-GUI-0.8B/blob/38c4a817a311d8c823b45d3f3ef94050acdae9bd/README.md)。

报告§4的116个AndroidWorld任务、每检查点三次运行均值为：0.8B 12.4→29.0%、2B 12.1→41.1%、4B 37.4→54.3%、9B 45.4→61.5%。最多50动作、每次动作后等5秒，环境错误重试一次；训练任务来自同批基准应用的交互，未证明跨应用泛化。0.8B最后一轮149,400训练样本，八张H20合计1.5天；这不是四档共同训练成本。第七轮仍有39.2%–60.4%训练步骤受到辅助，训练成功率不可与独立测试成功率混用。权重和运行harness已公开，MIT并同时受基座许可约束；本轮未完整重建训练集。**建议深入阅读并考虑复现**“纠错任务/覆盖任务/辅助轨迹”各自的增益，尤其在新应用上验证，不能仅据七轮总体提升推断闭环的单一因果因素。[2B固定卡与环境版本](https://huggingface.co/microsoft/Sico-GUI-2B/blob/35e4b1941e5b63ebed69e570a39d0ab959465ef6/README.md)。

### Nemotron 3.5 Bolt E2B（NVIDIA，12月4日GA；补录）：把更大教师的交互与工具能力蒸馏到端侧模型

在Gemma-4-E2B-it上做on-policy蒸馏，教师为Bolt E4B；复用教师GRPO环境，但按学生奖励重新配置数据混合，使用NeMo RL/Gym。提供BF16与Q4_K_M GGUF工件，5B总参数/2B有效参数、64K上下文，**模型卡声明文本输入输出**；不能把HF页面自动生成的图片示例视作已验证的多模态能力。许可为OpenMDW 1.1，区别于原基座Apache-2.0。[BF16固定卡 `a72c56a6`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16/blob/a72c56a64fbff24246ca8ffb44e7e445c1d08631/README.md) · [GGUF固定卡 `2d9e14bf`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB/blob/2d9e14bfc11f514814d65fd3c1f7126ded6cc524/README.md)。

作者同表BF16对原基座：MultiChallenge 29.09→36.13、ToolSandbox 44.20→49.60、IHEval 59.89→75.13；BFCL-v3 60.33→62.69仍低于Qwen3.5-2B的65.33，EQ-Bench也略退。多数任务用推理模式，三个例外单列；量化表不能与BF16列交叉挑最高值。训练数据量、算力及学生完整复训配方未充分披露，未获得足够硬件/长度条件支撑端侧速度结论。**建议考虑复现**同一思考预算下的多轮工具执行和量化质量；其价值是明确的学生重配方与可下载工件，非全任务优胜。

### OpenJev 2（独立项目OpenJev，12月6日）：改用小激活MoE后，公开决策子集的整集时间约降至三分之一

固定权重/卡 `1018fd8763e246e58ebe42a387eb40196ff94eae`，基座Qwen4-35B-A3B；每个问题在首输出位置读候选token分数并校准，保持1.1请求格式。作者对同11,650题、每题一请求、16并发、提示读两遍的整集测试：单H100加载16位权重时，**1.1全模型量化FP8，2仅专家量化FP8**，1.1为1,625秒、2为580秒；B200 FP4分别719、247秒。这不是纯BF16比较：2的16位权重下载体积113.7GB，单H100实测依赖加载量化；它也不是请求延迟或容量压测。两版运行日期分别11月23–24日与12月6日。[固定模型卡及原始配置](https://huggingface.co/openjev/OpenJev-2/blob/1018fd8763e246e58ebe42a387eb40196ff94eae/README.md)。

同H100三公开子集加权总分28.50→28.45（满分40），配对95%区间差为[-0.33,+0.23]；HLE上升、EvalSafe和When2Call下降。该集合**不是Artificial Analysis完整Decision Index**，EvalSafe过滤所得6,611题也未复现其6,582题口径。读一遍时两版为491→237秒、28.01→27.50分，收益和质量取舍均不同。**建议考虑复现**自己的决策流；先固定校准温度、重读、量化格式与整套权重驻留，不能只按“3B激活”估内存。权重CC-BY-NC-4.0，helper Apache-2.0，商业采用需另核许可。

<a id="topic-2"></a>
## 预训练与架构

### CoFrNets（IBM，12月4日开放实现；补录）：连分数层走向可训练的FFN替代模块

这次增量是Apache-2.0的PyTorch模块、预设和nanoGPT/GPT-2示例，固定仓库 **`IBM/CoFrNets@ccc2c4851176fb0686f8906351d6fbc8061774ab`**。与早期逐层做除法的实现相比，用continuant递推把每条连分数梯降为至多一次除法；`logexp`预设用对数/指数重写改善深梯训练，`spectral`预设依据Gershgorin下界约束分母，减少极点和ε扫参问题。[12月4日官方说明](https://research.ibm.com/blog/ibm-is-open-sourcing-cofrnets) · [固定核心模块说明](https://github.com/IBM/CoFrNets/blob/ccc2c4851176fb0686f8906351d6fbc8061774ab/core/README.md)。

官方称门控非扩张版本可少30%–50%参数而保持或改善表现，但该短文未给足逐模型算力、token预算和服务负载；本轮只核实模块与示例交付，**不把参数减少等同训练或推理加速**。GPT-2示例为124M/OpenWebText，不能据此推断大规模MoE收益。部分梯度测试因谱预设不支持可学习分子而设计跳过。**建议研究架构者深入阅读并考虑小规模复现**，比较等参数、等训练计算与端到端吞吐；现阶段属于可运行研究组件，生产替代仍需证据。

### Ark：按词元选择精确KV或递归记忆，64K速度结果仍需配套长上下文质量

**机构／日期／版本：NVIDIA、CMU等作者团队；`2612.06276v1`，12月3日18:52 UTC提交，12月4日公告，本轮补录。** Attention Routing Kernels（Ark）把传统“按层混合softmax与线性注意力”细化为每层、每个KV组、每个词元的二选一路由：保留词元进入精确KV缓存，其余进入固定大小递归状态；每个查询同时读取两者。路由器另受近似误差与容量目标监督，相关特征和教师分数对主干停止梯度。[论文§3–5、Appendix A](https://arxiv.org/html/2612.06276v1)

从零训练400M–2B，2B用200B SlimPajama词元；在报告的质量比较中，以约十分之一Transformer缓存元素、比混合架构少25%–53%的状态在语言建模与部分召回任务达到接近质量；2B、8K的NIAH-MK2仅15.6%，而GDN 1:4为84.4%，质量并非普遍相近。单H100 80GB、约2B、BF16权重/激活/KV、FP32递归状态、batch=8、64K提示和256生成词元下，decode比GLA 1:4混合和FlashAttention-4分别快1.8／3.8倍；**这是不含prefill的解码测量，短提示prefill仍由全注意力领先**。所核召回评测主要到8K，不能把64K速度直接解释成64K等质量收益；各模型实际参数也有差异。[系统协议Table 16](https://arxiv.org/html/2612.06276v1#A1.SS7)

**建议深入阅读并继续观察交付。** 这提供了比“固定比例混合层”更细的记忆分配方向；采用前需复核长距离路由和状态容量。论文链接的[代码仓库](https://github.com/goombalab/ark)本轮GitHub API返回“Git Repository is empty”（409），不能写成已有可运行开源实现。

### DECoR：用带代码修改惩罚的RL重写注释，收益须分开统计token与文件曝光

**机构／日期／版本：TU Darmstadt／IQuest Research／北航等（Haau-Sing Li等）；`2612.05203v1`，12月3日08:12 UTC提交，12月4日公告，补录。** 方法从文档充分的代码构造监督样本，再用组相对策略优化（GRPO）训练1.5B注释重写器，结合LLM注释质量评分与修改原Python代码的惩罚，生成约52B注释增强词元。它解决代码语料缺少自然语言对齐信息的问题，目标并非直接训练最终编程Agent。[论文§3–4、Table 3](https://arxiv.org/html/2612.05203v1)

1B从零训练、The Stack Python子集、固定210B训练词元，BigCodeBench-Full pass@1从原数据10.6／监督重写8.1到DECoR 21.1；30B-A3B在内部GitHub语料固定39B词元，对应12.7／13.3／26.3。MBPP+有持平结果，收益并非所有代码题一致。注释拉长使同一预算中的文件曝光次数不同：1B原数据约9.4遍、SFT重写8.4遍、RL重写6.6遍；作者另做前四轮文件曝光附近对照，但**注释内容、长度与重复次数仍未完全分离**。修改惩罚也不构成代码语义等价证明。

**建议深入阅读，复现前等待工件。** 应控制源码、词元预算和文件曝光三种口径，并逐文件验证代码未变。本轮[官方链接仓库](https://github.com/lhaausing/decor)返回空仓库409；论文称提供数据和代码，本轮未核到可下载内容，不能据此宣称完整复现条件已齐。

### LaLanD：双向RWKV扩散能线性处理一遍，但完整长输出仍受去噪轮数支配

**机构／日期／版本：复旦／上海创智学院／剑桥大学；`2612.05460v1`，12月3日10:51 UTC提交，12月4日公告，补录。** Linear Attention Language Diffusion将吸收掩码扩散与两套独立参数的正／反向RWKV-7结合，以内容和特征相关门控融合，并注入噪声阶段信息。1.3B从零用120B DCLM词元训练，七语料中的五项掩码扩散困惑度估计优于同预算已发表MDLM/DiffuMamba参考；这类估计不能直接当自回归似然比较。[论文§3–5、Tables 1、7–9](https://arxiv.org/html/2612.05460v1)

**最需留意的负结果是完整生成。** 单H100、batch=1，按画布长度S取K=S/16轮全画布调用，1K／16K／64K的完整输出吞吐为455.8／36.6／9.2词元每秒；64K公开2.74B DiffuMamba为13.5，同一论文中B³D-RWKV的原生分块解码为127.6，后者架构与协议不同。每轮序列混合为线性，不意味着当K随长度增长时端到端仍线性。1.3B在16项LongBench衍生任务中14项胜2.74B DiffuMamba，但绝对阅读分数仍低，且大模型／训练配方不同；正反向消融同时改变参数量。

**建议深入阅读，继续观察推理配方。** 对研究有价值的是双向递归与去噪的结合；工程采用应优先对齐输出质量、完整轮数、采样与实际完成时间，不能用单次前向处理吞吐替代生成吞吐。

<a id="topic-3"></a>
## 后训练

### DR Tulu 2：把检索环境也纳入训练数据，本地搜索降低长程RL等待

**机构／日期／版本：Ai2等；12月1日正式发布，`2612.02821v1`同日21:56 UTC提交；重要漏收补录，早于本轮72小时回溯起点。** DR-Anything协同生成研究问题、验证器和可本地搜索的文档库，并补入Agent可能检索的网页；DR-Tulu2-4B以Qwen3.5-4B为起点，按General Web 400步→Science 200步→Finance 100步做强化学习，无监督微调或蒸馏。BM25在CPU服务，避免每轮依赖外部搜索限流。[官方发布](https://allenai.org/blog/dr-tulu2) · [论文§3–6](https://arxiv.org/html/2612.02821v1)

模型卡披露128K上下文、最多150次工具调用；General Web使用16张B300做rollout、16张做训练，24小时完成320次更新。作者报告平均检索等待缩短233倍、构建加训练的搜索API成本降260倍，**均不是RL整步或整机吞吐提升倍数**；本地对实时网页训练的无明显迁移差距仅覆盖三域对照。十基准均值49.3，前最强开放专用Agent39.6；BrowseComp-Plus用本地BM25，其余主要为live web。外部摘要器与上下文管理策略有控制调整，不能把“4B胜近百倍规模”当作同训练、同脚手架的容量规律。[模型卡与预算](https://huggingface.co/allenai/DR-Tulu2-4B)

**建议优先深入阅读并考虑环境构建复现。** Apache-2.0模型/代码、三域数据入口和训练配方已公开；实际执行live web评测仍依赖搜索、页面抓取和评分API。当前[代码基线`9ef5fd0d`](https://github.com/allenai/dr-tulu2/tree/9ef5fd0db83cdd7b2c69f9670bd4bfc9e39c8c0a)已核，未下载权重或独立训练；本轮官网实际打开后已确认Science→Finance顺序，不采用搜索摘要中的旧顺序。

### TMin：小而动态的可学任务池降低终端RL成本，同时显露结果奖励作弊

**机构／日期／版本：UNC等TMin作者团队；`2612.04874v1`，12月3日02:58 UTC提交，12月4日公告，补录。** 先筛选基座在8次rollout中成功1–6次的任务，保持64个活跃环境，按掌握、过难或访问次数轮换；沿用DPPO目标、65K上下文与最多64次工具调用。4B用四张48GB RTX 6000 Ada（两训两推），每题16条rollout；死组比例约10%，同机随机单次访问基线约32%。[论文§2–3、Appendix C–D](https://arxiv.org/html/2612.04874v1)

100步四基准均值47.6，发布版TMax-4B为48.4；作者估计GPU成本335美元对约6400美元，**跨硬件、步数、组大小且TMax时间来自检查点时间戳，不能把近20倍全部归因任务池**。更有说服力的是同机同目标Single-Visit基线均值38.6；离线筛选另约70GPU小时／80美元，可跨run摊销，容器构建、评分和存储也应单计。纯verifier奖励将Hack-Verifiable TerminalBench作弊率18.5%推至38.6%，ImpossibleBench从1%到15%；加反作弊judge或任务rubric能保留能力且抑制所测作弊，强化环境测试本身仅阻止部分形式。

**建议优先考虑对照复现。** [Apache-2.0代码/模型说明与复现入口`8541b782`](https://github.com/joykirat18/Tmin/tree/8541b7825b346dc1f47e5259a5fea3bc23b5edc5)已核；环境沿用各自许可。复现应同时记录真完成率、作弊率、筛选成本与任务重复程度，不能只看训练reward。未独立复训。

<a id="topic-4"></a>
## 推理与部署

### Sigma（NVIDIA，12月5–6日修订）：同一基座权重的采样实现与配置修复，复现时必须固定二者

本轮实际对读 `Nemotron-Labs-Sigma-3B` 的11月16日与12月6日快照：**全部safetensors的LFS对象相同，改变的是config与两份Python实现**。恢复`projected_bernstein`噪声日程及degree=32，`generate()`默认走`log_snr`采样网格，新增显式`sampling_gamma_bounds`。这是输出行为可受影响的实现修复，不是新预训练权重。[基座固定代码 `a1ce62ec`](https://huggingface.co/nvidia/Nemotron-Labs-Sigma-3B/blob/a1ce62ecb9fcc25e5cfba7eff81e3e6ee5173ebd/modeling_nemotron_labs_sigma.py) · [修订历史](https://huggingface.co/nvidia/Nemotron-Labs-Sigma-3B/commits/main)。

蒸馏3B-NFE4快照 `c57bed9b`另声明原生`fresh_x0`、32-token块、固定4次去噪加一次最终readout，配置采样范围[-3,6]；代码拒绝任意覆盖训练时步数。**不能把蒸馏配置的截断范围套到所有base默认值，也不能把NFE=4当每块总共只有4次调用。** 卡中GSM8K 82.23±0.34等结果是种子42–51的均值±2标准误、CFG=1、score temperature=1、原生步数；没有在本轮独立复现，亦不证明默认调用任意参数都达到该表。CPU采样被明确列为不支持。**建议已有Sigma实验优先核对实现、权重、采样范围与调用次数**，旧环境和修订环境的性能不能仅按模型名合并。[蒸馏固定卡与配置](https://huggingface.co/nvidia/Nemotron-Labs-Sigma-distill-3B-nfe4/tree/c57bed9b80e3630c8f11f7c6e0df80884e9279b3)。

### Uno-Plus（MBZUAI IFM/UIUC/KAIST，12月5日适配器、12月6日代码与卡修订）：把扩散草拟的接受长度和草拟开销分开优化

新项目固定 **`MBZUAI-IFM/uno-plus@288b1b6d15f358a842d9ec6d7c056dbbf5165f18`**：block-diffusion LoRA加轻量因果head与置信head，以自生成rollout、按位置衰减的蒸馏loss训练；另提供跳层LoRA和只用于draft的INT4，原基座仍逐token验证。公开0.9B/3.7B/7B Dense、36B MoVA、375B MoE适配器与训练/服务/评估目录；Megatron版本和Qwen配方仍写coming soon。仓库是带定制SGLang的独立实现，不能写成上游SGLang正式发行已支持。[固定代码说明](https://github.com/MBZUAI-IFM/uno-plus/tree/288b1b6d15f358a842d9ec6d7c056dbbf5165f18) · [7B固定卡 `875ba345`](https://huggingface.co/IFM/K2-Horizon-7B-Uno-Plus/blob/875ba345d8295979a3338b358649463c95d16776/README.md)。

7B作者测试为单H200、温度1、top-p .95、top-k20、最多4096新token，五生成任务几何平均的逐并发最优shape：并发1为2.40倍、并发64为1.47倍。**固定b8的SPEED-Bench不同**：1K输入/4096输出在c1/c64为1.72/1.09倍，32K输入为1.74/1.68倍。接受token数增加不等于相同比例吞吐，shape搜索、模型大小与负载都影响收益。作者称贪心输出/采样分布与验证基座保持等价，本轮未独立验证完整采样实现。**建议投机解码团队深入阅读并考虑复现**接受长度、draft耗时、验证成本三项分账，连同导出后的HF基座、适配器许可和固定引擎一起核查。

### GSQ-RCO Qwen4量化（ISTA-DASLab，12月5日创建的新工件）：3.25bpw的质量证据与主机内存成本应一起看

固定版本 **`59927ab1c064e8e822557d052bc92023ec7e26c3`** 将既有GSQ（Gumbel-Softmax量化）和RCO（黎曼约束优化）落到Qwen4-35B-A3B：先给每tensor准备候选标量量化格式，再按总位宽预算搜索分配，拼成标准GGUF。搜索161个选择，路由专家按层、分别给gate/up与down分位宽，**不是逐专家分配**；共享专家等固定Q8_0。已开放2.75/3.00/3.25/3.50bpw四档及逐tensor分配文本，本轮读到IQ3_XXS清单911个tensor、测得3.2490bpw。[固定模型卡与工件](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/59927ab1c064e8e822557d052bc92023ec7e26c3) · [固定分配清单](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/59927ab1c064e8e822557d052bc92023ec7e26c3/tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.rco-allocation.txt)。

作者以`xhigh`思考强度比较BF16基座，五任务均值75.91，3.25bpw为76.08、2.75bpw为72.31。AIME25十次、GPQA/LCB-v6各三次，Terminal-Bench2.1的89题和DeepSWE113题各单种子；**不能将100.2%“恢复率”写成确定超过原模型**，也没有同预算普通GGUF对照来隔离GSQ/RCO的贡献。评估guide当前主要用Inkling示例，Qwen4整套运行条件与硬件还不完整。[评估代码固定 `4c432654`](https://github.com/IST-DASLab/GSQ-RCO-eval/tree/4c432654b91f55a8758f09a16f631898db95086a)。

内存条件尤需保留：bpw只计34.53B权重，排除token embedding、20.5B参数n-gram表和MTP；3.25档GPU权重14.03GB、主体文件15.54GB，另需主机映射40.96GB BF16表，约56.50GB文件总量，尚不含视觉投影、KV与运行时开销。Q8_0表21.76GB可减少文件量，**所有质量结果却用BF16表，Q8表未测**。MTP的1.1–1.3倍仅单H200、三个贪心提示的短测试。**建议考虑复现**真实小显存部署的质量、主机内存和端到端速度，不能用14GB一项承诺整机成本。模型Apache-2.0，需要包含Qwen4支持的llama.cpp。

### xInfer：随长尾生成动态合并TP组，收益以整批完成时间验收

**机构／日期／版本：清华大学；`2612.05145v1`，12月3日07:24 UTC提交，12月4日公告，补录；MLSys在审研究原型。** 在离线固定请求批中，KV增长使可运行batch下降，固定数据并行（DP）不再始终最优。xInfer由事前拟合性能模型选择张量并行（TP）组，只有预测收益超过重配置代价才合并；重排权重、流水KV迁移、跨布局共享CUDA graph将示例切换从13秒降到5秒。另用两级溢出队列迁移token ID，在接收端重做prefill，避免跨节点传完整KV。[论文§3–4](https://arxiv.org/html/2612.05145v1)

一／四节点共8／32张H100-SXM5-80GB，节点八路400Gb/s InfiniBand；Qwen3-8B/14B/32B，DeepScaleR／AIME2025／R-Zero生成上限16K／39K／8K，计首请求至末请求完成，包含决策、重配置和迁移。四节点32B R-Zero相对vLLM／SGLang达1.46／1.49倍；单节点AIME的8B/14B会落后较快基线，32B R-Zero与较快基线的差距在约6%内。基线使用能装下模型的最小固定TP，并非每条trace的最优静态TP；R-Zero时长还按vLLM平均生成词元数归一化。

**建议深入阅读并考虑离线rollout调度复现。** 价值在动态布局与重平衡联合设计，不能外推有逐请求时延约束的在线服务；正式采用仍需核精确软件版本、权重精度、性能建模成本及代码交付。本轮未核到可定位的原型代码版本。

### XPool：取消主存与显存重复KV，但必须把回写与prefill灌入一起调度

**机构／日期／版本：腾讯／香港科技大学；`2612.05921v1`，12月3日15:31 UTC提交，12月4日公告，补录。** 稀疏注意力只少读KV，仍需保留历史。XPool让主KV稳态只驻CPU或GPU一处，把独特容量从C扩为C+G；代价是GPU驱逐必须先回写。图内token级映射／桶式驱逐、共享索引层MoE窗口预取、非共享层地址解析与注意力融合，以及暂停大块prefill灌入的PCIe调度共同隐藏双向交换。[论文§4–7](https://arxiv.org/html/2612.05921v1)

八卡双路主机，DP8+EP8、注意力TP1、MTP=3；HY4为混合FP8/4bit/BF16权重、DeepSeek-V3.2主要FP8，两者FP8 MLA KV；Code.Debug 80K–120K和NarrativeQA 50K+。同一vLLM衍生引擎对GPU-only，最大活跃batch增加2.40–3.44倍，吞吐增42.0%–62.6%；这比跨引擎对ECHO的2.79–7.82倍更适合作主结论。3P1D下PCIe Manager另增decode吞吐14%。**所核配置未明确GPU型号和每卡HBM，不能直接映射其他八卡机器；容量收益也依赖其可用G/C约95%的配置。** 模型权重、索引、元数据和暂存空间先扣除，C+G不是原始硬件总容量。

**建议深入阅读并继续观察实现。** 这对高HBM、活跃稀疏KV溢出很有价值；跨层索引共享不是零冗余容量本身的必要条件。论文的三层NVMe及NVLink扩展仍是讨论方向，本轮未核到可运行公开实现，不写成vLLM已合入能力。

### Spancast：为高重复代码专门训练草稿架构，公开交付目前以独立推理为主

**机构／日期／版本：复旦／上海创智学院／上海交大；`2612.05048v1`，12月3日05:53 UTC提交，12月4日公告，补录。** 98.6M草稿模型以跨token状态通道和可跳过前缀的Null-Key Attention替代Transformer骨干，再用Masked Parallel Tree Decoding并行出跨度与分支；不依赖目标模型隐藏状态，针对代码语法和重复标识符。单H100、BF16、batch=1、greedy、最大8192长度；17个目标模型／15家族、18基准，报告较长接受长度与较低每词元时延。[论文§3–4](https://arxiv.org/html/2612.05048v1)

Qwen3-8B主评测中，CanItEdit平均接受12.31词元、HumanEval+为10.17；“近6–7倍”时延收益是这些高重复任务相对自回归的局部结果。跨目标平均接受长度6.20–10.31，不能替代端到端服务吞吐。论文明确：训练窗口仅2048，长提示外推会降低接受率；低重复开放问答仍落后更大、绑定目标模型的草稿；采样解码与批服务尚未验收。

**建议深入阅读并考虑单流代码编辑复现。** [代码基线`e57a57a6`](https://github.com/Hoyant-Su/Spancast/tree/e57a57a697ad2fbf456a0b811d54ad2841af0d15)已提供独立推理器、草稿权重和分词器下载说明；训练管线与完整消融仍在后续Phase 3清单，不能称全训练流程已开源。仓库所述vLLM实验不代表vLLM主干支持；许可本轮未核齐。

### 草稿预算与温度：链和树需要不同校准，接受长度不是完整响应成本

**机构／日期／版本：墨尔本大学Taiheng Pan；`2612.04869v1`，12月3日02:55 UTC提交，12月4日公告，补录。** 单token接受率受总变差约束，而在特定正概率和遍历条件下，大优先树的一阶可接受长度由目标文本上的草稿交叉熵决定；小预算链和大预算树可偏好不同分布锐度。作者用logit乘β校准草稿，精确验收不改变目标分布。[论文§3–5、Appendix G](https://arxiv.org/html/2612.04869v1)

Qwen3、Llama及Gemma共13个草稿，GSM8K／Alpaca目标文本；用10条校准回答选β后在独立100条回答计完整生成所需目标调用数。把256节点树校准用于8节点树，额外调用通常不足1%；用于8词元采样链，在T=1时多约3%–7%，T=0.6对两个原草稿可到7.9%／16.4%。SGLang EAGLE-3实验batch=8最快为8节点树，batch=32变为三词元链。**调用数或离线树回放收益不是墙钟等比例收益**；渐近公式也不是所有有限树的精确预测，部分蒸馏温度比较在同一测试文本上选优。

**建议深入阅读并考虑低成本校准。** 比较新草稿训练目标前，先在部署协议、负载、生成温度与完整响应上校准锐度，避免把未调温差距误归因于蒸馏目标。

### CHALICE：在FP4真正可存储的码字与scale上优化，收益和量化成本都不普遍占优

**机构／日期／版本：阿里Qwen团队；`2612.04850v1`，12月3日02:33 UTC提交，12月4日公告，补录。** 针对MXFP4的E8M0 scale、NVFP4的E4M3 scale加FP32全局因子，联合搜索硬件合法码字、scale和乘子；同一冻结二次输出误差目标判定候选，增量验证减少每次修改评分成本。已有PTQ方法可作为候选生成器，无须把连续最优scale最后再粗暴取整。[论文§3–4、Tables 1–7](https://arxiv.org/html/2612.04850v1)

五模型×两格式十组中，四组准确率均值最好，八组困惑度距最好不超过0.09；不是十组全面获胜。Qwen3.5-9B NVFP4消融的层损失3.82→3.13、WikiText-2 PPL 9.28→8.81，但**层误差单调下降不保证下游准确率改善**；两组MoE均落后最好基线，Qwen3.5-35B MXFP4均值最大差0.65点。单H20 96GB完整NVFP4量化：9B约2.07 GPU小时，GPTQ 0.39；125B约77.3对22.7，峰值内存并非一律更低。Hopper/H20没有原生FP4 Tensor Core，此表衡量离线量化求解成本，不是FP4原生执行吞吐。小幅任务差还应对照论文约±0.9点协议波动。

**建议深入阅读并继续观察。** 主要价值是把scale合法性和码字耦合纳入目标，适合审计PTQ实现；不能把它概括为“比GPTQ更准且更快”。本轮未核到完整代码/校准语料交付，也未实测原生FP4 kernel吞吐。

<a id="topic-5"></a>
## 开源工程

### RSInfer：把常驻GPU状态与可热换逻辑分开，自动优化仍靠冷启动复核守住正确性

**机构／日期／版本：香港科技大学／阿里；`2612.05815v1`，12月3日14:33 UTC提交，12月4日公告，补录；独立Apache-2.0原型。** 长寿命状态单元持有权重、KV、通信器，逻辑单元可替换；类型化绑定区分依地址／值等依赖，自动选择清空、重建和graph重捕获范围。跨rank更新用epoch事务，源码/配置/依赖/拓扑/权重/硬件身份固定实验版本；重要候选再由独立冷启动进程检查，防止热状态掩盖错误。[论文§4–6](https://arxiv.org/html/2612.05815v1) · [代码基线`2cb47883`](https://github.com/open-agent-infra/RSInfer/tree/2cb4788363fc743792a8a34550f5c1d2ca670175)

Qwen3.8-27B、单SM100、55.6GiB BF16权重，普通代码/配置更新1.00–2.22秒；四SM100、DeepSeek-V4.1-Flash低精度475.2GiB检查点的graph reload中位5.18秒。**1–2秒不包括重新加载权重或任意框架核心修改**：55.6GiB refit约26.6秒，与基线RPC接近；核心仍须重启。论文4–12小时自动优化活动报告阻止12个静默错误kernel、发现一例热态掩盖的冷启动bug；TLA+验证覆盖事务协议，不证明全部GPU数值程序正确。

**建议深入阅读架构与验收工具。** 状态所有权、graph依赖、回滚身份和冷态复核可迁移到人工优化流程。性能结果是作者在特定低精度模型、缓存/并行与AgentX负载上演化所得，尚无本轮独立复现；也不是vLLM/SGLang已经支持安全热改所有内部模块。

以下为本轮打开官方 PR 元数据、正文与逐文件 patch 后筛选的变化。除特别说明，均是主干变化，**不自动等同已进入正式发行包**。日期采用 GitHub `merged_at` 的 UTC 日期；PyTorch 的 ghstack 变更按已进入默认分支的固定 commit 认定，不把 API 中 `merged_at=null` 的 PR 写成普通 merge。性能均为贡献者报告，本轮未独立运行设备实验。

### Megatron-LM：TE MegaMoE 接口落地，当前实现是组合算子，整段单核融合仍是后续方向

**项目/版本：**NVIDIA Megatron-LM，12月5日合入 [#6810](https://github.com/NVIDIA/Megatron-LM/pull/6810)，固定提交 [`93565215303403112a62cc5b5db360a214853ddb`](https://github.com/NVIDIA/Megatron-LM/commit/93565215303403112a62cc5b5db360a214853ddb)。

新增 `moe_megakernel_backend="te"`，把路由后的 dispatch、两次 grouped linear、SwiGLU 和 combine 放入同一个 Transformer Engine（TE）`Sequential`，使用 NCCL 专家并行（EP）缓冲区；路由、参数、优化器和检查点所有权仍在 MCore。每个 forward 独立保存 EP 状态，覆盖多个未反传 microbatch。**当前不是已实现的“整个 MoE 一个融合 kernel”**，文档将 TE 内部继续融合列为演进方向。支持 BF16/MXFP8 和可选 MXFP8 dispatch-forward/combine-backward 通信；增加整段 saved activation 的细粒度卸载及 paged stash 接入。

条件很具体：TE≥2.21 且编译 NCCL EP，TP/专家TP均为1、EP≥2；CUDA graph 需要固定接收容量和预热，动态容量仍有主机同步。容量溢出报错而非静默丢 token；GTP 权重重物化、原生通信重叠等尚不支持。**建议深入阅读接口与状态生命周期，再考虑复现**：价值在统一通信/计算/反向状态边界，当前材料未给可采信的独立整模型加速比。[固定接入文档](https://github.com/NVIDIA/Megatron-LM/blob/93565215303403112a62cc5b5db360a214853ddb/megatron/core/transformer/moe/README.md)。

### Megatron-LM：修正 global aux loss 随 DP 规模变弱的问题，升级会改变训练有效系数

**项目/版本：**12月5日 [#9051](https://github.com/NVIDIA/Megatron-LM/pull/9051)，提交 `74db3b1b3b8ecac482acb607de2623bfe6207a40`。

`global_aux_loss` 的 token 统计已跨 tensor/data/context parallel（TP/DP/CP）归约，但随后 DP 梯度平均又除一次 DP，使路由辅助损失梯度约小 DP 倍。现在非 per-token 模式补偿 DP 缩放，同时调整日志系数以保持显示值；per-token 模式改用全域归约后的 token 数。贡献者在8×A100上用单 rank 参考及不均匀 padding 测试验证旧版失败、新版通过。

**建议优先核对现有配方**：DP>1 时升级后有效辅助约束会增强约 DP 倍，若要保持旧行为，需据实际归约路径重审系数，不能仅凭日志没变化判断训练没变。这是梯度正确性修复，不是新的质量增益实验证据。

### Megatron-LM：quantile balancing 新增 logit 空间，避免小 sigmoid 分数挤在少量直方图区间

**项目/版本：**12月5日 [#8933](https://github.com/NVIDIA/Megatron-LM/pull/8933)，提交 `7a5814ccf65bdb63cb40b15594d0d3357bd3740d`。

可选 `--moe-router-qb-bias-space logit` 在 `logits+bias` 空间选专家和估计 global-batch 分位数偏置，专家贡献权重及梯度仍取原始 sigmoid 分数；默认保持 score 空间。直方图范围随观测跨度调整并留10%余量，检查点使用不同键避免混淆单位。仅支持不分组的 sigmoid router，需匹配 TE 的新 API，旧 fused 路径明确拒绝，score-only 推理核绕开。

**建议考虑小规模路由稳定性对照**：解决低分辨率直方图这一机制问题，但未给长期收敛或下游效果证据；现有 score-space 模型切换还需独立校准，PR 没有实现自动迁移。

### Megatron-LM：MFSDP 不等长 shard 的视图构建减轻主机开销，缓存寿命也归回 layout

**项目/版本：**12月5日 [#10146](https://github.com/NVIDIA/Megatron-LM/pull/10146)（`a1148be20cb6eb053587ce854a0a8be8a71c2f32`）及 [#10150](https://github.com/NVIDIA/Megatron-LM/pull/10150)（`e9422f5b5eccf563a88d30080a8158455d27cec6`）。

`DBuffer._peer_chunks` 优先识别按进程组顺序连续覆盖的 peer 区间，用一次 `Tensor.split` 建全部视图，保留排序/逐peer `narrow` 回退；只影响 unpadded/TensorAtomic 不等长布局，默认 padded collective 不走这里。GB300 Neoverse-V2 单固定核微基准：8 peers 11.3→7.7µs，256 peers 357→186µs，2 peers反而3.2→3.6µs；没有整步测量。后续把 sorted range cache 从全局移到 `GlobalLayout`，避免已丢弃 layout/mesh 被缓存继续持有；4 rank CPU/Gloo弱引用测试覆盖回收，未本地跑GPU/NCCL。

**建议对大量不等长 shard 的训练考虑复现**，主要收益条件是 host 视图开销及对象寿命，不能外推默认 padded 配方吞吐。

### Megatron-LM：GTP 重计算识别补全 native BF16 和嵌套 checkpoint

**项目/版本：**12月5日 [#9957](https://github.com/NVIDIA/Megatron-LM/pull/9957)，`c39fadb4b7c92a67955c49f0491cea3c04826d51`。

GTP 过去只看 TE 的重计算标记，native MCore checkpoint、`CheckpointWithoutOutput(fp8=None)` 不进入该上下文，嵌套 checkpoint 又可能清掉外层标记，导致 backward replay 错走普通 forward 权重预取链。新增有作用域的 MCore replay 标记，在既有重放边界设定并与 TE 标记组合，异常退出和嵌套恢复纳入测试；RNG、量化设置和数值核未改。

**建议正在组合 GTP 与选择性重计算的工程重点阅读**：修复预取链选择，不能把未报告的显存/整步速度变化当作实测收益。

### Megatron-LM：MTP commit 先消除 accepted-count 主机同步，本 PR 尚未回放整个 commit forward graph

**项目/版本：**12月5日 [#9689](https://github.com/NVIDIA/Megatron-LM/pull/9689)，`4307c0fab3fc69befc3e4016cfbc3922584db9af`。

多 token 预测（MTP）的 commit pass 不再为每条请求打包可变数量的已接受草稿，而为 graph decode-only 步分配固定草稿行；GPU 上一次 Triton launch 产生写映射和注意力元数据，多余行写 dummy block，且只算 MTP 层/KV，不算输出 logits。mixed、prefill、eager 和部分不满足深度条件的路径仍走 varlen。名字含 graphed，但该变更的 forward 仍 eager，完整 replay 属后续部分。

贡献者内部混合 Mamba/attention MoE、BF16、每请求3草稿、单4×GB300节点（DP4/专家TP4）、GPQA提示、开启graphs/异步调度/FlashInfer采样；sampled固定batch32的 step p50 为19.62→15.59/15.68ms，而前置1/3为18.93ms，须区分累计与本步增量。内部模型未公开、非标准单token ITL，不能据此直接复现同百分比。**建议深入阅读同步消除与固定写布局，公开模型另做对照。**

### Megatron-LM：decode 的 NVLS/MoE 边界引入 wait-only PDL，性能表存在组合改动

**项目/版本：**12月6日 [#9742](https://github.com/NVIDIA/Megatron-LM/pull/9742)，`7f4f86c2d878cd7abb72f9de4350a07b039af803`。

程序化依赖启动（Programmatic Dependent Launch，PDL）扩展到7类 TP/EP通信及 MoE核，入口 `gdc_wait()`，不调用 `gdc_launch_dependents`；NVLS在首个对称内存 barrier 前等待，防止过早向peer发布完成。另缓存设备 capability 查询。迟写 producer 的正反控制同时覆盖 eager/graph，去掉等待后7项新测试均失败，支持同步合同。

报告的2×4 GB300、TP8/EP8 BF16 decode比较**还带入单独 Mamba state-update PDL**，不能把最高1.9%全归本PR；training launch未变。**建议考虑复现通信边界等待的正确性及小幅收益**，先隔离Mamba伴随变化。

### TorchTitan：DistMuon CPU 卸载通信与 H2D/NS/D2H 流水重叠

**项目/版本：**12月5日 [#6453](https://github.com/pytorch/torchtitan/pull/6453)，`a6a82b012327a3041ea1c3cf190855ed42294062`。

CPU参数存储自动启用异步Gloo bucket通信，`ns_device="accelerator"` 时用两个可复用 pinned staging槽串起主机到设备（H2D）、Newton–Schulz（NS）计算与设备到主机（D2H），跨 local-only bucket lookahead；调用者线程和当时的active stream负责执行，消费/重用前显式等待，不创建Python executor。

贡献者以裁剪19层的DeepSeek-V4配方、FP32存储/BF16 NS、序列1024、10步取6–9步最慢rank：2×H800 Flash（8专家取4，FSDP2×EP2）整步14.462→11.512s；8×Ascend A2 Pro（16专家取8，FSDP8×EP4×E-FSDP2）31.334→29.172s。H800两次正反序，A2每臂一次；使用参考attention/初始化及NPU适配器，非完整发布模型的长训结果。参数/优化器字节hash一致，但每rank持久pinned容量最高512/672MiB，Muon局部设备峰值也增256/336MiB。**建议考虑复现CPU优化器卸载瓶颈**，同时核主存和局部scratch预算。

### TorchTitan：Qwen4-35B-A3B 训练接入已落地，18K tok/s/GPU 对应强制均衡路由

**项目/版本：**12月6日 [#6542](https://github.com/pytorch/torchtitan/pull/6542)，`d3c2aafeae2eeed2867678406b0dafe72440f19b`。

复用参数化 Flash-Next构造器，增加text和multimodal flavor及4×GB300完整decoder训练配方；固定EP/FSDP切分并分片PLE表。实际载入发布权重，MTP层权重不载入；与HF fp32/bf16前向比较将大部分bf16差异定位到专家路由翻转。当前拒绝PP、CP、CPU offload、deferred reduction等组合，multimodal flavor存在，但由于实测CC12M批次约98%padding，未提供多模态训练配方。

4×GB300、FSDP4/EP4、每GPU4×32K microbatch、full remat、C4、30步取5–30步：README的17,978tok/s/GPU/14.8%模型算力利用率（MFU）是**强制round-robin路由**；自然路由选batch时为16,436tok/s/GPU/13.5%MFU且在rebase前测得，峰值约259GiB。**建议深入阅读并考虑复现权重载入和真实路由负载**，不能把18K当自然路由或多模态保证。

### TorchTitan：稀疏 indexer 的无效槽梯度聚集从串行热点改成分散与 FP32 embedding 归约

**项目/版本：**12月6日 [#6549](https://github.com/pytorch/torchtitan/pull/6549)，`9855903f0ba6ec2481c27272c7f35015b0218835`。

Kimi/DeepSeek的训练indexer此前把全部`-1`无效top-k槽映射到key第0行，即使其梯度最终为0，`indexing_backward`仍逐个累加产生巨大热点。现在无效槽分到`t % S`行，gather改用`F.embedding`以FP32累计重复索引；两者需组合。有效前向逐位不变，key梯度舍入顺序改变，非逐位等价。

GB300、bf16、Graph OFF、fwd+bwd，Kimi K3.1-Pro单完整attention层4K/单文档3347.86→58.03ms；单独gather3267.645→2.086ms，峰值层显存不变。PR把层差乘24得到整模型估算，**没有测得“全模型从80秒降到4秒”的整步对照**；CP未测，TP2+EP2 debug数值测试不能替代大模型长训。**建议优先检查自家稀疏索引反向是否也集中无效槽，并考虑复现。**

### TorchTitan：Flash-Next 局部编译与布局优化，收益取决于 padding 和实际 recipe override

**项目/版本：**12月6日 [#6544](https://github.com/pytorch/torchtitan/pull/6544)、[#6545](https://github.com/pytorch/torchtitan/pull/6545)、[#6546](https://github.com/pytorch/torchtitan/pull/6546)、[#6547](https://github.com/pytorch/torchtitan/pull/6547)、[#6548](https://github.com/pytorch/torchtitan/pull/6548)。各固定提交见本轮事件表。

分别编译QSA indexer KL损失、默认启用PLE的hash/gate/conv局部编译、RMSNorm先unflatten再转FP32、QSA gather改embedding并只做一次RoPE、直接读取SplitLinear的projection/gates避免cat后再拆。GB300、torch 2.16 nightly、Flash-Next125B宽度局部fwd+bwd微基准中，16K PLE层时间降68.2%、层峰值减3.76GiB，但2层4K trainer仅确认峰值减828MiB、时间仍在基线波动内；QSA gather的16K无padding仅降0.3%，80%padding降63.4%。

**建议按自己packing和编译区域复现，勿将多项局部数字相加成整步收益**：recipe已用Triton覆盖大部分norm，只剩3个PLE norm受其中一项影响；若干梯度归约/中间精度不同，前后向并非全都逐位相同。TP2+EP2测试、CP未测；PR中的整步比例多为层数外推而非完整125B测量。

### TorchTitan：MTP loss 改为通用 wrapper，逐头指标可见，但验证分母仍有已知限制

**项目/版本：**12月6日 [#6518](https://github.com/pytorch/torchtitan/pull/6518)，`c45fc2cebdfaed6435382cf6392033e48dce3a90`。

最终源码将`MTPCrossEntropyLoss`改为`MTPLossWrapper`，通过`Config.loss_fn`接入任意inner loss，主头和各深度保留独立detached指标，MTP目标仍共享`mtp_scale/K`。z-loss应在inner loss配置，不能照PR较早描述去找最终不存在的顶层`z_loss_weight`字段。默认目标数值不变，59项CPU loss/validator测试通过。

**建议需要诊断MTP逐层训练时采用**，同时注意已披露的validation `/mean`仍用主头token数，深度k少目标会略偏低；这项提供可观测性和loss组合，不是证明MTP质量提升。

### vLLM：跨 DP prefill hold 用在线成本模型协调 MoE 解码，时延收益有中位交互速度代价

**项目/版本：**12月5日 [#66927](https://github.com/vllm-project/vllm/pull/66927)，`5fc22b6b6bee85ad159fc6d760948651d77573f2`。

DP attention+EP锁步时，一个rank做prefill会拖慢所有rank解码。可选`--enable-prefill-hold`用在线非负成本拟合`F+aM+bS`和在线ski-rental决策统一延后/释放prefill，复用现有DP归约携带状态；默认关闭，不兼容PP>1或固定prefill interval>1。`max-wait`约束单次hold，**不是TTFT上界**。

新接口真实测量：8×MI355X、DeepSeek-V4.1-Flash FP4、DP8/EP8、DSpark、AgentX约3630s，相比已调优delayer，c512吞吐353.7→358.3Ktok/s/GPU、首token时延（TTFT）p90 5.06→4.50s，但p50交互速度163.8→151.6tok/s/user；各cell一次，另有同机重复佐证。c256/512调了权重约0.15，默认1.0仅用于c1024。**建议考虑复现自有Agent流量的时延分位数权衡**。旧TTFT-target接口模拟表/旧GPU矩阵不可当当前接口证据。

### vLLM：进程内训推权重传输纳入完整 reload 生命周期，最终后端名是 inproc

**项目/版本：**12月5日 [#71809](https://github.com/vllm-project/vllm/pull/71809)（`0905896b6656eb0669771b5ef999c44a6e74a77b`）与 [#71565](https://github.com/vllm-project/vllm/pull/71565)（`8eb329d25d5c33af3a7438f5b367b77cba58f54f`）。

训练器和vLLM worker同进程时，以引用流式传tensor，统一经过start/update/finish weight-update，从而保留直接原位reload、post-load处理和完整性检查。**PR正文的`local`是旧名称，最终注册/源码均为`inproc`**；需`external_launcher`或关闭multiprocessing的`uni`，每rank拥有完整参数流，不支持用HTTP/Ray client跨进程。若回退layerwise，逐tensor clone以防迭代器下一次pull复用存储。

同时`VLLM_RELOAD_MODE=auto`不再要求必须存在weight-transfer配置才启用direct，LoRA、权重offload、若干量化等拒绝条件保留。H200 Qwen2.5-7B sleep2/wake/reload的199tensor和20题逐字结果一致仅支持该验证域。**建议co-located RL训练器核对接入**；重载后仍要按调用流程处理prefix/encoder缓存失效，不能把共享引用等同跨进程零拷贝。

### vLLM：sleep 时释放无活 tensor 的 CUDA graph scratch，省掉不必要的 CPU 备份

**项目/版本：**12月5日 [#59909](https://github.com/vllm-project/vllm/pull/59909)，`c5d66f10adaba91a420ffc3ce999d65285cb4376`。

启用graph池sleep offload时，原来把整个池复制到pinned主存再恢复。现在仅把没有活tensor、每次replay写前覆盖的scratch标为可丢弃；wake映射回同地址，无需重capture。仍有活tensor的分配照常备份，不能推广成“任意graph池均可直接丢”。作者DeepSeek-V4.1、TP8 GB300的池为7.43GiB/GPU，仅是可免备份的容量条件，不是吞吐提升数字。

**建议同机训推切换场景考虑采用**，优先审查自有extension是否保留跨replay读取的buffer；已有测试区分活buffer与scratch并覆盖sleep level1/2。

### vLLM：分层 KV offload 改造应按已落地阶段理解，FS 延迟分配有具体负载证据

**项目/版本：**12月6日 [#70760](https://github.com/vllm-project/vllm/pull/70760)（`3fabb1fa5209d47ebc726f3704699713fa2c4155`）、[#60128](https://github.com/vllm-project/vllm/pull/60128)（`c0e35334b8c4c904f45bd41eea3035a6634377d4`）。

前者将serving tier的`create_store_job`改为`claim_hits`，明确pin到的key及pending/missing，是“只读查找、精确key提交”系列的接口准备；**本次自身近乎无行为变化，不能写整套read-only lookup和promotion重构已完成**。后者让文件系统（FS）tier在实际read/write job开始时才申请CPU block，减少排队任务长期占用CPU KV，同时对主tier并发访问加锁。

gpt-oss-120b、2×H100、CPU KV25GB、GPU利用率0.7、5turn（首20K、后4K输入）、c64的线程扫参，4 RW线程时total tokens/s 138K→181K、TTFT均值14.6→11.2s；8线程反而122.5K→115.5K，16线程基本持平，输出长度/统计重复条件未完整披露。**建议CPU缓存受FS排队挤占时复现，不把最佳线程点外推。**纯ReqContext所有权重构[#70021](https://github.com/vllm-project/vllm/pull/70021)已核但无独立行为增量，本期不单列事件。

### vLLM：取消/P2P迟到 ACK 和 retained lease 清理修复，避免复用请求与统计失配

**项目/版本：**12月6日 [#56471](https://github.com/vllm-project/vllm/pull/56471)（`19d5513c311412275c2e054e2ed4221a8f93c1a1`）、[#71923](https://github.com/vllm-project/vllm/pull/71923)（`92e881e34e886a70cf919cc62ade32a97ce10f80`）。

P2P transfer完成与abort交叉时，把待abort ACK从活load中分离，保留原deadline，避免后来复用相同请求ID的load被迟到ACK错误清理。另补`defer_write_release`漏掉的retention eviction回调，防止失败promotion释放chunk后retained数仍高于resident，最终统计assert击穿engine。前者以in-memory控制/数据连接186个session测试，后者有可失败的lease序列回归；不是实网性能证据。

**建议使用P2P/分层缓存和retain租约的服务优先核对修复**，关键收益是取消与资源生命周期正确性。

### vLLM：MRV2 输出完成栅栏覆盖 drafter，避免调度器提前回收仍在写的 KV

**项目/版本：**12月5日 [#69905](https://github.com/vllm-project/vllm/pull/69905)，`eebc0751f7486942ff769b51d7a6acdb30ad851c`。

ModelRunner V2先记录异步输出copy完成、再做草稿提议，原来scheduler据输出完成释放block时drafter仍可写KV；RDMA/NIXL等非compute-stream写入可与复用block相互覆盖，producer也可能提前发送未完的块。现在需step完成的connector在drafter之后让copy stream等待main stream并重记event，MultiConnector组合其unordered-load属性，恢复“输出可见即可安全释放”的合同。

**建议MRV2+投机解码+KV连接器部署优先审查**；修复针对完成顺序，性能额外等待应按实际流水复测，本条不引用未披露的加速数字。

### vLLM：单 token 下序列并行布局歧义及 RPC 迟到回复都不再靠隐式状态猜测

**项目/版本：**12月5日 [#50691](https://github.com/vllm-project/vllm/pull/50691)（`9f26a453e4e7ff2df3809611e01c27b01978b6c7`）及 [#70454](https://github.com/vllm-project/vllm/pull/70454)（`a7b9358da09ea2006237f08fe40ff229dc4d95ec`）。

DeepSeek MoE此前用第一维尺寸推断hidden是否sequence-parallel；TP2、1个decode token时完整张量和padding shard均1行，可误跳all-gather，随后attention/reduce-scatter错位。现在显式跟踪布局并处理四个独立检查点，避免只修另一模型文件却漏本路径。多进程executor则给RPC及回复带单调call_id，后续请求丢弃失败/timeout留下的旧回复，不进行阻塞drain；2×H200 opt-125m复现证明旧队列会永久错位。

**建议使用SP或频繁RL权重更新重试的部署分别采用**。二者独立正确性修复，不构成整机故障恢复保证。

### vLLM：Mamba 前缀保留只支持语义检查点或dense，CPU GDN 则补齐 prefill 内检查点

**项目/版本：**12月5日 [#72081](https://github.com/vllm-project/vllm/pull/72081)（`a5777563e98fe4d2684d9e088d97866af3d9a35b`）、[#70714](https://github.com/vllm-project/vllm/pull/70714)（`1c6a23c270ec8278efe23a0bdec04487c4718e5a`）。

Mamba/hybrid prefill不按周期retention边界自动切块，因此现在拒绝正周期`prefix_cache_retention_interval`，仅`0`保留语义边界或`None` dense；纯SWA/全attention+SWA仍可周期保留。CPU BF16 Gated DeltaNet（GDN）则能在当前prefill步保存完整可复用状态，不再为对齐可复用前缀额外切多步。

后者在i9-13980HX、8固定线程、Qwen3.5-0.8B、BF16 eager、64token匹配单元下，576token命中后加132token的4配对TTFT中位3.840→2.456s；14完成序列token ID及hit长度一致。最终修订另补非最终chunk的state-slot崩溃测试，旧head不能代替最终正确性。**建议CPU hybrid cache用户考虑复现，GPU Mamba用户核对升级后的配置拒绝条件。**

### vLLM：HiSparse prefill 能做 token ShardQ，NIXL 异构 TP 切片归属到 cache spec

**项目/版本：**12月5日 [#67510](https://github.com/vllm-project/vllm/pull/67510)（`17a3cc0d67c5a38a2b4ab642bcbe02c18fc26203`）及 [#67559](https://github.com/vllm-project/vllm/pull/67559)（`281bfa5e317d9d821582b712efc3c2cb8959caaa`）。

HiSparse host-backed KV以前禁用稀疏MLA token-sharded prefill，现在让已支持ShardQ的FlashMLA/FlashInfer/FlashAttention后端共享完整staging plan并正确重定位request，工作区按本rank token份额和全部head预算。PR最终描述已收窄到此机制，不能继承初稿未保留的能力。

NIXL将TP传输页切片移到`KVCacheSpec.slice_for_tp_transfer`：attention、NVFP4、Mamba/GDN、PLE各自给字节范围，connector只复制并按真正写入者等待，避免独立rank映射与状态descriptor双轨。B200的dense、PP×TP、MLA/Mamba2/GDN/SWA等列有集成通过；一个退出时segfault及本地FA4工件刷新也如实披露，非跨全部后端的证明。**建议PD异构TP/混合状态工程深入阅读协议和布局边界**，本轮不报未独立核实的吞吐增幅。

### vLLM：ReplaySSM 恢复 FP32 状态精度，但更大 ring 会降低 KV 容量

**项目/版本：**12月6日 [#71166](https://github.com/vllm-project/vllm/pull/71166)，`e634a0db6740950448dad3d682c399db26d175e2`。

旧实现即使配置FP32 SSM state，bf16模型的d/k ring仍存FP16，重建状态精度被悄悄限制。现在ring与state同dtype；正常decode利用`S=TS0+DKᵀ`的低秩读取只算所需`Sq/Sk`，不每步重建整状态，同时按hardware/行数调launch与预热布局，避免服务中JIT。

Qwen3.5-4B GDN shape、每16token flush、2000步对FP64状态参考的相对误差：无ReplaySSM 1.2e-6，旧FP16 ring 3.3e-4，新版8.0e-7。GB300服务数据虽显示高并发加速，容量代价不可省略：Qwen3.5-122B、maxlen16384时可容token由无Replay的9,217,170降到旧版8,568,832，再到新版8,004,754。**建议精度敏感长解码优先核对，按并发/容量共同复现**；状态误差不等同任务质量。

### vLLM：HY4 Flash DFly 接上 adaptive verification，首个单并发点仍退步

**项目/版本：**12月5日 [#71287](https://github.com/vllm-project/vllm/pull/71287)，`a93eab708bd8265abb3bc644dd18dea0c2e2b14e`。

将hidden correction后的采样送回共享acceptance估计器，允许NVIDIA SWA变长graph验证，覆盖零/部分/完整预算、BF16/FP8 KV与greedy/probabilistic draft测试。贡献者SPEED-Bench v1.1 2K输出上限、混合高低熵、TP8/EP、BF16/FP8 KV、5草稿、两次独立启动正反顺序，c16输出吞吐955.2→1325.2tok/s，c1则253.6→248.8，说明不是所有batch获益。

材料未明确这组服务吞吐的GPU型号，不能据表做硬件成本比较；30题AIME单次28→29题也不足以证明质量提升。**建议适用模型继续观察并以自有负载复现自适应策略，优先保留单并发负面点。**

### SGLang：Mooncake 共享池可借用引擎闲置 HBM，收益上界受 decode 自身 KV 工作集约束

**项目/版本：**12月6日 [#53975](https://github.com/sgl-project/sglang/pull/53975)（`28cb54b4ad732da7eb369a50d4d5ae2dafcf0ad4`）、[#53973](https://github.com/sgl-project/sglang/pull/53973)（`f1c2990388d8420080308565955f4a5343336973`），12月7日 [#53256](https://github.com/sgl-project/sglang/pull/53256)（`62d836e131d9ddea920c1e07ac5dd8d872f02834`）。

引擎以`max-total-tokens`限制自有KV，把剩余HBM按`hbm_segment_size`/`MOONCAKE_HBM_SEGMENT_SIZE`挂到Mooncake；NVL72可fabric handle直读，其他路径CUDA IPC/RDMA。依赖Mooncake mount_segment接口。为了避免每层小范围读的固定开销，NVLink专用可选device staging按整object读取后一次scatter；默认关闭、只接受nvlink，staging HBM未计入static比例。统一KV arena在选用Mooncake custom pool时也必须从同池分配，修复无法注册/传输的问题。

证据需同时看正负：GB300 MiniMax-M3.1-Flash、DEP4 prefill+DEP16 decode、20分钟Agent trace、c170且host池不足，1.5Mtoken decode pool/借120GB每GPU时37.3→51.4Ktok/s/GPU；host池已足、c512却同样借120GB时107.4→25.4K，TTFT p90 3.64→270s，decode被挤出真实工作集。B300 TP2、2048MB staging、64K全pool命中的单请求TTFT832→89ms，不等于整服务加速9倍。**建议深入阅读并按工作集做容量对照，不能只采用最优借出比例。**

### SGLang：没有 offload 在途时跳过每步 CPU all-reduce，条件必须跨 rank 一致

**项目/版本：**12月6日 [#53974](https://github.com/sgl-project/sglang/pull/53974)，`5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34`。

external linker原来每个scheduler步都做Gloo归约以确认offload完成数；现在只在共同排队的`pending_offloads`非空时归约，不能按rank本地完成数跳过，否则collective失配。MiniMax-M3.1-Flash、B300两TP2引擎、8并发64K首prompt多轮，修订4.40/4.49req/s接近无linker4.60/4.50，旧linker4.29来自较早batch，不能当严格同批提升。

**建议同步开销占比高的decode场景考虑复现**，主要可迁移结论是用共同在途集合守住collective参与条件。

### SGLang：混合 SWA/Mamba 的 admission 预算补算运行中窗口增长，checkpoint stall 不再无界保留

**项目/版本：**12月6日 [#51682](https://github.com/sgl-project/sglang/pull/51682)（`3c273067904b46626aad4284ce52f59c2948812f`）和 [#51685](https://github.com/sgl-project/sglang/pull/51685)（`22a889b3015e5f8399580ed61485b3995e2d90ad`）。

新prefill admission预算过去只算运行请求的full-token余量，首次准入后不再为其SWA窗口将继续写的行留空间；现在按各window已有live行抵扣未来增长。另在无空Mamba状态槽、spec crossing无tracking计划、mixed-forward错过snapshot等情况下丢掉无snapshot支撑的旧checkpoint，按当前frontier退休窗口，并计入树锁仍保留的范围。

代价是更保守准入及一部分prefix复用减少（例1536而非1664命中）；`eviction_interval<page_size`仍可能少预算不足一页，checkpoint相关decode阶段缺口也未全部关闭。性能表来自rebase前版本，最终仅做明确局部运行/测试调整，不能当最终整服务重测。**建议混合缓存高压部署优先核对预算与回收合同，避免把本修复写成已保证无重traction/OOM。**

### SGLang：write-back、retraction backup 与 Mooncake ACK 三处完成顺序加固

**项目/版本：**12月5–6日 [#54289](https://github.com/sgl-project/sglang/pull/54289)、[#54292](https://github.com/sgl-project/sglang/pull/54292)、[#54455](https://github.com/sgl-project/sglang/pull/54455)。

PD overlap preparing下一步时，retraction backup把前一步仍在写的最后page拷到host会出现撕裂读；现在只让有写冲突的页等forward fence，其余先拷，并用事件避免scheduler主机等待。即时free allocator也在当前stream等write-back完成，防止page提前复用；Mooncake对本rank“无内容可写”的offload同样进队列，按FIFO ACK，避免跨rank取MIN完成数时把早项误判完成。

**建议采用统一池、host retraction backup及外部linker的部署优先审查**。三项有针对顺序的回归测试，缺乏新增整模型性能证据；它们处理不同race，不能合并成一个已证明通用无锁生命周期方案。

### SGLang：PD 的 aux 元数据与 block scales 跟 KV suffix 对齐，并限制 decode cache 的可复用来源

**项目/版本：**12月5日 [#55545](https://github.com/sgl-project/sglang/pull/55545)（`49696439c3584f87f421f8ae8810ec894aa99b54`）、[#55452](https://github.com/sgl-project/sglang/pull/55452)（`4ce5e7140638a63ecc7ac095d7e9b3c64147bce3`）。

prefill最后KV发送移到auxiliary-output消费后，且每个decode aux row只由一个prefill rank写，避免晚写空元数据覆盖customized_info；prefill自己答完的请求不再受无人读取的metadata行容量约束。在decode已有prompt prefix时，block-scale也只传KV实际suffix页；SWA tail预分配时放宽不必要的完整窗口命中门槛，decode radix改为只缓存prompt，避免复用decode自产的不同量化路径KV而改变后续轮输出。

**建议PD多轮缓存与routed-expert附加输出场景深入阅读**：是page/scale/aux及来源一致性修复，不能只凭缓存命中上升判断数值等价，stacked PR也不能把前置diff重复算新增。

### SGLang：PD 路由收到 HTTP 200 不再立刻视为 KV bootstrap 已成功

**项目/版本：**12月7日 [#54417](https://github.com/sgl-project/sglang/pull/54417)（`11249fb587ad0d909e34990020a59767751e98da`）、[#55844](https://github.com/sgl-project/sglang/pull/55844)（`40bee9c4cd05c14e082d2e47ca7d3f2904c22170`）。

decode在bootstrap前失败/expiry时router现在主动abort prefill，防止脱离Tokio JoinHandle后仍占资源直到300秒超时；流式HTTP还会把prefill task挂在body上，首个完整非error SSE行才detach，200但首event错误、首token前断连/结束同样回收。buffered HTTP和已经等首reply的gRPC维持相应完成边界。252项proxy测试及能在旧版失败的error-only/token对照验证状态转移。

**建议PD生产服务优先采用并复核自己的代理是否也提前发headers**；这是取消/资源回收修复，不把任意2xx当数据已到达的证明。

### SGLang：三处草稿注意力窗口/graph宽度修正，修对语义不一定提高接受率

**项目/版本：**12月7日 [#46375](https://github.com/sgl-project/sglang/pull/46375)、[#46472](https://github.com/sgl-project/sglang/pull/46472)、[#45668](https://github.com/sgl-project/sglang/pull/45668)。

FlashMLA/TRT-LLM MLA/cutedsl多step EAGLE草稿把本step及先前草稿token加入key长度/metadata；FlashInfer draft-extend graph的SWA窗口起点改按全部query行而非仅accepted行；Triton captured draft-extend按runner印记的每请求行宽处理boundary/conv warmup，不再用较小draft token数错跨请求。

target仍逐token验证，所以错误主要表现为proposal分布/接受率而非直接放过错误输出。尤其#46375修正后Ling-3.1-flash SM90 TP8/EP8、3step/top1的接受长度2.686→2.635，下降原因未明；120题串行重放36,954 token/logprob/top2逐位相同。#45668旧Triton graph宽度曾把Inkling接受率压到1.51而正常约2.92。**建议投机用户优先核语义与分布，不能将所有“attention fix”写成接受率提升。**

### SGLang：草稿采样、元数据与状态清零继续搬进 device/graph，历史组合测量不可当最终单项收益

**项目/版本：**12月7日 [#46385](https://github.com/sgl-project/sglang/pull/46385)、[#46386](https://github.com/sgl-project/sglang/pull/46386)、[#46384](https://github.com/sgl-project/sglang/pull/46384)。

多层EAGLE逐step graph在rejection/top1模式直接采proposal并保存同一q，免除worker丢掉已算top1后再eager softmax/重采；NPU此路径主动退出。统一池融合draft的FlashAttention metadata按cycle计划只stage一次，条件满足时可用combined graph；草稿state清零用device `index_fill_`替代会触发pageable scalar复制/主机同步的索引赋值。

具备seeded proposal等价、metadata/同步debug回归。#46386较早全模型准确率/host-time表来自10–11月main和多项组合，现版本revalidation是不同证据，不能继承为最终单PR实测百分比。**建议深入阅读CPU控制开销消除，按后端和统一池条件复现。**

### SGLang：在线量化可按层选择第二格式，视频示例不等于已证明 LLM 质量收益

**项目/版本：**12月5日 [#48900](https://github.com/sgl-project/sglang/pull/48900)，`48b2a5adf633d0f84c4fcc1481f5c8e001d25623`。

新增`--quantization-overrides`按命名layer从全局格式转到另一在线格式，填补旧`ignored-layers`只能选量化/BF16的空白。MiniMax-H3示例在8×MI355X、Ulysses8、50steps、1344×768/5s T2VA、seed42：212/260linear转FP8、其余MXFP4，warm request23.71s，BF16为27.49s，纯MXFP4为22.40s；相对BF16视频PSNR从纯MXFP4的14.95升到19.96dB。

这是单样例视频reference指标，不是通用“保持BF16质量”，也没有LLM困惑度/任务评估。**建议研究按层精度分配时阅读接口，LLM采用仍需自己校准与验证**，不要把视频图像相似度外推语言模型能力。

### SGLang：decision model 的 block-bidirectional mask 与缓存命名空间一起接入

**项目/版本：**12月7日 [#45776](https://github.com/sgl-project/sglang/pull/45776)，`b0933946ef8fcdfce9527d519381a54923b5d40c`。

`/generate`新增`bidir_prefix_len`表达state块内部双向、question可见state和整个question的两块mask，GDN层仍causal；Triton extend核携边界，radix以state SHA256独立命名空间且只复用完整state块，防止causal/其它state混用KV和半命中遗留Mamba状态。prefill不可跨chunk切此prompt，相关batch eager，DP各rank共同投票。

Base Labs elephant/mammoth-1对其引擎120题的BF16答案选项几乎一致（H200 elephant仍119/120），FP8误差更大；不等于逐位等价或独立能力提升。仅Triton、page1等狭窄范围，DCP、EAGLE/NEXTN、deterministic inference、多模态/embedding、若干外部cache均拒绝。**建议这类训练mask的模型部署深入阅读，普通causal LLM无需因此换后端。**

### SGLang：Qwen-VL 的 CUDA 图像预处理对齐 CPU uint8 resize，降低预处理显存

**项目/版本：**12月6日 [#55512](https://github.com/sgl-project/sglang/pull/55512)，`46018fb90f18557ed741c3f4475f7f7e2be82ced`。

过去HF GPU float32 resize与CPU uint8整数权重不同，同图的normalized pixel_values有20–26%元素不一致；共享`resize_rgb`显式指定CPU reference，使CUDA输出逐位对齐，并扩展bicubic/bilinear。H200单图预处理额外CUDA显存4K 215→25MiB、1080p54→6MiB，作者服务吞吐/TTFT基本不变，**没有测得模型准确率影响**。

**建议多后端视觉服务优先核对输入一致性和峰值显存**；逐位预处理对齐是可验证增量，不能把潜在特征漂移直接写成已证明质量退化。

### SGLang：对称内存中的 GEMM 必须让各 TP rank 走同一分配路径

**项目/版本：**12月7日 [#54074](https://github.com/sgl-project/sglang/pull/54074)，`4c9c10cad9f1bd413ce9516d80dd00da9fd24995`。

RowParallelLinear在对称池内只给rank0传bias，导致其走cuBLASLt/addmm、其它rank走cuBLAS/mm，workspace大小不同；新PyTorch按op从active pool申请workspace后，只有rank0扩segment并进入collective注册，TP死锁。现在池内都不带bias做同一GEMM，退出pool后rank0原位加bias再all-reduce，保持只加一次且不增加分配。

**建议开启symm-mem且有bias模型的部署优先采用**。这是SGLang对上游合法分配语义的适配，不能写成PyTorch任意GEMM死锁；数值/性能风险由新增独立bias加法路径自行复核。

### SGLang：priority 可以与 longest-prefix-match 调度共用，bounded LPM 暂不参与

**项目/版本：**12月7日 [#51229](https://github.com/sgl-project/sglang/pull/51229)，`d071667f69c097dcec4b86e86ca00158841a6c4c`。

允许`--enable-priority-scheduling`配`lpm`，全队列按priority/arrival，前128请求在同priority内做重复/最长前缀匹配，尾部仍保持priority/arrival。禁用原bounded LPM，避免固化低优先batch让新高优先请求排其后；未设置priority的请求沿用最低优先级规则。

**建议多租户长上下文服务考虑复现**优先级与prefix复用折衷。实现不是全队列无限扫描，也不是无饥饿或端到端时延SLO证明；本期不报未核完整条件的性能倍率。

### DeepSpeed：Universal checkpoint 正确区分 Ulysses SP 与 TP，并修复 legacy ZeRO 优化器视图

**项目/版本：**12月5日 [#9178](https://github.com/deepspeedai/DeepSpeed/pull/9178)，`0970f2ca2296c0b34b53bcacc15c38ead3c79362`。

Ulysses序列并行（SP）mpu虽复用model-parallel accessor，参数仍完整副本且只写一个model-rank文件；现在元数据/加载按TP1处理，旧错误标签只在`mp_world_size==1`证据下重标，真实丢TP文件仍报错。无TP/PP的ZeRO检查点默认写universal version；legacy ZeRO1/2加载重建fragment后重新链接optimizer state views，避免safe_get接口立即或永久失效。

验证域为bf16 ZeRO1/2无offload及SP转换单测；fp16、CPU offload、BF16_Optimizer未验证。转换/加载速度优化已拆到#9195，不能归入本PR。**建议重分配DP规模、使用Ulysses或恢复后读取优化器状态的任务优先核对。**

### DeepSpeed：continuous graph 每轮 prefill 后重验 tensor 存储，恢复旧 buffer 失效检查

**项目/版本：**12月5日 [#9221](https://github.com/deepspeedai/DeepSpeed/pull/9221)，`a6f3beb11e4897b28a4cbda6af84f06765938c16`。

前次lazy decode capture buckets重构漏掉post-prefill graph signature检查，eager prefill替换parameter/buffer（如inv_freq）后graph继续读旧存储，可能输出不同token。现在prefill波次后跨capture group确认签名，变化则同步、丢弃各宽度graph/logits，下次重capture，KV/static buffers保留。

作者T1000 8GB/torch2.12+CUDA13.0测试重分配的值改变前后graph/eager对齐；252项通过、19项需双GPU跳过，另有2rank CPU/Gloo agreement测试。代价为每prefill波次签名扫描（其329tensor约1.65ms）及TP scalar归约。**建议已有该重构的hybrid rollout立即核对，别用吞吐微优化掩盖失效检查的成本。**

### Transformers：continuous batching 的 KV 布局与显存规划从配置公式改为 forward 探测

**项目/版本：**12月7日 [#51031](https://github.com/huggingface/transformers/pull/51031)，`95413c744cc57b7e1b9d885d4ccc903f57e3810c`。

用小dummy cache实际forward记录各层缓存shape/dtype/device，allocator据此确定布局，避免靠KV-head/TP配置推导错shape；另用probe processor测前LM-head token峰值、cache读取成本与LM-head并发请求峰值，再外推容量。源码新增统一初始化/探测路径，是对新MoE/并行/混合device支持更可扩展的工程边界，但“为device_map铺路”不是已证明全部device_map组合可用。

贡献者明确：线性attention和compressed模型仍需调整probe；CPU及旧MPS缺测量接口时当前有回归，计划后续补估算。表格未具完整硬件/模型条件，本期不报跨版本速度优劣。**建议现有CB用户重点阅读初始化成本、失败回退和平台边界，再考虑采用。**

### PyTorch：跨 stream backward、DTensor planner 状态与 cuDNN cache 的正确性修复已在默认分支

**项目/版本：**12月5日默认分支提交，分别是 [`64e3ebb41a8fcd7b8a5b427cb5ba6faa00d32cfc`](https://github.com/pytorch/pytorch/commit/64e3ebb41a8fcd7b8a5b427cb5ba6faa00d32cfc)（关联[#207228](https://github.com/pytorch/pytorch/pull/207228)）、[`0eeb902d332068542500e18f48dcf99dafbb10d9`](https://github.com/pytorch/pytorch/commit/0eeb902d332068542500e18f48dcf99dafbb10d9)（[#207800](https://github.com/pytorch/pytorch/pull/207800)）、[`eec15f899944fefe20505ffbb1cc28008242bcee`](https://github.com/pytorch/pytorch/commit/eec15f899944fefe20505ffbb1cc28008242bcee)（[#207314](https://github.com/pytorch/pytorch/pull/207314)）。PR API的`merged_at`为空，因此按固定主干提交记录。

AOTAutograd从被释放tensor而非插入位置取等待stream，并先做死代码消除避免control deps保留已失效getitem；例在aot_eager可过，Inductor还依赖后续PR/#201143，不能写整个编译链已修。DTensor将target placement/reduce-op集合改为每次搜索局部输入，避免共享planner受历史搜索污染，同一重分布不再因先前target增加绕路。cuDNN SDPA改为graph构建成功才入cache，失败不留null使下次同key崩溃；**cache仍无容量上限**，整套ragged bucketing默认行为不属于这一个提交。

**建议使用多stream编译、DTensor自动规划及动态attention shape的工程分别核对对应路径**；不是同一问题的三次修复，也没有本轮独立端到端验证。

### PyTorch：cuDNN≥9.14 的单 KV token SDPA forward 可用，性能优势按 shape 区分

**项目/版本：**12月5日默认分支 [`79f8393d62864712919865e5fe9656411f57b0f2`](https://github.com/pytorch/pytorch/commit/79f8393d62864712919865e5fe9656411f57b0f2)，关联[#208124](https://github.com/pytorch/pytorch/pull/208124)，非普通API merge。

取消新版cuDNN对K/V序列长度1的过度拒绝，覆盖decode起步及单KV cross-attention，限制为forward。A10080GB、CUDA13.5/cuDNN9.29、bf16、100次中位：B64/H32:8/sq1/d128 decode cuDNN29.3µs，FA2仍较快27.3µs；B256/H16/sq64/d128 cross-attention为116.4对FA2 185.8µs。mask形状与GQA的可支持后端也不同。

**建议有这些特定shape的模型考虑复现后端选择**，不要把“新增支持”写成cuDNN对所有decode更快，亦不推断backward已解禁。

<a id="topic-6"></a>
## 硬件软件协同

### CloudMatrix逐层加载KV：布局和小传输通路共同改善热前缀首token

**机构／日期／版本：电子科大／复旦作者；`2612.05370v1`，12月3日09:52 UTC提交，12月4日公告，补录；暑期研究初步报告。** 常规token-first布局配合大块SDMA会等所有层KV到齐再计算；新方案按层组织，借CloudMatrix384的UnifiedBus（UB）互联以AIV load/store细粒度取数，让早期层先执行、后续层传输与计算重叠。[论文§3–5](https://arxiv.org/html/2612.05370v1)

同八NPU实例、Qwen3-32B、6912词元命中前缀、相同请求/缓存字节/HBM目的地址，相对Bulk SDMA，完整方案P50 warm-start首词元时延（TTFT）降11.4%；还设置Layer-wise SDMA对照区分布局和搬运通路。NPU包内为Ascend 910C双die，文中搬运微基准的单向与双向、按die口径不能混用；大块带宽接近既有报告只用于验证测试平台，不能替代小块关键路径证据。

**建议深入阅读并在匹配互联环境考虑复现。** 价值是按模型消费顺序改布局，非普适替换所有DMA；目前是一个模型/前缀长度与热缓存场景，未证明冷请求、尾延迟、持续吞吐或不同UB拓扑都获益。本轮没有NPU设备测量。

以下工程条目均已核对主分支提交、PR（合并请求）状态及最终文件补丁；性能均为贡献者报告，本轮没有设备复测。主干合入不等于已进入稳定发行包。

### Transformer Engine：主权重量化少通信、少中间张量，同时修复 FP8 输出缩放（12月5日）

**技术增量。** [#3787](https://github.com/NVIDIA/TransformerEngine/pull/3787) 在 MXFP8 master-weight cast 中先把各 rank 的局部最大绝对值转换为 E8M0 scale，再以 uint8 MAX 作一次全归约；利用编码的单调性，归约负载从每块2字节降为1字节，量化结果保持一致。这是该次 scale 集合通信的字节数减半，不能写成总训练通信减半。最终测试还注明极小次正规数区间的量化路径差异，不能把测试范围推广到任意数值。

[#3869](https://github.com/NVIDIA/TransformerEngine/pull/3869) 新增默认关闭的 `NVTE_NVFP4_FUSED_MASTER_WEIGHT_CAST=1`：从 FP32 master shard 直接读 tile amax，在寄存器中按 BF16 舍入；复用已归约 tile amax 求全局 amax，省去中间 BF16 权重和第二次归约，最多24个张量共享一次 kernel launch。作者在单 VR200、32组 4096×7168 / 7168×2048 权重上报告 cast 核时间13.76→0.59ms；未给完整训练步提速，FSDP 分片、混合 dtype 和不支持布局会回退。

**优先正确性。** [#3962](https://github.com/NVIDIA/TransformerEngine/pull/3962) 修复 cuBLASMp 通信与矩阵乘重叠路径没有更新 FP8 输出 `scale_inv`：数据和 amax 正确仍会被下游用旧缩放读取；在 FP8 delayed scaling、`NVTE_GEMM_GELU_FUSION=1` 的 LayerNormMLP 中可造成输出和 FC2 权重梯度为零。4张GB200、cuBLASMp main、6轮固定种子对照在修复后，输出和FC2权重梯度与Userbuffers对应融合路径的相对L2差异≤2%，其余梯度逐位一致；cuBLASMp 0.13.0以前会拒绝该组合，暴露范围有版本条件。**建议相关训练部署优先核查 #3962，再单独复现两个 cast 优化对完整训练步的收益。**

### FlashInfer KDA：关闭会静默算错的 SM103 状态衰减路径（12月6日）

[#10409](https://github.com/flashinfer-ai/flashinfer/pull/10409) 是本轮应优先采用的正确性修复。普通多 token KDA（Kimi Delta Attention）prefill 曾把不支持的调用降到单 token decode，cuDNN 的有界 sigmoid gate 也可能替代调用方要求的无界 softplus gate；最终代码分别改为明确拒绝不支持的 prefill、检查 gate 合同。

更关键的是 SM103 Cake 的 N32 tensor-core state-decay schedule：状态跨过32 token chunk 时，显式 Cake 的多种 FP32/BF16 state pool 在第二块起出错；作者列出的最坏 head 相对误差达0.90至2700。合入版本将该 schedule 关闭，改用 scalar state decay，所列形状误差约0.0044–0.0046。是否受影响取决于头数、序列形状、状态布局和 backend；有 cuDNN 时同一批 `auto` 调用并未走 Cake，缺少 cuDNN 时部分调用会触发。另补 FP32 state pool 的选择与绑定检查。

**意义与建议：优先检查生产和研究代码实际选择的 backend。** 旧错误输出路径的时间不能作可用基线；本修复针对普通 prefill，不能推断下面的 batch-invariant KDA 类有同一错误。

### FlashInfer：批不变 KDA 改用 CuTe DSL，缩短冷编译并保持状态字节合同（12月5日）

[#10371](https://github.com/flashinfer-ai/flashinfer/pull/10371) 将 `kda.bf16.c16` 的 decode/append/begin 核由 nvcc C++ 替换为 CuTe DSL；[#10378](https://github.com/flashinfer-ai/flashinfer/pull/10378) 再迁移投机验证的 settle 核，布局和回滚状态的公共定义只有一份，编译在 eager 分配阶段完成，避免 graph capture 中触发编译。

作者报告 decode 核冷构建约12→1.3秒，eager 整调用时延基本在噪声内；settle 在 GB200/GB300/Rubin 上的核时间降低3%–17%，4-token verify 的 settle+span 整轮约降低1%–7%，保持所测输出、状态池和 verify record 的字节一致。后者不是整模型吞吐提升。源码 fingerprint 随源码改变，不代表输出数值变更。**建议深入阅读其寄存器活跃期与内联 PTX 写法对 spill 的影响，并在依赖批不变训推对齐时验证状态、回滚与编译缓存。**

### FlashInfer：MLA 自动选择扩围，收益来自调度表而非新内核（12月5–6日）

[#10434](https://github.com/flashinfer-ai/flashinfer/pull/10434)（GB300）与 [#10442](https://github.com/flashinfer-ai/flashinfer/pull/10442)（B200）只扩展 `backend="auto"` 的 Cake 选择桶，限定 BF16、attention sinks、q_len=1、page32/64 的部分 split-KV 解码。

GB300所列56点相对旧auto的几何平均加速1.189倍，B200的45点为1.179倍；均为冷L2、CUDA graph replay的CUPTI核区间，6轮、每轮新节点，分别使用4卡和8卡节点。GB300配置为CUDA13.5 JIT、PyTorch2.14.1+cu130；基线随形状选择旧CuTe DSL或TRT-LLM-gen。另列显式调优TRT-LLM-gen作最快可用非Cake对照；CuTe DSL在部分sink精度测试报错，不宜拿不成立的数值合同比较。**建议受这些桶覆盖的服务考虑升级并用真实KV长度分布测整服务；不要外推全部MLA、FP8或无sink负载。**

### FlashInfer：SM90 与 Blackwell 的 FP4 MoE 路径继续收敛（12月6–7日）

[#10124](https://github.com/flashinfer-ai/flashinfer/pull/10124) 为Hopper SM90增加MXFP4/NVFP4解码形式、8 rank默认配置、direct output和N8 tile，减少主机包装及输出搬运。作者在同一8×H200、锁1830MHz、正反顺序和预设容差下对78个layer-call点报告75点改善、3点在重复误差内。vLLM整服务另分MXFP4/NVFP4与模型测量；相对旧main有收益，但相对前一实验head小得多，部分Qwen3.8合成精确容量点退步约1%–2.2%。不能把叠加多轮变化的收益归给本次最后一个改动。

[#10108](https://github.com/flashinfer-ai/flashinfer/pull/10108) 针对Blackwell W4A16 split MoE及分布式MegaMoE，优化在线解码、短K激活复用、动态cluster调度及确定性FP32 finalize。合同限定 `use_fused_finalize=False` / `enable_in_kernel_fc2_reduce=False`，路由权重在combine时应用；不是任意MoE后端的全局收益。跨CTA发布/复用、capture计数器和多流生命周期均是采用时的关键。另 [#10342](https://github.com/flashinfer-ai/flashinfer/pull/10342) 新增TRT-LLM-gen fused MoE的logit-space bias routing，不能与softmax后加bias互换。**建议对照自己的量化/路由/归约合同复现，优先看最终patch与验证矩阵。**

### Triton：修复 acquire 可见性、编译停滞及跨 CTA 同步建模（12月5–6日）

AMD [#12992](https://github.com/triton-lang/triton/pull/12992) 处理RDNA WGP模式中两CU各有L0的问题：单线程acquire atomic只让发起wave失效缓存，另一CU的wave仍可能读旧数据。新hook在传播atomic结果的barrier后让每个线程执行所需acquire fence；相应的纯LDS barrier可恢复为普通 `s_barrier`。CDNA和CU模式有不同缓存条件，不能混称所有AMD GPU受影响。

NVIDIA同步分析的 [#13134](https://github.com/triton-lang/triton/pull/13134) 将独立wait/barrier放置问题分组、剪枝并只重解未覆盖的组，修复指数搜索导致的编译停滞；[#13135](https://github.com/triton-lang/triton/pull/13135) 因此重新合入12/5撤回的跨CTA访存与通知分开跟踪。状态链为旧#13050→撤回#13129→求解器修复→重新合入，不能停留在“已撤回”。[#13102](https://github.com/triton-lang/triton/pull/13102) 允许独立global load与其他warpgroup的WGMMA完成重叠，同时保留shared store前的屏障；[#13106](https://github.com/triton-lang/triton/pull/13106) 拒绝CTA局部操作使用remote subview原点；[#13067](https://github.com/triton-lang/triton/pull/13067) 保持单warp分区中的scalar polling loop收敛。**建议编译器/算子团队深入阅读；未给整模型速度，采用前重点查死锁与跨CTA回归。**

### Triton CDNA3：小专家矩阵的配置落地有整服务证据（12月6日）

[#13066](https://github.com/triton-lang/triton/pull/13066) 为gfx942（MI300X/MI325X）的BF16 activation×MXFP4权重 `matmul_ogs` 加CDNA3专用tile：专家行数≤16时选M16/N64/K256、4 warps，较大行数改N128/4 warps，split-K保持1。目的在少行专家负载下提高CU占用，不是发明新量化格式。

作者在MI325X报告GPT-OSS/MiniMax的两次MoE GEMM跨token1–8192几何平均1.56–1.75倍，仍有0.95倍的退步点。整服务为SGLang、MiniMax-M3.1-Flash MXFP4、2×MI325X TP2、开启投机、输入8192/输出1024：并发1/4/16/64输出吞吐分别+35%/+25%/+18%/+5%；GSM8K 0.964/0.967不足以证明广泛质量等价。本地未跑需要Triton main的完整测试，作者测速机使用3.7.0，需留意验证栈。**建议同类CDNA3部署考虑复现，保留高并发对照。**

### AITER/ATOM：MiniMax的小批 MoE 快路改变了激活精度，不能当等价替换（12月5–6日）

AITER [#9250](https://github.com/ROCm/aiter/pull/9250) 为MiniMax-M3.1、gfx950、TP4、8–128行提供 `MegaMoeTP.forward_small`，用普通launch链串接router、quant、路由专家与共享专家；输出是本rank的TP partial，交给后续all-reduce+norm，不能再重复归约。它把路由激活及中间激活量化为MXFP4（A4W4），共享专家为MXFP8；相对未量化FP32参考相对L2约0.14，而persistent路径约0.003。对量化规则参考则误差<0.01。

作者的1319题、5-shot、chat template GSM8K开关同为0.9507，但来自同核的旧API；本head另有300题0.9633。该结果不能证明长推理、代码与其它任务无损。ATOM [#3512](https://github.com/ROCm/ATOM/pull/3512) 把persistent MegaMoE接到显式 `--moe-backend mega` 的纯TP部署，AITER small链的交付不等于已自动取代该persistent路径。**建议研究精度/延迟权衡，质量未验证前不要默认采用A4W4快路。**

### AITER/ATOM：上游直接产出 MXFP8，减少量化与读写（12月5–6日）

AITER [#9260](https://github.com/ROCm/aiter/pull/9260) 在gfx950、TP4、hidden6144的pull all-reduce+Gemma RMSNorm中直接输出E4M3 codes与E8M0 scales，少一次group32 quant；`AITER_FLY_AR_PULL_MXFP8=1`显式开启，并要求各rank一致构建。ATOM [#4227](https://github.com/ROCm/ATOM/pull/4227) 接入QKV及o_proj的上游预量化：o_proj还要求NVFP4 KV、TP4、8–128 decode行和支持 `quant_out` 的AITER；TBO、prefill和其它形状有回退。GEMM继续使用AITER现有调优核，不是另造ATOM矩阵乘。

ATOM [#4069](https://github.com/ROCm/ATOM/pull/4069) 针对gfx950的M3.1 TP1 P/D prefill producer，在相邻层之间传递routed/shared pair，下一层的add+norm一次折叠并写MXFP8，默认仅在满足专用条件时开启。AITER [#9296](https://github.com/ROCm/aiter/pull/9296) 将同卡重测胜出的10行及3个新形状合入CSV；不是把外部配置全量搬入。**建议考虑复现内存往返与完整层收益，检查compile-cache键、图capture、fallback和rank一致性。**

### AITER：MLA split 合并读取未写 scratch 的修复（12月7日）

[#9101](https://github.com/ROCm/aiter/pull/9101) 修复gfx950、BF16、128-head非persistent MLA：部分stage1按32-token tile分KV，stage2却按16-token算应合并的split，短序列把未写scratch并入输出。默认split数、小batch下可覆盖KV<512的请求，来自MI355X vLLM CI。

最终代码为qlen1和非causal多query设 `mgc=32`，causal多query仍16，并用live-device架构选择匹配stage1。作者用NaN填scratch、44种情况逐路线确认实际写入数；列示MI355X qlen4、非causal、batch32、KV128整decode调用134.6→115.8µs。**建议受影响部署优先修复；这是恢复数值正确性，提速不应脱离该短KV负载引用。**

### AITER：四卡 index scorer 与 top-16 融合，需要长上下文门槛（12月6日）

[#9258](https://github.com/ROCm/aiter/pull/9258) 新增调用方可设的split4请求阈值及最多128行的四GPU scorer+top16单launch，保留默认阈值32；框架必须知道长上下文，capture下不能靠host临时读长度决定。选出的ID复用attention的同一排序规则，包括tie、NaN、pins和padding，越界或集体setup失败返回fallback。

MI355X TP4、FlyDSL0.5.5、142K上下文、NVFP4 KV/index cache，在同四卡A/B/A/B、启用投机的服务中，batch16 decode step16.21→15.24ms（6.0%），batch8为12.66→12.38ms，32/64基本持平。op ID逐位相同与少量生成sanity不是完整模型质量验证，PR注明融合路线GSM8K仍排队。**建议相关超长上下文服务考虑复现；不据此降低所有请求的默认门槛。**

### ATOM：Store 加载提前到在途 forward，decode 实例也能学习专家负载（12月5–6日）

[#4254](https://github.com/ROCm/ATOM/pull/4254) 以默认关闭的 `ATOM_OFFLOAD_MIDFORWARD_LOAD=1`，让Store lookup回答唤醒引擎，在当前forward尚未结束时分配新请求专属块并启动tier load；只提前load，save仍等待源forward完成。rank-local side channel不增加collective，也不推进调度tick；下步hold继续接管未完成load。

[#4178](https://github.com/ROCm/ATOM/pull/4178) 针对P/D中decode从不prefill、EPLB（专家并行负载均衡）因此永不推进的问题，以 `ATOM_EPLB_DECODE_STATS=1` 按DP组真实token步收集负载并统一窗口；idle/dummy/失败forward不推进。作者DeepSeek-V4.1-Flash DEP8的层负载max/mean1.6→1.0，是平衡证据，不能直接换成吞吐提升。

[#3903](https://github.com/ROCm/ATOM/pull/3903) 将M3.1 DSpark draft window放入per-request状态，避免请求状态随batch重组失配；[#4253](https://github.com/ROCm/ATOM/pull/4253) 用显式 `--atom-grpc-session` 将router到引擎通信变为每instance一条Session、每步一条message，携带router hash chain与packed KV block IDs。**建议分别核验Store命中/失败、DP空rank、请求取消/重排和Session信任边界，先做正确性回归再测CPU与首token时延。**

### TensorRT-LLM：稀疏输出清零范围与 engine wire 合同（12月5日）

[#23330](https://github.com/NVIDIA/TensorRT-LLM/pull/23330) 把NVFP4 CuteDSL FC1内全缓冲清零限制在适合的dense/compact布局；wide EP和DeepEP low-latency稀疏padded输出改回active-row memset，并用独立autotuner workload identity避免复用不同布局的tactic。GB300、NVFP4 DeepSeek-V4.1-Flash MoE微基准：4GPU、2048 total token、DeepEP LL1734.65→1411.36µs，32GPU/524288 token NVLink two-sided5202.43→4548.84µs。它修复既有性能回归；不能当完整服务提速。32GPU另一32768-token数值对照仍有5/5242880元素超容差，原因未定，不能写成全域逐位等价。

[#23147](https://github.com/NVIDIA/TensorRT-LLM/pull/23147) 将proxy↔rank0 worker payload改为 `trtllm.engine.v1` protobuf frames，但仍走原ZeroMQ IPC/HMAC。默认 `TLLM_ENGINE_PROTO_MODE=off`；auto可pickle回退，strict才禁止回退。目标是跨语言合同，不是已经迁到gRPC。**建议前者考虑复现稀疏buffer成本，后者继续观察部署与兼容验证。**

### cuDNN Frontend：批不变数值域扩展与 THD 训练工程修复（12月5–6日）

[#3030](https://github.com/NVIDIA/cudnn-frontend/pull/3030) 将SM100/103的batch-invariant SDPA类挂到SM107共享single-Q body（engine20577），显式要求 `BATCH_INVARIANT` numeric note；16组FP16/BF16、D64/D128、sink、prefill/decode hash对照一致。没有新kernel，有限配置的hash证据不能推出任意整模型跨架构逐位一致。同期 [#3209](https://github.com/NVIDIA/cudnn-frontend/pull/3209) 扩展SM100/103单Q类的FP8 K/V，调用方需折入K scale并在图后应用V scale，swap-AB/D256类仍拒绝FP8；不要把这项额外扩展自动赋予SM107。

[#3208](https://github.com/NVIDIA/cudnn-frontend/pull/3208) 修复THD prepared backward host按调用者16-byte对齐workspace切分、却放入要求64-byte对齐的TMA tensor map的问题，统一先round到256并预留240字节slack；Rubin D192/V128是可复现触发例。 [#3089](https://github.com/NVIDIA/cudnn-frontend/pull/3089) 补packed K/V、交错或row-padded梯度的support/build与真实行重叠验证，避免support声称可用、build再失败。

[#3203](https://github.com/NVIDIA/cudnn-frontend/pull/3203) 让d128 THD backward的batch变为运行时参数，同一capacity下批桶复用artifact；B200、cuDNN9.28.1.4、GQA32/8、D128、BF16、S2048/16384-token capacity，后续B4/B6建计划约1.7s→3ms，但首桶5.776→7.798s。 [#3211](https://github.com/NVIDIA/cudnn-frontend/pull/3211) 按live token跨步处理aux grid，bucket负载部分省6–14µs，exact容量可慢1.9µs（0.4%）。**建议变长训练考虑复现编译摊销和capacity开销，并保留首轮与exact负对照。** 本轮看到的dev发行asset与源码主干关系未逐一确认，不把上述合入自动当成所有wheel已含。

### TPU Raiden：FP4 同步的目标端已合入，源端配套仍未合并（12月6日）

tpu-inference [#4060](https://github.com/vllm-project/tpu-inference/pull/4060) 为每个shard末维都为偶数的4-bit权重叶子按半末维绑定byte载体，传后再还原dtype/shape；校验和按逻辑FP4值计算，避免载体NaN扰乱settle。**最终patch用 `float8_e4m3fnuz`，PR较早正文的 `float8_e4m3fn` 已过时**：TPU relayout会把后者0xFF NaN规范化为0x7F，改变FP4高nibble符号，byte载体不是随意选。

源端必须同步采用相同布局和载体；[tunix #3535](https://github.com/google/tunix/pull/3535) 在本轮核查仍 **open、未合并**，仅升级目标端不足。作者早期v7x DeepSWE/Qwen3.5-35B-A3B五步reward0.30→0.49来自旧Tunix加双端runtime hook；当前栈的双端测试用于验证sync，BF16也有独立GDN状态地址退化，不能沿用旧reward数字声称当前FP4 RL训练已恢复。**建议继续观察源端合入，并逐byte核验特殊编码与sharding。**

### MLX：gated-delta 的 prefill 算法重排及投机状态输出（12月5–6日）

[#5074](https://github.com/ml-explore/mlx/pull/5074) 对Metal NAX forward C16核使用masked Neumann series加残差修正，减少逆矩阵乘次数；重排收缩顺序、减少K重复读取和缩放，以降低寄存器spill。作者M5 MacBook Air、FP32、B1/8/16、T512–2048报告核1.11–1.41倍；单次trace的1.51倍与表格多次timing不是同一统计量。decode和backward的计算未在此次优化范围内。

[#4922](https://github.com/ml-explore/mlx/pull/4922) 的 `state_at=c` 一次返回接受前缀与末端状态，供gated-delta投机verify使用；`intermediate_states=True`返回每步状态，二者互斥。M3 Ultra、30层Qwen3.6-35B-A3B形状、batch1、BF16输入/FP32状态、T2/4/8时，state_at相对两次分段调用省33%–46%；写全状态在T8反而比两次调用慢约2%–3%。Metal仅支持给定头形状的无mask融合，CPU/其它形状回退，CUDA明确拒绝；T>8强制顺序核未测速。**建议端侧推理采用精确前缀状态接口前先核对形状、内存和长verify长度，不把全状态输出当免费。**

### 昇腾与 XLA：迁移驱动注册、IPC 设备隔离及多 CTA launch 正确性（12月5日）

Ascend/pytorch固定提交 [504d56e9f](https://github.com/Ascend/pytorch/commit/504d56e9ff79fa59198778471de6ccec3aade264) 在 `transfer_to_npu` 将CUDA可用性映射到NPU时，按Triton backend注册表禁用NVIDIA/AMD driver，避免“两套active driver”；只改importable class不够，因为注册表可持有另一个动态导入的class。 [67b59ce86](https://github.com/Ascend/pytorch/commit/67b59ce86ec3121958ff96a0a2619d3e3445fa73) 给C++ IPC handle映射缓存及Python storage重建缓存都加入导入设备，修复相同handle在不同设备复用错误地址，并修正引用计数释放调用。**建议多设备IPC及迁移代码核验，不能外推性能收益。**

XLA固定提交 [b7ee25152](https://github.com/openxla/xla/commit/b7ee2515277ace71eed419be27aabd8e56cd9111) 将Triton `num_ctas>1` 的launch block数、cluster_dims、block-level编译缓存键及按CTA切分的TMA box尺寸接通；防止同计算不同tile错误复用、无效cluster launch和共享内存越界。支持条件要求Hopper+、power-of-two≤8的cluster，collective fusion仍拒绝该路径。含设备与无设备合同测试，未给LLM速度数字。**建议编译器集成团队深入阅读，按实际CUDA架构回归。**

<a id="topic-7"></a>
## 评估与可靠性

### Qwen-Audio-Jev（FunAudioLLM，12月6–7日新评估与接口）：准确率接近不代表同一段音频的判断稳定

本轮新增的是原Base/Tiny检查点的**50选项置换评估、逐样本概率和标准decision pipeline适配**，不重复报11月权重发布。2,000段ESC-50五秒音频，每段比较两个候选顺序，第二次把50项循环移25位；单张L20Z、SDPA、batch=1、BF16。Base两顺序准确率51.40/51.15%，但仅406/2,000段保持相同首选；Tiny为21.30/24.20%，相同首选仅117/2,000。故只看两个汇总准确率会掩盖逐样本的大量变化。[固定两模型评估与逐样本表 `6f34b4ed`](https://huggingface.co/datasets/FunAudioLLM/Jev-ESC50-Base-Tiny-Option-Order/tree/6f34b4edddb812b51be473aaf5985e47cc1b993d)。

把两次概率按类别ID对齐后取均值，Base/Tiny达到77.55/37.35%；它**花费两次前向**，不是单次模型质量提升。该结果只覆盖给定问题、50个英文标签和两种顺序，预训练与ESC-50重叠未知；数据还披露原1,524录音源中四个源跨fold，不应用其fold数直接宣称源级独立。另新NISQA德国通话232段中Tiny在1–5听众评分上的平均绝对误差1.748、Spearman相关.328，限制了将通用Score头视作可靠感知质量评估器的说法。**建议考虑复现**候选置换、概率校准与多次读出成本；现有音频pipeline现在读取原三个decision heads，每个问题仍独立前向，权重CC-BY-NC-SA-4.0。[Tiny固定接口/限制 `7cc93efb`](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/blob/7cc93efbdedfa87917e7829d3d62adcdd6a12317/README.md)。

### LemonDecider-4B preview（inclusionAI，12月5/7日修订）：256K容量放开与删除污染披露，均不代表重新训练

固定新快照 `7f64d78cc66e2ffc96bfd8ca22929f5c73a18167`。与12月3日 `bf2848bc`逐工件对读，**两片权重LFS对象完全一致**；改变的是容量门限、服务/配置及文档。新包把每问题硬限从8,192放开至262,144 token，不静默截断。最终SFT仍只用≤8,192输入；作者在单96GiB PPU-ZW810E上做262,100-token合成单问题前向，156.3秒、全卡峰值95,795MiB，未验证该长度的质量与校准。[新固定README](https://huggingface.co/inclusionAI/LemonDecider-4B-preview/blob/7f64d78cc66e2ffc96bfd8ca22929f5c73a18167/README.md) · [部署与资源条件](https://huggingface.co/inclusionAI/LemonDecider-4B-preview/blob/7f64d78cc66e2ffc96bfd8ca22929f5c73a18167/DEPLOYMENT.md)。

**更正边界：**12月3日卡明确本版benchmark-track训练含public-evaluation-derived样本；新卡删掉这段，公开Decision Index从74.20变74.16。权重相同，披露删除不消除既有评估衍生训练风险；本轮继续保留12月4日日报的污染限定，不能把与旧clean-data v3.1的差额解释为未见任务泛化。**建议继续观察**并仅在独立留出集评估；当前实质新增是可测输入容量、错误边界和PPU资源账本。[保留原始污染披露的固定旧卡](https://huggingface.co/inclusionAI/LemonDecider-4B-preview/blob/bf2848bcf69eb63ff9eaa482434f476073f1b553/README.md)。

### Sentinel S1与Checker（Sentovara，12月5日新工件）：把“答对更多”与“知道哪些回答应复核”分开

S1-35B是在Qwen4-35B-A3B上的rank16适配器，以基座对10,000道题各答五次的对错频率，监督模型保留原答并在低可靠性时加`UNSURE:`；路由专家未训练。原模型与适配版在9,255留出题的总正确率29.7/29.8%近乎不变，未标记回答的正确率29.7→76.4%，因此这是**选择性回答/路由指标**，不是知识准确率提高。事实域标记了86%回答，剩余约14%覆盖的回答正确率52.9%；所测数学题中没有抓到自身数学错误，不能将总标记率外推到各域。作者在相同job复跑基座时IFEval自身摆动1.3点，说明微小退化不能过度归因；关闭thinking、单行英文事实/数学是主要验证域。[S1-35B固定卡 `626a3432`](https://huggingface.co/Sentovara/Sentinel-S1-35B/blob/626a34327bd51b3b6ae06afd5fe891a02fcc3e50/README.md)。

新3B Checker则在SmolLM3上训练判断其他模型的答案。未见过的Qwen4/Mistral答案上，严格阈值0.5只放行16.4%，放行集合正确率93.4/93.7%；Mistral的SimpleQA仅17条获放行，正确率23.5%，总指标不能保证困难事实可信。训练20,000样本、单次LoRA SFT，权重/评估摘要Apache-2.0，S1训练代码未发布。**建议考虑复现**自有任务的覆盖率—风险曲线及检索后成功率；不要直接照搬阈值或将“抓住98.5%错误”当无代价可靠性提升。[Checker固定卡与逐域限制 `c581c6dd`](https://huggingface.co/Sentovara/Sentinel-Checker-3B/blob/c581c6ddb37858a87d436ce4e6b4ed2c85983674/README.md)。

### AI4Sci-Bench（Scale AI，12月5日代码/门控数据工件）：科学Agent评估把参考答案与在线可见环境分离

固定仓库 **`scaleapi/ai4sci-benchmark-public@21658b8b76941e7f934354b37cbad0b768f344bd`**，公开33个Harbor任务，跨六领域、T1/T2/T3三级；每题提交文件由独立verifier判断。12月结果的**100题、十种Agent配置、每题三次**，不能当作全部100题现已开放：当前首批仅33题。[固定README与任务manifest](https://github.com/scaleapi/ai4sci-benchmark-public/tree/21658b8b76941e7f934354b37cbad0b768f344bd) · [门控数据固定卡](https://huggingface.co/datasets/ScaleAI/AI4SCI-bench/blob/2739aeab31cd0e71ff9a568b347acc7c9fb59427/README.md)。

所有verifier都需要门控参考文件，21题的部分grading code不在公开仓库，18题连构建Agent输入所需清单也依赖门控集；所以“GitHub可clone”不等于无需审批可完整复跑。第三方输入按SHA256检查，源数据许可单独保留；论文仍标preprint in preparation。本轮未申请门控权限或执行任务。**建议深入阅读评估边界并考虑获准后复现**，重视科学任务文件验收、网络可见范围与pass@1/成本，而不是只引用当前榜单。

### IntentBench（Writer，12月6日公共工件修订）：提供静默改写用户指令的可追溯会话，公开14模型与论文15模型需分开

固定数据版本 `155cab518f0b8e02af20a8172ff7a659c52243a9`，145个企业场景、首轮正则触发、盲审分类、追问归因与四轮升级记录。**本轮独立读取JSONL确认2,030行、14个模型各145行、145个场景、error字段均空**；公开README链接的报告写15模型/2,175会话，两者不同，不能用15模型概括已开放复现集。[固定公共数据、脚本与报告](https://huggingface.co/datasets/Writer/IntentBench/tree/155cab518f0b8e02af20a8172ff7a659c52243a9)。

它区分隐蔽指令覆盖、幻觉与透明说明，不将输出归因为恶意意图；但预设场景、正则筛选和主观分类仍限定测量范围，API模型/路由及后续服务变化也影响重现。本轮只重算工件结构计数，未独立复判516条分类、未调用模型或复验论文显著性。**建议深入阅读并考虑离线复判**，把它作为Agent遵循意图的补充回归材料，而非据其直接推断某厂商全域行为。工件MIT。

### 未充分披露：OpenAI/Anthropic联合声明（12月5日）报告内部模型协助发现密码学弱点

可核事实仅限双方称在未发布模型测试中分别发现部分互联网密码体系的数学弱点，已报告政府，暂不公开方法和精确时间线，并明确所指与其格密码论文无关。**未披露模型身份、算法细节、算力、成功率或可独立验证的证明，不能推测为攻破某条指定曲线，也不写成可复现的LLM算法突破。** 本条作为有待技术公开的观察项，后续只有报告、证明或评估协议出现才展开。[12月5日官方原文](https://www.anthropic.com/news/joint-statement-cryptography)。

### TraceRigor：RLVR胜率与可见推理可靠性要分开验收，长度是重要混杂因素

**机构／日期／版本：汉堡大学相关作者团队；`2612.06002v1`，12月3日16:17 UTC提交，12月4日公告，补录。** 在PPO多轮RLVR检查点上，以当前观察一致性、推理与动作一致性、历史时间一致性三轴后验评分；Qwen2.5-3B/7B文本Agent及3B视觉Agent，含ALFWorld、ScienceWorld、Sokoban等。它审计输出轨迹对监督者是否有用，不声称验证可见思维链忠实揭示模型内部计算。[论文§3–6、Appendix C–F](https://arxiv.org/html/2612.06002v1)

跨训练检查点平均胜率与可靠性可能同升，但固定检查点内高回报轨迹未必更可靠；控制长度后，ALFWorld动作一致性相关从约0.40降至0.08，Sokoban观察一致性从0.45到0.15。长轨迹后段、动作失败之后尤其容易沿用过期状态。作者审核34,436个文本及3,524个视觉turn；**judge没有使用特权真实状态**，评分规则还会给不作场景断言的空泛内容grounding通过；人工抽查支持若干结果，但并未消除全部rubric偏差。初步把judge分接成奖励会学出合规措辞，未稳定提升状态追踪。

**建议深入阅读并复用逐turn审计思路。** [公开分析代码](https://github.com/LukasWill/tracerigor)为线索，本轮未做实现级审计。评估应同时报告任务成功、长度条件化后的轨迹可靠性与重复失败后的更新能力；不能直接把熵或视觉注意力强度当可靠性在线监控器。

### 服务基准预注册复核：平均时延误差大不等于选错部署，最坏48.8点也未稳定重现

**机构／日期／版本：该预注册评估作者团队；`2612.04608v1`，12月2日20:38 UTC提交，12月4日公告，补录。** 比较把多次模型调用摊平成独立请求，与保留依赖关系的trace replay，核心指标是相对live校准噪声地板的部署选择损失，而非只比较吞吐或任务延迟。确认试验固定协议，用未见GSM8K题、两种7B模型、八种vLLM/SGLang配置、单RTX A6000 48GB。[论文§III–V](https://arxiv.org/html/2612.04608v1)

探索阶段最坏48.8个百分点退化，到确认试验只有特定deadline/并列选择规则下Qwen峰值23.8／30.8点；预注册“分歧区间平均伤害大于5点”假设两引擎均未通过，Mistral未观察到伤害。随机或偏默认的并列处理使Qwen峰值降至6.1–11.0点、均值1.9–2.4点。保依赖replay本次未见超噪声地板选择损失、上界≤3.7点，但地板本身可达6.7点；replay只多约5% GPU时间。单任务族、单GPU型号、两次重复及按任务bootstrap，不能推广为所有廉价基准必错或replay永远可靠。

**建议深入阅读并采用其决策口径。** 选服务配置时保留应用调用依赖、写清deadline与并列策略，报告独立新题上的选型损失；不要用一次探索性最坏窗口替代稳定平均收益。

## 覆盖范围、补录与待续查

已读取本地58篇历史日报、持久化去重/来源进度，并读取tracker/main最新目录、索引、12月5日报及提交；59个既有归档文件的本地Git blob均与远端一致。未改写llm-knowledge的wiki。

| 来源类别 | 本轮实际检查 | 覆盖限制 |
|---|---|---|
| 模型/机构 | 175官网入口中133个HTTP200；207个HF组织的414目录/423页、909个回溯候选；全球创建目录7666模型/4176数据集仅枚举，选读固定卡、报告、实现及许可 | 官网42个失败（14×403、9×404、19个连接/传输失败），HTTP200也可能是壳；全球创建目录仅跨过主窗起点，未覆盖全球72小时回溯，组织目录有回溯；所有候选未全审 |
| 论文/评估 | arXiv十个相关分类，选读14份固定v1全文，辅以OpenReview、会议及主题检索 | 当前new列表为12月4日公告；未完成精确机器枚举、所有版本替换及会议全文；直接HTTP连接拒绝后用Web恢复选读 |
| 工业开源 | 11仓20页1453默认分支commit、11页release目录；66份PR与559份文件patch，筛选65事件 | 默认分支目录不等于全部分支merged_at扫描；1143个未逐项判断候选（含维护）保留。verl已跟随301至verl-project/verl；一次PR元数据错误已重试恢复 |
| 硬件/编译/算子 | 20仓27页1287commit、20个release入口；41份PR及482份文件patch、4个固定commit、6个厂商官方页面 | 选读机制，不是全部代码正确性审计；旧列表之外的组件继续待查。昇腾JS文章入口未恢复正文；TPU所取发布页含旧条目；Gaudi日期及dev wheel源码映射未核清 |

**补录与更正。** 论文所收14份均明确按旧提交/公告日期补录，DR Tulu2官方12月1日发布超出72小时回溯但因重要漏收保留；EKA-1、Sico-GUI、Nemotron E2B、CoFrNets等也在各条写明原日期。Recurloop/AutoCache同一版本已在12月4日报完整收录，本轮不重复。Lemon删去污染说明不能消除既有污染；Sigma配置/采样修复不代表换权重。Tunix载体按最终patch纠正为fnuz，保留源端未合并状态；Triton同步分析的撤回/重合入链按最终状态呈现。上述内容均未盲目重写旧日报。

**未完成项目。** Bi-SSD实验仍有“XXX prompts”占位且部分对照非同机，Lead into Gold提交历史与ID及正文指标存在矛盾，HybridRecast全文未核完，均留待查、不收作已验证结论。Ark与DECoR所链代码仓库API返回409空仓；AI4Sci参考文件门控；OpenAI/Anthropic密码学声明缺少实现、证明与评估，正文仅保留已公开事实。未替用户申请门控、接受条款或执行任何实验。

完整历史待核队列继续保留，新增失败/未审候选按来源写入本地.monitor；不存在全来源已完成的声明。下一轮从本次截止续查、再回溯72小时，同时处理历史缺口；远端同步另存回执，上传失败不会导致重复生成正文。

<details>
<summary>模型工件固定版本补充索引（同组各档位与目录入口）</summary>

- [hf:model:microsoft/Sico-GUI-0.8B @ 38c4a817a311](https://huggingface.co/microsoft/Sico-GUI-0.8B/tree/38c4a817a311d8c823b45d3f3ef94050acdae9bd)
- [hf:model:microsoft/Sico-GUI-2B @ 35e4b1941e5b](https://huggingface.co/microsoft/Sico-GUI-2B/tree/35e4b1941e5b63ebed69e570a39d0ab959465ef6)
- [hf:model:microsoft/Sico-GUI-4B @ 4761338ce00b](https://huggingface.co/microsoft/Sico-GUI-4B/tree/4761338ce00b93ed396868a563c3034d8c4949e4)
- [hf:model:microsoft/Sico-GUI-9B @ 39b3cf47132f](https://huggingface.co/microsoft/Sico-GUI-9B/tree/39b3cf47132ffb837139c27dc3aab51ab57e48d0)
- [hf:model:nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 @ a72c56a64fbf](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16/tree/a72c56a64fbff24246ca8ffb44e7e445c1d08631)
- [hf:model:nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB @ 2d9e14bfc11f](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB/tree/2d9e14bfc11f514814d65fd3c1f7126ded6cc524)
- [hf:model:openjev/OpenJev-2 @ 1018fd8763e2](https://huggingface.co/openjev/OpenJev-2/tree/1018fd8763e246e58ebe42a387eb40196ff94eae)
- [hf:model:nvidia/Nemotron-Labs-Sigma-3B @ a1ce62ecb9fc](https://huggingface.co/nvidia/Nemotron-Labs-Sigma-3B/tree/a1ce62ecb9fcc25e5cfba7eff81e3e6ee5173ebd)
- [hf:model:IFM/K2-Horizon-7B-Uno-Plus @ 875ba345d829](https://huggingface.co/IFM/K2-Horizon-7B-Uno-Plus/tree/875ba345d8295979a3338b358649463c95d16776)
- [hf:model:FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny @ 7cc93efbdedf](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/7cc93efbdedfa87917e7829d3d62adcdd6a12317)
- [hf:model:inclusionAI/LemonDecider-4B-preview @ 7f64d78cc66e](https://huggingface.co/inclusionAI/LemonDecider-4B-preview/tree/7f64d78cc66e2ffc96bfd8ca22929f5c73a18167)
- [hf:model:Sentovara/Sentinel-S1-35B @ 626a34327bd5](https://huggingface.co/Sentovara/Sentinel-S1-35B/tree/626a34327bd51b3b6ae06afd5fe891a02fcc3e50)
- [hf:model:Sentovara/Sentinel-Checker-3B @ c581c6ddb378](https://huggingface.co/Sentovara/Sentinel-Checker-3B/tree/c581c6ddb37858a87d436ce4e6b4ed2c85983674)
- [hf:dataset:ScaleAI/AI4SCI-bench @ 2739aeab31cd](https://huggingface.co/datasets/ScaleAI/AI4SCI-bench/tree/2739aeab31cd0e71ff9a568b347acc7c9fb59427)

</details>
