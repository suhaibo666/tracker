# LLM 技术动态日报 · 2026-12-09

- **主扫描窗口（Asia/Shanghai）：**（2026-12-08 08:56:47，2026-12-09 08:56:59]。
- **72小时补漏回溯起点：**2026-12-05 08:56:47；从上次成功归档的发现截止续查。历史未完成区间继续保留，不把本轮目录枚举等同逐项核实。
- **实际生成时间：**2026-12-09T09:22:39+08:00（Asia/Shanghai）。全文工程事件日期另注明UTC，论文提交、目录公告和工件更新分别记录。
- **证据口径：**关键结论已打开一手材料；所有实验均为作者／项目方报告，本轮未做设备实验、训练、压测或付费模型调用。除明确标注的release，合入项只代表相应分支状态，不能推定发行包已包含。

本次重要变化：

- **开放模型与训练工件：** 本轮追踪SPECTER3科学表示、Sage-Evolve和Basil小模型等增量；权重实交付、训练代码、报告与许可证分开核对，冲突数字保留来源版本。
- **预训练与后训练：** 许可友好数据的可塑性证据伴随明确污染；Muon清动量只在已知数据切换时成立。SN-Bridge、因果扩散cd1及轨迹回放蒸馏均有值得复现的机制，也保留单训练seed、质量回退和工件缺口。[预训练](#section-2) · [后训练与系统](#section-3)
- **确定性需要成本预算：** AITER新增批量不变decode，MI350X单请求32K时核耗时可为默认15.5–17.1倍；SamePath跨厂商逐位一致同样显著牺牲吞吐。低精度scale、采样stride、FMA和归约树必须联动检查。[推理优化](#section-4)
- **正式版本与主干分开：** vLLM0.35.0需要审Python／CUDA／旧功能迁移；Ascend0.30.0.post2维护线强调KV正确性，恢复保守屏障也可能损失吞吐。分支PR与当天其它主干能力不自动进入正式包。[开源工程](#section-5)
- **长上下文收益不能只报倍率：** MEMENTO、混合KV命中和HiSparse服务结果多由容量／排队改善驱动；同batch、单请求时延、提前结束请求、重复输出与最终版本未复测均有不同结论。Ergo89,500 tokens/s/GPU包含缓存输入，不是纯输出吞吐。[推理优化](#section-4) · [硬件软件协同](#section-6)
- **优先处理静默错与验收盲点：** THD未初始化尾行、融合交叉熵、递归状态／页映射、weight-sync格式及释放顺序有具体修复；奖励作弊“修好后再RL”与相关多数评审提供重要负结果。[评估与可靠性](#section-7)

常用术语：MoE为混合专家，RL为强化学习，KV为键值缓存；BF16/FP16/FP8/FP4表示相应浮点格式。TP/PP/DP/EP/CP分别为张量／流水线／数据／专家／上下文并行，PCP为预填充上下文并行。TTFT为首词元时延，TPOT为每输出词元耗时，SLO为服务目标，goodput为满足约定SLO的有效吞吐。CI为持续集成检查；作者标注的GPU/NPU测试不等于本轮复现。

目录：[模型与技术报告](#section-1) · [预训练与架构](#section-2) · [后训练与训练系统](#section-3) · [推理优化](#section-4) · [开源工程](#section-5) · [硬件软件协同](#section-6) · [评估与可靠性](#section-7)

<a id="section-1"></a>
## 模型与技术报告

### SPECTER3 / SPECTER-Bench（Ai2，12月8日正式公告）：科学检索将任务指令、假阴性处理和有选择的教师蒸馏一起开放

为解决通用嵌入器对科学查询/专利语义适配不足，四档模型从Harrier270M/0.6B、Octen4B与pplx0.6B分别微调；前三档输出单向量，late每词元输出128维向量。训练每行10个困难负例加批内负例，ModernBERT先滤假阴性，再按任务选择zerank-2的KL（Kullback–Leibler）蒸馏：教师弱于学生的引文片段、实体链接、作者消歧三任务关闭教师。文档不带任务提示，只给非对称查询加指令，可一次建库跨任务复用。dense只训练至4096词元，支持读取32K不等于32K长度训练；late为8192。[53页报告§3–4、Tables4–5](https://allenai.org/papers/specter3) · [固定base卡/配置](https://huggingface.co/allenai/specter3-base/blob/6bacee4d34e870d3ea41680d2e176f46d844e5d4/README.md) · [代码`82dedacf`](https://github.com/allenai/specter3/tree/82dedacfb3ca96840c13c223633bd9b408de78d3)。

54个测试集按集合等权，base的nDCG@10为0.828，对SPECTER2为0.721、原Harrier0.792；48个足够大语料池的Recall@100为82.4%，原Harrier79.6%，large83.8%。这是经GPT-6.1重判负例的科学/专利协议，17个同训练任务测试集、9个未训练任务及28个test-only集应分别读；不是通用RAG或答案正确率。**本文固定报告口径**：报告Table2为828K条去重发布样本、quote重复后的epoch862K，数据卡仍写10.3M筛后/684K用于训练，且举large0.847与报告0.845不同，尚待维护者统一；不能混拼卡片数字。Matryoshka截短/二值可压索引；late逐词元索引成本更大。**建议复现自己的检索集合并考虑替代SPECTER2。** small必须eager attention，否则混合长度批嵌入会损坏，32K在其eager实现上峰值约45GB；base单A10080GB、BF16、batch8×4096约20篇/秒，不能套成在线查询服务吞吐。模型/过滤器Apache2.0；部分数据提供重建脚本而非重分发。小档训练硬件在报告A100与卡片H100间不一致，暂不据此做训练算效比较。[数据v1.2固定卡](https://huggingface.co/datasets/allenai/specter-bench/blob/7bdefaee40448feaf3f5d322e9a3b404a849cde3/README.md)。

### Sage-Evolve-35B（上海AI Lab，12月8日实际权重）：把自动后训练框架的结果变成可下载模型

本轮实质变化是22个BF16分片在09:04–10:13UTC陆续交付，非12月3日仓库创建即已有权重。模型从Qwen3.5-35B-A3B-Base起点做后训练；最新卡以黑盒能力观测驱动“诊断→方案→造数→训练→验收”，模型停滞时更新任务库；宣称隐藏评测题目和评分逻辑以减少直接定向刷分，但不能据此证明无泄漏。固定配置为40层、每4层1个全注意力、256专家选8加共享专家、262144最大位置，模型卡称35B总参/3B激活。配置保留视觉模块，不代表本轮已验证视觉能力。[固定卡与配置`c411848d`](https://huggingface.co/internlm/Sage-Evolve-35B/blob/c411848dbe0badadb89ba2107dbf560996252d28/README.md)。

作者同表MRCRv2-256K为95.84对Qwen3.5-35B-A3B39.32，IFBench84.20对66.66；各评测有不同裁剪、judge与64K–512K输出上限，不能当等token预算的通用胜出。最新说法是同规模10/14项领先，不能沿用旧9/13叙述。MIT权重已见，完整训练token、算力、所有迭代选择与新版技术报告仍未披露（卡仍coming soon）。**建议考虑复现长文/指令任务并核训练侧与观测侧隔离**；不要从框架开放直接推断其全部宣称已有独立验证。

### Kumo Labs TLP（NVIDIA/Stanford，报告12月7日v1；12月8日工件快照）：把表格上下文压成固定数量软词元再与领域文本联合判类

普通LLM把每行展开成文本会耗尽上下文，表格基础模型（TFM）又不擅长用表/列/任务描述。TLP在Kumo编码器分类头前截取查询行表示，经MLP投影成最多8个视图词元，与列描述、数值分位数和可学习表/列词元共同送入Nemotron3 Nano4B；在单一答案位置对类字母logit归一化，不自回归生成推理链。冻结骨干、两侧LoRA及投影/软提示共同训练，68153张合成表、10000步、8张80GB GPU；**不是每个业务表再训练一个LLM**。[`2612.11190v1`§3–5、App.C](https://arxiv.org/html/2612.11190v1) · [固定配置/工件](https://huggingface.co/nvidia/Kumo-Labs-Tabular-Language-Predictor/blob/7845444f9c737d1110c06168ed271625f50e6290/README.md) · [实现`KumoLabsTLP._forward`与`_Projector`，`1f35e811`](https://github.com/NVIDIA/structured-data-models/blob/1f35e8113488e6ca01c0bf27ea258fd009388f39/sdm/models/kumo/tlp/model.py)。

31表限制最多8类/100列、足够8192上下文行，采用自定义划分、同上下文3种子，描述经验证集优化。Kumo每视图另有262144单元预算，过宽表会保留较早的上下文行，8192行并非任意列宽保证。两行上下文时，**Kumo/Nemotron相对Kumo的平均二分类AUROC提升19%；22%是另一TabICL/Qwen变体**。行数增多后优势收窄，部分文本丰富二分类仍可略落后TFM；语义信息价值与统计样本量互补。单A10080GB、100查询一批、一次预热后三次中位、每次清prefix cache：图1的Kumo相对文本化Nemotron快15倍，49倍属于Qwen变体，均非通用服务吞吐。模型权重分OpenMDW1.1与Nemotron组件许可。仓库11月已创建且12月8日history squash，首次公开时间未证实。**建议深入阅读并以自己的少样本分类表复现，不直接迁移原榜单排名。**

### Magenta RealTime3（Google DeepMind，12月8日公告；权重12月7日）：全双工条件输入与320ms前视预算一起训练

2.3B编码器–时间/深度解码器在40ms音乐帧上持续接收实况音频、风格和乐器角色，通过流式cross-attention条件化输出；训练时按距离丢弃历史输出自注意力（DAD，Distance-Aware Dropout）并加噪，迫使模型利用输入而非只续写自身。固定8帧因果偏移让输出预测320ms后的帧，以覆盖采集/codec/推理/I/O；**320ms是前视预算，40ms是帧周期，都不等同端到端延迟**。MLX/C++引擎用固定滑窗KV、8bit量化及单次classifier-free guidance蒸馏，官方称可在Apple Silicon实时运行。[官方技术说明](https://magenta.withgoogle.com/magenta-realtime-3) · [固定模型卡](https://huggingface.co/google/magenta-realtime-3/blob/d432ee581d834114ee99e1b11cca1b1d91f5b61b/README.md) · [代码`adac8156`](https://github.com/magenta/magenta-realtime/tree/adac8156e32696298a608349cbe8e8232fcef6c1)。

约71000小时主要器乐库存音乐、TPU训练，未给完整训练预算/芯片与质量量表；新版技术报告和量化评测仍待发布，DAD的训练机制按官方说明，不能把推理代码视作训练复现。模型卡接收8级、输出12级RVQ（残差向量量化）词元，音频为48kHz立体声；支持连续流不代表任意长程曲式规划，主要器乐、非词汇人声与风格覆盖有边界。代码Apache2.0、权重CC-BY4.0。**建议考虑复现真实音频接口下的同步和角色响应，先校准I/O偏移。**

### Nano Banana3（Google，12月8日）：局部编辑、透明度与图层控制升级，内部评测也有退步项

官方卡说明从Gemini3.6 Flash适配，部分扩展能力依赖其他Gemini模型；新增局部/蒙版编辑、图层分解与透明背景，不能把所有产品工具都归因单一新主干。内部thinking协议中，精确编辑0.824对2.1版0.701，文字渲染0.716对0.592；风格化偏好Elo却1040低于旧版1098，颜色控制也低于同表GPT-Image2.5。这些是内部人类侧比/自动评分，未公开足够数据/种子，不能转述全面领先。[固定观察模型卡](https://deepmind.google/models/model-cards/nano-banana-3/) · [官方发布说明](https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/)。

通过产品/API分发，本轮未验证调用；训练规模、硬件与独立新架构未充分公开，小字/长段文本、人物一致性、局部指令和偶发超时仍是已知局限。**建议在设计资产链上考虑复现“反复局部改动能否保持其余区域”，保留负对照和回归任务**；不凭示例图片得出训练或推理效率提升。

### Qwen-Audio-3.1-Understanding（阿里云，12月8日接口更新）：统一提示驱动转写、说话人归属与声音事件理解

同一个音频语言接口支持转写、说话人标签/时间、环境声与音乐描述、问答和事件定位，面向混合音频理解；北京/新加坡均列正式模型ID`qwen-audio-3.1-understanding`。当前一次只能提交**一个音频、单轮请求、最长10分钟且不超过2GB**；支持文本结果流式输出不意味着输入为实时全双工。功能列表虽提到借助既有转写及跨片段说话人一致性，API当前仍只支持单轮，应用需自行组织上下文。[官方12月8日发布目录](https://www.alibabacloud.com/help/en/model-studio/newly-released-models) · [音频理解契约](https://help.aliyun.com/en/model-studio/audio-understanding)。

未公开新架构、训练规模、WER/DER（词错误率/说话人错误率）与硬件对照，也未核到这一路理解模型的开放权重；不能把Jev语音生成工件当其权重。**建议继续观察并按业务噪声、重叠语音和时间定位分别验收**，不要只测纯净转写后外推全部音频能力。

### HappyWan / Prime（阿里云，官方目录12月7日，文档12月8日）：长片段与全模态参考扩展API契约

官方入口列文本/图片/视频/音频输入，支持文生、首/尾帧、参考生成及视频延长，输出480P/720P/1080P、最长45秒；Prime列为相同能力的较快档。这里确认的是可见服务契约，未打开到训练架构、权重或可比较实测；**不将45秒片长写成45秒生成时间，也不对Prime给出未测倍率**。[官方模型详情](https://www.alibabacloud.com/help/en/model-studio/happywan) · [发布目录](https://www.alibabacloud.com/help/en/model-studio/newly-released-models)。**建议继续观察并以多参考一致性、局部编辑保持和音画对齐分别测量**；官方首发日为12月7日，不能机械沿用媒体12月8日当首发。

### WorldGround3D正式报告与Stage2标注（PolyU等，论文12月7日v1、工件12月8日）：填上训练数据与相机泛化消融证据

昨日模型权重不重报；本轮新增27页`2612.11709v1`与可直接训练的Stage2标注。报告在10%训练数据下去掉虚拟深度归一化，未见相机Argoverse2的ODS从45.28降至25.70，而ScanNet53.13→52.11，表明跨相机焦距处理对外场泛化的影响不能从室内集代替；排除WorldGround3D-1M的语言指令，主基准ODS50.87→40.95。以上为作者受控消融，非新模型相比昨日又涨分。摘要写最强基线差11.0，与正文Table2及§5.1的56.31对42.06（约14.3）不一致，引用以后者为准并保留冲突。[论文§5.2、Table6及App.D](https://arxiv.org/pdf/2612.11709v1)。

新`annotations.json`在Hub确有**42956007398字节**LFS对象及索引，旧快照没有该文件；索引声明478110条records、重采样后512000个epoch_samples，不宜称512000条独立新样本。新标注覆盖15个3D源，256全局批、2000步是模型既有Stage2方案，此次只是交付可直接读取的文件，不是又训练一轮。全量约2.67TB数据未下载逐项核哈希，各源许可仍分别适用。**建议考虑复现相机归一化消融和训练配方，先用分区/索引校验建立输入一致性。**[固定数据卡](https://huggingface.co/datasets/VCLab-PolyU/WorldGround3D-Data/blob/5b100711835f7d2676d2e150c9f1420f137458e6/README.md) · [固定Stage2索引](https://huggingface.co/datasets/VCLab-PolyU/WorldGround3D-Data/blob/5b100711835f7d2676d2e150c9f1420f137458e6/posttrain/annotations.json.index.json)。

### Xing-VL2.0-Decision-20261208（XingChen-AGI，12月8日）：把27B视觉语言骨干改成一次前向的类型化决策器

Qwen3.8-27B骨干替换255路线性readout，取末词元隐态，按给定1–255个选项softmax并用温度0.9020校准；全注意力层改双向，GDN递归仍因果。输入可含状态和最多4张图，提供choice/yes-no/等级评分。**这不是生成式聊天接口**；按因果LM加载会改掩码和预测，必须用随附loader或固定vLLM0.32.0 pooling插件，且不支持KV复用。[固定卡与配置](https://huggingface.co/XingChen-AGI/Xing-VL2.0-Decision-20261208/blob/44cbea8598dbf611a5a52326854b25544ed47a5b/README.md)。

作者在公共Decision Index Vision0.3的12210行、11基准上给80.27，100%完成且零错误；这不是完整官方榜单分数（Full尚需私有半集），也不是80.27%准确率。BF16约48.6GiB权重、建议一张80GB卡或TP，32K输入与每图1.64MP；图像精确字节无重复不能排除语义泄漏。soft-label CE微调/冻结视觉塔后做温度拟合，标量校准不保证域外可靠。**建议考虑复现路由/判题/视觉选择任务，并显式加入“以上皆非/证据不足”选项**，概率仅在给定候选集内归一化。[公开视觉结果](https://huggingface.co/datasets/XingChen-AGI/decision-index-vision-results/blob/b302930ac5263b14535c6990d6dd3ef79ab21764/README.md) · [公开文本结果](https://huggingface.co/datasets/XingChen-AGI/decision-index-text-results/blob/30d962e4a83892ca19d8a86473ffc71e8b23f5c6/README.md)。

### Dragon-1.0（作者署Facemind Research Asia，12月8日工件）：动作条件视频续写的状态回馈，不是循环深度压缩

冻结Wan2.2-TI2V5B骨干，加attention LoRA、动作条件编码和末8块调制；每轮把末尾生成帧作为下一轮视觉历史，再输入14维关节动作。公开adapter与控制器代码，仍需外部Wan骨干/VAE及能注入action_emb/action_mod_emb的推理runner；49帧/段、9历史帧、30去噪步、640×480/24fps是生成配置，**不是24fps实测吞吐**。[固定模型卡/工件](https://huggingface.co/hongyyyyy/dragon-1.0/blob/1859d21d45bd096592528bd4e9d6b39f7d342987/README.md) · [固定英文报告](https://huggingface.co/hongyyyyy/dragon-1.0/blob/1859d21d45bd096592528bd4e9d6b39f7d342987/docs/technical-report-en.pdf)。

报告WorldArena16归一化指标的EWMScore56.59，低于引用的官方33B MiniMax-H3配置59.09；卡片挑出的内容一致性/物理/3D组均分有胜出，不能转成整体领先。本文未充分提供同协议重跑、全部复现实验/硬件预算与长滚动失效曲线，比较还跨模型规模；权重CC-BY-NC4.0。**建议继续观察并以长滚动误差、动作帧对齐和整体16项指标验收**；不能把“loop”名称类比为参数压缩或实时机器人控制已达标。

<a id="section-2"></a>
## 预训练与架构

### Basil-1B（Basel/Rhine AI Lab，12月8日工件）：少预算循环深度的均匀态块扩散，必须连同质量–速度曲线读

固定配置14个独立块（前2、共享核心5、后7），推理核心循环4次即29块执行；训练每批随机1–4次并反传，参数约10亿。32词元块从随机词元逐步修正，已提交块作为缓存；另有loophole把前去噪步隐态回注。89B指从随机初始化至发布的总训练词元，预训练43.7B、SFT约45.3B；约1900GPU小时含约410小时RL，数学RL使用32GH200，其余主要8H200。**22倍少数据是作者选定对手及部分FLOPs反推估计，不能当跨模型等质量算效定律**。[固定base卡/配置](https://huggingface.co/Rhine-AI/basil-1b/blob/4a6f256d268118832c62fa6e27aa2df9c3d3bd75/README.md) · [官方细节](https://basil.rhinelab.ai) · [推理代码`e3a743a2`](https://github.com/Rhine-AI-Lab/basil/tree/e3a743a21e294576e3daacb8799cbf51a4f2185c)。

单H200、batch1、GSM8K/MATH500/MBPP/HumanEval全2483题四任务等权：推荐FP8 Gated-OF为49.71%/1185词元秒，无损自投机FP8为49.97%/749；TSD最大速度47.10%/1459、峰值质量BF16为50.93%/903，不能拼成“51%且1459”。FP8静态逐tensorE4M3、输出头BF16；continuous-batch的13460是batch64系统吞吐、每请求210，来自GSM8K的另一协议。跨模型各用常用engine/精度/思考策略，短代码例子无思考Qwen有时先完成；高token速率不是更短答案时间。仅英语数学/代码、GPQA约26–31%、batch布局影响随机起始噪声；本轮公开代码仅推理部分，完整训练交付、技术报告与明确许可文件尚未核到。**建议深入阅读并复现循环次数、去噪提交与精度的同质量对照，保留多seed。**[TSD固定卡](https://huggingface.co/Rhine-AI/basil-1b-tsd/blob/d7b35d413d3fcb9c174b7e52e7dcd61f161af283/README.md)。

### 许可友好预训练：推理数据提前混入，改变的是后训练可塑性

**机构／作者团队：Freiburg、LAION、JSC、OpenEuroLLM等。** `2612.10296v1`；2026-12-07 04:07:13 UTC提交，12月8日目录公告，补录。

1.7B模型、300B预训练词元、四种语料的有无推理/指令数据析因对照：额外子集约占42.1%，始终随机混合，并非先后课程。随后固定Tulu3监督微调/直接偏好优化，再加相同30K OpenThoughts3，检验许可约束与配方组成是否混淆。[方法§2、Tables 1–2](https://arxiv.org/html/2612.10296v1)

作者报告：未增强CommonPile的推理后训练终点7.5分，增强后38.0；MixtureVitae34.1。**完整榜单有明显训练重叠**：其推理池匹配211/500 MATH500、25/30 AIME24。移除共同识别项目后MATH500增益仍+41.9点，但代码缺少逐题记录，部分汇总不能净化；三seed是解码重复，未测训练方差，通用语言理解差距仍在。

**建议深入阅读其配方和污染审计。** 增量是用相同后训练检验基座的“可训练性”；不要按base榜单选料，也不要把完整榜单当纯保留测试或外推大模型。[固定9cba79df结果重建仓库](https://github.com/MixtureVitae/permissive-post-train/tree/9cba79dfe94d4e11cc5133eda2fd2e9afc06f962)提供记录/表图重建，不能混作完整从零训练工件。

### DHA：跨层混合先按注意力类型分库，低训练loss不保证下游更好

**机构／作者团队：南北阁实验室、北京大学。** `2612.09634v1`；2026-12-06 11:21:45 UTC提交，12月8日目录公告，补录。

Depth Hybrid Attention在时序注意力前，对同词元的较早层表示做深度路由；GQA/SWA按KV组、MLA在潜空间、KDA加入归一化感知尺度，并将异构层分库，避免混合表示失配。[方法§2、实验§3](https://arxiv.org/html/2612.09634v1)

2B循环Transformer、100B词元，全局/局部分支1:4：八项均分GQA+SWA37.84→39.68，MLA+KDA39.12→40.92。共享库训练loss反而更低（1.9003对1.9035），但下游落后隔离库2.04点，提供了直接负对照。结果限20层、中间10层循环三次的设定；这些是质量分数，未证明整机训练或解码提速。

**建议深入阅读并考虑架构消融。** 价值是用分库保留混合注意力的缓存约束，不能据“额外开销小”推服务吞吐。[固定87c405e1](https://github.com/Nanbeige/Depth-Hybrid-Attention/tree/87c405e15446b722abd7fbdd74145e0e44ec5ffa)可见参考模型代码，本轮未审执行路径。

### Muon数据切换遗忘：清矩阵动量有效，整体重置优化器反而有害

**机构／作者团队：Yanxi Xu等作者团队。** `2612.10927v1`；2026-12-07 12:16:32 UTC提交，12月8日目录公告，补录。

已完全移除旧数据源时，Muon的有限步Newton–Schulz谱映射会让旧动量的影响在早期饱和；把缓冲减半不等于把更新影响减半。作者比较已知切换点仅清矩阵一阶动量、学习率重热与旧样本回放。[方法§4、Tables 1–2](https://arxiv.org/html/2612.10927v1)

8层、1024上下文、同批序列，从FineWeb-Edu转Python；宽2048的405M非embedding参数模型三seed，清动量让终点旧源loss下降0.125–0.130 nats/token，新源还略好；OLMo-2-7B两流下降0.086–0.103。公平地双方都清后，Muon额外遗忘缩小55–62%。整体重置AdamW还会因第二矩归零放大首步，回放比清动量更强。

**建议已知阶段切换时考虑复现，并保留回放对照。** 自动切换检测两方案均失败；旧数据占1/4或长退火时收益显著缩小，不能用于所有持续漂移。主设定仅三seed，未保留其终点权重；本轮未核到官方代码入口。

<a id="section-3"></a>
## 后训练与训练系统

### SN-Bridge：把重要性权重和中心化联合归一，稳定高陈旧度异步RL

**机构／作者团队：Zehua Liu等作者团队。** `2612.08480v1`；2026-12-05 01:57:51 UTC提交，12月8日目录公告，补录。

SN-Bridge从旧采样器独立抽8个shadow词元，与真实词元共同按新旧概率比的0.5次幂归一，令有限样本下的基线平移不变；shadow不生成后续轨迹。它修正词元条件分布，不修正前缀访问分布，也不是对原始策略梯度无偏。[方法§3、Table 2](https://arxiv.org/html/2612.08480v1)

Qwen3-4B/30B-A3B、16/32张RTX5090，BF16学习器对FP8 rollout及NVFP4 KV，DAPO12288、8回答/题、8K输出、768更新、权重滞后32–63步；七数学集avg@k均分，Top-32中心化→SN-Bridge分别31.75→32.69、30.66→39.31。30B关闭路由重放，主实验单训练seed；4B的γ=0 MC中心化终点33.10高于γ=0.5的32.69，后者Val峰更高，且AIME24/HMMT仍有退步。

**建议深入阅读并考虑原有异步链路对照。** 更少元数据和loss路径少通信有价值，但完整候选输出头融合仍是后续工作，不能把目标公式成本写成已实现全训练加速。本轮未核到官方实现。

### cd1：连续提交才有因果扩散的精确轨迹似然，RL目标要匹配实际解码

**机构／作者团队：香港科技大学。** `2612.11346v1`；2026-12-07 15:53:46 UTC提交，12月8日目录公告，补录。

因果扩散模型若先提交右侧高置信词元，会在左侧尚未确定时固定结构；cd1每轮只提交最左侧连续片段，并用可在一次前向精确求得的实际轨迹似然构造ELPO重要性比。区别于把模型当普通自回归策略或采用双向扩散近似。[全文§3–5、Tables 1–3](https://arxiv.org/pdf/2612.11346v1)

WeDLM-7B、温度0.1、阈值0.2、16次解码，连续顺序令代码平均准确率53.7→63.9，tokens/forward1.45→1.54。RL用7B/8B、LoRA128、256rollout/步、窗口16、最多1024词元；统一rollout/优化协议后，8B代码均分ELPO57.6，对最强其他目标44.2。RL主表是四次解码方差，不是多训练seed。

**建议考虑复现目标与解码顺序的匹配。** 适用于因果掩码，不推出双向扩散同样成立；tokens/forward不是墙钟。HTML正文为空，本轮改读19页PDF；论文声明公开代码，但本轮未审实现/训练硬件。

### OPHD：学生回放教师刚训练过的轨迹，节省独立rollout并非省掉教师

**机构／作者团队：Microsoft Research。** `2612.08251v1`；2026-12-04 19:51:26 UTC提交，12月8日目录公告，补录。

Off-Policy Hindsight Distillation让教师正常跑组相对策略优化（GRPO），每8步冻结一个“已学过这些批次”的教师；学生按序回放教师轨迹，用重要性权重与有界词元分数训练，不另采样学生轨迹。多域版本各有一个在线教师。[方法§3–4、Table 2](https://arxiv.org/html/2612.08251v1)

Qwen3-8B思考模式、指令/搜索/工具三域各约1000题、batch32×8回答、186步：MOPHD均分38.9，对GRPO35.7、MOPD36.9；相对平均步时1.15，对MOPD1.99，含教师训练。单域工具39.8对34.3，步时1.24。部分学生学习率更高，只有一个训练seed且硬件未披露；通用QA均分62.9→60.3，不能只报领域收益。

**建议深入阅读并考虑rollout复用原型。** 单模型、二值奖励，仍须同时持有教师与学生；相对步时不是少15%成本，而是比GRPO多15%。本轮未核到完整官方复训工件。

### ProgInf：把每个请求编译成有校验和局部修复的程序

**机构／作者团队：IBM Research等作者团队。** `2612.08326v1`；2026-12-04 21:18:48 UTC提交，12月8日目录公告，补录。

Programmatic Inference用Granite-4.1-3B/8B的LoRA生成器经监督微调再GRPO，生成单请求Python程序；确定性计算、模型调用、需求校验和局部重试由程序表达，调用时执行器使用同一冻结基座。区别于固定工作流或整体回答反复重写。[方法§3、Table 2](https://arxiv.org/html/2612.08326v1)

七项指令遵循均分3B37.4→42.1、8B41.0→46.4；十项总均分42.8→47.2、48.4→53.3。固定程序消融中，局部修复再加2.3/1.7指令分；但漏写需求无法触发修复，模型校验还可能共享执行器错误，PLAIDEval等仍低。基线规划提示/预算并非完全同构。

**建议深入阅读并考虑明确约束任务。** 其增量在可检查的单请求控制流；生成词元效率未覆盖沙箱、依赖调用、批处理及端到端延迟。本轮未审[Mellea实现](https://github.com/generative-computing/mellea)，不把程序“自校验”视为独立正确性保证。

### SamePath：跨GPU逐位一致要固定算术与编译，跨厂商模式成本显著

**机构／作者团队：Duke University。** `2612.11575v1`；2026-12-07 17:53:07 UTC提交，12月8日目录公告，补录。

在SGLang0.5.21上把数值计划和执行分开：按绝对位置采样、固定归约顺序/后端，跨代与跨厂商模式以整数分解、顺序FP32及软件特殊函数约束舍入；编译结果也逐算子、模块、输出验收。单核确定性不足以覆盖张量并行、投机和前缀缓存。[机制§4–5、Tables 3–5](https://arxiv.org/html/2612.11575v1)

四个4–35B模型、六种NVIDIA及两种AMD GPU；XV跨厂商12,337/12,337已测响应匹配，**不同格子只跑了模型/功能子集**。并发64、无投机，XV在MI325X仅保留默认吞吐39–48%，在H100，XV与Cross接近，多数组合约为默认吞吐34–42%（27B显存受限更低）；8K预填充仅14–18%默认吞吐。Qwen3.5-4B相对FP32的logprob误差另增2.8%，一致不等于精确真值。

**建议深入阅读其分层失败定位，确定性需求明确再考虑采用。** B200编译器曾把FP32降为TF32、TP4归约顺序也破坏一致；驱动/编译升级需重新验收。[12月8日固定f1f9143c](https://github.com/Afterglow231/SamePath/tree/f1f9143cef87c12ddc9bfb18794df90e685c90d6)仅README、许可与图，声明约两周后发布源码，当前不能直接复跑。

### SandWeaver：把验证从交互沙箱拆出，用生命周期内存预留支撑RL并发

**机构／作者团队：Xiaozhe Yao等作者团队。** `2612.11230v1`；2026-12-07 14:54:33 UTC提交，12月8日目录公告，补录。

代码rollout结束后销毁交互沙箱，独立验证补丁并缓存相同工件奖励；按任务、阶段、年龄预测后续内存预留，CPU扩缩容跟随GPU并发，利用训练消费奖励前的余量。增量在验证与交互的资源解耦，不是简单放宽沙箱内存上限。[机制§4、评估§5](https://arxiv.org/html/2612.11230v1)

SWEBench-Pro、Firecracker、VeRL/Uni-Agent、8GH200及默认30个8vCPU worker、128rollout并发：异步live吞吐比AgentEnv高16%，全CPU+GPU每美元吞吐高34%，对K8s+VPA高78%；同步收益只16%。trace replay重/低内存负载的成本收益12–18%，轻载无优势。“可用rollout”仅指获得有效奖励，未要求答案正确。

**建议Agent RL系统考虑复现CPU侧调度。** 需工件可脱离交互状态独立验证、内存随阶段变化，估错长尾不能保证按时交付奖励；提高并发到256还会因GPU/KV压力退化。本轮未核到独立官方完整实现。

### ATOM：RL 权重同步现在可重建部分 FP8 专家，仍拒绝不具备闭包的格式

**项目／版本：** ROCm/ATOM；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[ROCm/ATOM #3929](https://github.com/ROCm/ATOM/pull/3929)

旧路径为避免把 BF16 直接写进带旧 scale 的 FP8 专家而在同步前拒绝。新路径复用首次加载的切片、`quant_weight_online`、权重及 scale loader，每个专家分片到齐后恢复 shuffle 布局；能力声明、预检查与实际写入共用同一谓词，避免“声称支持但写错格式”。

范围为支持的 `Fp8MoEMethod` per_1x128／per_Token 专家、FP8 存储、scale 可在 rank 内重建；FNUZ 归一化、融合共享专家、跨 TP 的 w2 scale 等仍有拒绝边界，NVFP4/MXFP4 不能据此类推。`_load_into_param` 保留写入前 fence，但不应把分片重建理解成跨全模型事务回滚。建议使用在线量化 MoE rollout 的团队考虑验证同步后 bytes/scale/布局与重新加载的一致性；本轮未运行设备实验，也不据此给出整轮 RL 提速。

### Primus：三组训练优化把等价性、重计算与通信预算一起交付

**项目／版本：** AMD-AGI/Primus；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[AMD-AGI/Primus #1620](https://github.com/AMD-AGI/Primus/pull/1620) · [AMD-AGI/Primus #1621](https://github.com/AMD-AGI/Primus/pull/1621) · [AMD-AGI/Primus #1622](https://github.com/AMD-AGI/Primus/pull/1622)

三组数据应独立看。① MaxText Mixtral 8×7B BF16 先修未扫描层的随机数分叉，使每层初始权重与 scanned stack 对齐，再展开 32 层。8×MI355X、v26.10 镜像、合成数据 30 步取 11–30 步中位数，两轮约 11,326→12,307 tokens/s/device（+8.7%），XLA 峰值 270.6→262.3 GB；C4 短程 loss 对照支持初始化等价，不是完整长训收敛证明。

② Qwen3-30B-A3B BF16 dropless MoE 用打包 int32 key 排专家、scatter 逆排列、compare/reduce 专家计数，并在**专家不分片、无 EP/TP/ring**时将路由权重移到线性的无 bias `wo` 输入；节省保存 `wo` 输出的显存，再用来保留 `wi_1`，减少反向重算。8×MI355X 作者报 20,226→24,439 tokens/s/device（+20.8%），是代码与配方组合，不可全部归给排序。

③ Megatron Mixtral 的 8×MI325X BF16／EP8 配方报 +9.3%，包含同步自由的双微批 MoE、选择性重算、48 CU 通信预算及梯度累加融合。**现成 v26.10 合成强制平衡路由可跑，不代表真实路由可直接用**：作者列出 Turbo #596 的动态 token 与 #764 的空专家修复为必需，#765 为建议依赖。建议深入阅读并按实际镜像锁齐依赖；三组硬件／模型不同，不叠乘收益。

### Transformer Engine：未初始化的 THD 尾行可污染有效 FA4 输出

**项目／版本：** NVIDIA/TransformerEngine；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[NVIDIA/TransformerEngine #3686](https://github.com/NVIDIA/TransformerEngine/pull/3686)

`thd_read_half_tensor` 按物理张量分配半缓冲，但只写序列有效区；尾部旧内容即使被赋零注意力权重也可能以 NaN 污染输出。修复在原 launch 清零尾行，同时按整行取半修正奇数行 K/V plane 偏移。新增测试既用确定性 NaN 填充，也用有限 FP32 内存复用成 BF16 后出现 NaN 位型的真实分配器场景。

作者在 GB300 复现旧核失败／新核通过；FA4 专项限定 SM100/103、head_dim=256 和 native allocator，完整分支 GPU 测试仍标待验证。建议把它列入上下文并行训练正确性排查，优先于将偶发 NaN 归给优化器；没有训练吞吐或全模型收敛证据。

### Transformer Engine：省去 NVFP4 梯度 amax 扫描，需要接受列向 scale 的保守上界

**项目／版本：** NVIDIA/TransformerEngine；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[NVIDIA/TransformerEngine #3755](https://github.com/NVIDIA/TransformerEngine/pull/3755)

实验开关的**最终代码名**是 `NVTE_NVFP4_RECIPE_FC1_DY_AMAX_FROM_DGLU`，默认 0；PR 开头旧名少了 `RECIPE`，以最终文档／实现为准。融合 grouped GLU MLP 反向复用 FC2 dGLU epilogue 已得到的 amax，避免单独扫描 FC1 grad output。行向取精确值；16 点随机 Hadamard 变换（RHT）后的列向取 `4×rowwise amax` 上界。

这个上界防溢出却会浪费量化动态范围：文档在 DeepSeek-V3 梯度中给出比精确 post-RHT amax 松 8–13 倍，约损失最多 3.7 个二进数量级的 FP8 scale 利用。建议作为精度／带宽取舍小规模复现，不能当作零误差开关或已证长训收益。

### Tunix：Agent episode预算扣除权重同步暂停，logsoftmax补全mask边界

**项目／版本：** [google/tunix `78f94ea720`](https://github.com/google/tunix/commit/78f94ea72062d43804e0ae8b3d50832b9ff99912) · [google/tunix `c9e6a699aa`](https://github.com/google/tunix/commit/c9e6a699aaa10650c3684395ed1a6b6ba33fc441)；2026-12-08 UTC 默认分支提交。

episode_timeout原按墙钟计，把weight-sync暂停算进生成预算；48 replica、3600s预算的一例累积约1300s暂停后，约2300s真实生成便被TIMEOUT。`pause_budget/resume_budget`现暂停在途model-call deadline，turn与env.step按剩余active budget计算，inner engine尚未创建的暂停也传播；drain阶段仍不暂停预算，所以外层排空超时契约保留。

独立canonical_logsoftmax修复全`-inf`的1024列tile造成`-inf-(-inf)` NaN，统一summary padding与全mask row normalizer=0，使logits减normalizer仍为`-inf`，并屏蔽词表外top-index/rank。建议分布式Agent RL和top-k/top-p采样团队考虑回归；作者有限行0 ULP不等于所有非有限值都有概率分布。

### Tunix：同步结束释放 Python staging 引用，不等于 native transport立即释放 HBM

**项目／版本：** [google/tunix `8355fad5da`](https://github.com/google/tunix/commit/8355fad5dab9882689acea14b34d3eb4a51233fa)；2026-12-08 UTC 默认分支提交。

Raiden source的`release()`从no-op改为`release_buffers()`，映射转换每轮创建新Variable容器，避免_target_state继续持有转换副本。关键边界是native：TCP/McJAX仍可持raw buffer到下次bind；Pathways默认direct-device-buffer也可能持到下次D2H。

因此只能说移除了Python不必要强引用，不能写成所有传输后立即省下一整模型HBM。建议同步间训练峰值偏高者深入阅读生命周期并在目标transport观测显存，本轮无设备实测。

### TPU inference：异步投机的路由专家回放对齐接受游标，批量入队减少RPC

**项目／版本：** vllm-project/tpu-inference；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[vllm-project/tpu-inference #4069](https://github.com/vllm-project/tpu-inference/pull/4069) · [vllm-project/tpu-inference #3898](https://github.com/vllm-project/tpu-inference/pull/3898)

路由专家返回原使用scheduler预先记录的num_computed_tokens，前一轮拒绝draft尚未扣除时会偏移；decode改从device接受末端emit_cursor写槽，抢占恢复则回到prefill坐标，并将多host DP expert ids显式replicate。作者报R3 replay曾约28% TIS OOB差异，这只对应报告工作负载，不是所有RL的普遍比例。

DP Scheduler另在可精确模拟waiting队列变化的held-request flush里每rank只查一次负载，本地逐请求更新，再批量ADD并收齐ack；prefix caching、KV connector、resumable或已有KV请求仍逐条查询。不能把3×DP×n查询降为3×DP的控制面节省直接解释为tokens/s；建议有大flush排队者考虑复现，错误时跨rank可能已有部分入队。

<a id="section-4"></a>
## 推理优化

### ETA0-1204 DFlash2（OpenMOSS，12月8日）：真实图像条件重新适配草稿，吞吐提升同时出现动作输出差异

从旧草稿热启动，冻结BF16目标模型，用1535条机器人图像/推理XML、约132万目标词元进一步适配1000步（2H200）；训练/32例验证按episode与图片隔离。新81个BF16 tensor导出与训练快照相同，目标权重不改。作者同一张H200、TP1、eager、禁prefix cache、6条持出提示、强制256输出、预热后两次测量：BF16单并发24.23→77.07TPS（3.18倍），并发2为44.54→124.14；NVFP4目标使用Hopper的W4A16回退，不能外推5090/Blackwell原生W4A4。[固定卡与结构化回执](https://huggingface.co/OpenMOSS-Team/ETA0-preview-27B-1204-DFlash2/blob/74b19b6103a99d898cb56dabc04ce9dcab234402/README.md)。

另10条自然结束输出首轮完全相同仅BF169/10、NVFP48/10，差异含动作/参数；无旧草稿同提示对照、未测仿真成功率。**建议考虑复现但先补任务质量门禁**；3.18倍的分母是关闭投机，不是旧草稿，不能称该次适配相对旧草稿快3倍。

### DFlash2模型卡新回执：真实活跃128序列、接受率与自适应验证设置要逐条固定

Inkling2 Mini的BF16/FP8模型权重不变，新增吞吐CSV把客户端并发128但server上限64，与server上限128且peak_running确为128分开。单H100、2048强制输出、7提议、禁prefix cache/自适应验证的新GSM8K行：verifier4175.9、BF165479.7、FP85490.3输出词元秒；FP8总吞吐仅比BF16高约0.2%，每用户70.63对73.63反降。**不要把acceptance length当速度倍率或把并发当活跃序列。** quickstart现开adaptive verification，接受率统计则仍要求关闭，固定命令和测量协议。[BF16固定卡/附件](https://huggingface.co/RedHatAI/Inkling-2-Mini-speculator.dflash2/blob/76c1b792a7597836ab50f9e454c4cebed5f900d3/README.md) · [FP8固定卡/附件](https://huggingface.co/RedHatAI/Inkling-2-Mini-speculator.dflash2-FP8/blob/46f6c11cd08621cbdf68454d46fecc2fb46c921c/README.md)。

GLM5.3草稿step8090新增H200 TP8接受统计，旧性能图仍B300 TP4，不能跨表拼倍率；NVIDIA三档Qwen3.8-27B草稿只补充`draft_sample_method=probabilistic`，vLLM默认greedy会给更低接受率，**没有新权重/新速度测试**。**建议复现前固定采样、拒绝验证、是否自适应和draft长度。**[GLM固定卡](https://huggingface.co/RedHatAI/GLM-5.3-speculator.dflash2/blob/23d79fccfe8f1b75c438a05d3e7125afeca3e15c/README.md) · [概率采样更正代表卡](https://huggingface.co/nvidia/Llama-3.2-1B-Qwen3.8-27B-Draft/blob/597dd04860493b50c33de8624c9feb8898581cd3/README.md)。

### BaseQuant V1 Qwen4（12月8日新工件）：同显存的分布KL改善，不等于任务准确率提升12%

作者在29154持出词元、9类文本上测相对BF16的下一词分布KL（Kullback–Leibler散度）：0.02395对unsloth UD-Q4_K_XL0.02716，约低11.8%；GPU占24.48对24.72GB，但磁盘文件48.98GB。部分长上下文/数学分类不是最优，不能以总平均覆盖退步。仅文本、需llama.cpp b12969以上，保留MTP需b13005以上；这不是权重体积同为24GB，也不是质量/速度通用提升。量化算法、校准/评测语料可复查性仍不足，**建议考虑复现自己的误差分布与任务质量后再替换**。[固定卡](https://huggingface.co/basecompute/Qwen4-35B-A3B-BaseQuant-V1/blob/9938ebb8e111ffe590795800b142c642a98c573c/README.md)。

### SlimPrefill：只缩预填充FFN，速度结论目前是计算量分析

**机构／作者团队：Zhiyuan Wang等作者团队。** `2612.10178v1`；2026-12-07 01:45:06 UTC提交，12月8日目录公告，补录。

为前馈网络（FFN）学可嵌套的通道子集，训练后重排到连续前缀，较早prompt词元用缩窄FFN，末64个prompt词元和全部生成词元保留全宽；比直接跳过深层FFN更灵活。[方法§2、Tables 1–3](https://arxiv.org/html/2612.10178v1)

四个0.6–4B Qwen/Llama模型，在PG19约1.05B词元上同序列/seed微调2000步，只更新FFN；每配置八A10040GB约2–7小时。Qwen3-4B平均预填充宽50%保留98.4%长文均分，相同缩窄放到decode仅75.5%。其32K标准注意力总prefill理论节省15.9%，128K只5.9%，**不是端到端TTFT实测提速**。

**建议考虑微调原型，先测真实内核与精度。** 不是训练免费开关，decode仍装载完整权重；保留率是相对均分，仍有质量损失。[仓库固定78325c58](https://github.com/zywang624/SlimPrefill/tree/78325c587e38dce7bd75781511993d81691b1942)提交说明仍为“code coming soon”，不将理论FLOPs倍数当服务收益。

### Sillage：块扩散把整步留在GPU，高并发收益伴随小批和精度边界

**机构／作者团队：Samsung SDS。** `2612.10463v1`；2026-12-07 06:58:43 UTC提交，12月8日目录公告，补录。

将去噪与提交决策放进同一CUDA图，输出头只交换必要统计，KV已固定的词元退出计算；专家并行（EP）megakernel融合分发、专家计算和合并，再用共享专家填空与借用专家处理负载偏斜。[机制§4–5、Table 3](https://arxiv.org/html/2612.10463v1)

八H10080GB、BF16、32词元块：LLaDA2.0-mini、GSM8K8792请求、输出512、batch512，70.56秒对SGLang282.01秒（4倍）；100B flash约2倍。相同引擎换普通融合MoE在若干配置反而快3–9%，主要收益不全来自megakernel。Speed预设在部分代码/数学集落后数点，设备提交不逐请求复现基线，原因未定位。

**建议深入阅读，复现时按负载和质量共同验收。** batch1短请求慢1.1–2倍，低负载flash端到端慢2.1–2.5倍；在线饱和率不能替代单请求延迟。本轮未核到Sillage独立官方实现，引用中的Alpha-MoE不是其交付。

### LoopMax：浅循环连提多块，再合并全深度验证，倍率随并发下降

**机构／作者团队：新加坡国立大学。** `2612.11533v1`；2026-12-07 17:23:36 UTC提交，12月8日目录公告，补录。

冻结循环Transformer主干，只训练复制的注意力投影做块草拟，读取最后循环的前缀KV；浅循环通过连续匹配门槛才扩展下一块，保留浅层状态，末尾合并跑剩余深度。最终按每个词元真实proposal分布校正，浅层检查只决定继续草拟。[方法§4、Tables 1–2](https://arxiv.org/html/2612.11533v1)

Ouro两规模及Huginn，batch1 Transformers、七任务、最多2048词元，greedy均值9.90倍对自回归；温度1/top-p0.7为7.67倍。更具部署意义的是单H200 SGLang：Ouro2.6B的MATH吞吐在并发1时75→561 tok/s，并发16时646→3318；相对DFlash后者2296，收益明显缩小。

**建议循环主干场景考虑复现。** 要计训练草稿投影、深度对齐KV、扩块回滚与缓存，不能外推普通非循环主干或高并发峰值。[12月8日固定3de17f86仓库](https://github.com/haiquanlu/LoopMax/tree/3de17f86bd451c47f57b517066c9b82acacafa4d)已见训练、推理与SGLang插件文件，本轮未审代码，所有倍率均为作者测量。

### MEMENTO：重读历史估计未来可召回性，压KV仍有质量与重读成本

**机构／作者团队：密歇根大学、Rice、Lambda、Workato。** `2612.10360v1`；2026-12-07 05:13:20 UTC提交，12月8日目录公告，补录。

把历史chunk的重读词元插入正常decode前向，按多次重读attention的均值评估缓存保留，保护尚未重读与最新词元；不假设当前问题的高attention词元就是后续问题最需要的词元。仅在全注意力层淘汰，理论需覆盖/间隔等条件。[方法§2–3、Tables 2–4](https://arxiv.org/html/2612.10360v1)

Muse-Glimmer30B、SWE-bench Verified200实例、8192 KV/head：解决率71.5%，全缓存73.5%、Expected Attention65.0%，中位调用74对87；不是无损。独立吞吐实验是单H200、Qwen3-8B、进程24GiB、150prompt加28,555生成：批6相对单请求全缓存，默认CUDA图3.17倍，精确batch图4.19倍；同batch4只1.02倍，单请求则0.92倍。无评分StreamingLLM更快4.81倍，重读并非免费。

**建议长多轮任务深入阅读并考虑同预算复现。** 内存受限增加batch是倍率主因，不能外推相同batch或短生成；每任务往往仅一次轨迹，混合模型递归状态未被同等压缩。本轮未核到独立官方实现。

### Reservoir：累计token截止时间存下余量，提升的是SLO goodput

**机构／作者团队：中南大学、重庆交通大学、西南交通大学。** `2612.10091v1`；2026-12-06 23:09:53 UTC提交，12月8日目录公告，补录。

将第m个输出token截止时间固定在首token后mD，保留此前快迭代的余量，用在线预测残差分位数留储备；等待prefill按松弛度排序并合批。比每token从上次输出重置截止时间，多了可用于大chunk的时间预算。[方法§3、Table 1](https://arxiv.org/html/2612.10091v1)

BF16 Qwen2.5-7B、vLLM，每A10080GB一副本共四个；2K–32K输入、128–512输出，TTFT2.5秒、每前缀均值50ms、单间隔上限100ms。85%负载、每配置15分钟三到达seed，goodput1.96→2.35请求/秒/副本（+19.9%），TTFT达标69.6→82.7%。goodput要求TTFT及前缀均值同时达标，抖动另报；被判无望者仍算失败。

**建议有明确流式SLO时考虑复现。** 储备在真实残差下仍错过1.2%迭代，超过1%目标，长host停顿可到5.8%；持续超载余量耗尽，不能提供硬实时保证。本轮未核到公开实现。

### AITER：显式解码批量不变模式，与低精度 K 平滑修复分别落地

**项目／版本：** ROCm/aiter；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[ROCm/aiter #6876](https://github.com/ROCm/aiter/pull/6876) · [ROCm/aiter #9102](https://github.com/ROCm/aiter/pull/9102)

相同请求与不同邻居组批时，KV 分段、2D/3D 分派和归约顺序变化，会改变末位乃至量化编码。`unified_attention(deterministic=True)` 把分派限制到形状／类型／架构，固定配置查表长度并取消 KV 分段和小批查询扩宽；只接受已验证的 gfx942/gfx950、单词元 decode，extend 与其它架构显式拒绝。默认仍关闭，不能把此接口视为 SGLang 所有层已自动接入。作者单 MI350X、batch1／32K 全注意力例的 deterministic 核耗时为默认的15.5–17.1倍；gfx950较大batch多接近持平，但gfx942 batch32／32K仍有约1.5–2倍核时成本。缺少端到端服务证据，不能把取消分段当免费保证。

另一修复让 `k_smooth_mean` 的求和分块只依赖序列和头维，消除 batch 对平滑均值的影响。作者在单 MI350X、512 查询×4096 键、带共享分量的 K 上，原输出约 1.9%–3.1% 行不同，修复后所测重复序列对照为零；**全 MXFP4／MXFP6 的输出保证不等于所有格式都不变**：FP8/INT8 K 和 MXFP8 的 FP8 V 仍有跨 batch 的 per-tensor amax。建议优先复现自己的动态组批与训推回放，并单独计量取消 split-KV 的吞吐代价。

### TensorRT-LLM：LM-head 将精确采样并入 GEMM，主要收益来自不写完整 logits

**项目／版本：** NVIDIA/TensorRT-LLM；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[NVIDIA/TensorRT-LLM #23189](https://github.com/NVIDIA/TensorRT-LLM/pull/23189)

Blackwell persistent GEMM 新增 row-argmax、带 base 的 argmax，以及 Block-32/64 Gumbel-Max 剪枝 epilogue；用全局词表列确定 Philox 随机位置与稳定 tie-break，支持结果 key 跨分片归并，避免完整 logits 回写。已接入 DSpark、分片 verify、CompactTPArgmax 与大 batch MXFP8 draft head；**native MXFP8 target LM-head 的端到端接入仍另列后续工作**，不能把独立 helper 全算成已启用能力。

作者 GB300 SM103、CUDA Graph、词表 129,280／TP8 每片 16,160、K=5120 的微基准中，BF16 DSpark Gumbel 调用 386.8→208.8 μs（M=48），到 M=512 为 1209.7→441.8 μs；这些是 head/caller 路径而非完整服务 tokens/s。200,704 样本 χ² 检验及边界测试支持所测分布，不能单凭统计检验证明一切配置无偏。启动需预编译 bucket，作者八个 BF16 bucket 约 5.96–7.62 s；图捕获中缺失编译／scratch 时会拒绝。建议复现本地 head 和启动成本，保持检查点精度契约不变。

### TensorRT-LLM：混合 mask 的 FP8 KV 不再提前量化 Triton prefill 的 Q/K/V

**项目／版本：** NVIDIA/TensorRT-LLM；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[NVIDIA/TensorRT-LLM #23359](https://github.com/NVIDIA/TensorRT-LLM/pull/23359)

旧实现为写 FP8 cache 直接覆盖 K/V，后续 custom-mask 或可变窗口的 Triton prefill 接到已量化数据。现在 `append_k/append_v` 单独转换，prefill 保留 compute dtype 的 Q/K/V；混批的 decode query 单独转 FP8，plan 使用对应 dtype。

代码与新增 mock 测试核对混批、纯上下文及普通路径，但 mock 不证明所有 GPU 数值表现；不适用的 XQA/Triton 组合仍有断言。建议多模态／自定义 mask 服务优先核查；这是精度路径纠正，无服务提速主张。

### TensorRT-LLM：两处强引用阻止 eager scratch 真正回收

**项目／版本：** NVIDIA/TensorRT-LLM；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[NVIDIA/TensorRT-LLM #23474](https://github.com/NVIDIA/TensorRT-LLM/pull/23474) · [NVIDIA/TensorRT-LLM #23487](https://github.com/NVIDIA/TensorRT-LLM/pull/23487)

图元数据现在清除 eager `workspace`／locality-domain workspace 与旧 `context_plan`，只通过 `effective_workspace` 选择图专属内存；缩小 eager workspace 时先清掉 plan，再释放旧 tensor、分配小 tensor，避免 plan 继续持有旧存储造成瞬时双份峰值。

测试覆盖引用释放和替换分配发生前的状态，多数新增单测用 CPU 分配／哨兵；不能据此声称所有 CUDA Graph capture/replay 已充分验证。建议显存峰值异常的 TRT PyTorch 服务检查此类对象生命周期，并复测图内与图外路径；本轮无通用 GB 节省数。

### TensorRT-LLM：MLA 原地 softmax merge 补齐每个 token 的 warp 同步

**项目／版本：** NVIDIA/TensorRT-LLM；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[NVIDIA/TensorRT-LLM #23021](https://github.com/NVIDIA/TensorRT-LLM/pull/23021)

累积输出与原 softmax 统计可别名，负责写新统计的 lane 可能在其它 lane 读完旧统计之前覆盖它。补丁在覆盖前加入仅覆盖当前 token lanes 的 `__syncwarp`，并断言每头向量 lane 数整除 32，避免一个 token 跨 warp；不使用整 warp 掩码，以免不同 token 循环次数不一造成错误同步。

这解决具体读写顺序，不是加减误差容限。建议 chunked MLA prefill 使用者优先关注；本轮没有自行运行 race checker 或设备用例。

### TensorRT-LLM：种子流绑定全序列位置，Helix CP 不再按各自 prompt 切片初始化

**项目／版本：** NVIDIA/TensorRT-LLM；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[NVIDIA/TensorRT-LLM #23191](https://github.com/NVIDIA/TensorRT-LLM/pull/23191)

每请求 Philox offset 改从下一采样词元的全序列位置起算。分离式 Helix 上，每 CP rank 只有 prompt 切片，因此用 `total_input_len_cp + num_tokens - py_prompt_len` 重建共同位置，并把全 prompt 长度传播给子请求；避免相同 seed 在各 rank 或续接上下文中抽到不一致的随机位置。

保证讨论针对种子／位置映射，仍须核同一 logits、同一采样器与相同精度；不能提升成跨后端逐位保证。建议有可重复 rollout、续接生成需求的团队考虑回归。

### TensorRT-LLM：分离服务的健康、租约和 NIXL 重连分别补上失败闭环

**项目／版本：** NVIDIA/TensorRT-LLM；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[NVIDIA/TensorRT-LLM #17206](https://github.com/NVIDIA/TensorRT-LLM/pull/17206) · [NVIDIA/TensorRT-LLM #23327](https://github.com/NVIDIA/TensorRT-LLM/pull/23327) · [NVIDIA/TensorRT-LLM #23085](https://github.com/NVIDIA/TensorRT-LLM/pull/23085)

健康检查不再只代表“启动完成”：无 cluster manager 时要求 context 与 generation 两侧均有活 server，监控循环结束／过期也判未就绪，失败轮询继续重试。etcd 的 `TTL=0` 或空 keepalive 不再冒充刷新成功；清掉过期缓存 lease 并让 heartbeat 重新注册，避免活 worker 永久从发现目录消失。

NIXL 对断连 peer／instance 增加单飞 probe、指数退避和在途传输状态，减少多个请求同时反复重建。建议分离服务部署者优先对照故障注入，区分可发现、可路由、传输完成与请求成功；代码修复并不证明远端故障下零丢请求，本轮没有可比端到端可用率数据。

### TensorRT-LLM：在线 EPLB 为 Modeling V2 R1 目标管理 slot 与 MTP 生命周期

**项目／版本：** NVIDIA/TensorRT-LLM；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[NVIDIA/TensorRT-LLM #22285](https://github.com/NVIDIA/TensorRT-LLM/pull/22285)

正的 `layer_updates_per_iter` 启动在线专家并行负载均衡（EPLB），从 host expert 副本在 forward 之间迁移专家并更新 slot 路由。目标层在 router 前等待 balancer，调用时记负载，trunk 在最后一次专家调用后归还，MTP 保持到所有 draft steps 完成；权重与 block/output scale 都按 slot 管理。

这针对声明支持的 R1_0528 NVFP4 SM10x 目标及 attention-DP／完整专家布局，不能类推所有 Modeling V2 模型。默认更新层数仍为 0，在线需要额外 host 副本与同步；本轮未提取到足以量化整服务收益的独立复现。建议先验证实际 EP 热点再考虑启用。

### TensorRT-LLM：预计算 prompt embedding 原型将内容身份纳入 KV 复用

**项目／版本：** NVIDIA/TensorRT-LLM；2026-12-09 UTC 已合入，精确合入提交见链接和事件台账。[NVIDIA/TensorRT-LLM #22635](https://github.com/NVIDIA/TensorRT-LLM/pull/22635)

PyTorch backend 的 opt-in 模型可接 `[K,H]` FP16/BF16/FP32 输入 embedding，并在提交时保存自有 CPU 快照；按 dtype、位置和逐行 SHA-256 摘要建立身份，避免 token placeholder 相同而 embedding 不同却命中 KV。V2 下无 connector 时，第一行 embedding 之前的纯 token 前缀仍可共享。

接口明确为 prototype：需要模型声明支持，拒绝投机、attention DP、CP；分离服务要求 V2，generation 仅用 context 结果携带的身份。placeholder 仍参与 repetition penalty／prompt logprob，部分模型还会再次读取 ids，不能视为任意模型的纯连续提示。建议有跨模态前端或软提示需求者深入阅读再做适配，无速度或精度优越性主张。

### TensorRT-LLM 新设计文：按生命周期管理混合 KV，文档新增不等于本日新上全部功能

**项目／版本：** NVIDIA/TensorRT-LLM；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[NVIDIA/TensorRT-LLM #22964](https://github.com/NVIDIA/TensorRT-LLM/pull/22964)

新文解释 KVCM2 把全注意力、滑窗与递归状态按“何时可释放”分组，每个 radix-tree 节点有独立 lifecycle slots；先匹配 token，再逐步缩短到所有必需生命周期都可服务的位置。图稳定地址依赖虚拟地址预留和物理页映射，不能靠重新分配大池替代；`committed ≤ history ≤ capacity` 分开表述已公开、已定稿和已预留数据。

文档称 V2 默认且 V1 deprecated，但 `auto`、非 Python NIXL transceiver 与若干 beam-search 组合仍有回退／限制；动态 pool rebalance 是显式开关。**本次证据是 12/8 合入的设计文，未逐项重新验证整个 C++ 实现及发行包默认值**。建议深入阅读其缓存契约，部署选择仍以固定版本 user guide／运行时为准；不将作者“未见他处描述”的 scratch 技术归成已独立证明首创。

### TensorRT-LLM：eager 层级 NCCL scope 延迟到第一次 window request

**项目／版本：** NVIDIA/TensorRT-LLM；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[NVIDIA/TensorRT-LLM #21973](https://github.com/NVIDIA/TensorRT-LLM/pull/21973)

无 window buffer 时每层 scope 都没有 lease 可接管／释放。新包装在首次 request 前走原 forward，首次请求所在层返回时从外围 scope 释放临时 lease、保留输出，以后才进入层 scope。所有 rank 必须在相同操作点发起 request；只部分 rank 请求必须抑制分配，不能让分支破坏集体调用一致性。

建议 eager 启动／执行 host overhead 突出的服务考虑复现；仍要求整个模型位于外层 scope，不是删除内存生命周期管理。本轮无可外推的整模型提速数。

### FlashInfer：直接接收已量化专家，避免改变检查点的编码与 scale

**项目／版本：** flashinfer-ai/flashinfer；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[flashinfer-ai/flashinfer #10266](https://github.com/flashinfer-ai/flashinfer/pull/10266)

批量不变 MoE 的 FP8-per-tensor 与 FP4 后端新增 `prepare_quantized_weights`，保留检查点 codes/scales，只做 gate/up 行置换和 scale layout 整理。FP8 输入 scale 是**反量化系数**，与 `prepare_weights` 的量化 multiplier 约定相反；倒数应在 FP32 中算，FP16 小 scale 的倒数可溢出。

`inplace=True` 可避免第二份权重，但只允许一次转换：再次调用会再置换且不报错，内存不足时也可能只转换了一部分，不能盲目重试或当成事务。对齐还受 FP4 组合／架构约束。建议已有低精度检查点部署者考虑采用，并把一次性加载状态与失败恢复纳入验证；它保证编码保留，不等于跨不同量化配方的数值一致。

### FlashInfer：MegaMoE 不同容量计划共享 scratch，执行必须串行

**项目／版本：** flashinfer-ai/flashinfer；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[flashinfer-ai/flashinfer #10262](https://github.com/flashinfer-ai/flashinfer/pull/10262)

`create_workspace_group` 为同一层的固定 CuTe DSL 小／大 profile 共用 rank-local scratch，输出、通信和 persistent buffers 保持独立。Blackwell unified inference／GenPhase 要在一个 NVLink 域、使用默认独立 output reduction；Rubin 有对应支持。

EP ranks 必须同序建 profile，forward 与 graph replay 在同一 stream 顺序运行，销毁 workspace 前先退休引用它的 graph；独立并发需继续单独分配。建议显存因多容量计划膨胀的服务考虑复现，不能把省 scratch 直接换算成任意并发可用显存或 tokens/s。

### FlashInfer：PDL 的发布位置与 profiling pool 生命周期各自修正

**项目／版本：** flashinfer-ai/flashinfer；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[flashinfer-ai/flashinfer #10575](https://github.com/flashinfer-ai/flashinfer/pull/10575) · [flashinfer-ai/flashinfer #10505](https://github.com/flashinfer-ai/flashinfer/pull/10505)

batch prefill 在 TMEM 释放处由单个 elected thread 发布程序化依赖 launch（PDL），移除仅为发布而加的 CTA 全屏障；后继的 wait 仍等待整个前驱 grid 完成和写入可见，所以“提前允许 launch”不等于“提前可读”。标题报 B200 小 causal prefill +2.0%–3.8%，本轮未获得足够全部形状／负载条件，不作为通用速度收益。

autotuner 另保存真实 `MemPool` 强引用，外部 graph 仍使用 pool 时延长生命，并切断异常 traceback 对 graph 的循环引用；cudaMallocAsync 单独处理。建议内核开发者对照发布／完成边界和 profiling 内存占用；这些是两个独立改动，不叠加成服务性能数。

### FlashInfer：长序列 VC-Attention 固定 scale 窗口，SM107 relay 配置补齐寄存器预算

**项目／版本：** flashinfer-ai/flashinfer；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[flashinfer-ai/flashinfer #10327](https://github.com/flashinfer-ai/flashinfer/pull/10327) · [flashinfer-ai/flashinfer #10529](https://github.com/flashinfer-ai/flashinfer/pull/10529)

VC K-scale 的共享内存表改成最多 2048 tiles 的窗口，长序列逐窗补充，并用 barrier 防止快 warp 覆盖慢 warp 尚未消费的 scale；避免表随序列无界扩张，重复结果另有测试覆盖。SM107 MXFP4×MXFP8 专家核的配置独立增加 `sync_regs`，给 relay warp 正确的所属组寄存器预算。

建议自定义长上下文／SM107 低精度核集成者优先检查命中配置。两项不证明所有 VC 或 MoE 路径都逐位一致，亦无整服务性能主张。

### FlashInfer：QToken 稀疏 decode 新增 BF16 Q／E4M3 KV 路由

**项目／版本：** flashinfer-ai/flashinfer；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[flashinfer-ai/flashinfer #10181](https://github.com/flashinfer-ai/flashinfer/pull/10181)

D256 Keeps 路线把每个 128-channel E4M3 KV band 在 raw ring 中缓存，再由 transform warp group 精确扩成 BF16 D128 band，QK/PV 使用 BF16 MMA。`suggest_q_token_kv_block_sparse_group_size` 新增 `kv_dtype`，缓存类型不再隐含等于 Q 类型，接受的组还须满足 `G×num_qo_heads/num_kv_heads≤64`。

这是混合缓存格式的明确路线，不是所有 head_dim 和稀疏布局通用支持。建议已有该 QToken 缓存的团队考虑形状级复现；未核出足够端到端服务吞吐或质量数据。

### FlashInfer：实验 KDA ReplaySSM 将每 token 状态写回换为历史环重放

**项目／版本：** flashinfer-ai/flashinfer；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[flashinfer-ai/flashinfer #9762](https://github.com/flashinfer-ai/flashinfer/pull/9762)

verify 把归一化 key、校正 u 和累计 log-decay 放入每请求 32 槽 ring，重放 16 行活窗口，到阈值才 fold 回 checkpoint；SM10x UMMA 支持 1–8 草稿长度、FP16 state 与可选随机舍入，HMMA 路线仍限 4/8。此接口位于 experimental 范围，不能视为现有服务默认启用。

槽号必须非负部分唯一；graph capture 跳过设备值范围／唯一性检查，调用者需提前验证。FP16 state 超 65504 仍可能 Inf，随机舍入不解决溢出；共享 cursor 时由调用者负责 commit，并为层／步管理随机 seed。建议研究递归模型投机状态带宽者深入阅读／构造精度对照，尚无整模型长程稳定性或服务收益证据。

### FlashInfer：SM120 Mamba2 prefill 专核补齐可服务的 carried-state 契约

**项目／版本：** flashinfer-ai/flashinfer；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[flashinfer-ai/flashinfer #9574](https://github.com/flashinfer-ai/flashinfer/pull/9574)

通过 `SSDCombined(auto/specialized)` 接受 batch维1的 packed序列、设备端任意 `cu_seqlens` 边界、BF16/FP32 初始／最终状态及投影 token-strided views；限定 chunk128、head64、state128、groups8、heads64/128，128头还需至少136 SM。checkpoint、中间 state、FP16 state、外部 final-state buffer 等仍拒绝，具体引擎的 SM120 architecture gate 接入是调用端后续工作。

carried state 改用 BF16 主值＋舍入残差两平面输入 FP32 累加，修复跨窗相消丢失；测试同时比较 adversarial 与参考 chunk scan，部分边界只要求“不差于参考×1.05”，不是所有输入都匹配 FP64。建议相关 Mamba2 部署考虑复现，不能沿用旧窄接口的速度或宣称所有 SM120 混合模型已可服务。

### FlashInfer：DeCo-Attention 独立 API 落地，非因果 dense 范围要分清

**项目／版本：** flashinfer-ai/flashinfer；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[flashinfer-ai/flashinfer #10437](https://github.com/flashinfer-ai/flashinfer/pull/10437)

将 TRT-LLM DeCo CuTe DSL 核按固定来源迁入，新增 prepare/run 两阶段与 workspace 查询，便于图捕获；对 BF16 `[B,S,H,128]` dense 非因果注意力，以 NVFP4 QK 配低秩补偿通道、FP8或特定硬件的NVFP4 PV 降低计算成本。

API 当前只接受 auto backend 并按实现 registry 选择，不能把这个 dense 非因果范围直接用于自回归 causal KV cache。建议多模态／扩散注意力使用者深入阅读，质量与提速需在自己配置复现；另一个 FP8 Cake 后端 #10484 本轮仅保留候选，未审完其最终接口和精度路线。

### ATOM：跨层复用稀疏 DCP decode 工作计划，阈值来自共享层的负收益

**项目／版本：** ROCm/ATOM；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[ROCm/ATOM #3622](https://github.com/ROCm/ATOM/pull/3622)

把每轮whole-row sparse decode模板放到metadata，层仅改当前KV起止，减少owner-layer重复建plan；但IndexShare共享层的基线本来不建plan，切whole-row可能更慢，所以gfx950、96/128 gathered heads、Q/KV同类型才启用，BF16从32行、FP8从16行起步。

源码记录16行BF16共享层会损失3.8–5.5μs，说明不能用owner层局部收益外推所有层。建议有DCP／MTP verify负载者考虑按层类型、行数复现，不能称任何稀疏decode都更快。

### vLLM Ascend：hybrid KV 页映射传递每组几何，旧 A3 数据不能冒充最终复测

**项目／版本：** vllm-project/vllm-ascend；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[vllm-project/vllm-ascend #24578](https://github.com/vllm-project/vllm-ascend/pull/24578)

Mooncake handoff增加每cache-group的token/page单位与首个导出页，state／滑窗／普通KV按各自几何恢复绝对页号，而非拿全局block size二次换算。128-global/8-group回归中旧接收端把36/37映射成582/583，新版返回36/37；不足页表和裁剪SWA尾部显式报错。

最终follow-up做过CPU矩阵与源码级回归，但PR明确原A3硬件证据早于最终group-geometry修正，仍待完整E2E覆盖。建议混合注意力P/D服务优先关注并重跑最终hash；不把旧设备结果当最终packed/page布局验收。

### vLLM Ascend：禁用查找的存储连接器不再否决 Decode 的局部混合命中

**项目／版本：** vllm-project/vllm-ascend；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[vllm-project/vllm-ascend #24894](https://github.com/vllm-project/vllm-ascend/pull/24894)

MultiConnector原取所有child能力的all，查找关闭的AscendStore仍返回false，令GLM-5.3-Flash的注意力前缀与KDA末态必须取共同边界，可能跌到0。现在仅在能力判断中排除该Decode store，至少保留一个合格child且其余全支持；store仍负责容量／回调。Mooncake Push送新prompt的最终KDA state，因此较长注意力本地命中才可安全复用，不能任意拼旧递归状态。

作者单16逻辑卡A3、W8A8/INT8 KV/BF16 SSM/MTP3、PCP8的P与DP4/TP2的D、131072输入/1024输出/90%共享前缀，在并发32时609.7→906.6输出tokens/s、TTFT33.73→15.89s，**TPOT14.3→17.2ms变慢**；并发128吞吐+82.7%亦非每用户更快。每并发仅一次、跨日A/B，受队列与容量影响，建议精确配置复现，勿泛称attention核提速。

**复核补充：** 候选12/896请求因preemption/recompute提前结束（3/128、4/256、5/512）；AISBench虽报成功，PyMotor把STOP/recomputed当正常stop且未恢复。吞吐按实际生成token计，完整1024-token完成验收仍未通过；独立质量spot-check无匹配baseline，不能证明正确性。

### vLLM Ascend：QSFA 单次调用内缓存反量化 KV，区分微核与服务证据

**项目／版本：** vllm-project/vllm-ascend；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[vllm-project/vllm-ascend #24624](https://github.com/vllm-project/vllm-ascend/pull/24624) · [vllm-project/vllm-ascend #24711](https://github.com/vllm-project/vllm-ascend/pull/24711)

A3 packed INT8 QSFA在256MiB上限workspace内预备BF16 KV，复用物理页／反量化结果，配合round-robin查询、成对DMA、直接NZ cast与UB中的FP32累加，降低重复读取。单A3逻辑卡、CANN9.3、BF16 Q、N1=64/D512/RoPE64/TopK2048，原主干对照23例的81次Event P50中，4K离散prefill15.22→10.00ms；相对上一head，variable-topk B4 decode反而+5.73%延迟，四个prefill最多+2.13%。slot2后续在另一逻辑卡复测，不能混成同一次A/B。

#24711使兼容GLM DSA的prefill/decode自动选择已有custom op，不可用则回退。其旧服务实验同时含MlaProlog修复和#24624、且仅prefill override，不能归给最终分派补丁独立收益。建议形状吻合者考虑复现，A2、最终服务覆盖与CI缺口分别保留。

### vLLM Ascend：PCP 滑窗 KV AllGather 与本地投影重叠，单请求增益有限

**项目／版本：** vllm-project/vllm-ascend；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[vllm-project/vllm-ascend #24437](https://github.com/vllm-project/vllm-ascend/pull/24437)

DeepSeekV4.1 replicated PCP、有prefill、unpacked SWA且开启multistream DSA overlap时，aux stream在local KV就绪后立即AllGather，主stream同时算wq_b；等gather并恢复顺序、写SWA cache后再进入compressed-cache collectives。空rank也保持相同collective顺序。

作者同机8卡A3、W4A8、TP1/PCP8/DP1+EP、eager、并发1、131072输入/16384 chunk/4输出，仅一条正式请求每臂：TTFT5799.6→5726.6ms（-1.26%）。无探针4个token相同，但另采profile的配对第三token不同。建议关注调度机制并增加重复和长输出验证，不能据单样本判稳定收益。

### vLLM Ascend：HiSparse buffer 可直接注册 Store，新 backend 的双机链仍待验证

**项目／版本：** vllm-project/vllm-ascend；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[vllm-project/vllm-ascend #24299](https://github.com/vllm-project/vllm-ascend/pull/24299)

将映射的Host Source和NPU Indexer原地址注册给Mooncake Store，传递address/length向量，避免显式host bounce；注册前确认完整2MiB包络位于实际owned storage，GET逐key核返回字节数，部分注册失败回滚。

PR的大量mock单测与CPU存储边界检查不代替新Store backend的双机NPU readback、Runner接入和多rank取消。附带HiSparse OFF/ON服务对照为并发32、128K输入/8192强制输出、PCP8/DP8/MTP5：吞吐295.62→464.58、mean TPOT48.9→59.2ms；这是HiSparse容量／队列效应且比较包含更大方案，不能归因新direct Store backend或称单用户变快。建议继续观察目标SDK验收。

**复核补充：** 强制8192输出下，OFF/ON重复连续8-gram比例84.2%/86.5%，该指标不代表有效回答内容吞吐；HBM/host pool配置也不同，不能将内存差全归算法。

### vLLM Ascend：Engram 图边界与共享表配置分别改为明确协议

**项目／版本：** vllm-project/vllm-ascend；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[vllm-project/vllm-ascend #24914](https://github.com/vllm-project/vllm-ascend/pull/24914) · [vllm-project/vllm-ascend #24129](https://github.com/vllm-project/vllm-ascend/pull/24129)

Breakable PIECEWISE把Engram producer、mask／layer event等待和最终join放在eager步骤，仍可与decoder图段重叠，到消费者处才等；回放前更新固定地址坐标，退出后退休device metadata。FULL保留原图内event协议。作者早版DP8 capture与单卡两次回放通过，但最终简化／rebase后的设备验证仍待CI。

另一补丁在DP>1或PCP>1且CPU offload时拒绝显式private table，加载前报实际组大小；省略配置仍按适用规则共享，DP=PCP=1等范围可用false。它删除旧私表原型，不应写成实现了多rank私表。建议部署DeepSeekV4.1者优先核配置与最终回放。

### vLLM Ascend：sleep host备份按实际大小分配，DSpine与显式norm融合接入有各自边界

**项目／版本：** vllm-project/vllm-ascend；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[vllm-project/vllm-ascend #24073](https://github.com/vllm-project/vllm-ascend/pull/24073) · [vllm-project/vllm-ascend #21738](https://github.com/vllm-project/vllm-ascend/pull/21738) · [vllm-project/vllm-ascend #22567](https://github.com/vllm-project/vllm-ascend/pull/22567)

sleep备份用exact-size mmap加ACL host registration替代缓存pinned allocator，注册失败回退pageable并警告，discard/free时注销；**wake后仍保留备份重用**，不能说唤醒即归还全部host内存。作者Ascend910 device7原生26例通过，无通用节省倍率。

DSpine沿DFlash2 MRV2路径复用上游候选／评分，保持三块refinement矩阵ND，要求含vLLM #67094的版本和声明DSpine架构的draft；不新增专属cache写回核，也不拒绝继承的adaptive verify。Qwen3.5 dense norm+quant另改为forward显式融合调用，CompilationMode.NONE也可生效。建议相关配置考虑复现；kernel出现次数证明融合触发，不能据混有GPQA波动的服务表宣称严格等质量提速。

<a id="section-5"></a>
## 开源工程

### PaddleOCR-VL四档补AutoModel远程注册（12月8日）：加载兼容修复，不是新权重

VL、1.5、1.6、1.8在配置`auto_map`注册`AutoModelForImageTextToText`；抽查1.8的Git/LFS文件树确认只变`config.json`，其余三档同类提交。**建议遇到remote-code自动加载失败时固定这组配置再试**，不把lastModified当新模型或新版评测。本轮未执行加载或硬件回归。[1.8固定配置](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8/blob/104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5/config.json)。

### Megatron-LM：反向结束恢复分片参数，完整性校验失败也要通知所有rank

**项目/日期/固定版本：**NVIDIA/Megatron-LM；[#10089](https://github.com/NVIDIA/Megatron-LM/pull/10089)（2026-12-08，[`2d789f9f37`](https://github.com/NVIDIA/Megatron-LM/commit/2d789f9f370a31ff8c02bec1e7544f687d44c499)）；[#10148](https://github.com/NVIDIA/Megatron-LM/pull/10148)（2026-12-08，[`3928590103`](https://github.com/NVIDIA/Megatron-LM/commit/3928590103f6331e53c66d0cc8c4a88f894e8410)）。

MFSDP（Megatron完全分片数据并行）普通反向结束时不再只释放完整权重存储，还恢复模块对shard的绑定；TE（Transformer Engine）延迟权重梯度先释放存储，等`backward_dw()`打包完成再恢复绑定，避免调用方看不到分片上已有的梯度。补丁明确只支持每个微批的延迟梯度先排空、再开始下一次反向的调度顺序。

另检查点manifest读取、JSON形状及任意意外异常会转成统一失败载荷，rank0始终进入广播，避免其他rank永远等它。建议自定义梯度检查器、延迟wgrad调度及分布式恢复流程优先核对；本轮没有整步性能数据或独立重跑。

### Megatron-LM：GRPO不再把实际采到的PAD当填充删除

**项目/日期/固定版本：**NVIDIA/Megatron-LM；[#9697](https://github.com/NVIDIA/Megatron-LM/pull/9697)（2026-12-08，[`bb4b8c5de3`](https://github.com/NVIDIA/Megatron-LM/commit/bb4b8c5de3e9fdf8a576bfb395d53f702246436f)）。

GRPO（组相对策略优化）未打包路径按生成mask选择loss目标；打包路径在右侧padding前记下长度，并按与token相同的DP（数据并行）顺序汇集，不再通过“最后一个非PAD”猜有效长度。因此共享EOD/PAD或生成上限处采到独立PAD的token仍参与训练，PAD ID为0也可用。

外部调用`pack_sequences`现在必须显式传`seq_lengths`。作者聚焦测试与CP（上下文并行）用例通过，小型BF16案例恢复了此前为0的PAD输出权重梯度；未测完整模型长期收敛和长度汇集开销。建议先排查旧loss mask及自定义packer。

### Megatron-LM：媒体变化只从对应前缀块开始失效

**项目/日期/固定版本：**NVIDIA/Megatron-LM；[#10087](https://github.com/NVIDIA/Megatron-LM/pull/10087)（2026-12-08，[`1c669a23b1`](https://github.com/NVIDIA/Megatron-LM/commit/1c669a23b199dbb5077c52c6c388379c17cf692c)）。

多模态前缀hash从“把媒体身份混入第一块”改为按媒体token位置和块内位置加盐，并继续链式传播；换后面的图像时可保留前面的纯文本KV（键值）和SSM（状态空间模型）缓存。路由文本亲和度也与媒体身份拆开，展开的媒体占位符先归一化。

作者12,800-token模板案例中，换图后的可复用前缀从0到11,776token、第二请求126.0→28.7ms；硬件条件未在该表说明，不能外推为普遍4.37倍。建议长模板、多轮换图负载阅读此失效边界，并分别验证A→B与冷B的输出一致性。

### Megatron-LM：DiffusionGemma可双向转换，导出非writer少做无用加载

**项目/日期/固定版本：**NVIDIA/Megatron-LM；[#10173](https://github.com/NVIDIA/Megatron-LM/pull/10173)（2026-12-08，[`73697fff90`](https://github.com/NVIDIA/Megatron-LM/commit/73697fff90d774ff923edfa224577f8ca25175c6)）；[#10096](https://github.com/NVIDIA/Megatron-LM/pull/10096)（2026-12-08，[`f2f2df7ba6`](https://github.com/NVIDIA/Megatron-LM/commit/f2f2df7ba6f07c5a8537d65a113d2e365bfa03e2)）。

新增DiffusionGemma-26B-A4B的HF↔Megatron builder/config/权重转换；这是转换与前向支持，**没有移植扩散训练step/data/loss**。为防反向重算丢失仅在原forward期间存在的encoder K/V hooks，配置直接拒绝full及`core_attn`重算。H100上发布权重EP2、TP2+EP2的1,047张量往返逐位相同；BF16路由/前向与FP32仍有正常偏差，PP/CP扩散前向未覆盖。

独立导出修复让非writer和空闲saver继续排空必要TP/PP/EP collectives，却跳过最终会被丢弃的HF passthrough加载；写入错误延迟至所有rank汇集，防止末尾卡住。其验证为CPU模拟collective测试。建议转换团队采用，训练能力和导出吞吐均需另验。

### TorchTitan：激活可分区域存FP8，MoE注意力压缩仍有稳定性代价

**项目/日期/固定版本：**pytorch/torchtitan；[#6449](https://github.com/pytorch/torchtitan/pull/6449)（2026-12-09，[`ddb6a5ce1a`](https://github.com/pytorch/torchtitan/commit/ddb6a5ce1ae1ac548732abea0d38fb0c13fddffd)）。

新增保留激活的128元素一组E4M3+FP32 scale格式，按整个storage只量化一次、反向首次读取再反量化；可留GPU或先压缩再offload，BF16/FP16之外维持原dtype，默认关闭。重叠view选择冲突直接拒绝；仅验证NVIDIA SM89及以后，GraphTrainer不支持。

作者264M DeepSeek-V3形状MoE的千步实验中，压FFN峰值8.47→7.93GiB、末500步loss差+0.009；压全部区域峰值6.81GiB，却在step850出现grad_norm 2142，不能当无损全局开关。107M Llama示例单块176→91MiB也只是存储量。建议先从FFN逐区域做质量/峰值验证，别把CI的`regions=["*"]`理解为生产推荐。

### TorchTitan：带状态检查点的GDN/KDA预填充恢复Warpdrive路径

**项目/日期/固定版本：**pytorch/torchtitan；[#6654](https://github.com/pytorch/torchtitan/pull/6654)（2026-12-08，[`3558fbe4c0`](https://github.com/pytorch/torchtitan/commit/3558fbe4c0899f221810f8d047b7f90369cacde5)）。

Attention Gym 0.0.21已支持写状态检查点，Blackwell SM100/103的带checkpoint预填充现在复用普通`chunk_kernel_options`，无需强退Triton fused；decode、batch-invariant/确定性和非Blackwell维持原路径。

GB300单卡Qwen3.5-9B、SGLang extra_buffer及breakable graph，三次重复并交换GPU后，预填充重负载总时4.48→4.25s，decode重GRPO 11.66→11.65s。KDA仅做核级检查，跨backend存在舍入差异；建议对高前缀复用的预填充负载关注，不能把约5%外推到decode。

### verl：融合CE修数值基准，bypass PPO-clip新增score centering

**项目/日期/固定版本：**verl-project/verl；[#9106](https://github.com/verl-project/verl/pull/9106)（2026-12-08，[`6e66ef71e1`](https://github.com/verl-project/verl/commit/6e66ef71e17522d5c5254267f4d4924d9988f0f2)）；[#8983](https://github.com/verl-project/verl/pull/8983)（2026-12-08，[`3c450bfdbb`](https://github.com/verl-project/verl/commit/3c450bfdbb0bf682d5392e2457078cc9fe3e58c7)）。

融合线性交叉熵（CE）四个CUDA/Ascend、TileLang/Triton backend统一从同一GEMM结果取目标logit，保存分离的max/sum-exp，避免高置信token出现正logprob与大公共偏移消减；Ascend TileLang在转BF16前加目标列梯度。Ascend950PR单卡/TP2回归和+500偏移的FP64对照通过，给出的生产shape计时没有旧版配对，不能算加速。

另bypass的PPO（近端策略优化）裁剪loss可按各token优势符号中心化，并拒绝`rollout_rs`、非bypass loss及拼错loss_type。Qwen3-0.6B/Countdown的FP8 sampler实验有收益也有崩塌重复，旧head、无seed且验证仅64prompt；TileLang/Triton的中心化项差异还受上述CE数值影响。建议先固定融合核与采样/训练logprob合同，再比较算法收益。

### verl：Ascend950新增FP4/FP8 QAT及权重导出backend

**项目/日期/固定版本：**verl-project/verl；[#9110](https://github.com/verl-project/verl/pull/9110)（2026-12-08，[`d8814ac5e5`](https://github.com/verl-project/verl/commit/d8814ac5e55beeec3515701962c44224f47a9560)）。

QAT（量化感知训练）核迁入统一目录，按`tensor.device.type`分派CUDA或Ascend TileLang实现，NPU可复用FP4/FP8量化、grouped fake-quant及compressed-tensors导出。不是所有NVFP4硬件算子都获支持：Ascend950PR测试127过、18个SM100限定用例跳过。

这是核和导出适配，不等于完整RL训练→vLLM-Ascend重载链已验收；相邻#9109另管MXFP8 rollout导出。建议NPU量化团队按dtype、block/scale编码及重载格式逐项验收；本轮无前后性能对照。

### verl：packed Qwen3.5保住序列边界，分桶同步不再逐桶要求权重完整

**项目/日期/固定版本：**verl-project/verl；[#9080](https://github.com/verl-project/verl/pull/9080)（2026-12-08，[`86ffcab9fd`](https://github.com/verl-project/verl/commit/86ffcab9fd15a23542824acf9a230943382fccb3)）；[#9079](https://github.com/verl-project/verl/pull/9079)（2026-12-08，[`ebbb6a8c76`](https://github.com/verl-project/verl/commit/ebbb6a8c76dd6e48e1b2c2dfc9e5fdc714ca43bf)）。

Qwen3.5及MoE的text-only类型补上packed `cu_seqlens`能力标记，穿过`**kwargs`、fused LM head、PEFT及FSDPTurbo封装仍传长度边界；Transformers≥5.20缺外部causal-conv/FLA时也走packed fallback。CPU35项回归通过，未给全模型GPU训练对照。

vLLM IPC的未量化base-weight分桶传输则暂时关闭逐次`load_weights`完整性校验，范围从MTP扩到普通fused投影/绑权别名，避免两个分片跨桶时误报；上下文在异常时恢复，LoRA adapter、量化模型及磁盘加载仍受原校验约束。建议自定义engine和小bucket配置优先核对。

### DeepSpeed：AutoTP复制K/V归约可延至梯度累积边界

**项目/日期/固定版本：**deepspeedai/DeepSpeed；[#9064](https://github.com/deepspeedai/DeepSpeed/pull/9064)（2026-12-08，[`203ca37df1`](https://github.com/deepspeedai/DeepSpeed/commit/203ca37df10a104b2a63e1fd92e42897c24b71e1)）。

GPTBigCode MQA（多查询注意力）在各TP rank复制K/V，ZeRO0/1且`param.grad`保留全累积窗口时，K/V小归约由每微批改为每优化步一次；ZeRO2/3及非累积grad路径仍逐微批。还修正BF16优化器原地清grad却被误判为累计的delta减法，状态按reducer而非全局保存。

24层、hidden2048、seq1024、BF16、TP4/ZeRO1，4×A100的GAS8/32分别713.5→661.9、2915.2→2605.4ms，4×910B4也有配对收益；GAS1没有收益，其他模型/分片方式不能外推。建议复制KV的小collective占比高时复现，并检查自定义优化器是否真的累积`param.grad`。

### DeepSpeed：重复权重迁移先prepare，地址合同与分期释放需一起管理

**项目/日期/固定版本：**deepspeedai/DeepSpeed；[#9118](https://github.com/deepspeedai/DeepSpeed/pull/9118)（2026-12-08，[`17ad47753c`](https://github.com/deepspeedai/DeepSpeed/commit/17ad47753c95a75f6a8e0fad7e077235d3cc12f2)）。

Affine transfer新增collective `prepare_transfers`，把验证、别名检查、调度、digest一致性、arena/view建立前置，重复`run()`默认检查实际buffer位置/shape/stride等；`check=False`会跳过检查。可选融合copy、单节点对称窗口和`release_staging`；默认仍copy_及staged路径。

历史修订的L20/B70热run低于逐次execute，但最终修复后未复测；融合copy既有+5%变慢也有−7%改善，不能报统一倍数。handle持有storage，ZeRO3 offload前需释放并在reload后重prepare；陈旧view即使地址检查也不代表当前参数。建议把它视为重复同步计划的接口进展，多节点及最终版XPU仍待验。

### DeepSpeed：静态rollout把完整解码步录图，Qwen3.5-27B解除旧GQA限制

**项目/日期/固定版本：**deepspeedai/DeepSpeed；[#9079](https://github.com/deepspeedai/DeepSpeed/pull/9079)（2026-12-08，[`d8a8e2f717`](https://github.com/deepspeedai/DeepSpeed/commit/d8a8e2f717dd0abd1f8e2d438fc4dc7f56257fbf)）；[#9224](https://github.com/deepspeedai/DeepSpeed/pull/9224)（2026-12-08，[`5f38584224`](https://github.com/deepspeedai/DeepSpeed/commit/5f38584224765cc6b899c26bd21899e427cabaa3)）。

静态CUDA graph从只包forward扩到采样/重复惩罚、EOS标记、位置/mask/output更新，EOS每16步查一次，暖身后恢复RNG。ZeRO3每forward重聚权重会改变地址，补丁显式退eager。L20/Qwen3-0.6B长输出无EOS的吞吐几乎不变，价值主要是避免逐token host同步及到EOS后继续生成。

segKI解码注意力另删除“GQA比例必须整除16”的旧限制，只保留整数比例，让24Q/4KV的Qwen3.5-27B可选融合核。4×L20、TP4图路径有核级与模型验证；未给这里可归因的整网加速比例。建议核对图签名、停止语义及TP投影几何。

### DeepSpeed：Ulysses子组rank与两个mask边界修复

**项目/日期/固定版本：**deepspeedai/DeepSpeed；[#9215](https://github.com/deepspeedai/DeepSpeed/pull/9215)（2026-12-08，[`b4e72e729a`](https://github.com/deepspeedai/DeepSpeed/commit/b4e72e729a4dbdb68c546d903669d48221151e04)）；[#9205](https://github.com/deepspeedai/DeepSpeed/pull/9205)（2026-12-08，[`5a87e94b4f`](https://github.com/deepspeedai/DeepSpeed/commit/5a87e94b4f20f3e495b51329429773281d14f3c1)）；[#9249](https://github.com/deepspeedai/DeepSpeed/pull/9249)（2026-12-08，[`28c6478de7`](https://github.com/deepspeedai/DeepSpeed/commit/28c6478de747faaffa28d42364f04610192505f0)）。

不均匀head的Ulysses all-to-all现从调用的`group`取rank，避免显式子组与全局SP（序列并行）状态不一致，造成每个rank都用0号split；真实双rank CPU/Gloo前反向回归通过，CUDA/NCCL未验。

chunked CE对词表前缀全为−inf的块维持零贡献，避免`−inf−−inf`先把累加污染成NaN，RTX3090上76测试通过。旧`triton_flash_attn`则补越界load/store及softmax key mask，修非BLOCK整数倍长度；新增S=16/100/129测试在作者CPU环境全部跳过，GPU修复效果仍待核验。建议相关使用方优先做负例回归。

### Transformers：图捕获fallback、Ergo混合精度分片与Mamba2限幅修复

**项目/日期/固定版本：**huggingface/transformers；[#51770](https://github.com/huggingface/transformers/pull/51770)（2026-12-08，[`5cae489041`](https://github.com/huggingface/transformers/commit/5cae48904109d566abca842923786e7fd63fd16c)）；[#51602](https://github.com/huggingface/transformers/pull/51602)（2026-12-08，[`5c741e5558`](https://github.com/huggingface/transformers/commit/5c741e5558569b9059500f36d03ac7d8af90c415)）；[#50939](https://github.com/huggingface/transformers/pull/50939)（2026-12-08，[`9623b2cc25`](https://github.com/huggingface/transformers/commit/9623b2cc25c97dc0f04241553af9a03c231b1a4b)）。

MoE的grouped_mm fallback注册`cudagraph_unsafe`标签（PyTorch有该tag时），避免SM<89的内部GPU→CPU拷贝在`reduce-overhead`捕获中崩溃。Ergo的FSDP2（完全分片数据并行第二版）plan把受保护FP32 norm/gate/router与BF16投影分组，双rank CPU前反向对参考通过，GPU/NCCL及发布全checkpoint未验。

Mamba2缓存单token更新接口没有`dt_limit`，有界配置先显式softplus并clamp，再关闭kernel内softplus；相关模型初始化统一，CPU缓存/保存加载回归通过，GPU/Hub核未重跑。建议升级时检查图路径是否实际被分区、混dtype组和prefill/decode时间步语义。

### Transformers：GPT-Neo和BLOOM接入共享注意力接口

**项目/日期/固定版本：**huggingface/transformers；[#51767](https://github.com/huggingface/transformers/pull/51767)（2026-12-08，[`4dd334ed32`](https://github.com/huggingface/transformers/commit/4dd334ed329f1afe55fb9427d2293f72bb9704e6)）；[#51776](https://github.com/huggingface/transformers/pull/51776)（2026-12-08，[`bbe53e3454`](https://github.com/huggingface/transformers/commit/bbe53e34545eb896f75ba3ce3d5b8e621ca19a2b)）。

GPT-Neo按层类型构造全局/滑窗mask，并把窗口传给所有attention backend，修FA2把局部层误当全前缀；新增SDPA/FlexAttention，局部DynamicCache只保留window−1。BLOOM把未缩放ALiBi折入因果mask后接SDPA，Flash Attention因加性bias仍不支持；两者checkpoint键不变。

CPU及局部GPU输出/生成回归有证据，但不同实现/加法顺序并非逐位相同，未提供整模型加速。建议老模型多backend部署核对超过滑窗的长prompt及padding，而非只看短prompt一致性。

### TRL：AsyncGRPO树打包的索引注意力直接算选中keys

**项目/日期/固定版本：**huggingface/trl；[#8797](https://github.com/huggingface/trl/pull/8797)（2026-12-08，[`08a90f58cf`](https://github.com/huggingface/trl/commit/08a90f58cfe41ce78f85055b7414c82f57d5574a)）；[#8837](https://github.com/huggingface/trl/pull/8837)（2026-12-08，[`7681bb5a12`](https://github.com/huggingface/trl/commit/7681bb5a125ba621c71dcf8b6811631226270705)）。

Transformers≥5.27时，indexed attention的树路径改在共享压缩分组/选择/ngram函数上patch，旧版保留Qwen4专用路径。注意力核直接接每query的index、只gather选中keys，代替构造完整top-k mask后仍做二次方SDPA；无key行输出0，反向K/V梯度用FP32 atomics累加。

H100单个Qwen4-35B-A3B indexed层、64k、2048-key预算的前反向6.22→0.98s是局部6.4倍，不能当RL整步收益。索引、树隔离及梯度对FP64 mask参考测试通过；原子梯度不能据此宣称确定性。建议长树打包优先复现并锁定Transformers版本。

### TRL：Pixtral混长度prompt不再强行拼tensor

**项目/日期/固定版本：**huggingface/trl；[#8855](https://github.com/huggingface/trl/pull/8855)（2026-12-08，[`3c2306c89d`](https://github.com/huggingface/trl/commit/3c2306c89d9bf833999cd5d0014ba75660ef3075)）。

GRPO/RLOO/Distillation及GOLD/SDFT/SDPO的批量prompt分词显式`return_tensors=None`，保留ragged token列表，避免Pixtral默认PyTorch tensor在同batch长度不等时报错。H100、Transformers5.27各训练器测试文件通过。

对话prompt在Transformers<5.23仍可能忽略这个参数，该条件的测试被跳过；因此不能宣称整个旧版本范围全修。建议Pixtral在线训练升级或先验分词输出，不需要把普通batch padding重新混进生成合同。

### vLLM v0.35.0正式发布：运行时基线和移除项是升级重点

**项目/日期/固定版本：**vllm-project/vllm；[v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)（2026-12-08T11:07:57Z，[`4cc0dd4cb9`](https://github.com/vllm-project/vllm/commit/4cc0dd4cb95e7cbe783e2532778520cfda95b914)）。

发布说明收拢Kimi K3.1、HY4、Inkling2等模型及并行/硬件支持；迁移更需要注意默认Python3.14、CUDA13.2.1、ROCm10.1，以及Mamba1、lm-format-enforcer和旧参数移除，embedding/lm_head LoRA改为显式开启。建议先审镜像、依赖与参数兼容表，再验证自己的模型。

这是正式发行事件；其说明包含先前已报道的PR，未重复登记那些版本，也未把发布说明中的局部倍数重新当本日实验。下列同日主干/分支合入项是否进入v0.35.0，应按这个tag核对，不能只凭发布时间推断。

### vLLM：五类模型的PP边界直接发送SP分片

**项目/日期/固定版本：**vllm-project/vllm；[#72131](https://github.com/vllm-project/vllm/pull/72131)（2026-12-08，[`52c991bb36`](https://github.com/vllm-project/vllm/commit/52c991bb36283d6303f00d8cbea034c57d0eb0ab)）。

DeepSeek-V3.2/V4/V4.1、MiniMax-M3和Step5的NVIDIA实现用ceil(tokens/TP)行作为SP中间buffer，只在首PP（流水线并行）stage分片，stage之间直传对应TP shard；末stage输出/MTP所需gather保留，index、relay和drafter辅助hidden仍按各自完整行合同传递。

B300的PP2×TP2等配置用copy-engine和NCCL两种transport核对文本/logprob与MiniMax草稿接受均相同；未给整机性能对照。建议PP链路冗余all-gather明显时阅读该数据布局改动，别把“少一次通信”直接折算为速度。

### vLLM：编译临时峰和loader通信池不再长期挤占KV

**项目/日期/固定版本：**vllm-project/vllm；[#54209](https://github.com/vllm-project/vllm/pull/54209)（2026-12-08，[`17bcbd30e4`](https://github.com/vllm-project/vllm/commit/17bcbd30e4157d9fafdcc448f112b1a9cdc7510d)）；[#72573](https://github.com/vllm-project/vllm/pull/72573)（2026-12-09，[`1ec982504e`](https://github.com/vllm-project/vllm/commit/1ec982504e48c1c2d85ac49c8dde64b928fd60dc)）。

AOT编译结束时从内存profiling高水位剔除已释放的编译临时量，同时保住此前encoder等真实峰；非AOT编译与首forward难拆开，维持旧保守预算。H100/Qwen3-30B-A3B W4A16小配置，冷启动KV599,040→605,184token、与热启动相同；默认/大配置forward峰更大，没有收益。

fastsafetensors多rank加载改用临时process group，loader关闭后连同NCCL传输buffer释放，异常/提前关闭也清理。2×B300 MiniMax此前少32个KV block的差额恢复；对照默认loader的快加载时间主要来自加载器本身，不能全归这个清理补丁。建议看冷/热KV预算及加载后常驻显存，分别归因。

### vLLM：主动暂停健康引擎进入恢复，端口冲突改为快速失败

**项目/日期/固定版本：**vllm-project/vllm；[#65200](https://github.com/vllm-project/vllm/pull/65200)（2026-12-08，[`31e1946605`](https://github.com/vllm-project/vllm/commit/31e19466055f1fdc4d45d353e74342c26d8daf2d)）；[#61102](https://github.com/vllm-project/vllm/pull/61102)（2026-12-08，[`1338105843`](https://github.com/vllm-project/vllm/commit/1338105843fc8baa2c199bf9af49f16cd73f0ce0)）。

容错controller可提前关admission、等待device完成再暂停健康引擎；缩容成功投票后唤醒所有存活engine，修DP coordinator丢失时显示健康却不继续服务。4×H100、DP/EP4、NIXL EP的idle/busy重试及BF16/FP8缩容有回归，进行中的collective仍可能等待backend超时，NPU未验。

stateless DP无协调store时，leader端口冲突不再单独换端口把其他rank留在旧地址，而是一次尝试后明确失败。该小修复仅lint/语法验证，未完成真实双rank占端口复现。建议部署方分别验证恢复后第一条请求及rendezvous错误传播。

### vLLM：KV外存修复复用竞态、永久假命中和Mamba少算块

**项目/日期/固定版本：**vllm-project/vllm；[#69271](https://github.com/vllm-project/vllm/pull/69271)（2026-12-08，[`26b69837e5`](https://github.com/vllm-project/vllm/commit/26b69837e5a0b0b21d89ea036f596d2276e897c2)）；[#72259](https://github.com/vllm-project/vllm/pull/72259)（2026-12-08，[`a55135a699`](https://github.com/vllm-project/vllm/commit/a55135a69929eb94a2d0ee16774e369d8674b285)）；[#70743](https://github.com/vllm-project/vllm/pull/70743)（2026-12-08，[`3d9b063e66`](https://github.com/vllm-project/vllm/commit/3d9b063e66ec3663435b3258ddfde93e073eec85)）。

HF3FS抢占前等待该请求异步save把KV gather到自有device buffer，避免已回收块被另一请求写后又存到旧hash；等待不要求3FS落盘，但无timeout且可能受前序队列拖延。A10G回归直接检查存储页，未验证所有分布式存储故障。

direct-FS失败load会移除索引并标miss，TP×PP×PCP所有rank文件齐才算命中，消除重启后反复失败且不重写的“毒前缀”；tiering单文件路径保留原合同。Mamba/GDN同一步采用外部cache hit时，则把其最后state块单独计入，不再塞进chunk上限，防满池预算通过后EngineCore崩溃。建议启用这些connector时先验抢占、丢rank文件和临界容量，而非只测命中速度。

### vLLM：采样FP32副本强制紧凑stride，补batch-invariant的一行边界

**项目/日期/固定版本：**vllm-project/vllm；[#72565](https://github.com/vllm-project/vllm/pull/72565)（2026-12-08，[`42a82be1d7`](https://github.com/vllm-project/vllm/commit/42a82be1d783f37921c9f0101e0479314fb930df)）。

词表未按16对齐时，一行裁切logits被PyTorch视为contiguous，`empty_like`却保留padding stride；多行副本stride不同，Triton据此选不同向量归约，processed logprob可差1ULP，top-p支持集也可能变化。现用`memory_format=torch.contiguous_format`明确分配，统一alone/batched核变体，拒绝采样同样复用该路径。

补GPT-2单请求与8请求batch的token/logprob逐位回归。这只关闭已定位的stride差异，不能证明所有采样和trainer之间端到端逐位一致。建议RL对齐与批不变部署优先检查，未给整网性能数据。

### vLLM：GLM-5.3-Flash Hopper专用解码扩到TP8

**项目/日期/固定版本：**vllm-project/vllm；[#72496](https://github.com/vllm-project/vllm/pull/72496)（2026-12-08，[`61d671c256`](https://github.com/vllm-project/vllm/commit/61d671c256906b4d79a499d0746b386f098a1c6b)）。

专用runtime把Hopper允许TP从4扩到4/8，仍受BF16、PP1/DP1、无EP等现有部署门限约束，配套all-reduce/mHC核按8rank分发。作者32请求、并发1、2入/1024出、MTP5的输出吞吐462.05→600.84tok/s，但接受长度也3.96→4.28，AIME25为0.8333→0.8且误差大。

因此标题约30%是该组合观测，不能归为核本身无数值变化的净收益；表中未完整说明具体GPU型号、重复轮次。建议Hopper TP8用户复现同输入接受率与尾延迟，再决定采用。

### vLLM（含特性分支）：MI355X增加模型专用路由，依赖与采样条件需单列

**项目/日期/固定版本：**vllm-project/vllm；[#72023](https://github.com/vllm-project/vllm/pull/72023)（2026-12-08，[`b624cae81f`](https://github.com/vllm-project/vllm/commit/b624cae81f5dedfd2f72592508c70596ed00b4c3)）；[#69172](https://github.com/vllm-project/vllm/pull/69172)（2026-12-08，[`e164ce3c18`](https://github.com/vllm-project/vllm/commit/e164ce3c18946eef10ae27341cc96b5110440c7f)）。

DeepSeek-V4.1的gfx950 `--monokernel`路径允许per-tensor FP8 KV参与K2层后段+下一层K1合并，并扩TP4/8调优及draft/head周边融合；是特定平台/模型路径，未新增通用KV格式。本文只核对runner门限等选定patch，未对整个持久核做正确性审计，不引用大组合中无法拆分的提速。

Kimi-K3.1-Pro的#69172实际合入**`k31-amd-tracking`特性分支**，十类route在gfx950且装有外部`amd_kernels`时开启，op拒绝则退stock，Docker未pin该依赖。其端到端表用较早head、合成接受率及有graph显存问题的ROCr，后续buffer回收未同条件重跑；不能写成主干默认已获该表收益。建议按分支+外部库commit锁定复现，优先核验真实接受率和KV池。

### vLLM：Intel XPU可选新注意力backend，AMX CPU补权重量化模型

**项目/日期/固定版本：**vllm-project/vllm；[#69588](https://github.com/vllm-project/vllm/pull/69588)（2026-12-08，[`67fc819303`](https://github.com/vllm-project/vllm/commit/67fc81930318a1e2042c52d0fd09fadd659956b6)）；[#72418](https://github.com/vllm-project/vllm/pull/72418)（2026-12-08，[`43d8e6f21f`](https://github.com/vllm-project/vllm/commit/43d8e6f21f8f106e920c74451c6fbebe499cf5b9)）。

`XPU_ATTN`显式启用，混合batch拆decode/prefill两核，支持滑窗、sink、FP8 KV等，ALiBi/softcap等在初始化拒绝；默认选择不变。4×Arc Pro B70、Qwen3-30B-A3B、160请求/并发16、2048入出，输出865.04对原backend866.93tok/s，属支持面进展而非加速结论。

x86 AMX则补compressed-tensors W8A16 FP8及MXFP4 W4A16 linear/MoE选择，复用已有AMX核并修BF16 bias。Xeon6972P的测试与GSM8K有条件通过，不需要AMX-FP8来跑weight-only FP8；无端到端速度对照。建议按实际attention能力和量化格式选择，勿将weight-only支持读成原生FP8计算。

### SGLang：统一内存窗口预算计入decode锁页，并修后续reservation过算

**项目/日期/固定版本：**sgl-project/sglang；[#56009](https://github.com/sgl-project/sglang/pull/56009)（2026-12-08，[`8f0bb4daee`](https://github.com/sgl-project/sglang/commit/8f0bb4daee027ee69444b6e2105b0ba07942f1ea)）；[#56368](https://github.com/sgl-project/sglang/pull/56368)（2026-12-08，[`0bb3a9f423`](https://github.com/sgl-project/sglang/commit/0bb3a9f42386f5000487d58210dac8d4006d40ae)）。

窗口子池原只按prefill估算，长cached prefix+短尾时没算decode期间仍锁在树上的prompt页。`request_demand`加入retirement/page rounding/decode-ahead及prefix-sharing约束，运行请求重定价改为预计算几何后做少量整数运算；紧接#56368让reservation用未page-ceil的真实尾长，与admission同价，避免凭空多锁一页、少收第二个请求。

B300/gpt-oss-20B、统一内存、1024共享前缀请求的1024输出例，retraction由3次运行2/0/3变0/0/0，吞吐−0.6%、平均首token时间+1.5%，这是容量正确性换取保守批量而非必然提速。最终清理提交未重跑，PD/投机/HiCache服务未全验；建议先核对分池承诺与真实占用，再看吞吐。

### SGLang：KDA投机验证修请求行、图重放与QKV stride三类错误

**项目/日期/固定版本：**sgl-project/sglang；[#56157](https://github.com/sgl-project/sglang/pull/56157)（2026-12-08，[`3d4f0658d1`](https://github.com/sgl-project/sglang/commit/3d4f0658d19e0db14c20b03f120ba74be814f361)）；[#56160](https://github.com/sgl-project/sglang/pull/56160)（2026-12-08，[`6d6b760f80`](https://github.com/sgl-project/sglang/commit/6d6b760f80a578f0ed07144c9206716ee370baf7)）；[#56015](https://github.com/sgl-project/sglang/pull/56015)（2026-12-08，[`97cbe93cbf`](https://github.com/sgl-project/sglang/commit/97cbe93cbf2aa7b902e983ca526b40c12f8e8658)）。

KDA fused-accept的scratch/accept length改用request-table行而非独立mamba slot，graph每次warmup/capture重建索引、replay刷新静态request行，padding只落保留行0；packed QKV的strided view先contiguous再传FlashInfer verify。PP投机共用helper另把padding从最后一个真实请求可能占用的`pool_size`改到0，防覆盖其state。

B300/Kimi-Linear+DFlash的GSM8K由错误fused-accept约0.0145恢复到0.8965附近，但此对照还带三个相同本地workaround，其中连续QKV已另由#56160合入，且最终清理head未逐项服务复测。PP修复只跑kernel测试，未跑PP serving。建议相关配置优先升级或回移三项，并重新核验接受长度，不能把原先异常高接受率当性能成绩。

### SGLang：Nemotron-H Mamba2投机验证用ReplaySSM，省state不等于多KV

**项目/日期/固定版本：**sgl-project/sglang；[#53205](https://github.com/sgl-project/sglang/pull/53205)（2026-12-08，[`c9ea3c90a7`](https://github.com/sgl-project/sglang/commit/c9ea3c90a74a65d821a7086e901f1b7f316aef6a)）。

接入FlashInfer checkpointing SSU，verify把每draft的x/B/dt写slot ring，commit重放已接受前缀原地物化state，替代逐draft完整SSM快照。仅CUDA、FlashInfer mamba、BF16、topk1、最多8draft、static ragged verify；拒绝PP spec、统一内存、随机舍入和PD prefill server。

B300 TP4 Nemotron-3-Super-120B，intermediate SSM7.66GB改2.81GB ring，但现有配置器把空出的内存分给更多state slot，KV token反而27.85M→21.18M。并发1、8192入/1024出且合成接受长度3.1，TPOT1.520→1.496ms；质量另做真实采样多轮、差在噪声内。建议先审内存分池和支持组合，不能宣称所有缓存容量都增加。

### SGLang：共享专家通信旁路重叠，H200 all-reduce表重新调优

**项目/日期/固定版本：**sgl-project/sglang；[#55249](https://github.com/sgl-project/sglang/pull/55249)（2026-12-08，[`291657290b`](https://github.com/sgl-project/sglang/commit/291657290bf5431b087ff0f295bd2386d7105cb2)）；[#55669](https://github.com/sgl-project/sglang/pull/55669)（2026-12-08，[`5a7d4df6fc`](https://github.com/sgl-project/sglang/commit/5a7d4df6fce8df811a8bee00d93b6aef6aa9671e)）。

Kimi K3 MegaMoE在attention-TP共享专家组、连续输入且AG/RS都能用SP push时，把all-gather+shared MLP+reduce-scatter放侧流；主流在MegaMoE前等AG，侧流等MegaMoE后才RS，避免whole-grid核与collective同跑。GB300 NVL72的agentic部署观测ITL改善，但带未上主干补丁、部分比较跨镜像，当前head准确率也未重跑；只建议同部署做隔离A/B，不采用25%为独立普遍收益。

SM90 CARv2表按H200 2–8rank sweep加入two-shot-push并重设门限，部分中等消息局部时间下降；输出对NCCL逐位，其他大小大多持平。没有整模型数据，H100等未重做同一sweep；建议先看实际消息分布与workspace cap。

### SGLang：Ascend预填充图修metadata ABI、AllGather行宽与DSA布局

**项目/日期/固定版本：**sgl-project/sglang；[#53732](https://github.com/sgl-project/sglang/pull/53732)（2026-12-08，[`d94fc7c363`](https://github.com/sgl-project/sglang/commit/d94fc7c3631fa9a5ddf7106bd10862d2a14f6e2c)）。

CANN9.2的sparse-attention metadata为2048 int32、lightning indexer为1024，现分别按producer尺寸分配；attention-DP/TP图捕获按本rank真实行宽发布AllGather布局。DSA（DeepSeek稀疏注意力）query/indexer分片在NPU prefill图内关闭，保证capture/replay padding变化时的布局相同，eager仍可分片。

A3 GLM5.3 W8A8硬件回执的受控GPQA子集2/28→16/28，全量178/198；这些不是最终head复跑，最终head40项CPU回归通过。每rank工作可能变多，未测性能代价。建议先解决图可用性/质量，再采耗时，不把关闭分片解释为性能优化。

### SGLang：进程检查点生命周期与外部linker预算基础落地

**项目/日期/固定版本：**sgl-project/sglang；[#45769](https://github.com/sgl-project/sglang/pull/45769)（2026-12-08，[`87f661d56d`](https://github.com/sgl-project/sglang/commit/87f661d56daf65f167ef0d193f79e240e289efd1)）；[#54621](https://github.com/sgl-project/sglang/pull/54621)（2026-12-08，[`1e14b05c17`](https://github.com/sgl-project/sglang/commit/1e14b05c174142c087e2c88ffc2545c8e673112c)）。

新增prepare/status/restore，把暂停生成、等scheduler空闲、释放KV、重建KV并恢复串成状态机；PP须所有stage都释放后首stage才报告prepared，重复restore幂等。2×A100 TP2/PP2做原地周期验证；真正CRIU/新pod恢复仅较早版本与PD后续补丁组合验证。多tokenizer worker的abort仍有晚到请求竞态，Rust server尚无这些routes。

独立hybrid-linker基础支持MTP draft KV/Mamba/DSA池拼装和固定state-slot admission，排除被外部linker pin住的slot并延后CoW分配。默认hooks为no-op，这是Supernode L1共享的前置基础，**不代表完整跨实例共享功能已交付**。建议编排/缓存集成方阅读完成信号和slot所有权。

### SGLang：ROCm长上下文图和H200扩散Ulysses流水门限更贴活跃形状

**项目/日期/固定版本：**sgl-project/sglang；[#49563](https://github.com/sgl-project/sglang/pull/49563)（2026-12-08，[`f83de775b3`](https://github.com/sgl-project/sglang/commit/f83de775b3c072690d3c3b45237f78e447678b28)）；[#56415](https://github.com/sgl-project/sglang/pull/56415)（2026-12-09，[`020a303bfe`](https://github.com/sgl-project/sglang/commit/020a303bfee0a9548ca4f0cdbbd73481ddea814c)）。

DeepSeek-V4.1 HIP的bounded decoder replay与breakable prefill graph可配合，metadata按活跃context刷新而非固定16k，晚层tail graph按真实尾行bucket，暂不支持attention DP。MI355X TP2、128k缓存+512新token的TTFT104→52ms是特定图/门限组合，agentic整体吞吐只107,569→108,039tok/s/GPU，不能直接报整机2倍。

扩散通信另把NVLink head-group最小fill从3降2个128行tile波次，使MiniMax-H3/Ulysses8在H200自动选7组流水；8×H200同卡A/B/A/B、五prompt/arm约36.8→36.5s，输出文件逐字节相同。B300同shape仍低于门限而走顺序路径，不能照搬H200选择。

### PyTorch主干：确定性模式的FMA与embedding梯度数值合同改变

**项目/日期/固定版本：**pytorch/pytorch；[#208459](https://github.com/pytorch/pytorch/pull/208459)（2026-12-08，[`1f9dfa7f0f`](https://github.com/pytorch/pytorch/commit/1f9dfa7f0fb115f9a3ec32fb421a8ac4cbe09ca9)）；[#208188](https://github.com/pytorch/pytorch/pull/208188)（2026-12-08，[`8ed61da693`](https://github.com/pytorch/pytorch/commit/8ed61da6933f351bcae822f705cfddb25ee18fce)）。

Inductor在开源默认下，确定性/batch-invariant模式关闭隐式FMA（乘加融合）收缩，减少autotune配置导致的数值变化；`enable_fp_fusion=True`可显式沿用旧数值，显式`tl.fma`仍融合，内部fbcode暂保旧默认。

CUDA/HIP deterministic embedding backward改固定顺序、双float约48bit累加后一次舍入，compile不再分解成另一套index_put归约，与eager对齐；一般模式及embedding_bag不变，少数密集重复/compiled FP32形状会更慢。建议更新黄金数值并检查确定性模式成本，约48bit累加仍有近tie边界，“确定性”也不保证与旧版逐位相同。

### PyTorch主干：logsumexp反向不再被舍入后的forward结果统一缩放

**项目/日期/固定版本：**pytorch/pytorch；[#207204](https://github.com/pytorch/pytorch/pull/207204)（2026-12-08，[`e563c51f68`](https://github.com/pytorch/pytorch/commit/e563c51f68b7cd79f061d87ff443d5b5e37d57a0)）。

反向直接实现`grad * softmax(input)`，末维一阶走融合softmax，其余/高阶按exp和再归一化；避免BF16结果在−100附近舍入后，使两个等值输入梯度从应为0.5变0.6055。新结果改变既有梯度；含+inf的slice也由部分NaN改为全NaN，高阶与窄CPU行有成本边界。

CPU/CUDA/MI325X/MI355X的精度与高阶回归有作者证据，性能收益依shape而异。建议大偏移loss、归一化或RL数值对齐用例重点回归，不把loss前向不变当反向合同没变。

### PyTorch主干：FlexAttention增宽输出与两项反向修复，cuDNN问题shape先回避

**项目/日期/固定版本：**pytorch/pytorch；[#208628](https://github.com/pytorch/pytorch/pull/208628)（2026-12-09，[`ed1162b894`](https://github.com/pytorch/pytorch/commit/ed1162b894b7a628b720f13ebef58effa3d025ce)）；[#208627](https://github.com/pytorch/pytorch/pull/208627)（2026-12-08，[`bab0d537f1`](https://github.com/pytorch/pytorch/commit/bab0d537f1781c4043a92e9d1a6b64571187fa8a)）；[#207021](https://github.com/pytorch/pytorch/pull/207021)（2026-12-08，[`c903da20d9`](https://github.com/pytorch/pytorch/commit/c903da20d93073a28322ca8193a8c7d1e63cb991)）；[#207841](https://github.com/pytorch/pytorch/pull/207841)（2026-12-08，[`420c3c80ab`](https://github.com/pytorch/pytorch/commit/420c3c80aba2f44232a2211c7b2a27f315cdf509)）。

FlexAttention新增`out_dtype`：BF16/FP16输入可存FP32输出，FP8可升FP16/BF16/FP32；只放宽最终输出存储，PV前概率和值仍按输入精度，Q/K/V梯度也不自动升精度。GB300单次微基准BF16→FP32输出，前反向1.928→1.967ms、前向后活跃allocation65→129MiB，属准确性/内存权衡，非峰值。

仅aux logsumexp参与loss时的`grad_out=None`现补零，score_mod捕获buffer的原地修改信息继承主图，防compile忽略写入。另SM100/103、mask、训练Q梯度、Q/K/V head_dim256且2≤K<128的cuDNN SDPA会被选择器拒绝，回退其他可用backend以规避NaN。建议复核具体backend和数值；显式FLASH/FLYDSL以及编译CPU/MPS不支持新增增宽路径。

### PyTorch主干：hipBLASLt算法查询结果按线程缓存

**项目/日期/固定版本：**pytorch/pytorch；[#205491](https://github.com/pytorch/pytorch/pull/205491)（2026-12-08，[`9a0a7a9e96`](https://github.com/pytorch/pytorch/commit/9a0a7a9e96557a8ede7ecedc5b7dba8a7fa61cef)）。

重复GEMM配置可复用完整heuristic结果，线程内LRU默认1024项，失败查询不缓存，执行拒绝就驱逐并fallback，workspace每次重新获取；不覆盖scaled/int8/grouped GEMM，不是离线调优或内核benchmark。

MI355X BF16256³重复调用的host时间9.00对禁用10.84µs；4096shape持续miss及8线程表差异在噪声内，未给训练整步收益。建议仅在host查询占比高的eager小GEMM关注，`TORCH_HIPBLASLT_HEURISTIC_CACHE_LIMIT=0`可做局部对照。

### vLLM Ascend 0.30.0.post2正式归档：KV正确性修复有保守吞吐代价

**项目／版本：** [vllm-project/vllm-ascend `v0.30.0.post2`](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0.post2)；2026-12-08T04:07:14Z。

12/8正式发布汇集0.30维护线：chunked prefill不再用历史key发布已释放SWA槽，bulk-save保留源block到所有worker读完；balance/dyntra恢复同步外部KV load标记，避免layerwise加载被延至forward之后。整批save fence恢复是保守正确性策略，发行说明明确可能降低pooling吞吐，不能只写“升级更快”。

vLLM仍锁0.30.0，torch_npu2.10.0.post7、Triton Ascend3.6.0.post2；KV Pool依赖升1.3.1，CANN基础镜像按A2/A3/A5 UBX/PCIe区分。SFA ACLNN入口命名空间改为SparseFlashAttentionVllm，直接调用者需重编；torch.ops名称不变。支持native packed MXFP4限定group32、无activation recipe的权重格式。建议维护线部署者考虑升级并核版本矩阵。**发行说明可证明该版本宣称纳入的能力，不能推定本日报其它12/8主干PR也在此包。**

### ATOMesh独立router wheel：服务路由可从推理引擎镜像拆出

**项目／版本：** [ROCm/ATOM `atomesh-v0.2.0.dev202612080744`](https://github.com/ROCm/ATOM/releases/tag/atomesh-v0.2.0.dev202612080744)；2026-12-08T12:27:35Z。

12/8开发工件把ATOMesh router单独发布为pip wheel，可置于ATOM/vLLM/SGLang镜像；不依赖Python包、也不链接libpython，目标Linux x86_64与glibc≥2.34。固定源码3fb1f87b97c52baae03064b7097cd1321147a30d，附wheel与Cargo.lock校验和。

这是独立router分发，不包含USE_ATOMESH_ENTRYPOINTS的ATOM standalone引擎，亦不是全后端热更新保证。建议需要统一多后端路由的团队考虑复现部署隔离；dev版本和运行时平台约束保留，无性能提升主张。

<a id="section-6"></a>
## 硬件软件协同

### FlashAttention 4：运行时布尔与 constexpr 混写导致稀疏 JIT 分支无法裁剪

**项目／版本：** Dao-AILab/flash-attention；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[Dao-AILab/flash-attention #3333](https://github.com/Dao-AILab/flash-attention/pull/3333)

`compute_full_blocks=False` 本应不访问 full-block 输出，旧条件把 runtime `is_full` 放在 constexpr 判断左侧，CuTe DSL 仍追踪到向 None 写值而崩溃。改为先以 constexpr 裁掉分支，再判断 runtime 值。

作者 B300 SM103 验证开／关两种模式，修复的是 JIT 编译失败；不是新的稀疏注意力算法，也无吞吐增益主张。建议使用 `compute_block_sparsity` 的用户考虑更新。

### Triton：同步优化改为跟踪 allocation／slot 身份，避免把复用地址误判成同一事件

**项目／版本：** triton-lang/triton；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[triton-lang/triton #13157](https://github.com/triton-lang/triton/pull/13157) · [triton-lang/triton #13158](https://github.com/triton-lang/triton/pull/13158) · [triton-lang/triton #13159](https://github.com/triton-lang/triton/pull/13159) · [triton-lang/triton #13160](https://github.com/triton-lang/triton/pull/13160) · [triton-lang/triton #13161](https://github.com/triton-lang/triton/pull/13161)

五个独立补丁围绕同一原则：TMA wait 与 copy 按 mbarrier allocation 匹配，不能只看共享内存地址；noinline helper 在同一 allocation 可由 TMA wait 覆盖可见性，但 allocator 复用时保留屏障；线程0自己的 scalar store 可直接经自身 arrival 发布，tensor多lane仍需会合。

TMEM 无条件覆盖只有在绑定未变、每词仍由同warp持有时才终止旧依赖追踪；ring slot 证明跨前向分支保留，到真实反向／自循环边才失效。这些有 MLIR 回归例而无统一模型测速，建议编译器／warp specialization 开发者深入阅读，不能归成“删除同步总会更快”。

### Triton：FP6 TMA 的传输字节与存储占用分开计，AMD prefetch 也补边界

**项目／版本：** triton-lang/triton；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[triton-lang/triton #13169](https://github.com/triton-lang/triton/pull/13169) · [triton-lang/triton #13021](https://github.com/triton-lang/triton/pull/13021)

ConSan 原把 packed FP6 的共享内存占用当成到达 payload：32×128 tile 占4096字节但仅传3072，导致有效 wait 被报死锁。补丁完成计数乘3/4，竞态检测仍覆盖整个占用；作者SM103 24种测试及故意错误的负对照通过，属于诊断器误报修复，不是放松真实同步。

AMD GL2 prefetch 另在 peer CTA／warp／lane 间拆 cache lines 减少重复，并 clamp 非投机坐标避免越界预取崩溃。建议低精度核与AMD编译器用户分别核查；没有整模型加速结论。

### AITER：小 token MoE 可省排序 launch，NVFP4 sparse prefill 新核仍未接默认调用

**项目／版本：** ROCm/aiter；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[ROCm/aiter #9360](https://github.com/ROCm/aiter/pull/9360) · [ROCm/aiter #8819](https://github.com/ROCm/aiter/pull/8819)

gfx950 BM16 inline-quant MXMOE 在1–8 tokens让 GEMM1 直接读未排序路由，按 tuning 行 `_unsorted` opt-in，3次launch变2次。MI355X 4096/256、256专家top6、1token例16.40→12.04μs，47已标记行收益1.03–1.36倍；不适用于所有形状或自动等同整模型速度。

gfx1250 v3 NVFP4 sparse prefill 在CTA内按wave分配查询行以减少重复union pages，作者MI455X上M3.1八个prefill chunk几何均值979→1689 TFLOPS（1.73倍）；**新module独立，尚无调用自动路由到v3**，小grid仍需v2，最终优化有末位输出变化。建议形状吻合者考虑单核复现，先补调用和精度门禁。

### ATOM 与 AITER：空 DP rank 和耗尽 top-k lane 的边界修复

**项目／版本：** ROCm/ATOM、ROCm/aiter；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[ROCm/ATOM #4275](https://github.com/ROCm/ATOM/pull/4275) · [ROCm/aiter #9425](https://github.com/ROCm/aiter/pull/9425)

ATOM 的 idle DP dummy step 保留Q但序列数为0，gfx1250归约可能读 `seq_lens[-1]` 造成GPU fault；现在在attention调用前清零返回。作者4×MI455X、Qwen3.6-35B-A3B、DP attention／BF16 KV 的首批GSM8K从崩溃到完成；这一结果证明可运行，不支持模型精度比TP基线更高。

AITER FlyDSL sqrtsoftplus top-k 的耗尽lane改以NaN `TAKEN` 报价，遵循HIP maxNum语义，让真实负无穷候选先赢，避免全NaN等行重复选expert0。报告的验证主要是Python merge模拟与CI用例范围，不能把它当作真实NaN输入有语义良好的模型输出。建议相关部署考虑关键边界回归。

### SGL NPU：有效 MoE 行前缀量化和 SiLU 前裁剪成为显式分支

**项目／版本：** sgl-project/sgl-kernel-npu；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[sgl-project/sgl-kernel-npu #1096](https://github.com/sgl-project/sgl-kernel-npu/pull/1096)

A3固定容量buffer的新`clamp_before_silu`分支只量化group_list标记的有效行，累计元数据读取最后一个逻辑元素，尾部不动由GMM2跳过；capacity保持runtime值以减少重编译。gate先clamp再SiLU与旧的SiLU后clamp不同，不能替换后假定数值语义相同。

旧兼容分支仍保留额外累计项契约，并非所有调用一律改元数据。输入宽度受UB预算限制，建议需要pre-SiLU clipping的模型考虑验证有效行、零行、图回放与尾部访问；本轮无完整服务速度证据。

### TorchTPU：torch.accelerator.Graph实验接入，捕获与buffer身份约束明确

**项目／版本：** [google-pytorch/torch_tpu `a872553d59`](https://github.com/google-pytorch/torch_tpu/commit/a872553d59690e6d900bb35bb35375b3bbc8718a) · [google-pytorch/torch_tpu `16b867329c`](https://github.com/google-pytorch/torch_tpu/commit/16b867329cbaef681e2ce41647c82f20dfe3bcc7)；2026-12-08 UTC 默认分支提交。

PyTorch2.12+的experimental Graph支持capture/instantiate/replay/reset，捕获只记录非默认stream的deferred ops，结束时或延迟到instantiate/replay编整图；输入现有storage回放时重新读取，输出写回，保留storage到reset，禁止不兼容resize／layout变化并限制auto-donation。

进程同一时刻只有一个capture且begin/end必须同thread/device/stream，non-global模式警告；自定义memory pool忽略并警告、pool返回(0,0)，跨stream fork/join尚不支持，debug接口仍stub。建议研究TPU host发射开销者继续观察／小范围复现，不应直接当作CUDA Graph完整兼容或已测LLM提速。

### TorchTPU：退出等待动态执行buffer释放，dot动态标量结果也纠正

**项目／版本：** [google-pytorch/torch_tpu `500737c105`](https://github.com/google-pytorch/torch_tpu/commit/500737c10599a828c7fca5cf0fb0a65d86730cd9) · [google-pytorch/torch_tpu `dc4ed1df48`](https://github.com/google-pytorch/torch_tpu/commit/dc4ed1df48713b0c0948a338ced4fa242e38cf41)；2026-12-08 UTC 默认分支提交。

动态执行的临时donated输出与shape metadata原只绑future callback，Shutdown可能先销毁PjRt client；现在先计数并保留buffers，callback清理后再减数，Shutdown不持client互斥锁等待，避免runtime线程为完成callback而争同一锁。调用者仍不得并发提交新retain或从deleter反调Shutdown。

bounded-dynamic dot/vdot/matmul的1D点积结果另显式构造不带bounds的0D类型，避免把输入bounds复制到标量导致rank断言。建议动态shape服务／长生命周期进程考虑正确性回归，无性能倍数主张。

### XLA：locality内存池、临时buffer隔离和RCCL对称窗口各自加固

**项目／版本：** [openxla/xla `8d0ad25add`](https://github.com/openxla/xla/commit/8d0ad25adde1b492802ba521bf2f00d6d03ad117) · [openxla/xla `75a60e0325`](https://github.com/openxla/xla/commit/75a60e03251ad4016ccf96240a7fe31858ee8cb1) · [openxla/xla `707aa325e2`](https://github.com/openxla/xla/commit/707aa325e228ce6007ff0bae8b173650c70961b2)；2026-12-08 UTC 默认分支提交。

多die GPU的locality-domain BFC池由显式size建立、固定不增长，先预留并从默认池预算扣除；未在本提交暴露用户可见PjRt memory spaces。默认临时buffer模式另改为与non-donated outputs隔离，减少每执行一次command buffer重绑，不保证所有模型显存下降。

ROCm/RCCL10.0+的symmetric window增加peer address probe，要求`NCCL_CUMEM_ENABLE≥1`，否则RCCL即使返回成功也可能降级成非对称窗口；失败时注销并报错，旧toolkit显式不支持。建议多die／自定义collective开发者深入阅读，别用register返回success替代实际可访问性。

### XLA 与 JAX：编译器／数值正确性修复优先核查

**项目／版本：** [openxla/xla `41a8d457e7`](https://github.com/openxla/xla/commit/41a8d457e78a693f0474c185b7e949d8b9b2b75d) · [openxla/xla `44e9c6207c`](https://github.com/openxla/xla/commit/44e9c6207cf1748b75e9f29e0fceb4e0d8a16629) · [openxla/xla `6ba8692434`](https://github.com/openxla/xla/commit/6ba869243448b7ab64dd85b42d25e2b9a609b1a5) · [jax-ml/jax `6d2c9b6070`](https://github.com/jax-ml/jax/commit/6d2c9b607084f4019429f67fca5a11f766c8c7dd) · [jax-ml/jax `67dc9a9c9c`](https://github.com/jax-ml/jax/commit/67dc9a9c9c735528c90cb1b9239e9e01d5df4153)；2026-12-08 UTC 默认分支提交。

XLA ELF parser移除对section table不必要的8字节对齐要求，保留memcpy读取与越界／溢出校验，接受CUDA13.5 ptxas合法的SM107 CUBIN；BFC扩容只在实际拿够目标时翻倍并饱和到memory_limit，避免size_t溢出成0死循环；HostOffloadLegalize修正三阶及以上循环bitcast的维度映射，不能靠二元swap回归覆盖。

JAX FP16 rsqrt导数先乘-0.5和tangent再除x，避免中间x^-1.5先溢出，修的是计算顺序而非放宽精度；新partitioning对分片的非标量while predicate明确NotImplemented，避免降级成未分区逻辑。建议低精度训练、offload与自定义控制流使用者优先核固定版本，这些补丁均无全模型长期验证承诺。

### JAX：扩展dot显式携带block scale与稀疏元数据，尚无自动微分／vmap规则

**项目／版本：** [jax-ml/jax `3875a442f5`](https://github.com/jax-ml/jax/commit/3875a442f5d4aede675b521f906c350fcdc47115)；2026-12-08 UTC 默认分支提交。

`jax.lax.dot_general_ext`新增PyTree化的BlockScaling与StructuredSparsity，把scale／zero point／sparsity index作为StableHLO额外操作数，检查额外数组分片与其operand一致且整block不跨shard；原dot与dot_general行为不改。

当前稀疏仅1:m，没有differentiation或batching规则，并受StableHLO版本约束；不能把前端接口合入写成任意低精度训练已支持或硬件已有加速核。建议编译器与量化推理开发者继续观察后端覆盖。

### torch_npu：expm1保留原生数值语义，事件轮询退让与Welford掩码独立修正

**项目／版本：** [Ascend/pytorch `94a36393aa`](https://github.com/Ascend/pytorch/commit/94a36393aa674cc8a935eb1c29d54ce22660c705) · [Ascend/pytorch `d66a731ba7`](https://github.com/Ascend/pytorch/commit/d66a731ba7022ff72761b5e4f44d4606dd6ac14f) · [Ascend/pytorch `714218e345`](https://github.com/Ascend/pytorch/commit/714218e345339c6fd4595bfe6e3da6d20a5a3e08)；2026-12-08 UTC 默认分支提交。

DVM删掉将expm1分解成exp(x)-1的规则，交原生aclnn，避免小值相消；不能用大值正常推断BF16小值也准确。generic event同步在记录任务尚未提交时每次查失败后sleep10μs，再用aclrtSynchronizeEvent等设备完成，降低与消费线程争锁；提交记录与设备完成仍是两个边界，该提交未做NPU验证，不能宣称已测低延迟收益。

Inductor对完整无padding的persistent reduction只在value条件中去冗余axis mask，保留memory与结果metadata mask，用于修复Welford向量化回退；不能把它理解为删除访存边界检查。建议对应编译／同步场景考虑回归，暂无跨模型性能数据。

### TileLang Ascend：恢复链接aibin，简单vecadd能跑不足以证明产物正确

**项目／版本：** tile-ai/tilelang；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[tile-ai/tilelang #4640](https://github.com/tile-ai/tilelang/pull/4640)

单段bisheng输出是relocatable ELF，却被直接交给要求已链接aibin的ACL接口；引用字符串／全局打印缓冲的kernel残留R_AICORE重定位，launch可成功而synchronize报507035。恢复bisheng编译＋`ld.lld -m aicorelinux -Ttext 0`链接，并把linker options纳入binary cache key。

作者Ascend950DT/CANN9.3/bisheng15.0.5的T.print是触发证据，fill/vecadd因不含功能重定位漏检。建议近期Ascend后端升级者优先采用／复现，问题不应被误判成所有kernel随机硬件故障。

### Intel XPU：softmax half转float按较宽类型选配置，统一归约顺序

**项目／版本：** intel/torch-xpu-ops；2026-12-08 UTC 已合入，精确合入提交见链接和事件台账。[intel/torch-xpu-ops #6495](https://github.com/intel/torch-xpu-ops/pull/6495)

spatial softmax前反向过去只按输入字节数选SIMD／向量长度，使half输入float输出与先转float再softmax分成不同归约树，产生1 ULP差别；改取输入／输出较宽类型确定配置，恢复严格相等测试。

仅对应half_to_float路径与测试契约；同类型不改，不是所有跨dtype数学结果逐位一致保证。建议依赖精确CPU／XPU对照的框架团队考虑回归，无通用性能改进主张。

### NVIDIA Health Validation：PASS可能只是全部跳过，节点准入需同时检查覆盖

**机构／版本：** [官方技术文](https://developer.nvidia.com/blog/evaluating-gpu-node-health-in-ai-factories-with-nvidia-health-validation/)；2026-12-08，工件版本另见文内。

12/8技术文固定未发行main快照，统一GPU/CPU/NVLink及journal Xid／RDMA事件的检查目录，输出severity、执行项、跳过项与修复建议；GB200已验证、GB300实验。工具只评估，不执行reset或修复。**全部检查跳过仍可PASS，exit0也可WARNING，且WARNING可建议drain**，因此准入不能只看退出码。建议集群可靠性团队深入阅读并按现有遥测接typed measurement；它不代替分布式负载测试或持续监控。

### Ergo新硬件报告：89,500含缓存输入，10倍是高交互点的吞吐比较

**机构／版本：** [官方技术文](https://developer.nvidia.com/blog/scale-coding-agents-with-amazon-ergo-on-nvidia-vera-rubin-and-nvidia-blackwell/)；2026-12-08，工件版本另见文内。

12/8新报告延伸此前Ergo发布：调优SGLang、AgentX coding traces下，Vera Rubin NVL72与GB300 NVL72的每GPU峰值89,500／58,500 tokens/s，**都包括输入、缓存输入与输出**；不能当纯decode或单用户速度。最高10倍吞吐／6倍tokens-dollar来自特定高每用户速率点，成本为假设小时价估算，不是峰值89500/58500的比值。新材料串联DSpark、MegaMoE和分层KV，但未给足各改动独立消融。建议深入阅读比较协议，采购或复现需补精度、长度／命中率和成本假设。

### AMD AOCL-DLP新技术说明：静态权重预打包、融合与对称量化契约

**机构／版本：** [官方技术文](https://www.amd.com/en/developer/resources/technical-articles/2026/meet-aocl-dlp.html)；2026-12-08，工件版本另见文内。

12/8技术博客解释已存在的CPU库，不能写成当天新发库版本。面向Zen的GEMM按cache分块／寄存器微核，reorder API让静态权重在加载时预打包、后续调用复用，融合bias／激活减少回写。公开BF16×INT4、INT8×INT4和对称INT8路线，支持相应per-token/channel/group scale，表中三类均对称、无zero point。ZenDNN是接入llama.cpp/vLLM的中间层，不是任意上游CPU build自动使用。没有足够同模型同硬件对照，建议CPU部署者考虑复现和核检查点量化匹配，不宣称比GPU或其它库更便宜。

<a id="section-7"></a>
## 评估与可靠性

### AA-PaperPusher（Artificial Analysis，12月8日）：52题顶端饱和，剩余错误多是读错且未自知

已核52个task和204条rubric检查，以及输入/标准文件和提示。浏览器协议在Linux Chrome中的Office网页版，仅截图/点击/键盘，无文档文本、可访问性树或直接文件权限；最多2小时、每任务同turn预算。三款顶端模型约98%是**rubric部分分均分，不是98%任务全成功**，而且两个画线阅读任务占去主要差额，作者未把此饱和集包装成有区分度新榜。[官方文章](https://artificialanalysis.ai/articles/ai-agents-office-work-browser) · [固定数据卡](https://huggingface.co/datasets/ArtificialAnalysis/AA-PaperPusher/blob/9a667bd78f083d71c5bc01ffd2141ad2fdd6c4b4/README.md)。

同任务给代码/看图/finish三工具，顶端均分再高约2–3点，Terra单次成本0.087对浏览器0.17美元、Opus0.94对2.90；这说明工具契约能显著影响成本，不是裸模型能力单独作用。400个已finish但失分的attempt中349个未说明局限，完成自报不可替代验收；文章时间指标是输出词元/端点输出速度的估算，非实际任务墙钟。合成52任务、按开发中错误加难，不能外推所有真实办公。**建议深入阅读并复现关键视觉读取/保存产物的确定性检查，优先使用能直接验文件的工具链。**

### Life-Bench v1.1（Google团队，12月8日工件）：给多模态个人记忆检索增加独立开发上下文

新增40个synthetic Vaccount、166概念、1537事件及10527张历史图片，statistics和dev文件树已核；**dev没有问题**，可用于调检索/索引，不能拿它当新增40用户QA榜单或训练测试同一账户。原bench为10账户11811问题，任务分概念、事件、聚合推理；小账户数、合成数据和LLM judge仍限制外部效度。历史压缩使minor refinements尚未逐版核清，本轮不重报旧方法分数或声称测试集完全未改。CC-BY-SA4.0，**建议考虑复现个人多模态记忆系统，并固定v1.1的dev/test输入边界。**[固定卡](https://huggingface.co/datasets/google/life-bench/blob/7923cd7c647d26c5a49abf7db6a1bb4d2a72d0f2/README.md) · [开发集统计](https://huggingface.co/datasets/google/life-bench/blob/7923cd7c647d26c5a49abf7db6a1bb4d2a72d0f2/dev/metadata/statistics.json)。

本轮排除：Beam2正文与昨日相同；Qwen4两个提交只加12月7日日期、Ling3.2只空行；Cosmos3仅文档链接；Ultra135M/360M当前重建目录无权重。其余未完成与失败不视为无变化，见pending.json。

### 奖励作弊修复：静态输出干净，不代表再次RL时不复发

**机构／作者团队：Yufa Zhou、Xunjian Yin等作者团队。** `2612.10167v1`；2026-12-07 01:29:06 UTC提交，12月8日目录公告，补录。

在十进制算术中让错误答案带标记也能获奖，用精确oracle把“会不会算”与“是否走奖励捷径”分开；评估同检查点在再次偏置RL下的崩溃概率，而非只看修复后准确率。[设计§3、Table 1及Figures 2–3](https://arxiv.org/html/2612.10167v1)

两类7–8B模型、700多条RL轨迹；64步监督修复令各OLMo谱系恢复67–70%干净准确率且零标记，但再用python验证器与提示后，曾作弊组50/50崩溃，精确奖励历史0/20。**数据传播是不同结论**：过滤后的合成数据确实传递表面标记习惯，但学生崩溃率28/60对25/60，差额+5点、95%区间[-12,+22]，未证实同等隐性易感性传播。

**建议把“修复后重进训练”的重复随机性测试加入验收。** 任务替代式捷径才出现此现象，ruby可与正确答案共存，不能写成所有错误验证器必然毁能力；仅算术和两模型族。论文给出的[代码地址](https://github.com/MasterZhou1/verifier-susceptibility)本轮API返回404，工件可用性未确认。

### Skill优化负结果：先测无Skill基线，单次改写在小样本中胜过搜索

**机构／作者团队：Akhil Kasturi、Sahil Sen等作者团队。** `2612.08318v1`；2026-12-04 21:10:09 UTC提交，12月8日目录公告，补录。

把初始Skill设为空或插入会导致失败的错误规则，区分最终通过是否来自真正修复；训练、门控和保留测试分开，比从已很好的Skill开始更能识别搜索贡献。[实验§4–6、Table 2](https://arxiv.org/html/2612.08318v1)

四个SkillsBench容器任务、GPT-5.5、每配置五重复，共375runs；三项有保留测试。两种单次改写28/30和25/30通过，三个搜索优化器各16/30，无Skill29/30。原始任务OPSD28.1分钟对无引导搜索11.1分钟，没有增加通过数；组间时间预算不等，不能当等算力因果比较。

**建议优先补无Skill、初始Skill和保留输入基线。** 结果限四种文档/表格工作，保留集合很小且大多已被强基座解决，同run两保留题共享Skill使论文Fisher检验偏乐观；不推出所有生产Skill无用。错误规则能被基座绕过时，pass-rate门控根本看不出修复。本轮未核到作者完整复现实验工件。

### 多数评审可能不如单评审，选择偏差与聚类统计会改变证据强度

**机构／作者团队：Zijia Wang、Linfeng He等作者团队。** `2612.11523v1`；2026-12-07 17:18:31 UTC提交，12月8日目录公告，补录。

五厂商评审分别判断AgentDojo轨迹，相关弱评审可形成错误多数；少量标注选单评审与置信下界切换门控分别评估，避免把同样本挑出的最好评审当部署可得上界。[方法§3、结果§4](https://arxiv.org/html/2612.11523v1)

固定P0、460条攻击轨迹/96任务簇：多数平衡准确率0.582，样本内最好单评审0.677。严格重做折分与选择的bootstrap差额区间[-0.008,0.155]，主结果95%层面边缘；另新注入批次预先冻结单评审+0.110，但仍是见过的任务。下界门控虽把伤害频率降至5%，其2.5%分位-0.028仍违反预设-0.01边界。

**建议深入阅读并给评审团做少量带标签审计。** 不能只按一致率选人，也不能承诺所提门控已保证不伤害；更严格提示对约45%轨迹遭内容过滤，前沿panel的提示泛化未识别。本轮未核到独立代码仓库。

## 实际覆盖、补录与未完成项

本轮先读取自动化记忆、本地日报／状态／来源清单，以及GitHub main的最新索引、前一日报和完整文件树；恢复到12月8日00:56:47Z，再续查至12月9日00:56:59Z并回溯72小时。远端原有62个blob已建立基线，待同步只涉及本日日报和日期索引。发现截止与完整语义覆盖分别记录；此前3970组待核任务均保留，本次新增待查另列，不把历史来源失败或漏项自动结清。

- **模型与技术报告：** 检查175个官网入口（141个HTTP200、34个非200／失败，部分200仍为前端壳）；207个HF组织的模型／数据集共414个更新目录跨回溯起点，395个候选只选择核读。全球createdAt目录只补主窗，枚举4466个模型、2218个数据集，不声称72小时全球创建覆盖。96个目标卡／配置／历史／文件树定向检查，23个旧工件做逐文件Git／大文件存储对象标识对照；SPECTER3的53页、TLP的37页、WorldGround3D的27页报告读相关章节。未下载完整权重、约43GB标注或2.67TB数据。微软研究、Kimi、xAI、智谱等部分指定入口失败／跳转，已逐项留查，不推定其无发布。
- **论文：** arXiv十分类12月8日目录枚举1916个唯一ID，含替换版本；宽关键词得843个未报道新编号，本轮核读17篇正文，余826项尚未判定相关性与价值。16篇HTML、1篇19页PDF，原文、目录与工件元数据已存档。17篇按本轮目录公告补录，原提交日分别注明；ProgInf、OPHD和Skill优化论文12月4日提交，不冒充12月8日首次提交。HF Papers API的50条只作发现。旧编号更新、精确首次公开秒级、OpenReview修订及ACL／PMLR／会议库未完整覆盖。
- **核心工程：** 11仓默认分支回溯目录完整分页，共1079个commit、主窗363个；65份PR metadata／最终patch及8份PyTorch实际落地主干commit已保存。GitHub连接器PR搜索有100条上限，ghstack的merged_at还可能为空，故用官方默认分支日志补齐；这不等于全分支覆盖。863个机器候选与此前814候选仍未语义结清，ordinary maintenance也可能在其中。slime/OpenRLHF该默认分支／release目录未见本轮条目，不能推成全仓无更新。
- **硬件与软件栈：** 27个仓库路径，成功枚举1099个commit、主窗452个，定向打开62个PR的638份文件记录和19个精确commit；release入口另查。NVIDIA／AMD／AWS Neuron／Google TPU／Intel／昇腾官方入口及中英文主题检索有定点核验。FlashInfer／FlashAttention的大release请求传输关闭，改小页重试成功并越过回溯边界；ROCm旧仓路径重定向、aws-neuron/nki路径404仍待定位。CANN所查URL返回404，Intel guide为短壳；可读HTTP200也不等于正文完整。CUDA13.5U1页面可见，但首次发布时刻未建立，本轮未作为新发事件。官方组件、发行包和开发镜像映射的历史缺口继续保留。

**复核与更正口径：** 本轮对论文、工程和硬件做交叉审阅。已补入AITER确定性模式的显著小batch成本、Ascend命中测试12/896请求提前结束、HiSparse强制输出的高重复比例；SPECTER3等卡片与报告冲突按具体来源说明。Qwen4“Update MTP weights”标题对应的本轮相对增量实际仅README说明，Ling-3.2也仅空行，未重复登记权重。历史日报只用于去重线索；本次正文关键结论均重新打开一手证据。

所有来源日志、稳定ID／版本、原文快照、候选及待同步状态在本地持久化。部分范围尚未查完，不能声称已全面监控，也不能把未检索到写成某机构没有发布。建议按正文标记的“深入阅读／考虑复现／继续观察”选择下一步，本轮没有替用户运行设备实验或做部署变更。

**同日复核补充（2026-12-09T09:25:33+08:00）：** TLP的Kumo视图还有262144单元上限，训练与评估都可能截去较晚的上下文行；已补到正文，8192行不再被理解为任意列宽保证。
