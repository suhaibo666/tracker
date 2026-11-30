# LLM 技术动态日报 · 2026-11-30

> 时区 **Asia/Shanghai（UTC+8）**。增量扫描窗口 **(2026-11-29 13:09:29, 2026-11-30 10:12:12]**；回溯72小时至 **2026-11-26 13:09:29**，并继承此前未完成区间。实际生成 **2026-11-30T10:35:42+08:00**。已先读取本地52篇历史日报、持久化运行状态和GitHub最新归档；按论文版本、模型快照、release及PR／commit稳定标识去重。扫描截止是发现窗口的续扫位置，不是全来源语义完成水位；访问时间和失败另记来源账本。论文源日期沿arXiv原始UTC记录，扫描与生成时间统一按上海时区；其他来源保留明确标注的原始时区。

LLM为大语言模型；MoE为混合专家，KV为键值缓存，SFT为监督微调，RL为强化学习，RLVR为可验证奖励强化学习，GRPO为组相对策略优化，OPD为在策略蒸馏，LoRA为低秩适配，MTP为多词元预测，GDN为门控DeltaNet，KDA为逐通道门控Delta注意力，MLA为多头潜在注意力，SWA为滑动窗口注意力。TP／PP／DP／CP／EP分别为张量／流水线／数据／上下文／专家并行，FSDP为全分片数据并行，USP为统一序列并行，P/D为预填充与解码拆分。TTFT为首词元时延，TPOT为每输出词元时间，ITL为词元间时延，GEMM为通用矩阵乘法，SDPA为缩放点积注意力，CE为交叉熵；JIT／AOT为即时／提前编译，CI为持续集成，PDL为程序依赖启动，CTA为线程块，TMEM为Tensor Memory，LDS为本地共享存储，PSS为按共享页比例分摊的实际驻留内存。BF／FP后数字为浮点位宽，A4W4等为激活／权重位宽。下列性能、质量和正确性证据均来自作者或项目方；本轮未运行训练、设备压测或付费API实测。

## 本次重要变化

- **投机草稿训练有新的存储／吞吐权衡。** SpecZip以16倍隐藏状态缓存压缩保留DFlash接受长度，完整训练计捕获只有1.39倍收益，EAGLE-3又有不同量化器排序，适合先读成本与架构消融。[SpecZip](https://arxiv.org/html/2611.35534v1)
- **后训练降成本要先拆开机制与账单。** CARE-OPD把长程交互移到回放历史，质量修复与解耦省时各有对照；DART挖回更多失败题，却增加每尝试题计算。两者均值得深入阅读，完整代码交付和等总成本比较仍有缺口。[CARE-OPD](https://arxiv.org/html/2611.34756v1) · [DART](https://arxiv.org/html/2611.34928v1)
- **新模型更值得读失败边界和交付协议。** Metis1.7开放双遍动态专家与主机三值记忆，却明确1M配置当前只约4K有效；Qwen-Audio-Jev交付固定位置概率读出和Tiny流式接口，但160ms是音频步长、不是实测端到端时延，权重非商业许可。[Metis固定卡](https://huggingface.co/Lernex/Metis-1.7-Logos-Research-Preview/blob/f5bd7c43e4baddccdbd4df477e5ea3799595ff3b/README.md) · [Qwen-Audio-Jev](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/00bf65239262dbb40ac5ebaae8d058348938784a)
- **可定位的服务收益已经出现，但硬件条件很窄。** SGLang的SM120窄矩阵分派有RTX PRO6000下Qwen3.5-9B输出吞吐证据；vLLM Mamba2元数据融合的大幅收益主要出现在WSL2。TensorRT-LLM KDA重放的一个长窗整机对照仅+0.12%，不能照核时间外推。[SGLang #51610](https://github.com/sgl-project/sglang/pull/51610) · [KDA重放](https://github.com/NVIDIA/TensorRT-LLM/pull/19848)
- **缓存与低精度正确性应优先于新功能标签。** FA4修静默梯度与稀疏索引错误；Ascend补零草稿状态、DSpark外部KV延后发布和SWA页完成前保留，草稿权重HCCL热更则明确失败不回滚。[FA4 #3110](https://github.com/Dao-AILab/flash-attention/pull/3110) · [零草稿GDN](https://github.com/vllm-project/vllm-ascend/pull/18612) · [草稿HCCL更新](https://github.com/vllm-project/vllm-ascend/pull/20205)
- **负结果能直接改变优化优先级。** AITER融合top16在大量并列分数下出现465～1321µs长尾；Ostinato总请求较快也未消除GLM短工具轮退化。掩码扩散解码重实现则显示EOS过滤和左到右基线足以改变结论。[AITER #8575](https://github.com/ROCm/aiter/pull/8575) · [Ostinato v2](https://arxiv.org/html/2611.11533v2) · [扩散解码负结果](https://arxiv.org/pdf/2611.33823v1)

[模型与技术报告](#topic-1) · [预训练与架构](#topic-2) · [后训练](#topic-3) · [推理与部署](#topic-4) · [开源工程](#topic-5) · [硬件软件协同](#topic-6) · [评估与可靠性](#topic-7) · [覆盖与续查](#coverage)

<a id="topic-1"></a>
## 模型与技术报告

### Metis-1.7 Logos Research Preview：两遍动态专家、Mamba-3与主机记忆一起开放，长上下文失败比榜单更值得读

**机构／日期／版本：Lernex；Base与Preview于11月29日05:03 UTC公开，主窗前约6分钟，按补录；本轮新增视觉接入、FP8／NVFP4工件和运行时对照。Preview固定`f5bd7c43e4ba`，Base `adac6dd8b3ef`；Apache-2.0。建议架构、长窗训练与端侧推理团队深入阅读，考虑定向复现失败边界。** 11.85B语言模型由24层组成：18层Mamba-3状态空间混合器，3层层级压缩注意力（HCA）、3层压缩滑窗注意力（CSA），相同专家栈运行两遍；第一遍每词元选320路由专家中的8个，第二遍最多16槽、允许空槽跳过计算。专家在512维潜空间计算，再加全宽共享专家。独立的约50B**三值记忆项**不是50B全精度网络参数：16张二／三元语法哈希表打包为11.56GB，按需从主机RAM或SSD取约2KB／词元，注入两层；GPU节省不等于总内存需求消失。[固定卡](https://huggingface.co/Lernex/Metis-1.7-Logos-Research-Preview/blob/f5bd7c43e4baddccdbd4df477e5ea3799595ff3b/README.md) · [固定配置](https://huggingface.co/Lernex/Metis-1.7-Logos-Research-Preview/blob/f5bd7c43e4baddccdbd4df477e5ea3799595ff3b/config.json)

**主要价值是公开了“能放进1M缓存”与“能用1M上下文”的断裂。** Base卡披露1.53T预训练词元＋25B扩窗；配置1,048,576位置、缓存约1KB／词元，但作者报告约4,096后失去连贯性，Base在32,768距离的值检索为0／384。作者把原因归于预训练CSA只能看128×4=512历史词元、扩窗索引模仿短视教师且按128词元共享选择、压缩key块编号与query词元编号的位置尺度不一致；这些是作者的训练归因，本轮未重训验证。当前config的选择stride为16，不能把历史训练时的128写成当前推理参数。短于／达到3,800词元的推理分组表现有明显差距，但两组题目难度不同，不能据此算长窗bug的纯因果损失；“三项已修”指**下一模型**，本checkpoint仍有此限制。同harness的37项文本均分37.20对上一代56.54，也表明新结构尚未换来通用质量优势。[Base固定卡与失败实验](https://huggingface.co/Lernex/Metis-1.7-Logos-Base/blob/adac6dd8b3efbd69e177bd8dd9586caa26bf5061/README.md) · [Preview的Long context／Limitations](https://huggingface.co/Lernex/Metis-1.7-Logos-Research-Preview/blob/f5bd7c43e4baddccdbd4df477e5ea3799595ff3b/README.md#long-context)

本轮补齐0.42B视觉编码器的Transformers／Dromos／插件服务接入及两种量化发布：BF16／FP8／NVFP4下载约36.2／25.3／20.2GB，均含同一11.56GB主机记忆，Base的记忆内容与Preview不同，不能交换。单16GB RTX5070Ti、输入128／输出256、贪心、关闭thinking、context8192、关闭前缀缓存、暖机后三轮中位数，作者测NVFP4 Dromos0.3.0单并发233词元／秒，对vLLM0.31.0＋vllm-metis0.3.0的43；32并发聚合1,297对690，包含装不下时的排队。SGLang为0.5.22＋sglang-metis0.3.1并有专门显存／CUDA Graph参数。这个5.4倍是**指定模型、插件和低并发负载**的结果，不能推广为框架普遍倍数；尚无本轮独立设备验收或完整训练预算／数据交付。机制源码可从`modeling_metis17.py::Metis17LatentMoE.route/forward`核第二遍空槽，在`Metis17ForCausalLM.forward`核两遍各自状态与视觉嵌入。优先复核4K边界、主机记忆消融和真实长输出，而非按1M配置直接采用。[固定实现](https://huggingface.co/Lernex/Metis-1.7-Logos-Research-Preview/blob/f5bd7c43e4baddccdbd4df477e5ea3799595ff3b/modeling_metis17.py) · [FP8](https://huggingface.co/Lernex/Metis-1.7-Logos-Research-Preview-FP8/blob/0a84022e68a910b682a67abc4633c9b4ee162e58/README.md) · [NVFP4](https://huggingface.co/Lernex/Metis-1.7-Logos-Research-Preview-NVFP4/blob/ce7288677aa77d8fa0056cfb6c70ecef40e1323e/README.md)

### Qwen-Audio-Jev：十月论文这次交付Base／Tiny权重与流式接口，160ms是音频步长

**机构／日期／版本：QwenAudio／通义音频项目；权重11月29日UTC公开（上海时间当晚）；代码首提交11月30日01:59:48上海时间（UTC11月29日17:59:48），代码固定`00bf65239262`，Base `723b2c4dccc1`、Tiny `b7d3faeb6056`。代码MIT，两个权重均CC BY-NC-SA4.0。建议音频理解、语音Agent和批量数据筛查团队深入阅读，考虑接口与校准复现。** 本次增量是可下载模型和运行接口；2610.21614v2仍为10月22日论文，不能当11月新论文。针对“答案空间已知、自由文本解码和解析成本多余”的场景，模型把音频、问题、显式候选一起输入，在`<decide>`位置直接输出Choice候选概率、Noul命题概率或Score等级概率／期望。Base为约636M音频编码器＋Qwen3.5-35B-A3B混合专家骨干，Tiny约160M＋0.8B稠密骨干；删除自回归文本输出头。发布加载路径限定一进程单CUDA GPU，BF16权重约64.9GiB／1.73GiB，另需音频特征与激活显存。Choice最多64候选、Score最多10档；不是同时回答无限多个问题。[固定仓库与模型族](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/00bf65239262dbb40ac5ebaae8d058348938784a) · [固定Base卡](https://huggingface.co/goodwin71/Qwen-Audio-Jev-Base/blob/723b2c4dccc198b44f61d29b2496df997a4d3bca/README.md) · [Tiny卡](https://huggingface.co/goodwin71/Qwen-Audio-Jev-Tiny/blob/b7d3faeb6056a0217492cd6a82b90c9475fc52bb/README.md)

新发布基准汇总给Base／Tiny的MMAU **Full**准确率79.23／71.79、MMSU82.38／66.58、VoxCeleb1-O等错误率5.66／6.85，NISQA overall归一化MAE0.1110／0.1090；不能拿MMAU Full与旧论文mini、或把0–1的误差当1–5 MOS误差直接比较。仓库明确聚合评测来自固定demo源码`f4fc16d`，演示音频用了数个历史checkpoint，**精确权重版本与完整评测配方仍待发布**；本轮未独立复现，亦未找到可用于声称吞吐倍数的统一硬件测量。十月v2论文基于Qwen-Audio-3.1-ASR-Flash-Next，数值及模型描述与本次Qwen3.5发布族不同，二者分别保留，不能把旧论文训练／消融直接移植为新权重证据。[固定基准及口径](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/00bf65239262dbb40ac5ebaae8d058348938784a/docs/benchmarks.md) · [十月v2论文](https://arxiv.org/html/2610.21614v2)

Tiny新增因果流式接口，每16kHz单声道2,560采样即160ms音频产生一个查询点；AISHELL-4 VAD作者报准确率92.03%、F1为95.67%，滚动信噪比10档的MAE为0.6348**等级**。但常驻会话当前会重算因果解码前缀，**不使用KV缓存，也不承诺实时墙钟时延**；文件路径一次评估全部因果位置，不模拟真实到达。BF16的文件／常驻路径概率还可不同，阈值应在目标路径上校准。固定实现`hf/modeling_jev.py::JevForAudioDecision.forward`验证`use_cache=False`与决策位置读出，`hf/streaming_jev.py::JevStreamingSession`对应逐块会话。价值是把语音筛查从生成文本改为类型化概率；采用先复核长音频成本、阈值漂移、流尾padding与非商业权重许可。[固定流式边界](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/00bf65239262dbb40ac5ebaae8d058348938784a/docs/streaming.md) · [固定实现](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/00bf65239262dbb40ac5ebaae8d058348938784a/src/qwen_audio_jev/hf/modeling_jev.py)

### OCRia-nano-1：把文档大模型蒸馏成8.1M CPU流水线，主要增益来自表格／版面联合恢复（重要补录）

**机构／日期／版本：LlamaIndex；官方发布11月23日，固定卡／许可`e11dd1bc9fd3`（11月27日修订），本期补录。建议预训练数据清洗和检索增强生成（RAG）团队深入阅读，考虑按文档难度分流复现。** 它不是8.1M通用视觉语言模型，而是七个小模型：行检测、文字系统路由、四种文字识别器以及4.3M的LayoutNet。LiteParse先读可用PDF文字／几何信息，只对缺失或乱码区域做光学字符识别（OCR），再将原生文字与视觉特征合并用于表格及版面恢复，输出Markdown／JSON和位置框。标签由OCRia-1及其他来源协助生成，报告表2披露各数据通道及过滤规模；未交付完整训练数据／从头训练脚本。[固定卡](https://huggingface.co/llamaindex/OCRia-nano-1/blob/e11dd1bc9fd346baaa8aa619f735341673ff6578/README.md) · [原始发布](https://www.llamaindex.ai/blog/introducing-ocria-nano-1) · [报告§2–3／表2](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)

报告§4／表5在16vCPU云容器、跨五host、ParseBench-1五类各60页共300随机页测得27.8±4.4页／秒，对默认Tesseract14.2±1.6；单核平均426ms、P90为862ms。CPU型号未明确到可直接复购配置；PP-OCR对照走HTTP接口，存在少量每页请求成本。ParseBench-2准确率59.2对Tesseract48.7、Indra55.1、Marker52.5；PP-OCRv6 small＋相同LayoutNet为59.9，速度5.7±0.4页／秒，说明这是质量／成本选择，非全面质量领先。组件消融更有说服力：PDF文字独用46.3，加LayoutNet53.7，加OCR但不加LayoutNet51.2，两者合用59.2；LayoutNet同时增加约100ms／页。这支持先修复结构恢复，再盲目放大OCR识别器。[报告表3–6／图4](https://www.llamaindex.ai/ocria/ocria-nano-1-report.pdf)

复杂表格、手写、严重退化扫描与数学内容仍应交给更大模型；Nano无图表转表格模型，图表保留图像。权重和同仓受许可代码使用修改版Open RAIL-M：研究／评测可用，商业免费门槛为收入及累计融资各低于200万美元，竞争性OCR／文档解析产品不因规模小自动获准；LiteParse另为Apache-2.0。不能把“open weights”写成整个交付可按Apache自由商用。实际价值是大规模语料和Agent临时文档的CPU首遍处理，先测自己的表格复杂度、文字系统和错误升级路由，本轮未运行设备实测。[固定实际许可](https://huggingface.co/llamaindex/OCRia-nano-1/blob/e11dd1bc9fd346baaa8aa619f735341673ff6578/LICENSE)

### Ming-Image-0.2-Design：多模态设计权重补录，6B仅指DiT而非整条生成链

**机构／日期／版本：蚂蚁inclusionAI；11月25日上传权重，11月26日补卡，固定`3538f4c311cf`；MIT。本期补录，11月29日二手报道不是首发。建议多模态生成团队定向阅读，继续观察完整技术报告。** 新版给出复杂构图、光照与文字渲染的设计生成工件和推理入口，卡推荐2048²、12步、classifier-free guidance（无分类器引导）系数1.0、BF16、单80GiB CUDA GPU。表格“6B”列明确是扩散Transformer（DiT）参数，config还包含`bailing_moe_v2`多模态语言侧结构，不能据此估成整链12GB权重或普通6B LLM。官方推荐自然语言或Figma式结构化prompt，可再用Ling／Qwen做提示改写。[固定卡与运行条件](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design/blob/3538f4c311cf8f5256d631ddb7f47793f741aa2e/README.md) · [固定配置](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design/blob/3538f4c311cf8f5256d631ddb7f47793f741aa2e/config.json)

卡引用AA-Image-T2I v2.1在11月25日的开放权重排名，但没有足够成对质量、训练数据、预算、消融或端到端时延，故本期不据排名推导架构增益。分层拆图需区分同族另一个`0.1-Design-Layer`模型，卡的“细化到角色部件”描述不足以证明0.2本体已交付独立通用分层接口；网页生成还需语言模型与技能协作。可在固定步数和提示改写条件下复验文字保真、版式和实际显存，暂不把家族宣传合并为单checkpoint能力。

### Sage-SciPerception：补齐Apache许可证与TrainKit／EvalKit，但公开训练样例仅两条NEU06（对11月29日日报的增量更正）

**机构／日期／版本：上海人工智能实验室／InternLM；投影器仓11月29日13:07 UTC修订`f37ae2ae9846`；公共代码固定`4be2e49fa832`；训练样例dataset `7a9bc8039db1`。建议科学多模态团队深入阅读并考虑接口复现。** 昨日日报确认九任务投影器、但许可证和完整训练链路有缺口；本轮新增证据把两部分拆开：投影器仓现在附真实Apache-2.0许可证，公共代码亦声明Apache-2.0，上游科学编码器、数据及语言模型仍依各自许可。公共TrainKit通过固定XTuner `79b9615c53e1`冻结编码器和语言模型、只训练projector，提供prompt／监督mask、打包后payload注入、可直接交回推理及EvalKit的导出；`recipes/projector_sft.py`覆盖九种已发布atom投影器配置以及可选side／readout等组件。EvalKit登记九任务的预测评分入口，评分指标和原任务成绩不因此变成新统一模型成绩。[新许可证固定卡](https://huggingface.co/internlm/Sage-SciPerception/blob/f37ae2ae98467b3b6d377e1fe2c8926e34f18b5b/README.md) · [实际LICENSE](https://huggingface.co/internlm/Sage-SciPerception/blob/f37ae2ae98467b3b6d377e1fe2c8926e34f18b5b/LICENSE) · [固定TrainKit](https://github.com/InternLM/Sage-SciPerception/blob/4be2e49fa8328b06d38ee3293bfeaa446ffe25a3/trainkit/README.md) · [固定EvalKit](https://github.com/InternLM/Sage-SciPerception/blob/4be2e49fa8328b06d38ee3293bfeaa446ffe25a3/evalkit/README.md)

**补全仍有明确边界。** `internlm/Sage-SciPerception-Training`实际是**dataset**，11月29日02:43 UTC首次公开NEU06两条训练示例（本期补录），13:30 UTC只修混合上游许可声明；不能因名称含Training就当训练权重或全量数据。其准备好的manifest／行与冻结特征用于CPU preflight，官方称完整配方在两台八GPU节点运行过，但公开两条样例只验CPU preflight，未提供可复算全部九任务原成绩的完整训练材料。信号处理、特征编码与训练数据准备明确不在仓；此前三类任务适配编码器的交付缺口也不能仅凭新通用recipe关闭。采用时固定数据schema、prompt与XTuner版本，先验证从自备特征→训练→导出→评分的契约，别把“九类可配置”写成“九类端到端复现已全部开放”。本轮未训练或上设备。[固定样例目录／版本](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/tree/7a9bc8039db1277e3488700bff4332df1d1e93af) · [固定通用recipe](https://github.com/InternLM/Sage-SciPerception/blob/4be2e49fa8328b06d38ee3293bfeaa446ffe25a3/trainkit/recipes/projector_sft.py)

### GigaChat4-37B GGUF：已核实聊天模板修订，缺省system和纯推理历史的行为会变化

**机构／日期／版本：Sber／ai-sage；11月29日22:34 UTC，`4462231cfaa1`，相对11月26日`67a25353c47f`；37B仍为个人非商业许可。建议已有GGUF部署的团队优先检查模板兼容，性能团队继续固定旧基线。** 两个固定版本README逐字相同，不能把卡上旧MTP性能表写成今天新测试。本轮直接以HTTP Range读取37B Q4_K_M前8MiB并解析完整GGUF v3头，文件声明1,036个tensor、67个元数据键；完整解析67个键后，所见**header元数据差异仅`tokenizer.chat_template`**：没有system消息时，旧模板补空system，新模板补默认俄语身份／知识截止说明；显式提供空system仍保留为空。另外，旧模板拒绝只有reasoning的assistant历史轮，新版移除此拒绝，但完全空assistant仍拒绝。这会改变提示词词元及接受的对话历史，具有载入／正确性意义；仅凭头部检查不能断言所有数值权重未变。[新固定工件目录](https://huggingface.co/ai-sage/GigaChat4-37B-A4B-GGUF/tree/4462231cfaa1a7a6c1d7794e08def8c28e6eb192) · [旧固定工件目录](https://huggingface.co/ai-sage/GigaChat4-37B-A4B-GGUF/tree/67a25353c47fd2900865916af388a0cc6ff94699)

同轮708B各格式首分片的LFS对象也变更，README未变，本轮尚未做其完整元数据／tensor差分，保留待查，不推断与37B是相同修复。运行依赖也应保持状态意识：截止回读llama.cpp #32767仍是**Draft、未合入**，卡要求检出该分支固定提交`0541e50e2f`；评论中的当前master移植与recurrent replay问题属于提交者／用户回执，不能当稳定上游支持。实际重点是重验“无system／显式空system／纯推理历史／工具往返”的模板输入契约，并冻结量化文件版本后再比较性能。[开放Draft PR](https://github.com/ggml-org/llama.cpp/pull/32767) · [37B实际许可](https://huggingface.co/ai-sage/GigaChat4-37B-A4B-GGUF/blob/4462231cfaa1a7a6c1d7794e08def8c28e6eb192/LICENSE.txt)

<a id="topic-2"></a>
## 预训练与架构

<!-- item:2611.35466|预训练与架构 -->
### Translated Summary Conditioning：只翻译摘要并前置原文，等训练词元下改善非英语能力，但合成预处理不免费（补录）

**机构／日期／版本：伦敦大学学院、国立信息学研究所LLMC、大阪大学、京都大学；2026-11-26，2611.35466v1；代码／语料／模型承诺接收后开放，本轮未确认已发布。建议多语预训练团队深入阅读，考虑小规模数据构造对照。** 该方法先用Gemma3-12B给100B词元FineWeb-Edu英语文档写一句摘要，再用NLLB-200-1.3B译成目标语言，将译文**前置到对应英语原文**，与相同的目标语言FineWeb2原生文档混训。新增语料体积按分词器与语言为4.2%–22.4%，不等于训练步数增加：五种语言各做1.3B从零预训练、相同140,000步／约587B训练词元、2,048长度和约4M词元全局batch，单模型约3,200 H200 GPU小时。合成摘要另花5,069 H200 GPU小时，翻译每语言约960小时，不能只报训练步预算就称整体算力等价。[原文§3／表1及附录B–C](https://arxiv.org/html/2611.35466v1)

140K步时5-shot评测、三次**评测**种子，日语三任务平均50.94→59.46（+8.52点），五语言平均增益2.51点；不是三个训练种子的稳定性证据，法语语法、XNLI及孟加拉语CSQA仍退步。把完全相同译文拆成独立文档的No-Prepend对照说明：配对对Hindi／Bengali重要，对日语部分任务更好，对French理解不胜拆开、Swahili大致相当；不是一律前置都优于增加目标语料。英语摘要消融仅单语，未做“英语摘要＋原生非英语”控制。概念patching支持词级跨语对齐解释，不能直接证明一般跨语推理提升。研究范围仅1.3B／五语言，完整工件尚待交付；实践价值在用较少翻译文本建立文档级对齐，复现须同时控制训练token、原生语料比例、分词器、合成预算与摘要错译。[结果表2、消融§5及限制](https://arxiv.org/html/2611.35466v1)

<!-- item:2611.35333|预训练与架构 -->
### What Survives the Reset：归纳电路可迁移并手工初始化，但小预算预训练的先发优势会消退（补录）

**机构／日期／版本：约翰斯·霍普金斯大学、魏茨曼科学研究所；2026-11-25，2611.35333v1；本轮未定位可用官方实现。建议预训练数据与可解释性团队深入阅读，考虑电路干预复现，暂不外推大模型训练配方。** 作者在127M、12层Llama式RoPE模型、英语第二阶段（B）训练上，比较先做自然语言／词性序列／Shuffle-Dyck形式语言训练（阶段A）的影响；阶段切换重置嵌入、语言输出头、分词器、优化器与学习率，仅保留Transformer体。三训练种子下，10M **words**的B阶段，最佳英语／德语／土耳其供体使相对随机基线困惑度分别低45%／35%／37%。更强证据来自§6干预：从100M-word英语供体移植第0层＋两个前词头＋四个归纳头，在B=30M words时恢复完整供体困惑度收益的79%，同层随机六头＋第0层只恢复37%；在供体内重新初始化对应组件仅剩6%收益。这解释的是短精确重复的计算结构迁移，非语言知识保留。[实验§3–6／表2](https://arxiv.org/html/2611.35333v1)

手工电路只利用供体随机token探针统计、未复制供体权重，B=30M时三种子中位困惑度70.5，对完整供体70.9、随机88.4，恢复约102%收益；但它仍依赖供体统计、位置和完整第0层结构，移植量约9.7M参数（全模型7.7%），不能宣传成零数据、只动六个头的免费初始化。到B=300M words，英语供体仅剩约1%优势，100M-word Shuffle-Dyck供体困惑度32.2优于英语32.9；排名会随训练预算反转。全部研究约250 A100／L40S GPU小时，只有单127M架构、英语目标域与困惑度，未测下游能力；不同预算各训分词器，跨预算绝对困惑度不可直接横比。实践意义是对预预训练数据先验做跨训练长度检验，并分离可安装的电路与暂时优化优势，避免短跑挑出的供体在长跑中失效。[手工构造§7／表4、预算结果附录B与限制§9](https://arxiv.org/html/2611.35333v1)

<a id="topic-3"></a>
## 后训练

### SmolLM3 add-on pack v2：路由LoRA与确定性工具分工，公开“工具对了、复述错了”的失败

**机构／日期／版本：Sentovara；11月29日，`ec2dda4046c7`；卡声明Apache-2.0。建议小模型／工具Agent团队深入阅读，考虑定向复现。** 保持SmolLM3-3B底座不变，由路由低秩适配（LoRA）选一个专家或原模型；v2新增化学方程配平、税额工具接口及`gap`缺能力日志。化学／税额各5,000合成训练题，路由11,100标签请求；新技能各有独立留出集。化学300题、66种未见反应，准确率29.0%→63.3%；税额300题原模型27.7%、模型＋工具50.3%，尽管工具选择和参数为300／300正确。失败发生在把工具数值写回自然语言，例如13,793被写成313,793。[固定卡的实验与边界](https://huggingface.co/Sentovara/SmolLM3-3B-addon-pack-v2/blob/ec2dda4046c7983f9d2dec631e2b521d4b0677bf/README.md)

作者于是改runner直接返回工具自己的结果句，旧保存轨迹重算可达300／300，但**观察结果后改输出并复算同一测试**，没有新题复测，不能称干净的100%泛化分。路由在九种缺失技能450题上识别403／450，在WildChat-1M抽取3,000请求中记1,008缺口，属于需求诊断统计，不证明补齐后质量；JSON适配器因数据权属未交付，路由仍可能选择它并回退底座。固定`run.py::Pack`可查工具结果直出路径。贪心、SmolLM3无thinking、Transformers＋PEFT（参数高效微调）条件；未给设备吞吐、种子区间和外部独立测试。价值是把领域能力收益、路由误差和最终表达误差分开，且数据不够时承认缺口；采用先验异式问法、两部分问题和未见技能，不把模型＋工具分归为模型心算。[固定runner](https://huggingface.co/Sentovara/SmolLM3-3B-addon-pack-v2/blob/ec2dda4046c7983f9d2dec631e2b521d4b0677bf/run.py)

<!-- item:2611.34756|后训练 -->
### CARE-OPD：把长程环境交互移出蒸馏更新路径，收益依赖历史覆盖和回放选择（补录）

**机构／日期／版本：上海交大、上海创智学院、京东等；2026-11-25，2611.34756v1；本轮补录。建议长程 Agent 后训练团队深入阅读，考虑复现完整成本账本。** 普通前缀回放从固定教师轨迹截取历史，让当前学生生成一轮，再用教师分布做在策略蒸馏（OPD），省去每步实际执行工具，却漏掉学生犯错后的状态。CARE-OPD以冻结初始学生生成少量开头、教师接续并验证，扩大历史覆盖；当前学生回复的教师平均最高词元概率再做批内低置信过滤。完整轨迹结束后，让教师依据后续工具证据挑选重要轮次回放，避免固定位置衰减压掉较晚的纠错。默认学生起步轨迹比例0.1、回放选择比例0.4；置信代理不等于回答正确性。[原文§3、算法1、附录F](https://arxiv.org/html/2611.34756v1)

Qwen3.5-9B学生／27B教师、128K上下文、最多150轮，四节点各八张H200（教师1节点、学生rollout2、更新1），batch64、60步、三种子下，SWE-bench Verified从异步单轮OPD的57.1±0.4到59.5±0.3%；端到端时间5.5±0.1→3.0±0.1小时，环境动作308.1K→171.2K。时间**包含收集、后见选择及训练**，但普通回放也已只用2.9小时、成功率53.7%，故约45%省时主要来自回放解耦，额外机制主要修复质量。BrowseComp-Plus49.6±0.5对在线单轮47.1±0.2；只对Qwen3.5进行该深研对照。存储历史仍来自初始策略，学生更新后会陈旧；回放中新回复不执行，其后果未观测。本轮未找到可验证的本方法源码／权重交付；引用Uni-Agent不代表CARE-OPD已开源。[表1–3、§5、附录B–D](https://arxiv.org/html/2611.34756v1)

<!-- item:2611.34928|后训练 -->
### DART：重挖被拒绝的数学轨迹，扩大题目覆盖，但每次尝试的计算量上升（补录）

**机构／日期／版本：Apple、林茨大学、卡内基梅隆大学；2026-11-25，2611.34928v1。建议合成数据团队深入阅读，考虑在同总计算预算下复现。** 将失败的贪心轨迹分解成自包含步骤，按带位置权重的不确定性选择分支，以原步骤及此前候选为对比上下文，借助参考答案和策略性meta-thought提出不同替代步骤，再从保留前缀贪心续写。参考答案只在候选提议阶段可见，meta-thought不进入最终训练轨迹；“不同策略”靠提示诱导，未保证语义去重。Llama-3.1-8B-Instruct、6,200道贪心未解DeepMath题、约八条完成轨迹／题时，恢复2,168→2,971题（+37%），成功轨迹3,987→7,921。[原文§2–4、图4–5、附录E表2](https://arxiv.org/html/2611.34928v1)

同一统计下，每尝试题的估计生成浮点运算量**增加39%**，每恢复题近相同，每成功轨迹约少30%；未计共用初始贪心、步骤分解、验证器及非生成开销，不能写成端到端训练或GPU账单省30%。以挖出的8K／16K题语料微调后，六组数学评测中五组最高点估计，但各方法语料量／训练词元未匹配、单种子，**每个评测集分别选最好checkpoint，AIME也参与选择**；区间仅重采样记录的生成池，未含训练与选择不确定性。MATH-500还用于方法开发。附录明示不随投稿分发新增源码、生成语料或权重；复现应先补齐等总成本、固定验证集选参和近重复污染检查。[§5–6、表1、附录F–G](https://arxiv.org/html/2611.34928v1)

<!-- item:2611.34831|后训练 -->
### 蒸馏后信任修复：用代理语料估计局部曲率，当前证据止于小模型偏好概率（补录）

**机构／日期／版本：印度科学理工学院等；2026-11-25，2611.34831v1。建议继续观察，适合小模型定向对照。** 当原蒸馏语料不可得，以10K条代理样本估计EK-FAC（特征值修正的Kronecker分解）曲率，再沿偏好损失的预条件梯度做一次局部更新；近端Bregman响应约束旨在兼顾目标行为与原函数。三张A6000上测试GPT-2 120M–760M的MiniLLM后训练蒸馏，以及Qwen200M–1.2B的MiniPLM预训练蒸馏；TruthfulQA和Commonsense Ethics各80／20划分，效果用正反参考回答的**对数胜算指标**，能力保留用困惑度，并非开放生成正确率或伦理事件减少率。[原文§3–4、附录A–B](https://arxiv.org/html/2611.34831v1)

表1后训练模型的伦理指标相对改善5.32–8.55%，但困惑度最坏19.20→19.50，即恶化1.56%，**不能照摘要概括为全都小于1%**；表2预训练组困惑度变化最多0.35%。正文主要是对修复前学生的比较，尚缺充分的同预算DPO／ORPO等直接偏好优化基线、多种子和开放生成验证；代理语料只试两种／场景，不能据此保证任意代理分布保留能力。未找到本方法可验证公开实现，修复强度的独立选参集亦未说明。其价值是原数据缺失时可检验的局部修复路线，现有证据不支持直接替代完整重蒸馏。[表1–2、§6、附录B](https://arxiv.org/html/2611.34831v1)

<!-- item:2611.35388|后训练 -->
### ICVL：把带奖励的其他轨迹放进价值模型上下文，密集信用分配仍是一次性适配证据（补录）

**机构／日期／版本：加州大学伯克利；2026-11-26，2611.35388v1。建议RL价值函数团队深入阅读，考虑控制辅助轨迹成本的对照。** 上下文价值学习（ICVL）让critic看到同题其他独立轨迹与结果奖励，利用反事实结局估计当前前缀的逐词元价值；不能把被评轨迹本身及其最终奖励泄入上下文，否则可退化为沿轨迹输出常数，低回归loss并不代表会分配信用。离线收集Qwen3-1.7B每题32条、最长32K轨迹训练critic；在16轨迹、每条99位置并各分支八条续写的诊断上，价值预测误差较普通critic下降超过50%。[原文§3–5、表1–2](https://arxiv.org/html/2611.35388v1)

实际策略更新是**固定离线critic、一次计算并存储价值、1,024在线样本两epoch**的快速适配，样本来自组内同时有对／错的题；不是持续在线actor–critic全流程。PPO使用广义优势估计λ=0时，AIME2025为29.27%对GRPO18.96%，AMC70.31%对58.05%、MATH50084.65%对79.60%；但额外32轨迹与长上下文critic并非免费，未给匹配的完整GPU时／显存成本。只有一个1.7B数学模型、二元奖励，理论还依赖独立上下文与理想线性贝叶斯假设。未找到本方法可验证公开实现；价值在于更精确critic可改变最优优势估计方案，采用前应补等计算量和迭代更新实验。[§6–7、表3、附录C](https://arxiv.org/html/2611.35388v1)

<!-- item:2611.35245|后训练 -->
### 弱到强推理转移：先用小模型差分筛教师，再把验证通过的生成结果微调进学生（补录）

**机构／日期／版本：北卡罗来纳大学教堂山、杨百翰大学；2026-11-25，2611.35245v1。建议蒸馏团队深入阅读，考虑复现教师选择与成本分解。** 在学生logits上加小教师RL前后log概率差，让冻结学生直接接受“能力增量”引导；当两小教师都几乎不支持某词元，门控仅抑制该词元的正向提升，避免小概率比值误导。推理效果在所测教师checkpoint上与Direct-OPD趋势相符，可先筛教师再训练。IT-RFT每提示采一条受引导回复，验证和格式通过后做拒绝微调，最终只运行学生；要求共享词表，不是任意跨分词器转移。[原文§3–5、算法1](https://arxiv.org/html/2611.35245v1)

默认Qwen3-4B-Base学生、1.7B正负教师，数学／代码各取RL400步、指令200步，三域同19,200提示实例预算，四epochRFT；混合评测47.1对Routed Direct-OPD44.7、Δ-MOPD45.5，记录14.8对108.4／100.4GPU小时，最高约7.3倍节省。该成本计生成＋学生训练，**未将小教师前期RL或选模全成本纳入同一总账**；OPD每提示四回复，IT-RFT一回复，匹配的是提示实例、非生成词元／轨迹量。附录OPD硬件四张RTX Pro6000、FP32 actor；不当成跨硬件普适倍数。14B学生只对自生成RFT，因预算未跑14B Direct-OPD；代码任务也非每项最优。无可验证本方法源码交付，本轮未独立复现。[表1–3、附录B训练／验证细则](https://arxiv.org/html/2611.35245v1)

<!-- item:2611.35529|后训练 -->
### Endogenous Forgetting：固定提示集也会因策略变化遗忘，历史成功回放改善覆盖但未证明等算力加速（补录）

**机构／日期／版本：纽约大学、微软研究院纽约；2026-11-26，2611.35529v1；本轮未定位可直接核实的公开实现。建议长期强化学习（RL）后训练团队深入阅读，考虑复现提示级遗忘指标和成功回放。** 这里的数据集与奖励函数保持固定，但策略改变了“哪些提示组有非零优势、哪些回复会被采到”的实际训练分布；全对／全错组没有组相对梯度，且同提示回复分布也变化。作者用相同成功轨迹按产生时序或打乱做监督微调（SFT），观察时序训练有更多遗忘与振荡；据此把平均pass@1变化拆成“曾达到的增益”和“尚未恢复的损失”。RL干预在当前组相对策略优化（GRPO，去组标准差归一与KL惩罚的变体）之外，以0.1权重对历史正确轨迹做监督最大似然回放，按最近成功率和冷却权重选提示、提示内均匀取成功轨迹。它是附加SFT损失，不是对旧轨迹直接做离策略策略梯度。[原文§2–4.1、附录F](https://arxiv.org/html/2611.35529v1)

表3在Qwen2.5／Qwen3／Llama3.2、最高8B的八个模型任务设置中，七个降低未恢复损失，八个提高pass@64；Qwen3-8B数学pass@1为34.4→41.3、pass@64为68.8→75.5，未恢复损失17.5→4.5点。例外必须保留：Llama3.2-3B编码pass@1为60.5→59.6；Cryptarithm虽pass@1由31.8→58.6，未恢复损失却0.2→1.7，说明“扩展学到的覆盖”与“少遗忘”不是每行同因。主对照只匹配梯度步数，回放增加反传样本；例如8B数学每步额外512条回放，未给等FLOPs或端到端墙钟验证，减少3.3K／5.5K步达到既有pass@1／64不能改写成同倍数GPU加速。评估是所测推理任务、回放成功率会陈旧、训练多种子稳定性和大模型外推仍不充分。价值是把“均分继续涨”与“已经会的题还会不会”分开监控；优先做等token／等算力回放对照，并保留新能力获得与历史能力损失的双指标。[表3、效率§4.4与限制附录A／D.2](https://arxiv.org/html/2611.35529v1)

### SpecForge解除FSDP2与USP组合禁用，并修复重用进程组／梯度缩放

**项目／默认分支提交UTC／版本：**sgl-project/SpecForge；#1271 2026-11-30T01:36:06Z，`5a9ea72d33d3`；#1272 2026-11-30T01:46:14Z，`753e744be4d1`。[PR #1271](https://github.com/sgl-project/SpecForge/pull/1271) · [PR #1272](https://github.com/sgl-project/SpecForge/pull/1272)。

#1271先在取DTensor shard组前跳size1 mesh维，避免NO_SHARD关闭后缓存旧DeviceMesh导致下次同进程grad norm崩溃；scale_gradients统一factor到梯度dtype，补两卡CUDA分片轨迹。B200的Qwen3.5-2B四卡40步草稿训练，FSDP1/FSDP2及20步中途迁移最终eval loss相差≤2.2e−4；不等于全任务质量。6×B200、Qwen3.8-27B DFlash2、seq2048/A8，FSDP2 BF16梯度比FSDP1快3–3.7%、省约0.6–0.9GiB，FP32梯度反慢3.6–6.1%，不可隐藏dtype代价。#1272在4×B200、FA2.8.3.post2/yunchang0.6.4验证Ulysses DP2×SP2与Ring SP4、三种shard模式、重算/ttt7后才去配置拒绝；每组合仅两优化步，保CPU optimizer offload禁用。建议长窗草稿训练深入读并复验实际精度、恢复与更长轨迹。

### AutoModel新增ERNIE5.5共享MTP训练，完整模型只证明一次存取精确

**项目／默认分支提交UTC／版本：**NVIDIA-NeMo/Automodel；#4940 2026-11-29T22:33:30Z，`85ba620ee1ca`。[PR #4940](https://github.com/NVIDIA-NeMo/Automodel/pull/4940)。

可选单depth MTP（多词元预测）复用最后decoder与词表头、只加八个可训练tensor，ERNIE封装保持四residual流，并以全局主token分母归一主／辅CE；不等同参考实现逐row均值。TP=PP=CP=1、无padding单文档、全参SFT，拒packing/KV cache/LoRA；MTP router correction bias独立冻结，共享checkpoint重复项转换到目标dtype后需相等，去重导出还不能被此MTP loader回载。GB200／NeMo26.10环境有三层原宽fixture及完整43层一次更新后新进程恢复精确；复训轨迹／收敛、推理导出和任意checkpoint续训未获证明，示例仍关闭checkpoint保存。历史default后端的resume差异、固定batch随机性和未完成probe在PR保留，不能读成全部恢复等价。建议后训团队深入读共享参数／loss分母和存取契约，采用前补实际训练轨迹验收。

### Prime-RL修Inkling2融合投影padding shard，启动修复不等于跨TP数值一致

**项目／默认分支提交UTC／版本：**PrimeIntellect-ai/prime-rl；#4819 2026-11-29T21:10:32Z，`76adc7a303fe`。[PR #4819](https://github.com/PrimeIntellect-ai/prime-rl/pull/4819)。

六投影qkvr为8行对齐会附第七padding分区，BF16非量化模型在vLLM0.34的逐shard完整性检查下TP>1加载失败；现在用真实weight_loader填零并登记，前向仍丢padding。8×H200、Mini BF16、TP2×DP4、270336窗，合成多轮256/512会话约5.3K/4.7Ktoken/s是运行证据，无可运行旧版吞吐基线。TP2填零／随机padding逐位一致，但TP1对TP2/4的14提示贪心只4/3个相同，路由近tie和批形状本就敏感；TP8与trainer的TP>1比较未跑。建议相关RL栈考虑采用，保router replay及独立训推对齐检查。

### NeMo RL纠正动态采样reward总体，并增加每步缓存／抢占遥测（补录）

**项目／默认分支提交UTC／版本：**NVIDIA-NeMo/RL；#5164 2026-11-26T11:25:55Z，`5f7f0725b1e3`；#2843 2026-11-26T06:04:20Z，`e77523fef7b4`。[PR #5164](https://github.com/NVIDIA-NeMo/RL/pull/5164) · [PR #2843](https://github.com/NVIDIA-NeMo/RL/pull/2843)。

v1动态采样旧train/reward是筛前均值，SC却是实际训练rows；#5164统一reward为训练rows、unfiltered_reward为筛前，jsonl也修筛前reward与筛后内容错配；16套nightly阈值按原总体迁名不改值。旧曲线不能直接拼接新指标，也不是奖励变好。#2843从vLLM累计计数计算每步prefix命中／查询词元和preemption；零查询／重启令分母失真时不报hit rate，复用既有RPC。证据为定向回归与Qwen3-1.7B单步图，未新增收敛／吞吐比较。建议动态采样与系统调优用户优先核指标语义、重画对齐曲线。

<a id="topic-4"></a>
## 推理与部署

### Alkove Cue-1：1.3MB本地话尾检测，速度改善伴随明确的提前截断权衡

**机构／日期／版本：alkove-ai／Eddy Bordi；11月29日，`0b404bbf29f3`；Apache-2.0。建议语音Agent低时延团队阅读并考虑组件复现。** 16kHz音频每480采样即30ms经过共享语音前端，分别输出语音活动、话尾和犹豫概率；int8工件1.3MB，使用Alkove专用`.alk`运行时，非任意ONNX或文本模型直接载入。它只听声学线索、不理解话语语义，可把Agent正在发声的`far_end`作为条件；状态需按会话持续、在轮次结束后重置。作者单线程原生CPU给Galaxy Z Fold8每秒音频2.4ms计算、M1 Max为3.3ms，**这是计算耗时，非端到端话尾等待**。[固定卡／输入输出契约](https://huggingface.co/alkove-ai/alkove-cue-1/blob/0b404bbf29f3480ad7539de8bcbf36ea4b89a5b5/README.md) · [固定manifest](https://huggingface.co/alkove-ai/alkove-cue-1/blob/0b404bbf29f3480ad7539de8bcbf36ea4b89a5b5/alkove-cue-1.json)

在LiveKit eot-bench验证集七语言、每暂停0.1s读一次的作者测量中，10%错误结束暂停的工作点需要635ms，Smart Turn v3.2为687ms、LiveKit云v1为400ms；同表Cue在300ms处误结束31.5%，故不宣称全面领先。串接Focus→Cue真实SDK策略时，中位等待552ms、提前截断21.6%、P90为1340ms，对固定0.7s静音为835ms／24.2%／1052ms；平均反应更快却尾部更长。门限降到0.4时中位290ms，但截断升到40.8%。这些负面成本比“本地实时”标签更能指导采用；尚无独立复现、训练集配方或跨噪声／语言的充分统计区间。可先固定误截断预算，再测目标口音、背景电视及远端回声，不能只优化平均延迟。

### OpenCSG Agentic-27B-V2 FP8：量化权重已交付，256样本误差度量尚非完整Agent任务结果

**机构／日期／版本：OpenCSG；11月30日02:05 UTC建仓，02:08 UTC固定`ce348467ac8a`，在本轮截止内。建议已有该模型部署需求的团队定向阅读，其余继续观察。** 新FP8版本对权重按128块缩放、激活动态，无校准数据；基于Qwen3.8-27B微调版本，卡给vLLM加载、MTP（多词元预测）三草稿词元与262K配置示例，首次DeepGEMM JIT需要CUDA编译器。作者在256留出样本报相对BF16的assistant词元top-1一致率0.9751、PPL（困惑度）2.083对2.078，另235关键动作logprob差-0.0020；top-20支撑KL0.0043还注明扣除了指标固定偏移，不能当标准全词表KL横比。[固定卡与误差定义](https://huggingface.co/opencsg/Agentic-27B-V2-FP8/blob/ce348467ac8a00db880d9fa1be6be05f4cc7e1d1/README.md) · [固定量化配置](https://huggingface.co/opencsg/Agentic-27B-V2-FP8/blob/ce348467ac8a00db880d9fa1be6be05f4cc7e1d1/config.json)

这些数字是量化误差检查，未披露完整端到端任务成功率、硬件时延／显存、输入输出负载与多种子，不能称Agent能力不降或服务提速。底座Apache-2.0不自动传递成该微调模型的使用许可：发布采用OpenCSG自定义模型与数据许可，卡要求商业使用另获授权。本轮未验证MTP和长窗在线负载。采用重点是按实际工具轨迹复验关键动作，以及核量化误差是否转成任务退化，而非把配置上限当验收。

<!-- item:2611.33679|推理优化 -->
### FBQ：用首输出词元和七个学习偏移，并行构造未来查询来淘汰 KV（补录）

**机构／日期／版本：北京工业大学；2026-11-25，2611.33679v1。建议KV缓存研究团队深入阅读；系统收益继续观察。** 预填充后已知首输出词元，将其嵌入复制到未来八个位置，首行保持真实查询，后七行加入跨请求共享偏移；在临时KV分支中单次前向计算八组查询，学习拟合完整缓存续写32步的平均提示注意力，再经线性评分选择每头128个提示位置。临时分支随后丢弃，实际回答只提交真实首词元，生成词元继续追加缓存。相比八步自回归lookahead，减少了顺序依赖，仍多一次前向并读取完整提示KV。[原文§2](https://arxiv.org/html/2611.33679v1)

Mistral-7B v0.3、LongBench16个英语／代码任务3,750例，同协议128预算下FBQ后两checkpoint均45.73，八步LAQ45.66，FullKV48.07；0.07分无配对区间，也没有主协议的零偏移对照，不能判定学习偏移稳定优胜。引用Judge-Q的FullKV只有46.01，而本次48.07，跨表分差混入协议变化。作者仅定性称初步显存／时延有利，**未给足匹配硬件、长度、首词元发出时点和定量时延**，不把“八步变一次”当8倍在线提速。仅一个主模型／预算，尚无可验证本方法开源实现；优先验证质量预算曲线、首词元边界和真实服务内存开销。[表1、§4、Limitations](https://arxiv.org/html/2611.33679v1)

<!-- item:2611.33823|推理优化 -->
### 掩码扩散解码负结果：注意力所指的“依赖就绪”常退化为从左到右（补录）

**机构／日期／版本：NEC、洛桑联邦理工；2026-11-25，2611.33823v1。建议扩散语言模型团队深入阅读并复现基线对齐。** 作者重实现以注意力估计依赖的DOS，在LLaDA-8B-Instruct与Dream-v0-Instruct-7B上加入左到右基线及EOS（序列结束词元）过滤；同模型／提示／生成步数，逐次只定一个位置，不分块。DOS优于置信或未来效用方法的多数场景，其顺序几乎就是左到右：LLaDA的GSM8K两者76.95、MATH50037.00；EOS过滤会大幅抬升别的策略，例如Dream最大概率GSM8K37.83→80.59，若遗漏该设置容易夸大DOS收益。[完整17页v1 PDF，§5、表1–2](https://arxiv.org/pdf/2611.33823v1)

以“揭示某真值后，另一位置预测分布移动多少”定义不依赖注意力的Pre-Commit量，并证明高预测间隔相对该敏感度足够大时，揭示不会改变首选，解释最大间隔策略已覆盖一部分依赖就绪情形。这不是“所有依赖解码无效”的定理：低间隔区间仍可能获益，真值干预是oracle诊断，未直接成为可部署解码器。实验八张A100-PCIe40GB、CUDA12.2，LLaDA温度0／Dream0.1；无分块、步数等于长度，**不外推到并行解掩码、可撤销决策或新版LLaDA**。DOS当时无官方代码，作者按论文复现；其他策略用其原代码，本轮未找到本文完整评测实现交付。[§5–8、命题及限制](https://arxiv.org/pdf/2611.33823v1)

### SGLang用现成PyTorch FP8核改善SM120窄矩阵解码，硬件和形状门槛决定收益

**项目／默认分支提交UTC／版本：**sgl-project/sglang；#51610 2026-11-29T07:09:35Z，`a17e5bc53c24`。[PR #51610](https://github.com/sgl-project/sglang/pull/51610)。

小M、窄N的行／通道FP8 GEMM在旧CUTLASS128×128块上不能铺满SM；现在只对SM120、CUDA≥12.8、无bias、输入FP8e4m3fn且scale为FP32／满足contiguous与layout检查、输出BF16/FP16、M≤128、K≥4096及1536≤N≤128×floor(SM数/3)选择torch._scaled_mm，保留逐token激活／逐通道权重scale。已有Triton调优、compile、批不变、确定性与RL on-policy路径保持原分派。RTX PRO6000 Blackwell（188SM）、Qwen3.5-9B在线FP8、TP1、CUDA图、禁前缀缓存、随机1500输入／500输出，ABBA对照c1/16/32的输出吞吐分别+13.8%／11.0%／7.3%；RTX6000D的五次单波c16为+24.5%，不能混作同卡效果。184个注册CUDA测试通过；GSM8K94.92→95.38但配对p=0.345，不构成质量提升。建议SM120部署深入阅读并复现自己的N/K和并发，别只按FP8标签推断资格。

### vLLM把Mamba2元数据直接绑定CUDA图输入，明显收益出现在WSL2

**项目／默认分支提交UTC／版本：**vllm-project/vllm；#65182 2026-11-29T11:15:31Z，`1687c2e0aa82`。[PR #65182](https://github.com/vllm-project/vllm/pull/65182)。

在MRV2（第二版模型执行器）＋Mamba2前缀缓存下，一次为全部组生成状态索引，兼容的持久缓冲直接作为FULL图输入，并共享accepted-token缓冲；Nemotron3.5 Super VL八组的每步cudaMemcpyAsync从25降9，不新增模型专用核。单GB300、WSL2、SPEED-Bench编码负载、c1/max-num-seqs1、5预热＋10请求、两次／臂，generation均值532.67→656.60token/s（+23.27%），Nemotron3 Super388.52→422.89（+8.85%）。原生Linux配对效果仅+0.83%／0.44%，区间跨零，只支持无明显回退；不能把WSL提交开销收益当普遍GPU收益。1319题GSM8K严格／宽松匹配变化的95%区间均跨零，未证明数值逐位一致；builder和图别名回归覆盖ReplaySSM窄view保原staging。建议单请求混合模型服务复现host提交和缓存组数，其他GDN／KDA不在本优化范围。

### SGLang对Inkling2远距key省mask／预取bias，长窗DSpark取得整机收益

**项目／默认分支提交UTC／版本：**sgl-project/sglang；#53096 2026-11-29T07:52:49Z，`da411a69a0b6`。[PR #53096](https://github.com/sgl-project/sglang/pull/53096)。

Hopper、16bit缓存的全局层verify把无相对bias且全可见的远距key单独处理，提前一tile取近距bias；只改指定3–8token一类verify形状，decode／滑窗层、MXFP8及SM120保原路。单H200、TP8 rank形状、8token verify，32K/128K核加速约1.7–2.4倍；8×H200 Inkling2-Small整机、热缓存、官方H200 DSpark配方，16×128K的decode step28.1→25.2/25.3ms、decode吞吐+11.5%，64×32K+6.6%，64×2K反为−0.5%。全局verify因分区／求和顺序变化非逐位相同；1319题GSM8K1170→1172对、配对22损24益，不能当能力提升，主线本身重启也存在输出差异。建议长窗投机团队深入读形状分派及误差证据，按实际接受长度复验。

### Hy4-Flash的iHC单遍融合与按真实长度top-k分别落地

**项目／默认分支提交UTC／版本：**sgl-project/sglang；#53156 2026-11-30T01:23:53Z，`347450da7c14`；#52400 2026-11-29T13:23:02Z，`7716b0dece68`。[PR #53156](https://github.com/sgl-project/sglang/pull/53156) · [PR #52400](https://github.com/sgl-project/sglang/pull/52400)。

两项解决不同成本，数值不能相加。#53156对SM90、四residual流／hidden3072/BF16把iHC post＋pre＋RMSNorm合成一遍，初始化时预编译；4×H200、Hy4-flash-FP8/TP4、热缓存ABBA，满批decode c1为7.255→6.855ms（−5.5%），c16约−2.7%，c48变化在漂移内。7.7K／16K单请求prefill约−6.3%，969真实请求回放输出吞吐只+0.1%、在自身漂移内，不能宣称生产普遍加速。#52400让IndexPool只写／排名每行实际组长，避免按配置262K窗填充和top-k；4×B300/FP8、8K输入1K输出、交替重启，c16输出1337.6→1395.2token/s，c64 2645.0→2714.6，c1几乎不变。该机启动后曾有2.5–11分钟慢态，已单列；后续B200只复验padding边界，不替代B300最终整机复测。建议分别复现融合核和稀疏选择工作量，关注生产batch分布。

### FlashAttention按滑窗有效key规划SplitKV，128token页更受益

**项目／默认分支提交UTC／版本：**Dao-AILab/flash-attention；#3241 2026-11-29T22:43:39Z，`76e6bf067086`。[PR #3241](https://github.com/Dao-AILab/flash-attention/pull/3241)。

SM100 SwapAB旧按page table容量与完整KV长计划split，1K滑窗也产生近空分片和combine；现在用窗口覆盖块数限制静态／逐序列split，短窗且CTA已足时直接单split。B200、BF16、vLLM调用形态、冷L2图回放，264格128页中41个分区改变的格子1.18–2.22倍，不能概括全格均值；64token页264格输出逐位相同。移植到vLLM所vendored的FA4上，Gemma3-12B-it、32K容量／16K上下文／128页，decode batch8为8.21→7.62ms，batch32 14.21→13.71，batch1不变；64页在0.4%内。本PR不意味着vLLM依赖已同步升级。建议大页滑窗服务考虑复现分片计数、混长批和输出误差。

### FlashInfer实验性Cake直接读TRT FP4 MLA缓存，强Triton比值需与FP8口径分开

**项目／默认分支提交UTC／版本：**flashinfer-ai/flashinfer；#9864 2026-11-29T21:42:14Z，`85966a033c41`。[PR #9864](https://github.com/flashinfer-ai/flashinfer/pull/9864)。

新增显式backend="cake"的SM100a/103a absorbed MLA decode，原位读TensorRT-LLM fp4_mla的128token页、E2M1码／E4M3块scale及V-scale池，query同格式，P每16key量化到NVFP4，输出BF16，最多128heads。GB300/B200、CUDA13.4、44形状、同cache字节／query的TRT Triton基线，热L2图回放几何均值12.90／11.12倍；这是弱基线的核时间。30个128head／4query形状对trtllm-gen FP8 MLA均值仅1.105／1.094倍，且FP8用64页E4M3缓存／query，精度与格式不同，不能视等质量加速；96head形状该FP8基线不支持。未给整模型任务质量／在线成本和本日报独立复现。建议低比特KV团队深入阅读接口与参考测试，先复验量化误差和实际服务集成，继续观察成熟度。

### FlashInfer只对部分SM90 FP16 GDP随机舍入网格换新程序

**项目／默认分支提交UTC／版本：**flashinfer-ai/flashinfer；#10141 2026-11-29T22:33:31Z，`c15d50bcb393`。[PR #10141](https://github.com/flashinfer-ai/flashinfer/pull/10141)。

Cake GDP的BF16输入、K128/V64、FP16状态池仍在FP32递推再舍入；本次为n=3、无逐token快照、T5/7/8若干batch×state-head网格增加三个H100程序，RNE及快照路径保原程序。H10080GB、CUDA13.4、冷L2同进程CUPTI中位对照，220形状对前一FP16版的R10几何均值仅1.002倍；真正换程序的13格为1.024倍（1.016–1.083）。对FP32状态池的更大历史收益混入状态表示差异，不能当本次增量；部分eager多核调用还因launch间隙稍慢，图重放才见收益。建议相关递归状态／投机核团队按网格定向复现，不优先做通用框架升级依据。

### Transformers连续批处理开始保存MLA潜在KV，解码展开瓶颈仍在

**项目／默认分支提交UTC／版本：**huggingface/transformers；#50801 2026-11-30T01:39:01Z，`04497fc3279b`。[PR #50801](https://github.com/huggingface/transformers/pull/50801)。

新MLACacheAllocator基于完整注意力allocator，每token把KV latent与旋转key相邻打包，接入新cache系统而不改原模型。它补连续批处理的MLA可运行路径；作者明确每轮仍展开latent，解码性能问题留后续。DeepSeek-V2-Lite的GSM8K1209样本、平均输入1601.9／最多256新token约772token/s，但正文未披露硬件与等配置旧路径基线，不能拿此数选型或算节省。建议框架开发深入读allocator与flash MLA接口，部署继续观察解码吸收和内存条件。

### vLLM接入MiniCPM5 MoE，工件可用性与小样本投机验收需分开

**项目／默认分支提交UTC／版本：**vllm-project/vllm；#69127 2026-11-29T09:51:02Z，`77b42a284901`。[PR #69127](https://github.com/vllm-project/vllm/pull/69127)。

vLLM新增15B-A2.5B的gated GQA、FP32 sigmoid路由、dense首层／共享和路由专家，复用并行linear／MoE核并输出DSpark所需hidden。H800、TP2/4、BF16及GPTQ INT4（实际AWQ GEMM布局、group128）的24请求通过，三提示草稿开关token相同；提交测试时checkpoint未公开、在线初始化两测skip，不据源码支持断言权重已发布。llama.cpp的独立交付见下条。建议模型部署团队锁权重及量化布局复验，不能把三提示当长跑质量证据。

### llama.cpp交付MiniCPM5 GGUF转换与DSpark路径

**项目／默认分支提交UTC／版本：**ggml-org/llama.cpp；#32644 2026-11-29T17:38:42Z，`e18d1b215054`。[PR #32644](https://github.com/ggml-org/llama.cpp/pull/32644)。

包含HF→GGUF转换、架构注册、加载、gated GQA／dense首层／MoE前向，并暴露现有DSpark输入。单H80080GB全目标层GPU，BF16／Q8_0／Q4_K_M及DSpark最大2草稿均通过生成／接受，另有CPU/CUDA架构、存取和KV shift测试；Q4_K_M混有Q6_K/F32，并非全4bit。八个tokenizer样本匹配HF，未披露完整基准质量或吞吐。建议GGUF用户考虑定向复现聊天模板、量化输出与投机接受，和vLLM支持视作同一模型的不同实现。

### MiniCPM-o中断改保留Thinker请求与KV，最新完整验证来自昇腾

**项目／默认分支提交UTC／版本：**vllm-project/vllm-omni；#11293 2026-11-29T16:19:29Z，`3edf4f64367e`。[PR #11293](https://github.com/vllm-project/vllm-omni/pull/11293)。

自动可恢复全双工会话在response.cancel／barge-in时不再销毁Thinker epoch，而按append队列封闭旧unit、强制LISTEN并保KV；同时清Talker/声码器旧turn缓冲、拒迟到回调，控制提交失败仍退到销毁式恢复。音频输入和已接收PCM不随输出cancel自动清空；generated-but-unplayed内容可能留在Thinker KV，历史提交仍看播放ACK。最新Ascend910B的Thinker-only12种中断及三阶段单／多会话回归通过，即时追问记忆正确；CUDA READY回归在当前修订仍待完成，旧CUDA成绩不能代替它。建议实时语音团队深入阅读请求／播放双生命周期，复现紧邻中断的跟进、窗口驱逐和迟到音频，而非只测响应ID变化。

### SGLang Rust服务开放有条件的Qwen3-VL视频支持

**项目／默认分支提交UTC／版本：**sgl-project/sglang；#51156 2026-11-29T17:22:27Z，`36900ba69c02`。[PR #51156](https://github.com/sgl-project/sglang/pull/51156)。

processor复刻Python帧数／linspace去重／缩放与时间戳，再经dynamo-multimodal0.2.14解码，将video_grid_thw和逐patch偏移送调度；/generate与chat接受video_url。只为标准Qwen3VLVideoProcessor及已支持配置开门，未支持hint提前400。VP8/VP9可CPU/libvpx，H264/HEVC/AV1依赖NVDEC及尺寸范围，Python能解的某些小视频Rust仍拒绝；聊天内嵌hint仍不读，取服务器配置。18种预处理对齐逐阶段检查像素／prompt／M-RoPE等，未给性能数据。建议Rust多模态服务考虑采用并先验目标codec／hint／帧预算，不能当所有视频后端等价。

### llama.cpp WebGPU消除prefill bank conflict，并补回带weight scale的GPU计算

**项目／默认分支提交UTC／版本：**ggml-org/llama.cpp；#33192 2026-11-29T16:46:09Z，`63e22e63bce2`；#33266 2026-11-29T13:01:00Z，`b80ec40d090c`。[PR #33192](https://github.com/ggml-org/llama.cpp/pull/33192) · [PR #33266](https://github.com/ggml-org/llama.cpp/pull/33266)。

#33192缩小prefill RMSNorm workgroup、以x*x避WGSL负数pow未定义、K共享行加一bank并跳全mask tile；Chrome156/M5 Max、约980token、三次交替，Qwen3-0.6B Q4/Q8 prefill1598/1650→2717/2871token/s，生成基本不变，Llama/LFM仅小幅收益。RTX5060Ti原生Dawn在默认subgroup-matrix下Qwen prefill约+31–35%，硬件／特性差异明显。#33266再支持逐tensor／channel／expert scale，原本scaled MUL_MAT[_ID]会落CPU；同时expert累加改FP32防NVFP4未缩放和溢出。18130个backend项通过，Inkling2 Mini困惑度4.538对CUDA4.546，但数据／设备条件未足，不能直接证明通用质量等价；FP32比产生inf的FP16慢7%不是性能回归比较。建议浏览器部署分别复验prefill和量化正确性。

### Cosmos3多视角VAE按owner分工，FA3同视角和归并另行优化

**项目／默认分支提交UTC／版本：**vllm-project/vllm-omni；#9630 2026-11-29T13:44:40Z，`de2c485cdfc1`；#9631 2026-11-29T13:45:01Z，`4715029184b0`。[PR #9630](https://github.com/vllm-project/vllm-omni/pull/9630) · [PR #9631](https://github.com/vllm-project/vllm-omni/pull/9631)。

两项独立基线不相乘。#9630把每camera／LiDAR的VAE任务最长优先放到SP×CFG网格owner，encode广播、decode汇到grid0，侧流只用既有组，失败也参加collective后全rank报错；无NCCL／单rank／tile并行保持原路。8×H100、Ulysses4×CFG2、BF16、832×480／201帧／35步、guardrails关、同机预热后两次均值，11camera+LiDAR端到端703.27→582.11秒（1.208倍），CPU输出逐字同；截断视频失败后下一请求亦同，尚非广泛故障保证。#9631则FA3/head128/BF16/CUDA把同视角固定单split、融合FP32 LSE归并／写回、末层裁无用Q tile、长视角先排；其独立main641.08→585.71秒（1.095倍），输出逐字同。早期分项profile和另一节点不能当最终消融。建议多模态世界模型服务深入读owner与输出拼接，按视角数和SP/CFG布局复验，不能外推文字LLM。

<a id="topic-5"></a>
## 开源工程

<!-- item:2611.35534|训练系统与推理协同 -->
### SpecZip：压缩投机草稿训练的隐藏状态缓存，16倍存储缩减可保留接受长度（补录）

**机构／日期／版本：NAVER Cloud；2026-11-26，2611.35534v1。建议投机解码训练团队深入阅读，考虑在自身存储预算上复现。** 离线草稿训练只跑一次目标模型，但1.35M提示的BF16隐藏状态缓存达34–55TB，反复读取成为新瓶颈。SpecZip用主成分分析与反向注水分配位数，不存每词元scale，优先保留更多方差方向；在GPU异步解码保留分量，并把基变换折进草稿首层。训练未见的方向会在服务时成为额外噪声，可将相应首层方向投影去掉；所以重构均方误差最低的缓存不一定训练出最佳DFlash。[原文§2–4、表1–4](https://arxiv.org/html/2611.35534v1)

八张H200，四个目标Qwen3-4B、Llama3.1-8B、Gemma4-12B及Qwen3.5-122B-A10B，DFlash在16倍缓存压缩下保留约99–101% BF16草稿平均接受长度，缓存2.2–3.4TB。Qwen4B全1.35M提示／10epoch、**计入一次捕获**，总训练用时为在线BF16的约1／1.39；另一个Speculators训练器的1.95–3.25倍是每训练词元GPU时间的吞吐口径，不能替换总用时。服务侧相同Qwen4B草稿大致保留既有投机提速，并非再比BF16草稿快3倍。[§5、图7–8、表5–7／A3](https://arxiv.org/html/2611.35534v1)

量化器排序有架构边界：EAGLE-3更受量化噪声影响，同字节KVTC在16／32倍分别比PCA方案高1.8／2.2个百分点，不能沿用DFlash的最优选择；DSpark／EAGLE压缩比仅覆盖输入视图。局部SSD“都能放”基于所列最小6.4TB节点，不代表任意节点。论文引用既有vLLM、DeepSpec和Speculators，但本轮未找到可验证的完整SpecZip方法代码／新权重交付，工程集成仍需固定源码验证。[表5–6、§5.1–5.4、附录A](https://arxiv.org/html/2611.35534v1)

### Bridge恢复预训练文档隔离及PP跳步同步，支持边界仍是MBS1/CP1

**项目／默认分支提交UTC／版本：**NVIDIA-NeMo/Megatron-Bridge；#6677 2026-11-29T23:04:26Z，`942f8344b7d6`。[PR #6677](https://github.com/NVIDIA-NeMo/Megatron-Bridge/pull/6677)。

Core GPTDataset用重复行宽填cu_seqlens，Bridge旧按SFT的−1 padding/argmin裁切会得到空边界，中间PP stage又没读batch。现在宿主侧验证／裁尾并传Q/KV显式offsets，保重复内部空文档；每个实际读batch的stage按自身策略同步跳过microbatch，训练时batch-mode eval按真实loader粒度读取。共享决策在per-chunk iterator无法安全跳时全rank报错，避免单rank先行。H100、TE2.20.2/cuDNN9.26的TP2×PP4、MBS1/CP1通过跳步后相同行及跨文档梯度隔离，FA2部分THD对SBHD loss超0.01但单文档THD精确；不能忽略表示差异。拒MBS/CP>1、attention捕获图及FIM；MLP-only图可用，中间stage的MTP×SP未GPU验。建议预训练团队优先核文档mask实际到达模型，而非只看dataset开关。

### Megatron可选Liger词表并行CE，算子优势没有转成已证明的整模型加速

**项目／默认分支提交UTC／版本：**NVIDIA/Megatron-LM；#8720 2026-11-29T18:01:48Z，`14694271be05`。[PR #8720](https://github.com/NVIDIA/Megatron-LM/pull/8720)。

通过已有ops/loss选择器，显式cross-entropy-loss-fusion＋impl=liger，按指定TP组返回FP32逐tokenloss、保输入梯度dtype及MTP原全局argmax最小索引tie语义；未选不导入Liger，缺依赖明确失败。H10080GB、Liger0.8.5／Torch2.13／Triton3.7.1、BF16、2048×1／128K词表，前后向对native fused在TP1/2/4/8快1.79/1.75/1.43/1.33倍，但TE更快且TP8额外显存0.30MiB对Liger188.5。32层Llama2-7B形状、TP8、512–4096序列、无优化器／图的全模对照基本持平，不能外推训练步收益；BF16全梯度相对L2约1.94–1.98%，不是收敛等价。建议没有更合适TE路径的团队深入阅读适配器并按完整步复验。

### TorchTitan阻止未来步骤的异步删除撞上新checkpoint

**项目／默认分支提交UTC／版本：**pytorch/torchtitan；#6373 2026-11-29T05:58:59Z，`076f2e88b243`。[PR #6373](https://github.com/pytorch/torchtitan/pull/6373)。

从较早步恢复或改保存间隔后，旧future step／tmp_step目录会排入后台删除，慢GCS删除可晚于训练重写同一步而删掉刚成功的checkpoint；future有效目录还会挤掉keep_latest_k中的旧有效点。现只清理step<saving_step，当前及未来既不删也不计retention，不新增存储调用。失败负对照与本地慢删复现支持；真实GCS HNS/Rapid结果还同时含#6374及torch_checkpointing#18，不能把全部恢复保证归本项。flat GCS非原子目录提交遗留的不完整目标仍可能FileExistsError，当前补丁不承诺事务存取。建议恢复训练和云存储用户优先核删除队列与保存生命周期。

### AutoModel按torch.chunk真实布局转换非整除专家分片

**项目／默认分支提交UTC／版本：**NVIDIA-NeMo/Automodel；#4058 2026-11-29T07:40:18Z，`12db88af8555`。[PR #4058](https://github.com/NVIDIA-NeMo/Automodel/pull/4058)。

EP1下FSDP2 Shard(0)按torch.chunk切专家，旧HF导出／KimiK3和KimiLinear覆盖实现却假设均分，例如60专家8rank的中段预期7实际8而报错。统一get_sharded_expert_range到chunk范围，整除布局不变；33单测通过／1skip，10/4、60/8、64/24负对照失败，未多GPU运行。建议非整除专家数的checkpoint转换考虑采用并检查空尾shard，不能据单测断言分布式恢复全面验收。

### llm-d把Redis同伴prefix合并移出请求路径，代价是后台可见性延迟

**项目／默认分支提交UTC／版本：**llm-d/llm-d-router；#4674 2026-11-29T14:22:40Z，`4b70d07bec0a`。[PR #4674](https://github.com/llm-d/llm-d-router/pull/4674)。

每contributor串行导入PeerSnapshot，仅版本变更后排队，失败保同snapshot退避至2秒；endpoint删除先取消并等待在途导入，同ID重注册再等delete完成。approx-prefix的Produce只查本地index，不再每请求归并同伴。kind、Redis默认2秒TTL、100模拟endpoint×744prompt×42blocks、2req/s、无leader election，主EPP Produce p50约115–136→0.21–0.26ms；这是控制面阶段，不是GPU首token时延。测量早于rebase和shutdown小修，8个有效PR轮对9个base轮；TTL余量仍窄。p2p-syncer无PeerReader仍旧同步路径，冷启动直到首个import前只知本地。建议大prefix窗口路由深入阅读生命周期并复验默认leader配置／active-active和TTL。

### llm-d新增按团队QoS合同插件，默认只记录决策

**项目／默认分支提交UTC／版本：**llm-d/llm-d-router；#3740 2026-11-29T15:45:23Z，`a4e84c4ea93e`。[PR #3740](https://github.com/llm-d/llm-d-router/pull/3740)。

Alpha qos-contract在flow-control前按团队约定的输入／输出上限、并发和每日token预算决定服务级；越界降一级，最低级按大小400／预算并发429，未dispatch退款、已dispatch流末按usage或保守fallback结算，计回预留UTC日。默认report-only保原priority／fairness，只记录若开启enforce会发生什么；显式enforce-limits才改变流量。状态仍逐EPP replica，团队header需上游认证，不能把它当全局预算；当前enforce还不能与agent-lineage组合，双priority producer仍可能按顺序last-wins。未提供真实LLM集群性能／SLO数据。建议多租户服务深入读结算和abandon路径，先用观察模式复验自身合同再采用。

### llm-d利用率过滤不再把KV传输等待当运行排队

**项目／默认分支提交UTC／版本：**llm-d/llm-d-router；#4479 2026-11-29T11:19:33Z，`d2cdbc7c92d5`。[PR #4479](https://github.com/llm-d/llm-d-router/pull/4479)。

P/D decode端WaitingQueueSize含进行中的KV transfer，maxValue0的waiting-queue过滤会把每个已有传输的健康端点都剔除，触发无候选／fallback。现在统一以waiting减合法DeferredQueueSize，属性缺失、负数或大于总waiting则保守用总数。证据为属性／过滤回归，无真实服务吞吐提升。建议P/D调度采用前核vLLM导出deferred语义和空候选策略，不能只看waiting总表。

### Triton修跨warp纯归约布局与rank0 unsqueeze

**项目／默认分支提交UTC／版本：**triton-lang/triton；#12984 2026-11-29T11:32:53Z，`8d26b1157254`；#12968 2026-11-29T18:29:59Z，`5155a9a3901a`。[PR #12984](https://github.com/triton-lang/triton/pull/12984) · [PR #12968](https://github.com/triton-lang/triton/pull/12968)。

当被归约坐标在lane广播、只由多个warp承载且warp基乱序，reduceWithinWarps旧提早return，没重排到分配scratch依据的reducedRegLaneLayout而编译断言；现在有无lane归约均重排，已可编译核PTX相同。另一项tl.unsqueeze不再经reshape假设dtype有numel，直接用expand_dims处理rank0标量并保负轴规则，回归覆盖dim0/−1。证据为具体layout／语言测试和diff，未给整模型性能。建议自写归约／标量融合核团队考虑采用并验触发布局，普通版本号变化不作为收益。

### PyTorch主分支修常量舍入、NPU RNG tracing与双输出归约编译

**项目／默认分支提交UTC／版本：**pytorch/pytorch；2026-11-30T01:33:00Z，`0b08da1bdeea`；2026-11-30T00:57:18Z，`ba3d2941e3aa`；2026-11-30T01:45:24Z，`b092b64cfdac`。[主分支commit](https://github.com/pytorch/pytorch/commit/0b08da1bdeeac6f92208cf9b0c3e2f3697926e0c) · [主分支commit](https://github.com/pytorch/pytorch/commit/ba3d2941e3aae35528f2ee251b123b9f1ebe0180) · [主分支commit](https://github.com/pytorch/pytorch/commit/b092b64cfdac8860cb1979526c38b3e61e0cc797)。

三项按默认分支commit而非连接器PR merged标志报告：内部落地后PR视图仍未标merged。Inductor将Python scalar低精度舍入用CPU scratch，避默认GPU device下.item()在FakeTensor tracing引入symbol；run_and_save_rng_state的Proxy实现改禁proxy再redispatch，尊重torch_npu替换的BackendSelect，修make_fx报不支持NPU；CPU C++代码生成让同一FP16/BF16归约写两个输出时匹配累加/输出类型，修GPT-NeoX/Pythia-160M编译。三者有具体回归路径，未给LLM速度／收敛对照。建议编译／NPU接入团队按触发条件采用，勿把trunk状态写成已发稳定版。

<a id="topic-6"></a>
## 硬件软件协同

<!-- item:2611.11533|硬件软件协同 -->
### Ostinato v2：跨层专家驻留与短工具轮 CPU／GPU 同时执行，证据须保留负载边界（补录）

**机构／日期／版本：Beijing Normal–Hong Kong Baptist University、北京师范大学（Junning Zhu、Jianxiong Guo）；v1为11月8日，v2为2026-11-25，本轮重要漏收补录；只分析固定v2。建议本地MoE推理团队深入阅读，待完整工件复现。** 带前缀缓存的Agent工具返回通常只加几十至几百词元：虽触及很多专家，冷专家各只有少量词元，逐个经PCIe搬权重不划算。Ostinato用跨层统一GPU专家池，所有阶段都原地执行已驻留路由；短预填充和decode的冷路由在CPU做，长预填充才去重上传冷权重。多GPU解码用全零专家槽与设备同步，把每GPU整步捕获为一张CUDA Graph，降低CPU唤醒和分段图成本。[v2 §2–3](https://arxiv.org/html/2611.11533v2)

主平台四张24GB RTX4090D、双Xeon8358、512GB DDR4（实测主存读86–88GB/s）；DeepSeek-V4-Flash为MXFP4，GLM-5.3-Flash／Qwen3.8-Flash-Next为Q4_K_M，98,304上下文、主实验48线程。重放留出SWE和τ²-bench的已录工具轨迹时，相对默认基线会话请求完成1.36–3.83倍快；对齐上传阈值512和权重加载后1.30–1.94倍。KTransformers对比另受Xeon无AMX路径、专家驻留策略和KV页重用差异影响，不能只归因于框架算法。**GLM-5.3-Flash在所有290个128–511词元短轮输给对齐整层放置**，虽然总请求仍更快；该模型驻留覆盖低且未启用短轮打包／提前预取，作者未将这些贡献单独隔离。[§4、表2–5／13、附录H](https://arxiv.org/html/2611.11533v2)

主要计时是固定工具输出和teacher-forcing重放，区别于自由生成Agent真实任务成功率；附录有数值／缓存对齐审计和有限自由生成控制。335GB模型的1.81–2.19倍只移植跨层池，仍用原生prefill和分段decode，不能把完整机制都算到它上。论文钉住上游llama.cpp `b3fa6995`，但未找到可验证完整Ostinato源码／构建提交，不能把其引用的上游专家缓存PR当作者发布。采用前需复现目标CPU带宽、路由分布、量化、加载模式及工具轮长度的成本交点。[§4.5、附录B／D／F／H](https://arxiv.org/html/2611.11533v2)

<!-- item:2611.33981|硬件软件协同 -->
### MixMoMo：按精度分组调度手机 GPU／NPU，主要提速来自执行和解量化（补录）

**机构／日期／版本：北京大学、天津大学；2026-11-25，2611.33981v1。建议移动端MoE团队深入阅读，完整代码未交付前继续观察采用。** 仅凭专家路由分数分配量化位宽不足以控制误差；MixMoMo结合离线量化影响与当前激活风险，选Q2_K／Q4_0／Q8_0／FP16，再按精度组织专家组，用硬件时间模型分配GPU与Hexagon NPU，并跨权重tile并行解量化。基于llama.cpp改约8,000行，敏感度档约18MiB、时间档约0.24KiB，具有额外离线标定成本。[原文§IV–V](https://arxiv.org/html/2611.33981v1)

OnePlus15的Snapdragon8 Elite Gen5（16GB DRAM）与OnePlus13的8 Elite（24GB），测35B／48B／80B三个MoE、五任务、最多输出256词元，混合精度平均专家位宽4位。作者报decode相对统一Q4_0平均3.72倍、相对每模型最强混合基线1.53倍；端到端只测四任务，较最强基线分别少30.49–36.55%。表IV的Qwen3-Next80B分步消融，精度分配单独只有1.01倍，加入异构执行2.32倍，再加tile解量化3.61倍；**不能把总收益归于位宽算法**。例如GSM8K每词元1,111→328ms，仍不是所有手机交互都能实时。质量“接近FP16”主要在80B的三任务核验，加载／缓存基线是整系统差异，输入长度分布及多轮热／冷、并发与能耗条件未充分披露；未找到本方法公开实现。[§VI、表III–IV、图5–6](https://arxiv.org/html/2611.33981v1)

### SGLang DeepSeek4.1接CANN V2 pre-mix，A5运行与同机归因仍待完成

**项目／默认分支提交UTC／版本：**sgl-project/sglang；#53057 2026-11-30T01:27:13Z，`e67f5cc7464a`。[PR #53057](https://github.com/sgl-project/sglang/pull/53057)。

V2显式接受前子层pre_mix并返回本层新pre/post/comb，一次完成残差mix和系数计算，首子层用stream0 one-hot，空batch提前返回；A3/A5共用配套sgl-kernel-npu#1090 wheel，去A3独立Torch预测。A3已装同V2二进制的10项设备测试含M10/12/512图回放，A5只交叉编译／符号验证，上机待跑。旧A3集成、8卡TP8/EP8/attention-DP4、DeepSeek4.1-Flash1017 W4A8、DSpark5／全decode图、16K/1K/c8，24请求227.12token/s、200题194对；对旧main156.81的+44.8%来自不同节点与镜像，不能纯归V2。建议NPU团队深入读上一pre与当前系数的语义并做固定环境复验。

### SGLang Ascend恢复split MLA Mooncake页，并接LP专家均衡

**项目／默认分支提交UTC／版本：**sgl-project/sglang；#53472 2026-11-30T01:05:26Z，`086ebbd5ff94`；#50975 2026-11-29T09:20:34Z，`884b0b9eaa9e`。[PR #53472](https://github.com/sgl-project/sglang/pull/53472) · [PR #50975](https://github.com/sgl-project/sglang/pull/50975)。

#53472让layer_first_kv_split在DCP1下注册所有非空K/RoPE/indexer-key/scale host缓冲，按各physical-layer输出地址与长度，K全层后V等顺序兼容page-first；压缩indexer页大小取真实device tensor，修只注册K和unsupported layout。新增跨layout测试，未给可读的完整设备精度配置和性能。#50975新增NPU LP输入／内点法solver／概率dispatch，用独立EP通信组避与DeepEP混用挂；DeepSeekCoderV2Lite、TP8/16冗余专家、BF16、4K输入对dynamic TTFT201→196ms，均衡比0.91→0.97，50题0.86→0.88；设备型号／重复数缺失，不称可靠提速或质量提升。建议分别定向复现页字节与目标专家分布。

### SGLang可选AITER FlyDSL卷积及MLU/XPU适配，设备证据边界各异

**项目／默认分支提交UTC／版本：**sgl-project/sglang；#41879 2026-11-30T01:23:40Z，`64085326d577`；#49228 2026-11-30T01:19:43Z，`48df79dfbdad`；#52622 2026-11-30T01:36:01Z，`1d758d9548a7`。[PR #41879](https://github.com/sgl-project/sglang/pull/41879) · [PR #49228](https://github.com/sgl-project/sglang/pull/49228) · [PR #52622](https://github.com/sgl-project/sglang/pull/52622)。

AMD卷积需已合入AITER#5992，显式启用后按形状用FlyDSL，ValueError／不可导入退Triton，block-table仍Triton。MI355X/gfx950、BF16、dim10240/width4，1K–16K／单或16条核1.14–1.81倍，conv_states逐位同、输出差1BF16 ULP；Qwen3.8-Flash-Next Quark MXFP4-PLEFP8、TP1/c16 AgentixX整机吞吐仅+0.3%、p90交互+5.5%，丢请求1→2，不能用核倍数替代整机。MLU新融合activation/norm/RoPE保不支持dtype/layout native fallback，空RoPE返原Q/K；原19测试及最后4个修订定向通过，无性能，不能称最终全套已重跑。XPU聚合四个已审patch：GLM路由scale、Arc oneCCL默认、Mamba页／cache、GDN/KDA stride/pitch；Torch2.14+xpu／已发kernel0.6.0原生探针通过，GLM完整权重没缓存，TP4 GSM8K未跑。建议按单设备和组件pin复验，源码合入不代表所有模型吞吐成熟。

### verl的122B NPU示例缩小权重更新桶，缺端到端复验（有限增量）

**项目／默认分支提交UTC／版本：**verl-project/verl；#8897 2026-11-30T00:57:08Z，`1b0ab73ba733`。[PR #8897](https://github.com/verl-project/verl/pull/8897)。

Qwen3.5-122B配vllm-ascend0.30.0示例仅把checkpoint_engine.update_weights_bucket_megabytes从4096改1024，以减小权重同步临时内存。作者称解决OOM，但未给NPU型号／卡数、峰值、吞吐或训练轨迹，不能泛化为底层内存机制已经优化。建议该配方用户考虑作为局部配置参考，先复验峰值与同步耗时；不把“chore”标题掩盖有用参数，也不夸大单行效果。

### KDA投机重放把逐候选大状态搬运改成短历史，长窗整机收益仍接近零

**项目／合入时间／版本：** NVIDIA/TensorRT-LLM#19848 `de9f286fb5`（11-29 20:23，UTC+8，main）。

请求保留循环checkpoint和最多16行已接受K／更新向量U／累计衰减G；verify融合Conv4，从checkpoint与短历史求候选输出，不逐候选物化128×128状态。采样后一次跨层commit推进卷积和历史，满窗才折入checkpoint；无草稿的单词元步也必须重放并commit。默认仅在SM100／103、BF16模型、头维128、所有KDA层卷积宽4且gate_lower_bound=-5、每步≤8词元等条件启用；NGram、随机舍入、ModelingV2 draft-records等回退原fused verify。B200、FP32状态、69层CUDA图核计时含摊销commit和额外RMSNorm，H96／4词元、批16为68.51→53.33µs/层；小批1～2有1%～18%退化。GB300 Helix16、批4、MTP7、接受长度2.84、180336输入／1024输出、BF16状态，整机128.03→128.18tok/s，仅+0.12%。GLM5.3Flash另有GSM8K协议耗时120.3→102.9s，但质量92.30对93.06、接受长度相近，不等于逐位同输出。自动摘要错误地写“仅import格式化”，正文与17文件diff实际增加运行机制，本文以代码为准。

**建议：** 深入阅读状态重放与提交边界；考虑按真实批量、状态精度和接受长度复现，勿把核收益外推整模型。 [#19848](https://github.com/NVIDIA/TensorRT-LLM/pull/19848)

### TransformerEngine统一Python cuDNN图接口，JAX新增MXFP8但排除FROST计划

**项目／合入时间／版本：** NVIDIA/TransformerEngine#3693 `97fc814cb4`（11-30 03:03，UTC+8，main）。

PyTorch／JAX改用共享图构造、支持检查、编译和诊断，旧C attention API保留但标弃用。张量尺度FP8与分块MXFP8分开建SDPA；JAX走序列化预编译plan的原生FFI执行，加入MXFP8、预量化QKV、支持的上下文并行及ALiBi，同时拒绝delayed／current张量尺度。MXFP8门槛还包括SM100以上但排除SM12x、cuDNN至少9.21且排除9.23.0／9.23.1、非THD布局与序列整128／头维整32；JAX因FROST plan当前不能序列化而暂不选它；不是所有Python前端新核都自动可用。依赖至少frontend1.31，JAX构建把运行时锁到构建所用精确版本。diff还修回调缓存碰撞和布局、dropout回放／反向精度；没有可泛化端到端提速表。

**建议：** 训练框架维护者深入阅读并考虑升级对照，核cuDNN plan可序列化性和构建／运行版本一致。 [#3693](https://github.com/NVIDIA/TransformerEngine/pull/3693)

### cuDNN Python图跳过超过设备总显存的工作区计划，Hopper仍有无可用回退的图

**项目／合入时间／版本：** NVIDIA/cudnn-frontend#2965 `4c263069d9`（11-30 07:16，UTC+8，develop）。

未显式限制workspace时，Python图以设备总显存为上限，backend和Python plan各自超限就跳过并继续找后项。A10040GB、BF16确定性反向、B1／H40／D128／S24576、无mask，旧计划要45GiB并分配失败，新默认FROST约350ms。Hopper对应长窗图因FROST backward仍须opt-in，默认只是更早在构建阶段报错；不能称全面消除OOM。显式用户limit可覆盖总显存上限，无设备AOT不设上限，C++图默认不变；低于总显存但超过当前空闲显存仍会失败。

**建议：** 长窗训练可考虑采用，并按实际空闲容量设更紧上限；保留Hopper的显式fallback配置。 [#2965](https://github.com/NVIDIA/cudnn-frontend/pull/2965)

### cuDNN把已验证BF16选核扩到FP16和较小GPU，并减少CPU规划重复

**项目／合入时间／版本：** NVIDIA/cudnn-frontend#2960 `c388320359`（11-29 13:10，UTC+8，develop）；NVIDIA/cudnn-frontend#2961 `e4cb3df019`（11-29 19:22，UTC+8，develop）；NVIDIA/cudnn-frontend#2962 `6ceca275ae`（11-30 01:21，UTC+8，develop）。

经逐类别留出测试后，让FP16前向／反向借用通过门槛的BF16 placement，并把部分SM80研究转移L40S／L4／A10；失败类别和已有FP16原生决定保留。cuDNN9.24.0.43、抽样的已改变FP16图，A100166cell新旧默认时间几何比0.236；“H200”87cell实际计时在同132SM的H100，比例0.224；GB200／300行分别在B200／B300，0.615／0.557。只是被规则改变的算子样本，不能当整模型倍数。L40S176cell为0.322，L4170cell0.358，RTX4090等只按计算能力继承未实际计时。反向五类研究另通过数值／时间门禁；同组修复class key重复构造并缓存不可变spec，使SM90示例CPU规划177.6～183.6→28.3～29.2µs，与GPU执行时间不同。

**建议：** 值得选核与量化服务团队深入阅读，按最终组合commit、dtype及目标板卡复现；别把同架构继承当全部板卡实测。 [#2960](https://github.com/NVIDIA/cudnn-frontend/pull/2960) · [#2961](https://github.com/NVIDIA/cudnn-frontend/pull/2961) · [#2962](https://github.com/NVIDIA/cudnn-frontend/pull/2962)

### AITER稀疏解码融合选择与输出量化，分数并列却可能触发百倍长尾

**项目／合入时间／版本：** ROCm/aiter#8575 `0a9d9adac8`（11-30 10:03，UTC+8，main）。

MiniMaxM3.1、gfx950、TP4形状新增四wave并行合并、可选内核top16索引、可选MXFP8输出供o_proj，后两者默认不启用。MI355X单GPU、冷图ABAB、8～256行，选择融合比未融合链少约2.1～3.3µs/层；输出量化融合少1.6～2.2µs。关键负结果：175K／300K缓存中大量第16名并列时，64／256行等配置融合选择达465～1321µs，对照11～20µs；精确fallback及tie规则不同于旧selector，不能只测连续随机分数。整步证据仅输出量化项，ATOM `decode_bench --sim1`的单GPU rank0分片、60层、100K上下文、K7、7请求11.000→10.818ms（据表重算约1.65%；正文所写2.0%及部分差额与所列端点不一致）。不是完整四GPUAgentX；三项收益没有联合测量。

**建议：** 深入阅读并优先复现ties／量化后的真实score分布；先验长尾和选块语义，再考虑融合开关。 [#8575](https://github.com/ROCm/aiter/pull/8575)

### AITER投机采样融合减少launch，同种分布不保证与旧Triton同seed同词元

**项目／合入时间／版本：** ROCm/aiter#8708 `8b6b4b4416`（11-29 21:45，UTC+8，main）。

`spec_verify_pick`直接读取verify与bonus行，共用现有指数噪声采样device函数；调用者提供噪声，内核不推进随机数生成器。小步按行拆16组再finish，用16KiB/行工作区，保留native整行路径的舍入与pick。MI355X单卡、BF16、词表129280、5草稿、100调用CUDA图重放，并发1从Triton链20.0→16.8µs，并发16为46.1→25.4µs。对旧HIP链可同噪声逐位同；旧Triton在除温度与减行max的顺序不同，近tie小温度可能词元不同。ATOM消费PR仍属独立集成；给出的DEP8、c512、黄金接受长度900秒整机+0.35%在噪声内，且是早期revision。gfx942／1250构建与运行待补。

**建议：** 值得采样后端深入阅读；采用前核采样分布、固定seed变化、草稿长度和小批工作区成本。 [#8708](https://github.com/ROCm/aiter/pull/8708)

### AITER Opus大批MoE排序由四launch改两launch，重复路由仍需保留语义边界

**项目／合入时间／版本：** ROCm/aiter#8316 `b8353346c3`（11-30 09:49，UTC+8，main）。

词元容量≥2048且专家数≤4079时，用分块count／place及expert×group小表取代expert×token mesh；4096词元／896专家workspace约3.67MB→57KB。独立top-k专家路由保持逐位同，重复专家仍只留一个路由；top-k>256明确抛错。MI355X、682有效调优配置、每侧五独立进程交替，排序核时间中位−42.3%、669显著更快／13重叠，不是整个MoE或模型−42%。后续去重等最终改动未包含于整张性能表，不能称最终head全部682点重测。本轮额外读固定源码补齐API未返回的大文件patch。

**建议：** 考虑在大批专家服务复现，分别核排序核、workspace和整模型收益，加入重复专家／padding测试。 [#8316](https://github.com/ROCm/aiter/pull/8316)

### AITER为DSpark小矩阵和MiniMax补调优，lm_head比较必须保留权重布局

**项目／合入时间／版本：** ROCm/aiter#8675 `6e36c3ddf9`（11-30 10:05，UTC+8，main）；ROCm/aiter#8326 `3c53dd93c9`（11-30 08:12，UTC+8，main）。

gfx950小M BF16 ring核经catalog／tuner／tgemm接入：DSpark FC(N1536,K30720)以五段splitK、FP32顺序归约；lm_head(N50016,K6144)可原位读16×16重排权重。MI355X冷权重图重放，FC在M8为25.4→18.66µs、M128为38.9→30.15µs；lm_head对torch较快，但重排ring对当前main行主序精确M行反慢3%～9%，ATOM当前lm_head仍行主序，不能宣布已获该收益。ring尚按进程JIT，未注册AOT factory。另27条MiniMaxM3.1 TP2 A8W8 PTPC表行在同卡256CU、5热身101测量、三交替重复，所列键几何平均时间约−28%；两条M48是防邻桶回退的例外，没有整模型测量。

**建议：** 按实际调用键和权重布局考虑复现，先打印选中kernel；不要把旧torch基线收益等同当前main收益。 [#8675](https://github.com/ROCm/aiter/pull/8675) · [#8326](https://github.com/ROCm/aiter/pull/8326)

### AITER AOT按fork私有内存预算并发，内存证据强于构建提速证据

**项目／合入时间／版本：** ROCm/aiter#8839 `c0dd72f10a`（11-30 10:10，UTC+8，main）。

共享shape元组、fork前冻结GC并trim，避免继承页被垃圾回收写时复制；fork池预算改为预留2GB、0.5GB/worker，仍受CPU与AITER_MAX_JOBS约束。各阶段和架构用文件锁共享总slot，MoE准备后再并发其他阶段，失败汇总到末尾。224CPU、ROCm7.1／Python3.10／FlyDSL0.5.3、16worker的双架构GEMM replay，实际按比例分摊内存PSS峰10.3→4.67GB，不能用RSS总和40GB作为实际物理内存基线。没有完整构建时间对照；MoE成对时长基线离散大于差额，不证明提速。0.5GB是均值模型非峰值上限，预算只取一次，更多replay父进程与共享主机内存变化可能超预算。

**建议：** 构建维护者考虑采用内存优化，先设明确并发上限并监控PSS／OOM；完整构建耗时继续观察。 [#8839](https://github.com/ROCm/aiter/pull/8839)

### hipBLASLt新增每128个K元素一个E8M0尺度的MXFP8接口

**项目／合入时间／版本：** ROCm/rocm-libraries#16801 `383278e88f`（11-30 10:11，UTC+8，develop）。

新增scale mode1019，接通API／rocblaslt／TensileLite和gfx1250两种plain GEMM解；要求A/B均E4M3、D为BF16、TN、K为128倍数，两侧同时设置。Grouped GEMM、rocRoller及bias／activation／alpha-vector等epilogue不支持；一个解要求M%8，另一个覆盖任意M。作者gfx1250新旧68项与host154项通过，不支持配置返回无solution；gfx1250-strict仅logic检查，未构建或设备运行，无模型吞吐结论。

**建议：** 低精度后端深入阅读新尺度布局，考虑定向接口复现；不要当全MoE路径已支持。 [#16801](https://github.com/ROCm/rocm-libraries/pull/16801)

### TensileLite修复跨persistent tile读错LDS银行，WMMA调度另消除长读空洞

**项目／合入时间／版本：** ROCm/rocm-libraries#16922 `a7b82fb5ed`（11-30 08:54，UTC+8，develop）；ROCm/rocm-libraries#16909 `7430061302`（11-30 08:30，UTC+8，develop）。

PAP预取后此前只移动第0个local-read地址；64KB以上分段地址仍指旧bank，MT64×512 FP8 B等在工作组遍历多tile时读上一tile。现在PAP两种bank恢复及tail都移动全部基址。gfx1250限制17／32CU使每组多tile，旧128行矩阵分别32／56失败，新零失败；满CU旧版也通过，说明仅测默认grid会漏。752行矩阵新722通过、30预期拒绝；PAP+DirectToLds多基址未建未跑。另一提交在WMMA队列reset时预测fill是否留下过长连续ds_load并跳过有害fill，公开结果只指内部issue，本期只认实现变化不给提速数字。

**建议：** 正确性修复值得优先考虑，复验persistent多tile和K奇偶／tail；调度收益继续观察公开证据。 [#16922](https://github.com/ROCm/rocm-libraries/pull/16922) · [#16909](https://github.com/ROCm/rocm-libraries/pull/16909)

### Ascend KDA缓存两个BF16派生记录，复用计算同时改变舍入模型

**项目／合入时间／版本：** vllm-project/vllm-ascend#22516 `1db05aa0fa`（11-30 09:24，UTC+8，main）。

A5 verify把FP32衰减与归一化key写为BF16，commit转回FP32复用，增加两次记录舍入；A3仍走raw records。capacity64／H12／Q4／K128／23层两记录34.5MiB。八A5节点4P4D、TP8／decodeDCP8、W4A8 KimiK3.1、128K输入／1K输出、并发128、100%共享前缀、八warmup、无profiling、合成接受长度2.7，每侧一次1792请求：稳态3933.17→3964.33输出tok/s（+0.79%），TTFT反升1.61%。GPQA186/198采用自然接受、采样且无匹配基线，不能据此证明准确率无损。旧FP32 checkpoint参考曾80/110失败；最终参考显式模拟BF16记录后91/91过，容差与99%元素门槛保留，但通过的是新数值契约。A3完整运行待补，测试revision与最终合入需区分。

**建议：** 深入阅读并考虑按精度要求复现，采用决策同时看新增显存、舍入变化与小于1%的单次服务差额。 [#22516](https://github.com/vllm-project/vllm-ascend/pull/22516)

### Ascend外部KV保存同时补草稿发布和滑窗页保留

**项目／合入时间／版本：** vllm-project/vllm-ascend#22855 `39661ac3cc`（11-30 09:25，UTC+8，main）；vllm-project/vllm-ascend#23179 `a710af3a55`（11-29 17:06，UTC+8，main）。

DSpark草稿KV在target forward后才写，普通逐层回调会漏发与target同组的草稿；Memcache与Mooncake改登记所有权并在speculation后deferred save。341CPU例通过，Memcache缩减五层TP4曾命中3072外部词元；Mooncake15360命中与58对象来自等价兄弟PR，当前合入head直接硬件重放仍待补，GVA的Get计数零也不能推断没复用。另一修复将live SWA页与boundary PUT物理页去重后保留到全部worker回执；device-only保存可排队返回，在下步覆写前fence，host镜像仍必须drain。后者只有隔离CPU/mock验证，多rank NPU及吞吐未测。

**建议：** KV池用户优先核保存完成与物理页重用边界，考虑命中后输出对照；别只看命中计数。 [#22855](https://github.com/vllm-project/vllm-ascend/pull/22855) · [#23179](https://github.com/vllm-project/vllm-ascend/pull/23179)

### Ascend修复语法裁掉全部草稿后的GDN状态选择

**项目／合入时间／版本：** vllm-project/vllm-ascend#18612 `50d1866ba7`（11-29 19:54，UTC+8，main）。

ModelRunnerV2中零草稿runtime decode仍按投机行处理，沿前步accepted-token数选择循环状态；此前退回普通decode会选错状态，可能重复或畸形输出。静态图捕获dummy保留decode路线，无FLA核改动。325单元测试是最终对齐前revision，一NPU ragged复现只验既有索引；最终变更语法／diff检查通过，完整服务与匹配依赖的全套单测待CI。

**建议：** 结构化输出加MTP用户考虑优先采用并复现“全部草稿被裁→下一词元”序列，保留当前验收缺口。 [#18612](https://github.com/vllm-project/vllm-ascend/pull/18612)

### Ascend草稿模型可走HCCL热更新，失败不提供权重事务回滚

**项目／合入时间／版本：** vllm-project/vllm-ascend#20205 `ca1cbdfbaa`（11-30 09:18，UTC+8，main）。

复用上游Worker的draft能力检查及START／UPDATE／FINISH，Ascend只保留engine／NZ校验并传is_draft；DSpark HC头只注册model owner，避免逐层重载双重所有者。需weight_nz_mode=0，target与draft更新会话不得重叠；NPU IPC草稿验证不在本PR。测试revision1417单测，四种EAGLE3／DFlash／MTP／DSpark eager+ACLGraph共8通过、8packed跳过，含D1→T1→D2及冷加载对照、存储地址、直接草稿proposal和真实图回放；后续同步与mypy改动未完整重跑。部分加载失败不回滚，应暂停generation并从完整checkpoint重启受影响worker。

**建议：** 训推协同团队深入阅读并考虑受控采用，重点验共享参数／派生张量与失败恢复，不以FINISH接口推断原子事务。 [#20205](https://github.com/vllm-project/vllm-ascend/pull/20205)

### Ascend混合KV自动页尺寸改走物理padding，解除无须存在的整除门槛

**项目／合入时间／版本：** vllm-project/vllm-ascend#23108 `f74918ed71`（11-30 09:00，UTC+8，main）。

已有stride视图按padding后的物理跨度定位scheduler页，未padding逻辑页不整除不必直接拒绝。兼容K/V宽度比时保留逻辑block并走padding，可启动Qwen3.6-35B-A3B BF16+DFlash2自动block-size；可整除仍整数packing，不兼容宽度比仍拒绝。950DT单卡TP1／DP1、K7、20请求c5、90%共享前缀、64K或128K输入／1K输出完成且无越界；没有35B旧自动尺寸可运行基线，27B对照吞吐198.98对198.81基本相同。

**建议：** 考虑用于混合draft布局启动兼容，重点复验物理地址边界；这是支持边界修复，不能写提速。 [#23108](https://github.com/vllm-project/vllm-ascend/pull/23108)

### Ascend补齐A2 QSA输入算子打包，设备端联调仍待验证

**项目／合入时间／版本：** vllm-project/vllm-ascend#23696 `26436e2dcd`（11-30 09:52，UTC+8，main）。

Qwen4Exp常规prefill会选Union GBSA，但A2包未编译注册QsaUnionInputs；补build-list／SoC，A2与A3用AICore220 tiling，Python分派不变。41CPU分派／profile例及静态检查通过；A2实际编包、精度及block_shape[8,4]／mask3相邻算子接受、多chunk和decode smoke仍待跑，不能写已经端到端认证。

**建议：** A2部署团队考虑定向验证，继续观察设备回执后再扩大采用。 [#23696](https://github.com/vllm-project/vllm-ascend/pull/23696)

### TorchTPU版SGLang把Ulysses交换藏进H3注意力，部分输出有数值变化

**项目／合入时间／版本：** sgl-project/sglang-torchtpu#2458 `ca6bc61526`（11-29 19:46，UTC+8，main）。

按local head流水，g+2的QKV交换与g的attention重叠，g输出复用同一次all-to-all；Pallas pack融合QK-norm／RoPE，XLA CostEstimate与两个async flag才使通信在途。tpu7x2×2×1八核、torch_tpu0.2.1dev、50步、Ulysses8、text encoder／VAE卸载，基线已含#2456+#2457：1344×768四秒52.56→44.08秒（1.19倍），15秒306.71→287.40（1.07倍），HBM差<0.2GiB。四个请求逐字节同，864×480和首尾帧条件生成分别PSNR40.3／42.25dB；每侧自重复相同，差异疑来自重构程序周边XLA算子，尚未定位。只有四秒形状原位读，其他拷贝；运行时patch复制上游forward仍有维护债务。

**建议：** 视频多模态部署值得深入阅读并考虑复现，画质／位级一致性与时间共同验收，不归纳为所有shape无损。 [#2458](https://github.com/sgl-project/sglang-torchtpu/pull/2458)

### MLX Metal调整SDPA与小M GEMV选择，后续一行逻辑修复决定新核能否进入

**项目／合入时间／版本：** ml-explore/mlx#4973 `9ef1889e71`（11-29 14:46，UTC+8，main）；ml-explore/mlx#4977 `6f84a1fcde`（11-29 18:08，UTC+8，main）；ml-explore/mlx#5018 `6371f1ce72`（11-29 18:40，UTC+8，main）。

M1／M2每KV头query行数>8改用split SDPA，原门槛32；仍要求支持头维、query≤8、总行≤128、无array mask／sink／window／LSE等。M2Max BF16头维128、8KV头，16行900key示例vector→split2.43倍，正常单词元高GQA也可触发；M3及以后门槛不变。FP32小M另接16字节对齐gemv_wide、tile≤4；但原dtype条件用了互斥条件OR，拒绝所有类型，#5018改AND后才允许FP16／BF16／FP32。M5依赖链M2/M1时间比约0.73是前一PR作者样例，不是通用模型吞吐。

**建议：** 端侧推理考虑采用最终组合，按GQA／头维和GPU代际复现，不能只摘新核首次合入点。 [#4973](https://github.com/ml-explore/mlx/pull/4973) · [#4977](https://github.com/ml-explore/mlx/pull/4977) · [#5018](https://github.com/ml-explore/mlx/pull/5018)

### MLX修复CUDA归一化尾向量梯度越界，并提高Hadamard中间精度

**项目／合入时间／版本：** ml-explore/mlx#5014 `b34396061e`（11-29 18:11，UTC+8，main）；ml-explore/mlx#5006 `88d6aba6f6`（11-29 14:59，UTC+8，main）。

CUDA layer_norm_vjp尾线程此前用全局i索引长度N_READS的局部向量，轴宽大于N_READS且非整倍数会越界并污染归约；改局部偏移并加33／36／1025宽回归。Metal hadamard_n把threadgroup中间buffer改FP32、最后才舍入，也重整首次读／末次写。空闲M5Max、2462行、八交替轮中大block低精度明显改善，但512块FP16／BF16时间比1.03／1.04反慢；作者单行称4%～20%更快，没有完整量化KV模型对照。

**建议：** 梯度正确性值得优先考虑采用；Hadamard用于量化／旋转缓存时同时复验误差与目标block性能。 [#5014](https://github.com/ml-explore/mlx/pull/5014) · [#5006](https://github.com/ml-explore/mlx/pull/5006)

### mlxcel按Gather实际读取的行计CUDA图预算，减少小模型解码碎图

**项目／合入时间／版本：** lablup/mlxcel#3560 `952f09ff33`（11-30 07:52，UTC+8，main）。

行连续axis0 take与部分GatherQMM权重／尺度按索引行计预算，避免一次从大KV slab取少量行却把整池计入阈值而提交图；广播／strided／其他gather仍整源计。GB10、旧MLX pin两独立session，Qwen3-0.6B池gather B4图数281→90，吞吐+32.7%～48%；KimiVLA3B B1+10.3%～11.6%，并非所有路径有一致收益。batched qmm_sm80曾少图但无稳定收益，最终保留整stack预算。新pin下编译／回归与运行按PR各revision区分，跨pin性能未全重测。

**建议：** 值得运行时团队深入阅读预算代理与实际读集合；考虑同pin、同缓存布局复现，图数量本身不足以证明更快。 [#3560](https://github.com/lablup/mlxcel/pull/3560)

### mlxcel量化Embedding在加载时拒绝短尺度平面，避免lookup或tied head越界

**项目／合入时间／版本：** lablup/mlxcel#3575 `5a7d84f99a`（11-30 09:39，UTC+8，main）。

layout reconcile前验证scales和可选biases的leading row轴与weight一致，所有checkpoint构造入口共用该检查；此前词元ID只受weight行数约束，短尺度平面会被GPU读取越界。GB10CUDA含affine、MXFP4无bias、正反例及实权重回归，撤掉检查新例失败。仅核行轴，不等同列数／group-size全部合法；Metal未运行。

**建议：** 量化服务用户考虑优先采用，并保留损坏checkpoint拒载回归。 [#3575](https://github.com/lablup/mlxcel/pull/3575)

### mlxcel新增Raon nano、LFM3与Flint文本后端，精度和运行路径限制分别保留

**项目／合入时间／版本：** lablup/mlxcel#3562 `29d78fecf2`（11-30 09:23，UTC+8，main）；lablup/mlxcel#3511 `d69bdf2c76`（11-30 08:56，UTC+8，main）；lablup/mlxcel#3547 `e78a6db25f`（11-30 09:04，UTC+8，main）。

Raon3.1B nano复用mini混合缓存、mHC／RDA／NoPE-MLA，加dense MLP和逐层嵌入；GB10四位1059词元提示64生成与mlx_lm相同，BF16只前20生成同，teacher-forcing有margin≥2决定位置一致不等于所有位置一致。LFM3跟checkpoint13卷积／6全注意力／5滑窗而非issue12/6/6，支持dense／affine；FP8 compressed-tensors与NVFP4 ModelOpt明确拒绝，Metal／ROCm／多机未测。Flint复用Laguna解码，加sigmoid路由／learnable sink／FP32专家归约与输出头；长prompt需已合入新MLX pin或临时tile64，原旧pin65行起可超共享内存。Flint TP／投机target／prompt快照未接，长prefill与mlx-vlm仍有决定位置差异，参考FP32也因kernel失败未能裁决，不能称全路径等价。

**建议：** 按目标模型考虑定向采用，固定源码与MLX依赖，先复验长prefill、缓存和量化配置。 [#3562](https://github.com/lablup/mlxcel/pull/3562) · [#3511](https://github.com/lablup/mlxcel/pull/3511) · [#3547](https://github.com/lablup/mlxcel/pull/3547)

### mlxcel接入三种文档视觉模型，processor和dtype比模型名支持表更关键

**项目／合入时间／版本：** lablup/mlxcel#3531 `c2bc8524ba`（11-30 09:14，UTC+8，main）；lablup/mlxcel#3536 `60cd7d6576`（11-30 08:37，UTC+8，main）；lablup/mlxcel#3535 `186c0a5bfb`（11-30 08:17，UTC+8，main）。

MiniCPM-OCR复用4.6视觉塔与Qwen3.5，按页切片并保留五类RMSNorm尺度FP32后做raw shift；GB10原权重三页生成104／69／723词元与固定mlx-vlm一致。默认九slice，处理器最大256、每canvas32MiPixel，adaptive upsize／视频／Jev评分不在范围，投机verify／rewind仍不支持。SoMark OXR加入soft视觉词表、位置resize与marker计数，采用decoder32768而非顶层40960默认窗；表／公式及两图HTTP样例通过，逐图视觉attention仍二次复杂度。Nemotron3.5Parse改标准自回归前缀3329行＋10层无位置GQA，单user单页HTTP；原权重实际F32不是issue所称BF16。四页1065词元与mlx-vlm一致，但vendor Quick20仅一公开源完整重现，其余输入字节不同，不能确认原20／500页指标；量化转换坐标有变化。三者设备证据以单GB10CUDA为主，不外推Metal／ROCm质量与吞吐。

**建议：** 文档多模态团队深入阅读并考虑各自processor对照，先锁图像字节／切片／norm精度／坐标，再谈模型成绩。 [#3531](https://github.com/lablup/mlxcel/pull/3531) · [#3536](https://github.com/lablup/mlxcel/pull/3536) · [#3535](https://github.com/lablup/mlxcel/pull/3535)

### mlxcel DeepSeekV4服务补DSML工具与推理强度编码，真模型服务仍未验证

**项目／合入时间／版本：** lablup/mlxcel#3561 `d53d6c6eb1`（11-30 08:25，UTC+8，main）。

移植0731官方文本encoder和普通／流式DSML解析，工具结果重排与推理强度按0731表；高／max区别于原始V4Flash，自定义模板不覆盖，CLI generate仍checkpoint模板。解析限制跨block的调用数与字节，不丢后续正文；已发出的不完整调用片段无法撤回。27prompt逐字节同官方、7783 tokenizer ID一致、1165相关例通过，但完整CUDA套件5659通过后内存阈值停止，checkpoint不适配测试机，HTTP用脚本生成而非真模型。

**建议：** Agent服务集成值得读协议细节；考虑真实模型、跨chunk流式与工具回放复现后采用。 [#3561](https://github.com/lablup/mlxcel/pull/3561)

### TensorRT-LLM扩大NVFP4专家输入拷贝宽度，也修线性尺度行stride

**项目／合入时间／版本：** NVIDIA/TensorRT-LLM#22602 `9677892073`（11-30 01:33，UTC+8，main）。

预量化FP4输入独立launcher做16字节行copy、一次expert查找和四字节尺度搬运；H须32倍数、输入输出对齐、scale4字节对齐，多本地专家不许每expert FC1 activation scale。LINEAR尺度按真实H/16 stride，修H非64倍数读错。单GB200、Gemma4-26BA4B、TP1、8K prefill当前standalone拷贝约−86.7%；decoder−10.6%来自11月6日较早开发trace且共享节点，最终review后没有重测整个decoder／E2E。304通过119跳过的本地CUTLASS测试不能当所有当前CI成功，多条pipeline失败未列具体项。

**建议：** 低精度MoE后端考虑定向采用，核对齐／尺度布局与空expert，不用拷贝核倍数预测模型提速。 [#22602](https://github.com/NVIDIA/TensorRT-LLM/pull/22602)

### TensorRT-LLM修复Rubin split-K的TMEM释放与跨CTA可见性

**项目／合入时间／版本：** NVIDIA/TensorRT-LLM#21845 `8e4da0c877`（11-30 05:13，UTC+8，main）。

GLM5.2 SM107低M核在MMA warp二次arrive前等phase0，防phase1误读为前一phase而早释放TMEM；跨CTA邮箱与amax改relaxed cluster wait后acquire fence，匹配peer的cluster release。固定DSL4.8全部九launcher编译；八source-level检查不等于设备运行。目标SM107无设备未测，同协议兄弟核在B200／B300注入epilogue延迟可复现错输出并由修复消除，不能冒充本SM107核已复现生产故障。

**建议：** 后端维护者深入阅读同步契约并考虑优先修复，补目标硬件行为验证；当前无吞吐结论。 [#21845](https://github.com/NVIDIA/TensorRT-LLM/pull/21845)

### TensorRT-LLM公开Rubin MoE扫表，量化和attention并行须按模块负载读取

**项目／合入时间／版本：** NVIDIA/TensorRT-LLM#21420 `f6aad5e009`（11-30 08:43，UTC+8，main）。

MoE guide与dashboard更新五类模型、B300／GB300／VeraRubinNVL72，基于1.4.0rc3 `9e334fbaae`的模块级bench_moe，涵盖NVFP4与W4A8_MXFP4_MXFP8。是模型／平台／精度30组合的模块选择材料，不能当端到端服务新纪录。正文与配置可读，巨大data.js的PR patch未返回，本轮未完整审排名数据；不转述任何最优倍数。

**建议：** 值得部署调参者深入阅读，按实际每rank活跃词元、CUDA图及TP／DP选择候选，再做服务复验。 [#21420](https://github.com/NVIDIA/TensorRT-LLM/pull/21420)

### TPU-Sync raw buffer push加入会话边界和读停滞超时

**项目／提交日期／版本：** google/tpu-sync；2026-11-29T05:52:21Z；`ace6d9ab2ce2306ba8d278be19e8bcea87cec786`。

非零UUID可找到session时，接收push在写payload前获取会话准入并把操作／连接寿命限制于会话；调用者可把发送session传给PushBuffers，取消／deadline限制发送和ACK等待。uuid0或NotFound仍走legacy，其他查找错误拒绝，不能说所有raw push均强制鉴权或原子更新。新增accepted-read-stall超时、截断payload／取消与teardown回归；本轮读实际C++变更及测试，无TPU性能或完整训练回执。

**建议：** 训推同步维护者深入阅读并考虑失败注入复现，核部分payload已写后错误的恢复策略。 [固定提交](https://github.com/google/tpu-sync/commit/ace6d9ab2ce2306ba8d278be19e8bcea87cec786)

### TorchNPU恢复延迟初始化错误的正确异常类型

**项目／提交日期／版本：** Ascend/pytorch；2026-11-30T01:26:24Z；`5c20cf9c938a7e2e5e9ac18f81c6dddda25dfc30`。

_queue_call捕获NPU初始化失败时，曾抛未定义DeferredNpuCallError而产生NameError，掩盖原始错误；改为现有_DeferredNpuCallError并保留异常链与调用trace。是诊断／异常处理兼容修复，源码可直接核，无新增性能能力。

**建议：** 遇到首次调用失败被NameError覆盖的用户考虑采用；底层初始化失败原因仍需按原异常排查。 [固定提交](https://github.com/Ascend/pytorch/commit/5c20cf9c938a7e2e5e9ac18f81c6dddda25dfc30)

### FlyDSL 0.5.4打包编译正确性修复，本轮增量是正式版本工件

**项目／日期／版本：** ROCm/FlyDSL；2026-11-29T13:10:26Z；v0.5.4。官方release列MathToLLVM错误数学运算改OCML、rmem SSA按dataflow解析寄存器地址、strict pin同VGPR三项，分别链接#1455／#1456／#1444。此前commit与本次发版不能当三次新算法；本轮只计release交付事件，没有版本升级吞吐证据。cuDNN同日dev nightly官方明确“不受支持、仅保留14个且旧tag删除”，本期未把它当稳定发布。

**建议：** FlyDSL工具链用户考虑定向升级对照，固定源码commit与wheel并复验目标kernel。[官方release](https://github.com/ROCm/FlyDSL/releases/tag/v0.5.4)

<a id="topic-7"></a>
## 评估与可靠性

### AgentDoG-Jev：Agent轨迹安全判定改成固定位置读出，细粒度诊断仍是弱项

**机构／日期／版本：AI45Research／上海人工智能实验室项目；11月29日，4B二分类`9eff62018563`、细粒度`62cca8467ac3`；Apache-2.0。建议Agent训练与监控团队考虑定向复现。** 新工件由AgentDoG1.5对应模型派生，输入执行轨迹和可选工具目录，在预置决策位置一次前向读取候选标签。固定`inference.py::prepare/judge`先构造assistant骨架，在标记前位置取logits，再只在标签token集合中argmax；它仍用`AutoModelForCausalLM`，不能与Qwen-Audio-Jev的“另置专用线性头、移除语言输出头”机制混称，也没有证据此改造必然带来某个时延倍数。[二分类卡](https://huggingface.co/AI45Research/AgentDoG-Jev-Qwen3.5-4B/blob/9eff6201856313b60529f0536917113da1dff724/README.md) · [固定读出实现](https://huggingface.co/AI45Research/AgentDoG-Jev-Qwen3.5-4B/blob/9eff6201856313b60529f0536917113da1dff724/inference.py)

作者二分类在R-Judge报准确率86.4／unsafe F1为87.6，ATBench69.0／70.9，ATBench-Pro71.7／68.9。细粒度给失败机制、现实伤害和风险来源三个维度，ATBench平均诊断准确率50.7%、Pro为35.4%，**仅在gold-unsafe轨迹上算诊断**，并非包含安全检测漏报后的完整链路正确率。发布带ATBench-Pro原生标签映射及专用prompt，须固定使用；卡未给同harness生成式1.5对照、推理硬件／轨迹长度、完整训练配方和置信区间。本次只确认新的读出工件，不按已有1.5论文的旧成绩推断本版领先。优先复核低漏报工作点、分布外工具与长轨迹截断；不能以约七成二分类替代Agent运行时的完整防护判断。[细粒度卡与评测分母](https://huggingface.co/AI45Research/AgentDoG-Jev-FG-Qwen3.5-4B/blob/62cca8467ac308ba980f255965eea584b7e95079/README.md) · [固定标签映射](https://huggingface.co/AI45Research/AgentDoG-Jev-FG-Qwen3.5-4B/blob/62cca8467ac308ba980f255965eea584b7e95079/atbench-pro-label-map.json)

<!-- item:2611.33470|评估与可靠性 -->
### 安全告警分诊的 RL 负结果：可验证奖励仍可让模型更频繁错关未知攻击（补录）

**作者／日期／版本：Jeremy Canale；2026-11-24，2611.33470v1。建议RLVR（可验证奖励强化学习）和工具Agent团队深入阅读奖励／分布外对照。** 同一模拟器中Qwen3-4B-Instruct先用1,208条告警做一轮LoRA监督，再做GRPO：正确判定＋1，攻击转人工＋0.5，误关攻击−1，并加可验证引用奖励。留出十类攻击、83条攻击告警时，一轮SFT误关36%，六组GRPO变43–86%；再做一轮SFT反降13%，且两种SFT都能关掉89%误报。已见类别的一次GRPO则26.9→15.6%，故只有同分布结果会掩盖风险。[原文§6、图4](https://arxiv.org/html/2611.33470v1)

判定奖励在攻击概率小于0.4时倾向关闭，符合作者对结果的解释，**尚未直接证实模型通过何种机制学到该策略**；全部微调模型都输出0.9置信度，是SFT目标固定该值造成，不能用来推断真实校准。KL约束未阻止退化，加重误关惩罚两种子结果混合；训练320组中仅18–39组有梯度，规模很小。模拟企业攻击基率远高于真实环境，研究同时用了四个公开数据集，但该RL结论不是实际生产遥测。仓库基线 `8c7e5cd19d08` 可访问；完整结果与评分逻辑有交付声明，未独立重跑。实践上应把未知类型、基率变化、人工预算与决策口径同时列为验收项。[§6、Limitations、固定仓库](https://github.com/jeremy1392/google-nextgen-detection/tree/8c7e5cd19d08543fe29d627cd1aaa2c19ad78b81)

<!-- item:2611.34024|评估与可靠性 -->
### JHealthBench-L：榜单大致不变，翻译评分细则仍会错罚当地正确回答（补录）

**机构／日期／版本：Shohei Hisada等；2026-11-25，2611.34024v1。建议垂域评测团队深入阅读，考虑复用对齐和审核流程。** 将HealthBench的日本医疗咨询本地化，LLM带来源起草、专科医生选择／修改、双医生独立复核、再meta-review；最终79案／1,022评分细则。相同18模型回答在纯翻译与本地化细则下，总榜Kendallτ0.817、平均分只变＋0.027，但修改文本的细则17.7%翻转，未修改细则的重评分噪声7.3%；日本特定负向细则减少7.1个百分点不当惩罚。意义在于稳定排名不足以证明评分语义有效。[原文§3–5、表2–8](https://arxiv.org/html/2611.34024v1)

93.6%双审无问题的是专科医生处理后的标准，**不是原始LLM草稿独立正确率**；79案来自需求分层选择，不代表全科随机分布。黄金评分由同时修细则的医生给出；纯翻译版被修改条目的裁判效度仍主要作假设。本地化同时含日本替换、一般纠错、措辞和权重变化，17.7%不能全归因国家差异；医疗持续预训练模型对照还混入MXFP4／GGUF和运行时变化。公开基准、对齐、医生修订日志、黄金集和代码，固定可访问仓库 `fdeb1a3db6c3`；本轮核交付入口，未复现全部评分。先复用“同回答、双细则、噪声底线”设计，再判断自己领域的配方增益。[Limitations、附录B、固定仓库](https://github.com/horshohei/JHealthBench-L/tree/fdeb1a3db6c34ab2f0685484dcc0d2e03d815500)

<!-- item:2611.33394|评估与可靠性 -->
### 置信门控：校准好不代表能分对错，跨分布阈值仍会失效（补录）

**机构／日期／版本：Egen AI；2026-11-24，2611.33394v1。建议评估和服务策略团队深入阅读，考虑复现覆盖率—正确率曲线。** 冻结4位gemma-2-2b-it，对问题＋答案最后词元的隐藏状态加2,305参数线性头预测回答是否正确，并与词元概率、文本元模型、自评、同2B裁判和Laya决策模型比较。SQuAD／TruthfulQA验证回答中98.5%来自SQuAD；95%正确率目标下头接受62.1%，次优随机森林22.7%，平均词元概率15.4%。自评和裁判可有低ECE（期望校准误差），但分数挤在基率附近，缺少区分力；单调Platt重标定可以修校准，不能修排序。[Results表1–2、Methods](https://arxiv.org/html/2611.33394v1)

迁到六个未训练MRQA数据集、8,724回答，原0.5阈值的接受正确率0.95→0.88；即使**直接在目标测试答案上重新选阈值**，95%目标也只覆盖20.7%，约域内三分之一，属于乐观上限。域内十折验证阈值后表现接近原表，但不提供有限样本风险保证。只测一个2B骨干，裁判也是该骨干，不能概括“专用头优于强大外部裁判”；没有跨任务／跨模型保证，TruthfulQA样本太少无法稳定排序。原文无本方法完整代码发布链接，Laya是对比项目。价值在于明确区分校准、区分力及部署阈值迁移，而非提供通用95%保障。[表3–4、Discussion／Methods](https://arxiv.org/html/2611.33394v1)

<!-- item:2611.34823|评估与可靠性 -->
### 语言知识基准：小模型的低资源语言缺口在英语提问时仍存在，设备档位只是估计（补录）

**机构／日期／版本：Fab AI；2026-11-25，2611.34823v1。建议多语种数据与端侧选模团队深入阅读。** 从课程、教师资料和语法来源提取知识，用九语言维度／七学段网格生成、筛选并经专家审核，最终英语137题、斯瓦希里语135题，分别测119／121模型。**两套都用英语提问目标语言知识**，尽量隔离目标语指令理解，但不是母语交互能力。参数小于10B的最好两个模型，英语91.7／73.0%，斯瓦希里语51.9／40.7%；这提示只看通用英语榜可能漏掉正式语言知识短板。[原文§2–3、图3–5](https://arxiv.org/html/2611.34823v1)

图6“手机／平板模型平均47%对24%”的设备分档按参数和假设4位／8位估算，分数却多在16位测，**不是设备实测准确率或时延**。提示／采样／推理预算只取一个配置，跨语知识与流畅度也不能互替；题库用模型面板筛选且只放每语20题样例，其他保留防污染，完整第三方重评分受限。已打开固定代码入口 `d2829947bfbd`，发布流水线与提示不等于完整隐蔽题库可下载。优先把目标语言的结构化知识和真实任务分开验，勿把此第一层知识题直接当可读教材生成能力。[§4–5、固定代码](https://github.com/Fab-Inc/qa-benchmarks-monorepo/tree/d2829947bfbd84dfe0148e8c2f78ec2e2aac0567)

<!-- item:2611.35270|评估与可靠性 -->
### 多 LoRA 服务论文审计：“vLLM基线”至少五种定义，跨论文提速排序缺少共同基础（补录）

**作者／日期／版本：Georgii Kliukovkin；2026-11-25，2611.35270v1。建议推理服务和系统评测团队深入阅读其编码表，采用前复核目标行。** 对62个多适配器系统按25字段整理，发现27篇叫“vLLM”的对照覆盖原生多LoRA、逐适配器合并权重、裸骨干、与独立微调框架并置、作者自写模型切换等五类；少数点到57.9倍不能排成同一榜单。47个披露主实验规模的中位数仅20适配器，作者只实际打开24／62系统工件；**未找到**带适配器身份的公开语言模型请求trace，不等同证明全球不存在。[原文§3–5、表1–2](https://arxiv.org/html/2611.35270v1)

研究不运行各系统、不验证提速，且语料靠引用追踪为主：52条二读，10条未二读，15篇附录未读完，部分只经摘要工具或局部页码；人工编码误差未定量测。7,051个LoRA的rank／下载偏斜是Hub目录快照，下载量不能替代生产请求热度。固定公开数据仓库 `650bb9b3ab8d`可访问，交付逐系统记录、纠错和脚本；本轮核对入口而未逐一重审62论文。实用增量是把基线身份、版本、冷热适配器／rank混合、请求热度／换入换出和近似质量损耗纳入同一协议，不把这份审计当新的性能证据。[§3 Limits、§8、Data availability及固定工件](https://github.com/kliukovkin/multi-lora-serving-evaluation-study/tree/650bb9b3ab8debb74d1700ea0d43a60ab6a7a81c)

### FA4修SM100异构QK/V头宽dV及SM90 padding粒度dQ静默错误

**项目／默认分支提交UTC／版本：**Dao-AILab/flash-attention；#3110 2026-11-30T01:40:20Z，`2e4938a68ee7`；#2896 2026-11-30T00:43:02Z，`1d2f23946096`。[PR #3110](https://github.com/Dao-AILab/flash-attention/pull/3110) · [PR #2896](https://github.com/Dao-AILab/flash-attention/pull/2896)。

#3110原把K维推得的TMEM／共享staging列宽用于dV，D112/Dv80填充128/96时产生重叠FP32 reduction；现在按V自身宽度。B200、Torch2.13/CUDA13、作者报告此前56个异构用例旧28错dV＋6编译失败→全过，另90回归过；当前diff已扩成64个参数组合，未把旧56实跑计数当当前全套成绩；相同维度PTX逐字不变，SM103未跑，SM90其它异构头问题另在。#2896则把SM90非swap dQ内核padding从16统一到interface的32，对head72/80/104/112有效；H100四个BF16对FP32参考旧全失败→全过，无性能主张。建议训练团队优先采用，并把每个Q/K/V梯度与非典型头宽加入验收，前向正确不足证明反向正确。

### FA4补SM90稀疏反向块形状，并纠正packed前向KV行跨度

**项目／默认分支提交UTC／版本：**Dao-AILab/flash-attention；#3051 2026-11-29T23:59:12Z，`a600b3b1abc5`；#3077 2026-11-29T18:17:53Z，`93ae09ece602`。[PR #3051](https://github.com/Dao-AILab/flash-attention/pull/3051) · [PR #3077](https://github.com/Dao-AILab/flash-attention/pull/3077)。

#3051在SM90配置后处理同时适配Q/KV block，缩tile时重新选WGMMA swap/layout，保既有可用配置；H200 BF16、B2/H4/S1024的40格支持前后向从11扩27，180个causal／滑窗／文档mask对FP32 flex通过。更细块会付效率成本：8192序列head128文档mask64宽快16–18%，causal却慢28–31%，不是越细越快；KV16与若干head64/192的48/80/112块仍拒绝。#3077把真实tile_m/n传SeqlenInfoQK，修packed前向多query块遇KV tile64却按128算稀疏index stride；H100新12项从错→过，128tile6项原样过，未给速度。建议block-sparse训练优先复验实际block与packed边界，避免只跑单query tile。

### FA4修零KV CUDA图padding和独立负窗口界限

**项目／默认分支提交UTC／版本：**Dao-AILab/flash-attention；#3042 2026-11-29T17:50:02Z，`cd3be39f611d`；#3090 2026-11-29T18:40:14Z，`85ef099232ae`。[PR #3042](https://github.com/Dao-AILab/flash-attention/pull/3042) · [PR #3090](https://github.com/Dao-AILab/flash-attention/pull/3090)。

SM90 paged TMA、page_size=tile_n、seqused_k0仍读page table负列并做0×NaN，可非法访问或NaN污染；#3042夹紧dummy页索引并在normalize前把O清零，保LSE−inf，cp.async路径本已predicate保护。H100的空首row／NaN dummy回归支持，不能概括为所有padding核已安全。#3090分别把负left/right归为无界，令(-1,0)仍是causal、(k,-1)仅无右界，保custom mask override；B300 FP16/BF16前后向12项过。建议服务端优先核空slot及混合无界窗口的真实mask语义。

### SGLang修Qwen4在PP投机提交时混用batch行与请求行

**项目／默认分支提交UTC／版本：**sgl-project/sglang；#51216 2026-11-30T01:51:55Z，`faa190e24a93`。[PR #51216](https://github.com/sgl-project/sglang/pull/51216)。

fused short-conv verify原按batch位置写intermediate、commit却按request-pool读，可提交旧／零状态；现在传显式物理row，把图padding映到预留row0，保pool_size这个最大合法live row。B200真实GPU旧两种PP padding子例16/112 state元素错、修后8测试4子测过；4×B200、Qwen3.8-Flash-Next-NVFP4、PP4/TP1/MTP3、1319题，fixed fusion开关都1286对，但配对5损5益，不能说输出相同。GPU测的是声明的前一修订，当前仅字段rename和AST对齐复核／CPU通过，NPU未跑。建议PP×投机优先采用并测slot回收、padding和物理状态提交。

### SGLang NIXL L3恢复真实I/O探测与成功字节统计

**项目／默认分支提交UTC／版本：**sgl-project/sglang；#39550 2026-11-30T01:16:19Z，`d87b491357a0`。[PR #39550](https://github.com/sgl-project/sglang/pull/39550)。

XPU pinned host池虽页对齐却不能被get_user_pages，默认O_DIRECT会EFAULT并留零长文件，exists又当cache hit；旧带宽还按请求字节虚报。现按pool和目录真实探测读／写两个方向，buffer不兼容时退buffered I/O，另验目录可写；v2 layer-first仍走bounce，不因取消对齐门槛误升zero-copy。失败batch报0/N bytes，成功批才入prefetch／backup指标。JSON bool转NIXL小写，配置按top-level优先／所选plugin次之，错误top-level类型启动报错，是行为变化。单测和局部存储验证支持，未据正文图推断整模型吞吐；建议HiCache用户优先核缓存内容、失败计数和双向I/O，而非只看文件存在及带宽表。

### SGLang补齐HiCache恢复重试与packed MTP跨TP广播

**项目／默认分支提交UTC／版本：**sgl-project/sglang；#51255 2026-11-29T07:31:32Z，`27b83d9d1339`；#51049 2026-11-29T07:25:40Z，`e41f42df473b`。[PR #51255](https://github.com/sgl-project/sglang/pull/51255) · [PR #51049](https://github.com/sgl-project/sglang/pull/51049)。

host-only Mamba checkpoint下同anchor前次load-back在途，init_load_back可返回None；decode现在保pending、无锁重试下tick，避免TypeError杀进程。另linker MLA dedup在attention TP>1且draft与target打包映射tuple时，L3首命中旧直接把tuple索引buffer而崩溃；现在逐映射广播全部target/draft缓冲。两项都有失败负对照和定向回归，未披露真实多机L3全模型性能／多故障长跑。建议组合缓存／投机者优先采用，并复验共享prefix并发与消费者完整性。

### SGLang用机器码验证PDL消费者读数确实在wait之后

**项目／默认分支提交UTC／版本：**sgl-project/sglang；#53800 2026-11-29T23:26:00Z，`f28309eeaead`。[PR #53800](https://github.com/sgl-project/sglang/pull/53800)。

DSA/DCP fused top-k的源码／PTX虽把__ldg放griddepcontrol.wait后，ptxas在SM107a/CUDA13.4–13.5把每线程20个16B读提升到前面；改predicated plain ld.global后SASS前／后从20/16变0/36。尚未观察实际wrong selection，不能写已复现数值错误。VR200四rank真实multicast、127488词元、5/10query的核拷贝对照选择完全同，5query时间9.14→9.09µs；正式八卡测试在当前分支未跑，SM100未测。建议跨核生产者／消费者优化深入读最终汇编，复验目标编译器和架构，而不把源级顺序当执行保证。

### SpecForge不再从P-EAGLE准确率分母剔除词表外teacher token

**项目／默认分支提交UTC／版本：**sgl-project/SpecForge；#1273 2026-11-30T01:53:27Z，`01ee4bd792fc`。[PR #1273](https://github.com/sgl-project/SpecForge/pull/1273)。

旧漏传draft_to_target，把teacher argmax不在草稿词表的位置从命中与总数同时去掉，报成acc/coverage：真实0.72、10%覆盖缺失会显示0.80。现统一计miss并连带修depth／simulated_acc_len，loss仍按原设计跳这些位置；历史best checkpoint排名需重审。另把run-root resume解析统一、忽略dataset null列让模板默认生效（旧DeepSeekV4丢BOS／保留前turn reasoning）、=null正确清scalar；移除无人调用且参数少传的ring wrapper。CPU753过与base同有离线tokenizer失败，未真实P-EAGLE／GPU跑。建议草稿训练和合成数据管道优先采用并分开重算指标与训练loss。

### SGLang采样参数图内按slot读取，稳态单请求并无已证性能收益

**项目／默认分支提交UTC／版本：**sgl-project/sglang；#53197 2026-11-30T00:26:37Z，`db88d1532372`。[PR #53197](https://github.com/sgl-project/sglang/pull/53197)。

把device SamplingParamsTable的owner放到request table同级，图按已复制的slot索引直接读，不再staging采样参数并删除gather复用；row0固定greedy，admit重置penalty、release释放slot，draft共享target对应pool。加入请求／slot重用的多种decode与投机差分tokens/logprobs/accept length逐位相同，DFlash selector/LiLiCorr缺真实draft仅单测，外部绑定runtime靠fake适配器。Qwen3-14B/DSpark compact、bs1的30步profiling H2D数量不变、eager launch65.1→66.1，旧稳态本来跳gather；应读成减少状态／传输分支而非通用提速。建议采样组合团队深入读slot生命周期与padding，采用前测真实batch变动。

### SGLang将Muse Spark视觉编码从语言SP上下文隔离

**项目／默认分支提交UTC／版本：**sgl-project/sglang；#53890 2026-11-29T21:08:19Z，`d9e84d9769f0`。[PR #53890](https://github.com/sgl-project/sglang/pull/53890)。

语言forward开sp_active后，视觉复制token仍走ColumnParallelLinear的SP分支，TP4 PD warmup发生patch384对position1536维度错。现在vision tower／adapter／projection局部禁SP并在异常也恢复语言设置，图像／视频共用路径；保语言SP。已有两次调度CI失败定位，补丁本地无Torch/GPU、当前目标GPU通过未宣称，不能把合入当实际MMMU验收。建议此PD配置优先核启动并复验视觉精度。

### llama.cpp修Qwen3-Omni deepstack配对和ROCm VMM宏遮蔽

**项目／默认分支提交UTC／版本：**ggml-org/llama.cpp；#33041 2026-11-29T18:54:32Z，`f6d944f6d5d3`；#33227 2026-11-29T18:19:13Z，`84250b88eece`。[PR #33041](https://github.com/ggml-org/llama.cpp/pull/33041) · [PR #33227](https://github.com/ggml-org/llama.cpp/pull/33227)。

两个独立正确性边界。Omni配置的vision_config要从thinker_config读取：有v.deepstack.*的mmproj须配n_deepstack_layers3、没有则0，converter现生成一致工件；旧已转换权重需一起核对，正文未给全量音视频基准。HIP CU_CHECK旧局部err遮蔽调用方CU_CHECK(err)，LLVM优化后可在VMM分配死循环；宏变量改err_并加do-while作用域。gfx1201/R9700、ROCm10.2／LLVM23.1.6、VMM开启，旧ADD测试挂、新180过，未证明所有HIP设备。建议对应工件／编译栈用户优先采用，分别复验配对和加载。

### Helion CuTe修两类异步operand等待，避免低概率错行和确定性hang

**项目／默认分支提交UTC／版本：**pytorch/helion；#4782 2026-11-29T06:40:52Z，`b3defa08de3f`。[PR #4782](https://github.com/pytorch/helion/pull/4782)。

MMA-DAG里TMA直接交付tile旁若有scalar pass，renderer误以pass已wait而漏等待；settle_keys现自行补在publish前。B200旧281600次launch错18、新844800次无错。paged attention多个compute warp同等parity barrier会错过phase并互等，改只有MMA issuer warp等ready、其余等PV；旧38/38新进程在1700次内hang，新36进程6000–60000次无挂。另13warp模板按同论证改但其hang未复现。限CuTe并保现配置，非完整全核验收／性能提升。建议编译器和异步pipeline团队优先阅读机器调度／barrier证明和压力回归。

### Semantic Router保推理预算投影，并找回tool cycle发起指令

**项目／默认分支提交UTC／版本：**vllm-project/semantic-router；#6460 2026-11-30T01:58:05Z，`be94c4a1addf`；#6789 2026-11-30T01:37:46Z，`a7eff5a7d427`。[PR #6460](https://github.com/vllm-project/semantic-router/pull/6460) · [PR #6789](https://github.com/vllm-project/semantic-router/pull/6789)。

reasoning_budget_tokens只向vLLM原生field投影，非vLLM Chat默认lossy_translation报错；显式允许丢预算才移除此字段并记录warning，资格筛选和最终dispatch共用规则，避免预算悄悄失效。另一项jailbreak current input原见assistant tool-call即截断，使发起user攻击指令掉到history、当前请求防护漏读；现跨同tool-call step的assistant片段追溯原user，同时只纳最新tool step避免长链反复扫描全部输出。Go/codec定向回归支持，未证明模型防护全面有效或服务性能提升。建议跨协议Agent网关优先采用并验预算／轮次语义。

### vLLM修多模态占位符顺序，并让Gemma4预热dummy达到真实预算

**项目／默认分支提交UTC／版本：**vllm-project/vllm；#70480 2026-11-29T10:38:27Z，`98a3335f1f90`；#67112 2026-11-29T10:52:13Z，`01e456ead661`。[PR #70480](https://github.com/vllm-project/vllm/pull/70480) · [PR #67112](https://github.com/vllm-project/vllm/pull/67112)。

#70480的token-match快路按prompt出现顺序产placeholder，但消费端按item索引配图；Phi3.5-vision先image2后image1且尺寸不同时错误配对，forward shape错误会杀engine。现每模态按item_idx排序；A10080GB实际旧engine崩、新16token请求过，CPU136回归过。text fallback仍可拒这种顺序，通用embedding不匹配致命边界未整体改变。#67112修Gemma4系列音频dummy从1到750token、图像256到280、32帧视频2048到2240并尊重尺寸hint，do_resize=False也可正常启动；32新测旧25失败→全过，L4/A100真实启动及输出验证支持。峰activation只小变、未证明免OOM，单次服务时长不能作速度对照。建议多模态服务优先核item身份和启动profile最坏形状，别用成功热身代替真实预算。

<a id="coverage"></a>
## 覆盖、补录与续查

本轮覆盖模型厂商／研究机构官方入口与Hugging Face模型／数据集工件、论文与正式会议入口、工业开源主干／release／PR，以及GPU／NPU／TPU软件栈与厂商技术页面。中英文主题检索用于补充固定名单。**这是选择性技术筛选，尚不能宣称全面监控**；HTTP200、目录枚举完成和原文语义审核分别记录。

**模型与工件：** 模型方向本轮检查157个官网／研究／评估／发现入口（HTTP状态：{'200': 133, '403': 8, '0': 6, '404': 10}；其中17个200入口为不足50字动态壳，不能算正文覆盖），190个HF组织的模型和数据集目录共380组、380页，传输全部成功380组。与前轮初始组织目录差分47候选，定向打开20组原始卡／历史／配置及6组新增权重，并核Sage训练dataset与固定公开源码；主窗全站创建目录枚举3279模型／1566数据集，分别17／8页查到主窗起点以前，只表示创建目录完整，不表示全部语义审读或旧仓修订已覆盖。另实际读取QwenAudio代码固定提交、十月旧论文及OCRia完整15页PDF；中英文检索用于补QwenAudio、OCRia、Metis和识别Xing等旧闻。Xing三仓及语音数据部分历史／配置401、微软CogACT2三仓关键文档404、GitHub匿名API403均保留；Sage训练初查models入口401后按datasets正确命名空间恢复，不将该错误入口计为实际dataset不可访问。3组织补查带来4个候选：两GGUF仓、Sage投影器修订和训练样例；37B Q4_K_M首8MiB头完整解析，708B内容差分保留待审。旧全球分页／修订、语义长尾与动态源缺口继承；没有独立训练／设备压测／付费API测量。

**论文与学术来源：** 论文／评估：十个arXiv分类重试后全部完整取回，但目录仍是11月26日。精确窗Atom为0，响应把lastUpdatedDate改成submittedDate，不能据此关闭版本窗；无过滤宽查询完整取回2000条，最新11月26日05:03:35UTC，仍在72小时回溯起点前约6分钟。目录1092唯一候选，宽查询未逐篇全审，722个标题相关未收候选留待查。固定原文选读18篇；19篇HTML完整、1篇17页PDF恢复，部分打开候选未纳入。HF所读29／30目录、PMLR首页可达；ACL大卷截断，OpenReview两个API403。成功传输、目录枚举与语义覆盖分开记录，历史版本和会议缺口继续；无GPU复训、设备压测或付费API实测。

**开源工程：** 工程实际检查66仓，默认分支回溯目录通过REST首批及GitHub HTML回退完成，共1687条、主窗259条；六核心merged目录均正确分页至结束，26页／577行。REST公共IP限流403保留失败回执，HTML成功仅关闭目录传输，未关闭语义。66仓release Atom，61个feed达到回溯起点，pytorch/torchtitan, PrimeIntellect-ai/prime-rl, LMCache/LMCache, pytorch/pytorch, ggml-org/llama.cpp首10未达；nightly和旧release正文修订并未完整枚举。64份PR原文和归一化diff、3个PyTorch默认分支commit已打开，45组63事件入正文；补录NeMo指标与部分新证据，Dynamo1.7.0只改贡献者链接不重复收录。1153条实质标题／未分类候选待审、212普通维护标题另表筛除，所有历史缺口继续保留。无设备、训练或付费API实验。

**硬件软件协同：** 29仓30页默认分支目录、792条重叠提交（75条主窗）、29个最近10条release目录；44份PR元数据、41份完整files清单和2份固定commit。71个官方入口64个完整HTTP200，其余包括MLCommons403及若干404；动态正文和包版本映射仍有缺口。仅聚焦关键runtime／门禁／失败路径，本轮仍有608条未作价值裁决的目录行；不以枚举成功关闭历史区间。TensorRT-LLM巨大dashboard数据patch缺失未审排名，AITER大文件已取固定raw补读。

论文另保留**784个尚未在历史归档精确匹配的v2及以后版本项**，需继续核实际修订时间与增量；只按base ID去重会漏掉这些更新。

**日期与补录。** 本轮论文目录仍需以实际返回的公告日期和版本历史判断；旧论文的新工件、修订和漏收均在条目注明，不能把11月24–25日工作当本日首发。Metis首工件在主窗起点前数分钟，按补录并区分本轮新增视觉／量化／运行时证据；OCRia-nano的11月23日、Ming的11月25日也按补录。未发现某厂商可收录增量不等于该厂商没有发布。

**核对与更正。** 本期正文已按交叉复核保留：Metis历史训练stride与当前配置不同；SGLang FP8输入与BF16／FP16输出的类型区别；FA4较早56用例回执与当前测试矩阵不是同一数量；Ascend KDA新参考显式模拟BF16记录，不能称原FP32数值不变；AITER sparse decode正文增幅与端点不一致，使用表中端点重算并说明冲突。Sage的新增Apache许可、TrainKit／EvalKit与两条训练样例亦在本期明确纠正／补录，未把仍缺的数据管道包装为完整复现。论文摘要和表格冲突、实际代码／权重缺失等在各条展开。本次未静默改写历史日报。

**持久化与待办。** `.monitor/research-2026-11-30/`保存原始响应、逐来源账本、稳定事件、独立复核及未审候选；`.monitor/state.json`分别保存本地归档与远端同步结果。全部继承缺口保留，完整语义水位仍为空；下轮从2026-11-30 10:12:12（上海时间）续查并回溯72小时，同时继续旧区间。上传若失败会保留待同步队列；本地保存本身不表示远端已成功。日报仅上传指定目录的本日日报和README索引。
