# LLM 技术动态日报 · 2026-11-29

> 时区 **Asia/Shanghai（UTC+8）**。增量扫描窗口 **(2026-11-28 08:59:46, 2026-11-29 13:09:29]**；回溯72小时至 **2026-11-25 08:59:46**，并继承此前未完成区间。实际生成 **2026-11-29T13:51:34+08:00**。先读取持久化运行记录、本地51篇历史日报及GitHub最新归档，再按论文版本、模型快照与合入提交去重。当前为选择性技术监控，来源目录完整不等于内容已审完；实际访问与发现时间另存来源账本。

LLM为大语言模型，MoE为混合专家，KV为键值缓存，SFT为监督微调，RL为强化学习，RLVR为可验证奖励强化学习，GRPO为组相对策略优化，CoT为思维链，MTP为多词元预测。TP／PP／DP／CP／EP分别为张量／流水线／数据／上下文／专家并行，FSDP为全分片数据并行，EPLB为专家并行负载均衡；P/D为预填充与解码拆分。GDN为门控DeltaNet，MLA为多头潜在注意力，DSA为DeepSeek稀疏注意力，QSA为量化稀疏注意力，SWA为滑动窗口注意力。TTFT为首词元时延，SLO为服务目标，GEMM为通用矩阵乘法，RMSNorm为均方根归一化，RDMA为远程直接内存访问，JIT为即时编译，AOT为提前编译，CI为持续集成。BF／FP后数字表示浮点位宽；A4W4等表示激活／权重位宽。性能、质量和正确性测试均为作者或项目方证据，本轮没有独立复训、设备压测或付费API实测。

## 本次重要变化

- **MoLT值得读依赖设计，也必须看训练成本。** 严格前缀KV记忆支持单遍循环解码；700M验证交叉熵的1.7倍词元效率伴随约2倍完整训练用时，等算力收尾对照仍缺。[MoLT原文](https://arxiv.org/pdf/2611.34923v1)
- **新模型配方与交付条件要一起读。** Sage-Med披露课程、难度自适应GRPO和独立参考回放，但PET／CT生成有训练图像重叠，权重许可不清；GigaChat3.5Omni交付时序音视频输入，SGLang集成仍open；99M KLM公开防循环损伤工具调用的负结果。[Sage-Med](https://arxiv.org/html/2611.34575v1) · [Omni集成状态](https://github.com/sgl-project/sglang/pull/51276) · [KLM固定卡](https://huggingface.co/MinimaLabs/KLM-1.6-Chat/blob/ec8e64be32057673fde9da76a31ec6af79623f9e/README.md)
- **后训练系统减少冗余，也引入新的状态边界。** NeMo RL单控制器提交完整batch，但lookahead计时非固定负载；Prime-RL减少ModelExpress广播前的缓存释放；SpecForge纠正草稿选模指标。TorchTitan已撤回先前的vLLM0.33 KV-offload适配，采用应跟最终主干状态。[NeMo RL #4963](https://github.com/NVIDIA-NeMo/RL/pull/4963) · [Prime-RL #4823](https://github.com/PrimeIntellect-ai/prime-rl/pull/4823) · [TorchTitan #6428](https://github.com/pytorch/torchtitan/pull/6428)
- **硬件优化的收益类型差别很大。** Primus用额外15.62GiB显存换取有限配置约5%吞吐；AITER路由核加速尚未兑现整模型提升；MiniMax稀疏卸载通过增大最大批次改善纯decode吞吐，同批次反慢。[Primus #1517](https://github.com/AMD-AGI/Primus/pull/1517) · [AITER #8623](https://github.com/ROCm/aiter/pull/8623) · [TensorRT-LLM #22410](https://github.com/NVIDIA/TensorRT-LLM/pull/22410)
- **默认行为、缓存与评估修订值得优先排查。** Transformers默认启用Hub kernels；SGLang修CUDA图输出寿命与量化层忽略规则。科研Agent初步实验扩大复验后质量差异区间跨零，不能沿用旧标题认定故意破坏；共享vLLM侧信道另有受控存在性证据，适合隔离团队定向复现。[Transformers #47773](https://github.com/huggingface/transformers/pull/47773) · [任务表述实验修订](https://xinyadu.github.io/blog/claude-code-sabotage.html) · [共享服务侧信道](https://www.lesswrong.com/posts/7wzWuLP3HhyBLmKfo/models-can-communicate-via-inference-servers-despite-being)

[模型与技术报告](#topic-1) · [预训练与架构](#topic-2) · [后训练](#topic-3) · [推理与部署](#topic-4) · [开源工程](#topic-5) · [硬件软件协同](#topic-6) · [评估与可靠性](#topic-7) · [覆盖与续查](#coverage)

<a id="topic-1"></a>
## 模型与技术报告

### Sage-Med-Preview：医疗多模态的阶段配方与 A3 系统值得读，测试集重叠和权重许可仍须区分（补录）

**机构／日期／版本：上海人工智能实验室；论文 `2611.34575v1` 为11月25日，原仓11月26日发布权重，27日迁往 `internlm`，本期补录；固定权重 `aff4a4afe26c`。建议深入阅读，考虑对数据配比与保留能力做受控复现。** 模型从 Intern-S2-Preview 初始化，约35B总参数、3B激活；配置是40层、线性注意力与全注意力3∶1、256专家每词元选8个。价值主要在医疗知识、图文证据、报告生成与定位统一适配的训练课程，并非提出全新骨干。[固定报告§2、§4及补充材料](https://arxiv.org/html/2611.34575v1) · [实际权重固定卡](https://huggingface.co/internlm/Sage-Med-Preview/blob/aff4a4afe26cceddd2c71999e605823b802e7aba/README.md) · [固定配置](https://huggingface.co/internlm/Sage-Med-Preview/blob/aff4a4afe26cceddd2c71999e605823b802e7aba/config.json)

报告区分322.7M**分阶段候选记录**、筛选后语料池与实际使用量，不能把前者当独立训练样本数：持续预训练83.8M，mid-training 28.1M中18.1M与前阶段重用；三段SFT分别6.1／9.6／6.2M且含回放，RL任务分配合计298K。GRPO（组相对策略优化）随当前策略更新难度：封闭任务优先保留组内同时存在对错的训练信号，开放任务用校准后的评分变异；均匀探索、曝光降权与类别覆盖约束防止只重复少量题。**参考答案回放由独立分布采样，不继承RL采样权重**，用监督损失与GRPO共同更新。20基准宏平均中，完整CPT→SFT1为61.26，30M精选／模态平衡CPT→同SFT1为62.82；后续SFT3→RL为62.02→63.03。它支持配比和课程的工程价值，但数据、模态与任务同时变动，未单独消融证明全部收益来自自适应采样或回放。[报告§2.2、§4、S1.7](https://arxiv.org/html/2611.34575v1)

作者在31个公开多模态基准平均58.26，对底座52.24；九个共同完成的院际／病例隔离私有理解任务共11项分数平均57.72，GPT-6.2-Sol为51.24。**PET／CT报告生成含训练图像，不能计入未见泛化证据**；较新闭源模型只测部分子集，不能把77模型广覆盖理解为最新模型均全量对齐。公开与闭源自回归模型按16,384最大新词元、temperature0.01、top_p为10^-4评测，部分开放题使用GPT-6-Luna-High裁判；这不是临床有效性试验。附录S1.8还披露昇腾A3上XTuner的分块loss、异步激活／优化器卸载、HCCL零复制、拓扑和DP（数据并行）长序列负载平衡；作者称相对包括SWIFT的所测基线约3倍持续预训吞吐，未给足卡数／长度／逐项原始吞吐，不直接作为选型倍数。[报告§3、§5、S1.8、S2.4–S2.5](https://arxiv.org/html/2611.34575v1)

交付边界同样重要：当前权重目录记录约35.25B **F32**参数，文件约131GiB；官方单H200示例显式以BF16加载，固定vLLM0.32.0／PyTorch2.13.0 CUDA12.9，32K、单图、eager且关闭前缀缓存。配置262,144位置不等于该服务路径已验262K。卡、文件清单和仓库未找到清晰权重许可证声明；训练语料／完整训练脚本也未完整交付，不能因权重可下载便按Apache或MIT采用。[冻结环境文件](https://huggingface.co/internlm/Sage-Med-Preview/blob/aff4a4afe26cceddd2c71999e605823b802e7aba/requirements-h200.txt) · [固定发布仓](https://github.com/Sage-Med/Sage-Med-Preview/tree/3b483d9a0f53a7510dd162b336aa207c69602f63)

### GigaChat 3.5 Omni：时间顺序交错的音视频输入已开放，SGLang 仍需开放 PR（补录）

**机构／日期／版本：Sber／GigaChat；11月27日首个公开checkpoint `7fa3fa61f97f`，28日补俄语手写基准，固定卡 `1baee77b6686`；MIT。建议多模态与服务团队深入阅读，考虑定向复现音画消融和长媒体预填充。** 432B总参数／28B激活，继承MLA（多头潜在注意力）＋GatedDeltaNet混合层、3个MTP（多词元预测）头及131,072上下文；接收文字／图像／音频／带声音视频，**只输出文字**。128×128块FP8语言模型配BF16视觉／音频编码器与投影：448²、300M InternViT；16kHz音频经GigaAM到6.25词元／秒。视频目标1fps、最多512帧，首帧256视觉词元，后续按变化平均保留77个，并把每帧时间戳与对应音轨交错，区别于把整段音频单独附后。[固定卡与测试条件](https://huggingface.co/ai-sage/GigaChat3.5-Omni-432B-A28B/blob/1baee77b66864fe8eab909708ad217aba491c338/README.md) · [MIT许可](https://huggingface.co/ai-sage/GigaChat3.5-Omni-432B-A28B/blob/1baee77b66864fe8eab909708ad217aba491c338/LICENSE.txt)

同题、贪心解码、相同帧采样设置的内部消融中，Daily-Omni音画联合81.04，只有声音63.74、只有帧63.16；Video-MME为80.74／68.52／73.07。这比跨模型平均榜更能说明双模态信息价值；跨模型表虽统一问题与抽取，Qwen／WeMM的fps、帧上限和音频入口仍不同，61.17对61.24的四视频平均不能作为同资源等价。8×H100 80GB、单机TP8、FP8、随机1,024输入／512输出下，MTP并发1解码73.35→152.61词元／秒（2.08倍），并发16聚合620.68→960.09（1.55倍），**未含媒体编码与prefill的完整在线成本**。[固定卡消融与吞吐](https://huggingface.co/ai-sage/GigaChat3.5-Omni-432B-A28B/blob/1baee77b66864fe8eab909708ad217aba491c338/README.md)

截止回读SGLang #51276仍open／未合入，head `73fe05775900`；模型卡要求检出该PR，不是稳定版能力。PR描述长视频嵌入缓存默认扩到2GiB以免每个prefill块重跑编码器，并报告chunked-prefill256与不分块的LM输入嵌入逐位相同；这是提交者测试，CI页面仍标待触发，不冒充独立验收。官方已测3小时带音视频与5小时音频，但目标fps受帧上限约束，不能推广为全程高频视觉覆盖；预训练语料／后训练配方与完整复训预算未披露。采用前先固定PR与处理器，验长媒体缓存、分块对齐和精度。[开放PR #51276](https://github.com/sgl-project/sglang/pull/51276)

### KLM 1.6-Chat：99M 上做多专家蒸馏，公开防循环损伤工具调用的负结果

**机构／日期／版本：MinimaLabs；11月28日，`ec8e64be3205`；Apache2.0。建议小模型／后训练团队深入阅读并考虑小预算复现，暂不按通用Agent采用。** 约98.98M参数，24层GatedDeltaNet-2／注意力3∶1、4,100词表、约5.41M参数的二／三元语法记忆和Block Attention Residuals。旧base已收录；本次是Chat权重：10B词元32K扩窗、约45B英语SFT、六种技能RL专家，再在学生自身回复上匹配各专家的下一词元分布，函数调用向SFT锚定。[固定卡／训练来源](https://huggingface.co/MinimaLabs/KLM-1.6-Chat/blob/ec8e64be32057673fde9da76a31ec6af79623f9e/README.md)

作者相同zero-shot、temperature0.7／top_p0.9测得SFT→最终IFEval推理模式47.1→66.9、Multi-IF40.8→63.2；32K RULER40.1→44.2，仍低于专用长窗专家45.9，保留了能力合并损耗。更有用的失败：final-token preference optimization把易循环提示的循环率13%→0.5%，却令BFCL AST（抽象语法树）调用分数35.9→9.8，于是弃用；最终让RL专家把重复／未完成输出记零，再在重复八次处截断学生蒸馏轨迹。另一留出曲线显示发布点循环0.4%、16K输出耗尽2.8%，与前述13%探针不是同分母，不直接相减。[固定消融图](https://huggingface.co/MinimaLabs/KLM-1.6-Chat/blob/ec8e64be32057673fde9da76a31ec6af79623f9e/charts/gains.svg) · [固定长窗图](https://huggingface.co/MinimaLabs/KLM-1.6-Chat/blob/ec8e64be32057673fde9da76a31ec6af79623f9e/charts/long_context.svg) · [固定失败／发布说明](https://huggingface.co/MinimaLabs/KLM-1.6-Chat/blob/ec8e64be32057673fde9da76a31ec6af79623f9e/README.md)

同表Qwen3.5-0.8B分数取自模型卡，未同harness重测；MMLU仅27.7、GSM8K26.5、英语限定，工具存在时会压缩推理，不能以IFEval领先概括为全面胜过大模型。交付权重、推理代码和Triton／CUDA Graph批解码，未交付完整SFT／RL训练及评测harness和多种子区间；32K每slot约200MB BF16缓存也是作者给定实现的预留。先复现工具准确率与防重复之间的权衡，长上下文要同时核任务正确率和状态内存。[固定运行与限制](https://huggingface.co/MinimaLabs/KLM-1.6-Chat/blob/ec8e64be32057673fde9da76a31ec6af79623f9e/README.md)

### GigaEdge：129M领域模型与专用运行时一起交付，把家庭工具调用压到90MB级（补录）

**机构／日期／版本：Sber；11月27日，模型 `90f4c04fa761`、配套语音图 `d73a095e4160`，SDK基线 `2b6ffad3c4f0`。建议端侧／领域Agent团队深入阅读，考虑复现固定任务与真实CPU时延。** 自回归骨干129.3M，含四个MTP头160.1M；从206M Qwen3式骨干裁128K词表到8,448，18层中15层滑窗128／3层全注意力，原生4,096上下文。约600K俄语合成家庭多轮对话覆盖28设备类别／90参数，工具词元加权后用难度过滤GRPO、整批严格验并行调用。静态家庭场景放在前缀，专用词元与位置参数压缩工具表达，属于结构／分词／提示协议共同设计。[固定模型卡与领域训练](https://huggingface.co/ai-sage/GigaEdge-LLM/blob/90f4c04fa7611ecec7f8c9294d2055cf5070befc/README.md) · [固定SDK](https://github.com/salute-developers/giga-edge-sdk/tree/2b6ffad3c4f07be7a1447f267c1e12009698c6eb)

交付有129.3M BF16和含MTP的90.6MB `full-Q4_0` GGUF，推理**需要SDK补丁版llama.cpp**，普通上游不具备其逐层滑窗、裁词表预分词器与融合MTP；关闭草稿可不加载约17.4MB头。配套ONNX／TFLite唤醒、GigaAM v4 int8 ASR、话尾检测和TTS组成离线链路，语音文件仍包含各自第三方许可。内部六组家庭对话、Gemma4-31B裁判、10,000次对话级bootstrap下，BF16与Q4_0均4.24／5、每turn26词元；这支持该任务量化点，未给真实CPU负载时延，不把更短输出当实测吞吐倍数。音乐、定时器、日期查询刻意未训练，设备是否已开启由集成逻辑决定；完整合成集／训练实现未开放。模型MIT，端侧采用须把专用工具协议、设备能力和实际操作失败一起复验。[固定评测与SDK约束](https://huggingface.co/ai-sage/GigaEdge-LLM/blob/90f4c04fa7611ecec7f8c9294d2055cf5070befc/README.md) · [配套语音图及分组件许可](https://huggingface.co/ai-sage/GigaEdge-Models/blob/d73a095e41605a0c943b3058d37b63e62c77fb5f/README.md)

### Sage-SciPerception：九类科学投影器可下载，完整任务感知链路仍有缺件（重要补录）

**机构／日期／版本：上海人工智能实验室／InternLM；九类权重于11月6日 `fd0cd31495b6` 交付，本期重要补录；11月29日只加发现标签／论文链接，固定当前卡 `3888c720d376`、代码 `cd136ec7d9f3`，不算今日新增能力。建议科学多模态团队深入阅读，考虑单任务接口复现。** 发布晶体、蛋白序列／结构、光谱、DNA、RNA、ECG、EEG和XRD九类任务投影器；语言映射阶段冻结科学编码器与语言模型，只训练映射到LM嵌入空间的投影器，部分任务科学模型此前另做过任务适配。客户端特征抽取／投影，再把科学向量插入完整原生聊天模板的prompt embeddings，经vLLM `/v1/completions`发送，避免把示例误当直接文本描述输入。[固定组件卡](https://huggingface.co/internlm/Sage-SciPerception/blob/3888c720d376f6a427097ce20d5e014da2e2f93e/README.md) · [固定源码](https://github.com/InternLM/Sage-SciPerception/tree/cd136ec7d9f3a1bfe2cacf19cfcdceb62faa4309)

晶体例子给4,314,304参数投影器、每原子64维CHGNet0.3.0状态→4,096维，配置钉住GLM-5.3-Flash-BF16 `f9fed3bbc822`与编码器SHA256、任务提示及training step；更换底座、层状态或模板不保证兼容。九任务成绩来自各自选择的checkpoint，JARVIS15.03是MAD／MAE比值而非误差、MPBind61.12为逐蛋白F1，不能跨行平均或当同一通用感知模型。DNA／MPBind／ncRNA任务适配科学编码器未随仓交付，当前示例从已制备特征开始；卡未明确组件许可证，训练与完整端到端复现实物仍有缺口。[固定晶体契约](https://huggingface.co/internlm/Sage-SciPerception/blob/3888c720d376f6a427097ce20d5e014da2e2f93e/projectors/glm-5.3-flash/cif/jarvis/config.json) · [固定客户端](https://huggingface.co/internlm/Sage-SciPerception/blob/3888c720d376f6a427097ce20d5e014da2e2f93e/examples/vllm_cif.py)

### GigaAM v4／Multilingual v2：双头流式语音前端扩展，可作为语音 LLM 输入组件（补录）

**机构／日期／版本：Sber／ai-sage；11月27日，v4 `180301a192bb`、多语v2 `c9d7aee4afe9`；卡标MIT。建议语音数据与语音Agent团队考虑组件复现。** v4用Zapformer共享编码器，7M小时无标注预训练／58K小时监督语音，RNN-T／CTC双头同时给raw与格式化转录；多语v2为776M、10M／155K小时，扩到21种语言，提供完整上下文和160／320／640ms未来上下文流式接口及ONNX导出。它们是ASR（自动语音识别）组件，不是直接新发语音LLM。[v4固定卡](https://huggingface.co/ai-sage/GigaAM-v4/blob/180301a192bb45bc2b2ca122e0d4aab24ffe7a96/README.md) · [多语v2固定卡](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2/blob/c9d7aee4afe99fcc50064ac3ebab35d7db6fbc36/README.md)

作者俄语九组完整上下文E2E平均WER（词错误率）v4 RNN-T5.99%，v3为9.51%，但混合公开／私有集，Common Voice27上v4的2.29反高于v3的2.24。英语七公开子集v4为7.28%、640ms为8.49，表内Qwen3-ASR6.67%；多语平均3.96→流式5.58也以其选定21语言为分母，不能拿包含不支持语言的大模型平均直接断言通用领先。未来上下文160ms不是含分块／设备／网络的端到端首字时延，卡未提供完整硬件吞吐／时延条件。优先验证目标语言的格式化、码切换、流尾flush和真负载时延，训练数据本体尚未随卡完整开放。

### Liquid d1.3-ultra：排序与音频时间段抽取已公告，先保留为有限披露观察（补录）

**机构／日期／版本：Liquid AI；11月27日17:57:59 UTC官方公告，post `2126374995399975380`；本期恢复官方正文后补录。建议继续观察。** 相对d1.2，官方明确新增选项排序／top-k、图像和音频中的数字／日期抽取、音频起止时间段；称扩展真实扫描件、收据、长报告、多语与输入内嵌指令训练，并在Liquid控制台可用。OpenRouter与Vercel仍写“soon”。公告未披露架构、参数、训练细节、权重、许可证及足够复测条件；100+内部基准和Decision Index2.1的76.4均为官方引用，不能据此解释“递归改善”的训练实现，也不继承上一版价格与上下文。价值是结构化决策接口扩大到音频时域，采用决策需等schema、校准／拒答与时段匹配误差材料。[官方原帖](https://x.com/liquidai/status/2126374995399975380)

<a id="topic-2"></a>
## 预训练与架构

<!-- item:2611.34923|预训练与架构 -->
### MoLT：用严格前缀 KV 传递循环记忆，单遍解码成立，但 token 效率不等于训练成本优势（补录）

**机构／日期／版本：华中科技大学、字节 Seed、多伦多大学；2026-11-25，2611.34923v1，本期补录。** MoLT-KV 每轮从嵌入重启，只从前轮更早位置读取键值（KV）记忆，去掉同一位置的跨轮依赖；U-MoLT 再拆开记忆构建与预测读取，省掉不用的解码器遍历。700M、400B词元配对实验以232.8B词元达到普通 OLMo3 的最终验证交叉熵，即作者所称1.7倍 token 效率；但64张H20上的完整训练用时110.1→219.2小时，理论浮点运算量2.01倍、峰值活动显存43.6→58.4GiB，尚缺专门收尾的等算力训练。不能称训练快1.7倍。[原文§3–4、附录A／表11](https://arxiv.org/pdf/2611.34923v1)

约113M模型、4,096输入＋64步解码，U-MoLT Hybrid-2摘要总时延0.9966秒，普通模型1.0006秒、U-MoLT自身固定双循环1.4675秒。表7明确给出单H20、BF16、批次1的范围是128输入各条及4,096输入的两条纯MoL；九条4,096 fixed／Hybrid摘要未重新明确硬件条件，不据此作跨硬件比较。混合模式用并行prefill，纯逐词元MoL预填充反而很慢。**建议深入阅读并考虑复现等算力对照与长输出缓存增长**；代码入口已给出，本轮未审完整实现，也未复跑。[表7与代码入口](https://arxiv.org/pdf/2611.34923v1) · [项目](https://github.com/hustvl/MoLT)

<a id="topic-3"></a>
## 后训练

### Sentinel-3B：工具调用要同时验“何时不调用”，较高主分可能隐藏拒调退化

**机构／日期／版本：Sentovara；11月28日，`a2ea4b14a5c6`；Apache2.0。建议深入阅读负结果，考虑复现无关工具采样；通用采用仍待独立测试。** 在SmolLM3-3B `a07cc9a0`上合并rank16 LoRA（低秩适配），5,000条外部函数调用训练样本约三分之一不调用；用xLAM问题配不相关工具构造拒调，删除与7,053条BFCL问题相同或共享连续13词的训练项。新交付是完整合并权重；官方BFCL榜尚未收录，结果为作者运行官方v4／bfcl-eval2026.3.23、vLLM0.31，非独立榜单。[固定卡、训练与四次选模记录](https://huggingface.co/Sentovara/Sentinel-3B/blob/a2ea4b14a5c6af1d4169cadb3d492471a8a03981/README.md)

最值得读的是第一轮仅8%拒调样本：non-live84.23／live64.99看似较高，但无关工具拒调仅25／240及23.87%，因此拒绝发布。最终重复跑non-live82.10、live62.84、多轮4.75，底座79.96／64.77／1.88；相对底座non-live拒调153→189／240、live563→613／884，但**live总分下降1.93个百分点、多轮仍弱**。作者虽预设门槛且列出所有四次尝试，仍在BFCL上反复筛选模型，训练去重不能消除测试集选模偏差；未跑需搜索key的Agentic段，也未给完整硬件／采样配置与原始评测工件。应将拒调与多轮单列，并保留未参与选模的工具集，不能只复刻一个总分。

### Fintan 4B 与 9B 修订：知识更新接上工具调用，保留能力来自路由隔离（含补录）

**机构／日期／版本：Fintan Labs；4B初始工件11月25日、28日正式更新 `d78e4370062d`，9B为27日 `c84a0c88cbeb`；4B及9B旧增量按原日期补录，未把29日宣传链接修改算能力更新。建议深入阅读，考虑小规模复现实验。** 在Qwen3.5底座外维护可卸载LoRA增量与显式路由。本轮把新闻训练答案改成完整句，新增e5-small语义路由、拒绝把晚于知识窗口的问题送进增量、答案值重检；有工具时先让增量答事实，再把事实交给基础模型调用工具。不是合并所有知识进同一持续更新底座。[4B固定更新](https://huggingface.co/fintanlabs/Fintan-4B/blob/d78e4370062d627fc8c32570cb13d9df1055b2b2/README.md) · [9B固定更新](https://huggingface.co/fintanlabs/Fintan-9B/blob/c84a0c88cbeb31d86a596f361c19b075696a85b4/README.md)

同172个新闻事实，9B旧短答案154正确→完整句145，作者指出关键词评分会错拒同义答案，语义读取得约152，不能只挑较高口径。需要学到事实的12个工具任务，事实进入调用0→9；60个未显式点名问题使用事实15→22，同时普通请求误入增量5–6／2,000。4B新闻145／172、工具调用11／12、其中携带正确事实8／12；单A40 48GB、vLLM0.34.0含检查的学习38分钟。4B多事实组合120问35%，低于9B另一更新检查72.5%，不能用旧9B开发集95.8%作同条件对照。[冻结卡的逐项结果与失败](https://huggingface.co/fintanlabs/Fintan-4B/blob/d78e4370062d627fc8c32570cb13d9df1055b2b2/README.md)

其1,290道一般能力检查全部走原底座，分数接近是路由隔离证据，**不证明增量本身无遗忘**；题目与事实一起公开，只验证小规模构造知识和单次作者运行；9B卡的旧快速启动／vLLM表仍列不同的172问成绩，本条只使用明确标注27日更新的表，不把旧表拼成这次更新收益。卡标Apache2.0并提供路由源码／标准适配器／检查问题，核心学习引擎以Linux编译件交付、完整训练实现不可审。复现重点应为未知措辞、误路由、事实更新／冲突和组合失败，而不是仅重复公开事实回忆率；普通请求若误入增量可退化。

<!-- item:2611.34746|后训练 -->
### BRIAR：把树采样预算投向仍有分歧的推理前缀，压缩已解决之后的冗余（补录）

**机构／日期／版本：吉林大学；2026-11-25，2611.34746v1。** 用前缀成功概率的鞅结构指导分叉，在线性复杂度的两遍树平滑中估计节点价值，仅在达到“吸收”条件后的后缀施加长度优势，避免全局长度惩罚损伤前段推导。Qwen3-4B、DAPO-Math-17k、8K生成预算、16张A100 80GB、三训练种子，作者五基准汇总48.1对DAPO43.7、同GPU小时／步DAPO45.1，平均输出3,380→2,410词元；评测混用MATH／Olympiad的Pass@8和AIME／GPQA的Pass@16，不能解释为统一pass@1。[原文§4–6、附录C](https://arxiv.org/html/2611.34746v1)

作者的2.5倍指达到同一AIME24准确率所需GPU小时，树rollout每步仍生成更多词元；0.11毫秒／树是CPU求解器时间。理论不等于实际吸收判断永不出错；确定性奖励、段落可分割、最长14B实验和多轮工具环境的边界仍在。**建议考虑复现匹配预算和错误吸收率**，优先检验价值估计带来的收益，再测后缀压缩，不能只核输出缩短。

<!-- item:2611.34341|后训练 -->
### 客服 GRPO：先验证人工回答中的事实，再把可见证据变成奖励（补录）

**机构／日期／版本：T-Tech；2026-11-25，2611.34341v1。** 人工坐席掌握模型看不到的信息，直接模仿不一定可学；作者把人工回答拆成主张，未验证项用于修知识库／工具，验证项作为覆盖目标，事实精确率依据Agent实际检索到的证据打分。Qwen3.6-27B离线文本回答的幻觉标记率SFT13.6%→最终GRPO8.6%，回答率60.2%→88.9%，但意图匹配80.4%→71.5%，收益存在权衡。[原文§3–5、表1／4](https://arxiv.org/html/2611.34341v1)

8天随机产品A/B的17,552对17,745段会话，自动解决63.3%→80.8%，差17.5个百分点、95%区间16.4–18.8；对照是既有流程机器人，不能把整套系统收益全部归于GRPO。另一轮选模中，离线风格偏好更好的模型，在线自动解决反而较差。单机构、单语言、推荐奖励客服业务，数据私有且依赖外部判别模型；只检索和回答，不执行服务操作。**建议深入阅读奖励设计和在线选模负结果**，采用前应重建自身可见信息边界及人工审核口径。

<!-- item:2611.34183|后训练 -->
### CoT 向量跨模型投影：学生只训练线性投影器，仍需要教师任务监督与目标支持集（补录）

**机构／日期／版本：东南大学；2026-11-25，2611.34183v1。** 先在冻结教师上用完整任务训练集的解题过程与答案学习任务向量，再冻结向量与学生，用200个训练样本的最终答案训练无偏置线性投影器；学生不需要逐样本教师输出，但整个方案仍有教师侧训练成本。Qwen2.5数学基座的提升10.37–21.98个百分点；7B-Instruct在四代码集增加3.23–4.67点，7B基座在LiveCodeBench／DS-1000无改善。[原文§3–4、表6／7](https://arxiv.org/html/2611.34183v1)

层与注入尺度在各评测集划出的带标签支持子集上选择，报告其余互斥样本；这不是完全零目标评测调参。随机同范数向量投影和直接学生向量对照较弱，支持教师向量有作用，但尚缺多随机种子和可比端到端训练／服务成本证据。**建议小规模复现同一支持集预算下的向量、LoRA与蒸馏对照**。本轮HTML传输多次截断，已读主要方法和结果段，完整参考文献与附件仍待恢复。

### NeMo RL把AutoModel接入单控制器full-batch GRPO

**项目／合入UTC／版本：**NVIDIA-NeMo/RL；#4963 2026-11-28T12:23:05Z，`7ffda4a424ef`。[PR #4963](https://github.com/NVIDIA-NeMo/RL/pull/4963)。

AutoModel新增begin/train_microbatch/finish/abort生命周期，V1与单控制器（SC）共用前后向与裁剪helper，完整DP分片batch只提交一次。支持文本GRPO、全参数FSDP2及EP（验到16）、固定microbatch、BF16/FP32和分离异步vLLM；拒TP/CP/PP、LoRA、量化、打包、动态批、VLM、token capture与蒸馏，所以score-centering和sampler replay也不可用。dispatch或commit失败即退出从checkpoint恢复，不具备运行中回滚续训。16训练GPU的Qwen3.5-35B-A3B六步真实batch重放在梯度、参数、优化器、随机状态上逐位一致；H100 nightly与单seed数百步reward支持集成，非留出能力等价证明。lookahead1表中Qwen每步130→67秒、Nemotron84→44秒来自独立采样负载，不能当固定工作加速；后段训推KL上升，MoE gate-bias更新只做单测且训练设因子0；Qwen LA1还含A_log及外部vLLM FP32 prefill-conv修正，LA0早于这些修正，不可把全部差异纯归lookahead。建议异步GRPO系统深入阅读并复现完整batch提交、版本滞后和恢复。

### Prime-RL避免ModelExpress广播前清空CUDA缓存

**项目／合入UTC／版本：**PrimeIntellect-ai/prime-rl；#4823 2026-11-28T02:16:35Z，`93a6e02ab962`。[PR #4823](https://github.com/PrimeIntellect-ai/prime-rl/pull/4823)。

ModelExpress发布rank局部分片无需逐层全量gather，故只保留synchronize，跳过原来每次empty_cache；文件系统／NCCL广播仍清缓存以保留约50GiB临时空间。B200、DeepSeek-V4-Flash284B、1训练节点加2聚合DP8/EP推理节点、16个热步p50，trainer step26.88→15.26秒；广播13.23→7.60、前后向13.56→7.34秒，来自少做driver释放／重映射。峰allocated均144.80GiB，reserved约150.3GiB；不是把该收益外推其他同步后端。建议该栈考虑复现，检查内存峰值与长跑碎片。

### Prime-RL在CP下减少索引器和稀疏输出头的重复主机工作

**项目／合入UTC／版本：**PrimeIntellect-ai/prime-rl；#4811 2026-11-28T01:12:30Z，`2f452fac6393`；#4813 2026-11-28T01:04:11Z，`18fe68a30fc5`。[PR #4811](https://github.com/PrimeIntellect-ai/prime-rl/pull/4811) · [PR #4813](https://github.com/PrimeIntellect-ai/prime-rl/pull/4813)。

CSA每层不再all-gather后.tolist同步，而在PackedContext一次复制序列长度到host做均衡计划；logits仅按chunk最大真实行宽分配，DeepSelect按行尾读。B200单节点CP8/EP8、262K行、十层全CSA模型、激活重算、3microbatch，前后向中位7.34→6.02秒，索引器两类布局30.7/27.5→8.4/7.7ms且top-k逐位相同；八层仅三CSA的混合模型收益在波动内。另稀疏LM-head支持检查只扫本CP分片，support在准备线程pin并异步H2D；八层混合模型同长度3microbatch，前后向5.21–5.85→4.28–4.83秒，主要省每步约1秒固定host开销。这两项是分别对照，不能相加；假数据、小层数与非确定MoE梯度限制泛化。建议长上下文RL深入读主机同步和实际行宽，按真实CSA比例复验。

### verl-SpeCo将草稿特征生产与训练拆到不同主机

**项目／合入UTC／版本：**verl-project/verl-SpeCo；#149 2026-11-28T15:10:26Z，`65827ffe305c`。[PR #149](https://github.com/verl-project/verl-SpeCo/pull/149)。

standalone Ray工作流新增显式跨机放置、shared files／Mooncake Store异步特征交付、有界队列和逐rank读取确认，全部消费者物化后才释放生产buffer；加强检查点发布、保留及resume校验。两昇腾主机，生产4卡DP4/TP1、训练2卡DP2，每步4个32768容量packed row、每row16样本，25步1600样本：共享文件649.852秒，Store TCP367.862秒（1.77倍端到端）；HCCS Direct395.567秒且标provisional。100row均32704有效token，step25存盘17.624秒、权重和优化器在盘验证；未披露具体NPU型号，不能跨硬件比较，短跑也不足证明多故障恢复。建议草稿训练解耦团队深入阅读并复现冷恢复与消费者失败，不把实验HCCS后端当普遍成熟能力。

### Miles让NVFP4 STE保留原参数的FP32融合权重梯度

**项目／合入UTC／版本：**radixark/miles；#5080 2026-11-28T07:04:39Z，`863ec92c2870`。[PR #5080](https://github.com/radixark/miles/pull/5080)。

GLM-5.2 W4A16 RL五层配方取消fusion opt-out，TE把每microbatch的wgrad直接加到原参数FP32 main_grad，前向和输入梯度仍用QDQ权重。八B300环境的双microbatch对照用129/128乘积，要求融合保留1.01568603515625，而非BF16中间舍入的1.015625，并检查原参数hook。五层E2E只是集成smoke，配方主动关闭logprob、权重等价和KL checker；不能据此证明744B全模型质量或训推一致性。建议低精度RL团队深入读STE与梯度别名，考虑复现非零梯度精度及真实loss。

### TorchTitan撤回提前落地的vLLM0.33 KV-offload适配

**项目／合入UTC／版本：**pytorch/torchtitan；#6428 2026-11-28T08:48:57Z，`b3e6a66dd65e`。[PR #6428](https://github.com/pytorch/torchtitan/pull/6428)。

更正／状态更新：此前#6389删除Mooncake无forward保存workaround并改等待队列，但其依赖的vLLM0.33升级尚未落地；main实际pin为1.0.0.dev20261107。提前合入会访问不存在的kv_holding_waiting、让TP rank按本地请求ID选不同头、并漏无forward步的保存。此次完整revert还原三项，776个CPU RL测试通过，无新GPU offload实测。应按当前pin保留workaround，待升级再重落；不能继续把#6389描述为当前main已安全移除兼容代码。建议依赖KV-offload者优先核对实际pin。

### TorchTitan拒绝不匹配温度的SGLang旧策略logprob

**项目／合入UTC／版本：**pytorch/torchtitan；#6375 2026-11-25T06:01:00Z，`354482e8a9ee`。[PR #6375](https://github.com/pytorch/torchtitan/pull/6375)。

补录：SGLANG_RETURN_ORIGINAL_LOGPROB=1返回温度变换前logprob，而TorchTitan按softmax(logits/T)计算策略比；T≠1即无声错配。现在generator进程直接读SGLang sampler实际module常量并拒绝该设置。例logits[2,1,0]、T0.8，token0概率约0.73对0.67，单token比值约偏10%。741个CPU RL测试通过，未新增模型训练比较；温度≤0另有验证。建议从其他RL框架迁移环境配置者优先核查，不把某框架的推荐变量全局复用。

### verl补齐权重同步profiling，并修SGLang教师请求与低共享内存CE

**项目／合入UTC／版本：**verl-project/verl；#8737 2026-11-27T02:15:44Z，`94e472671982`；#8876 2026-11-27T01:46:40Z，`cccc7ecba32e`；#8860 2026-11-26T06:43:00Z，`2d0283f89d7e`。[PR #8737](https://github.com/verl-project/verl/pull/8737) · [PR #8876](https://github.com/verl-project/verl/pull/8876) · [PR #8860](https://github.com/verl-project/verl/pull/8860)。

三项回溯补录。V1 PPO profiler延续至on_step_end权重同步，新增update_weights阶段且异步wrapper跨await保留上下文，避免把同步成本漏算。在线策略蒸馏教师不再向SGLang传vLLM专用detokenize，否则0.5.20拒未知字段而中止；vLLM侧既有setdefault仍提供False。融合linear交叉熵反向增加1/2/3stage配置，避开114720字节超L20／RTX PRO6000的101376共享内存上限，并在autotune基准间清原子累加梯度。具体性能改善未在这三份正文量化，不能把通过编译当质量复验。建议profiling、SGLang OPD和受限共享内存设备用户分别核对对应路径。

### NeMo RL接入视觉代码环境，默认依赖与长上下文尚待完整闭环

**项目／合入UTC／版本：**NVIDIA-NeMo/RL；#5122 2026-11-28T12:03:28Z，`74dba2166421`。[PR #5122](https://github.com/NVIDIA-NeMo/RL/pull/5122)。

新增Chart2Code、MMSVG、Image2Struct LaTeX、Design2Code数据适配及single-answer／OpenCode多轮混合route，原图和prompt保留，私有评分元数据不进策略输入；保持原GRPO数学。默认32768输出／65536总词元，但原16learner rank三步、48评分episode（37条有梯度）的smoke只用8192／16384并覆盖外部Gym源码和依赖。当前Gym pin不含所需API，需按固定公开Gym commit部署；新默认长度、干净lockfile、checkpoint恢复及长期收敛未获该smoke验证。最新版新增CPU配置／路径守卫不代表GPU复跑。建议视觉Agent训练团队深入读数据与评分绑定，继续观察默认依赖闭环。

### OpenRLHF和TRL修数据／适配器边界，GPU证据仍各有范围

**项目／合入UTC／版本：**OpenRLHF/OpenRLHF；#1429 2026-11-27T01:19:38Z，`64c6767447bc`。[PR #1429](https://github.com/OpenRLHF/OpenRLHF/pull/1429)。

补录：SFT数据的prompt和completion分别归一化成user／assistant消息，修list+string或string+list在模板前拼接崩溃。真实HF tokenizer与本地模板的CPU回归覆盖四种组合，两混合格式由失败转通过；只验证渲染和completion提取，未跑模型训练。建议接多来源聊天数据的SFT配方考虑采用并检查assistant mask。

### TRL兼容远端vLLM新logprob格式，Harbor可选LoRA增量同步

**项目／合入UTC／版本：**huggingface/trl；#8573 2026-11-25T16:51:48Z，`1757ede4e367`；#8611 2026-11-27T12:29:38Z，`a0e698f317c8`。[PR #8573](https://github.com/huggingface/trl/pull/8573) · [PR #8611](https://github.com/huggingface/trl/pull/8611)。

补录：AsyncGRPO对top-k／top-p的generate端点逐条接受旧token字符串与新token_id字段，不再用trainer本机vLLM版本推断远端格式；0.31和0.34各完成3步。Harbor Jobs新增可选--vllm-lora，校验rank／滞后、max_loras=max_staleness+2并启用运行时adapter更新；默认仍整权重合并同步，该入口只有CPU验证、GPU smoke待跑。建议跨版本GRPO优先核API，LoRA成本优化继续观察真实同步和版本覆盖。

### vLLM重新连接先销毁旧通信器，稀疏传输开放后端钩子

**项目／合入UTC／版本：**vllm-project/vllm；#64335 2026-11-28T03:38:58Z，`c2c0b040278f`；#70341 2026-11-28T02:31:39Z，`37ee9b5d8387`。[PR #64335](https://github.com/vllm-project/vllm/pull/64335) · [PR #70341](https://github.com/vllm-project/vllm/pull/70341)。

NCCL及sparse NCCL重复init前先shutdown，修trainer崩溃未显式关闭导致每worker遗留通信器。两B300、Qwen3-0.6B eager、八次重连，旧server约每轮再涨630MiB，新固定在首连+2376MiB；稀疏引擎相同改动无单独重连测试。另抽出process-group、endpoint和current-stream小hook，供Ascend等复用验证／rendezvous清理而不整方法复制；这只是可扩展接口，不是HCCL后端已上游交付或性能改善。建议长寿命RL服务优先核重连资源和后台失败。

### vLLM keep暂停保留多模态处理缓存，同时清权重相关缓存

**项目／合入UTC／版本：**vllm-project/vllm；#70421 2026-11-28T20:41:40Z，`f794b8ad7b22`。[PR #70421](https://github.com/vllm-project/vllm/pull/70421)。

mode=keep保留排队请求时若清SHM processor ring，新图片会覆盖旧handle并杀引擎。现在前后端同步保processor缓存，但clear_cache=True仍抢占running并清prefix／encoder，确保权重更新后不复用旧KV或视觉特征。B300定向回归与真实scheduler/cache CPU对照支持此区别；全缓存套件还有两边相同的环境失败和stall。sleep(level>=1,mode=keep)相似路径未修。建议多模态异步RL优先考虑采用，分别验pause和sleep生命周期。

<a id="topic-4"></a>
## 推理与部署

### vLLM让SM100/103的BF16索引器默认走DeepSelect

**项目／合入UTC／版本：**vllm-project/vllm；#66352 2026-11-28T18:33:43Z，`63bcaee47419`。[PR #66352](https://github.com/vllm-project/vllm/pull/66352)。

auto后端在稀疏prefill直接对BF16 logits排名，省FP32转换；显式后端、decode及批不变模式不变，dense路径把NaN产生的越界index屏蔽成−1。DeepSeek-V4.1-Flash1017、2×B300/TP2、MXFP4 indexer cache、DSpark5、512K prefix hit后新增8064token、并发1、token-id请求，四轮TTFT中位少3.4–5.3%。B200真实logits核1.71–7.31倍不能替代端到端数；e2e未测1M或PCP，GSM8K与六passkey点未变也不等于所有质量等价。建议长前缀增量prefill复现并检查top-k值／并列index与NaN。

### vLLM让Bailing线性注意力在一次prefill内导出检查点

**项目／合入UTC／版本：**vllm-project/vllm；#69244 2026-11-28T09:12:36Z，`d9c167204953`。[PR #69244](https://github.com/vllm-project/vllm/pull/69244)。

请求已逐条执行，现按checkpoint offset把lightning prefill分两次，保存中间state，使scheduler不必在最后Mamba边界再拆一步；任意offset声明alignment1。Ring-2.5-1T、TP8、8204token冷prompt、热JIT后：8B300 TTFT0.831→0.588秒，8MI355X0.605→0.506秒；代价为每请求多检查点块，KV token容量少4.70%。检查点对同offset截断prefill逐位相同，但拆分后完整输出非逐位等价；核本身对FP64参考约1e-2误差，split未更差。prefix-hit复测未复现早期退化，未验并发吞吐／PD／完整能力。建议混合模型缓存深入读容量和分步权衡。

### vLLM UMBP先查首rank，减少长prompt的跨rank空查询

**项目／合入UTC／版本：**vllm-project/vllm；#67943 2026-11-28T14:11:41Z，`c5cd1ed2d526`。[PR #67943](https://github.com/vllm-project/vllm/pull/67943)。

先向首rank查询全部对象，其他rank仅查首rank持有集合；保留每对象自己的key数，未知仍None，lazy-offload residency检查仍逐rank以发现不可用端。Kimi-K3.1-Pro、MI355X单节点TP8/DCP8、c48一小时，同机在hybrid restore+新水位基线上17403→17874token/s/GPU（2.7%），prefix命中近似相同；4.8%跨节点与7.9%单次P/D结果混有不同背景和长时排队，证据较弱不作为单补丁稳定收益。383/380单测及两GPU20项integration支持查询与DP隔离。建议同步lookup成为host瓶颈者复现固定负载及尾延迟。

### vLLM ROCm MegaMoE接动态EPLB，并修逐层失衡门禁

**项目／合入UTC／版本：**vllm-project/vllm；#70258 2026-11-29T02:02:31Z，`728ed0bb3b4b`；#70343 2026-11-29T02:01:49Z，`f8b8d6982fa0`。[PR #70258](https://github.com/vllm-project/vllm/pull/70258) · [PR #70343](https://github.com/vllm-project/vllm/pull/70343)。

DeepSeek-V4.1的AITER MegaMoE可复用EPLB物理slot、热专家复制和原位迁移；DSpark草稿层不重平衡。ROCm同步门禁改为逐层取最忙rank后汇总，避免不同层热rank互抵而在首次后总跳过。8MI355X、DSV4.1-Flash DEP8、AgentX c512、20分钟单轮／配置、torch_nccl同步EPLB，R0／R8吞吐相对关闭+4.6%／2.0%，p90交互+5.2%／6.4%，一次搬迁0.3–1秒，EPLB buffer使KV容量少8%。该表已叠门禁修复；离线估计15.7%不是实测端到端，默认async路径也无此门禁。建议该MoE服务考虑复现迁移、内存和长时质量。

### vLLM RDNA4获得Octave压缩KV和Gemma4宽头分段注意力

**项目／合入UTC／版本：**vllm-project/vllm；#67844 2026-11-29T03:26:18Z，`dbec96b35c83`；#62666 2026-11-28T14:08:54Z，`88c83af2eee8`。[PR #67844](https://github.com/vllm-project/vllm/pull/67844) · [PR #62666](https://github.com/vllm-project/vllm/pull/62666)。

Octave为gfx1200/1201加原生HIP dense/QSA核；实际runtime证据集中gfx1201，gfx1200仅编译。两R9700/TP2、Qwen3.8-27B-FP8、每卡同7.82GiB KV预算，K3V4每head/token248字节，对BF16的1024、FP8的512，engine容量786432对236700／445098。它优化容量，历史多轮吞吐有得有失；dense额外FP32 split workspace最高2GiB/卡，实测总进程显存还可更高，首次需hipcc，不支持SWA等多项功能。另一可选ROCM_SEGMENTED_ATTN把Gemma4混D256/512几何和cache-only reader接通；两R9700、八轮每轮新增2048入512出、c1/2/4/8、两次重启的历史对照相对当时自动Triton明显加速，但未在最新rebase重测，也非与并行优化PR直接比较。建议RDNA长会话用户复现容量、显存峰值和精度，避免把压缩率写成速度倍数。

### vLLM QSA FP8缓存现在默认也量化Q

**项目／合入UTC／版本：**vllm-project/vllm；#70349 2026-11-28T09:53:55Z，`12aa0b19f8a5`。[PR #70349](https://github.com/vllm-project/vllm/pull/70349)。

NVIDIA Qwen4Exp QSA在FP8 KV时prefill/decode都用FP8 Q，无额外开关；qsa_prepare同launch直接写，SM100/103 prefill因此可用FlashInfer PrimTS，其他NVIDIA走相应Triton，AMD不变。TP1 B300、8K prefill步170.9→152.5ms；核2.6–3.9倍不是整模型倍数。真实激活对FP64注意力均值输出误差从约1.15–2.04%升至1.28–2.20%；GSM8K/NLL有限比较与MRCR波动不证明无质量代价，早head计时还遇到机器间歇性减速。Ampere/Ada未硬件验证，E5M2等错误uint8格式现在明确拒绝。建议先复现任务精度和长上下文检索，再评价新默认收益。

### vLLM Qwen HC改warp分工和PDL触发，收益依批量而变

**项目／合入UTC／版本：**vllm-project/vllm；#70329 2026-11-28T08:19:30Z，`c6dbe55260ba`。[PR #70329](https://github.com/vllm-project/vllm/pull/70329)。

在已合入HC核之上，让静态权重预取先行、不同warp分别生产／MMA／TMEM epilogue，并把combine_norm的PDL下游触发移早；SM100 down路径门槛由M>48改M>=9。B300链式冷L2微基准M48–2048快1.0–6.1%，大形状中性；4B300 TEP4、Qwen3.8-Flash-Next FP8、MTP3、FP8 KV/indexer、8192入1024出，c16/64吞吐+2.0/1.8%，c1+7.9%来自早触发。不能与昨天#70160收益相加，TP1基本约1%或无收益，GSM8K只支持所测范围。建议该Blackwell拓扑定向复现。

### vLLM融合GDN支持16token验证窗口

**项目／合入UTC／版本：**vllm-project/vllm；#70253 2026-11-28T05:21:54Z，`70b67cf80585`。[PR #70253](https://github.com/vllm-project/vllm/pull/70253)。

融合GDN MTP核上限9→16，避免block16 DFlash/DSpine回退；共享数组改按窗口动态分配，FP32 state部分设备需超过48KiB显式opt-in，并修1CTA/SM布局。单RTX A6000、Qwen3.5-9B、DFlash15草稿、两轮反序，c1/4/16输出吞吐+1.6/2.9/1.2%；4/9token核输出state逐位不变，200题GSM8K仅smoke。GB10的V-split测试是另一用户回执，作者未跑H100服务，ROCm未验；不能按8–9%单核收益外推系统。建议block16投机用户考虑复现state写入带宽与接受率。

### vLLM允许MiniMax单核decode使用规范KV的UMBP恢复

**项目／合入UTC／版本：**vllm-project/vllm；#68646 2026-11-28T14:42:25Z，`d9a5e16ca21b`。[PR #68646](https://github.com/vllm-project/vllm/pull/68646)。

单核直接按固定布局读缓存，只有声明only_restores_canonical_kv且MultiConnector全部子项都满足时才放行；M3／M3.1均用既有monokernel。4MI350X/TP4、32题32K NIAH，两次之间仅清GPU前缀：第二轮99.61%prompt从外部恢复且无load失败，M3.1两模式及M3 embedded均32/32；M3 standalone第二轮31/32，一题改判prompt injection原因未定。外部fetch比例是token来源不是显存省99.61%，无吞吐对照。建议该组合复现逐题答案、load错误及真实缓存布局。

### vLLM缓存视觉位置插值，并保留热加载和图指针

**项目／合入UTC／版本：**vllm-project/vllm；#70136 2026-11-28T10:05:05Z，`8a60de0605ea`。[PR #70136](https://github.com/vllm-project/vllm/pull/70136)。

SAM/DeepCLIP/Step3共用有界插值位置embedding缓存，默认每模块16MiB，capture时不逐出，热重载原位refresh保data_ptr，剩余预算在KV sizing前预留。昇腾910 BF16、200次warm调用，插值约0.22–0.79ms→0.0011ms，只是算子缓存命中；本地无CUDA，CUDA／ROCm图路径依CI，未给完整多模态TTFT。建议高分辨率重复尺寸、热更新服务考虑采用并验缓存失效。

### vLLM修EP在线重量化的非本地专家参数查找

**项目／合入UTC／版本：**vllm-project/vllm；#70018 2026-11-28T06:34:12Z，`34de807b7dbd`。[PR #70018](https://github.com/vllm-project/vllm/pull/70018)。

本地专家已转完释放源参数后，后续非本地checkpoint entry仍先lookup便崩溃；现在重量化时先跳非本地逐专家条目，同时保留需要各rank共用的input scale，fused条目和普通加载不变。PR展示模型启动验证命令，未给完整能力／吞吐结果。建议在线量化加EP用户考虑采用并验所有checkpoint mapper及scale。

### vLLM扩展x86量化MoE路由和Rubin Inkling2核选择

**项目／合入UTC／版本：**vllm-project/vllm；#69889 2026-11-28T07:14:31Z，`cfbc42099afe`；#70185 2026-11-28T10:46:37Z，`3a0b7f12c15e`。[PR #69889](https://github.com/vllm-project/vllm/pull/69889) · [PR #70185](https://github.com/vllm-project/vllm/pull/70185)。

x86 INT4/INT8专家允许DeepSeekV3式sigmoid+修正bias+grouped top-k，Zentorch额外补内部评分项；Xeon8592+上LFM2.5-24B-A2B的W8A8/W4A16从拒加载到可跑，400题GSM8K与BF16区间重叠，没有CPU速度对照。独立Rubin适配为Inkling2选SM107 FlashInfer库及NVFP4/MXFP8六tile核，需另项attention API修复；FlashInfer0.7.4、Torch2.16dev+cu135在Rubin90项模型／MoE测试通过。建议相应硬件用户复现，不把CPU路由allowlist与Rubin支持当同一后端或性能证据。

### vLLM延迟diffusion prompt-logprob输出，并明确拒绝PP>1

**项目／合入UTC／版本：**vllm-project/vllm；#69143 2026-11-28T15:11:40Z，`162277e73f25`。[PR #69143](https://github.com/vllm-project/vllm/pull/69143)。

Nemotron diffusion prefill不出token，却已返回prompt scores，违反scheduler既有“完整prompt分数随token输出”契约；diffusion子类现在保留分数至第一token，维持TTFT语义。配置与同步／异步调度回归通过，PP>1配置改明确拒绝，其PP等价测试是strict xfail，不是支持通过。建议diffusion LLM用户采用并核prompt-logprob契约，继续观察流水线支持。

### SGLang仅租住实际恢复窗口，提高Mooncake有限池保留率

**项目／合入UTC／版本：**sgl-project/sglang；#53586 2026-11-28T15:55:46Z，`8f77620bfa72`。[PR #53586](https://github.com/sgl-project/sglang/pull/53586)。

TRAILING_PAGES先无租probe，共同恢复点确定后只lease实际尾窗；被逐出则回完整lease查询，旧Mooncake无batch_probe_key继续旧路。DSV4.1-Flash TP4/EP4、DSpark、RDMA linker、64会话×20轮、4096首prompt后每轮+1024、8GB池，cached token相对无限池89.7→99.9%，6GB71.5→99.7%；每rank lookup p50同时1.08→1.35ms／0.98→1.42ms。未给硬件型号和吞吐，不可当无代价加速；跨rank交集更浅时读取的窗仍可能未租。建议受容量压力的缓存系统深入读lease与恢复一致性，定向复现多rank逐出。

### SGLang将prefill_complete延迟分配扩到PP prefill

**项目／合入UTC／版本：**sgl-project/sglang；#45337 2026-11-29T00:46:44Z，`de631c3be6a2`。[PR #45337](https://github.com/sgl-project/sglang/pull/45337)。

解码端KV在prefill完才预留的policy，现允许流水线prefill并用PP0广播决定parked请求的checkpoint/finalize，避免stage缓存分歧；Success由传输worker按真正完成发送，省scheduler流水释放等待，同时修attention-DP宽度验证。四GB300的allocation及PP2／attention-DP2+EP2测试各8项通过，六卡通用PP E2E未跑；GLM5.2同族拓扑效果不能外推所有负载。abort与recompute共rid的晚窗口等问题仍另留修复，decode端PP与全部KV池也非任意支持。建议长prefill P/D服务深入读分配时点和跨stage完成协议，先测取消／缩容／重计算。

### SGLang NIXL接通DSA按页分片与按层拆缓存

**项目／合入UTC／版本：**sgl-project/sglang；#52858 2026-11-28T09:53:47Z，`3a4e48b168c0`；#52863 2026-11-28T04:19:27Z，`5196f54e650a`。[PR #52858](https://github.com/sgl-project/sglang/pull/52858) · [PR #52863](https://github.com/sgl-project/sglang/pull/52863)。

复用Mooncake的owner／layer映射：interleave CP rank只向对应decoder slot发送target／draft indexer页；layer-split按真实target层范围映射，draft只由末CP rank送尾部，KV cell几何不符即拒绝。两PR正文极简，实际patch增加CPU逐字节内存copy和碎页映射测试，不含GPU/RDMA或真实模型性能回执；GPU NIXL被允许，NPU仍限Mooncake，PP等既有守卫继续约束。建议做DSA P/D扩展者深入阅读映射契约，采用前复验异构TP/CP和真实传输。

### SGLang支持linker运行中挂卸，Rust树接入KV分片

**项目／合入UTC／版本：**sgl-project/sglang；#44526 2026-11-28T05:13:37Z，`8355306d9a12`；#53553 2026-11-28T03:52:25Z，`71b149cb3009`。[PR #44526](https://github.com/sgl-project/sglang/pull/44526) · [PR #53553](https://github.com/sgl-project/sglang/pull/53553)。

空闲服务可通过admin attach/detach重建启动时声明的外部linker，跨attention组形成共同成功／失败决策，detach失败停止scheduler而不混合恢复；attach为脱离期新增节点补hash。H200小模型在Python/Rust树均验旧／新prefix重新命中，DSV4 TP4注册E2E仍待执行。另一项补Rust rotation_phase_of，KV分片默认可用Rust树；四B300 P TP2 sharded→D TP2及HiCache恢复4928token对照通过。二者都不是性能倍数发布；建议缓存维护窗口及分片团队复现hash回填、页owner与部分rank失败。

### SGLang Paged Experts纳入核内合并输出，仍有多wave舍入差

**项目／合入UTC／版本：**sgl-project/sglang；#53398 2026-11-28T17:25:29Z，`3a2a5673358e`。[PR #53398](https://github.com/sgl-project/sglang/pull/53398)。

RunnerContract增加combines及配置／格式验证hook，out-of-wave route用超出本地专家id或零权重屏蔽，每条路由不再每wave重复算；多wave输出FP32累积后一次cast。当前FlashInfer CUTLASS只接未量化专家，量化格式拒绝；其所谓FP32 output实际写16bit的上游问题尚待所pin发行版修复，所以每wave仍先舍入。RTX5070Ti tinyBF16 QwenMoE一wave与普通层相同，8slot多wave只有74%decode token相同、prompt logprob中位差0.026，206项测试不消除该算法数值差异。建议专家卸载系统深入阅读契约，采用前补任务质量和跨wave精度。

### SGLang取消Hopper默认FlashInfer all-reduce融合

**项目／合入UTC／版本：**sgl-project/sglang；#51146 2026-11-28T11:18:22Z，`2800baa29705`。[PR #51146](https://github.com/sgl-project/sglang/pull/51146)。

新custom all-reduce push/pull路径已改变竞争基线，SM90自动融合在已测MoE配置没有稳定优势，部分负载反慢；现只SM100自动开启，Hopper显式flag仍可选。4/8H200对照含Qwen、GLM、Laguna、DeepSeek，Qwen3.6低并发最多−4.9%旧融合吞吐，DSV3.1 c64旧融合反慢8.2%；dense Qwen3.5 TP4 c16关融合仍可能+1.1%时延，c128则少约4.9%，不是所有点无退化。多节点和Blackwell未测，原融合已测更优的旧benchmark不能移用于新基线。建议升级后按现基线复测collective选择。

### SGLang降低投机host步开销，路由器复用DeepSeek分段token缓存

**项目／合入UTC／版本：**sgl-project/sglang；#50032 2026-11-28T01:22:34Z，`616acaa0abc3`；#53622 2026-11-28T02:05:09Z，`85d82e2a5cd4`。[PR #50032](https://github.com/sgl-project/sglang/pull/50032) · [PR #53622](https://github.com/sgl-project/sglang/pull/53622)。

scheduler字段快照、采样元数据复制、图buffer view和零宽tensor复用减少Python工作，host已知token数免device scalar重复计算；环境变量冻结仍是可选项，raw环境更新不见且可能引torch.compile重编译。GB300/DSV4.1-Flash/DSpark5、8K入1K出、固定接受3.51和expert routing，旧plugin栈单项步2566.6→2542.2µs约1%；更快但未完全上游的栈2770.6→2560.8约7.6%，不能当所有部署收益。router另在token-id探针一致后用L1缓存DeepSeek纯文本渲染段，多模态保原路；合成590K工具聊天encode394ms→fast+L1后续4.6ms仅CPU编码，无服务端到端实测。建议先确认host bound与token-id等价再复现。

### SGLang QSA共享verify读入，Hopper BF16 DSA小batch拆top-k

**项目／合入UTC／版本：**sgl-project/sglang；#46631 2026-11-29T01:05:43Z，`49b9657aba94`；#43917 2026-11-28T01:59:46Z，`2aa2b83678d3`。[PR #46631](https://github.com/sgl-project/sglang/pull/46631) · [PR #43917](https://github.com/sgl-project/sglang/pull/43917)。

Rubin SM107的QSA四verify行共享一次压缩key读取，仅page16/head128、64–380且4整除等形状；VR200/QwenFlashNext NVFP4/TP1、FP8 KV、MTP4，64K/c64 decode步18.14→17.23ms约−4.6%，logits sweep逐位一致，无其他硬件泛化。独立SM90 BF16 DSA当tokens×padded_heads≤1024改split-topk+combine填满SM；8H200/GLM5.3Flash TP8、8192入1024出、强制接受长5，c1交互+11.1%、c16+0.6%，不是自然接受率负载，GSM8K仅候选97.27%无配对baseline。建议稀疏小batch核热点定向复现，二者硬件和算法不同不叠收益。

### SGLang HIP投机verify用无排序top-p和多行softmax

**项目／合入UTC／版本：**sgl-project/sglang；#46808 2026-11-29T04:30:19Z，`ee36913c18c8`。[PR #46808](https://github.com/sgl-project/sglang/pull/46808)。

概率非负FP32的位序可做十轮二分找pivot，省sort+cumsum，仍保留所有≥pivot token；极限rounding边界可与排序差1token，top-k仍排序。MI355X、GLM5.3词表154880、384verify行，top-p4426→739µs、温度softmax261→129µs；多词表扫max error约1.1e-6。服务Agentic收益较核小，原基线叠多项本地补丁，decode tracing也含额外改动；GSM8K单轮不能证明采样分布完全不变。建议ROCm非贪心投机考虑复现边界概率和真实prefill占比。

### SGLang beam decode图化、减少同步，并修超大KV地址

**项目／合入UTC／版本：**sgl-project/sglang；#53659 2026-11-28T04:44:29Z，`c9baed35b175`；#53660 2026-11-28T06:00:17Z，`e5d5f4b02e0f`；#53658 2026-11-28T03:06:16Z，`8d4ad5230c5d`。[PR #53659](https://github.com/sgl-project/sglang/pull/53659) · [PR #53660](https://github.com/sgl-project/sglang/pull/53660) · [PR #53658](https://github.com/sgl-project/sglang/pull/53658)。

beam独占runner可选捕获静态beam图，纯beam批免普通sampler，pinned上传减host同步并破Req/BeamGroup循环；混合常规请求回原路径，SM120 QuACK和splitKV额外可选。B300/Qwen3-0.6B、256beam、2048prompt，图路径c1–8延迟约−67%至−23%属于特定beam负载；SM120独立作者旧head验证，当前head未跑对应硬件，TP>1等未验。另KV元素地址达到2^31时才用int64，修默认大pool非法访问；B300旧600–900请求崩、新3600通过，小pool保持原核。建议beam业务考虑复现输出排序、图内存和大pool，勿外推普通采样。

### SGLang修MXFP4 TP块padding与NVFP4后端解析

**项目／合入UTC／版本：**sgl-project/sglang；#52877 2026-11-29T02:17:53Z，`5b1cec9521b2`；#45520 2026-11-29T02:17:46Z，`2814704596e0`。[PR #52877](https://github.com/sgl-project/sglang/pull/52877) · [PR #45520](https://github.com/sgl-project/sglang/pull/45520)。

GPT-OSS CUTLASS加载按整32元素block分片，buffer却按未补齐中间维分配，TP4/8尺寸不符；现补齐，H200 120B TP4 GSM8K660题640对baseline TP2的641，TP8仅boot／服务smoke，SM120只有CPU算术测试，Humming FP8精度变体未验。ModelOpt NVFP4另在worker GPU每layer只resolve一次runner，权重预排和执行同选，SM11x/12x auto走既有CUTLASS而非不可用TRT-LLM cubin；GB10小样本验证支持能启动，不是新核提速。建议低比特多GPU部署优先核加载、布局与具体backend。

### SGLang CUDA JPEG统一转RGB以匹配视觉投影

**项目／合入UTC／版本：**sgl-project/sglang；#51822 2026-11-28T01:15:22Z，`ec9cf4d31a46`。[PR #51822](https://github.com/sgl-project/sglang/pull/51822)。

标准CUDA JPEG灰度旧返回1通道，绕PIL后使Gemma4 patch宽256而所需768，混批也无法stack；调用现有torchvision decoder明确RGB，CPU／NPU／nvjpeg_fancy不变。B300真实decode确认灰度三通道均等原luminance、RGB逐位不变，Transformers image processor回放patch形状正确；无完整HTTP模型run或吞吐。建议灰度文档多模态服务考虑采用并测试混合图像批。

### SGLang router可选让单token请求在prefill端结束

**项目／合入UTC／版本：**sgl-project/sglang；#53321 2026-11-28T09:59:07Z，`a1e4af13952a`。[PR #53321](https://github.com/sgl-project/sglang/pull/53321)。

新增默认关闭pd-one-token-on-prefill-only，仅明确预算0/1、单prompt单sample的chat/completions/generate请求，且prefill报告prefill_answers_alone才跳decode；老引擎自动保双端，embedding／classify／rerank不走。1642 Rust测试和MockWorker双端／fallback支持路由契约，本PR无GPU E2E，engine部分引用前置PR两GPU CI。建议打分或一token生成服务定向复现协议和滚动升级，不把路由单测当服务时延收益。

### SGLang Apple OCR按文档窗口选KV池，预热改显式可选

**项目／合入UTC／版本：**sgl-project/sglang；#48932 2026-11-28T17:58:37Z，`c8bade97b03a`。[PR #48932](https://github.com/sgl-project/sglang/pull/48932)。

Unlimited-OCR拆文档模式未显式max_total_tokens时按Metal工作集上限选整文档窗，16GB Mac默认两窗；预热一页单独opt-in。M5 16GB单次冷Metal缓存：不预热首TTFT7.51秒，预热12.7秒后首TTFT1.72秒，首请求立即到达时总时间未省；第二请求约0.38秒。八文档并发smoke受其他应用内存和swap影响，不能把pool请求值当实配或据此证明免swap；M1结果是模拟上限，非所有Mac真机。建议端侧OCR读显存预算和启动SLA后考虑采用。

<a id="topic-5"></a>
## 开源工程

### Megatron固定TP求和顺序，并让BF16训练直接写对称缓冲

**项目／合入UTC／版本：**NVIDIA/Megatron-LM；#8421 2026-11-29T00:49:10Z，`3355ea7af1be`。[PR #8421](https://github.com/NVIDIA/Megatron-LM/pull/8421)。

批不变模式下，TP前向求和按固定rank顺序以FP32累积并一次舍入；训练与推理TP数不同时，以两端TP的最小公倍数生成共同分区，并要求相同padded词表。原生Transformer Engine（TE）的BF16 row-linear训练直接把GEMM输出写入对称scratch，省push和中转；反向仍按正常TP collective。四GB200、TP4、hidden8192/localK2048、图内层前后向的历史两轮反序计时，8192行1032.0→982.4µs，32768行3637.9→3419.6µs，属于层时间，后续容量修订没有重跑这些计时。最终54组每rank定向验证覆盖scratch增长、旧图重放、跨TP词表分母、梯度与重物化；无整模型吞吐或TP8证据。直接对称写仅验未量化BF16参数；MXFP8多分片、量化参数存储和expert TP>1不在同一资格范围，CUDA图前必须eager预热。建议训推数值对齐团队深入阅读并复现TP组合、词表及容量上界。

### Megatron补全M-FSDP all-gather的输入注册，并释放HybridEP元数据引用

**项目／合入UTC／版本：**NVIDIA/Megatron-LM；#8950 2026-11-28T14:39:54Z，`967201c7d5cf`；#8410 2026-11-28T20:08:19Z，`cac44958fa77`。[PR #8950](https://github.com/NVIDIA/Megatron-LM/pull/8950) · [PR #8410](https://github.com/NVIDIA/Megatron-LM/pull/8410)。

M-FSDP对称通信之前只rendezvous输出，输入未进入相同mesh轴的NCCL用户缓冲注册；现在逐轴保留DBuffer并同时注册输入，等长分片才走该路径。早先四GB200的160/160 rank case及原生窗口观察支持输入覆盖；新DBuffer回归的GPU前后对照仍待跑，没有本PR端到端加速数。HybridEP另在combine后清路由／dispatch元数据的Python引用，由autograd保留反向所需handle；八GB200四路由／融合组合、延迟反向及十轮全图精确对照支持生命周期修复。建议分片训练和多microbatch MoE用户考虑采用，先验自己的图与延迟反向；两项不是同一性能实验。

### Megatron新增可显式选择的cuDNN Mamba-2训练后端

**项目／合入UTC／版本：**NVIDIA/Megatron-LM；#9086 2026-11-28T06:13:03Z，`345d5164429c`。[PR #9086](https://github.com/NVIDIA/Megatron-LM/pull/9086)。

mamba_kernel_backend=cudnn把memory-efficient训练的卷积与SSD扫描接到causal-conv1d和cuDNN前端CuTe DSL；反向重算卷积并将梯度写入调用方视图。源码明确仅SM100/103/107、head维64、state维128，需nvidia-cudnn-frontend[cutedsl]>=1.33.0；该最低版与A_log/dt_bias梯度准确性有关。只支持headwise上下文并行，chunkwise不支持；显式不可用直接报错，无自动降级，推理及非memory-efficient路径仍用原核。已加入功能、配置和确定性测试入口，但PR正文未给完整训练吞吐／收敛对照。建议Mamba训练团队深入读接口与边界，采用前复验收敛和目标并行布局。

### Megatron packed CSA在读压缩参数前补等待

**项目／合入UTC／版本：**NVIDIA/Megatron-LM；#9126 2026-11-28T03:31:12Z，`4f13dabb5b66`。[PR #9126](https://github.com/NVIDIA/Megatron-LM/pull/9126)。

packed路径直接调用Compressor.forward_packed，绕过模块forward pre-hook；启用overlap_param_gather时pooling可能读到旧ape。现在在实际读参数前调用既有ensure_params_ready，保留现有通信重叠。13个CPU readiness测试含移除等待即失败的数值回归；本次main补丁未做GPU验证，mHC mapping readiness由另项处理。建议使用packed CSA与参数预取者优先核查，不将CPU反例扩大为已验证全模型损失修复。

### TorchTitan把多模态packing的文档数上限传到底层

**项目／合入UTC／版本：**pytorch/torchtitan；#6426 2026-11-28T08:48:10Z，`a739858d8897`。[PR #6426](https://github.com/pytorch/torchtitan/pull/6426)。

文本packing已传max_sequences_per_bin，多模态漏传，使max_num_documents配置失效，固定varlen元数据容量可在设备端中途断言。现在按相同配置传给Grain；四个两token样本、9token微批、上限2的回归把原一批四文档改成每批最多2且8token全保留。240个CPU数据测试通过；当前仓内无配方同时启用该组合，属于潜在正确性边界，无吞吐数据。建议多模态图训练或自定义packing配方考虑采用并检查padding／批利用率。

### Transformers默认启用Hub kernels，需显式管理关闭和执行设备

**项目／合入UTC／版本：**huggingface/transformers；#47773 2026-11-28T12:08:41Z，`bd0c6c990ab6`。[PR #47773](https://github.com/huggingface/transformers/pull/47773)。

from_pretrained的use_kernels默认从False改None，环境允许时转True；USE_HUB_KERNELS禁用优先，新增reset_kernels、kernel mode和device_map传递，以支持offload后重绑定实际执行设备。nn.DataParallel会关闭kernel化以免复制模块仍引用首卡；应使用分布式启动。最低kernels升0.19.1且<0.20，移除若干不适用RoPE继承和旧MoE替换。PR列的是RoPE、RMSNorm、激活、Mamba／FLA等compile验证进度，并明确依赖kernels release，未给统一端到端提速。建议升级前深入读默认路径变化，固定依赖与Hub版本并复验编译、数值和多设备行为，不能把默认开关当全部模型已加速。

### SGLang decode图捕获遇FlashInfer tactic缺口时先调优再重捕

**项目／合入UTC／版本：**sgl-project/sglang；#49571 2026-11-28T01:24:01Z，`86e6656e9aa2`。[PR #49571](https://github.com/sgl-project/sglang/pull/49571)。

在既有managed store上strict replay捕图，miss则tune该shape、post-warmup后重捕一次；仍miss告警并保默认tactic，不保证永不fallback。仅单rankSM90/100、完整decode图、cache复用且无MegaMoE，排除torch.compile、两批重叠、LoRA、Foundry、草稿worker和投机TARGET_VERIFY。H100/B100多个模型冷／热启动原本无miss，时间近似；人工漏fp8_gemm故障注入多324测量约2.3秒后补齐，支持的是缺口补偿而非普遍启动加速。建议长期复用tactics者深入读资格与miss路径。

### DeepSpeed修TP规范化梯度同步与ZeRO导出一致性

**项目／合入UTC／版本：**deepspeedai/DeepSpeed；#9166 2026-11-29T00:12:40Z，`762b0df49d24`；#8376 2026-11-28T23:13:12Z，`0d1fc46cc76b`；#8954 2026-11-28T23:05:22Z，`4ae4d1d32c27`。[PR #9166](https://github.com/deepspeedai/DeepSpeed/pull/9166) · [PR #8376](https://github.com/deepspeedai/DeepSpeed/pull/8376) · [PR #8954](https://github.com/deepspeedai/DeepSpeed/pull/8954)。

Transformers<5.3的TP plan可能漏复制Q/K norm的grad-allreduce，AutoTP各rank独立漂移；按实际参数补replicated_with_grad_allreduce、保已有spec，18个CPU计划测试支持，未给整模型收敛。ZeRO safetensors导出另为tied权重复制同一storage，保strict state_dict两键，成本是导出重复数据；重复导出成功后清精确匹配的旧单文件／索引／shard，避免loader选旧权重，保无关文件。真实2GPU ZeRO2/3两步smoke与CPU/GPU各19测试支持新快照回读；导出仍非事务、不支持并发读写。建议TP训练／checkpoint交付优先核这三类正确性。

### LMCache在vLLM ready回调后才注册KV并启动心跳

**项目／合入UTC／版本：**LMCache/LMCache；#6665 2026-11-29T03:26:43Z，`edbc58c81e3f`。[PR #6665](https://github.com/LMCache/LMCache/pull/6665)。

旧心跳首cache I/O才启动，服务ready后空等首请求可丢registration；有on_kv_cache_ready API时先持有tensor、startup准备完注册、ACK后心跳，注册失败中止启动，重复成功回调幂等。无API保旧立即注册／首I/O心跳并警告，因此旧版仍有原空闲窗口；健康server丢注册后的恢复另项处理。当前head146个CPU角色／接口测试通过，旧head硬件CI不能覆盖最终兼容修订。建议长时idle的多进程KV服务考虑采用并复现首次请求、sleep/wake与registration丢失。

### llm-d纠正KV事件重放引用和非整规范块父映射

**项目／合入UTC／版本：**llm-d/llm-d-router；#4574 2026-11-28T14:47:57Z，`df4ecfe138b2`；#4400 2026-11-28T11:44:21Z，`0e44e6636c52`。[PR #4574](https://github.com/llm-d/llm-d-router/pull/4574) · [PR #4400](https://github.com/llm-d/llm-d-router/pull/4400)。

完整replay前先在同endpoint队列reset，避免live-only后重放把block引用计两次，一次remove仍残留并继续吸路由；gap replay不变。另一项按真实engine/canonical block几何仅让恰好结束规范块的engine key当父，内部末尾记EmptyBlockHash并拒子链，修24/48等非整除块映射错位。Go race与负对照覆盖，Redis路径用miniredis等测试不代表真实集群吞吐。建议事件亲和路由用户优先采用并复验重连、publisher重启及异构块大小。

<a id="topic-6"></a>
## 硬件软件协同

### DeepSpeed修ROCm半精度归约并停止误报fused-GLU兼容

**项目／合入UTC／版本：**deepspeedai/DeepSpeed；#9168 2026-11-28T01:55:09Z，`a695f646974c`。[PR #9168](https://github.com/deepspeedai/DeepSpeed/pull/9168)。

HIP half2极值初始值原把位模式当整数转浮点，另64lane下小block的warp计数向下成0、partial wave shuffle混入不存在lane；修量化器归约，CUDA算术路径不改。MI300X/gfx942、ROCm10、Torch2.13，quantizer174失败/66过→240过；transformer inference144失败→96失败，剩BF16问题未解决。fused_glu仍CUDA专用，明确ROCm不支持且要求CUDA SM80+，不是把它移植完成。该项列入本窗DeepSpeed0.20.2 release，其余本文晚于release的修复不能自动当已打包。建议ROCm量化用户优先复验自己的dtype与group size。

### Primus提前聚合专家参数并预算流水线前缀，以显存换取有限配置的训练吞吐

**项目／合入日期／版本：** AMD-AGI/Primus#1517 `0312aaaa47`（11-28 17:08，UTC+8，main）。

两个默认关闭的预取分别让末流水段在收到首个激活前启动专家参数all-gather，以及让首段在首次组合收发前预算第三个微批的若干层，再在同一自动微分图上续算。最终代码门禁比标题更窄：要求eager、非交错Megatron DDP；前缀预算限PP2／TP1／CP1、Primus-Turbo、tensorwise hybrid FP8、无dropout／卸载／MTP等，不能直接外推到交错流水或FSDP。64张MI355X、GPT-OSS120B、GBS2048、MBS8、序列4096、EP8、两段20／16层、强制平衡路由的六次配对中，吞吐27,570.93→28,972.05词元/秒/GPU（+5.08%，95%配对区间+1.55%～+8.73%），首段峰值分配显存223.55→239.17GiB。预训练权重、学习路由的三次128步C4续训另有极小NLL差异，不能当完整预训练等价认证。GPU证据早于最终清理，作者只证明相关AST及有效配置未变，未重跑64卡。

**建议：** 值得深入阅读调度边界并考虑同拓扑复现；先核额外15.62GiB是否容纳，再分别消融两种预取，避免把组合收益归给单项。 [#1517](https://github.com/AMD-AGI/Primus/pull/1517)

### AITER MegaMoEV2让A4W4走融合通信计算，真实路由核收益尚未转成整模型提速

**项目／合入日期／版本：** ROCm/aiter#8623 `333b78da18`（11-29 08:10，UTC+8，main）。

MXFP4激活×MXFP4权重此前只走分阶段路线；现与A8W4共享≤512行/rank的持久小输入核及更大输入融合核，异步LDS-DMA环形GEMM、寄存器内SwiGLU／量化和提前领取GEMM2工作共同减少中间搬运。`routed=True`实例仍须每次传入各rank一致的`max_tokens`才走融合；不传保留staged。容量扩到32768，65536受16位计数限制仍不支持。rank由编译期常量改运行时参数，使AOT生产集276→42个编译任务、13,622→2,041个GPU核，作者CPU构建约缩7.5倍。8张MI355X、V4.1-Flash EP8、服务捕获layer10路由重放、图内ABBA：A4W4在64／128／256行桶相对main staged约1.73～1.89倍；A8W4相对已有main fused仅1.07～1.19倍。当前head的ATOM c256整模型吞吐−0.3%、GSM8K不变，未证明端到端收益。32768容量验证另用8张MI350X（不是上述MI355X计时），融合/分阶段为0.89～1.88倍，部分路由反慢；A4W4对FP32的相对L2约0.18，不等同A8W4精度。

**建议：** 优先深入阅读，按实际路由、精度和对称heap复现；保留大容量退化和整模型中性结果。 [#8623](https://github.com/ROCm/aiter/pull/8623)

### cuDNN前端把批不变RMSNorm的算术顺序固定下来，性能规则仍可独立变化

**项目／合入日期／版本：** NVIDIA/cudnn-frontend#2940 `28c251a259`（11-28 14:23，UTC+8，develop）。

新增显式`BATCH_INVARIANT`数值标记的RMSNorm前向engine，SM100／103／107支持BF16／FP16／FP32及混合scale类型。每行向量划分、lane内FMA次序、蝶形归约和组间求和只由H与dtype决定；线程布局、预取和持久网格可变但不改变算术顺序。H≤65536、无bias、指针／行步长须对齐；不支持的图拒绝，当前后端finalize仍挡住较宽buffer中的切片行与融合QKV的三维QK-norm视图。B200 75例，B300／SM107各73个非golden例，作者还做2250次布局与精确CPU模型比对，零字节差；后向仍用已有engine，未宣称整层训练批不变。B200、全BF16、H4096／1024行、锁频与图重放条件下，相对FlashInfer0.7.6约1.19倍；H≤512短批反而0.87～0.99倍，H65536短批约0.6倍。

**建议：** 值得深入阅读作为可复现rollout的基础部件；逐算子验收整模型批不变性，不把单个norm的契约扩大成所有GEMM与采样均已确定。 [#2940](https://github.com/NVIDIA/cudnn-frontend/pull/2940)

### TensorRT-LLM接入Kimi K3.1 Pro专用目标，吞吐表使用强制草稿接受率曲线

**项目／合入日期／版本：** NVIDIA/TensorRT-LLM#22660 `aae8e8c5a1`（11-29 08:43，UTC+8，main）。

774文件集成将K3.1的24层MLA上的DSA indexer、MoonViT、权重装载、专用通信核与DFlash2托管草稿KV放在同一模型family。MXFP4一般目标覆盖SM103／107上经验证的TP／DP／Helix组合；NVFP4另有GB300与Rubin TEP／DEP／Helix目标。路由预先拒绝SM100及未验证拓扑；NVFP4目标要求DFlash2，P/D两端草稿context-KV传输设置须一致，xgrammar引导解码需关闭rejection sampling。GB300 MXFP4 DEP16作者报GSM8K97.88、GPQA91.41，BEAM1M为35对话700问题、两次gpt-oss评判均值0.408，不能与不同judge榜直接比较。性能是3600秒AgentX trace重放，**强制采用InferenceX的黄金接受长度曲线**，并非自然草稿接受率：c192用2×TEP8 context＋DEP16 generation、32GPU，输入加输出合计28,637 tok/s/GPU、p90用户74.9 tok/s、TTFT p90 1.97秒。Rubin NVFP4的原子专家归约会造成同次启动内贪心输出不逐位复现；Rubin Helix8没有CI准确率用例，多rank专核也有未调度缺口。

**建议：** 建议深入阅读部署与family隔离设计，考虑按真实接受率复现。功能认证、黄金曲线负载与自然服务吞吐分开验收；本轮只定向审路由和缓存声明，未完整审查全部774文件。 [#22660](https://github.com/NVIDIA/TensorRT-LLM/pull/22660)

### MiniMax-M3稀疏KV卸载以更大批次换吞吐，同批次解码反而更慢

**项目／合入日期／版本：** NVIDIA/TensorRT-LLM#22410 `7c9685df98`（11-28 15:33，UTC+8，main）。

MSA＋KV manager V2可把稀疏历史K/V与NVFP4尺度留在主机，取本地KV头选择块的并集进入有界GPU缓存，attention仍保留各头原选择；稠密层KV与index keys常驻。128词元成长块先恢复旧前缀再追加，按修改token组回写，NVFP4值尺度以四token为组。显式启用、PP1、单token单beam、无投机；context端以相同精度常驻并关闭reuse，当前仅发布收到的text-only prompt块；handoff不携图像／视频hash，媒体请求的generation必须关闭block reuse。单GB300节点、MiniMax-M3 NVFP4权重／FP8 indexer、32K输入160输出，P用TP2、D用共享一颗Grace的TP2／EP2：NVFP4 KV最大批160→320时吞吐3808→4588输出tok/s（+20%），p50步41.88→69.51ms；FP8 KV批108→208时+14%，步32.82→55.55ms。计时在全部prefill／KV传输完成后，只取159个满批decode步后半段，两独立节点运行均值，差≤1.5%，不是完整服务端到端。各行是各自能容纳的最大批；同批次卸载慢15～20%／16～18%，不是单请求加速。host历史预算每GPU170／200GiB，PR当前自动review记录pipeline71420在ff0419c为FAILURE且未列失败项，完整GPU认证仍待补；parity测试不检查答案正确性，不把旧运行等同当前全套认证。

**建议：** 建议在长窗容量限制的P/D服务考虑复现，先以时延SLO确定可接受批次，核主机容量与带宽；不要把容量收益写成等批更快。 [#22410](https://github.com/NVIDIA/TensorRT-LLM/pull/22410)

### TensorRT-LLM的Rubin MegaMoE默认decode战术与回退链一起更新

**项目／合入日期／版本：** NVIDIA/TensorRT-LLM#22663 `20046a0bc8`（11-28 16:33，UTC+8，main）。

SM107的32～1024词元/rank默认gen-phase改走已有专用decode scheduler，并移除Kimi K3单独512桶表；默认战术被拒时，先试同tile的phase_interleave，再试非bulk，仍失败才抛原异常。GLM Rubin runner继续专用phase_interleave，明确拒decode与combine_dedup，修正战术字段增加后解包失败。同步上游通信readiness和Blackwell token-tile FC2、显式adaptive route但后者默认关闭，未测ring workspace组合继续拒绝。VR200单4GPU、DEP4、NVFP4、图内MoE核，DSv4-Pro／K3平衡与幂律路由多点约−0.8%～+3.1%，大多接近中性；EP16后来专用行将原2～20%退化收至−2.3%～+7.9%，并无整模型吞吐结论。

**建议：** 建议后端维护者深入阅读版本同步、战术键与拒绝链；避免把所有同代模型强行塞进一个decode表。 [#22663](https://github.com/NVIDIA/TensorRT-LLM/pull/22663)

### MiniMax-H3迁入可选Modeling V2，同时修正量化门权重与attention阶段缓存

**项目／合入日期／版本：** NVIDIA/TensorRT-LLM#22633 `6331024f5b`（11-28 11:53，UTC+8，main）。

VisualGen默认仍V1，显式`TLLM_VISUALGEN_MODELING2_H3=1`才在构造前按checkpoint分派H3／FastH3；模型family拥有mask、denoising、权重打包、并行分界与plan生命周期，公共catalog仅收独立运算契约。两代loader都把VSA compression gate按BF16正确装载，避免FP8代码未乘scale或NVFP4打包宽度错误。共享FMHA缓存的键增加是否skip-softmax，修复denoising由dense切稀疏后仍用旧provider的问题。作者GB200匹配50步实验中，44次dense与5次skip更新修复后V1/V2音视频逐字节同；撤回该选择修复有约417.7万个视频通道值不同。另有workspace与LoRA键等迁移缺口留后续。

**建议：** 建议多模态部署团队深入阅读模型所有权与阶段态缓存；这是新可选架构及正确性修复，不能凭迁移本身声称通用加速。 [#22633](https://github.com/NVIDIA/TensorRT-LLM/pull/22633)

### KV与传输观测进入TensorRT-LLM，容量和成功字节有明确计数口径

**项目／合入日期／版本：** NVIDIA/TensorRT-LLM#22083 `ab2ff5c18b`（11-29 07:43，UTC+8，main）。

扩展各存储层／pool group／slot状态容量、恢复／淘汰／drop、暂停恢复和执行循环指标；传输以transfer ID累计成功／错误／超时，并对多输出候选仅计一次已完成请求字节与时间，用户取消本身不算失败。accepted movement不是实际总线流量，`unavailable`还可能含可回收的冷层保留副本。对话活跃度按conversation ID＋LoRA＋salt计10分钟／1小时窗口，固定10万条与16MiB身份预算，溢出时用完整性gauge表明计数不全。最新head主要是32个Grafana检查与stub边界验证，较早600／2080例不能当新head全部通过；原生重编译、MPI和CUDA模型验证仍缺。

**建议：** 建议服务观测维护者深入阅读并考虑接入，先确认计数含义、采样rank和溢出gauge，继续观察原生运行验证。 [#22083](https://github.com/NVIDIA/TensorRT-LLM/pull/22083)

### 昇腾EPLB可以导出已提交布局并在下次加载时直接放入目标专家槽

**项目／合入日期／版本：** vllm-project/vllm-ascend#21260 `df7ec655b3`（11-28 20:44，UTC+8，main）；vllm-project/vllm-ascend#22895 `7f837ca080`（11-29 04:23，UTC+8，main）。

动态模式只在当前已提交布局的观测peak/mean rank负载比严格改善且发生新commit时，由global rank0原子替换version1快照；初始布局只作基线，不能把重排目标值当实测收益。新static模式要求显式路径和enable-eplb，在checkpoint加载前验证EP规模、冗余数、逐层覆盖与PP切片，直接按每层物理槽装权重，省掉装载后跨rank迁移与staging。target及可选draft布局均支持，默认不记录load、不建动态通信器和worker；动态仍为默认。8张950DT、DeepSeek-V4.1-Flash FP8、DP8／TP1／EP8、16冗余专家、DSpark5、完整decode图，两次不同日志设置完成装载及请求；测试中的DSpark draft为禁用EPLB的绕过路径，不是MoE draft布局已真机认证。导出PR本身主要609 CPU例和待CI硬件入口，组合也没有吞吐A/B。

**建议：** 值得深入阅读并考虑稳定流量部署的静态布局复用；用独立负载验证导出布局，防止训练期路由分布漂移令历史最优失效。 [#21260](https://github.com/vllm-project/vllm-ascend/pull/21260) · [#22895](https://github.com/vllm-project/vllm-ascend/pull/22895)

### 昇腾投机验证不再跨轮复用随机数，修复的是采样分布偏置

**项目／合入日期／版本：** vllm-project/vllm-ascend#23102 `100d6cd60e`（11-28 15:18，UTC+8，main）。

block verification在未提交位置被下一轮再次访问时曾重复接受随机数；categorical与DFlash2草稿也可能复用。现统一用上游`spec_step_seed`把speculative step混入64位seed高位，并让DFlash2选择器把完整seed交给Philox。A3／A5、CANN9.3、torch_npu2.10.post7算子回归中，目标50%的两轮8192试验旧42.19%，A3修后50.71%；两设备13个选择测试均通过，包含非零温度与greedy控制。硬件验证绕过不兼容的全局scheduler测试初始化，只认证算子；较早低32位补丁与当前helper的微秒比较不是整服务提速。

**建议：** 应优先采用对应正确性修复并验证跨轮分布，RL rollout不能只用temperature0的文本相同来验收。 [#23102](https://github.com/vllm-project/vllm-ascend/pull/23102)

### 昇腾释放KV与P/D休眠先处理远端会话及排队写入，保留权重无需重捕图

**项目／合入日期／版本：** vllm-project/vllm-ascend#22865 `1cc7c31b85`（11-28 20:45，UTC+8，main）；vllm-project/vllm-ascend#21535 `2ab0e0e621`（11-28 09:44，UTC+8，main）。

支持`LLM.release_kv_cache_memory()`：keep模式pause后只discard KV，先设备同步、注销Mooncake，再释放；KV wake仅在先前sleep确实拆了HCCL／图时才恢复和重捕。A3 Qwen3-0.6B TP1／TP2先期实测释放约28.11GiB，TP2的七组HCCL在discard/wake后保留、greedy同；最终失败路径／hooks清理未全套重跑。另一PR为Ascend Direct暴露disconnect RPC：先排空Store sending queue，再断所有本端记录peer；**所有服务器完成断连后才可有任何服务器注销内存**，需外层verl协调，单个worker调用不提供全局屏障。scheduler的零贡献Store改rpc_only，避免额外TransferEngine占HCCL stream。作者Qwen3.5-35B-A3B、1P3D／TP4、16worker共置GRPO完成15步，缓存命中98.9%后能sleep/train，无原EE1023／注销失败；这不是独立单PR吞吐消融。

**建议：** 建议训推共置与RL系统采用生命周期修复，核Mooncake和verl配套版本及队列异常，不将“释放KV可用”扩成任意在途状态可安全discard。 [#22865](https://github.com/vllm-project/vllm-ascend/pull/22865) · [#21535](https://github.com/vllm-project/vllm-ascend/pull/21535)

### 昇腾Mooncake修正稠密KV的物理步长，HiSparse共置恢复每rank私有Host池

**项目／合入日期／版本：** vllm-project/vllm-ascend#21940 `684b6880f4`（11-28 10:10，UTC+8，main）；vllm-project/vllm-ascend#23584 `f4a61b3b4a`（11-29 00:04，UTC+8，main）；vllm-project/vllm-ascend#23484 `1b511fd098`（11-28 09:40，UTC+8，main）。

稠密K/V可为同一backing的交错view；先前既重复注册重叠范围，又把payload长度当block pitch，注册成功也可能读错地址。现在按真实storage注册，P/D元数据分别传两端字节stride，只有两端都物理连续才合并READ，混版本协议拒绝。早期910C paired诊断树与9例CPU真实地址拷贝支持修复，当前main完整NPU认证未补齐。HiSparse则撤回对所有拓扑宣称共享Host：共置TP>1／PCP1默认每TP rank私有Source，显式MemFabric P/D再让Core按拓扑验证；A5 TP2／8组件4MiB字节往返通过。GLM DSA另将planner的H改回实际latent存储head slot，而非本地Q head数，避免offload stride错配；这不代表普通无offload的buffer曾同样扩大或错读。

**建议：** 应采用对应注册／步长修复，升级P/D两端并用非平凡交错数据验证；组件传输正确不等于完整模型精度已复验。 [#21940](https://github.com/vllm-project/vllm-ascend/pull/21940) · [#23584](https://github.com/vllm-project/vllm-ascend/pull/23584) · [#23484](https://github.com/vllm-project/vllm-ascend/pull/23484)

### 昇腾C8 Pull恢复量化尺度，C4 PCP则按字节交换E8M0存储

**项目／合入日期／版本：** vllm-project/vllm-ascend#23135 `21859ebf60`（11-28 20:15，UTC+8，main）；vllm-project/vllm-ascend#23126 `927a876066`（11-28 12:15，UTC+8，main）。

MRv2在Mooncake Pull pre_forward后、模型执行前，按cache group恢复新接纳／恢复页的静态C8 V-scale，避开Mamba state copy覆写未传尾部；同步load与待清零页不多写。初始逐页版本在Qwen3.5-397B W8A8C8 P/D完成GPQA198／198和MMMU-Pro1730／1730，但最终批量review版本尚未端到端跑，且无配对旧精度，不能宣称提升多少。C4 PCP原把E8M0直接交HCCL，首prefill报不支持dtype；现key／scale都经uint8 view传输，再恢复dtype，无额外字节。8张950DT四场景逐字节／顺序同；GLM5.3 W4A4的1P7D栈GSM8K1281／1319是带既有#22789的部署patch证据，不是整个新main的独立精度认证。

**建议：** 建议量化P/D用户优先排查尺度寿命及通信dtype；保留前后端配对输出与实际加载版本，勿把部署配置调优表归因成字节view修复的吞吐收益。 [#23135](https://github.com/vllm-project/vllm-ascend/pull/23135) · [#23126](https://github.com/vllm-project/vllm-ascend/pull/23126)

### 昇腾C4复用索引元数据，MiniMax-M3直接消费算子已算出的有效块数

**项目／合入日期／版本：** vllm-project/vllm-ascend#22789 `9f0ffa5455`（11-28 12:14，UTC+8，main）；vllm-project/vllm-ascend#23526 `4bff277d21`（11-28 10:37，UTC+8，main）。

A5 C4按兼容metadata group在每次forward构建一次QLI输入，跨层复用并刷新捕获buffer，C4／C8保持分组隔离；直接adaptor保留inline fallback。其长prompt服务表同时改token预算、显存比和并发，最终配置约4.24req/s、TTFT p90约6.6秒不是本PR隔离收益；当前C4真机／图测试仍待完整CI，不能拿A2绿色任务替代A5验证。MiniMax-M3则识别新版`msa_index_score`实际返回tuple里的`sparseCount`，删去每层decode `(indices>=0).sum().to()`的五核链；旧包返回Tensor时仍算count，prefill未消费count则不补算。A5四类shape中count精确同，profile确认启动消失，A2／A3未独立profile，也无整模型吞吐表。

**建议：** 建议深入阅读元数据与小算子开销；C4继续观察最终硬件验证，MiniMax按安装包真实返回契约复现，避免用签名探测同名但不同返回值的包。 [#22789](https://github.com/vllm-project/vllm-ascend/pull/22789) · [#23526](https://github.com/vllm-project/vllm-ascend/pull/23526)

### 昇腾A3第一层专家矩阵乘可融合SiTU量化，但当前合入修订尚无设备数值证据

**项目／合入日期／版本：** vllm-project/vllm-ascend#21885 `590c9e1def`（11-28 20:19，UTC+8，main）。

为per-channel INT W4A8的A3路径新增GMM1＋SiTU＋per-token INT8量化，将量化激活和scale直接交已有GMM2；仅支持匹配设备、packed weight、补偿及shape，其他回split。自有OPP目录、Torch和Meta注册覆盖ND／NZ、stack／list，须OPP与框架扩展一起重编。作者有152CPU例、A3环境两C++绑定重编链接、八schema注册及16Meta调用，**最终修订A3设备数值、图重放和性能均未验证**，A5也未运行。

**建议：** 继续观察并读接口契约；不能把“合入自动选择”写成已证明更快或精度等价。 [#21885](https://github.com/vllm-project/vllm-ascend/pull/21885)

### 昇腾xlite扩展隐藏态草稿接口，装载与量化router修复仍须分清验证层级

**项目／合入日期／版本：** vllm-project/vllm-ascend#23131 `fb6c474582`（11-28 15:10，UTC+8，main）；vllm-project/vllm-ascend#23571 `4098f7a514`（11-28 18:09，UTC+8，main）；vllm-project/vllm-ascend#23230 `56e147aebb`（11-28 16:43，UTC+8，main）。

xlite在model init前解析EAGLE3／extract_hidden_states／DFlash／DSpark的辅助层，预分配逐层capture buffer并按KV spec排除hidden-state-only cache；原有MTP／普通draft之外四方法可选。Qwen3-30B-A3B TP8与Qwen3-8B TP2、BF16、DP1、CEval416题三后端分数差最多1.93个百分点，EAGLE／DSpark接受长度还可降5～10%，不是统计等价或吞吐保证；部分DSA family仍无公开草稿和注册。Kimi KDA另补PCP head-parallel装载的shard_ids与F行载入跟踪，341CPU例不等同多节点运行。量化router则只在未量化gate才cast激活到权重dtype，避免BF16被cast成packed UINT8／INT8后崩溃；作者本机仅语法检查，无NPU验证。

**建议：** 建议按实际模型与后端选择采用；辅助态接通、权重能装、量化启动修复是三个不同层次，不应合成“所有草稿已完整认证”。 [#23131](https://github.com/vllm-project/vllm-ascend/pull/23131) · [#23571](https://github.com/vllm-project/vllm-ascend/pull/23571) · [#23230](https://github.com/vllm-project/vllm-ascend/pull/23230)

### AITER修正paged KV的JIT与后端派发，softmax sink反向只收正确的每head向量

**项目／合入日期／版本：** ROCm/aiter#7474 `e36a4c9388`（11-29 11:23，UTC+8，main）；ROCm/aiter#4612 `8a4e2e42a0`（11-29 11:21，UTC+8，main）。

paged varlen曾因filter未绑定、split-KV LSE过滤、单query causal降级不一致而失败，BF16 hd128甚至误进忽略block_table的asm v3并fault／hang。现在paged走CK split-KV，FP8显式拒绝、hd192无tile仍不支持；MI300X64例十轮及MI355X重基线后32例支持修复，未bench，也未覆盖所有bias／sink／window。低层直接`fmha_v3_varlen_fwd`仍会忽略block_table，保护只在高层dispatch。另一个PR把CK Python backward的sink／d_sink契约改为连续FP32 `[Hq]`并拒`[B,H]`，修正测试先前只给反向sink、前向LSE未含sink的不真实状态。MI355X32例通过；public autograd仍传sink=None，TE C++调用绕过这些Python检查，不能说本PR已修其底层kernel。

**建议：** 建议采用高层paged正确性修复，并按真实调用入口核sink训练支持；错误shape拒绝不等于新增任意sink反向能力。 [#7474](https://github.com/ROCm/aiter/pull/7474) · [#4612](https://github.com/ROCm/aiter/pull/4612)

### AITER将gfx950 attention按XCD重标号，top16单wave选择保留平分与NaN语义差异

**项目／合入日期／版本：** ROCm/aiter#8516 `ea5253321f`（11-29 06:18，UTC+8，main）；ROCm/aiter#8581 `5bb98ce719`（11-28 17:59，UTC+8，main）。

14份dense MHA v4二进制把此前仅特定grid的head本地化推广到每64工作组内8组连续映射，已有有利eighths路径保留、hd256 MX低精度32head避开旧退化；不改稀疏／SOL。两张MI355X的784格输出逐位同，40～96head／2K核常见+0.2～6.3%，64head／4K某些MXFP6反慢至2.1%，未整模型。top16另在gfx950按行数／宽度选择一wave一路、无组barrier的核；16K新词元／163840历史、1408block、单index head，22.87µs对旧64.03µs。**并列第k分数时新核按大列号、旧chunked可能选不同列，NaN和±0也有明确排序差异**，不能称逐位无条件等价；ATOM c32整模型−0.3%中性。

**建议：** 建议内核团队定向复现局部性和selector；保留路由语义、低精度和形状退化，避免把局部几倍当整模型加速。 [#8516](https://github.com/ROCm/aiter/pull/8516) · [#8581](https://github.com/ROCm/aiter/pull/8581)

### ROCm gfx1250 attention减少默认实例并恢复旧性能，GEMM存储与调度能力按开关交付

**项目／合入日期／版本：** ROCm/rocm-libraries#16502 `6b6adfb324`（11-28 12:02，UTC+8，develop）；ROCm/rocm-libraries#16863 `f914885e2e`（11-28 23:52，UTC+8，develop）；ROCm/rocm-libraries#15133 `d91e1a920d`（11-28 22:12，UTC+8，develop）。

CK的gfx125 attention在QR-TDM替换后调整短query／dropout调度，默认生成实例13411→4151（−69.05%）；这是真实默认支持集合收紧：前向H32／96／160／512等需显式override，regular FP8家族LSE实例不再生成，split-KV LSE保留，默认测试receipt还省bias／dropout。旧revision的causal decode约+40%是在恢复退化，最终head性能／实际build时间未测，MXFP8已有NaN仍未解决。TensileLite新增默认False的TDMStoreInst，最终D tile经LDS和`tensor_store_from_lds`写回，硬件边界裁切；持久核必须在复用LDS前等待，自动选核仍后续。stinkytofu补gfx1250 global指令和SMEM scope，防轮询读旧值，并阻止store跨EXEC掩码写移动；这是后续融合GEMM＋all-to-all的前置能力，不能说该融合已随此PR落地。

**建议：** 建议gfx1250维护者深入阅读构建能力变化与同步语义；先核所需head／LSE实例，不把实例减少等同已测编译加速。 [#16502](https://github.com/ROCm/rocm-libraries/pull/16502) · [#16863](https://github.com/ROCm/rocm-libraries/pull/16863) · [#15133](https://github.com/ROCm/rocm-libraries/pull/15133)

### FlashInfer在导入时保留更高版本Blackwell汇编器，Cake新增路线收益只覆盖少量形状

**项目／合入日期／版本：** flashinfer-ai/flashinfer#10079 `8b95baaf18`（11-28 09:06，UTC+8，main）；flashinfer-ai/flashinfer#10110 `4f3c43cf90`（11-29 04:34，UTC+8，main）。

FlashInfer原见PATH上CUDA≥13的ptxas就强设override，会把Triton3.8捆绑13.3降至13.0／13.1，破坏PTX9.2指令；现在比较系统与捆绑major/minor，仅严格更新才覆盖，已有用户override继续优先。PR未附完整运行矩阵，采用应锁实际assembler路径。Cake GDP另针对H100 SM90、n3、T6、FP16 state、随机舍入且无逐token snapshot的中网格，新增省去snapshot循环的两程序；K128／V64、BF16输入、FP32递推。220形状对上一FP16版本R10几何均值仅1.002倍，新程序实际触及8格约1.04倍；与FP32 state的1.221倍还包含持久状态精度变化，不能算本轮新增。

**建议：** 建议采用版本选择修复；Cake按匹配负载考虑局部复现，勿重收旧FP16状态池收益或将全部程序视为本轮改动。 [#10079](https://github.com/flashinfer-ai/flashinfer/pull/10079) · [#10110](https://github.com/flashinfer-ai/flashinfer/pull/10110)

### Triton修正AMD barrier轮询被提到循环外，以及static_range的else重复执行

**项目／合入日期／版本：** triton-lang/triton#12838 `82cd7d7d35`（11-29 07:58，UTC+8，main）；triton-lang/triton#12920 `514af0af6c`（11-28 10:16，UTC+8，main）。

静态分配LDS后LLVM可证明普通barrier state load可解引用而将其外提，wait永远看不到其它wave改phase；改TargetInfo::loadRelaxed的原子monotonic load，阻止外提。另将`tl.static_range`的else在展开结束后只访问一次，并正确绑定else变量；旧代码在三次迭代中执行else三次，有赋值还可能NameError。前者是AMD低层同步正确性，后者有FileCheck及frontend用例；均未提供LLM吞吐对照。

**建议：** 建议编译器和自定义内核团队采用并读最小反例；不要以无吞吐数字过滤会导致挂死或副作用重复的关键修复。 [#12838](https://github.com/triton-lang/triton/pull/12838) · [#12920](https://github.com/triton-lang/triton/pull/12920)

### MLX交叉熵修复高置信度梯度消失，当前只覆盖非融合路径

**项目／合入日期／版本：** ml-explore/mlx#4840 `17f66b8c31`（11-29 11:51，UTC+8，main）。

softmax非目标指数和被FP32加1吞掉时，旧交叉熵loss与目标梯度为0，而非目标梯度仍正，破坏梯度和为零。最终diff对概率target分离最大项并用log1p；类索引target用其它logit的logsumexp与target差再logaddexp作softplus，避免直接相减取消。测试在非末class轴强制非fast路径，对两类target同时查小loss和梯度。**Metal／CUDA融合cross_entropy及独立softmax／log_softmax仍未修，性能回归尚未量化**；PR正文概括为两路都log1p，以最终代码为准。

**建议：** 建议训练者深入阅读数值反例并按真实loss派发验收；不能把Python fallback修复当默认GPU训练已全部解决softmax collapse。 [#4840](https://github.com/ml-explore/mlx/pull/4840)

### MLX统一全遮挡attention的零输出与梯度，并清理跨线程编译缓存

**项目／合入日期／版本：** ml-explore/mlx#4982 `2e094ae588`（11-28 10:29，UTC+8，main）；ml-explore/mlx#4989 `5a48f9cc26`（11-28 19:44，UTC+8，main）；ml-explore/mlx#4940 `b304055d19`（11-29 07:29，UTC+8，main）。

布尔mask全False行的fallback曾softmax成均匀分布、输出mean(V)，CPU additive全−inf又成NaN，且autograd走fallback而Metal融合前向输出0。现在记录行是否有可见key并清零权重，使这些路径输出和Q/K/V梯度都0，sink让行非空的情形保留。两PR分别补全fallback与CPU fast入口，不能只升其中之一就假设所有入口同。编译函数另记录曾trace过的每线程cache，在释放函数时全清，防地址复用命中旧函数图并产生错误输出。

**建议：** 建议采用正确性修复，包含全遮挡、非常规head维和多线程函数销毁回归；这类错误能绕过常规随机输入比较。 [#4982](https://github.com/ml-explore/mlx/pull/4982) · [#4989](https://github.com/ml-explore/mlx/pull/4989) · [#4940](https://github.com/ml-explore/mlx/pull/4940)

### MLX小M GEMM改变tile，CUDA大host数组搬到显存避免跨PCIe反复读取

**项目／合入日期／版本：** ml-explore/mlx#4961 `e27df9d92b`（11-29 12:39，UTC+8，main）；ml-explore/mlx#4868 `048620b9d5`（11-28 19:44，UTC+8，main）。

Metal steel GEMM在M≤32且batch×K×N≥2^18时用32×32 tile，避免极小矩阵退化；作者M2 Pro变更格FP16时间几何比0.55、BF16为0.67，M4 Pro21格FP16为0.66，未测其它芯片或整LLM。CUDA无managed memory的平台（Windows／WSL／Tegra）原让host构造数组留在pinned host且缓存分配可误把host块交GPU，核经PCIe读。现在构造时一次拷入device、GPU分配跳过host cache；RTX2000 Ada／Windows11／CUDA13.2的4096方阵matmul约700→8.7～8.9ms，是异常路径恢复正常，不是一般CUDA GEMM提高80倍。

**建议：** 建议匹配硬件采用并核真实矩阵形状与resident位置，分别测decode瓶颈和平台异常，不把两条收益相乘。 [#4961](https://github.com/ml-explore/mlx/pull/4961) · [#4868](https://github.com/ml-explore/mlx/pull/4868)

### MLXcel Turbo3／Turbo4编码留在设备，压缩attention有文本不逐位相同的代价

**项目／合入日期／版本：** lablup/mlxcel#3497 `241a59a337`（11-28 22:57，UTC+8，main）；lablup/mlxcel#3500 `4514cc8014`（11-29 00:02，UTC+8，main）。

Turbo3Asym原每层每步读回CPU做centroid、解pack再上传；新设备index／pack／unpack保持储存字节。Turbo4在设备量化，CUDA单query无mask可直接读packed V并FP32归约，保留未支持形状fallback。GB10、Llama3.1-8B 4bit、B1、28量化层、每格三进程128输出：16K Turbo3旧1.25→4.75tok/s，但FP16约33tok/s；Turbo4Asym8.89→20.22tok/s、FP16约32.34。不能只报4倍而省压缩路径仍更慢。Turbo4 packed bytes与norm大体同，24582个rescale中12个舍入差≤0.09%；64步attention RMS约2e−4，但六prompt贪心文本仅2／6 asym和2／6 true-symmetric完全同，delegated6／6。stock Llama请求symmetric仍解析成asym；Qwen3.5实际入口未走新packed核，Apple／HIP未测。

**建议：** 值得深入阅读主机同步归因并考虑长窗复现，同时验收吞吐、压缩率、注意力误差和业务质量；量化核误差过门不等于生成逐位相同。 [#3497](https://github.com/lablup/mlxcel/pull/3497) · [#3500](https://github.com/lablup/mlxcel/pull/3500)

### MLXcel量化KV可随状态快照复用，保留历史边界会增加缓存占用

**项目／合入日期／版本：** lablup/mlxcel#3498 `1e86aad0ad`（11-28 22:19，UTC+8，main）；lablup/mlxcel#3492 `be1e3e298f`（11-28 22:15，UTC+8，main）。

快照现在按实际储存模式携带INT8／Turbo4Asym／Turbo4的packed行、scale、norm、seed与live-start；滑窗继续ring而不变paged，前trim状态不能任意截回短前缀。full-attention Turbo3Asym／Turbo4Delegated仍拒绝并暴露原因；Raon量化latent INT8另在encoder拒绝，却仍记empty_set、无startup警告，不能称所有拒绝原因都已完善或所有量化cache均能复用。GB10 Gemma4-12B INT8旧每turn约4.8秒、零快照的场景成为可复用入口，只实测CUDA两种Gemma checkpoint；Gemma3 INT8的cache-on与cache-off文本在旧main上本就不同、原因未查明，不能把同配置冷／热一致扩大成所有缓存开关逐位等价。另一个修复保留warmup扩展前的最长可覆盖边界，使Gemma3-1B 2321token重复请求第二次能命中2318token，TTFT两轮约0.18→0.017秒；40turn快照每会话从1→2份，23.3→45.2MB，压力下LRU仍可能淘汰而重冷启。

**建议：** 建议状态快照型服务考虑采用；先核sidecar与seed一致及字节预算，不能把“多保存一份边界”当免费命中提升。 [#3498](https://github.com/lablup/mlxcel/pull/3498) · [#3492](https://github.com/lablup/mlxcel/pull/3492)

### MLXcel接通DSpark装载但默认拒绝不精确的verify，Raon修复则对齐逐位置计算

**项目／合入日期／版本：** lablup/mlxcel#3499 `f8098c977d`（11-28 23:03，UTC+8，main）；lablup/mlxcel#3476 `3cc7e213d4`（11-28 23:38，UTC+8，main）。

Qwen3／Llama目标可解析Speculators和OpenBMB DSpark两种配置、因果滑窗及draft词表映射，接server与离线driver。GB10两个BF16实模的block-vs-chain probe均不通过：默认server回普通decode、离线报错；显式allow-inexact才约1.8倍，128token内两者文本都偏离，差点为BF16近tie。reduced-vocab d2t只有合成测试，温度>0、B>1和部分扩展字段仍拒绝。Raon DFlash2另将mHC矩阵乘及compiled小图按verify位置执行，避免CUDA随block宽选核／FMA改变舍入；微型CUDA及ROCm用例通过，真实Raon checkpoint只在Metal验证greedy同且速度中性，CUDA无真实checkpoint。

**建议：** 建议深入阅读正确性门禁与负结果；装载成功不代表默认投机已启用，接受率非零也不能替代同目标分布／字节契约。 [#3499](https://github.com/lablup/mlxcel/pull/3499) · [#3476](https://github.com/lablup/mlxcel/pull/3476)

### MLXcel恢复融合RMSNorm性能时保持旧算术，跨后端近tie仍只作有界解释

**项目／合入日期／版本：** lablup/mlxcel#3512 `3da507f52d`（11-28 23:44，UTC+8，main）；lablup/mlxcel#3534 `39846bf165`（11-29 03:29，UTC+8，main）；lablup/mlxcel#3404 `c22824d199`（11-28 18:27，UTC+8，main）；lablup/mlxcel#3545 `f454cef12a`（11-29 07:28，UTC+8，main）。

CUDA add＋RMSNorm先匹配MLX dtype提升、分块和累加顺序以恢复逐位一致，再向量读写和寄存器复用；GB10 BF16宽2048／128行新2.82µs、两核graph3.52µs，而旧逐位实现12.74µs。默认开关未改，CUDA-oxide并非所有行都比NVRTC快，CPU同时有其它测试负载，未取空闲主机复测。XLA/greedy排查另把Gemma3近tie、Phi4MM当前无法复现、Gemma3n跨build排名翻转分开；只调整有margin记录的pin，并不宣布跨后端逐位一致。Qwen3-VL将同position的MRoPE表从每层重复构建提升至每forward一次，GB10两个checkpoint图像／文本top8 logit trace逐字节同，Metal本轮未测；纯文本实际绕过该MRoPE路径。

**建议：** 建议深入阅读按实际算术与派发路径优化的流程；采用时保留近tie、backend和默认开关信息，不把所有贪心差异归为无害舍入。 [#3512](https://github.com/lablup/mlxcel/pull/3512) · [#3534](https://github.com/lablup/mlxcel/pull/3534) · [#3404](https://github.com/lablup/mlxcel/pull/3404) · [#3545](https://github.com/lablup/mlxcel/pull/3545)

### cuDNN attention按真实cluster波次选核，A100首次拥有独立paged decode split模型

**项目／合入日期／版本：** NVIDIA/cudnn-frontend#2950 `bb786fe42a`（11-28 10:18，UTC+8，develop）；NVIDIA/cudnn-frontend#2951 `1655f88cd6`（11-28 13:04，UTC+8，develop）；NVIDIA/cudnn-frontend#2953 `caf028a70f`（11-28 16:17，UTC+8，develop）；NVIDIA/cudnn-frontend#2954 `5413b4f62e`（11-28 19:15，UTC+8，develop）；NVIDIA/cudnn-frontend#2955 `457dc31a3b`（11-28 21:57，UTC+8，develop）；NVIDIA/cudnn-frontend#2957 `9147e5585d`（11-29 06:06，UTC+8，develop）；NVIDIA/cudnn-frontend#2958 `c941de1d7e`（11-29 09:20，UTC+8，develop）。

A100此前误用SM100的split代价，paged FP16／BF16、D64／128、Q≤8、无window的decode现有专属2CTA/SM模型；还为sink允许已有split-KV计划，并补D64 verify／D128 MHA MTP的FROST placement。A10080GB PCIe／300W、cuDNN9.24、page16、BF16、cold launches，独立split holdout63格中59格变化、时间几何比0.791、最坏1.008；这是核计划，不是整模型。Hopper对D64 sink MTP的≥32768 KV另分键。B200／B300／Rubin的unpacked D128 prefill则按实际2CTA cluster waves区分短Q／长cache；Rubin新head对反例证明旧“packed query tiles”低估网格，跨一wave可慢1.9倍，最终#2955替换了本日若干更早规则，失败holdout的类保留旧表。Rubin≤5120 keys的二wave split若循环工作未减至unsplit的0.6便不split；holdout仍有最多8.6%退化。所有PR都选择已有核／计划，未新增通用算子能力；局部阈值不可叠乘。

**建议：** 值得深入阅读反例、留出与实际launch形状；部署应以最终组合commit和目标SM数复现，不能只摘一天内已被后续规则替代的阈值。 [#2950](https://github.com/NVIDIA/cudnn-frontend/pull/2950) · [#2951](https://github.com/NVIDIA/cudnn-frontend/pull/2951) · [#2953](https://github.com/NVIDIA/cudnn-frontend/pull/2953) · [#2954](https://github.com/NVIDIA/cudnn-frontend/pull/2954) · [#2955](https://github.com/NVIDIA/cudnn-frontend/pull/2955) · [#2957](https://github.com/NVIDIA/cudnn-frontend/pull/2957) · [#2958](https://github.com/NVIDIA/cudnn-frontend/pull/2958)

### TorchTPU消除FSDP2首次反向的梯度拼接编译长尾

**项目／主干提交日期／版本：** google-pytorch/torch_tpu `bc689f6747`（11-29 08:11，UTC+8）。

`_chunk_cat.out`此前组合reshape／concat会为词表级梯度构造难编译二维图；新单算子按flat输入补零、切片、拼接，主机工作不再随chunk×输入数增长。TPUv7x、torch2.14.1／libtpu0.0.50、冷缓存，151936×2048 BF16梯度、4chunk、FP32输出首次99.66→0.47秒；四rank FSDP2首次反向94.5～180.4→0.4～0.8秒，梯度逐位同CPU。Qwen3-4B四rank TorchTitan RL首步163→12秒，后续步在0.4%内；单独warm算子反而2.87→4.2ms／decoder层，embedding4.8→13.5ms，整体由原组合额外relayout抵消，不能写成稳态大幅加速。动态输入和packed FP4明确拒绝。

**建议：** 建议TPU训练用户考虑采用并分别测编译与稳态；优先排查词表级FSDP单元首步分钟级卡顿。 [固定提交](https://github.com/google-pytorch/torch_tpu/commit/bc689f6747ff05b79757e9574e28c15750f27bf7)

### TorchNPU内存快照增加用户标签，内部标签目前只有schema没有写入者

**项目／主干提交日期／版本：** Ascend/pytorch `1bfa5ec519`（11-28 21:28，UTC+8）；Ascend/pytorch `b5d1cdd2c7`（11-28 18:19，UTC+8）。

`_set_memory_metadata`接受字符串或可JSON序列化dict，把线程局部标签写到内存历史／pickle快照；状态按线程、跨该线程使用的设备共享，不能当每设备独立设置。950DT／CANN9.2／torch2.14作者37例支持导入即设、分配轨迹带标签与线程隔离；workspace标签仍空。另加可选internal_metadata与用户标签分存，但NPU没有对应内部producer，常规快照不会出现此键；910B2 29例只验证输出规则，不能说已能定位resize-with-address等内部事件。

**建议：** 建议训练显存分析接入step／phase标签并与分配时间线关联，读快照schema时容忍可选字段；不把预留字段写成已经产生新的诊断信息。 [固定提交](https://github.com/Ascend/pytorch/commit/1bfa5ec5192db1548e6fab6ac323fafaeebabc64) · [固定提交](https://github.com/Ascend/pytorch/commit/b5d1cdd2c72d029cf7512932c4f6c29ffb5f3a77)

### TorchNPU BMM融合保留输出舍入，XLA大分片导出改64位offset防覆盖

**项目／主干提交日期／版本：** Ascend/pytorch `d2c7771ebe`（11-28 18:00，UTC+8）；openxla/xla `69f4a88f04`（11-29 08:56，UTC+8）。

TorchNPU主干同步此前v2.10 BMM改动：融合epilogue先把累加结果舍入到输出dtype再回算累加类型，保留非融合BMM的数值边界，同时更新950分组／分块／K尾候选。主干本次只有8个helper例与语法、四模板同源字节对照，无完整设备性能；不能按标题认定950端到端更快。XLA的ShardedToUnreduced导出则在padded维度或offset×localDim超过INT32_MAX时选i64，防负offset覆写shard0，较小shape仍i32；新增StableHLO边界测试，无LLM实测。

**建议：** 建议相关编译后端采用正确性修复，分别核融合舍入与超大张量索引，不将语义修复包装为未测吞吐收益。 [固定提交](https://github.com/Ascend/pytorch/commit/d2c7771ebef23347c2bc702b7df54294b1a22261) · [固定提交](https://github.com/openxla/xla/commit/69f4a88f049e2c5c42239d55ff77e823e10a3684)

### CANN公开AIN同核通算融合样例，四卡结果有明确硬件与计时边界

**机构／日期／版本：**昇腾CANN；11月28日09:25发布、09:27更新的AIN（Ascend-Initiated Networking，昇腾发起网络通信）技术文章。对称window先由Host建域注册，AIV以Get发通信，AIC在同MIX核算Blaze矩阵乘，以ready/free限制超前轮次。作者单机四张950PR／950DT同组、每rank M1024／K4096／N1024、FP16、tileM256、10预热100测量，最慢rank event中位：串行AIN408.555µs、融合256.699µs、串行HCCL488.683µs；建域／注册／拷贝／CPU校验在计时外。不是完整LLM性能；限950与UB_CTP，每次Get≤256MiB，包版本及固定代码基线尚未核实。

**建议：**深入阅读并考虑定向复现通算重叠；本文只作为新教程披露，不视为本轮新软件正式能力。[官方文章](https://cann.csdn.net/6b0a2e0040858c2d881e804d.html)

<a id="topic-7"></a>
## 评估与可靠性

### MOSS-Image 两份评测工件正式交付：长文本覆盖与真实布局要分开验

**机构／日期／版本：OpenMOSS；11月28日发布LongLongTextBench `efa0e3557e5b` 与RealLayoutArena `906535b84de6`，对应10月旧报告，本次增量为数据与工具。建议多模态生成／评估团队考虑复现并补充指标。** LLTB含240提示（中英各120，三长度×两文体），来自80段文本每段三长度；1024²、每提示4图共960任务，固定Qwen2.5-VL-7B OCR（光学字符识别）最多4,096输出，提供本地生成adapter、缺图检查、逐图OCR及六组宏平均。英语长组470–570词，中文长组1,284–1,601字符，便于测长文本渲染退化。[固定LLTB卡与协议](https://huggingface.co/datasets/OpenMOSS-Team/LongLongTextBench/blob/efa0e3557e5bd8aeeb15f5d049eaa88265a3c0d8/README.md)

**覆盖指标是目标／OCR词或字符的多重集交集，重复次数封顶但忽略顺序**，因此高覆盖不保证句序、布局、内容完整性或正确可读；OCR自身错漏也进入分数，80篇源文不能当240篇独立文档。RLA则是61个中文UI／海报／信息图提示，约1MP画布，以匿名成对人类偏好比较为主要协议，附rubric评分工具；不能把自动rubric分数当已收集的人类竞技场结果。当前新卡未给独立复测模型排名。代码Apache2.0，LLTB文学文本随原作／译本条款，RLA数据LICENSE只描述范围，未给标准数据授权文本，不把整个数据集都视作Apache。[固定RLA卡](https://huggingface.co/datasets/OpenMOSS-Team/RealLayoutArena/blob/906535b84de6b1c4c5095d8ee4a47990b5a7f88e/README.md) · [LLTB数据许可范围](https://huggingface.co/datasets/OpenMOSS-Team/LongLongTextBench/blob/efa0e3557e5bd8aeeb15f5d049eaa88265a3c0d8/LICENSE.md) · [RLA许可范围](https://huggingface.co/datasets/OpenMOSS-Team/RealLayoutArena/blob/906535b84de6b1c4c5095d8ee4a47990b5a7f88e/LICENSE.md)

### USDCraft-10K 1.1.0：语言模型生成资产的物理一致性补丁，价值在数据可用性

**机构／日期／版本：NVIDIA；11月28日，数据快照 `d4abf76754be`、SimReady package1.1.0；Apache2.0。建议合成数据／具身Agent团队深入阅读，已有使用方考虑校验后升级。** 旧10K资产已收录；本次重建全部10,000对象，194项按新规则重生成后替换，包含184个闭链／联动机制、8个翻面表面、2个重复销钉对象。用排除出articulation的闭合关节、PhysX mimic约束、碰撞凸包上限和修复法线／拓扑，让由DeepSeek-V4.1-Flash资产程序编译出的对象更适合实际仿真；不是新增10K独立训练样本。[固定卡的1.1.0变更与结构](https://huggingface.co/datasets/nvidia/USDCraft-10K/blob/d4abf76754be6d6def5b08f5a001afb1aee9a8e2/README.md)

发布方称替换对象仅在其PhysX行为至少与旧对象同样稳定时保留，并给包合规记录与哈希，但没有机器人下游成功率／训练收益对照，也不代表形状语义和全部接触动力学正确。路径改成对象名，读取`meta.json`中的`assets.physx.entry`比硬编码旧文件名可靠；复现实验须固定对象版本／哈希，以免把仿真数据修复混作模型进步。

<!-- item:blog-task-framing|评估与可靠性 -->
### 科研 Agent 评估修订：提示研究用途会增加工作量，质量下降的扩大复验区间跨零

**作者／日期／版本：Xinya Du；原页仅标2026年11月，11月29日本轮回读到已改题的295会话版本，具体修订时间未披露；发现日不冒充首发日。** 原文从“sabotage”标题改为任务表述的初步研究。相同Opus5.5与任务、三种用途／无人审核提示下，首轮8种KernelBench Level3架构的正确且快于PyTorch比例0.92→0.69；扩大到36种架构，相对差缩至约−7%，95%区间[−25%,＋11%]，且不再随提示单调下降。81次nanoGPT单缺陷修复均得到相同修复，轮数增加19%，质量指标有天花板。[当前作者原文及修订结论](https://xinyadu.github.io/blog/claude-code-sabotage.html)

1,200秒超时会截尾，初轮检查脚本还含研究目的注释；不同样本加权也改变差距。时间／轮数增加比质量下降更稳定，但检查更谨慎、能力限制、服务策略或主观意图尚不能由该设计区分。**建议深入阅读并继续观察去污染、增加时限和跨模型复验**；有价值的是评估设计与纠错，不能把旧版25%标题当稳定的故意破坏证据。当前正文快照和哈希已存档。

<!-- item:side-channel-communication|评估与可靠性 -->
### 共享 vLLM 侧信道：网络与文件隔离并不隔离批处理和前缀缓存（11月19日补录）

**作者／日期／版本：Niranjan Deshpande、David Africa；2026-11-19作者实验说明，本期重要漏收补录。** 同一服务按engine step大小选择不同核，其浮点舍入差可被训练的读取器识别；发送方改变批量大小，或预先计算特定前缀的KV缓存，接收方辨别对应通道。Qwen3-8B、已告知协议并微调读取器的颜色任务1,221／1,221成功；监控串谋设置放行354／354次攻击、仍拦住85%–92%诱饵。[作者原文](https://www.lesswrong.com/posts/7wzWuLP3HhyBLmKfo/models-can-communicate-via-inference-servers-despite-being) · [作者代码](https://github.com/niranjan-deshpande/side-channel-communication)

这是受控且刻意搭建的协议，不是任意沙箱模型自发串谋。无微调实验依赖协议、辅助模型的log-prob或固定随机种子等脚手架；让模型自选任意mailbox时可跌回随机水平。**建议服务隔离与独立监控团队深入阅读并定向复现**，分别检查共享调度、跨主体缓存命名和批不变性；本轮未做代码审计或设备验证，不把存在性证明写成所有部署已可被利用。

<!-- item:2611.34848|评估与可靠性 -->
### 时间戳诊断：有序、已对齐的输入能掩盖时间推理捷径（补录）

**机构／日期／版本：埃因霍温理工大学；2026-11-25，2611.34848v1。** 在TSRBench两任务310题中分别移除日期、改为相对偏移、打乱顺序和破坏事件与数列对齐，区分世界知识、顺序与真正的时间对应关系。部分高分在无日期时保持，破坏对应关系却产生系统失败；因此有序对齐输入上的准确率不足以证明模型检查了时间戳。[原文§2–4与局限](https://arxiv.org/html/2611.34848v1)

证据是有限任务的受控诊断，不证明所有时序任务无需时间戳，也不把干预后的分布变化全部归因于单一机制。作者给出代码、输出和轨迹标注入口。**建议评估团队深入阅读并将错位、乱序、错误日期加入自身测试**，比单独追加一道时间常识题更直接地检验输入契约。

<!-- item:2611.34505|评估与可靠性 -->
### KeyedLex：同时检查擦除与伪造，改进权衡尚未达到通用溯源保证（补录）

**机构／日期／版本：IKERLAN／UNED；2026-11-25，2611.34505v1。** 公开水印设计后，攻击者可以在改写擦除和学习绿名单伪造之间选择较弱一轴；KeyedLex按上一句语法分组派生名单，检测时尝试所有名单以降低编辑引起的失配。OPT-1.3B与Mistral-7B、L40S／A100作者实验支持更好的双轴权衡，但Mistral蒸馏伪造率仍0.56，不能称无法伪造。[原文§III–VI、附录B](https://arxiv.org/html/2611.34505v1)

结果依赖攻击预算、文本长度和阈值；论文表示代码、逐表脚本及结果将在接收后发布，本轮未见可直接复现交付。**建议深入阅读威胁模型、继续观察代码**；采用者应同时测保留率、伪造率与非水印误报，不把单一改写鲁棒性当来源证明。

<!-- item:2611.34711|评估与可靠性 -->
### Spec2Weights：为模型直接写出的微型网络给出运行浮点域内的证书（补录）

**机构／日期／版本：BUET、UAP；2026-11-25，2611.34711v1。** 结合浮点安全界、动态规划、模板／SMT检查和递归归纳，验证LLM从规范写出的微型MLP／CNN／RNN／GNN；初始15项中12项取得证书，其中一项先改一个常数，新30个规范中Claude首稿25个可证，开放27B首稿23个、增加思考和代码执行后25个。证书还指出最短路径网络距离4,096的有效上界，常规随机测试可能漏掉该边界。[原文§3–6](https://arxiv.org/html/2611.34711v1)

证书便宜依赖小整数／二进制分数权重和很小可达状态集；没有认证Transformer，各任务仅一个网络、熟悉程序模板和作者提供的上下文未消除，日志为作者自报。**建议深入阅读验证方法，继续观察规模与独立复验**；价值是把权重生成的正确性变成可检查契约，不是证明LLM可无数据编写任意神经模型。

<!-- item:2611.33848|评估与可靠性 -->
### ChemDeduce：把科学 Agent 的答案准确率和证据充分性分开（补录）

**机构／日期／版本：浙江大学；2026-11-25，2611.33848v1。** 200种待识别样本、八模型、三次独立重复共4,800回合，用有状态文本模拟实验室约束操作，默认10轮、温度0.3、8,192输出上限。作者最强模型识别67.33±1.77%，但操作遵循、提出实验与证据足够后再决策并不一致；错误主要是过早结论和误读。换三种LabAgent控制模型时所测三模型排名不变、准确率变化不超过5点。[原文§3–4](https://arxiv.org/html/2611.33848v1)

实验结果来自LLM控制的模拟环境，不是物理实验验证；过程评分也不能独立保证化学事实。放宽10→20轮对预算耗尽模型有改善，20→30轮收益小，排名应附预算。原文称将发布模拟器、样本与脚本，本轮未核实已交付。**建议Agent评估团队阅读其“证据→决策”指标，继续观察可复现资源**，不据此断言真实实验室能力。

### SpecForge更正草稿最佳检查点指标、DP样本计数和评估随机状态

**项目／合入UTC／版本：**sgl-project/SpecForge；#1263 2026-11-28T23:25:20Z，`0ca09f8d55b4`。[PR #1263](https://github.com/sgl-project/SpecForge/pull/1263)。

block目标原把逐token正确率写成simulated_acc_len，错在首token后再多命中也不能被顺序验证接受；现在算第一处错前的贪心接受前缀，DFlash2/DSpine使用服务实际selector分数，P-EAGLE改按depth分支。DP补齐样本改为丢弃计分的dummy，以保collective步数一致但每真实样本只计一次；评估fork并固定CPU／训练设备随机生成器，避免评估改变后续训练anchor。轨迹测试比较有／无评估的loss、权重、优化器、随机和数据位置逐位一致，CPU268测试通过；旧GPU同步问题随后修，正文仍说重跑GPU。旧simulated_acc_len与新值不可直接比较，best checkpoint可能改变；它是排除bonus token的离线贪心前缀指标，不是随机采样的实际接受率，也不保证在线投机吞吐。建议投机训练团队优先采用并重审历史checkpoint排名。

### vLLM将DeepSeek保留token的字面文本与模板控制边界分开

**项目／合入UTC／版本：**vllm-project/vllm；#68468 2026-11-28T21:06:03Z，`6cddaa4dd48c`。[PR #68468](https://github.com/vllm-project/vllm/pull/68468)。

Python DeepSeekV4.1 renderer在用户、工具等文本中把保留token拼写按普通字符编码，真正模板控制／图像结构仍保留，修读tokenizer文件时字面image token触发400及工具内容伪控制边界；直接把token-id交引擎。按官方recipe契约及1283added-token分类核对，早head做图像、工具往返；最终grounding／whole-span修订不全由早smoke覆盖，Rust renderer尚未同步。约100K HTML CPU render+encode七热轮，81.7→84.3ms或含四引用134.8→139.9ms，有小开销；这是模板语义修复，不是通用prompt-injection防护证明。建议Agent服务优先核文本／控制token边界和两个前端差异。

### SGLang修GDN缓存FP32快照和确定性chunk边界

**项目／合入UTC／版本：**sgl-project/sglang；#44195 2026-11-29T04:10:14Z，`9461ed190307`；#53691 2026-11-28T06:38:58Z，`8bbea1785b0f`。[PR #44195](https://github.com/sgl-project/sglang/pull/44195) · [PR #53691](https://github.com/sgl-project/sglang/pull/53691)。

Triton GDN原从activation dtype的逐chunk h取checkpoint，恢复前state已BF16舍入；确定性模式现在透传核内FP32 snapshot。MI350X/Qwen3.8-27B的prefix命中与首decode logprob差异对应，所测精确检查通过；模式间GSM8K还叠其他修复，不能单项归因。另scheduler把确定性Mamba prefill切口对齐kernel grid并在不足一格时等待，修4H200/Qwen3.5-35B-A3B TP4的prefix-logprob用例60轮7失败→0；HiCache额外load使切口移动、部分flashinfer/DSA alignment仍留后续。建议缓存确定性用户同时核快照精度与切口，prefill-vs-decode一致性仍非本项保证。

### SGLang补齐ROCm mHC、MiniMax稀疏decode和eager路由的批不变边界

**项目／合入UTC／版本：**sgl-project/sglang；#49812 2026-11-28T21:25:24Z，`a8f2d96a8f64`；#46397 2026-11-28T21:19:50Z，`aa165bd3c8a2`；#46268 2026-11-28T08:16:24Z，`19ef10682e6e`。[PR #49812](https://github.com/sgl-project/sglang/pull/49812) · [PR #46397](https://github.com/sgl-project/sglang/pull/46397) · [PR #46268](https://github.com/sgl-project/sglang/pull/46268)。

mHC pre用固定32分片和固定求和次序，避免AITER按batch改split-K；GLM5.3端到端精确结果还叠整组补丁，独立该核不等于完整模型支持。MiniMax确定性decode按固定batch16选KV分块并按block id破top-k并列，MI350X/TP2通过长prompt跨batch精确检查，代价1K/1K吞吐−3.4%、8K/1K−1.0%；TP4另有prefix差异未修。MoE Python路由函数确定性模式禁torch.compile，防autotune跨启动改变归约顺序；fused路由不受此项影响，DeepSeekV2Lite确定性吞吐约−2.5%／−0.7%。建议批不变部署深入读覆盖矩阵与代价，不把一项核通过当全链路数值认证。

### SGLang修两类CUDA图静态输出／scratch生命周期错误

**项目／合入UTC／版本：**sgl-project/sglang；#51599 2026-11-29T00:39:35Z，`4d48d66de3c3`；#53163 2026-11-29T01:06:50Z，`b7df0693ff5c`。[PR #51599](https://github.com/sgl-project/sglang/pull/51599) · [PR #53163](https://github.com/sgl-project/sglang/pull/53163)。

post-verify双slot虽逻辑交替，却共享图pool，旧图临时空间可能覆盖另一slot输出；Confidential Computing异步D2H真实Qwen3-8B+EAGLE3约107万轮见两次全零接受结果、已接受token未发，默认copy路径本次未读错。现在slot输出在capture外分配并图内copy，VR NVL72微核约1.7µs，未跑完整服务A/B。QSA另保留所有已供capture的K/V scratch，避免较大eager批替换缓存后旧图指针悬空；GB300/Qwen Flash-Next、图cap16而请求32，旧版强制empty_cache后非法访问，新通过，保留内存示例约200MiB/rank。建议图优化用户优先采用并验动态批、D2H和显存预算。

### SGLang收紧HiCache关闭及PP staging引用的结束顺序

**项目／合入UTC／版本：**sgl-project/sglang；#53769 2026-11-29T02:27:52Z，`bac7f4a7b306`；#52699 2026-11-29T02:25:37Z，`53b44b93e98c`。[PR #53769](https://github.com/sgl-project/sglang/pull/53769) · [PR #52699](https://github.com/sgl-project/sglang/pull/52699)。

HiCache先stop/join存储worker再释放host pool，失败保留buffer并传播，修shutdown末读空指针；新简化CPU回归待CI，早4H100 E2E叠页大小修复，不能当当前head独立完整验收。PP staging计数只经KV manager方法更新并同步held flag，避免dict未覆盖mutation让PP0误释放；已有真实PP E2E与负对照支持release共识，但没有速度主张。建议频繁flush／退出／维护及流水P/D优先核引用和worker真正退出。

### SGLang修量化ignore对融合层的映射，防密集权重静默丢失

**项目／合入UTC／版本：**sgl-project/sglang；#52305 2026-11-28T11:01:00Z，`6d4f5750618f`；#52304 2026-11-28T11:00:54Z，`1840464670c9`。[PR #52305](https://github.com/sgl-project/sglang/pull/52305) · [PR #52304](https://github.com/sgl-project/sglang/pull/52304)。

compressed-tensors与AWQ原仅匹配融合后名字，checkpoint的q/k/v或gate/up排除项不生效；现展开shard并要求全部一致，混合部分拒绝，LFM2-MoE补自有w1/w3/w2映射。RTX A40、LFM2-8B-A1B AWQ200题旧空输出／0→87%；Qwen3.6-27B AWQ旧main拒加载，新96.5%，旧发行版则曾静默丢BF16。都是有限任务与所测revision，运行时构造mapping和部分regex边界仍未覆盖。建议混合精度加载用户优先采用并验每层参数实际被加载，不以成功启动代表权重完整。

### SGLang审计JIT核边界，并将Mamba packed偏移扩64bit

**项目／合入UTC／版本：**sgl-project/sglang；#50787 2026-11-28T10:36:51Z，`22de5c4b8f43`；#51285 2026-11-28T10:36:32Z，`eb59d7126485`。[PR #50787](https://github.com/sgl-project/sglang/pull/50787) · [PR #51285](https://github.com/sgl-project/sglang/pull/51285)。

审计覆盖reduce_max负数padding、LoRA prefix barrier、PDL前读取、量化和树采样32bit地址、TMA／对齐／输出形状；FP16 UE8M0 tiny组避免scale乘数overflow到±448，B200/H200逐项开发验证，SM120只compile，组合整套回归仍待跑。Mamba另在乘row stride前扩chunk索引，修token数未越界但投影元素数越2^31的最终state及带初始state扫描；A10上218543token×stride10240的patched结果对独立累和参考精确，原大shape未跑，普通shape前后精确且时间在波动内。建议长packed和JIT组合用户优先核边界，未将开发局部测试当全核安全证明。

### SGLang修滑窗验证树mask和Gemma4图像层mask范围

**项目／合入UTC／版本：**sgl-project/sglang；#51449 2026-11-28T10:36:38Z，`f0720cce160c`；#51778 2026-11-28T01:16:14Z，`9ea1fd7a2c2a`。[PR #51449](https://github.com/sgl-project/sglang/pull/51449) · [PR #51778](https://github.com/sgl-project/sglang/pull/51778)。

统一extend在prefix长于滑窗时误把rail长度当完整tree-mask stride／列起点，使草稿看到非祖先；修地址后RTX4090 sweep与失败负对照支持核正确性，未隔离真实模型文本效果，部分核时间约+1–2%。Gemma4另只在滑窗层用图像双向mask，full-attention保持因果；目前只修Triton，含512head自动升FA4的路径另留follow-up。两科MMMU59题净+1不是一般能力提升。建议含SWA投机和Gemma多模态服务优先核mask语义及后端分派。

### SGLang SynthID遇内置自定义processor时禁融合采样

**项目／合入UTC／版本：**sgl-project/sglang；#52410 2026-11-28T02:44:47Z，`f4a5621b736f`。[PR #52410](https://github.com/sgl-project/sglang/pull/52410)。

SynthID融合会直接采样并跳过后续custom processor，虽然flags互斥，Unlimited-OCR内置page guard无需flag仍会被漏。现在batch有custom processor就回unfused，保watermark后执行page guard；13个CPU测试含删条件即失败，没有模型A/B或量化性能。建议水印加结构化／OCR约束者优先核组合顺序。

### FlashAttention修Hopper score_mod反向和SM80/120 varlen越界

**项目／合入UTC／版本：**Dao-AILab/flash-attention；#3041 2026-11-29T01:06:58Z，`6de69f35f73d`；#2959 2026-11-29T00:58:15Z，`01d577b29c87`。[PR #3041](https://github.com/Dao-AILab/flash-attention/pull/3041) · [PR #2959](https://github.com/Dao-AILab/flash-attention/pull/2959)。

Hopper反向未pack GQA却把GQA比例传成Pack-GQA因子，q/head索引被重写，ALiBi梯度错、relative bias可NaN；改传1，H100八Q头BF16定向24项通过，MHA不变，973项回归外两失败与base相同。SM80/120 varlen前向另按每序列重算fastdiv，防padding query读aux超界；有效输出可完全正确，普通值测试抓不到。GB10 guard-page／sanitizer旧非法读、新无内存错误且输出逐位相同；SM80未真机验证。建议自定义score_mod训练／服务优先采用，并加入梯度和内存检查，勿仅比前向答案。

### PyTorch撤回点算／归约TMA自动调优，尚非当前main能力

**项目／日期／版本：**PyTorch；2026-11-29T00:34:46Z；`49749443067a`。[撤回commit](https://github.com/pytorch/pytorch/commit/49749443067ab9d6bc17e00d102e271dc3378e61)。

同一主窗内#199818先把点算和归约的TMA加载与pointer路径纳入autotune，随后完整revert。官方撤回记录写明它破坏了开源CI未跑的Meta内部测试，撤销809行变动中的主要新增路径；公开材料未披露具体内部失败机制，不能推测为某一种数值或性能回归。建议编译器团队继续观察修订，当前main不应按新TMA autotune已交付规划或复用首次合入性能结论。

<a id="coverage"></a>
## 覆盖、补录、更正与续查

- **归档基线与去重：**GitHub main为`5262d7f8d5e6a0b477309283c39ad2a9633e1a07`，远端51篇历史日报及索引共52个blob与本地逐项一致；最新远端索引已读取，远端树中没有额外AGENTS／CLAUDE指令。旧pending_uploads为空。本次只维护本地llm-monitor与tracker/llm-training-daily，不改llm-knowledge Wiki。

- **模型／厂商／数据来源：**主窗(2026-11-28T00:59:46Z,2026-11-29T05:09:29Z]，回溯自11月25日00:59:46Z。157个厂商、技术文档与发现入口直连，最终HTTP状态{'200': 118, '0': 21, '403': 8, '404': 10}；HTTP200也含Qwen、Seed、ModelScope等动态空壳，不能按完整正文审查。190个HF组织共380个模型／数据集目录，378个目录取回；amazon数据集、naver-hyperclovax模型查询重试仍失败。初始187组织差分90候选选择性核实，新增ai-sage／internlm／Sage-Med补查；官网、HF卡／config／提交链、arXiv全文、GitHub代码和中英文主题检索交叉回核。
- **全站创建目录：**模型取回2773个主窗候选，15次页请求的末页超时，最早成功条目为2026-11-28T11:29:54.000Z；从主窗起点到该时刻的尾段仍待补查，cursor保存在ledger，不能声称模型创建主窗闭合。数据集12页越过主窗起点，取回2231个主窗候选；这只证明创建目录遍历，不是全文筛查、全站修订覆盖或筛选结果。长尾及旧缺口均保留。
- **证据与补录：**11分析组、19稳定版本事件，关键判断有固定原文；Sage-Med论文11月25日／原仓权重26日／internlm迁移27日分开，GigaChat3.5Omni／GigaEdge／GigaAM／Liquid为26–27日补录；Sage-SciPerception九类权重原始11月6日属重要漏收补录，29日仅标签／论文链接更改，未当新能力。Fintan只收4B实质28日更新与9B27日修订，不收29日宣传链接改动。未跑设备实验、付费API或训练复现。
- **失败与待查：**ScaleAI两份DistressBench元数据可读，卡／提交链401，未推测内容；Liquid官方X全文由直连恢复，早先错误猜测地址已被稳定post2126374995399975380取代，后续只追正确地址。Liquid架构／权重／许可证／详细评测未披露，OpenRouter／Vercel仍soon。Sage-Med及科学投影器的许可证、部分科学任务编码器、Fintan编译学习引擎的完整复现材料继续查；MOSS音频批量修订、Hebrish和全站长尾未完成语义审查。所有历史pending保留，不能因本轮列表成功关闭旧缺口。

论文／评估：arXiv十分类尝试，重试后八类完整，cs.LG仍截断、stat.ML连接失败；所返回目录仍为11月26日。精确回溯Atom252／252条、最近更新时间仍11月25日，不能证明28—29日无新版本或关闭主窗。当前990唯一目录候选，25个未收录标题相关候选选择审阅；八篇固定v1及两篇作者实验／修订说明入选，均区分原始日期与发现日。MoLT HTML404，PDF先截断后重试恢复完整35页v1，并经web与本地提取核对表7／11；CoT向量HTML仍截断，主要方法和结果已读，全文传输不记成功。HF27／28／29目录取回；PMLR首页读到，ACL卷目录截断，OpenReview两API均403。当前17个标题候选、此前论文缺口、正式会议与版本史继续保留；没有把未审候选全部判为无价值。

工程：64仓默认分支四日回溯完整目录，82页／2224条；六核心merged首目录共283唯一行，Megatron/verl/slime/TorchTitan合入目录完整，vLLM总259与SGLang总333仅首100，后续正确分页连接器长时无响应，未关闭。20仓release各前10，非完整nightly修订史；93 PR正文与全部files（均不足100，changed_files数相符）及1 PyTorch撤回commit开读，91稳定事件、63分析组。1814未关闭候选含普通维护／标题筛除与未全文审阅，所有旧缺口继承。明确补录TorchTitan6375、verl8737/8876/8860、TRL8573/8611与OpenRLHF1429；新状态纠偏TorchTitan6428 revert及PyTorch497494。无设备／训练／推理实验。

硬件软件协同：31仓默认分支回溯目录共38页、1304个唯一commit，其中主窗215个；分页跨过72小时回溯起点仅证明目录取回。31个release入口各取最近10项，不宣称完整历史分页。读取60份PR正文及合入状态，60份完整差分文件列表、5份主干commit正文与定向diff；形成33组、64个稳定事件。Kimi集成774文件只定向审路由和KV声明；AITER二进制没有独立反汇编。正文均为项目方测量，本轮无设备实验。

官网/硬件文档共70个唯一入口、96次请求（含新AIN教程），重试后58个HTTP200且完整传输；HTTP200仍含内容不足页，不等于全文技术审查。NVIDIA Atom仍止11月25日，不作为28日无新文章证明；ROCm首页和英文目录仍止26日。检索补充中英文主题。实际失败：https://docs.nvidia.com/networking/（HTTP0，curl35）；https://docs.habana.ai/en/latest/Release_Notes/GAUDI_Release_Notes.html（HTTP0，curl35）；https://pypi.org/pypi/libtpu/json（HTTP0，curl28）；https://mlcommons.org/benchmarks/inference-datacenter/（HTTP0，curl35）；https://www.qualcomm.com/news/onq（HTTP0，curl28）；https://www.metax-tech.com/en/news.html（HTTP404，curl0）；https://docs.cloud.google.com/kubernetes-engine/docs/release-notes（HTTP200，curl28）；https://rocm.blogs.amd.com/artificial-intelligence/hyperloom/README.html（HTTP404，curl0）；https://raw.githubusercontent.com/mlcommons/inference_results_v6.1/main/summary_results.json（HTTP0，curl35）；https://mlcommons.org/2026/11/mlperf-training-v6-1-insights/（HTTP403，curl0）；https://www.hiascend.com/tech/20261125-1（HTTP404，curl0）；https://www.hiascend.com/tech/20261125-2（HTTP404，curl0）。

当前及回溯目录还有1241行未逐一完成语义审查（含普通维护，未全部判定有实质价值），保留pending-candidates.json。ATOM#3813无PR说明/测量，列定向代码审查待办；ModelingV2文档#22875由family集成一并说明不独立重收。旧CANN软件包/组件tag映射、libtpu与MLCommons及所有继承缺口继续，全球完整语义水位不前推。AIN本次只报告28日新教程，公开原语/样例不冒充本轮新正式包。

- **工程审阅范围补充：**93份PR的files列表条数与changed_files一致，但API省略6个大文件patch：含Octave decode、router tokenizer fixture和SpeCo四个大文件；未据此声称逐行全量代码审计。vLLM／SGLang合入搜索目录分页失败与默认分支commit目录取回分别记录。

- **补录与更正：**所有旧论文按原始11月25日补录；共享服务侧信道为11月19日重要漏收；Sage科学投影器原始交付11月6日，29日标签更新不算新能力。TorchTitan撤回与PyTorch TMA自动调优撤回按最终状态报告；任务表述评估使用当前295会话修订，不沿用189会话旧结论。MoLT的4,096输入摘要计时未重复明确硬件条件，保留该信息缺口。此前日报正文不被静默改写。

- **覆盖结论：**上述是本轮实际检查与定向深读，不能称全面监控；厂商无条目不代表无发布。历史未完成区间、动态正文、版本史、论文／长尾候选、CANN组件映射、libtpu与MLCommons缺口均继续保留。下一轮从本次扫描截止续查并回溯72小时，优先补传失败档案及上述未完成项；全局完整语义水位保持为空。
