# LLM 技术动态日报 · 2026-12-01

> 时区 **Asia/Shanghai（UTC+8）**。主扫描窗口 **(2026-11-30 10:12:12, 2026-12-01 09:03:42]**；回溯72小时至 **2026-11-27 10:12:12**，并保留此前未完成区间。实际生成 **2026-12-01T09:25:18+08:00**。本轮先核本地归档、持久化状态及GitHub最新归档：11月30日文件已在`tracker/main@7d9d3c417934`且正文／索引回读相同，本地滞后的待上传标记已纠正。下述按固定论文版本、模型快照及release／合入commit去重；扫描截止只作为发现续扫位置，**不表示全来源语义审核完成**。条目原始UTC时间会明确标注，其他时间默认上海时区。

LLM为大语言模型，MoE为混合专家，KV为键值缓存；SFT为监督微调，RL为强化学习，RLVR为可验证奖励强化学习，GRPO为组相对策略优化，OPD为在策略蒸馏，LoRA为低秩适配，MTP为多词元预测，GDN为门控DeltaNet，KDA为逐通道门控Delta注意力，MLA为多头潜在注意力，SWA为滑动窗口注意力。TP／PP／DP／CP／EP为张量／流水线／数据／上下文／专家并行，PCP为预填充上下文并行，DCP为解码上下文并行，FSDP为全分片数据并行，P/D为预填充与解码拆分。TTFT为首词元时延，TPOT为每输出词元耗时，ITL为记录的流块间隔；三者的统计端点和分母不能互换。GEMM为通用矩阵乘法，SDPA为缩放点积注意力，RMSNorm为均方根归一化，RoPE为旋转位置编码，JIT／AOT为即时／提前编译，CI为持续集成，CTA为线程块，TMEM为Tensor Memory，LDS为AMD本地共享存储，RDMA为远程直接内存访问，HBM为高带宽显存；BF／FP后的数字表示浮点位宽，A／W后的数字表示激活／权重位宽。所有实测均为作者或项目方报告；本轮只读原文和源码，没有运行训练、设备实验或付费API。

## 本次重要变化

- **预训练可研究性有实质增量。** Ai2 Olmicro开放五个混合架构尺寸及1,707个中间checkpoint，适合研究训练轨迹；精确中训／长窗数据仍分阶段补齐，不能称所有阶段已完全可复现。[官方模型与报告](https://allenai.org/papers/olmicro)
- **后训练的资源成本和一致性值得优先读。** PocketRL将7B数学RL放进单RTX5090，84%指持久训练状态压缩；Unimatch可在不同并行度间保前向逐位一致，但增加通信与显存，反向不在逐位保证内。[PocketRL](https://arxiv.org/html/2611.37942v1) · [Unimatch](https://arxiv.org/html/2611.37869v1)
- **多模态发布带来了可核工件，也带来新的评分边界。** Clipstral开放图文视频嵌入，Docling V2以DocLang与MTP提高批量页吞吐；原生高分辨率不等于小细节可靠，作者重新映射的文档评分也不能与原榜单直接横比。[Clipstral固定卡](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/blob/4d0e936674cff0439f1727058fcf98fc15066090/README.md) · [Docling报告](https://arxiv.org/html/2611.37727v1)
- **有直接可复现价值的工程变化。** 网络盘冷加载由mmap小页fault改为pinned大块读取；TPU去掉无用采样搜索；GDN上下文并行、训推状态和KV池正确性也继续落地。端到端、单层微基准与旧revision结果均分别标明。[加载PR](https://github.com/NVIDIA/TensorRT-LLM/pull/21588) · [采样PR](https://github.com/vllm-project/tpu-inference/pull/4012) · [GDN CP](https://github.com/NVIDIA/TransformerEngine/pull/3826)
- **上线状态和证据仍需逐项核。** Iris开放模型／数据，但SGLang实际集成代码仍是未合入预览；Neuron 2.34的vLLM插件转正式，而训练与NKI部分功能仍Beta／实验。不能因文档已合入或使用现在时就视作稳定main能力。[Iris预览代码](https://github.com/sgl-project/sglang/pull/54109) · [Neuron正式release](https://github.com/aws-neuron/aws-neuron-sdk/releases/tag/v2.34.0)
- **负结果直接影响优化选择。** PaPaSpec主表多用一张H100，高并发可退化；MoRI atomic-free长压仍有旧数据段；Ascend专家池明确有损，精确双缓冲又需多一整层显存。更正ITL口径和跳过热更CI等事件也应进入验收清单。[PaPaSpec](https://arxiv.org/html/2611.37439v1) · [MoRI压力边界](https://github.com/ROCm/mori/pull/996) · [Ascend专家池](https://github.com/vllm-project/vllm-ascend/pull/21680)

[模型与技术报告](#topic-1) · [预训练与架构](#topic-2) · [后训练](#topic-3) · [推理与部署](#topic-4) · [开源工程](#topic-5) · [硬件软件协同](#topic-6) · [评估与可靠性](#topic-7) · [覆盖与续查](#coverage)

<a id="topic-1"></a>
## 模型与技术报告

### Olmicro：把小型混合架构做成可追踪训练过程的研究套件，精确数据复现仍分阶段

**机构／日期／版本：Ai2；11月30日官方发布；五个Base为275M、450M、810M、1.4B、2.7B；2.7B固定`7a7826f1f953`，训练代码`ee2ebcdb6198`；模型／代码Apache-2.0，数据ODC-BY-1.0。建议预训练、缩放规律与机制研究团队深入阅读，考虑定向复现。** 五尺寸共用4层门控DeltaNet（GDN）＋1层全注意力的混合模式，从头不用位置编码；循环层提供顺序信息，减少全注意力层则降低长窗状态。每非嵌入参数固定2,000个预训练词元，再各加100B中训与长窗词元至64K；总量623B–5.27T。论文表3的1–103个八卡B300节点日是按6ND与50%模型浮点利用率估算，不能当实测墙钟。相较只开放最终权重，更大价值是全阶段权重分支、优化器／数据加载状态和评估工件：本轮实际数五仓分支，扣除五个main后正好1,707个中间checkpoint。[65页报告§2、表3](https://allenai.org/papers/olmicro) · [固定模型卡](https://huggingface.co/allenai/olmicro-2.7b-base/blob/7a7826f1f95306b8e8f11da69a4ae6905dceab89/README.md)

**开放不等于五尺寸全阶段已逐词元复现。** 固定代码声明预训练可从公共镜像重建，同硬件等条件的续训前几步loss约差1e−4；810M／1.4B的公共中训数据差0.18%，长窗镜像是不同采样，精确数据仍上传。报告图3显示64K训练范围内有竞争力，128K明显下降；表20为配置推导的状态内存，不能改写成实际端到端加速。2.7B在64K、16位KV下六层注意力约1.5GiB，加24层GDN约48MiB；没有消除随窗长增长的全部状态。Base未做指令／安全微调，数据以英语为主；采用先固定规模、阶段、内核与数据指纹。[复现边界／依赖版本](https://github.com/allenai/olmicro/blob/ee2ebcdb619899f7f6384730f091cb69c33b30e3/README.md)

### Clipstral：图像、短视频与多语长文本共享嵌入，原生分辨率仍未解决微小细节

**机构／日期／版本：Mistral；11月30日；`Mistral-Multimodal-Embed-1B@4d0e936674cf`；权重、分词器与自定义推理代码Apache-2.0，技术报告alphaXiv v1。建议多模态检索与数据筛选团队深入阅读，考虑复现。** 1.24B双编码器将三种输入投到1,024维；视觉塔逐帧编码后，四层时空编码器联合读取所有帧的patch，区别于只平均每帧向量。表9的等记录训练浮点运算量消融，在16帧、64×H200、无图像回放下，patch时空编码＋对齐的检索／分类为62.9／59.9，对逐帧向量路径60.7／59.2，支持这个设计选择。37项统一零样本评测中，图像／视频检索R@1均值80.2／64.0；每数据集从四分辨率、三变换挑最佳，不能当固定输入配置分数；分类并非同级全面第一。[固定卡／完整比较](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/blob/4d0e936674cff0439f1727058fcf98fc15066090/README.md) · [56页报告表9](https://pdfs.assets.alphaxiv.org/2611.clipstral-mistral-multimodal-embed-1bv1.pdf)

报告的V*细节分类只有191项：整幅原生图40.3%，机会水平36.0%，知道目标位置再裁图才67.5%；因此“能吃高分辨率”不代表能可靠发现小目标。视频训练最多约一分钟、16均匀帧，长视频未获验证；当前各模态分别编码，未支持图文联合输入或文档／代码专门检索。时延图为单H200、448px、batch1、视频16帧，排除预处理与分词；不能直接外推在线检索全链路。官方交付以权重／推理代码为主，本轮未核到完整训练数据与训练重建链。[报告§4.8–4.10、图11与§5限制](https://pdfs.assets.alphaxiv.org/2611.clipstral-mistral-multimodal-embed-1bv1.pdf)

### Granite Docling V2：用DocLang减少结构化输出长度，吞吐收益与质量评分协议都需固定

**机构／日期／版本：IBM；11月30日发布；2B `a1b4c952511c`、500M `b2c4996c32b9`，Apache-2.0；报告2611.37727v1于11月27日提交，本轮随交付补录。建议OCR、检索增强生成（RAG）和文档数据团队深入阅读。** 两模型一次把整页转为带元素类型、512×512坐标、阅读顺序、表格及公式的DocLang；标签／坐标均为单词元，降低自回归解码量。500M密度路由只在密页增加视觉词元，三层多词元预测（MTP）头再草拟三个词元供主模型验证。单H100、2,078页ParseBench、贪心、两轮计时中位、8／64／256并发取峰值，2B从6.80到10.07页/秒，500M从14.19到18.49；不是单请求速度，亦非与任意OCR服务相同预算。[报告§5、§10表10](https://arxiv.org/html/2611.37727v1) · [固定权重卡／服务条件](https://huggingface.co/ibm-granite/granite-docling-v2-2b/blob/a1b4c952511c391036c850cf755bded552734f4d/README.md)

评分将各系统输出映到作者人工修订DocLang真值，**不能与原榜单分数横比**；原报告主表十集20,502页，当前卡表却为九列16,205页，不能拼成同一总体。报告仍显示表结构和公式落后最强系统，密页小字、并排表格及手写存在失败。2B实际2.48B主模型＋208M草稿头；500M实际约0.54B＋草稿头。权重与推理接入已开放，但Flash版本为IBM watsonx产品交付；卡内vLLM依赖nightly、MLX投机路径依赖未发行主分支，未当作稳定版通用兼容保证。解码必须保留special tokens，且只支持规定任务提示，不是通用文档问答模型。[固定卡的评分口径与运行限制](https://huggingface.co/ibm-granite/granite-docling-v2-2b/blob/a1b4c952511c391036c850cf755bded552734f4d/README.md)

### Granite Embedding Vision R2：一次编码同时提供粗检索与多向量精排，147KiB仍只是向量存储

**机构／日期／版本：IBM；11月30日正式材料；`0af1e7941608`，Apache-2.0；仓创建10月30日，非以创建日充当发布日。建议视觉文档RAG团队深入阅读。** 748M模型把NaFlex页图patch经窗口Q-Former压缩4倍后交给ModernBERT，一次输出768维单向量和128维逐词元多向量；可直接粗搜、MaxSim精搜或粗搜后重排，不必重复编码页面。八集非加权nDCG均值多向量0.721、单向量0.601；ViDoRe v3取@10，其余@5，不能当同一截断值指标。单H200、BF16、batch32、FlashAttention-2及GPU图像预处理、ViDoRe v1/v2下35.3页/秒，质量更高的pplx-embed-v2-late-0.6b为0.753／17.4页/秒，体现速度质量权衡。[固定卡／配置与评估](https://huggingface.co/ibm-granite/granite-embedding-748m-vision-r2/blob/0af1e79416089d81314aa00e608d38a9e1f77d01/README.md)

约600个多向量为147KiB/页，单向量1.5KiB；数据库索引、元数据与页图额外计算。压至32向量int8约4.1KiB，保留96.0%质量的证据只来自ViDoRe v1/v2，不能套到八集0.721。最大2,880视觉patch限制微小字；同文多语版本可能更偏英语，文本塔的200+语言支持不等于全部语言均有视觉训练验证。正文H200数据旁却举“一张H100约八小时/百万页”，未给对应H100计时，不能沿用该硬件外推。公开卡有训练阶段／数据类别与推理实现，未建立完整训练语料可重建。[官方作者博客的条件与存储边界](https://huggingface.co/blog/ibm-granite/granite-embedding-748m-vision-r2)

### ETA0-preview-27B：开放具身闭环权重与草稿，训练成本比和通用能力保留仍有明显边界

**机构／日期／版本：OpenMOSS／上海创智学院；11月30日；主模型`9055d894837f`、DFlash2 `18e0c04d4183`，代码`06e1e639574a`，Apache-2.0。建议具身Agent团队深入阅读，考虑复现同harness对照。** Qwen3.8-27B经6,000步全参监督微调，使用多视角观测→结构化笛卡尔动作→环境回执→再观察的闭环。项目页对齐1,640 episode、初始状态、提示及源文件，在BF16、H200 TP2、60分钟active预算、262K窗、DFlash2 K=7下，比MIT PEAR成功率56.59%→64.27%，平均active时间35.57→32.82分钟；PEAR原始解码更快，不能把任务收益归成更高token吞吐。[固定模型卡](https://huggingface.co/OpenMOSS-Team/ETA0-preview-27B/blob/9055d894837f381b54212665cef9aa3548e91ceb/README.md) · [官方逐项条件／失败](https://openmoss.ai/OpenETA/)

“约十分之一训练成本”来自不同训练范式的粗量级对照，未提供匹配总账，不是等计算量消融。无视觉问答回放后，RealWorldQA降7.06点、ERQA降9.50点、DeepSWE1.1降18.59点；不能因SWE-bench Pro仅降0.62点称通用能力完全保留。实机零样本常规抓放9/10、未见物体3/5，插花又用一条示范，不混成大规模零样本成功率。5090本地路径含精度权衡，不等同两卡H200基准。当前main发布ETA0 System，旧Stage2 harness保存在独立分支，网页基准不能直接归到未核同版的任意main运行；完整训练／新报告仍有后续披露。[固定代码的版本分界](https://github.com/OpenMOSS/OpenETA/blob/06e1e639574a2c51f99fa00a28c0119f127ff544/README.md)

### Seed Audio 1.5：视频参考、分轨与六分钟生成进入产品，公开证据仍以主观内测为主

**机构／日期／版本：ByteDance Seed；11月30日官方发布，网页快照；目前确认Dreamina等产品可用，本轮未定位权重、训练代码或独立技术报告。建议音频生成团队阅读，暂继续观察。** 模型把文字、最多六段音频参考与视频映入共享条件并对齐统一时间线；较1.0增加视频配乐、按说话人／音效类别分轨，单次上限两分钟→六分钟，时间戳控制由台词扩到音乐、音效和环境声，视频配音覆盖30+语言。价值在“画面决定何时发生、文字补画外内容、音频决定音色”的组合控制，而不是单一语音识别或通话模型。[官方发布／方法与示例](https://seed.bytedance.com/en/blog/introducing-seed-audio-1-5-audio-creation-for-professional-production)

官方给分离纯人声可用率超过96%、四类时间戳任务可用率超过85%／高质量率超过73%，但未完整给评审人数、样本量、置信区间和可重建协议，不能当公开基准胜出。长复杂片段仍漏指令、低资源语言韵律不足、分轨仍串音；示例质量不保证任意素材。API／音频创作Agent的未来计划与当前产品可用状态分开，不把“本周将上线”写成已经普遍可调用。[官方评测与限制](https://seed.bytedance.com/en/blog/introducing-seed-audio-1-5-audio-creation-for-professional-production)

### Qwen-Audio-3.1-Live：前台语音与后台任务协作已文档化，服务名不等于固定模型快照

**机构／日期／版本：阿里千问；11月30日公告线索，本轮核到官方API及接入文档；国际模型页已标11月23日更新，属于正式公告／文档补核，不称11月30日首次开放。建议实时Agent接入团队阅读。** 前台持续语音对话时，Client模式由应用执行业务任务，Responses模式由平台调用指定后台模型，再把进度／结果交给前台；支持函数调用。API模型页明确不支持结构化输出、上下文缓存、批量推理或调优；系统指令＋函数定义上限65,536词元、最多五条WebSocket连接。[官方模型契约](https://www.alibabacloud.com/help/en/model-studio/qwen-audio-3-1-live)

接入文档把URL里的`qwen-audio-3.1-live`作为服务入口，示例`session.model`却为`qwen-audio-4.0-realtime-preview`；应记录会话实际前台模型，不把入口别名当可复现checkpoint。旧`/api-ws/v1/realtime`仍能用但不再维护，迁到`/api-ws/v1/live`。按连接时长计费，最少三秒，静音／空闲仍计费，后台词元另计；这会影响“边等任务边交谈”的总成本。没有本轮可核固定权重、训练交付或严格延迟对照，二手83.65等榜单数字不纳入。[当前中文接入文档](https://platform.qianwenai.com/docs/developer-guides/speech/qwen-audio-live) · [国际WebSocket文档](https://www.alibabacloud.com/help/en/model-studio/qwen-audio-live-websocket-access)

### Qwen-Audio-Jev规范仓与报告补齐：Tiny的候选位置与阈值边界比重复报新模型更重要

**机构／日期／版本：阿里Token Foundry／FunAudioLLM；11月30日新增规范Jev／Tiny仓与13页报告；`e6a1f250afa9`／`b79d29e67543`，报告代码提交`d8b50fd5b5f6`。与昨日goodwin71工件按同一工作去重。** 仍是预设候选CHOICE、命题概率NOUL、等级期望SCORE直接读出，不需生成答案；每问题单独条件前向，不能把多个问题当一次免费批量读出。报告新增Tiny对64候选位置旋转的量化：MMAU-mini／MMSU／MMAR相较原始选项平均准确率分别降7.00／8.52／5.88点；Jev相应差异小于0.3点，说明小模型接口容量不等于候选置换鲁棒性。[固定规范模型卡](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev/blob/e6a1f250afa9438ae084df78581785ae9c6513ca/README.md) · [新报告§4.2表5](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/d8b50fd5b5f68356b8e96b9e5b4386071ae21f39/docs/technical_report.pdf)

NOUL在In-the-Wild固定0.5阈值，Jev假阴性59.31%、ROC AUC72.55%，不能把一个语音验证高分推广到音频伪造判别。流式160ms是决策采样间隔、非端到端实测时延；本文仍没有完整吞吐账本或精确聚合评估checkpoint重建。代码MIT与权重CC-BY-NC-SA-4.0分开，不因规范仓换名写成商业许可放宽；本轮新证据是规范交付与局限量化，非重新发布底层方法。[报告§4.3／4.5](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/d8b50fd5b5f68356b8e96b9e5b4386071ae21f39/docs/technical_report.pdf)

### Metis 1.7新增34页报告：生产核失配与修复边界比更新速度数字更有价值

**机构／日期／版本：Lernex；报告署11月28日，11月30日22:05 UTC随`6350e0f64217`公开；Apache-2.0权重。昨日已报模型，本条只补新报告。建议自定义内核、稀疏架构训练团队深入阅读。** 报告把4K失败拆成可定位的生产实现偏离：压缩滑窗注意力始终只保留512个压缩词元、索引器每128词元才重选、压缩键按块而非词元转动；另第一遍动态专家被`pass_index > 0`护栏锁成八路。第一遍监督退火到零后，残差量级膨胀、第二遍被迫抵消；后续恢复监督不等于擦除整段训练历史。后训冻结空槽阈值还让第二遍平均专家由7.93升至11.22，活跃参数／成本因此变化。[固定34页报告，图1与故障复盘](https://huggingface.co/Lernex/Metis-1.7-Logos-Research-Preview/blob/6350e0f64217e89d85a28162138eb11c9d69805b/Metis-1.7-technical-report.pdf)

这些修复被作者归到下一代从训练起点实施，当前Preview仍4K有效边界，不能写成问题已修。三值主机表在同参数下只保留BF16约86%的收益，收益来源是单位字节容量；后量化BF16表反而损失超过表本身收益，因此也不能省略“从零量化感知训练”。当前卡还把单会话速度口径改为首词元后流速，多会话仍算整轮总吞吐；246token/s与昨日233不应直接解读成新版本加速。新增报告提供预算和失败证据，但未证明完整训练数据／脚本均可恢复。[报告§3与结尾；固定卡速度定义](https://huggingface.co/Lernex/Metis-1.7-Logos-Research-Preview/blob/6350e0f64217e89d85a28162138eb11c9d69805b/README.md)


### Sage-SciPerception训练样例扩到七模态：原始信号仍未交付，全训练数据仍需申请

**机构／日期／版本：InternLM／上海人工智能实验室；11月30日；训练集固定`05e29c8665bc345fc439116ecf2f677beafeb293`，混合上游许可。昨日已报EEG两例，本轮是样例交付增量，建议科学模态接入团队阅读。** 当前新增CIF晶体、ECG、光谱、蛋白结构／序列及XRD，与EEG合计七模态，各两条监督行，并提供manifest、原对象索引、offsets和冻结编码器状态；不是只放占位JSON。索引被重映射到小特征数组，训练行可追溯其实际消费状态，能检查投影器数据接口。[固定数据卡／形状与来源](https://huggingface.co/datasets/internlm/Sage-SciPerception-Training/blob/05e29c8665bc345fc439116ecf2f677beafeb293/README.md)

这14条只是已验收训练split的切片，**既非原始波形／科学对象，也非完整训练集**。上游REVE为Responsible Use许可、SciTS协议含CC-BY-NC-SA、多个科学源要求另查；模型／代码Apache-2.0不覆盖所有输入数据。完整数据仍需邮件申请；本轮只读卡、manifest与监督行，没有跑训练或设备验证，不能称七模态完整训练复现已闭合。

<a id="topic-2"></a>
## 预训练与架构

<a id="paper-2611-37952"></a>
### RiRoPE：稀疏选择后重排位置必须进入训练，长距优势伴随旋转成本（补录）

**版本／原始提交时间：**2611.37952v1：2026-11-27T18:59:26Z。

每个query把选中的key按原顺序连续编号，让相对距离受注意力预算而非总序列长度约束；块稀疏MHA复用块内key旋转，跨块旋转移到query，避免每对query-key都物化。作者在相同OLMo-3-7B起点及数据／优化器下，以64×H20完成50B token@8K再50B@64K。64K RULER为80.24，对稀疏RoPE＋YaRN74.10；HELMET47.37对42.97。512K RULER72.17，对NoPE70.63；不能只挑较弱YaRN15.21作为全部比较。

PDF §4.2与表2–3支持长距结果；HTML虽闭合却在表1标题后丢失正文，本轮用36页PDF恢复。H20测跨块旋转额外前向核心attention约8–13%，不含Q/K预旋转；超长最终仍受indexer随历史增长制约。MLA/MQA只给实现推导，模型实验证据止于MHA。论文链接的官方RiRoPE仓库本轮GitHub404，机制未作代码验证。 [PDF pp10–15；Tables 1–3；Fig.6；§5](https://arxiv.org/pdf/2611.37952v1)

<a id="paper-2611-37471"></a>
### PKM记忆稀疏缩放：容量、活跃计算和数据须独立建模（补录）

**版本／原始提交时间：**2611.37471v1：2026-11-27T13:52:57Z。

作者用DCLM-Edu、共享骨干与训练设置，收集44配置421训练终点，活跃非embedding参数至2.0B、总容量至21.9B、数据至128B token；分别拟合Product Key Memory（PKM）、MoE、STEM和dense。相同PKM／MoE系数合并拟合在五个匹配留出测试均更差，支持按架构分开，而非把所有稀疏容量视作同一缩放坐标。

容量相对算力充裕时预测PKM更优，中间区MoE、算力相对容量充裕时dense；这些是拟合损失面选型，不是下游任务全面领先。移动端7.6倍吞吐来自容量超DRAM、512-token处理窗的roofline模型，**不是手机实测**。PKM参数坐标本身也不是物理checkpoint或训练显存的精确字节数。 [§3–5；Table 1；Appendix A/B/F；hardware roofline](https://arxiv.org/html/2611.37471v1)

<a id="paper-2611-37814"></a>
### 循环模型两种取舍：RLD抑制晚期漂移，预测晚态则减少原生loop（补录）

**版本／原始提交时间：**2611.37814v1：2026-11-27T17:42:33Z；2611.37142v1：2026-11-27T09:35:16Z。

RLD用深度调制、残差轨迹修正及更新裁剪控制循环hidden state；Ouro／LoopVL、18任务中高loop更稳定，但有低深度退步和额外推理代价。Ouro1.4B深度16对SFT：训练11.6→8.1小时、参数15.1→4.2M，但TTFT297.8→309.9ms、输出间隔302.3→306.1ms；不是减少loop的推理加速。

另篇One-Loop冻结预训练模型、从首loop预测末态／倒数末态，再保留最终原生更新，四语言架构两loop对三loop约1.34–1.50倍forward提速。12loop GPT-BERT近5倍、16loop谜题近8倍不能混成通用LLM解码成绩；Sudoku两loop71.53%远低16loop92.29%。须按任务和终态计算价值分别选“保持多loop质量”或“有损跳loop”。 [RLD §4/Tables 3–5；One-Loop §4/Fig.3–5/Tables 7–11](https://arxiv.org/html/2611.37814v1)

<a id="topic-3"></a>
## 后训练

### harness-hub的Inkling 2 Mini适配：把工具操作压短，收益主要来自减少超时

**机构／日期／版本：harness-hub；11月30日；LoRA `14b5b5ad446a`，Apache-2.0；非Thinking Machines原生新版本。建议编码Agent／强化学习团队深入阅读。** 在pi harness、高推理强度下用TRL异步组相对策略优化（AsyncGRPO）训练低秩适配（LoRA），面向工具行为效率。89项Terminal-Bench2.1、每项三次、每次一小时，avg@3从44.2%到56.9%，配对差12.7±6.4点；267次尝试超时124→67。放宽四小时后58.1%→61.0%，差3.0±4.7不显著；新128K／更宽窗实验亦未证明能力上限提升。[固定卡的预算对照／区间](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted/blob/14b5b5ad446a7686eb9cc9f0accfc4e7e4cb0ec2/README.md)

双方都解出的33项TB任务，工具调用少22%、输出词元少38%；这是条件在共同成功子集上的效率，不能直接套所有任务。pi1.7、HF Sandboxes、vLLM nightly`b976fff86af8`、温度1、131K上下文、32K输出／轮、100步；不能和底座卡不同harness的71.6%横比。四小时结果尚provisional，GGUF合并版未重评，Transformers serve段仍标未测。权重／配方／轨迹入口开放，采用先核实际harness、预算与开源训练任务的去污染协议。[部署、配方与污染检查](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted/blob/14b5b5ad446a7686eb9cc9f0accfc4e7e4cb0ec2/README.md)

### SmolLM3 add-on v3：补可分享JSON与金融工具，格式收益与语义收益要拆开

**机构／日期／版本：Sentovara；11月30日；`d31cb3339134`；Apache-2.0。建议小模型与确定性工具团队阅读，考虑定向复现。** 底座不变，新增公开自产数据JSON适配、4,000金融工具题＋1,000通用题，路由增至11,800请求。JSONSchemaBench2,554项，原样JSON符合schema由0到70.9%，但去掉底座代码围栏后为71.9%对72.5%，大部分增量是格式遵循，非schema理解跃升；自产500项99.6%更容易，不能替代现实分布。金融300题模型＋相同工具52.7%→适配＋工具100%，数字来自确定性工具。[固定卡／结果与实际调用](https://huggingface.co/Sentovara/SmolLM3-3B-addon-pack-v3/blob/d31cb3339134268fa80ef8b57842eee58e1a396e/README.md)

端到端发布检查中，自然语言JSON请求仍被路由到none，需直接`pack.json(schema, request)`；数组顶层因训练仅对象而易失败。新路由缺失技能检出403/450→324/450，虽不改变回退底座的答案，却少记了需求缺口；v3路由对全JSONSchemaBench未重跑。贪心、no-think、Transformers＋PEFT条件，未提供独立质量区间或设备吞吐。与昨日v2去重，实质新增是可分发JSON链与工具技能，不是新3B底座。[固定卡的发布回执与限制](https://huggingface.co/Sentovara/SmolLM3-3B-addon-pack-v3/blob/d31cb3339134268fa80ef8b57842eee58e1a396e/README.md)

### Sentinel S1 32B v2：少答后无标记答案更准，整体知识正确率并未提高

**机构／日期／版本：Sentovara；11月30日v2；`395f927c83de`，LoRA Apache-2.0；Olmo3.1-32B底座固定`ac0587e4a774`。建议置信度与检索路由团队阅读。** 用底座五次自答的历史正确率标“直接答”或`UNSURE:`，v2在v1上两轮身份／原训练例补训。同9,255题，无标记答案2,580→1,426，正确率68.2%→86.1%，错误检出87.5%→97.0%；整体准确率28.9%→28.6%，收益来自更保守选择，并非学会更多知识。外部搜索后的47.4%又是系统收益，不应归为裸模型准确率。[固定卡／分母与配方](https://huggingface.co/Sentovara/Sentinel-S1-32B/blob/395f927c83dea03894f5d3a06a31c58a505fdf5b/README.md)

v2沿用同九项验收集，不能当新的独立泛化验证；有评估脚本与汇总，但训练代码未公布。身份40题全对也仍有“先说No再给正确事实”的极性毛病。指标来自脚本匹配且未给多种子区间，应评估实际域的回答覆盖率与未标记错误率，再决定检索触发策略。[固定卡的已知问题／交付范围](https://huggingface.co/Sentovara/Sentinel-S1-32B/blob/395f927c83dea03894f5d3a06a31c58a505fdf5b/README.md)

### Skill-Venus：从Agent执行中学技能检索，公开数据只是完整训练的子集

**机构／日期／版本：inclusionAI；本轮11月30日规范文档，仓创建11月26日；模型`8841b8e08edf`、数据`acc3e4db2e98`。模型Apache-2.0，项目自产数据Apache-2.0，第三方技能沿各自许可。建议Agent检索／技能库团队深入阅读。** 基于Qwen3-Embedding-0.6B，结合查询相关性、下一步实际使用和可见任务进展构造正例，已知多正例从批内负例剔除。1,000执行中搜索查询、352任务的SkillBench-Venus-S上Recall@5为33.05，对底座23.11；完整请求SkillRet85.04对59.76。不能因后者高分推出执行中动态搜索同样可靠，前者仍只召回约三分之一标注正例。[固定模型卡](https://huggingface.co/inclusionAI/Skill-Venus-Embedding-0.6B/blob/8841b8e08edfb6ce36c31ae81ac1d1d205054255/README.md)

公开964,775技能语料、50K／100K／500K／全量子集、预建索引、250可执行任务及70K查询／73,379正例；训练页明确完整训练另含内部数据，不能称端到端全量可复现。搜索集用模型标注池化候选、未标注对记零分，小语料子集会保留所有gold技能，规模比较需固定候选与版本。模型要求查询指令前缀、技能`name | description | body`格式，需移除YAML front matter；格式错位会把方法收益与封装差别混在一起。[固定数据的训练／评估边界](https://huggingface.co/datasets/inclusionAI/Skill-Venus-Data/blob/acc3e4db2e98d956cd2bd6dd1aa675adcf33dfb7/training/README.md)

<a id="paper-nvidia-nemo-browser-workflow-125781"></a>
### Nemotron 3.5 Super VL浏览器后训练教程：20题成功率提升，公开配套仍未交付

**版本／原始发布日期：**官方文章：2026-11-30T17:00:00Z。

NeMo Gym负责连接截图、工具、应用状态和结果验证器，NeMo RL用组相对策略优化（GRPO）采集多次尝试并更新模型。官方报告50步训练后，锁定的20个support-workflow测试任务从10/20到17/20（50%→85%，+35个百分点），7题改对、0题退化；示例增量是把要求Urgent的工单正确设优先级，不能外推成通用浏览器能力提升。文中要求预先分离训练／验证／测试、先验验证器及坐标映射，但没有披露GPU数、训练时间、重复种子或完整配置。

**发布边界：**正文把运行脚本、support-workflow-v1数据和结果指向companion目录；本轮固定[Nemotron源码快照](https://github.com/NVIDIA-NeMo/Nemotron/tree/102afc57bb76f3c00547779fcb3a5af09ff2bce1/use-case-examples/Nemotron-3.5-Super-VL)却仅含“Coming Soon”README，data路径404。因此当前是官方教程及作者结果，完整可复现交付未核到。 [正文Steps 1–3；固定仓库目录与README/data404](https://developer.nvidia.com/blog/post-train-nvidia-nemotron-3-5-super-vl-for-specialized-computer-use-agents/)

<a id="paper-2611-37869"></a>
### Unimatch：消除非结合归约，让不同并行配置的rollout／trainer前向逐位一致（补录）

**版本／原始提交时间：**2611.37869v1：2026-11-27T18:24:53Z。

训练和生成两引擎的浮点加法归约顺序不同，可产生训练—推理不一致。Unimatch将张量并行（TP）改为各卡完成完整输出后gather；上下文并行（CP）及专家并行（EP）必要归约改整数累加，并共用单项运算、尺度及网格规则，允许引擎保留不同配置。

作者用vLLM＋Megatron＋verl、64×H20，在Qwen3-30B-A3B的300步DAPO数学训练中，16.6B响应token前向全一致；同响应回放下，两个MoE模型step时间为原生0.98–1.04倍。原生及截断重要性采样（TIS）运行崩溃、Unimatch持续改善，是各一次训练的特定recipe证据。代价包括TP通信2.00–2.30倍、trainer峰显存1.21–1.34倍；EP反向误差高于Megatron。**逐位保证覆盖前向logprob，未保证所有反向梯度一致**；仅相同指令给相同bits的GPU适用，固定点布局逐模型设定，KDA／Mamba-2尚未实现。 [§3–7；Table 1、Fig.6–10；§9 limitations](https://arxiv.org/html/2611.37869v1)

<a id="paper-2611-37942"></a>
### PocketRL：激活拟合梯度投影与低位舍入余量，将7B数学RL放入单5090（补录）

**版本／原始提交时间：**2611.37942v1：2026-11-27T18:58:10Z。

ActGRA用输入激活的随机线性组合做QR分解，构造低秩基底并在投影空间存梯度和优化器状态；BF16训练／生成共用权重，另存4-bit舍入余量累积小更新。不是仅更新固定LoRA适配器。固定[源码82ffdcc5](https://github.com/dualverse-ai/pocketrl/tree/82ffdcc5b8bc4f02975c4c824c2bd1ea92448a09)中，`pocketrl/actgra.py::_ProjectedLinear.refit`对应激活QR与动量基底迁移，`RoundingRemainder.add_low_rank_`对应BF16更新及打包余量。

Qwen2.5-Math-7B、8552道MATH训练题、500步Dr.GRPO、每步16题×8响应、4096上下文／3000输出、rank128，作者报告单RTX5090峰22.5GiB、7.3小时；六数学集avg@8平均43.0±0.2，对同框架Dense40.1±0.7、LoGRA41.8±0.3（三种子标准误）。$4.71按11/25租价估算，排除评估／闲置／存储，并非任意7B训练总成本。84%是**持久训练状态**113→18GiB，不是峰显存下降84%；1.5B主实验余量实际8-bit。仅一个模型家族、六数学集，不能视作长程Agent或通用RL无损替代。 [§2–3；Tables 1–5；Appendix C/F；固定actgra.py](https://arxiv.org/html/2611.37942v1)

<a id="paper-2611-37166"></a>
### Pacemaker：围绕完整GRPO组供给协调admission、缓存和训练借卡（补录）

**版本／原始提交时间：**2611.37166v1：2026-11-27T10:03:42Z。

单条轨迹完成不等于一组可训练，长工具延迟又会饿住trainer。Pacemaker以完整group交付为中心，结合KV水位门控补位、接近完成组优先和KV／Mamba状态联动保护，再比较可训练前段与剩余rollout时长决定借卡。

64×H200、124B Ling-3.0-Flash，受控主测为64K上限、32组×8轨迹、offpolicy4；对同步veRL的1.84倍同时包含跨步异步收益，对同offpolicy4的AReaL／QwenGyre为1.66／1.30倍。QwenGyre因未开源是统一底座重实现，且未包含其正交分支去重。更有解释力的是128K、64×8、双方offpolicy2的200步对照：46.4→35.4小时（1.31倍），SWE-ML72.92→73.08、SWE-Pro47.05→47.03；仅这些条件支持相近收敛，不能将64K1.84倍套到全长训练。 [§3–5；Fig.8–12；Table 2；§5.1](https://arxiv.org/html/2611.37166v1)

<a id="paper-2611-37624"></a>
### ProCAP：将Agent过程信用分成进展、执行与不能抵消的合规约束（补录）

**版本／原始提交时间：**2611.37624v1：2026-11-27T15:38:27Z。

将回合信用分解为多维过程信号，并用合规上限防止“完成得多”抵消范围／前提违规，随后在采样组内中心化并叠加结果优势。Qwen3.5-4B／9B各100步、16GPU、每步16任务×8轨迹；冻结Qwen3.8-27B判分，最多看前5回合、无未来，避免后见。

表2四个聚合槽位（AppWorld任务／情景完成、ClawGym、OOD PinchBench）等权，4B平均50.4对GRPO46.3、9B65.1对55.2。不是三个benchmark简单平均；4B在AppWorld normal TGC反低于GRPO。OOD PinchBench4B55.0对GRPO50.2，支持特定迁移。额外27B判分成本、单一判分器及自实现TRIAGE/G2PO仍限制成本和广泛因果结论。 [§3–5；Table 2/3；§5.1 judge setup](https://arxiv.org/html/2611.37624v1)

<a id="paper-2611-36826"></a>
### 特权OPD负结果：教师知道更多，不保证给学生采样token更兼容的信用（补录）

**版本／原始提交时间：**2611.36826v1：2026-11-27T02:56:44Z。

在同学生／检索／训练池／更新预算下，Qwen3-14B＋LoRA于HotpotQA三种子完整dev，答案only教师69.33±0.33 F1，证据＋答案教师67.28±0.29，下降2.05。教师更会挑正确完整响应，仍可能对其答案token分配相互不兼容信用；论文用可达性、答案投影和token信用三个环节解释这一断裂。

反例边界同样重要：QASC中证据＋答案在32／128输出上分别领先3.76／4.07 F1，不能写“更多证据普遍有害”。32→128 token同时大幅改善QASC，说明输出预算是负载条件。匹配SFT与OPD所评分的答案序列可缩小93.8–99.3%层级梯度coherence差距，是诊断指标，不是下游准确率恢复93.8%。 [§3–5；Table 1；Appendix A/rollout-length boundary](https://arxiv.org/html/2611.36826v1)

<a id="paper-2611-37263"></a>
### RoDeL：分别训练记忆写入教师和读取学生，收益须计入每文档适配成本（补录）

**版本／原始提交时间：**2611.37263v1：2026-11-27T11:06:17Z。

冻结Qwen3.5-4B，教师／学生各rank64适配器、每文档rank16记忆；用学生读完记忆后的答案质量给教师合成数据奖励，顺序或同时更新两角色。270训练文档、两域内八域外，在各域**分别选最佳checkpoint**时，Sim平均F1为44.2／47.8，对最强对应基线增9.6／3.5点；不应描述成单一checkpoint同时实现两个峰值。

主表先给每题自己的文档记忆，再另做共享检索库top1实验，不是原始主表已解决海量检索。每份记忆需蒸馏五epoch，合成题、rollout和写入适配器都耗计算；少270文档不能等价几乎零训练成本。各baseline是SEAL／PaST／PRAG-style的受控实现，论文明确与原系统不同。 [§3–4；Tables 1–2；§4.1/4.3；§7/8](https://arxiv.org/html/2611.37263v1)

<a id="paper-2611-36016"></a>
### AbstentionOPSD：一题十步可调拒答边界，也会损失可答题准确率（补录）

**版本／原始提交时间：**2611.36016v1：2026-11-26T12:39:34Z。

把未加提示学生与冻结、加拒答说明的同模型做在策略反向KL自蒸馏；一题缺前提的算术prompt、每步32rollout共10步，不用外部答案标签。Qwen3-4B在744题混合suite总体66.9→86.6，8B68.0→87.4，优于各一次epoch的混合全数据基线。

收益并不免费：4B可答准确率90.6→87.1、误拒答0→3.2%，8B误拒答2.6%；1.7B第十步73.1反低于推理时prompt75.5，早期峰值不能代替最终统一比较。“单例”仍采样320轨迹，并需选真正冲突样例。证据限Qwen3、缺前提和跨域题集；不能说一题能普遍校准所有事实幻觉或安全拒绝。 [§2–5；Tables 1–2；§3.1–3.2；limitations](https://arxiv.org/html/2611.36016v1)

<a id="paper-2611-37158"></a>
### PSPO：把pass@1的正确性与无标签锐化分开，当前方法证据以模拟为主（补录）

**版本／原始提交时间：**2611.37158v1：2026-11-27T09:53:26Z。

论文把单次错误拆成降温可去、多数投票可去、正确答案仍在少数及从未采到四层；数学上将pass@1拆为严格适当评分和忽略真值的集中度项，指出对共享表示的题类，后者可能压掉少数正确路径。PSPO在主阶段去掉该锐化项，后期再有标签加入，并用leave-one-out纠正组均值引入的偏差。

前半用小LLM真实GRPO做诊断，但**PSPO方法验证主要在三种共享参数模拟环境**，未给规模化LLM后训练优于GRPO的同算力证据。单次Qwen2.5-1.5B150步对照中温度1准确率升而pass@16不变支持局部诊断，不能据此概括所有RL都只会锐化；从未采到的正确解仍需外部搜索／蒸馏。 [§2–7；Tables 1–2；Theorem 1；§6 simulation evidence](https://arxiv.org/html/2611.37158v1)

<a id="paper-2611-37385"></a>
### MOPA：先把三种后训练信号映成概率证据，再融合方向与强度（补录）

**版本／原始提交时间：**2611.37385v1：2026-11-27T12:51:59Z。

把响应级verifier、token级师生差异和教师适配信号映成正优势概率，以联合贝叶斯后验生成surrogate优势，减轻尺度独占。Qwen3-4B数学／代码双教师教4B，表2教师归一化TotalAvg105.76，对γOPD104.38；**105.76不是准确率百分比**。数学和代码采样数不同，须看各列。

1.7B学生平均准确率指标相对γOPD仅+0.22归一化点；多信号优势并非普遍很大。消融中删师生差异崩得最明显，删另两项各不到3点，且加教师适配到verifier-only反而有害。最佳配比下更新方向始终同verifier，额外教师主要调强度；不宜只按“三票多数”解释。输出约比γOPD长30%，没有等token／等GPU预算普遍加速结论。 [§3–5；Tables 1–2；Fig.4–6；Appendix E/F](https://arxiv.org/html/2611.37385v1)

### verl统一融合线性交叉熵：明显省显存，后端决定是否加速

**固定来源：**[verl-project/verl #8888](https://github.com/verl-project/verl/pull/8888) · 合入 2026-11-30T04:53:29Z · `90b3f11fd7bf`。

将线性投影、在线softmax、目标logprob与Shannon熵融合，避免物化完整词元×词表logits；统一Triton、TileLang、Liger入口，Triton/TileLang支持多标签和词表张量并行（TP）。BF16输入、FP32输出、M=65536/V=129280/H=5120、10预热+20次计时下，B200 TP4/单标签TileLang总前后向116.05→75.55ms、峰值21.00→3.49GiB；950PR 128GiB、TP4/129标签472.04→343.90ms、25.06→4.89GiB。910B2C 64GiB TP1的eager内存不足，Triton可运行；但910 TP4、多个CUDA Triton组合更慢，B200 TP1单标签TileLang也慢。数字是融合头的前后向，不能当完整训练步或收敛收益。 建议大词表RL/蒸馏团队按熵梯度、多标签、TP及显存上限选后端；先比较完整步。

### verl修桶式MTP同步，并恢复Ascend专家权重原地址

**固定来源：**[verl-project/verl #8927](https://github.com/verl-project/verl/pull/8927) · 合入 2026-11-30T11:24:39Z · `cc4a859f58bb`。

桶式base同步可能先把target-only桶送到drafter而MTP权重尚未到达；现在在vLLM提供兼容guard时恢复完整性保护，含首次LoRA base同步。Ascend未量化MoE把已为推理转置的w13/w2暂呈checkpoint布局，最后一桶后只后处理一次，并将新布局写回原参数，保CUDA/NPU图捕获的地址。补丁说明与变更文件提供机制证据，没有新增可归因的整模型性能/收敛对照。 建议训推热更新用户核guard可用性、末桶完成及图地址稳定，量化模型不按此未量化路径推断。

### verl的ROCm集成升级验证了vLLM，SGLang训练仍有复测边界

**固定来源：**[verl-project/verl #8866](https://github.com/verl-project/verl/pull/8866) · 合入 2026-11-30T09:53:17Z · `e8737af4c65a`。

固定vLLM0.34.0源码以获得start_reload/finish_reload生命周期，统一gfx942/gfx950构建目标，固定SGLang97c6978及共享依赖，解决FP8_BLOCK训推同步的集成条件。完整镜像构建与vLLM FSDP/恢复/GRPO、Megatron TP8及FP8_BLOCK/TP2的一步任务通过；SGLang训练成功来自此前单独镜像，最终完整镜像仅验证Engine导入，不能称两套完整训练均复跑。SGLang固定SHA也没有被证明是单一根因修复。 建议ROCm训练栈按整套镜像版本采用，保留现有Triton导入警告与SGLang复测项。

### verl把早期监控归属交给RL-Insight，并可选导出vLLM请求跨度

**固定来源：**[verl-project/verl #8690](https://github.com/verl-project/verl/pull/8690) · 合入 2026-11-30T09:39:17Z · `a2f97dea9524`。

移除worker无名隐式init，由训练Tracking命名初始化；早期事件/抓取目标能否保留依赖RL-Insight配套SDK。可选enable_otel在副本启动时解析OTLP端点并配置原生vLLM请求跨度，无端点则警告跳过。当前头20个隔离CPU测试通过；四NPU三步训练与Tempo/指标回读属于较早verl/SDK修订，请求跨度早版还曾缺service/run归属。不能用旧服务回执证明最终所有标签均已实录验收。 建议先固定SDK≥0.4.0及包含#226的构建，再检查实际project/experiment/replica查询。

### TRL先把CPU参数分片搬到GPU，再做异步权重汇聚

**固定来源：**[huggingface/trl #8678](https://github.com/huggingface/trl/pull/8678) · 合入 2026-11-30T21:39:31Z · `9cbfed2c80da`。

AsyncGRPO和AsyncDistillation旧_streaming_iter直接对CPU-offloaded DTensor调用full_tensor，在cuda:nccl,cpu:gloo进程组中走CPU Gloo，逐参数汇聚后才上GPU。现在先把分片移到设备，汇聚走NCCL，流式名称/dtype不变。相同B300节点、一个TP1 vLLM+3个FSDP2训练rank、Qwen3-8B、6步/7次同步，除冷次后6次中位同步60.85→1.55秒，六步总时619.3→209.1秒；无offload在噪声内。它改善传输位置，没有证明模型质量变化。 建议异步训练启用参数offload的团队优先采用，并观察额外GPU暂存的峰值。

### TRL为Inkling2树打包接入路径卷积，拦截会丢图像mask的训练

**固定来源：**[huggingface/trl #8580](https://github.com/huggingface/trl/pull/8580) · 合入 2026-11-30T13:57:38Z · `4c412a775001`；[huggingface/trl #8547](https://github.com/huggingface/trl/pull/8547) · 合入 2026-11-30T13:54:15Z · `caae6c84c6a8`。

#8580让Inkling2/ Mini的hybrid与hybrid_sliding层沿每条rollout祖先路径计算短卷积，FlexAttention叠树/滑窗mask、相对bias及attention sink；要求Transformers≥5.24，已有树打包loss/gradient parity测试覆盖。#8547对Transformers<5.24且图像双向mask会被FlashAttention丢弃的Gemma3/4、PaliGemma、Molmo2等配置，在SFT/DPO/KTO/GRPO/RLOO/蒸馏及相应teacher初始化报错，避免静默按因果注意力训练。两项分别扩支持与收紧错误配置，不是默认提速。 建议树打包用户验路径梯度，VLM训练用户优先清除会丢mask的后端组合。

### Prime-RL原生Muon按分片布局安排正交化和通信

**固定来源：**[PrimeIntellect-ai/prime-rl #4430](https://github.com/PrimeIntellect-ai/prime-rl/pull/4430) · 合入 2026-11-30T18:00:55Z · `0f0698792d8f`。

替换dion依赖：完整矩阵维的专家栈本地批处理；行/列分片矩阵按桶用不填充all_to_all_single汇到owner，再正交化和散回，owner按Newton–Schulz计算量均衡，并流水重叠相邻桶。状态键/默认逐元素规则保持兼容，实Newton–Schulz仍有BF16差异。8×H200、SFT、16K序列，Qwen3-30B-A3B FSDP8/EP8优化器269→176ms、训练51.3K→53.3Ktoken/s；Qwen3-8B167→147ms但55.5K→56.1Ktoken/s。首次JIT/编译额外约15秒，不能用优化器比例当整步比例。 建议Muon重训练团队关注布局选择、通信缓冲及旧checkpoint续训；保留数值与冷启动代价。

### Prime-RL新增按派发版本约束KV陈旧度

**固定来源：**[PrimeIntellect-ai/prime-rl #4836](https://github.com/PrimeIntellect-ai/prime-rl/pull/4836) · 合入 2026-11-30T03:34:59Z · `de902112b7aa`。

原max_staleness只遮旧训练token，但新token仍可注意到早期版本生成的KV。可选strict_staleness（默认false）按rollout派发版本判断整trace：sink整条丢过期队列，dispatcher在换版本前取消过期live-policy组，取消组关闭且恢复时不重跑。2×RTX PRO6000、reverse-text十二步、max_staleness0，baseline1536条中211条仍用超龄KV；strict1536条均为0龄，代价是267在途episode取消、416排队trace丢弃。此为有界性与开销的烟测，未证明质量收益。 建议需要严格on-policy语义时考虑采用，同时统计浪费的生成量和有效样本率。

### Prime-RL将DeepSeek-V4超连接保FP32，性能与KL改善尚待验证

**固定来源：**[PrimeIntellect-ai/prime-rl #4837](https://github.com/PrimeIntellect-ai/prime-rl/pull/4837) · 合入 2026-11-30T23:37:26Z · `cf78a0eacc97`。

训练FSDP曾把mHC的fn/base/scale和最终hyper-head按BF16运行，vLLM与权重传输却保FP32。现在fp32_modules声明这两类独立FSDP单元，通过显式.forward避编译层内hook；checkpoint键不变。源码支持消除这处dtype差异，PR里的KL下降实例来自GLM-5-next，不能挪给本DSv4补丁；DSv4离线训推logprob对照、GPU分布式parity仍待完成，attention sinks/position_bias/RMSNorm也不在本补丁内。 建议先深入核精度岛及saved-rollout对照，再用于正式RL，不将动机当验收。

### VeOmni合并DSA编译桶与MoE EP元数据传输优化

**固定来源：**[ByteDance-Seed/VeOmni #1507](https://github.com/ByteDance-Seed/VeOmni/pull/1507) · 合入 2026-11-30T07:55:58Z · `3489a78b92c8`。

DSA按KV长度/top-k分桶减少训练中JIT，固定topk129不膨胀，packed offset多留一tile防越界；custom_op和选择性重算保存紧凑稀疏输出，拒存稠密分数。MoE EP把两个计数拼成一次CPU搬运、缓存cumsum列表；可选distinct-experts路径融合加权combine、在不需BF16 wgrad时提前释放私有激活。8×H20、EP8、64专家/H5120/I1536/topk6、4096token/rank，默认总前后向95.75→63.53ms，8192token仅118.38→108.89ms；激进路径并非处处更快。这些为算子/EP模块对照，不等于全模型训练步。 建议长窗DSA与EP训练深入读桶边界、distinct假设及free_input单消费者条件后复验。

### VeOmni支持Muon动量CPU驻留，但本地证据主要在CPU

**固定来源：**[ByteDance-Seed/VeOmni #1510](https://github.com/ByteDance-Seed/VeOmni/pull/1510) · 合入 2026-11-30T07:19:46Z · `7ef8425ec6fd`。

state_offload:cpu让DistributedMuon单动量留主机、逐参数流过GPU，AdamW sibling由SwapAdamW分批换入，支持pin_memory和可选overlap hook，加载清旧compensation键。DCP（分布式checkpoint）为从未step的可训练参数初始化主机状态，跨offload配置恢复有回归覆盖。226通过/5跳过来自CPU主机，GPU专属路径自跳过；不能据此断言DeepSeek-V4.1 256K CP16配置已正式完成或测到吞吐。 建议显存受限Muon训练考虑采用，先验实际设备DTensor、pin memory、完整存取和传输重叠。

### AutoModel支持每层不同专家数/宽度，完整恢复仍有边界

**固定来源：**[NVIDIA-NeMo/Automodel #4949](https://github.com/NVIDIA-NeMo/Automodel/pull/4949) · 合入 2026-11-30T08:53:46Z · `246b72f12479`。

从block_configs解析每层MoE配置，构建、EP整除检查、router保存策略与HF↔native转换均按层读取专家数、top-k与宽度，逐权重记录加载专家ID；ParamWrapper专家LoRA显式拒绝异构形状。32×B200、Nemotron3.5 Bolt74B、262144窗、CP8/EP8、HybridEP的20步完整微调需伴随buffer补丁，约102.5Ktoken/s只证明组合可运行；当前回执无checkpoint，旧原型有100步导出/回载但不证明最终版继续训练恢复。图像路径、EP16与专家LoRA未验收。 建议异构MoE微调团队读逐层转换和伴随HybridEP依赖，不把联合烟测当独立性能收益。

### Molt按循环层访问次数回放路由

**固定来源：**[NVIDIA-NeMo/labs-molt #291](https://github.com/NVIDIA-NeMo/labs-molt/pull/291) · 合入 2026-12-01T00:27:45Z · `54828a7d5060`。

Inkling2 Mini的24物理层会返回48次layer-visit路由，旧trainer只按层取一行，第二遍core误用第一遍，后层也偏位。现在从loop_config生成每层visit行，循环层目标为(visits,tokens,topk)，配套AutoModel RouterReplay在前向和重算选择当前visit。15单测含三visit案例；50步联合实验replay/no-replay的prompt数不同，KL较低不能归因成训练质量提升；新AutoModel路径另有10步KL回执。 建议循环MoE的RL团队优先核rollout路由行与activation checkpoint重算的visit一致性。

### NeMo RL逐个检查Gym分片副本，默认故障动作仍只告警

**固定来源：**[NVIDIA-NeMo/RL #5250](https://github.com/NVIDIA-NeMo/RL/pull/5250) · 合入 2026-11-30T08:23:14Z · `f35d1c2c6748`。

旧watchdog只查有health_check的handle，但NemoGymShardSet容器本身没有该方法，导致其所有actor都被跳过，直到默认600秒stall。新增check_health并发询问每个actor，各自限制为一个tick，返回带shard/replica的失败原因；坏handle也报告。gym_subprocess_check仍默认开启，stall_action默认warn继续跑，显式abort才终止。补丁和定向超时/多actor测试支持机制，没有完整集群故障恢复或训练速度结论。 建议长时agent RL核默认告警是否符合运营需要，并验死进程、无响应和多副本分支。

### 训练数据worker可显式spawn，绕开部分fork后跨节点挂起

**固定来源：**[NVIDIA-NeMo/Megatron-Bridge #6620](https://github.com/NVIDIA-NeMo/Megatron-Bridge/pull/6620) · 合入 2026-11-30T03:18:05Z · `73a2edf35048`；[vllm-project/vllm #70792](https://github.com/vllm-project/vllm/pull/70792) · 合入 2026-11-30T16:59:34Z · `c196c3fbdf5f`。

Bridge新增DataLoader multiprocessing_context并把DirectSFT闭包collate改成可pickle的模块函数partial；num_workers0不传该选项。2×8 A800、旧5.4内核/IB/RoCE实录中fork常驻子进程导致第二次跨节点all-to-all挂，spawn完成；关闭继承GPU描述符不足以修复，主因解释仍为证据支持的推断。vLLM另补bad-fork检查：PyTorch会让fork子进程is_initialized为false，因此必须查询_is_in_bad_fork才能强制spawn。两项不构成所有进程/驱动问题的通用修复。 建议多进程训练/服务遇相同触发条件采用，保留数据集、processor与collate可序列化要求。

<a id="topic-4"></a>
## 推理与部署

### RightNow Duplex v0：在Step-Audio上补全双工运行层，一秒首音只是过渡语

**机构／日期／版本：RightNowAI；11月30日；`f59071192f2d`；代码／两小模型Apache-2.0，上游Step-Audio R1.1未改、未打包。建议实时语音服务团队深入阅读，考虑组件复现。** 安静240ms后由语音底座回答单词yes/no判断话尾，回复先静默启动，用户继续说则撤回；可选小控制器只识别附和与打断，不用于开口，因为它在580次句中停顿中误开口258次。推理完成才给正式语音，期间先播lead-in。公开38.7M流式编码器、89M控制器、服务与训练配方；76.4小时合成训练音频本身不随包交付。[固定卡](https://huggingface.co/RightNowAI/duplex-v0/blob/f59071192f2deb8c18b2e696ff62d505359b8b14/README.md)

100道Big Bench Audio、实时合成来电、每底座副本四并发、自有解析器下，首音中位1.0秒／p90 1.3秒，**答案本身9.2秒**；文本96/100，经Whisper转录可听回答86/100，后者又受转录错误影响。1.2秒lead-in门限依据同一测试集停顿调出；无真实用户外部话轮评测。低时延稳定部署仅推荐一卡一通，四流会卡顿，不能把四并发计分直接当可上线容量。未训练的边听边推理尝试反而降准确率并关闭，是值得保留的负结果。[固定RESULTS与失败回执](https://huggingface.co/RightNowAI/duplex-v0/blob/f59071192f2deb8c18b2e696ff62d505359b8b14/RESULTS.md)

### Claude API生命周期变更：Sonnet 4.5已退休，Opus 4.8快速模式请求也会失败

**机构／日期／版本：Anthropic；11月30日release notes快照。建议相关服务维护者立即检查实际model／speed与fallback。** `claude-sonnet-4-5-20250929`及别名`claude-sonnet-4-5`在Claude API请求现返回错误，官方推荐Sonnet5.5。Opus4.8模型本身仍可用，但`speed:"fast"`被移除：继续4.8需去掉speed，继续fast需迁5.5；Managed Agents还需更新agent版本与实际运行版本，fallback条目亦需同步。其他平台时间需查各自弃用表，不能把Claude API状态外推Bedrock等平台。属于可用性变更，不是模型质量或性能增益。[官方release notes](https://platform.claude.com/docs/en/release-notes/overview)

<a id="paper-2611-36044"></a>
### MXFP8因果修正：屏蔽未来token仍可能被共享量化scale泄漏（补录）

**版本／原始提交时间：**2611.36044v1：2026-11-26T13:04:03Z。

因果mask只隔离attention权重；若V量化scale跨可见／未来token共享，未来值仍会改变过去V的舍入。论文在混合边界块使用token局部scale并折入attention权重，保留两次原生MXFP8前向矩阵乘，反向采用去量化输入的BF16 surrogate。

16×B200、Qwen3-4B、约5B C4 token、其余线性层BF16，32K完整训练吞吐16805→17624 token/s/GPU（+4.9%）、峰124.9→118.4GiB；4K却慢2.1%、峰高1.2%。单B200／vLLM0.31、单请求、重复句prompt、128输出，4B decode比固定scale1.0的FP8/FP8快3.8–9.9%，14B多数落在约3%波动内。固定形状后缀干预才是因果证据；全序列／前缀top1差异还包括形状数值差，不应等同全部是泄漏。5B训练也未消除stock实现的过量差异。 [§3–7；Tables 3–5；Supplement A/D](https://arxiv.org/html/2611.36044v1)

<a id="paper-2611-36893"></a>
### WEAVE：沿线性注意力原生更新压缩历史状态，收益来自内存压力下少重算（补录）

**版本／原始提交时间：**2611.36893v1：2026-11-27T04:47:46Z。

混合线性注意力单个状态大小固定，但Agent多轮／分支前缀复用会积累大量历史checkpoint。WEAVE保存共享anchor及低秩残差，沿原生递推直接构造压缩表示，周期压实限制恢复依赖；发布时误差认证、定点修补和精确fallback保留边界。

两RTX PRO6000、TP2、BF16，Qwen3.5-35B-A3B／Kimi-Linear-48B物理可恢复状态（含anchor、卷积及修补）压缩4.26／4.12倍。192个计量请求、48个SWE会话、固定每卡46.27GiB缓存预算、并发48，Qwen首token延迟（TTFT）21.248→3.051秒、满足SLO的token goodput3638→11432；这是缓存拥挤回放收益，不能当无内存压力单请求核提速。六任务表现接近而非等同dense；完整codec增加约0.7–1.6%作业完成时间、2.6–3.4%TTFT，单报3.35%后台干扰不是总编码成本。 [§3–4；Tables 1/2/4；Appendix A.1–A.4](https://arxiv.org/html/2611.36893v1)

<a id="paper-2611-37751"></a>
### RTAQ：为结束思考相关专家保精度，避免近2-bit模型停不下来（补录）

**版本／原始提交时间：**2611.37751v1：2026-11-27T16:55:49Z。

作者发现约2%路由专家集中在结束思考位置，常规平均敏感度会忽略它们。RTAQ先建激活加权标量码本，把结束专家固定到更高精度，其余按成本／预算分配，再做保码本格点的误差补偿和输出重标定。固定[RTAQ@61dbd6b4](https://github.com/kaist-flexml-lab/RTAQ/tree/61dbd6b43b9dcb75acc25a8c931f19a862c2ed0d)的`src/stage2_pins.py::main`按结束／推理位置路由率筛专家，`stage2_allocate.py::cmd_allocate`落实pin与knapsack。

三MoE模型／五任务中比最强量化基线平均高1.38–2.74点；两个Qwen保留97.7% BF16平均成绩，非每题无损。**2.0-bit是未pin专家预算**，pin后例为2.02-bit；单RTX PRO6000的35B模型batch48吞吐3182 token/s（2.09倍BF16）、路由专家64.4→10.3GB，不是全模型6.3倍缩小，也非单请求两倍。 [§2–5；Tables 1–2；Appendix F/H；固定pins/allocate源码](https://arxiv.org/html/2611.37751v1)

<a id="paper-2611-37439"></a>
### PaPaSpec：草稿与校验并行可降时延，但主表多用一张H100（补录）

**版本／原始提交时间：**2611.37439v1：2026-11-27T13:28:11Z。

通过prefix＋深度因果的target latent条件，让草稿层只读已完成的target层；空闲时间循环中间草稿层改善接受长度。七基准主表相对AR平均3.44–5.98倍，但**PaPaSpec用2×H100、DFlash／D-PACE用1×H100**，不能解释成相同GPU预算收益。主表最长2048、block16，vLLM单并发对D-PACE收益5–10%。

多并发改成无anchor草稿及Markov修正头，Gemma4、1K／2K输入的c≤16收益1.7–11.1%，c32却-1.5%／-2.3%，计算瓶颈令草稿无法继续完全隐藏。CPU AMX W8A8草稿、同一GPU仅末草稿层和词表头，与D-PACE相比只快3.1%。应按可用第二加速器、并发和草稿训练成本选择。 [§3–4；Tables 1–4；§4.1/4.3；Appendix A](https://arxiv.org/html/2611.37439v1)

<a id="paper-2611-37561"></a>
### DMTP：原生MTP保首token，再由DFlash并行延长草稿块（补录）

**版本／原始提交时间：**2611.37561v1：2026-11-27T14:53:23Z。

并行块若首token拒绝，后续都浪费；DMTP先由原生多token预测（MTP）提出T1，将隐藏状态残差注入DFlash，再并行生成余下块。K=7的同target／骨干／训练数据和预算比较中，35B九负载接受长度比DFlash高10.68–28.25%；27B重生成OPB长上下文对DFlash2最高35.64%。

**采样协议不同必须分开：**35B长程、原OPB短程和四GPU服务使用target-only采样；重生成OPB／checkpoint适配／联合微调才用精确rejection sampling。接受长度含校正／bonus token，不能拿不同定义τ直接横比。四GPU／TP4的SGLang服务在B32、64相同请求下比DFlash快17.10–23.75%，正文未给GPU型号；不把target-only吞吐当已证精确分布保持收益。本轮未独立复测。 [§3/6；Table 1；§6.1–6.4](https://arxiv.org/html/2611.37561v1)

<a id="paper-2611-37708"></a>
### ServeCast：同GPU可复用少量时序系数，但模型边界是单GPU短上下文（补录）

**版本／原始提交时间：**2611.37708v1：2026-11-27T16:29:38Z。

用闭环客户端排队、KV容量／驱逐重算和解析迭代时间建模，将结构配置与三个GPU校准系数分开，支持同GPU不同模型迁移。vLLM0.25.1＋FA2、BF16、六个1.3–8B dense模型×A100/H100/3090Ti×三trace×六负载，共324配置，目标校准TTFT平均绝对百分比误差11.9%，Vidur25.0%。

跨模型无需target时序profile，不等于零GPU校准；仍需source微基准。上下文4096、token预算2048、单GPU、指数思考间隔1秒的闭环负载，不能直接迁移到多机MoE、128K Agent或预填充／解码分离（PD）。13.1对25.9秒是预测工具运行时间，非服务模型推理速度翻倍。 [§3–4；Table 1；RQ1–RQ3；Appendix E](https://arxiv.org/html/2611.37708v1)

<a id="paper-2611-37527"></a>
### SnowballCost：极长输出的服务成本会超线性，但实验是强制长度压力测试（补录）

**版本／原始提交时间：**2611.37527v1：2026-11-27T14:29:12Z。

随着输出增长，每步读更大的KV，累计请求成本含二次项。作者对Qwen2.5-7B-1M在四A800、vLLM/SGLang，1M输出分别为基于131K点线性外推的1.80／1.67倍；两点校准的成本模型可把vLLM1M误差压至4.3%，短程随机森林无法外推。

长输出通过ignore_eos／屏蔽结束思考且min=max强制128K–1M生成，不能写成真实用户自然分布。混合服务全部在vLLM，孤立SGLang对照不能证明其混合负载更优；模型和硬件改变二次项何时显著。意义在计费／SLO应计入驻留和KV增长，而非给所有长输出一个通用放大倍数。 [§3–5；Fig.3；Tables 1–3；§5.1 length control](https://arxiv.org/html/2611.37527v1)

### vLLM在worker等RPC时轮询KV完成，默认间隔尚未单独测速

**固定来源：**[vllm-project/vllm #69701](https://github.com/vllm-project/vllm/pull/69701) · 合入 2026-11-30T23:16:50Z · `9fe4317d5d33`。

异步调度旧完成通知跟随下一步forward，已到KV还会多等；新supports_transfer_polling让worker在等RPC时复用get_transfer_results，兼容connector opt-in，MultiConnector需所有子支持；不另建engine通道。GB200单节点2×TP1 prefill+TP2 decode、NIXL pull、depth2、Qwen3-32B随机2048/384、4轮新服务，0.2ms轮询在4/8req/s令TTFT约146.2→131.2/172.5→157.8ms，ITL不变。合入值0.4ms未独立测，实验也早于后续修订；send释放提前仅推测未测。 建议P/D（预填充/解码分离）团队优先读完成通知，按最终间隔与connector组合复验。

### vLLM让gpt-oss MXFP4的BF16投影采用可中断CUDA图

**固定来源：**[vllm-project/vllm #68467](https://github.com/vllm-project/vllm/pull/68467) · 合入 2026-11-30T22:33:14Z · `56a7bf43c4ad`。

gpt_oss_mxfp4仅量化专家，attention/router仍是BF16 batch-invariant（批次不变）matmul；旧“所有量化模型排除”导致图捕获固化按运行时M选tile。现在BI模式仅对线性层未另量化的gpt_oss_mxfp4放开自动breakable图，普通mxfp4不放。gpt-oss-20B、H100/H200、禁prefix、新服务三轮、512/64 c1吞吐+34.8%/+35.2%，512/256 c32+10.0%/+7.4%，1024/4 c32 prefill在噪声内；不适用于所有MXFP4模型。 建议BI的gpt-oss服务考虑采用，按attention/router实际量化方法判断资格。

### vLLM用精确有序索引替代CPU卸载LRU的全堆重建

**固定来源：**[vllm-project/vllm #69540](https://github.com/vllm-project/vllm/pull/69540) · 合入 2026-11-30T12:24:39Z · `b36557254847`。

lazy heap在百万host chunk上周期性heapify阻塞调度线程；分段有序索引保无retention lease优先、各类内部LRU次序，差分回放验证与旧策略等价。200万chunk/7000请求CPU回放，on_request_finished最大3.008→0.289秒、总策略86.5→55.5秒，但complete_store和prepare_load总成本上升。原MI355X整机中堆重建和GPU空洞减少，吞吐仍在负载波动内，不能宣称10.4倍服务加速。 建议大host-tier服务关注调度尾停顿及新索引维护开销，而非仅平均token/s。

### vLLM补KDA内部前缀检查点及QSA原地draft元数据

**固定来源：**[vllm-project/vllm #70664](https://github.com/vllm-project/vllm/pull/70664) · 合入 2026-11-30T08:12:58Z · `5c71eb4fe359`；[vllm-project/vllm #58449](https://github.com/vllm-project/vllm/pull/58449) · 合入 2026-11-30T05:46:46Z · `94e09ea83c2b`。

KDA可选FlashInfer prefill后端按32token边界导出稀疏conv/recurrent checkpoint，仅为实际边界给slot，scratch上限受max_num_seqs约束，并在启动预编译checkpoint/无checkpoint两类CuTe核；B300真实GLM-5.3-Flash及Kimi短fixture验证suffix复算logprob，不能泛化所有长任务。QSA builder另复用同kernel原地更新持久metadata，支持plain/compressed/circular三布局；2×GB10、Qwen3.8-Flash-Next NVFP4/TP2/MTP4、c2–12约2.1–2.8%步率改善，高并发c32/64输出吞吐约−1.3%/−1.1%。 建议混合模型前缀/投机服务按后端与并发复验，别把元数据微优化当普遍提速。

### vLLM修Kimi AttnRes共享内存读写竞争

**固定来源：**[vllm-project/vllm #70553](https://github.com/vllm-project/vllm/pull/70553) · 合入 2026-11-30T06:42:14Z · `a1d645a6eeeb`。

consumer warp每chunk通过ws_stats交换部分和，原barrier只保证先写后读，没防快warp在慢warp读完前覆写；现每次复用写前同barrier rendezvous。三chunk且delta/output norm在旧核重复相同输入会不同，B300 standalone/sanitizer定位ws_stats危害，修后对应危害归零；其他bulk-copy hazard因工具不理解mbarrier仍在，不能称全部racecheck零错误。吞吐变化在噪声内；完整GSM8K两部署差异也不能证明质量提升。 建议相关Kimi-K3原生路径优先采用正确性补丁，不等同模型算术变化。

### vLLM修低精度内核的LSE与地址边界

**固定来源：**[vllm-project/vllm #70435](https://github.com/vllm-project/vllm/pull/70435) · 合入 2026-11-30T15:54:10Z · `74fe4c1b3d44`；[vllm-project/vllm #61336](https://github.com/vllm-project/vllm/pull/61336) · 合入 2026-11-30T18:45:48Z · `c1884d3d7f5b`；[vllm-project/vllm #66200](https://github.com/vllm-project/vllm/pull/66200) · 合入 2026-11-30T09:42:50Z · `9f20ef655b9c`。

TRITON_MLA decode LSE从query dtype改FP32，避免DCP combine的exp权重放大BF16舍入，H200十二case最大相对误差约2.5%降至0.11–0.30%。MXFP4专家量化仅专家数可被4/16整除才走向量offset读取，其余安全路径防越界，GB200毒化尾部测试旧4失败/修4通过。block-FP8 GEMM对超过2³¹元素的A/B/C独立将行offset升int64。三项是精度/内存正确性，各自测试不替代整个量化模型质量验收。 建议DCP、非整除专家数或超大prefill团队按对应条件优先采用。

### vLLM修DCP/PCP验证与Mistral EAGLE配置污染

**固定来源：**[vllm-project/vllm #70610](https://github.com/vllm-project/vllm/pull/70610) · 合入 2026-11-30T13:22:23Z · `631b64c5e3a0`；[vllm-project/vllm #67515](https://github.com/vllm-project/vllm/pull/67515) · 合入 2026-11-30T18:16:43Z · `f8cb60fa994d`。

DCP（解码上下文并行）先跨PCP（预填充上下文并行）rank，只有DCP>PCP才需按DCP/PCP检TP与GQA头整除；新验证避免拒合法布局，同时保非法组合拒绝，十二CPU配置回归通过。Mistral EAGLE构造则新建draft VllmConfig并分别解量化配置，不能覆盖runner target配置影响后续多模态显存profiling；六CPU回归验证身份、layer offset和current config恢复，早期H200运行不等于最终完整serving CI。 建议P/D混合并行和多模态草稿用户分别核配置边界。

### vLLM Inkling2可选批次分片采样，draft Markov循环仍复制

**固定来源：**[vllm-project/vllm #70342](https://github.com/vllm-project/vllm/pull/70342) · 合入 2026-11-30T19:08:35Z · `b85d60658175`。

模型新增compute_logits_local，使target/rejection与draft-logits缓存用all-to-all按请求owner分词表行，替代all-gather完整logits；DSpark Markov draft loop未提供local接口仍复制。TP4的H200/B200单节点配方加入opt-in，多节点TP8不改。B200同机三次交错、SPEED-Bench throughput_1k/1024输出、c16输出2727→2852token/s，c64/128虽中位更好但单轮离群按作者规则为平手；不能外推GB200或把小GSM8K差异当能力变化。 建议较小TP的高词表服务按实际采样通信占比复验，保flag可回退。

### SGLang逐verify行给自定义处理器正确历史，并统一NaN阶段

**固定来源：**[sgl-project/sglang #51820](https://github.com/sgl-project/sglang/pull/51820) · 合入 2026-11-30T21:43:49Z · `46164314e5d6`；[sgl-project/sglang #52428](https://github.com/sgl-project/sglang/pull/52428) · 合入 2026-11-30T23:49:41Z · `64f2f82a2c42`。

HostVerifyTree为树/链每行构造已承诺输出后面的draft前缀，thinking budget、OCR ngram等按__row_prefix__读历史；overlap先处理上轮结果。没声明supports_row_prefix的外部处理器只跑首行并只承诺一token，正确但仍付完整draft/verify开销。另所有decode/verify在stage前探NaN、末尾可选sanitize，DFlash/DSpark不再漏检；sanitize禁绕stage快路，UNO拒此模式。默认环境差分49请求/路径token与logprob相同；注NaN是错误路径测试，不是泛化质量指标。 建议自定义采样/思考预算服务优先核处理器新契约及投机效率退化。

### SGLang Hy4-Flash接入DFly，并融合IndexPool verify更新

**固定来源：**[sgl-project/sglang #51938](https://github.com/sgl-project/sglang/pull/51938) · 合入 2026-11-30T21:10:49Z · `1bb431161466`；[sgl-project/sglang #52692](https://github.com/sgl-project/sglang/pull/52692) · 合入 2026-11-30T23:28:22Z · `110bc20ebc60`。

DFly draft读target层KV与上次接受token保存的IndexPool top-k，draft/verify共享forward，默认block大小取checkpoint否则6；CUDA路径拒DP attention/PP/CP/PD/LoRA和受约束解码。新Triton更新把key RMSNorm、原key写入和完成的group池化合一次，覆盖错位起点及padding，缓存逐位同旧路。4×B300、Hy4-flash-FP8/TP4、随机8192/1024、c1五prompt、模拟接受长度4，单层82→23微秒、TPOT2.44→2.27ms；模拟接受不能当真实业务收益，AIME小样本也不说明变好。 建议Hy4投机团队深入读真实接受分布与IndexPool承诺边界，再测生产请求。

### SGLang用GDN中间元组回放替代逐token全状态快照

**固定来源：**[sgl-project/sglang #42388](https://github.com/sgl-project/sglang/pull/42388) · 合入 2026-11-30T03:08:05Z · `bc557abe8d1d`；[sgl-project/sglang #52927](https://github.com/sgl-project/sglang/pull/52927) · 合入 2026-11-30T08:40:01Z · `0b5bbdd3967b`。

GDN线性链verify保(u,k,g)而非每draft的HV×V×K矩阵，从旧状态按同舍入mul/FMA重建接受状态；V=K=128时SSM中间量约小63.8倍。必须先回放prefix-track再原地推进accepted状态，否则第二轮前缀错误。自动资格限CUDA/ROCm、Triton verify、topk1、无KDA/ReplaySSM/unified memory且静态ragged模式；FlashInfer verify仍留快照。另chain verify换大buffer时将旧buffer退休保活，避免已捕获图悬指针，代价是保留内存。省状态可转KV或请求slot，不能将63.8倍当整机容量倍数。 建议混合GDN长窗投机深入读内存计价、两次回放顺序与第二轮prefix parity。

### SGLang把常量采样bias持久化，进一步合核和复用行

**固定来源：**[sgl-project/sglang #53695](https://github.com/sgl-project/sglang/pull/53695) · 合入 2026-11-30T05:29:22Z · `a514435a8628`；[sgl-project/sglang #54024](https://github.com/sgl-project/sglang/pull/54024) · 合入 2026-11-30T19:22:30Z · `042775c7133e`；[sgl-project/sglang #54025](https://github.com/sgl-project/sglang/pull/54025) · 合入 2026-11-30T19:23:14Z · `886b79f1b960`。

每请求logit_bias在准入写设备稀疏store，按slot存offset/count，动态压紧而不每步清稠密bs×vocab；verify ABI改为apply协议且版本3→4。DecodeRows只在请求身份/次序/slot完全相同时复用静态SamplingRows，penalty每launch新建、grammar/custom mask仍逐次。再用Triton将bias gather/apply各合一次。B300/Llama3.1-8B/overlap、每请求3项bias，17核变2核；端到端每token只消约0.016–0.019ms额外bias成本，不能把host31→3微秒或核倍数当整机倍数；DFlash本底非确定性保留。 建议CPU提交受限服务关注这一组组合版本和插件ABI，GPU长步收益可能很小。

### SGLang HiCache修部分命中错页，并收紧共享内存默认池

**固定来源：**[sgl-project/sglang #51431](https://github.com/sgl-project/sglang/pull/51431) · 合入 2026-11-30T22:55:56Z · `ba6ae48a5fbd`；[sgl-project/sglang #51958](https://github.com/sgl-project/sglang/pull/51958) · 合入 2026-11-30T05:28:20Z · `9998c0155238`；[sgl-project/sglang #33891](https://github.com/sgl-project/sglang/pull/33891) · 合入 2026-11-30T22:50:11Z · `e7ff0d588adf`。

HF3FS batch_get_v1现按命中batch_indices同时过滤目标tensor，防部分命中长度错或静默写错页；七CPU负对照覆盖真实契约，未部署3FS。GB10等integrated GPU与host共内存，启外部storage且未显式选mode时默认buffer_only/4GB，显式cache或size保持；Qwen3-0.6B file示例主机池4.00对52.66GB，GH200/GB200不按此检测改变。DSA indexer layer_first reload按stride门槛用JIT，MI355X上已达主机链路上限约54.5GB/s，无收益；B200收益来自review数字，作者未跑CUDA。 建议先采用错页修复；共享内存与JIT配置按硬件/外部storage分别复验，勿合并成普遍加速。

### SGLang给Kimi大图缩放按源临时量分块

**固定来源：**[sgl-project/sglang #52779](https://github.com/sgl-project/sglang/pull/52779) · 合入 2026-11-30T15:16:52Z · `234a58626513`。

源面积≥目标4倍时按2GiB源临时存储估计拆batch，uint8多图块直接stack成FP32插值输入，保原顺序/舍入；单图仍可超估计，非进程全局限额。H200/PyTorch2.14.1、4×8192² RGB→448²峰值allocated5196→2892MiB，16×8192²20784→10128MiB；3GiB allocator预算下旧16×4096²四次OOM、新四次完成且输出一致。整HTTP只用tiny dummy权重，不能称完整Kimi服务提速或解决驱动hang。 建议高分辨率多图服务采用并在真实模型与并发下核整进程峰值。

### SGLang prefill_complete可接decode DCP，尚缺实际GPU对照

**固定来源：**[sgl-project/sglang #53880](https://github.com/sgl-project/sglang/pull/53880) · 合入 2026-12-01T00:22:08Z · `ca93bd9c43f3`。

旧deferred bootstrap每room只记一个decode endpoint，DCP多个attention-TP rank从同prefill拉请求时只有一个成功；现在按fan_in保多个endpoint并广播ready/failure，消息缺字段仍按1。去decode侧TP1/DCP禁令，保prefill attention CP不支持，拒MLA prefill attention TP宽于decode以避dummy rank重算排序问题。九个bootstrap单测本地通过；新integration未本地跑、没有decode-DCP GPU运行，状态是已合代码但设备资格仍待验。 建议P/D调度用户先深入读fan-in与失败广播，勿直接视为目标拓扑已实测。

### SGLang Hy-Nomas两rank合并QKV交换，不能据此推荐两卡

**固定来源：**[sgl-project/sglang #53976](https://github.com/sgl-project/sglang/pull/53976) · 合入 2026-12-01T00:33:29Z · `37030ae9d026`。

仅推理Ulysses2/TP1将Q/K归一化及RoPE后视频QKV打包为既有collective，保text复制切片和输出/segment cache布局，autograd仍走可微独立交换。两张RTX PRO6000 Blackwell经PCIe SYS、NCCL shared memory、resident BF16、49帧640×352/八Euler步、含H264下载，成对完整HTTP约3879.9→3650.2ms（约6%）；MP4对同两rank基线逐位同，但峰值板卡约+700MiB。单卡最终3280.1ms更快，单/双rank输出也不同，不能用此补丁宣称多卡扩展性。 建议已有两rank该拓扑用户考虑采用，卡数选择另按同输出质量契约测。

### SGLang Hy-Nomas多事件历史可重放可中断CUDA图

**固定来源：**[sgl-project/sglang #53939](https://github.com/sgl-project/sglang/pull/53939) · 合入 2026-11-30T13:47:51Z · `21ef22b439ad`。

原多事件在第一事件前预留cache便被迫eager；图attention break现按层索引读当前cache/有效长/mask，RoPE随输入刷新，事件间KV校验/commit仍eager。仅单卡resident BF16、lossless、camera-free offline FlexAttention，camera历史/实时/分片/量化等保fallback。单RTX PRO6000、40+9帧640×352、每段8步、单并发、每mode32次含编码/下载，HTTP均值3308.75→2612.13ms，MP4与eager逐位同；相同图flags对照也支持收益，不能扩成多卡或所有视频模式。 建议固定几何多事件视频服务关注warmup、shape miss和历史commit的边界。

### SGLang MAGI-2 MoE专用路由和grouped GEMM只走lossless层级

**固定来源：**[sgl-project/sglang #53949](https://github.com/sgl-project/sglang/pull/53949) · 合入 2026-11-30T21:04:19Z · `435ab537cde0`。

针对12头×256专家/top6布局，融合FP32 gate的BF16三项tensor-core计算、sigmoid topk与histogram，将token散到专家128行块，再persistent up/down及FP32combine，避通用1023专家限制与分head调用。仅BF16支持形状、SM90/SM100、请求允许lossless；exact和其他卡保原。4×H200、896×512、100步/Ulysses4/无refiner、每臂暖1测3，HTTP348秒→309–312秒、峰值约77GB/GPU不变；求和序不同非逐位一致，SM100无本地整机验收。 建议该视频模型用户按exact/lossless服务承诺选择，勿将一层2倍当整机2倍。

### FlashAttention2以更小M tile处理单split的GQA decode

**固定来源：**[Dao-AILab/flash-attention #3211](https://github.com/Dao-AILab/flash-attention/pull/3211) · 合入 2026-11-30T20:25:57Z · `373c36b34670`。

单query打包GQA头后每KV head行数很少，旧一split仍跑M128标准核；现head_dim≤128且每KV≤64 query heads时用M64 split-KV核，但不改变split数量。显式num_splits、paged及原多split保路径。A100/H100/B200、BF16 qlen1、4种头布局、batch1–256/KV128–16384、L2清空、50次与ABAB进程，changed shapes的d64/128核中位约快13–31%；d96少数A100/H100形状反慢5–7%。输出/LSE在测网格逐位同，未给整模型收益。 建议单token GQA/MQA decode内核团队按tile资格复验，别将标题4–49%当全服务范围。

### FlashInfer批次不变attention接CUDA图和服务调用形状

**固定来源：**[flashinfer-ai/flashinfer #9747](https://github.com/flashinfer-ai/flashinfer/pull/9747) · 合入 2026-11-30T20:54:20Z · `631fb57229e0`。

BI paged decode/prefill接受use_cuda_graph，首plan固定kernel/grid/容量，后续plan原地更新表、图读取计数；ragged prefill仍拒图。头数/维度/page/window/scale冻结，KV长度和页表可变，prefill保slot并限制总行；只接受不改结果的neutral scale/metadata，否则报错。B300/GB300、32:8头/page16，含replan的decode loop相对BI eager快1.4–11.5倍，但图kernel本身多为略慢，且比常规fa2图仅0.73–0.95倍（32K、大batch），短1K更差；不存在对常规FA2普遍倍数优势。 建议需要BI的引擎接入者深入读可变/冻结字段，按含planner的完整loop比较。

### FlashInfer为Nemotron3.5 Super的NVFP4 KV增加Cake专路

**固定来源：**[flashinfer-ai/flashinfer #9854](https://github.com/flashinfer-ai/flashinfer/pull/9854) · 合入 2026-11-30T22:36:15Z · `f61dce827b9e`。

仅backend=cake、SM100、FP8 query/output、NVFP4 KV+E4M3块scale、32Q/2KV头/d128/page128，新增base/MTP/prefill核并按形状分派，其他调用回trtllm-gen而非极慢标量compat。CUDA≥13可编，13.4起融合FP4乘法；13.0–13.3只把测过更快的decode形状交新核。长KV预填先解到FP8 workspace：1M需584MiB，不足回fallback；短KV≤8192、额外功能、多个prefill请求等也fallback。阈值测于GB200却用于所有SM100，不能当其他SM100性能保证。 建议此特定模型/缓存几何考虑采用，先验toolkit、workspace与实际路由，非通用FP4支持。

### FlashInfer降低采样RNG预留的主机开销

**固定来源：**[flashinfer-ai/flashinfer #9308](https://github.com/flashinfer-ai/flashinfer/pull/9308) · 合入 2026-11-30T22:36:40Z · `def059972255`。

eager在既有锁内直接读initial_seed/get_offset/set_offset，免每预留构造/拆CPU RNG-state tensor；图捕获及边界回原state-tensor路径，保seed符号位、四对齐和溢出语义。H10080GB/Torch2.14/CUDA13、9轮交错×400次，显式generator主机13.44→3.10微秒，B1/V32000 sampling_from_logits完成33.18→21.15微秒；B32/V128256反58.31→63.54，机器共享且GPU计时波动。补图replay和完整状态等价，不是LLM吞吐保证。 建议host受限的小batch采样考虑采用，完整模型另看CPU/GPU关键路径。

### LMCache的GPU直读借用adapter只是四步集成的第一步

**固定来源：**[LMCache/LMCache #6411](https://github.com/LMCache/LMCache/pull/6411) · 合入 2026-11-30T20:43:42Z · `089f42ccbcfb`。

新增p2p_gdr借peer chunk的地址与owner read lease，本地shadow L1仅索引不占数据DRAM，再可批读到caller注册内存；NIXL transfer支持取消，TTL约束lease。最终PR明确尚无selector选它：retrieve接口、handler答复、server/controller及--p2p-load-mode gdr wiring在后续三部分。此已合adapter可作为设计研究，不能写成主线已端到端GPU直读、更不能省略owner lease到期和取消清理。 建议缓存团队深入读借用/取消生命周期，等配套wiring后再评估生产接入。

### LMCache先发布store计账，再发完成；DAX迁移失败回滚

**固定来源：**[LMCache/LMCache #6976](https://github.com/LMCache/LMCache/pull/6976) · 合入 2026-11-30T04:59:59Z · `3eb46ed3753e`；[LMCache/LMCache #7035](https://github.com/LMCache/LMCache/pull/7035) · 合入 2026-11-30T04:06:25Z · `9e6fcac42696`。

native L2 demux在notify eventfd前更新total/每salt用量，回调和事件发布仍在锁外，避免完成消费者看旧账。DAX remove/resize-migrate先核目的空slot总量，复制中失败撤目的副本/路由映射；源批删除部分失败只回滚尚在源上的key，已成功删除的保目的，防永久409重试和孤儿空间。Linux ARM64 real-eventfd负对照与迁移定向回归证明本地边界；不等于跨节点、断电或所有存储事务保证。 建议多进程缓存/热插拔运维优先采用，并验partial delete和容量不足重试。

### llm-d分别携带prefill rank与读取rank指标

**固定来源：**[llm-d/llm-d-router #3819](https://github.com/llm-d/llm-d-router/pull/3819) · 合入 2026-11-30T17:51:44Z · `0b6d44f7bd2b`；[llm-d/llm-d-router #3821](https://github.com/llm-d/llm-d-router/pull/3821) · 合入 2026-11-30T17:27:48Z · `c389c57ba378`。

旧rank endpoint读同一pod聚合指标，新engine rankLabelName按vLLM engine/SGLang dp_rank过滤，未带label序列仍保，multi-port共享metrics可选filterByRank。P/D sidecar以前克隆decode请求导致prefill误跟decode rank，新内部header分“指定prefill rank/只有decode rank则none/两者非rank则保既有header”，剥客户端伪造值，encoder去decode rank；common vLLM/Mooncake/NIXL等路径覆盖，SGLang专有传播在另PR，不能一并称已支持。 建议DP+P/D部署成套核调度目标、metrics标签和prefill header，非仅看pod级负载。

### llm-d暂缓流式200承诺，并可选剔除无输出进展端点

**固定来源：**[llm-d/llm-d-router #4095](https://github.com/llm-d/llm-d-router/pull/4095) · 合入 2026-11-30T13:43:43Z · `12d1064f5379`；[llm-d/llm-d-router #4713](https://github.com/llm-d/llm-d-router/pull/4713) · 合入 2026-11-30T13:41:25Z · `15cb81cf0141`。

并行P/D在prefill成败未定前缓冲decode的SSE状态/头/body，prefill失败取消decode并透传错误，独立decode错误立即返回，未承诺响应等待有30秒grace边界。endpoint-health另可设stallDuration，需至少默认2请求各等待该时长且无成功body bytes才eject；headers不算进展，采用现有backoff/上限/fail-open。分离请求不计pending（decode仍计bytes），因此不能声称覆盖全部P/D停顿。证据为失败/竞态/超时与集成测试，无真实SLO收益。 建议流式网关优先验HTTP已承诺/未承诺边界，启stall前按长prefill分布设阈值。

### llm-d跨副本发布优先级排队需求，尚无消费策略

**固定来源：**[llm-d/llm-d-router #4243](https://github.com/llm-d/llm-d-router/pull/4243) · 合入 2026-11-30T20:16:28Z · `7406f3d4d481`。

可选flowControl.crossReplica为每pool/priority band发布本副本queued requests/bytes到syncer，Redis hash field带hostname+进程UUID，配置与数据层crossReplica独立。只构建publisher与需求源；PR明确消费者路径仍待接口，不会因开启发布就获得跨副本全局优先级公平或共享预算。配置、隔离/取消/metric测试可查，没有LLM集群性能回执。 建议active-active EPP先作为遥测基础阅读，等待消费控制策略再评价公平性。

### Dynamo按gate最终affinity目标选rank，完整choice结束才停worker

**固定来源：**[ai-dynamo/dynamo #19543](https://github.com/ai-dynamo/dynamo/pull/19543) · 合入 2026-11-30T22:35:56Z · `35b2e0e7d1a2`；[ai-dynamo/dynamo #18481](https://github.com/ai-dynamo/dynamo/pull/18481) · 合入 2026-11-30T19:59:39Z · `edf8cdc96a01`。

scheduler缓存的candidate rows现标其目标，dispatch gate换worker后重建行，并以同一最终target判容量/reject阈值，防旧目标行被误派或不合理排队；只在exclusive default/kvcr与相应gate/classifier组合触发，ThunderAgent自身非exclusive selector不等同。Rust前端另合并worker已结束与本地stop的choice集合，所有请求索引完成且有本地结束才通知引擎stop，忽略越界choice，避免n2场景继续消费不可见50chunks。定向负对照支持，未测整机速度。 建议自定义affinity插件与多choice生成团队优先采用并核取消传播。

### Dynamo自适应负载权重是示例策略，尾延迟与版本差异保留

**固定来源：**[ai-dynamo/dynamo #17084](https://github.com/ai-dynamo/dynamo/pull/17084) · 合入 2026-11-30T15:33:24Z · `10f04d7e1478`。

示例adaptive-imbalance每250ms读已有load，按skew/slot压力在prefix亲和与分散间切权重，滞回/dwell防抖。8×H100、Qwen3-8B、32条AgentX背景1200秒、180秒约200请求共6K前缀突发、每设置三轮，weight4000的突发p95中位24.5→1.5秒、cache reuse74.5→72.5%；单轮p99仍25.9秒。测量router还带额外ext-proc修改，最终重base/plugin稳定版本未上GPU；L40S无突发曾更差且原因未知，不能宣传普适16倍。 建议热点prefix队列场景研究策略，正式采用前复验最终代码、无突发代价和p99。

### vLLM-Omni允许API置于部分stage前，并修请求缓存清理

**固定来源：**[vllm-project/vllm-omni #9839](https://github.com/vllm-project/vllm-omni/pull/9839) · 合入 2026-11-30T19:22:20Z · `9e172f31fc01`；[vllm-project/vllm-omni #9771](https://github.com/vllm-project/vllm-omni/pull/9771) · 合入 2026-11-30T11:11:40Z · `21c77e77306a`。

单独--stage-id且无master配置可只启动该stage+API/orchestrator，零replica初始化与metadata生命周期相容，RouteTarget标requires_full_pipeline，health/metrics及实验/v1/run可用而完整pipeline端点拒绝。用于外部stage调度，不能认为所有OpenAI接口在部分管线可工作。AR清理另将_omits_kv_transfer_cache移到transfer决策后的finally，防查询把已删flag又写回来，保需发送KV块寿命。CPU/生命周期测试支持，没有完整跨stage部署速度对照。 建议分离Omni管线团队深入读端点与headless stage条件，保abort/发送完成验收。

### vLLM-Omni让过期Noisy KV只释放一次

**固定来源：**[vllm-project/vllm-omni #11383](https://github.com/vllm-project/vllm-omni/pull/11383) · 合入 2026-11-30T11:23:57Z · `48ef9cfc97fc`。

旧expiry改成≤slot后却留_last_use_global记录，长Latest-KV请求每后继slot重复transport discard/pool release；现成功释放便删记录，原producer完成/send-wait/history条件保持。相同4×L20X、CausVid Wan2.1-1.3B、BF16/832×480/3去噪步/128chunk/history6、暖1测3，在t95−t63的32chunk窗口DiT8.372→3.565秒，全部128latent hash同。计时hook跳过VAE，不能称完整视频FPS2.35倍；另11完整输出pair逐位同但使用不同物理卡。 建议长视频Latest-KV优先采用，按完整编码链另测端到端。

### llama.cpp为Vulkan新增FP8，并可选折叠verify token与GQA行

**固定来源：**[ggml-org/llama.cpp #29791](https://github.com/ggml-org/llama.cpp/pull/29791) · 合入 2026-11-30T18:22:24Z · `779b413a673d`；[ggml-org/llama.cpp #30190](https://github.com/ggml-org/llama.cpp/pull/30190) · 合入 2026-11-30T06:08:17Z · `2f94007cc16c`。

FP8/scaled matmul扩Vulkan数据类型与scale应用，不带可引用整体性能结论。另一coopmat1路径把2–8 query token与GQA2–8头折同tile复用KV，仅环境GGML_VK_FA_QTOK_FOLD存在时启（设0仍启），scalar/coopmat2/单token保旧；split变化可改输出。Radeon PRO W7800/RADV、Qwen3.8-27B Q8_0/MTP≤4/f16 KV/32K深度，六seed两次的投机步74.55→70.29ms；32K分布距离0.111、top1同0.909，未做同split/FP32 control，不能称质量中性。 建议Vulkan投机用户先按输出误差容许度研究，启用语义与默认关闭需明确。

### llama.cpp短行softmax/sum用每线程一行

**固定来源：**[ggml-org/llama.cpp #33187](https://github.com/ggml-org/llama.cpp/pull/33187) · 合入 2026-11-30T17:32:17Z · `019951ec4464`。

ncols≤8时一row一block浪费warp；新kernel每线程处理整行，softmax用fastdiv找广播坐标，含mask/sink/ALiBi测试。RTX PRO6000上Hy4-flash Q2_K_XL，8K/32K/107K context decode66→87、39→73、17→48token/s，是该模型特定大量4列IndexPool行的瓶颈；PR未给重复数与完整服务参数，不能当所有短行或通用LLM加速。 建议有相同长窗IndexPool热点的本地部署复验，多数其他形状仍走旧核。

<a id="engineering-project-iris"></a>

### Project Iris文档已合入，实际SGLang监控实现仍是分支预览

**固定来源：**[sgl-project/sglang #54001](https://github.com/sgl-project/sglang/pull/54001) · 合入 2026-11-30T12:14:22Z · `e24d05104465`；[sgl-project/sglang #54109](https://github.com/sgl-project/sglang/pull/54109) · 未合入预览 head快照 · `207ed0746740`。

官方11月30日介绍native无状态探针及独立minGRU scorer：engine在target forward投影特征，之后仅导出committed路径的特征，以16字节computation ID随KV复用/搬运，scorer按ID续历史并对缺失标unavailable；Content Guard另用单pass per-token sigmoid分类。必须区分#54001只合文档，211文件实现#54109截至本轮仍open，head207ed0746740，需iris分支/专用镜像。官方B300、Beam1.0 NVFP4 TP4/FP8KV、DFLASH2 block8、8192/1024、c128两轮十分钟：第五卡scorer吞吐损0.71%且P99等分数0.349秒，共卡损4.81%/0.436秒。 建议作为可验证预览深入读；额外卡、异步分数延迟、仅CUDA/不支持MLA/PP/CP等成本需一起评估。

关联：[模型与安全发布](#model-project-iris)；[ICP论文评估边界](#paper-icp-evaluation)。

### Megatron推迟服务期全量Python GC，阈值是进程全局状态

**固定来源：**[NVIDIA/Megatron-LM #9484](https://github.com/NVIDIA/Megatron-LM/pull/9484) · 合入 2026-11-30T21:09:21Z · `32aec0eb2706`。

请求记录增长使Python全量垃圾回收反复遍历所有活容器，持续RL rollout又很少idle，旧freeze方案无处执行。最终defer_full模式默认将generation2阈值临时设极高，young代回收仍开；idle时到期才collect，suspend/shutdown恢复旧阈值并collect，resume再启。作用域是进程全局而非单请求，并显式记录各代回收数。PR给TP2/EP4/DP2长运行改善但缺硬件/模型/负载明细，本轮不沿用数值；没有证明可无限推迟循环引用回收或所有Python版本一致。 建议持续rollout服务深入读GC生命周期与内存增长，保留default模式做实际长运行对照。

<a id="topic-5"></a>
## 开源工程

### AutoFA：从失败轨迹挖可复用探测器，解释正确性与失败覆盖必须一起量

**机构／日期／版本：NVIDIA；11月30日官方方法／评估发布，代码基线`b562282b8063`为11月24日，按补录；源码Apache-2.0，文档／技能／素材CC-BY-4.0。建议评估平台、训练数据与Agent可靠性团队深入阅读，考虑用已保存日志复现。** 工具并行做自下而上发现与自上而下分类：编码Agent从失败轨迹形成机制假设、写Python探测器，再核失败覆盖与证据；固定分类树为每条失败给一个类别。前者能发现“答案迎合基准惯例”或“擅自添加约束”等跨题型模式，后者让模型／harness故障可比较。可读本地NeMo Gym、Harbor与远程EvalRDL，也交付示例轨迹、报告浏览器与可重用探测器；本轮只分析公开源码／材料，没有实际运行Agent或调用API。[固定README／开放范围](https://github.com/NVIDIA/AutoFA/blob/b562282b806348c3d4df65946fd24ce340997019/README.md)

同4,110条Nemotron3.5 Super VL失败，逐基准运行时“Good”失败模式31对一次性编码Agent的1；人工式LLM judge审核的解释吻合率78–90%对60–69%。但四基准合并只跑一次时，精确率／覆盖／吻合率的几何均值同为0.75，基线覆盖63%高于AutoFA53%，AutoFA吻合0.88高于0.75。精确率还统一重加权到30%失败率，不能把0.75–0.97当真实生产分布精确率。所有根因判断仍是轨迹归纳＋judge证据，未证明建议干预会因果改善质量；数据／奖励归因与干预验证属于路线图。[官方评估、池化负结果与限制](https://huggingface.co/blog/nvidia/autofa)

### Megatron把QKV拆分、QK RMSNorm及RoPE合为一条训练路径

**固定来源：**[NVIDIA/Megatron-LM #9361](https://github.com/NVIDIA/Megatron-LM/pull/9361) · 合入 2026-11-30T22:41:44Z · `02ef3782cc31`。

QK归一化模型以前开启fused_single_qkv_rope会拒绝；新Triton前向一次读未拆QKV、输出连续Q/K/V，反向直接写未拆梯度，norm权重梯度用FP32分程序部分和再固定顺序归约。绕过norm模块hook前显式ensure_params_ready，MFSDP v1以SelfAttention为细粒度gather边界。仅TE RMSNorm、非交错RoPE、mscale1、query groups≥TP等组合，packed/inference/flash-decode限制仍在。PR称VR200 Qwen3-30B-A3B MXFP8整步更快但未给可引用数值；BF16少数舍入差异，不能称对旧路径逐位一致。 建议QK-norm训练团队深入读参数就绪与精度舍入，按完整CUDA图训练步复验。

### Megatron让独立参数all-gather通信组由初始化结果持有

**固定来源：**[NVIDIA/Megatron-LM #9482](https://github.com/NVIDIA/Megatron-LM/pull/9482) · 合入 2026-11-30T17:05:23Z · `4753ce86ecee`。

initialize_model_parallel返回完整ProcessGroupCollection，可选择创建dp_cp_ag及expt_dp_ag，训练初始化把该集合传到model setup，而不是后建后遗失。新dist.create_separate_param_all_gather_groups及CLI替代旧ddp/create-all-gather-group，旧CLI不保兼容；请求AG的包装训练缺集合明确报错。仅非hybrid MFSDP v1支持，HSDP/HFSDP拒AG handle，未实现独立每模型网格。18隔离CPU检查含pretrain交接mock，分布式schedule/GPU依赖已有功能测试。 建议集成Core初始化的框架保留返回集合并迁配置，Bridge配套采用顺序另核依赖版本。

### Megatron分离LM/KD损失选择并补离线缓存身份约束

**固定来源：**[NVIDIA/Megatron-LM #9786](https://github.com/NVIDIA/Megatron-LM/pull/9786) · 合入 2026-11-30T14:23:17Z · `99e2af8e888c`。

GPT/Hybrid forward_step接收显式loss回调；build_loss_func按offline student_load、显式online distillation或普通LM选实现，模型wrapper不自动启KD。离线reader归caller跨microbatch持有，共享masked token归约及异常检查。缓存身份改用排序样本的dataset随机种子，拒动态缩全局batch，teacher保存要求checkpoint.save。15隔离CPU测试和6个生产forward函数体smoke使用替代bootstrap，不能当GPU/分布式蒸馏验收。 建议离线蒸馏用户核数据顺序、固定global batch与进度保存契约，旧CLI统一seed一般保持兼容。

### Megatron的Liger RMSNorm最终只接HybridModel（补录并纠正文案）

**固定来源：**[NVIDIA/Megatron-LM #8719](https://github.com/NVIDIA/Megatron-LM/pull/8719) · 合入 2026-11-27T02:33:29Z · `f86099b85a41`。

最终合入代码与PR正文存在冲突：代码/随附README使用rmsnorm_impl=liger，仅HybridModel，要求transformer_impl=transformer_engine和RMSNorm；GPTModel明确拒绝，不能按旧正文写local/GPT/--use-liger。with_norm_backend递归替换独立TENorm槽，TE linear内融合norm、Mamba gated norm及spec外norm保持原实现；预hook按weight dtype归一以适配FP32 residual，保checkpoint键和序列并行标记。最终文档明确Liger通常比TE慢，旧正文的GPT性能表不直接证明此最终Hybrid路径。 建议作为可选后端能力阅读；不要默认切换，更不要将过时正文的性能/范围移植到最终代码。

### Transformers与DeepSpeed0.20.2配合修序列并行梯度缩放

**固定来源：**[huggingface/transformers #51321](https://github.com/huggingface/transformers/pull/51321) · 合入 2026-11-30T16:30:47Z · `d9eca27b76b1`；[deepspeedai/DeepSpeed #8854](https://github.com/deepspeedai/DeepSpeed/pull/8854) · 合入 2026-11-27T00:32:18Z · `f449c46406ae`。

DeepSpeed#8854已在0.20.2 release列出，本轮不重复计旧事件。Transformers原先每个SP rank对同一gather均值反传，可微all-gather反向再求和让ZeRO1/2梯度放大SP倍。现在只反传本rank token加权份额，用detach的全局总量保持日志均值；ZeRO3遇旧DeepSpeed补偿旧平均，旧版reduce_scatter=false且contiguous_gradients=true的混合bucket路径直接拒绝。2×H100、FP32、DS0.19.3、SP2回归中ZeRO2 norm/reference2→1、ZeRO3仍1。 建议升级两端成套复验梯度范数；避免只改loss标量或只升级其中一端。

### Transformers修Mamba历史记录及全拒草稿回滚

**固定来源：**[huggingface/transformers #51493](https://github.com/huggingface/transformers/pull/51493) · 合入 2026-11-30T16:14:34Z · `56ea23dbd2f6`；[huggingface/transformers #51489](https://github.com/huggingface/transformers/pull/51489) · 合入 2026-11-30T10:21:42Z · `c8aa61c667d7`。

记录recurrent past时，原Mamba/Mamba2快速kernel原地改状态会毁历史；现在保护/克隆旧state，跨多次forward累积history，其他不原地更新的模型不必同样停快路。全拒草稿还需保存forward之前的state：五个新token全部crop(-5)应回token0，不能只留1–4。变更触及统一cache和多种Mamba家族，附生成回归；源码证明状态保留规则，未给完整模型吞吐和质量对照。 建议混合状态模型的辅助生成优先采用，核多次forward后部分/全部拒绝的边界。

### Transformers修异步连续批处理初始化流竞争

**固定来源：**[huggingface/transformers #51115](https://github.com/huggingface/transformers/pull/51115) · 合入 2026-11-30T17:00:31Z · `656b55a4181c`。

当前流zero设备输入/重置与H2D、compute流缺同步时，zero可能晚于传输或输出写回，静默破坏token。最终patch在ContinuousBatchingAsyncIOs初始化和reset调用synchronize_device，非CPU以torch.accelerator.synchronize等待整设备；PR正文仍称每次H2D流wait current stream，不能照抄成最终行为。H100延迟当前流负对照2/2失败、修后2/2通过，另18通过/54跳过；未报告设备同步对吞吐的影响。 建议异步连续批处理用户采用正确性修复并量化reset/init同步成本。

### Transformers将DeepSeek-V3系的注意力真正纳入TP

**固定来源：**[huggingface/transformers #50954](https://github.com/huggingface/transformers/pull/50954) · 合入 2026-11-30T20:38:31Z · `6e8080971c92`。

旧TP plan只分MLP，各rank仍算所有注意力头；新plan让q/q_b/kv_b列分、o行分，kv_a使用MLA专用布局，传播到Kimi-K2/2.5、AXK1和SarvamMLA，KimiLinear按混合层保独立plan。源码与TP mixin测试是直接证据。正文2.7–3.6倍decode来自8×B200连续批处理、早于expert TP改动，缺本处完整负载表，本轮不把该数字列为可推广性能。 建议相关模型的Transformers服务核注意力内存/通信和expert TP版本组合。

### Transformers加快长多模态对话的assistant掩码预处理

**固定来源：**[huggingface/transformers #51428](https://github.com/huggingface/transformers/pull/51428) · 合入 2026-11-30T16:40:41Z · `5a4060f462f7`。

旧实现对每个assistant span扫描全部token offsets，还逐个读取tensor scalar；现在先映射/排序span起点、前缀最大终点，再二分测严格重叠，tensor offset按行转Python。Windows/i5-12400F、CPU两线程、Inkling2-Mini processor、64轮5035token的公开apply_chat_template中位3381.539→19.574ms，300轮23443token列表412.687→84.155ms，一轮基本不变；输出精确一致含300随机span案例。这是数据预处理，不是GPU训练加速。 建议长多轮assistant-only SFT数据管线采用，保重叠/非单调span与padding边界。

### HY4旋转位置布局修正：框架间相互对照也可能同错

**固定来源：**[huggingface/transformers #50589](https://github.com/huggingface/transformers/pull/50589) · 合入 2026-11-30T14:44:22Z · `ffb9871c9025`。

released HY4的MLA与DSA indexer都要邻对交错RoPE，旧Transformers及参照它的AutoModel却同时用split-half，互比没有暴露。最终patch新增交错旋转并替换相关调用，独立旋转回归在旧版失败。固定256会话/235994监督token的loss4.05398→1.26825是AutoModel只改布局的测量，不是本Transformers补丁的训练效果或收敛证明。 建议模型移植除框架间parity外保checkpoint布局的独立oracle。

### PyTorch编译链修输出别名布局、foreach流及descriptor所有权

**固定来源：**[pytorch/pytorch #205184](https://github.com/pytorch/pytorch/commit/863e6e06fde24a3aa9d834473ca83ce16b6bb6dc) · 主分支commit 2026-11-30T23:46:27Z · `863e6e06fde2`；[pytorch/pytorch #205940](https://github.com/pytorch/pytorch/commit/3fe3c142d0e387e5a68257dab0b7119ee96e1bbd) · 主分支commit 2026-11-30T23:08:07Z · `3fe3c142d0e3`；[pytorch/pytorch #206540](https://github.com/pytorch/pytorch/commit/a82846abfe2e120d12e4414a8d00fae0683ac4e0) · 主分支commit 2026-11-30T21:40:34Z · `a82846abfe2e`；[pytorch/pytorch #201427](https://github.com/pytorch/pytorch/commit/c5cca9357bfff22170323e6740b5d41b1bde8d72) · 主分支commit 2026-11-30T12:14:28Z · `c5cca9357bff`；[pytorch/pytorch #190885](https://github.com/pytorch/pytorch/commit/439455d4582734fee0a3ffa415ede49234c4eb25) · 主分支commit 2026-11-30T11:58:53Z · `439455d45827`。

三个默认分支固定commit分别约束AOTAutograd输出alias及base布局（即使keep_output_stride=false），先给foreach叶节点赋用户流再归并，以免侧流生产者被默认流抢读；block-pointer/descriptor CSE key加入buffer身份，防某alias删除其定义后另alias引用悬空。另两项让compiled autograd跳无贡献的None梯度、序列化Triton helper时保编译选项并纳入缓存key。证据为定向CPU/CUDA回归和代码；不表示已发稳定版，helper autotune旧hash会miss需重记，未有LLM整机性能结论。 建议torch.compile集成者按触发模式读提交，特别核alias、side stream与helper cache。

### PyTorch内置FA2修varlen GQA输出写回与分页split边界

**固定来源：**[pytorch/pytorch #206313](https://github.com/pytorch/pytorch/commit/39d5ea4fc29f9786819bb298acb87691ea956693) · 主分支commit 2026-11-30T21:51:40Z · `39d5ea4fc29f`。

一个query/序列的GQA打包曾因reshape-copy让out版本写不到调用者buffer、零query序列shape失败、一split的LSE顺序错误；因果窗口右边界0还阻止打包。固定commit修packed输出恢复、空序列和causal语义；对不能安全combine的多序列未打包分页输入限制split路径，避免多序列写到首行。证据是原生flash_api.cpp、varlen接口与专门回归；这与独立FlashAttention#3211的tile选择优化不同，不混用其速度数字。 建议直接调用torch.nn.attention.varlen或out/paged接口的团队优先验空query、LSE和多序列。

<a id="topic-6"></a>
## 硬件软件协同

### Neuron 2.34.0：推理插件转正式，MXFP8训练和设备动态控制流各有新交付

**机构／日期／版本：** AWS；2026-11-30；Neuron SDK `v2.34.0`、vLLM Neuron `0.32.0.1.3.0`、TorchTitan Neuron `0.2.2+neuron.2`（仍Beta）、NKI `0.8.0`。本轮读取固定SDK标签的组件说明，并核对两份正式release。

服务侧新增CPU KV卸载、llm-d缓存感知路由、多LoRA混批与按需LRU淘汰、Model Runner V2异步结构化输出，默认逻辑NeuronCore配置变为LNC1。GPT-OSS-120B在Trn3新增512／1024并发decode megakernel，但这两档**不支持EAGLE3**；多LoRA限未量化Dense模型，结构化输出与投机解码／LM-head数据并行不能在MRV2组合。编译器backend verifier默认开启，用于提前拒绝可能产生NaN的图；少数无LNC1核会回退PyTorch。SDK 2.34也是最后包含`libtorch-neuronx-lite`的版本，后续迁往原生`torch-neuronx`。本次新特性没有可直接归因的统一性能对照，不能沿用上一版“2.5倍”作为本次收益。[正式插件release](https://github.com/vllm-project/vllm-neuron/releases/tag/v0.32.0.1.3.0) · [固定组件说明](https://github.com/aws-neuron/aws-neuron-sdk/blob/v2.34.0/release-notes/components/vllm-neuron.rst)

训练侧在Trn3交付Dense／MoE的MXFP8配方，覆盖eager、compile、SimpleFSDP；权重与转置权重细粒度预量化用于减少前反向FSDP权重通信，并摊薄量化重排。另有上游`torch._grouped_mm` MoE配方与Qwen3-235B，但MoE调优文件目前只以block size作键，存在跨shape误命中。NKI加入设备条件`if_else`／`while_loop`、运行时步长或计数，以及脱离框架执行与多rank CPU模拟；自定义NKI语言移除、统一Python tracing。NKI自行内存分配与指令调度仍是默认关闭的实验功能，官方明确后者不保证每个核更快。[TorchTitan固定说明](https://github.com/aws-neuron/aws-neuron-sdk/blob/v2.34.0/release-notes/components/torchtitan-neuron.rst) · [NKI固定说明](https://github.com/aws-neuron/aws-neuron-sdk/blob/v2.34.0/release-notes/components/nki.rst)

**建议：** Trainium部署团队深入读组合限制与LNC迁移；训练团队考虑按目标shape核查调优缓存键与MXFP8收敛，不能把API支持等同于已复现成本收益。[SDK正式release](https://github.com/aws-neuron/aws-neuron-sdk/releases/tag/v2.34.0)


### miles将GRPO接到Trainium，但当前交付限单机FSDP与补丁服务

**项目／合入时间／版本：** radixark/miles#4999 `cb92d708f1`（11-30 18:41）；radixark/miles#5000 `14704e33c4`（11-30 18:44），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

`NeuronPlatform`把设备、分配器和静态shape约束接入平台层；TorchTitan v0.4.0的打包注意力改用NKI带段边界的flash核，避免8192词元时显式掩码造成21GB编译scratch；MoE替换为NKI blockwise核，同时保留原`w13/w2`参数与磁盘差分权重同步。这里不能与同日SDK的stock grouped_mm支持混为一谈：这是固定SDK2.33.0／Python3.14镜像、TorchTitan `45e33cd4`的特定移植栈，不是本轮SDK2.34环境。

作者在一台`trn3.48xlarge`上跑Qwen3-30B-A3B，FSDP32 cores、序列8192、CPU优化器卸载，100步耗13.5小时；每步训推logprob绝对差0.0103～0.0152，11次AIME为0.27～0.34，主机RSS峰值981GB。完整30B结果来自整理前代码；最终head只重跑4B三步smoke与单核数值测试。TP／EP大于1及CP明确拒绝，TP2已有首个训练步失败记录，无Trainium CI。服务镜像携带sglang-neuron权重更新补丁，上游#20／#21状态应单独追踪，不能写成官方引擎已原生支持。

**建议：** 深入阅读静态shape、打包边界与权重同步；可作为移植起点，完整性能和多种并行仍待验证。 [radixark/miles #4999](https://github.com/radixark/miles/pull/4999) · [radixark/miles #5000](https://github.com/radixark/miles/pull/5000)


### TransformerEngine为GDN加入连续分片上下文并行

**项目／合入时间／版本：** NVIDIA/TransformerEngine#3826 `048b04ff25`（12-01 07:15），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

长序列Gated DeltaNet不再要求每卡重算完整历史。每rank持连续片段，cuDNN Frontend产生局部仿射状态摘要，all-gather后组合出各片段初始状态，再执行本地注意力；反向按相同文档边界传递状态梯度。`linear_attention.h`公开的组合规则是`state = state @ transition + additive`，包含前向前缀和反向后缀；整份文档落在单rank时跳过摘要通信。支持THD打包文档及BSHD／SBHD、非均分、空文档／空rank，保留初末状态梯度与activation checkpointing，**没有负载均衡**。原生summary接口缺失或shape不支持时，以zero／identity两次本地GDN状态pass回退构造摘要，依赖选择会改变开销。

作者报告GB200上CP2／CP4各8种分布式场景通过，并有25项C++状态组合检查；对不规则特征维仍需padding绕过Frontend状态梯度问题。此处是正确性和能力交付，没有端到端加速或扩展效率数据。源码入口为`GatedDeltaNetAttention`的`cp_group`配置及新增`affine_prefix.cu`。

**建议：** 深入阅读文档边界与初始状态组合；有长窗混合模型需求时考虑按自己的文档长度分布验证。 [NVIDIA/TransformerEngine #3826](https://github.com/NVIDIA/TransformerEngine/pull/3826)


### ATOM用完成事件提前接回卸载KV，平均首词元变快但仍有pin生命周期风险

**项目／合入时间／版本：** ROCm/ATOM#3772 `8d766aafd9`（11-30 10:57），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

早期KV命中原先要等本次forward返回，且完成快照可能早一拍，等待请求常拖到下一至下下步才prefill。新路径在schedule前启动符合条件的层级加载，完成future通过既有通道敲doorbell；事件到来后查询更新完成状态并立即继续，最终代码把通知与等待拆成`ATOM_OFFLOAD_LOAD_EVENT_WAIT=1`和`ATOM_OFFLOAD_LOAD_WAIT_HOLD=1`两个开关；后者可单独关闭，仅保留完成通知。PR正文“一env var”已过时。等待预算由上一forward耗时、可救回请求数、当前请求代价和DP规模计算，最多一个tick；本rank有运行中decode时不提前分配，以免越过decode页预留；DP组任一rank正在decode时，`dp_group_decoding`使hold预算为0，避免把peer解码也拖慢。没有early-load tier的普通P/D不受益，PP和RapidServe也未覆盖。

DeepSeek-V4.1-Flash、MI355X单节点1P1D，P／D各DEP4，P使用Mooncake Store，AgentX并发256、900秒、暖机10、seed42，同树仅开关变化：平均TTFT 584.5→466.2ms（-20.2%），P90 967.7→727.1ms，总吞吐仅+0.55%。每臂仅一次，A发生7次decode编译而B为0，缺重跑噪声控制。作者还明确原有fork checkpoint pin只保一轮，parked reader可能在forward前被覆盖；提前加载在超预算时会把此风险窗再拓宽一轮。因此不能把已合入等同于生命周期风险已解决。

**建议：** 深入阅读事件发布与pin有效期，考虑复现；采用前应先补pin保留到forward发出及多P多D负载验证。 [ROCm/ATOM #3772](https://github.com/ROCm/ATOM/pull/3772)


### ATOM协商式P/D提前交接已合入，默认仍关闭

**项目／合入时间／版本：** ROCm/ATOM#3773 `4f8340b79e`（11-30 22:18）；ROCm/ATOM#3984 `eeadcef542`（11-30 16:08），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

P通过`/kv_transfer_info`声明能力，router仅对兼容P/D逐请求启用；P用NDJSON第一行提前给出KV元数据，第二行报告prefill完成，router把P负载计费保留到第二行。D响应头已发送后，P失败无法再改已承诺HTTP状态，只释放P并由D自行失败。D必须接受分块接收、D的TP为P的倍数等；旧版本、媒体／多候选输入、部分Kimi-DCP与PP组合回退legacy。早分配规则为“已pin页＋当前请求＋其他已注册未分配请求中的最大页数≤可用页”，并保留状态槽余量；更晚到来的大请求仍可能触发已有lookup超时，失败必须释放源页和状态槽。

本PR的`ATOM_PD_EARLY_HANDOFF`是**0**，schedule时回复并默认开启属于后续#3976。1P1D各DEP4、并发256、1230秒单次旧revision对照，平均TTFT543→495ms，但P99 3218→3821ms，吞吐几乎不变；不能把后续组合栈成绩归给本PR。新配方记录的c1280 B点实际Store为1.69TiB而非配置1TiB；C点依赖尚未在主线齐备的内核，和B300公开参考也不是等硬件／等缓存对照。`1/P90(E2E/OSL)`包含TTFT，不能与纯decode交互率互换。

**建议：** 深入阅读协议与资源失败边界；P未饱和才考虑开启，优先复核长尾和真实缓存容量。 [ROCm/ATOM #3773](https://github.com/ROCm/ATOM/pull/3773) · [ROCm/ATOM #3984](https://github.com/ROCm/ATOM/pull/3984)


### MoRI增加主机代理RDMA，并为EPv2消除网卡原子依赖；长压仍暴露平台顺序风险

**项目／合入时间／版本：** ROCm/mori#1042 `f29ea085e5`（11-30 17:43）；ROCm/mori#996 `74ec17cb62`（11-30 10:51），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

`ccoProxy`让GPU只把描述符写入KIWI队列，CPU忙轮询线程在RC QP上发RDMA；每队列／peer同QP保证put后signal的协议顺序，`flush`等网络完成后才允许复用源。仅gfx942／gfx950有主机引擎，其他架构stub拒绝；每个DevComm需CPU资源。错误返回只本rank可见，远端仍须超时和带外协调重建，不能当成全局自动恢复。它与原KIWI EP算子尚非一次性统一迁移。

EPv2另加默认关闭的`MORI_EP_DISABLE_RDMA_ATOMICS=1`，以同QP WRITE标志替代GPU内存原子，并优化转发、combine及QP排布。拒绝relaxed ordering和跨节点AsyncLL，要求各rank配置和QP数一致。4节点×8 MI355X、AINIC VF、hidden3584、top16／896专家、FP8 dispatch＋BF16 combine，16词元／rank相对V1总核时间171.4→92.8µs（1.85倍）；是通信微基准，不是整模型。更关键的是同平台长压每几千轮仍偶见256B旧数据段：标志先可见、部分数据后可见。作者归因平台写入GPU内存顺序，本轮未独立确认。

**建议：** 代理方案值得深入读；atomic-free EP仅继续观察并先做长时正确性验证，不能据短测加速直接采用。 [ROCm/mori #1042](https://github.com/ROCm/mori/pull/1042) · [ROCm/mori #996](https://github.com/ROCm/mori/pull/996)


### MoRI位图分配快很多，独立端到端却未显示收益

**项目／合入时间／版本：** ROCm/mori#1049 `cbf64eefd9`（11-30 15:46），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

`PageBitmapAllocator`由逐页`vector<bool>`扫描改成64位字＋ctz，大请求优先看全空字；差分测试核对分配选择不变。1.8TB、64KiB页、4缓冲、19MB对象、97%～99%水位下，随机淘汰的Allocate均值186→2µs、P99 2.8ms→29µs；这里的基线已含#929失败搜索跳过，不能用更老的3561µs来夸大本次增量。作者单独加本PR的Kimi K3.1 P/D整机11132对11236 tok/s/GPU，落在节点对差异内，双方都无lookup超时。

**建议：** 有高水位分配尾延迟时考虑采用；端到端收益需由实际负载证明。 [ROCm/mori #1049](https://github.com/ROCm/mori/pull/1049)


### TensorRT-LLM固定内存大块读取显著缩短网络文件系统冷加载

**项目／合入时间／版本：** NVIDIA/TensorRT-LLM#21588 `fe3b5ddcbb`（12-01 06:33），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

Kimi-Linear的两个专家流式加载点改用`PinnedSafetensorsFile`：解析头、以64MiB `preadv`读取所需张量／首维行段，≥64KiB且适用时用PyTorch pinned allocator，每个返回张量独占存储，避免下一读覆盖保留的scale。仍按分片流式读取、关闭后丢页缓存，**没有替换通用HF loader**。截断、重叠offset和非法header有拒绝路径，slice生命周期限文件打开期间。

作者Kimi-K3 NVFP4、1节点8×B300、TP8／EP8＋草稿、Lustre冷页缓存：权重阶段2045→504秒（4.1倍），ready 2373→821秒；同节点各rank全部4102个参数／缓冲checksum一致，贪心输出一致。本地RAM盘两路径都约27～31GB/s，所以收益定位在网络文件系统小页fault及pageable staging，而非通用磁盘带宽倍增。

**建议：** 深入阅读并考虑复现网络盘冷启动；通用loader和热缓存场景需另测。 [NVIDIA/TensorRT-LLM #21588](https://github.com/NVIDIA/TensorRT-LLM/pull/21588)


### TensorRT-LLM在Rubin融合MoE前端清零与量化，数据只证明单层收益

**项目／合入时间／版本：** NVIDIA/TensorRT-LLM#21706 `99ad36e76b`（11-30 12:53），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

SM107 MXFP8 fused FC12路径把输入量化、工作区计数器／就绪标志reset和符合条件的输出清零合到一次launch；工作区改为每调用分配，避免两stream分块互相reset。只对≤16M输入元素等受限路径延迟量化，大输入、通信组合及输出Int32上界有回退；调优用冷L2、同一个原始／已量化输入key并覆盖饱和token桶。

Rubin VR NVL72、Qwen3.5-397B单层专家512／top10、hidden4096／inner1024、关闭all-to-all、BF16输入，三次新进程AutoTuner中位数：EP16的16词元33.0→25.2µs（-24%），1词元17.8→14.4µs。表中before未计独立输入量化，因此比较边界与完整前端成本不同；**没有整模型吞吐证据**。最终PR差分曾携带前置leaf和重构，不能把所有文件都归为本次decode优化。

**建议：** 深入读launch合并、独立工作区和调优边界；有Rubin时按真实通信／batch复现。 [NVIDIA/TensorRT-LLM #21706](https://github.com/NVIDIA/TensorRT-LLM/pull/21706)


### TPU将N-gram验证scratch与可复用GDN状态分区，吞吐和首词元存在权衡

**项目／合入时间／版本：** vllm-project/tpu-inference#4032 `4ffecb5a32`（12-01 06:54），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

将每DP shard状态池分成scheduler可共享checkpoint与runner连续`K+1`验证scratch，接受后记录下次读取offset，跨block再复制边界checkpoint；避免回滚状态踩掉其他请求缓存。仅N-gram、batched RPA、PP1等组合开启，K需小于block size，扣除scratch后至少保留null＋2个scheduler块；当前强制同步调度，不能据为MTP／EAGLE全部组合已支持。也修正`-1`占位draft不能被clamp为token0或负索引回绕。

单host TPU7x、TP8、Qwen3.5-397B-A17B-FP8，16条并发30轮stream、480轮、公共前缀6476、temperature0：K3＋缓存输出809.14对无投机＋缓存547.36tok/s（1.48倍），TPOT25.43→14.59ms，但平均TTFT246.30→473.38ms。对无缓存的8.43倍比较有392／408未全完成的控制臂，不应写为同完成请求的纯投机提升。5步GRPO smoke和小模型状态复用测试提供有限正确性证据，不是长程收敛验证。

**建议：** 深入读状态池隔离，考虑在多轮负载复现；同时看TTFT与scratch占用，不能只看输出吞吐。 [vllm-project/tpu-inference #4032](https://github.com/vllm-project/tpu-inference/pull/4032)


### TPU静态跳过无用采样搜索，训推暂停则补齐占位词元回填

**项目／合入时间／版本：** vllm-project/tpu-inference#4012 `4171e99385`（12-01 02:57）；vllm-project/tpu-inference#4037 `842252a98b`（11-30 15:25），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

采样元数据从主机给出静态`needs_top_k/top_p`，让编译直接去掉不用的32轮全词表二分搜索；不是仍计算后`where`丢结果。TPU v6e-8、Qwen3.8-27B、词表248320、ISL／OSL均1024、processed_logprobs且logprobs1、两次平均，无过滤输出3947.7→4993.4tok/s（+26.49%）、TPOT30.41→23.27ms；top-k＋top-p均用时吞吐-0.37%，不可外推所有采样策略或模型。

另一个正确性修复让DPScheduler尊重`PAUSED_ALL/NEW`，并对已从batch移出的仍存活请求回填上一异步步采样结果。否则RL权重同步pause期间0-token空步能把占位0永久留在历史，resume把错误词元喂回模型。两个改动分别解决浪费计算与历史污染，不应合称统一加速。

**建议：** 大词表rollout考虑复现采样收益；使用DP异步调度和权重同步时优先检查暂停修复。 [vllm-project/tpu-inference #4012](https://github.com/vllm-project/tpu-inference/pull/4012) · [vllm-project/tpu-inference #4037](https://github.com/vllm-project/tpu-inference/pull/4037)


### SGLang-TPU前置FP8量化减半派发字节，PCP跨全卡EP则用通信换容量

**项目／合入时间／版本：** sgl-project/sglang-torchtpu#2440 `0fd0cbff8a`（12-01 08:15）；sgl-project/sglang-torchtpu#2529 `04369b69a1`（12-01 07:40）；sgl-project/sglang-torchtpu#2517 `f26310bb7a`（12-01 07:26）；sgl-project/sglang-torchtpu#2314 `946b614d23`（12-01 02:59）；sgl-project/sglang-torchtpu#2423 `3927143059`（12-01 02:50），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

MoE把BF16激活按token只量化一次，SparseCore gather搬运FP8打包值＋FP32块scale，GMM1不再为每路由行重做量化，并去掉XLA空缓冲pre-copy；host成本模型判断是否合算。作者TPU7x、TP8／EP1、FP8 MoE、8K／1K负载，单层dispatch＋GMM1 1748.5→874.6µs，c64输出1709.6→1789.0tok/s（+4.64%）、中位TTFT664.3→614.9ms；该摘要没有写明模型名，不宜当作跨模型结果。

PCP解除SparseCore gather旧pin的验证基线是libtpu0.0.50（旧0.0.47曾给错token），部分FP8 KV实验带未合入Hadamard #2187；新`--moe-dp-size 1`允许专家分布全8卡，权重约14.2→4.0GB／core，但每层多CP all-gather＋全卡all-reduce，prefill更慢，配方保留MoE-DP=CP默认。Muse统一SWA池只接TP decode／prefill，EP decode／SP prefill显式拒绝，设备数值和AgentX仍待跑。DRAM offload另把空闲victim选择和压力投票合并，少一次Gloo归约，但无整机加速主张。

**建议：** 先核依赖和量化前后数值；按容量瓶颈与prefill负载决定是否采用EP8。 [sgl-project/sglang-torchtpu #2440](https://github.com/sgl-project/sglang-torchtpu/pull/2440) · [sgl-project/sglang-torchtpu #2529](https://github.com/sgl-project/sglang-torchtpu/pull/2529) · [sgl-project/sglang-torchtpu #2517](https://github.com/sgl-project/sglang-torchtpu/pull/2517) · [sgl-project/sglang-torchtpu #2314](https://github.com/sgl-project/sglang-torchtpu/pull/2314) · [sgl-project/sglang-torchtpu #2423](https://github.com/sgl-project/sglang-torchtpu/pull/2423)


### Ascend专家卸载：精确双缓冲与有损专家池应分别验收

**项目／合入时间／版本：** vllm-project/vllm-ascend#22737 `3bf5732ef6`（11-30 17:24）；vllm-project/vllm-ascend#21680 `28ebf3673f`（11-30 19:41），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

精确路径用两个完整专家层缓冲轮转，常驻专家D2D复用、缺失专家才H2D，并在当前层计算时预取下一层；buffer复用、decode更换常驻槽和graph回放都有stream依赖，失败先失效buffer。**即使只卸载一层也多占完整一层权重／scale／padding**，KV规划前计入；本revision设备配对时延、显存和准确率仍待验证，不能复用旧revision性能。

另一默认关闭路径用每verify batch共享专家候选池，保护anchor等行的原top-k、suffix只从共享池选择，减少搬运，明确是**有损路由**。单A5 DeepSeek-V4-Flash、10请求、输入65536／输出上限1024，TPOT BS1 41.53→30.13ms、BS2 69.49→47.66ms。路由核自身约12.9µs，反比native的3～4µs更慢，整机收益来自减少专家搬运。准确率来自不同A3移植栈：GSM8K97.04→96.74%、GPQA63.64持平、τ²-Bench84持平，100任务每配置各一次，不能证明A5所有任务无损。启用字段为`protected_positions`和`suffix_experts`，要求MRV2、DSpark和兼容950单设备；不能只按“不改API的offload加速”描述。

**建议：** 精确路径先复核额外缓冲预算；有损池需业务质量门槛和同机对照后再决定。 [vllm-project/vllm-ascend #22737](https://github.com/vllm-project/vllm-ascend/pull/22737) · [vllm-project/vllm-ascend #21680](https://github.com/vllm-project/vllm-ascend/pull/21680)


### Ascend缓存组合继续扩展，支持矩阵与负收益要保留

**项目／合入时间／版本：** vllm-project/vllm-ascend#23422 `78eb4cfc18`（11-30 23:31）；vllm-project/vllm-ascend#23638 `257777323b`（11-30 20:39）；vllm-project/vllm-ascend#23704 `3a58e9ab4f`（11-30 19:43）；vllm-project/vllm-ascend#19212 `756daab0c1`（11-30 20:34）；vllm-project/vllm-ascend#23463 `ce44721713`（11-30 21:08），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

HiSparse＋AscendStore首次支持PCP>1的Host Source／NPU Indexer分片恢复，但限单node同置P/D、DCP1、PP1、关闭KVPP、MemCache host_tcp、非layerwise等，FULL图被拒绝。它不能与同日Mooncake layerwise PCP＋KVPP支持合并成任意组合。后者仅非hybrid MLA／SFA、同步load、P/D的TP／PP／PCP相同；一台8-NPU A5、GLM-5.3 W4A4C8、TP4×PCP2、并发32、131K输入且90%共享前缀、单输出，对比local APC，池复用吞吐0.4185对0.4501req/s（-7.02%）、TTFT67.87对63.13s（+7.50%）。这是新能力，当前对照**没有性能优势**，且benchmark精确commit未披露。

HiSparse unequal P/D TP仅解除MemFabric Pull约束，最终head没重跑早期含其他布局改动的两节点结果。Mooncake V2 SFA Host KV另限A3、LIM＋Copy-SFA、BF16主KV、Pull并用fail策略，借用已有Host/hot-tail缓冲、bounded HBM staging且landing排空后才报完成。GLM5.3 DFlash2／MTP layerwise MemCache补FULL图及缺load时的Mamba align copy；这些接口可共存的事实不足以推出所有交叉组合已验收。

**建议：** 深入读各自支持矩阵；按目标拓扑验证命中、失败回退和真实TTFT，暂不因功能合入推定收益。 [vllm-project/vllm-ascend #23422](https://github.com/vllm-project/vllm-ascend/pull/23422) · [vllm-project/vllm-ascend #23638](https://github.com/vllm-project/vllm-ascend/pull/23638) · [vllm-project/vllm-ascend #23704](https://github.com/vllm-project/vllm-ascend/pull/23704) · [vllm-project/vllm-ascend #19212](https://github.com/vllm-project/vllm-ascend/pull/19212) · [vllm-project/vllm-ascend #23463](https://github.com/vllm-project/vllm-ascend/pull/23463)


### Ascend修复KV错误丢报、空PCP分片和稀疏尾可见性

**项目／合入时间／版本：** vllm-project/vllm-ascend#19683 `e454c7b37a`（11-30 23:30）；vllm-project/vllm-ascend#23597 `34874a4c87`（11-30 23:08）；vllm-project/vllm-ascend#22669 `e09a7d8a0d`（11-30 19:28）；vllm-project/vllm-ascend#23439 `1351fcd9b0`（11-30 20:48）；vllm-project/vllm-ascend#21582 `009b01a450`（11-30 11:00），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

KV池两处同步load失败原先不持共享锁写invalid集合，可能恰落在reader复制与clear之间而永久丢报；统一走持锁helper，让调度器收到未恢复块。PCP空rank仍参与KV gather和更新，但actual token0时清零输出并跳过PA／FIA，修复batch-invariant eager失败。QSA保留512个已选完整四词元组、用residual模式表达1～3词元尾；union容量4096→4104，MTP复用step0尾而非按推进后位置重建，writeback按实际byte数避免越界。

QuaRot草稿对齐加入带形状检查的常规文件回退与去重warning，修复metadata缺rotation map时近零接受却静默跳过；缺文件仍warning并跳过，不是强制修复导出工件。EncoderOnlyAttentionSpec的causal标志改为group-local，避免bidirectional Qwen3.5在NPU上被误执行为因果；普通causal生成不受此缺陷触发。

**建议：** 对应缓存、PCP、QSA、旋转量化或双向模型用户优先审读修复；关注静默质量错误。 [vllm-project/vllm-ascend #19683](https://github.com/vllm-project/vllm-ascend/pull/19683) · [vllm-project/vllm-ascend #23597](https://github.com/vllm-project/vllm-ascend/pull/23597) · [vllm-project/vllm-ascend #22669](https://github.com/vllm-project/vllm-ascend/pull/22669) · [vllm-project/vllm-ascend #23439](https://github.com/vllm-project/vllm-ascend/pull/23439) · [vllm-project/vllm-ascend #21582](https://github.com/vllm-project/vllm-ascend/pull/21582)


### Ascend压缩准备与循环状态优化保留硬件门槛，草稿热更测试被暂时撤下

**项目／合入时间／版本：** vllm-project/vllm-ascend#21655 `cef19bad25`（11-30 17:41）；vllm-project/vllm-ascend#22723 `97354ef999`（11-30 11:08）；vllm-project/vllm-ascend#23022 `fdfe8b5329`（11-30 19:35）；vllm-project/vllm-ascend#21430 `2448321915`（12-01 01:14）；vllm-project/vllm-ascend#21281 `96cfda1d20`（11-30 14:30）；vllm-project/vllm-ascend#23389 `5dd3fc0b2c`（11-30 16:08）；vllm-project/vllm-ascend#23831 `95ed4c3943`（11-30 14:47），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

A2／A3／A5支持的BF16、128维头recurrent GDN融合gate、beta与QK归一化；不适用的prefill／fallback和>8状态窗仍外部预处理。FP32 gate-bias派生buffer在成功reload／权重交易后原址刷新，避免图读旧bias。QSA准备融合恢复并使位置metadata运行时化，减少token数引起的JIT特化；Qwen3.8在PCP1、manager块可整分512时改成每LIv2页128压缩key，主QSA仍128词元页，两个geometry不能混算。

MRV2把num_computed_tokens D2H提前至RecoverSSM commit前，允许commit与下一步输入准备重叠，作者A5 Qwen GDN＋MTP并发72报告约24→30TPS，但未给完整模型／长度口径，仅作线索。GLM DFlash2在符合条件950DT上允许device-length FlashAttn进ACL图；DSpark先SP分片再HC展开削减临时张量，算子收益不等于整服务收益。更正昨日热更覆盖：#23831已因合入后CI失败临时skip全部DeepSeek draft HCCL测试，**不是修好热更，也不证明#20205已验收**。

**建议：** 按具体架构／依赖版本核融合门槛，优先跟踪热更失败复原；不要把跳过CI写成稳定性修复。 [vllm-project/vllm-ascend #21655](https://github.com/vllm-project/vllm-ascend/pull/21655) · [vllm-project/vllm-ascend #22723](https://github.com/vllm-project/vllm-ascend/pull/22723) · [vllm-project/vllm-ascend #23022](https://github.com/vllm-project/vllm-ascend/pull/23022) · [vllm-project/vllm-ascend #21430](https://github.com/vllm-project/vllm-ascend/pull/21430) · [vllm-project/vllm-ascend #21281](https://github.com/vllm-project/vllm-ascend/pull/21281) · [vllm-project/vllm-ascend #23389](https://github.com/vllm-project/vllm-ascend/pull/23389) · [vllm-project/vllm-ascend #23831](https://github.com/vllm-project/vllm-ascend/pull/23831)


### AITER与FlyDSL集中修复大专家寻址和跨wave异步复用错误

**项目／合入时间／版本：** ROCm/aiter#8297 `81e98d7a3a`（12-01 01:24）；ROCm/aiter#8550 `31bd852b75`（11-30 14:37）；ROCm/aiter#7949 `3486e43ba2`（11-30 16:01）；ROCm/aiter#8647 `4c8bf8fd7e`（11-30 11:27）；ROCm/aiter#7509 `fa69a39e53`（11-30 22:12）；ROCm/aiter#8190 `f8f16f59f6`（12-01 06:14）；ROCm/aiter#8737 `4349c99ced`（11-30 17:23）；ROCm/aiter#8897 `8cc7c6d43e`（11-30 19:35）；ROCm/FlyDSL#1492 `faa98ddddd`（11-30 10:30）；ROCm/FlyDSL#1502 `998ca3d07b`（11-30 10:28）；ROCm/FlyDSL#1496 `3d3439381e`（11-30 10:28），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

MXFP4专家张量超过4GiB时改用每专家64位buffer base，避免32位resource跨界；MI355X、Kimi-K3.1、PP8×TP1的600道GSM8K三样本，默认a16w4从0.165恢复0.980，A4W4从0.023到0.978。只证明特定寻址缺陷被修，不能把量化模式全体视为正确。其他修复分别针对stage1 A LDS-DMA未等完、tile128 FP8 route-out两个fragment写同一scale字节、fused QK RMSNorm多行复用LDS缺barrier、gfx942 OPUS跨wave竞态。

gfx950 MXFP4 MQA logits通过避开一个packed指令形式缓解并发GEMM触发的错误，作者有最小ISA现象但本轮未独立确认硬件归因；gfx1250 LDS→TDM可见性改为scratch冲突flush workaround，根因仍假设、首个编译器修复版未知。FP8 hd128 FMHA只替换四个`.co`二进制，API返回无源码patch，本文不把作者反汇编解释当自行验证源码。FlyDSL另修IPC handle必须基于真实allocator段base而非tensor storage base，以及HTI refill前排空LDS读、block_k32 swizzle不越行。

**建议：** 相关生产低精度路径优先评估修复；长时间并发重放、>4GiB专家及偏置分配器布局都应纳入验证。 [ROCm/aiter #8297](https://github.com/ROCm/aiter/pull/8297) · [ROCm/aiter #8550](https://github.com/ROCm/aiter/pull/8550) · [ROCm/aiter #7949](https://github.com/ROCm/aiter/pull/7949) · [ROCm/aiter #8647](https://github.com/ROCm/aiter/pull/8647) · [ROCm/aiter #7509](https://github.com/ROCm/aiter/pull/7509) · [ROCm/aiter #8190](https://github.com/ROCm/aiter/pull/8190) · [ROCm/aiter #8737](https://github.com/ROCm/aiter/pull/8737) · [ROCm/aiter #8897](https://github.com/ROCm/aiter/pull/8897) · [ROCm/FlyDSL #1492](https://github.com/ROCm/FlyDSL/pull/1492) · [ROCm/FlyDSL #1502](https://github.com/ROCm/FlyDSL/pull/1502) · [ROCm/FlyDSL #1496](https://github.com/ROCm/FlyDSL/pull/1496)


### AITER融合QKV前端缩短单层时间；调优还需固定编译器版本

**项目／合入时间／版本：** ROCm/aiter#8607 `d86af2d844`（11-30 11:03）；ROCm/aiter#8678 `eaac683dc1`（11-30 11:06）；ROCm/aiter#6740 `f461ae8baa`（12-01 03:47）；ROCm/aiter#6765 `f53a7d5060`（12-01 02:56）；ROCm/aiter#7455 `057d81840b`（12-01 06:51），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

MiniMax-M3.1 TP4、hidden6144→2560的前端将MXFP8 QKV GEMM、QK／index归一化、部分RoPE、NVFP4 K/V／index-K插入合成一op：1～64行一次launch，65～128行split-K两次。MI355X、已合#8472、图重放ABAB、8组轮换权重、30次中位数，1行13.77→9.85µs，128行18.94→17.29µs；没有隔离整机A/B，ATOM wiring另查。gfx1250 GEMM／MoE启动器正式经过FlyDSLAotCache，原先prebuild虽生成了缓存，运行并不一定消费。

另两项调参有明确触发条件：gfx950 a16w16 M≤8在某些Triton3.8 wheel上因寄存器溢出慢3.3～8.1倍，修默认桶及16个shape配置，不能把特定wheel退化当硬件普遍性能；gfx942 BF16 unified-attention的最小tile1→32，修page1逐KV词元循环，同时约束尾部页表index，shuffled cache仍按page大小。稀疏mask→LUT按行宽选择128～2048块减少串行cumsum，声明的1.5～5倍是fill核、全call仅1.1～1.75倍。

**建议：** 深入阅读融合和wheel敏感调参；固定编译器、缓存热度、KV布局后考虑复现。 [ROCm/aiter #8607](https://github.com/ROCm/aiter/pull/8607) · [ROCm/aiter #8678](https://github.com/ROCm/aiter/pull/8678) · [ROCm/aiter #6740](https://github.com/ROCm/aiter/pull/6740) · [ROCm/aiter #6765](https://github.com/ROCm/aiter/pull/6765) · [ROCm/aiter #7455](https://github.com/ROCm/aiter/pull/7455)


### cuDNN Frontend补Hopper GDN与KDA精度，MoE流式调度仍属实验

**项目／合入时间／版本：** NVIDIA/cudnn-frontend#2539 `4ace1b6f49`（12-01 07:10）；NVIDIA/cudnn-frontend#2482 `aa0608c822`（12-01 05:43）；NVIDIA/cudnn-frontend#2510 `58cddbd994`（12-01 02:48）；NVIDIA/cudnn-frontend#2473 `48a9c96ef8`（12-01 02:31）；NVIDIA/cudnn-frontend#2810 `402cae50c6`（12-01 03:15）；NVIDIA/cudnn-frontend#2898 `3114757577`（12-01 03:13）；NVIDIA/cudnn-frontend#2907 `0b3ac21456`（12-01 02:59）；NVIDIA/cudnn-frontend#2915 `eb50f02c26`（12-01 02:58）；NVIDIA/cudnn-frontend#2930 `a542834d3a`（12-01 02:57），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

SM90 GDN复用KDA CUDA核的scalar-gate变体，并在Hopper启发式优先选择。KDA反向让`Q_gᵀdO`在并入state gradient前保持FP32，避免可表示的1+2^-10先落BF16后与-1相消成0；BT64局部梯度用直接adjoint solve和高／残差BF16系数减小抵消误差。CP原生FP32 span summary直接从单位转移与零值注入演化，替代两次普通BF16-MMA状态probe相减；这改变的是摘要产生精度，不只是输出buffer变FP32。

MoE forward新增默认关闭的输入／输出readiness信号调度，让独立producer／GEMM／consumer核可并行；wgrad支持opt-in atomic-counter claim。必须由真实producer发布release、GEMM acquire后配合async proxy fence，不能只打开调度参数就获得通信重叠。多CTA动态scheduler末次claim释放前leader不得退出；空token K-major wgrad需仍产零dW；BF16 dGLU重算activation的row×N改64位，避免2^31元素后越界。新引擎、精度修复和实验调度不应合并成一个无条件加速宣称。

**建议：** Hopper线性注意力优先审精度与状态摘要；实验流式MoE仅考虑定向原型验证，暂无整模型收益。 [NVIDIA/cudnn-frontend #2539](https://github.com/NVIDIA/cudnn-frontend/pull/2539) · [NVIDIA/cudnn-frontend #2482](https://github.com/NVIDIA/cudnn-frontend/pull/2482) · [NVIDIA/cudnn-frontend #2510](https://github.com/NVIDIA/cudnn-frontend/pull/2510) · [NVIDIA/cudnn-frontend #2473](https://github.com/NVIDIA/cudnn-frontend/pull/2473) · [NVIDIA/cudnn-frontend #2810](https://github.com/NVIDIA/cudnn-frontend/pull/2810) · [NVIDIA/cudnn-frontend #2898](https://github.com/NVIDIA/cudnn-frontend/pull/2898) · [NVIDIA/cudnn-frontend #2907](https://github.com/NVIDIA/cudnn-frontend/pull/2907) · [NVIDIA/cudnn-frontend #2915](https://github.com/NVIDIA/cudnn-frontend/pull/2915) · [NVIDIA/cudnn-frontend #2930](https://github.com/NVIDIA/cudnn-frontend/pull/2930)


### 缓存预算、投机状态提交和RPC终止路径补齐正确性

**项目／合入时间／版本：** NVIDIA/TensorRT-LLM#22952 `f214e39c99`（11-30 22:03）；NVIDIA/TensorRT-LLM#19936 `7c84ba8c63`（11-30 23:03）；NVIDIA/TensorRT-LLM#22760 `fc21268e4e`（11-30 18:03）；NVIDIA/TensorRT-LLM#23041 `f4047ac436`（11-30 15:03）；NVIDIA/TensorRT-LLM#22690 `278e8eda7e`（12-01 01:33），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

TensorRT-LLM KVCacheManagerV2二分不能遇第一个fit就返回；改继续找最大可用quota，4×GB300 GLM5.3Flash的KV59.1／78.8GB不足分配恢复到78.69～78.79／78.81GB，但不是同等额外显存缩减。native HF预取还改看host与最紧cgroup（含祖先／memory.high）余量最小值，避免容器被宿主空闲值误导。

投机接受统一经cache manager的两阶段事件提交base／aux状态，保留不同worker的既有时间点；修Qwen PLE失败步候选残留，但原先未支持的模式未被自动补齐。DFlash2采样verify改调用当前logits-edit／accepted-token API，避免遗留旧hook造成崩溃或绕过限制。RPC／Ray engine loop崩溃后先发布已完成响应，再让pending／late请求各得一个终止错误，解决永久挂起；RPC无法确认client读到错误，健康检查和其他PostprocWorker失效窗口仍另查。

**建议：** 缓存紧张、混合投机状态和RPC部署优先审读，逐条核失败场景而非只升级版本号。 [NVIDIA/TensorRT-LLM #22952](https://github.com/NVIDIA/TensorRT-LLM/pull/22952) · [NVIDIA/TensorRT-LLM #19936](https://github.com/NVIDIA/TensorRT-LLM/pull/19936) · [NVIDIA/TensorRT-LLM #22760](https://github.com/NVIDIA/TensorRT-LLM/pull/22760) · [NVIDIA/TensorRT-LLM #23041](https://github.com/NVIDIA/TensorRT-LLM/pull/23041) · [NVIDIA/TensorRT-LLM #22690](https://github.com/NVIDIA/TensorRT-LLM/pull/22690)


### GPU异步同步与量化边界继续收紧，部分修复尚无整核设备实证

**项目／合入时间／版本：** NVIDIA/TensorRT-LLM#21852 `1d96a9e0d2`（12-01 04:03）；NVIDIA/TensorRT-LLM#22713 `86c6a821aa`（11-30 14:13）；NVIDIA/TensorRT-LLM#21846 `8819e32f1b`（11-30 14:13）；NVIDIA/TensorRT-LLM#22715 `f6587c348f`（12-01 00:03）；NVIDIA/TensorRT-LLM#20104 `b5127b0d2b`（11-30 18:43）；triton-lang/triton#12962 `d3a3f6b734`（12-01 03:46）；triton-lang/triton#12789 `743d20c1b5`（12-01 03:21）；triton-lang/triton#12813 `d820b15433`（12-01 02:03）；NVIDIA/TransformerEngine#3912 `02954047d2`（12-01 07:34），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

TensorRT-LLM split-KV／split-K DSMEM邮箱改cluster-scope relaxed wait＋受限shared acquire fence，代替不覆盖peer CTA的CTA-scope等待；TMEM释放必须等所有消费warp读完，GLM5.2 TEP4还需先结束phase0再发phase1释放。相应PR部分只编译／检查IR、未观察当前硬件错误，不能写成“设备错误已复现并消失”。两输入RMSNorm另加shared初始化barrier并修单warp时第二行未归一化。

Triton TMA scratch复用key纳入layout，避免相同shape／dtype不同layout错误共用；NVWS在barrier teardown前由producer等待最后异步GET，对GB200 ConSan错误有前后对照。AMD浮点窄化不支持的舍入改报编译错误，并拒绝会误编译的组合。TE grouped MXFP8 dbias／swizzled-scale要求每成员行数128对齐，其他路径放宽至32但tail chunk不得跨成员；不要靠总张量对齐替代成员对齐。

**建议：** 内核／编译器团队深入阅读作用域和缓冲生命周期，按对应路径补设备复测；区分规范修正与已观察错误。 [NVIDIA/TensorRT-LLM #21852](https://github.com/NVIDIA/TensorRT-LLM/pull/21852) · [NVIDIA/TensorRT-LLM #22713](https://github.com/NVIDIA/TensorRT-LLM/pull/22713) · [NVIDIA/TensorRT-LLM #21846](https://github.com/NVIDIA/TensorRT-LLM/pull/21846) · [NVIDIA/TensorRT-LLM #22715](https://github.com/NVIDIA/TensorRT-LLM/pull/22715) · [NVIDIA/TensorRT-LLM #20104](https://github.com/NVIDIA/TensorRT-LLM/pull/20104) · [triton-lang/triton #12962](https://github.com/triton-lang/triton/pull/12962) · [triton-lang/triton #12789](https://github.com/triton-lang/triton/pull/12789) · [triton-lang/triton #12813](https://github.com/triton-lang/triton/pull/12813) · [NVIDIA/TransformerEngine #3912](https://github.com/NVIDIA/TransformerEngine/pull/3912)


### ATOM稀疏BF16 prefill改走decode核，最终修订与历史对照不能混用

**项目／合入时间／版本：** ROCm/ATOM#3778 `552c22159a`（11-30 13:31），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

gfx950／gfx942的无DCP BF16稀疏prefill用带工作计划的`mla_decode_fwd`代替ASM prefill，整行计划固定batch-invariant归约顺序；显式传`num_kv_splits`避免误选会忽略work plan、且>4GiB有错误的split-KV路径，同时传有效work buffer与page geometry。`ATOM_MLA_PAGE_SIZE`必须1，因为indexer输出token slot而不是page id；短步通过`has_partials`避免不必要stage2。最终代码无条件传此新参数，必须包含[AITER #8661](https://github.com/ROCm/aiter/pull/8661)（`69753cf7f`），否则首次稀疏prefill就报unexpected keyword；>4GiB正确性另依赖[AITER #6223](https://github.com/ROCm/aiter/pull/6223)，不能只更新ATOM。源路径见`attention_mla.py`与`attentions/aiter_mla.py`的稀疏metadata构建。

MI355X、BF16 KV、无DCP、64K冷prompt，最终rebase后仅GLM5.3Flash TP4重跑，TTFT2.47／2.46→2.11／2.10秒；GLM5.2 TP4约-33%、TP8约-40%及Kimi TP8约-15%的行来自更早revision。MI300X整行版曾让64K缓存＋64新token慢4.2%，后补has_partials才回到噪声内。普通GSM8K提示最长1396小于index_topk2048，计数构建确认0个sparse batch，所以普通GSM8K通过不能证明这条稀疏prefill路径；作者另强制触发测试。工作计划缺失的其他decode调用仍有>4GiB地址／batch相关错误，明确不在本修复范围。

**建议：** 深入阅读计划与caller契约；以真实长prompt和>4GiB KV复现，不能把旧revision最优数字当最终整栈收益。 [ROCm/ATOM #3778](https://github.com/ROCm/ATOM/pull/3778)

<a id="topic-7"></a>
## 评估与可靠性

<a id="model-project-iris"></a>
### Project Iris：350K激活探针、28.7B分类器与人工会话集一起开放，低开销须计额外GPU

**机构／日期／版本：Reflection；11月30日对外发布；ICP `81a61d9327c4`、ICG `dea61b9be1cf`、ISE `b71e22313d57`，Apache-2.0；ICP报告2611.37857v1于11月27日提交。建议安全监控与推理服务团队深入阅读。** ICP读取Beam第26层前残差，64特征＋128状态minGRU逐词元打分，349,697参数；其有状态记忆区别于每个输出片段独立读文本。超过百万chunk训练标签由LLM judge产生，在验证无害trace误报率至多5%设阈值下，有害测试chunk检出93.1%，Kimi K3文本监控72.7%；trace阈值、chunk检出不是同一分母。[固定ICP卡](https://huggingface.co/reflection/Iris-Cyber-Probe/blob/81a61d9327c48e03ce5b385a115f1ca3c067f84e/README.md) · [原报告](https://arxiv.org/html/2611.37857v1)

SGLang64并发“吞吐只降0.6%”使用独立第五张打分GPU、基线四张；图按两次20分钟均值，误差线是范围而非置信区间，不能称等硬件几乎免费。共享GPU有另一吞吐／首词元代价。权重探针仅适配Beam，非任意模型插拔；sigmoid非校准概率，录制攻击回放也不证明对自适应攻击的防御。ICG另为18层MoE、28.7B总／3.2B激活、单H100，14类别双头同时评分最终请求／回复；仅英语文本验证。ISE为1,500人工英语会话、15类别、四层由无害到有害的控制强度，数据用于评估而非训练；不得因文件split名train就用它调阈值。公开版本可不同于内部版本，采用前固定政策、语言、误报预算和判断粒度；测试误报、自适应攻击与跨数据集边界见[ICP论文评估条目](#paper-icp-evaluation)。[实际硬件条件](https://reflection.ai/blog/iris-cyber-probe) · [固定ICG卡](https://huggingface.co/reflection/Iris-Content-Guard/blob/dea61b9be1cf3a32bbb6a9b7d9685810d58051e1/README.md) · [ISE发布与设计](https://reflection.ai/blog/iris-safety-evaluations)

### Reflection能力移除负结果：生成不出不等于知识消失，精度转换也会抹掉更新

**机构／日期／版本：Reflection；11月30日官方实验复盘，网页快照；未把它写成新发布的防御模型。建议开放权重安全与模型编辑团队深入阅读。** 目标是删除危险能力、抵抗微调／去拒绝攻击、保留邻近能力；在普通事实、导演名与Perl功能实验中，直接问答失效后，换成候选识别仍能找出真答案。事实decoy实验只在候选含正确答案时90.8%对原96.2%，不是任意开放式问答恢复；生成与识别有不同题集，不能把差距全归为防御效果。[原始实验／限制](https://reflection.ai/blog/selective-capability-removal)

更强全层编辑导致Perl执行通过率突然坍塌，邻近Bash／Python也受损；答案词元似然下降不足以可靠预测程序功能是否消失。FP32中可见的小unlearning／恢复更新，转BF16后可一起消失，参数／特征定位未改善移除与附带伤害的权衡。作者因此只得出本轮所测后处理遗忘不能单独支撑安全论证；它不证明一切未来遗忘方法不可能，也未直接建立真实化生风险去除能力。实际采用应同时看生成、识别、功能执行、权重精度与恢复攻击成本。[数值边界与附录证据](https://reflection.ai/blog/selective-capability-removal)

<a id="paper-2611-37957"></a>
### MultiVerse：跨harness工具任务中，询问缺失信息仍是主要失败面（补录）

**版本／原始提交时间：**2611.37957v1：2026-11-27T18:59:57Z。

35模拟服务／809工具，396验证任务分单轮、多轮、指令跟随及组合，12模型×5harness×3次共71280尝试，每次最多320模型调用。最高模型-harness均值70.0%，最强开放权重组合52.4%；29.5%多轮尝试未问用户就结束，缺失信息不能靠多搜工具补出。

端到端harness相对bare等权平均仅-0.05个百分点，但具体模型／任务有大幅正负变化；同配置重跑21.7%结局不同，跨harness24.7%，所以某题反转不能直接认定稳定互补。开放模型经OpenRouter不同量化、bare与端用户harness指令放置也不同；不是纯模型内在排名或一套harness通吃的证据。 [§3–5；Fig.3–7；Appendix E/F；Table 10](https://arxiv.org/html/2611.37957v1)

<a id="paper-2611-37936"></a>
### 权重编辑双基准：显式构造可推理，依赖看不见的数据时仍失效（补录）

**版本／原始提交时间：**2611.37936v1：2026-11-27T18:57:10Z；2611.37841v1：2026-11-27T18:03:35Z。

Bench the Weights对42个真实预训练网络注入2–3个、≤3%权重的可逆bug；CPU、25分钟／50前向、无梯度，19个模型各自provider harness下，Astra平均恢复丢失性能80%，并非网络准确率80%；最佳Astra约30–31题达到75%恢复。两种子及42题不足做稳定微小排名，更多时间可显著改变结果。

独立WEBench在56家族210任务／1461实例，只测GPT-6 Astra一次，整体83%，家族bootstrap95%区间75–91%；纯权重可决定的448例全过，依赖未见数据514/742。作者排除无已知解的149个miss后计算主分，若算失败则76%。两基准不在同model版本／预算上，不能合成排名；共同边界是“能读改权重”仍不保证掌握真实数据分布。 [Bench §3–5/Table 1；WEBench §2–5/Table 2；limits](https://arxiv.org/html/2611.37936v1)

<a id="paper-2611-37108"></a>
### PACE：只认证Top-K或目标资格，以顺序有效检验减少评估查询（补录）

**版本／原始提交时间：**2611.37108v1：2026-11-27T09:03:38Z。

将历史模型均分投影到候选约束锥，再对同一道新题的加权分差下注，消除共享题目难度；选择性查询跳过远离边界的模型，必要时再查。理论在独立同分布题流、同题模型分数可任意相关下给有限样本anytime错误控制，正gap时终止。

395模型已有逐题分数、六旧Open LLM Leaderboard任务，每次抽15模型、Top5、100成对重采样流，选择PACE比带retirement的RankCS少35.5–38.4%总模型查询。**这是对已存分数有放回模拟查询**，不是在线付费API省费实录。边界近乎平分仍可需百万题；不能把顺序有效误读为不受数据分布漂移影响。 [§3–7；§6.4；Figures 4–6；Appendix C](https://arxiv.org/html/2611.37108v1)

<a id="paper-2611-35912"></a>
### SWAP：可用同服务高低effort配对认证，但未通过不是已证作弊（补录）

**版本／原始提交时间：**2611.35912v1：2026-11-26T11:03:57Z。

随机顺序向同中转服务提交同题的付费高effort与低effort，若被同样降级，两响应应可交换；e-process随对次积累证据，限制任意停止时误认证率。27模型中20可审、11供应商，受控honest全通过、降级组误认证3.7%；有7个模型因高低档质量差太小或探针太贵无法审。

七匿名中转6家至少一模型没通过，但**无证据在预算内拒绝可交换性≠证明中转作弊**，低effort被升级也会不通过。最少7对／$0.001属于特定Hy4配置，Opus5.5例$3.70；协议需足够稳定的档位质量差及满足可交换假设。本轮只读作者实验，没有调用付费API。 [§3–5；Tables 2–5；§5.2 auditable boundary](https://arxiv.org/html/2611.35912v1)

<a id="paper-icp-evaluation"></a>
### ICP：读取部署模型激活做流式网络滥用检测，低开销仍额外占GPU（补录）

**版本／原始提交时间：**2611.37857v1：2026-11-27T18:12:13Z。

Project Iris的开放模型／数据范围见[模型工件条目](#model-project-iris)，运行时集成见[工程条目](#engineering-project-iris)；此处仅补充论文的评估口径。

固定validation阈值后，主test有害chunk召回93.1%，良性trace误报实际5.44%（目标5%）；不是test误报被硬保证≤5%。低开销数字及额外GPU成本由模型／工程条目统一说明。

孤立CyberSecEval请求的低误报区，三个文本LLM判分器反而更优；Shade结果是重放对原Beam的成功攻击，攻击者没有ICP反馈，并非对部署ICP自适应攻击。大部分标签仍靠自动judge，分布外误报和模型专属激活依赖需保留。 [§3–4；Table 2/3/4；§4.5 serving；Appendix B/E](https://arxiv.org/html/2611.37857v1)

<a id="paper-2611-36888"></a>
### DSArena：完整数据分析的真人偏好与LLM judge偏好并不相同（补录）

**版本／原始提交时间：**2611.36888v1：2026-11-27T04:39:53Z。

统一LAMBDA框架下，779用户提交任务／数据，2038个盲A/B投票覆盖12模型；Bradley–Terry榜单是用户对完整分析产物的偏好，不等于统计结论正确性。500对与三种LLM judge比较，真人选择图更多／页更多报告的比例分别比judge均值高13.0／11.3个百分点，judge更偏重工具次数和产物数。

更长运行、更多图表与获胜相关，即使控制模型也不能推出“故意多画图就提高真实分析质量”；用户自选任务、四个月不同时段／模型和非独立用户投票限制比较。适合补真人验收维度，不能代替客观执行与数值校验。 [§3–5；preference regressions/judge comparison；limitations](https://arxiv.org/html/2611.36888v1)

<a id="paper-2611-37759"></a>
### 人类引导的月长autoresearch：本地评分器比新模型更像关键控制点（补录）

**版本／原始提交时间：**2611.37759v1：2026-11-27T17:00:53Z。

34天Virtual Cell Challenge，Praxist-RA允许人持续解释官方反馈及修改harness／本地proxy，冻结骨干模型。47次正式提交，官方validation0.1041→0.2342、123/1458；盲test0.2199、102/807，总估算$7703（GPU4040、LLM3663）。proxy与官方相关从0.24到约0.8，不能把自评分升高直接当真实进展。

这是单次有人类和开发者持续干预的研究campaign；“解释反馈比提方法更有效”来自消息编码与事件追踪，没有随机因果对照。预算和排名不能外推无人自主科研能力，也非模型参数递归自训练。可迁移的工作方式是保留稀缺真实评估、持续校准proxy与记账，而非单凭代理奖励扩算力。 [§2–5；47-submission Appendix J；cost breakdown/human steering limitations](https://arxiv.org/html/2611.37759v1)

### 服务指标更正：ITL是记录的流块间隔，不能无条件等于TPOT

**项目／合入时间／版本：** NVIDIA/TensorRT-LLM#22314 `d83bbc1470`（12-01 07:13），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

TensorRT-LLM八处文档改为按**实际记录interval数**计算平均ITL，每个interval等权；TPOT按成功流式请求分别计算再等权平均，且需测得TTFT及至少两个输出token。MTP／stream_interval可把多个token合成一块，空块和最终metadata也会改变记录，只有一token一interval且端点一致时两者才相等。非流式请求TPOT为N/A；本次只改文档，不改benchmark实现。作者源提取CPU例中，分组token时ITL30ms而TPOT6.6667ms，说明错误口径足以扭曲投机优化结论。

**建议：** 评估与压测团队优先核指标定义，历史不同流块策略成绩需先统一端点再比较。 [NVIDIA/TensorRT-LLM #22314](https://github.com/NVIDIA/TensorRT-LLM/pull/22314)


### mlxcel公开融合负结果与量化专家容量代价

**项目／合入时间／版本：** lablup/mlxcel#3595 `3fa2c9f71b`（11-30 21:51）；lablup/mlxcel#3588 `abd81b0f72`（11-30 20:16）；lablup/mlxcel#3589 `94e451ef32`（11-30 21:38），时间为上海时区；均为已合入源码，不能据此推定稳定包已含改动。

CUDA fused add＋RMSNorm仍默认关闭。GB10、图开启、六checkpoint、CLI B1及server B1／4、prompt128／2048，36个cell token一致，但多轮复核四个B1 cell仍慢0.19%～0.31%，19个cell峰值内存多2.8～58MiB；原因未确定，1-element输入开销只是猜测，不能当根因。不是“核更快所以默认开”。

XLA量化MoE默认保留packed ui32＋scale／bias，在图内只解量化选中decode专家，Nemotron3 Nano30B的加载由117.6GiB降到23.8GB；但B1仅3.54对MLX eager7.40tok/s，微型fixture也可从1034降到800，prefill仍分块masked-dense。CUDA expert router还修signed min返回-1的错误；真实模型token-exact在第5位有BF16零margin tie分歧，不能写逐位等价。HIP路径未完成验证。另一PR把采样history隔离到每请求行，防批量投机罚项跨请求污染；没有新增Apple吞吐主张。

**建议：** 深入读负结果与容量／性能取舍；能装下和更快是不同验收条件。 [lablup/mlxcel #3595](https://github.com/lablup/mlxcel/pull/3595) · [lablup/mlxcel #3588](https://github.com/lablup/mlxcel/pull/3588) · [lablup/mlxcel #3589](https://github.com/lablup/mlxcel/pull/3589)

<a id="coverage"></a>
## 覆盖、补录与续查

实际检查涵盖模型厂商／研究机构官方研究、Hugging Face模型及数据工件、arXiv与会议入口、工业开源默认分支／release／PR，以及GPU／NPU／TPU硬件软件栈；中英文主题检索补充固定名单。**以下是选择性技术筛选，未达到全来源完整语义覆盖。** 官网传输成功、目录分页完整、候选价值审查和设备独立复现是不同状态。

**模型与工件：** 模型方向实际检查157个官网／研究／评估／发现入口：HTTP200共135、403共8、404共10、超时／网络4；其中17个200仅为不足50字动态壳，不能计正文覆盖。HF组织补齐sources清单与昨日补充命名空间后共200组织、模型／数据集400组、404页，目录请求均成功；初始187组织对昨日目录差分357条，补充14个组织查询的候选单列，不能把所有时间戳修改当新发布。主窗全站创建目录模型4,546条／23页、数据集1,992条／10页，分别查到01:57:04和02:12:12 UTC，覆盖主窗起点；这只完成创建目录，不覆盖全站旧仓修订或所有语义长尾。

本轮打开54个固定工件仓的API／历史／模型卡／配置／许可请求，实际缺失项保留404/401；另读取Olmicro65页、Clipstral56页、Jev13页、Metis34页原报告和Docling/ICP/Granite网页全文相关段落。GitHub连接器用于QwenAudio、Olmicro、OpenETA、Iris、AutoFA固定元数据；Clipstral仓重定向被工具拒后，改由HF随权重推理实现及官方报告取证。实际执行8组中英文网页检索／原始页面打开，完整工具结果已存web*.json；未把二手榜单或alphaXiv自动概述当报告。Clipstral先得到HTML伪PDF，已检查魔数并从页面实际PDF资源URL取得56页原稿。Sage七模态manifest／特征元数据／各两监督行实际读出，共14行，不是训练或设备复测。

交付36个稳定工件／版本事件、21个分析组，19个主条目加两个短补录；全为ready_for_parent_merge，子任务未改全局state、日报或wiki，未宣称已发布。各来源区间、访问时间、失败与原始结果位置见ledger.json（973记录），未完成项见backlog.json；继承队列见inherited-backlog.json。仍保留动态官网、CogACT2文档许可、OpenETA新报告／评测版本、Olmicro精确stage2/3数据、Jev完整评估配方、Skill-Venus内部训练数据和全球语义长尾等缺口；没有独立训练、设备压测或付费API试验。

**论文与学术来源：** 论文／预训练／架构／后训练／评估本轮保存124条原始来源检查和5批实际中英文网页搜索。十个arXiv分类`new?show=2000`均传输完整，真实公告日期均为11月30日，去重1733个base ID；标题相关且未在既往日报按base识别的530候选只是发现队列，不是完成语义覆盖。请求精确lastUpdatedDate主窗／回溯窗时，响应明确改写为submittedDate：主窗0、回溯窗221篇（11/27 02:24:05–18:59:57UTC）。零返回不能关闭修订窗或证明无新研究。无过滤、按updated排序的宽Atom重试恢复2000条（全站匹配523701条），范围11/24 17:50:11–11/27 18:59:57UTC；未把该2000页当全站枚举。

固定v1原文40篇尝试：39个HTML传输完整，RiRoPE其中虽闭合但从表1标题后丢尾，补36页PDF；另37511 HTML404补40页PDF。28篇论文形成26组分析，全部在读者正文标题标补录，原始日期是版本提交时间，未证明精确首公开时刻；另一篇Maco-RL重读后发现11/28同版已详报而排除，11篇正文已打开但关键语义未审完，分别留表。加上11/30 17:00UTC明确主窗的NVIDIA后训练教程，合计27组29事件。PocketRL与RTAQ另通过GitHub插件固定commit及打开4份关键代码，正文留机制对应；RiRoPE链接仓库404，其余论文未作完整实现审计。

正式来源方面，PMLR首页、ACL首页和HF11/30／12/1页面可读；后两HF响应字节相同，不凭日期路径推断新列表。ACL EMNLP大卷两次200传输均超时截断（目标7759397字节），仍未闭目录；OpenReview ICLR2027／TMLR API均403，TMLR HTML200不等价notes版本分页已覆盖。中英文搜索同时发现主论文与正式来源旧文，未把搜索索引日期当论文发布时间。

持续待办：当前合并标题／版本语义队列778条，当前替换版本待核596条，继承论文相关backlog308条全部保留，集合有交集不可相加；不覆盖或删除历史784个版本待核项，也不以本次枚举关闭旧区间。全局精确版本窗及语义水位保持未完成。NVIDIA教程公开companion仍Coming Soon／data404、PaPaSpec双卡主表、Unimatch前向保证、RTAQ受保护专家预算外、RoDeL按域选checkpoint、MOPA归一化指标、SWAP未认证≠作弊和PKM模型化手机吞吐等关键边界均在正文保留。

本轮未运行训练、GPU/NPU/TPU实验或付费API。只写本papers研究目录，未改wiki、日报、全局state或归档。

**开源工程：** 工程尝试65仓，默认分支目录完成64仓/74页，共1531条（主窗555）；六核心merged搜索10页/584行完整分页，搜索日期边界比精确窗宽，入正文另以merged_at核对。release公开目录65页，64仓达到回溯点，不能证明旧正文修订/可变nightly历史完整。91份PR metadata、92页changed-file patches（含Iris211文件三页）、6个固定PyTorch主分支commit；正文62组87事件，固定来源及边界已核；各条精确统计见summary.json。剩余1008条候选待语义核查，203普通维护仅标题筛除；历史缺口全部保留。THUDM/slime、torchtitan当前默认分支主窗无新提交，已报道回溯项不重复。无设备/训练/测速任务。GitHub连接器为主，另做8条实际网页问题查询，LMSYS Iris正文web open失败后curl200完整读取。Megatron8719、Transformers51115正文/patch冲突按最终代码解决；SGLang54109仍open、54001仅docs合入。

**硬件软件协同：** 30仓32页默认提交目录，1,011条重叠提交、455条主窗；30个release目录均读到回溯边界。125份PR原文及完整changed-file清单、4份固定Neuron组件文档；71个官网入口64个完整HTTP200。MLCommons、沐曦英文入口、Hyperloom及两篇昇腾技术页等访问失败，二进制内核没有可读源码patch；668条非例行候选尚待价值裁决，121条仅按标题排除维护，不能以目录成功关闭旧语义区间。CANN包映射、libtpu、动态正文及历史队列保留。

**模型与工件的补录／排除说明：**

- **ZwZ2新底座工件。** 11月30日公开`ZwZ2-27B-Qwen3.8@9bc0f2dd8b14`及GGUF，沿用旧ZwZ2约20K样本／GRPO方法；当前卡未给这份新底座的独立质量表，不把旧Qwen3.6或3.5成绩归给它。BF16卡许可元数据缺失，需按随权重许可及底座条款核；GGUF卡声明Apache-2.0不能自动补齐源仓声明。[固定卡](https://huggingface.co/inclusionAI/ZwZ2-27B-Qwen3.8/blob/9bc0f2dd8b14ed19f3192dd841b5e4306db8d8c0/README.md)
- **OmniEVIE严格单核重测。** 12月1日00:37:51 UTC卡`5a23e3fef7af`将1M／5M记录三阶段查询54.2／120.2ms改成55.0／104.9ms，N1=5,000、N2=1,000；1M略慢、5M较快，属于统一重测，不归为模型或索引算法新加速。未独立复测；硬件／编译等条件仍依原实现协议。[新固定卡](https://huggingface.co/tencent/OmniEVIE-4B/blob/5a23e3fef7af4c5938bb181eb5c6fbc7bf17e7b2/README.md)
- **CogACT2工件证据未闭合。** 新RoboDojo仓固定`793584137932`可见权重、config.yaml与norm_config.json，README／config.json／LICENSE仍404；论文新证据由论文方向负责，不把模型目录枚举写成完整文档／许可／复现链已交付。
- **未纳为技术进展。** RedHatAI大批历史量化仓、Thinking Machines链接修订、Sana素材、稳定扩散NPU包小修和旧SA-MoD目录变更，没有核出值得重复报的机制；KT Mi:dm K3.0 Pro在10月29日官方促销已列Preview，11月30日检索“新发布”不当首次可用。GenFocal为气候建模、微软Vermeer／机器人追踪等非本轮LLM主线，不用题外数量补充日报。

**开源工程的补录／排除说明：**

工程尝试65仓，默认分支目录完成64仓/74页，共1531条（主窗555）；六核心merged搜索10页/584行完整分页，搜索日期边界比精确窗宽，入正文另以merged_at核对。release公开目录65页，64仓达到回溯点，不能证明旧正文修订/可变nightly历史完整。91份PR metadata、92页changed-file patches（含Iris211文件三页）、6个固定PyTorch主分支commit；正文62组87事件，固定来源及边界已核；各条精确统计见summary.json。剩余1008条候选待语义核查，203普通维护仅标题筛除；历史缺口全部保留。THUDM/slime、torchtitan当前默认分支主窗无新提交，已报道回溯项不重复。无设备/训练/测速任务。GitHub连接器为主，另做8条实际网页问题查询，LMSYS Iris正文web open失败后curl200完整读取。Megatron8719、Transformers51115正文/patch冲突按最终代码解决；SGLang54109仍open、54001仅docs合入。

**日期与更正。** 回溯及更早工作的原始日期／版本均保留；论文提交、公告目录出现、工件发布、修订与本轮发现不是同一时间。旧论文补漏不冒充本日首发；旧模型有新报告、权重、代码或统一重测时，仅收本轮增量。同一Iris工作由模型条目说明交付与评估、工程条目说明预览接入，论文只保留评估边界，避免重复计算成果。未检出可收录变化不等于某厂商未发布。本轮修正文档口径、过时PR描述与源码冲突、热更测试被skip的状态；没有静默改写历史日报。

**持久化。** 本轮原始响应、固定证据、来源检查、稳定事件与未审候选保存于本地`.monitor/research-2026-12-01/`；`.monitor/state.json`分别维护本地归档和远端同步。完整语义水位仍为空，全部继承缺口保留；下轮从2026-12-01 09:03:42（上海时间）续扫并再回溯72小时，继续未审队列。新文件若同步失败会保留待上传记录，不重复生成另一份正文。本次仅向指定`tracker/llm-training-daily`维护日报及日期索引，不修改知识库wiki。
