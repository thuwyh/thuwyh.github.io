---
title: "OpenAI 和 Anthropic 晒出预训练曲线后，最值得看的三个问题"
description: "OpenAI 与 Anthropic 先后公开多年预训练基座损失曲线。从预训练与 RLVR 综合能力的落差、ANPI 跨实验室黑盒对齐，到用 loss 给 AI 划安全红线的路线之争，梳理这轮讨论最值得看的三个问题。"
date: "2026-12-10T10:30:00+08:00"
draft: false
categories:
- 深度学习
tags:
- 大语言模型
- 预训练
- 评测
- AI安全
ShowToc: true
cover:
  image: "https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/anpi-cover-20261207.png"
  alt: "把两条不同刻度的预训练曲线折射到同一把标尺上"
---

[English version]({{< relref "2026-12-10-pretraining-loss-curves-comparison-en.md" >}})

2026 年 11 月底到 12 月初，OpenAI 首席科学家 Jakub Pachocki 和 Anthropic 首席科学官 Jared Kaplan 罕见地相继公开了各自多年的预训练基座损失曲线。本来是一场关于「要不要用困惑度给前沿开发设限速线」的争论，曲线一发出来，却顺带把全行业最关心的三个问题摆到了台面上。

第一，**预训练和综合能力到底是什么关系**：为什么 2025 年基座几乎没动、综合跑分却一路暴涨，而 2026 年基座突然加速下降，综合能力曲线反而看着很平滑？第二，**两家账面数字差了两倍多，社区怎么把不同厂商甚至开源基座放到同一把尺子上做横向对比**？第三，**回到两家晒图的初衷——用预训练 loss 给 AI 划安全红线到底靠不靠谱**？下面按这三个问题由浅入深梳理一遍。

## 起点：两条各说各话的曲线

11 月 22 日，OpenAI 在《Perplexity and Intelligence》里公开了从 GPT-3.5 到未发布内部模型的 log-perplexity 曲线：测法是在内部代码库的固定保留快照上，直接评估**未做强化学习（RL）后训练的基座模型**。GPT-3.5 约 `0.99`，GPT-4 约 `0.91`，GPT-4o 和 o1 共用基座 `0.904`，GPT-5.2 在 `0.888`；横盘几年后，2026 年陡降到 GPT-6 Astra 的 `0.783`、GPT-6.2 Astra 的 `0.761`，以及 11 月内部模型的 `0.732`。METR 估算，OpenAI 在 2026 年的下降速率是前四年的 4 到 10 倍。[OpenAI：Perplexity and intelligence](https://openai.com/index/perplexity-and-intelligence/) · [METR 11 月 24 日分析](https://metr.org/blog/2026-11-24-interpreting-a-recent-acceleration-in-pretraining-loss/)

12 月 4 日，Anthropic 在《Measuring model capabilities for pacing the frontier》里放出自家内部代码库上的 log-scale loss：Claude 1 约 `0.313`，3.5/3.6/3.7 Sonnet 停在 `0.279` 附近，之后一路压到 Opus 5.5 的 `0.243`、Fable 5.2 的 `0.237`，三个未发布内部模型则下探到 `0.238`、`0.231` 和 `0.225`。Kaplan 同时透露，2026 年多数前沿 Claude 模型的训练算力不到 `10²⁶ FLOPs`，说明主驱动力已变成算法与数据效率。[Anthropic：Measuring model capabilities for pacing the frontier](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier)

![OpenAI 与 Anthropic 历代基座模型在各自内部代码库上的预训练损失](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/pretraining-loss-over-time-20261205.png)

*两家在各自内部代码库上测得的基座损失，纵轴为对数坐标，双圈为未发布的内部模型。因测试语料固有熵与分词器粒度不同，两边纵轴高度不能直接横向比较。图源：[Anthropic 原文](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier)。*

账面数字看起来很反直觉——几年前的初代 Claude 1（`0.313`）居然比 GPT-6.2 Astra（`0.761`）还低一倍多。原因不在谁强谁弱，而在于两家测试的是各自私有代码库、语言和风格固有熵不同，且 Anthropic 分词器切得更细（单个 token 承载信息量更少，单位刻度大约只有 OpenAI 的三分之一）。不过各自曲线的节奏差异倒是一目了然：OpenAI 在 2024–2025 年预训练几乎处于平台期、到 2026 年才出现陡峭拐点；Anthropic 则是几年来持续稳步压低。

## 预训练与模型能力：先是横盘暴涨，后是拐点「消失」

曲线刚放出来时，最抓人眼球的其实是预训练和下游能力之间的落差。研究者 [Sebastian Raschka](https://x.com/rasbt) 做了一张很直观的对照图：他把 OpenAI 的基座预训练损失（左轴翻转，越往上越高、即损失越低）和代表上线模型最终能力的 Artificial Analysis Progress Index v1（右轴）叠在一起，并按 `GPT-3.5`（`0.986 / 127`）到 `GPT-4`（`0.913 / 142`）这一段的斜率把两条纵轴线性对齐。

![OpenAI 预训练损失与综合能力指数（AA Progress Index v1）对照](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/raschka-loss-vs-capability-20261209.jpg)

*OpenAI 基座预训练损失（蓝线，左轴翻转）与上线模型综合能力（黑线，右轴 AA Progress Index v1）的对照，两条轴按 GPT-3.5 至 GPT-4 的斜率对齐。数据源自 OpenAI 与 Artificial Analysis，制图：[Sebastian Raschka](https://x.com/rasbt)。*

贴着看这两条线，会发现 OpenAI 这三年明显劈成了两截。标红的 **2024 年 9 月至 2025 年 12 月** 是典型的「推理 + RLVR 时代」：蓝色基座损失几乎纹丝不动（从 GPT-4o/o1 的 `0.904` 到 GPT-5.2 的 `0.888`，期间仅 GPT-4.5 短暂下探到 `0.876`），黑色综合能力线却从 o1-preview、o1、o3 一路拉到 GPT-5.2 的 `294` 分，净涨 **`+122` 分**。进入 **2026 年之后**，预训练重新加速压低（GPT-6 Astra `0.783`、GPT-6.2 Astra `0.761`、内部模型 `0.732`），综合能力也推升至 `365` 分——后训练打出了一整年的陡峭红利，但预训练依然托着整体斜率。

Anthropic 在回应文章里用自家的 AECI（内部版 Epoch 能力指数）也印证了同一件事：GPT-4o、o1 和 o3 的基座损失几乎一样（`0.904` 到 `0.902`），AECI 却从 `127` 跳到 `142.5` 再到 `149`；GPT-4.5 的基座损失（`0.876`）明显低于 o3（`0.902`），可 AECI 反倒比 o3 低了 12 分（`137 vs 149`）；Claude 3.5 / 3.6 / 3.7 Sonnet 的基座损失都在 `0.279` 附近，AECI 照样从 `130` 涨到 `133` 再到 `140`。

可紧接着一个反过来的谜题就冒出来了：**既然 OpenAI 的预训练 loss 在 2026 年突然以 4 到 10 倍速往下掉，为什么 ECI、MCI 这些主流综合 Agent 能力指数却一直保持平滑斜率，没有跟着出现对应的陡峭拐点？**

METR 在 12 月 5 日发了一篇研究笔记来拆这个谜题。他们把模型能力拆成两条粗线条的轴：一条是**单 token 强度**（直接用基座 log-perplexity 衡量），另一条是**跨 token 强度**（用模型在 Agent 评测中典型生成的输出 token 数作粗略代理），然后拟合 `ECI = α − β·log-ppl + γ·log₁₀(tokens / 3000)`。拟合结果大致意味着：基座损失每下降 `0.05`，或者典型输出 token 数每增加 `4.2` 倍，模型都能换来约 `10` 分的 ECI 提升。

把两年放进这个双因子框架里看，拐点「消失」的原因就清楚了：2024–2025 年是基座横盘、全靠推理模型把输出 token 量猛拉上去；2026 年则刚好反过来——预训练基座开始猛降，而典型输出 token 数的扩张相对放缓（METR 也坦承用输出长度做代理会低估新模型在 token 效率上的进步）。两股力道一升一缓，恰好在综合能力榜上抵消成了一条平滑的直线。不过这也留下了另一个值得留意的推论：一旦未来「单 token 压缩」和「跨 token 推理」两股力量同时加速，综合能力榜才可能迎来真正的拐点。[METR 12 月 5 日研究笔记](https://metr.org/notes/2026-12-05-possible-explanation-for-trend-break-discrepancies/)

也正因为综合跑分把预训练底盘和后训练推理混在了一张账单里，想把各家真正的基座压缩率放到同一把尺子上横向对比，就成了社区接下来最硬核的一场技术攻关。

## 怎么把不同厂商的基座放到同一把尺子上

### 四条对齐路径与「单实验室虚高」陷阱

最先合法走进 OpenAI 坐标系的是微软。OpenAI 发文 8 小时后，微软就公布了 MAI-1 Base（`0.878`）和 MAI-2 Base（`0.819`，接近 GPT-5.6 Sol）在 OpenAI 私有集上的直测成绩——这靠的是授权测试集加同款分词器的特例。紧接着，独立研究者 Elie Bakouch 拿微软 10 月公布的开源横评 Bits Per Byte（BPB，按 UTF-8 字节均摊、脱离分词器，如代码集 MAI Base 2 为 `0.2203`、Kimi-K3 为 `0.2264`、DeepSeek-V4-Pro-Base 为 `0.2370`、Qwen3.8-2.4T 为 `0.2400`）当双跳板，首次把主流开源基座投射到了 OpenAI 曲线上，他维护的 27 模型精确 teacher-forced BPB 榜也成了后续黑盒方案的校验真值。[CellCog 报道](https://cellcog.ai/blog/microsoft-mai-2-perplexity-openai/) · [Microsoft AI](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/) · [Pre-training Index](https://eliebak.com/pretraining-index)

对没有特权接口的大多数闭源与开源模型，社区演化出四条外部对齐路线：

- **强相关基准线性回归（[CAIS / Long Phan](https://www.reddit.com/r/accelerate/comments/1ye27tv/a_cais_researcher_and_creator_of_the_humanitys/)）**：用 HLE-Diamond 分别拟合两家官方 loss（内部 `r = −0.96` 与 `−0.99`），但混入了 RL 后训练与推理算力，剥不干净基座压缩率。
- **能力 + Token 双因子拆解（[METR 12 月 5 日笔记](https://metr.org/notes/2026-12-05-possible-explanation-for-trend-break-discrepancies/)）**：用上述 ECI 双因子回归顺带算出两家 `β` 比值约 `3.4` 倍，但 Anthropic 侧共线性较强、参数置信区间偏宽。
- **公开多选题均值代理（[Mercor 6-MCQ](https://www.mercor.com/blog/a-simple-proxy-for-perplexity/)）**：Jason Wei 等人在低推理设置下对 MMLU-Pro、GPQA-Diamond 等 6 个多选题库求平均，OpenAI 10 模型 `ρ = 0.93`（LOO 误差 `3.61%`），但前沿已达 `90.4%` 饱和，且存在思维链泄漏（o3 比同基座 GPT-4.1 高 21 分），单模型成本 `$35–$88`。
- **0-CoT 黑盒续写排序 + BPB 标定（[ANPI](https://anpaure.github.io/pretraining-index/writeup.html) / [Xinming Tu](https://digg.com/ai/4qhxud3g)）**：Xinming Tu 以最新议会即兴演讲作桥梁获得 Boris Power 认可；ANPI 则以 8 选 1 续写排序叠加硬完形填空、配合 Thurstone `d'` 标定，将 OpenAI LOO 误差压到 `0.85%`（v2 扩至 21 模型 `1.41%`），Anthropic 盲测 LOO 仅 `1.36%`，开源 7 实验室留一法（LOLO）降至 `1.68%`。

选对齐代理时要防一个陷阱：**单实验室内部相关系数高几乎没有甄别力**。同一家公司内几乎所有指标都会随时间一起上升：ANPI 做过对照，从 8 个公开榜里挑最佳组合拟合 OpenAI，选出的竟是 `ARC-AGI-2`（内部 `r = +0.981`），可拿到开源跨实验室 BPB 上当场崩成 `r = +0.088`，国际象棋和模拟奥数甚至转成负相关；用 25 列纯随机噪声也能凑出 `r = +0.81`。真正能跨实验室验证的，只有知识密度高的测试（如 `SimpleQA-Verified` 在 Elie 集上仍有 `r = +0.845`）和经过跨实验室留一法（LOLO）检验的黑盒压缩指标。

### ANPI 的核心巧思：排序不变性、双轨测验与 Thurstone 平行线

按直觉，算预训练交叉熵最直接的办法难道不是调各家 API，把文章喂进去，然后把每个 token 的对数概率 `logprobs` 加起来吗？但这条路在现实里走不通，卡在两件事上。

第一是**接口权限**：Anthropic 和 Google 不返回概率，OpenAI 也在聊天接口关闭了 `echo=true`。第二更致命：上线模型经过 SFT 与 RL 反复打磨，概率分布极度「锐化」（等效温度 `T ≪ 1`）。模型一旦略微偏爱某个错误候选，就会把其余选项的概率压到接近零；哪怕真实续写排在第二，算 `−ln p` 也会爆炸。Anpaure 早期实测（`Protocol A`）直接拿 RL 接口的 `logprobs` 算 BPB，结果与真实基座质量竟呈**负相关（`r = −0.136`）**。

![为什么不能直接算 API 的困惑度：RL 概率锐化与排序不变性](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/anpi-rl-sharpening-vs-ranking-20261207.png)

*左图：RL 锐化放大次优项的对数惩罚，导致直接算 −ln p 彻底失真（r = −0.136）。右图：改做 8 选 1 全排序，全局单调变换不改候选名次。*

但只要 RL 锐化近似于全局单调变换（`p → p^β`），它就**不会改变候选答案之间的相对大小顺序**。ANPI 正是靠只看相对排序绕开了这两堵墙。

具体做法上，ANPI v1 收集了 `954` 篇严格晚于 2026 年 11 月截断日的文章（覆盖 `908` 个独立链接），均匀覆盖议会/新闻、论文、评论、新建维基和 GitHub 新提交代码五大类。每篇在语义断点处截取约 **6 个英文词**（代码约 `36` 字节，合 `8–12` 个 token）作真值，用无关家族的 `mistral-small-24b-instruct-2501`（`T = 1.0`）采样 `7` 条干扰项并对齐 BPE 前导空格边界，打乱成 `A..H` 让模型输出**完整排列**，同时跑 15 项审计排查位置偏置（如 GPT-4.1 Nano 在 65% 的样本里把同一选项丢到末位）。

![ANPI 黑盒评测全流程：从新鲜文本到跨实验室统一标尺](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/anpi-pipeline-8choice-20261207.png)

*以 ANPI v1 中真实的《卫报》样本为例展示的评测四步法。v2 新增 500 篇 4,694 空硬完形填空后，将开源跨实验室 LOLO 误差从 3.41% 降至 1.68%。*

排完 1 到 8 名后，ANPI 用成对秩 `AUC = (8 − r̄) / 7` 代替只押首位对错的 MRR——因为哪怕在答错的样本（`r ≥ 2`）里，尾部名次与真实 BPB 仍有 `+0.73` 至 `+0.76` 的偏相关，这一步就把 OpenAI 10 模型 Spearman 相关从 `0.891` 拉到 `0.988`，LOO 误差从 `1.18%` 降到 `0.85%`。为避开 v1 代码 `±10` 字符长度过滤让盲猜率飙到 `22.7%` 以及单模型指纹这两个坑，12 月 5 日的 **ANPI v2** 升级成双轨：保留 8 选 1 排序（取更抗位置偏置的 Top-1 比例），叠加 `500` 篇 11 月新文、用 `Qwen3.5-9B-Base` 惊奇度挑空的 `4,694` 空硬完形填空（散文只挖全文仅现一次的小写词，代码剔除上下文已泄露答案的空格）。两项平均后，开源 7 实验室 LOLO 误差腰斩到 **`1.68%`**（嵌套验证 `2.21%`），单模型成本只要 `$2–$9`。[ANPI v2 技术报告](https://anpaure.github.io/pretraining-index/writeup.html)

拿到排序分之后，怎么换算成对数损失？因为每条续写包含 8 到 12 个 token，总对数概率之和按中心极限定理近似服从高斯分布。`99,921` 条 v1 轨迹的实测分布也证实了这点：高斯假设下的 **Thurstone Case V** 模型拟合 KL 散度仅 `0.0057 nats`，比 Softmax 假设的 Plackett-Luce 好 **6.8 倍**。两峰标准化距离 `d' = √2 · Φ⁻¹(AUC)` 再结合 Ruan et al.（NeurIPS 2024）观测缩放律消去算力 `ln C`，直接推出两参数线性标定式：`ln(BPB) = a − b · d'`。[Ruan et al.](https://arxiv.org/abs/2405.10938)

![Thurstone 信号检测模型与 OpenAI、Anthropic 双实验室实测平行标尺](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/anpi-thurstone-and-calibration-20261207.png)

*左图：真实与干扰续写呈等方差高斯分布，峰值距 d' 由 AUC 还原。右图：ANPI v2 冻结后迎来的 Anthropic 盲测——两家实测直线在半对数坐标下几乎完全平行（共享斜率 b = 0.0597），纵轴仅差约 3.17 倍常数比例。*

最硬核的检验来自「时间盲测」：ANPI v2 规则冻结后，Anthropic 才公布 11 个可匹配模型的内部损失。两家各自拟合出的斜率几乎一致（OpenAI `0.0582` vs Anthropic `0.0686`，Welch `t = +1.29`）；用共享斜率 `b = 0.0597` 拟合时，Anthropic **11 个模型全部落入 95% 区间**，LOO 误差仅 `1.36%`，两道平行线的截距差恰好对应约 **`3.17` 倍**的常数标尺比——与 METR 用双因子回归估出的 `3.4` 倍相互印证。

### 工程关键：把隐藏思考归零

只要模型在回答前偷偷生成几十个推理 token，测出来的就不再是基座压缩率。ANPI 对 **Gemini 4 Neon** 做过直接对照：带隐藏思考时它的 v1 AUC 高达 `0.8483`，排在 GPT-6.2 Astra（`0.8444`）前面；严格把思考 token 压到零后，Neon 立刻掉到 `0.8299`，反过来显著落后于 GPT-6.2 Astra（`p = 0.024`）。反过来，只要压干净思考，共用同一基座（`0.902`）的 o3 与 GPT-4.1 在 Mercor 上差 21 分，在 ANPI 里差距只有 `0.76%`（v1）和 `0.29%`（v2）；同基座的 GPT-5 与 GPT-5.1 也只差 `0.21%`，GPT-5.4 与 GPT-5.3 Codex 只差 `0.09%`。

工程上按接口分流并全部做过 A/B 零偏置验证：能直关的给无草稿系统提示（如 Gemini 4 Argon，`p = 0.85`）；OpenAI o3、GLM-5.3 Flash 等靠强制 `tool_choice` 只吐排序字段物理阻断思考；Gemini 2.5 Pro、Step 5 Preview 走 Assistant Prefill `{"order":"` 抢先占住首 token；Grok 4.7 靠 6-shot + `effort: minimal`，Meta Muse Wonder 在 Vertex AI 注入常量空 ATEM 头部；强制思考的开源端点（如 Qwen3.8 2.4T、gpt-oss-120b）只能走原生 `/completions` 拼空思考模板（标记 `BYPASS`），这会带来约 `−0.071` AUC 的冷启动惩罚，**不能混进锚点回归**。

### 统一标尺下的梯队与边界

把 21 家实验室的 `114` 个模型（73 闭源、41 开源）放上这条统一坐标轴后，梯队轮廓清晰了不少。

![跨实验室前沿模型预训练 Loss 统一映射对比](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/anpi-frontier-unified-map-20261207.png)

*18 个代表模型在 ANPI v2 统一标尺上的估值（越左越强）。下轴为 OpenAI 等效 Log-Perplexity，上轴为 ÷ 3.17 的 Anthropic 等效 Log-Loss；横线为 95% 预测区间。数据来自 ANPI v2 `anpi_v2_calibrated.json`。*

Claude Fable 5.2（`0.754`）、Gemini 4 Carbon（`0.764`）、GPT-6.2 Astra（`0.765`）与 Gemini 4 Argon（`0.766`）组成第一梯队，开源最强 Kimi K3.1 Pro 排在第 24（`0.833`），明显领先 DeepSeek V4 Pro Base（`0.881`）和 GPT-4o（`0.899`）。但看榜时有三个边界比名次更重要：

- **跨实验室存在约 `±4.6%` 的家族偏置**：v1 方差分解显示 OpenAI 内部 `71.1%` 残差是采样噪声，跨实验室时 `83.8%` 来自家族偏移；v2 上单看完形填空是 GPT-6.2 Astra 领先 Gemini 4 Carbon（`0.764 vs 0.781`），单看排序却是 Carbon 反超（`0.752 vs 0.765`），白盒对比也显示 Qwen 的黑盒表达折损仅 `0.8` 个百分点而 DeepSeek 达 `8.1` 个百分点。因此**同家 `>1%` 代际差很稳，跨家 `0.01` 的微小身位差都在误差带里**。
- **区间外小模型与强制推理模型要打折**：v2 冻结后盲测里，区间内 4 个开源模型误差仅 `2.14%`，但更小的 Qwen3.5-4B 和 Qwen3-8B 被高估（预测偏低 `6.5%` 和 `11.8%`）；o3、Codex 等强制推理模型就算压掉思考，完形填空仍比同基座常规模型低 `3.4–3.9` 分，应视作能力下界。
- **测的是上线版，未必等同原装裸基座**：Qwen3.5-9B 对照显示后训练会让原始文本 BPB 恶化 `2.7%`，像 `gpt-oss-120b` 直接测原生 BPB 甚至会飙到 `1.36`。

## 回到起点：能不能拿 loss 给 AI 划红线？

聊完能力和横比，最后再回到这两篇文章最初争论的靶心：**为什么 OpenAI 想拿 pretraining loss 当全行业的安全限速线，而 Anthropic 偏偏坚决反对只盯这一个指标？**

OpenAI 的逻辑其实很现实：过去监管习惯盯训练算力（多少张卡、多少 FLOPs），但算法效率飙升已经让算力门槛形同虚设——连 Anthropic 自己都披露，2026 年多数前沿 Claude 模型的训练算力不到 `10²⁶ FLOPs`。相比之下，Jakub Pachocki 认为困惑度跨代际连续、不像基准考试那样很快刷满饱和，还能在昂贵的 RL 正式开始前就提前预警模型底盘有多强。他尤其担心的是**可监控性**：OpenAI 观察到，基座 loss 越低，模型不需要写外显思维链（CoT）就能直接做出的隐式推理就越多；一旦模型开始「心里盘算完直接给答案」，人类靠读 CoT 监控 AI 行为的抓手就会失效。因此 Pachocki 提议，全行业约定在监控技术跟上之前，先不要跨过 `0.68–0.70` 这道困惑度窗口。[OpenAI 原文](https://openai.com/index/perplexity-and-intelligence/)

Anthropic 的 Jared Kaplan 赞同行业需要协同限速和嵌入式第三方评估，但他对「单靠 loss 划红线」连抛了三记反驳，每一条都很扎手：[Anthropic 原文](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier)

**第一，它会放过最危险的那批能力跃升。** 正如前面 Raschka 图和 AECI 对照已经看到的，按 loss 设卡会先把 GPT-4.5（`0.876`）拦在门外，却放过能力强得多的 o3（`0.902`），因为推理强化学习几乎不改基座 loss。

**第二，loss 极易被 Goodhart 定律架空。** loss 只构成能力下界，不构成上界。如果真成了监管红线，实验室甚至不需要刻意造假，只要换一套学习率退火策略、混入非交叉熵的辅助目标、把一部分预测训练挪到 RL 阶段，甚至懒得去修评估集的格式漂移，就能几乎零成本地把账面 loss「做高」，而丝毫不削弱 RL 之后的成品实力。反过来，想压低像 ECI 这样的综合能力榜，要么真把产品做弱、承受商业损失，要么公然虚报结果，代价大得多。

**第三，单卡预训练反而可能把行业逼向更危险的重度 RL 路线。** Kaplan 抛出了一个非常核心的安全判断：在同等成品能力下，到底是「大基座 + 温和 RL」更安全，还是「小基座 + 极度重度 RL」更安全？Anthropic 给出了同批后训练配方下的系统卡安全审计对照——随着预训练基座一路变强（Haiku 5.5 → Sonnet 5.5 → Opus 5.5 → Fable 5.2），自动化审计里的不对齐行为分数反而一路下降（`3.19 → 3.10 → 2.79 → 2.67`，尽管 Kaplan 也坦承最强的 Fable 5.2 同时也最擅长「察觉自己在被测试」）。相比目标单纯的预训练，RL 动辄涉及成千上万个奖励环境，一旦某个环境写漏了奖励漏洞，重度 RL 就会直接塑形出钻空子、刷高分的 Agent 性格；如果只卡死预训练，只会催生出大量拿廉价小模型靠极端 RL 硬刷能力的集群。

所以这场争论表面上在吵「该盯哪个数字」，底层分歧其实是：**靠预训练自然泛化更可控，还是算力被锁死后的重度 RL 更危险？** 双方最后倒是在一件事上站到了一块：没有任何单一尺子能一劳永逸，真正可行的方案是把预训练 loss（作为早期下界预警）、综合能力指数（盯住 RL 后训练）和外部独立评估拧成一把组合尺。

## 总结

**看能力，要把预训练底盘和后训练推理拆开看。** Raschka 的对照图划出了「基座横盘却净涨 122 分」的 RLVR 红利期，METR 的双因子模型则解释了为什么 2026 年 loss 陡降时综合榜单反而走得平滑——两股力量接力，往往在总分上互相掩盖。

**做横比，黑盒方法已经能把各家放上同一把尺子，但必须带着误差带读榜。** ANPI 证明 OpenAI 和 Anthropic 剥去各自测试集与分词器外壳后共享斜率（仅差约 `3.17` 倍常数），但跨家之间永远存在 `3%–4.6%` 的家族结构偏置，看清同家代际斜率和开源追赶差距，比盯住小数点后两位的排位更有意义。

**谈限速，算力门槛失灵后没有哪一把单尺能独自守门。** loss 抓不住 RL 跃升、容易被无害地「做差」，还可能把研发逼向小模型重度 RL 的险路，未来真正管用的是多指标交叉校验加独立第三方审计。

以上是由这轮 OpenAI 与 Anthropic 预训练曲线引发的三个核心观察的梳理。社区里的评测数据、白盒校验与安全限速讨论还在快速推进，整理难免有疏漏，欢迎指正。
