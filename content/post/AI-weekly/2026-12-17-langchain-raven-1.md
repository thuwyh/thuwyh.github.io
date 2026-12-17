---
title: "从被群嘲的脚手架到自研轨迹模型：LangChain 给创业者上的一课"
description: "LangChain 刚发布自研轨迹评估模型 raven-1。回看它从 2023 年被开发者群嘲的胶水脚手架，一路转身 LangGraph、LangSmith（估值 30 亿美元）再到垂直模型的四年演进，聊聊留在牌桌上的真正价值。"
date: "2026-12-17T16:30:00+08:00"
draft: false
categories:
- AI
tags:
- AI
- LangChain
- Agent
- 创业
- 思考
ShowToc: true
cover:
  image: "https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/20261217-raven-1-cover.png"
  alt: "LangChain 发布自研轨迹评估模型 raven-1"
---

[English version]({{< relref "2026-12-17-langchain-raven-1-en.md" >}})

LangChain 刚发布了一个自研模型，叫 **raven-1**。

它不是用来跟 GPT、Claude 拼聊天的通用大模型，而是一个专门用来评估 AI Agent 运行轨迹的垂直模型（Trajectory Model）。消息出来的时候，我其实挺感慨的，不是因为这个模型本身有多颠覆，而是因为做这件事的公司是 **LangChain**。

如果你在 2023 年就开始折腾大模型应用，大概率对 LangChain 有种复杂的印象。它出现得极早，声势极大，但社区评价一直严重两极分化。说实话，我当年试过之后第一反应也是：这玩意儿封装得莫名其妙，没啥真用处。

后来行业的发展，某种程度上也确实印证了这种直觉。很多团队在跑通 Demo 后，一进生产环境就把 LangChain 拆掉了。

可魔幻的地方就在这里：就是这么一家当年天天被程序员吐槽“套壳”“过度抽象”、隔三差五就被宣布“已死”的公司，在刚刚过去的 2026 年 11 月拿下了 Alphabet 旗下 CapitalG 领投的 **3 亿美元 C 轮融资，估值做到 30 亿美元**；商业产品 LangSmith 服务了超过 7,000 家组织，早在 2025 年中 ARR 就已经突破千万美金量级；现在，它甚至顺着自家业务摸出了一个垂直模型。

把 LangChain 这四年的轨迹串起来看，我觉得它比很多顺风顺水的明星项目，都更值得开发者、尤其是创业者细细复盘。

---

## 一、当年为什么大家都嫌弃 LangChain？

时间拉回 2022 年 10 月，ChatGPT 发布前一个月。还在 Robust Intelligence 当机器学习工程师的 Harrison Chase，发现大家写大模型应用都在反复造同一堆胶水代码：拼 Prompt、调 API、接外部文档，于是顺手在 GitHub 上发了一个大约 800 行代码的 Python 包，这就是 LangChain。

赶上 ChatGPT 引爆全球，这 800 行胶水代码瞬间接住了泼天流量，2023 年 4 月就拿了 Benchmark 领投的 1000 万美元种子轮。

但蜜月期过得很快，反噬来得同样猛烈。2023 到 2024 年，如果你常逛 Hacker News 或技术社区，几乎隔几周就能看到一篇讨伐 LangChain 的热帖，最出圈的莫过于自动化测试团队 Octomind 那篇《Why we no longer use LangChain》（为什么我们不再用 LangChain）。

大家的吐槽高度一致，核心就三条：

- **过度抽象，把简单问题复杂化。** 本来十几行原生 Python 就能写完的 API 调用和字符串拼接，套上 `LLMChain`、`ConversationalRetrievalChain` 之后，出了错连报错栈都看不懂，debug 像在拆俄罗斯套娃。
- **自己造了一套没人想学的语法。** 为了解决组合问题，团队又推了一套用管道符 `|` 串起来的表达式语言 LCEL，开发者戏称“为了调个 HTTP 接口，还得先学一门专有 DSL”。
- **底层模型迭代太快，上层封装天天碎。** OpenAI 今天出 Function Calling，明天出 JSON Mode，原本需要框架帮忙硬凑的能力，模型厂商一个原生参数就解决了。LangChain 为了追变化，API 频繁破坏性更新，文档都跟不上代码。

那时候的共识几乎是板上钉钉的：**写 Demo 可以用 LangChain，上生产趁早换原生代码。** 站在纯技术审美的角度看，这个判断一点没错。

如果故事停在 2024 年初，LangChain 就是又一个“早期吃红利、后期被原生能力拍死在沙滩上”的经典反面教材。

---

## 二、留在牌桌上

真正让 LangChain 和其他早夭的脚手架拉开差距的，是团队面对批评时的反应。Harrison Chase 后来在访谈里很坦诚地承认，早期急着追风口，抽象确实设计得很糟糕。但他们没有死磕“怎样让 Chain 更好用”，而是顺着用户撞上的新墙，连续做了三次很务实的转身。

### 第一次

承认线性链条不够用，推出 LangGraph。

到了 2024 年初，行业开始从简单的问答和 RAG，往真正能循环试错、调用工具、多角色协作的 Agent 演进。这时候“链（Chain）”这种单向线性结构彻底不够用了：真实世界的 Agent 需要循环、分支、状态持久化和人工介入。

2024 年 1 月，LangChain 推出 **LangGraph**。这本质上是一次自我否定：既然大家嫌高层封装太黑盒、太死板，那就退回更底层，用**状态机和有向循环图**来编排 Agent，把控制权还给开发者。

这一步踩得很准。LangGraph 后来成了生产级 Agent 编排的事实标准之一，GitHub 星标涨到 4.6 万以上；到了 2025 年下半年，他们又顺势发布了 LangChain/LangGraph 1.0 和面向长程复杂任务的 Deep Agents 框架，把脚手架从“玩具期”硬生生拉进了“Agent 工程期”。

### 第二次

用 LangSmith 赚到真钱，而且敢于“自我解绑”。

开源框架再火，也很难直接收钱。真正决定 LangChain 生死的，是 2024 年 2 月正式全面开放（GA）的商业平台 **LangSmith**（同步拿了红杉领投的 2500 万美元 A 轮）。

LangSmith 干的事非常接地气：**可观测性、全链路追踪（Tracing）、测试评估（Eval）和线上监控。** 开发者自己手写 Python 调大模型确实不难，可一旦把 Agent 放到生产环境，非确定性的输出、十几轮的工具调用、偶发的幻觉和死循环，没有一套专门的追踪和评估工具，团队根本两眼一抹黑。

但 LangChain 做得最聪明的一个决定，是**把 LangSmith 做成了完全“框架无关（Framework-agnostic）”的产品**。

哪怕你极其讨厌 LangChain 的代码库，把它的脚手架删得一干二净，改用原生 OpenAI/Anthropic SDK 或者别的框架，你依然可以通过轻量 SDK 或 OpenTelemetry 把日志接进 LangSmith。当然，如果你恰好在用 LangChain 或 LangGraph，配两行环境变量就能零配置接入。

这招彻底化解了“生态绑定”的反感，也把早期的开源声量转化成了实打实的商业护城河：

- 2025 年中，多家媒体披露 LangChain 的 ARR 已经站上 **1200 万～1600 万美元**；
- 2025 年 10 月，IVP 领投 1.25 亿美元 B 轮，估值 **12.5 亿美元**晋升独角兽，参投方里站着 Cisco、Datadog、Databricks、ServiceNow、Workday 一票企业软件巨头；
- 2026 年 11 月，CapitalG 领投 3 亿美元 C 轮，估值来到 **30 亿美元**，付费与使用组织超过 **7,000 家**，名单里有 NVIDIA、Toyota、Salesforce、Workday，也有 Harvey、Rippling、Clay 这样的新锐 AI 原生公司，光是 Clay 一家，每个月就在 LangSmith 上跑数亿次 Agent 执行。

仔细品一下这个转折：**当年吐槽它脚手架难用的人并没有看错，但 LangChain 压根没打算靠脚手架本身收钱。** 脚手架只是入场券，真正能卖高价 SaaS 的，是生产环境里的控制平面。但其实很多时候，大家的 ego 都特别重，对自己出发时做的东西有执念，“不忘初心”往往是个褒义词。

![LangChain 的产品矩阵：开源框架只是入口，主体已全面围绕 LangSmith 展开](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/20261217-langchain-product-stack.png)

*LangChain 在 C 轮公告中公布的产品架构图：早期的开源库（langchain、langgraph、deepagents）只占左上角一隅，主体已演变为覆盖 Runtime、Improvement 与 Governance 的企业级 LangSmith 平台。图源：[LangChain Series C 官方博客](https://blog.langchain.com/series-c/)。*

### 第三次

从业务痛点里长出垂直模型 raven-1。

理解了 LangSmith 的处境，再看今天发布的 **raven-1**，一切就顺理成章了。

2025 到 2026 年，随着 Coding Agent、Research Agent 这类长程 Agent 大规模上线，LangSmith 客户遇到了一个非常具体的新麻烦：**单次运行的轨迹（Trajectory）变得极其庞大。** 一个 Agent 跑完一趟任务，中间来回几十轮工具调用、读代码、查网页、调子 Agent，日志动辄几十万 token，LangChain 自己内部甚至跑出过 **660 万 token** 的单条轨迹。

![LangChain 内部多个生产级 Agent 的单条轨迹长度分布](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/20261217-raven-1-trajectory-lengths.png)

*LangChain 内部各 Agent 的单条轨迹 token 分布（横轴为对数坐标）：像 Robin（编程）这类长程 Agent 中位数已达 186K，P90 达到 100 万 token，长尾直奔数百万。图源：[LangChain 官方博客](https://www.langchain.com/blog/raven-1-evaluating-agent-trajectories)。*

这就卡死在评估环节上了：

- 如果拿 Claude Opus 5.5 这种顶尖通用大模型去做全量在线评估，准是准，但账根本算不过来：跑 1,000 条轨迹要将近 **497 美元**，而且延迟高。结果绝大多数团队只能做极低比例的抽样，线上大量隐性翻车根本发现不了；
- 如果换便宜的小模型直接硬塞或者截断，关键报错信息往往在几百万 token 的某个角落里，一截断就漏判。

所以 LangChain 决定自己下场训一个专门“看轨迹、做判断”的模型。

![raven-1 的投影过滤模型示意图：把 23.3K token 轨迹按评估问题压缩到 1.4K token](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/20261217-raven-1-projection-model.png)

*raven-1 的核心省钱机制：先由 70M 投影模型按待评估问题（A、B）筛掉无关日志，把 23.3K token 压缩到 1.4K token 的共享视图，再交给决策模型。图源：[How we built raven-1](https://www.langchain.com/blog/how-we-built-raven-1-million-token-trajectories)。*

有意思的是，**raven-1 的技术路线非常务实，完全不是去卷通用大模型，而是极致的工程妥协**：

- **两段式漏斗架构，单卡就能跑。** 第一步是一个只有 **70M 参数**的轻量投影模型，把整条长达数百万 token 的轨迹切成 128-token 的小块，对照你要问的评估问题逐块打分，把无关噪音直接滤掉（比如把 2.3 万 token 压缩到 1,400 token 左右）；第二步才交给一个剪枝微调过的开源推理模型来做最终判断，底座正好就是我[前阵子写过]({{< relref "/post/deeplearning/2026-12-07-why-models-get-stronger-at-the-same-size.md" >}})的 **Qwen3.6-35B-A3B**，他们把原本 40 层砍掉了 8 层，专门为这个任务做了瘦身。
- **不写废话，只吐结构化结论和证据。** 它原生能吃下最高 **500 万 token** 的轨迹，一次最多同时回答 10 个结构化问题（布尔、多选、打分，附带校准概率），并且直接标出 **Evidence Spans（证据片段）**，精准指向到底哪条消息、哪次工具调用触发了这个判断，方便工程师直接跳过去 Debug。
- **把成本打到可以 100% 全量评估的水平。** 按 LangChain 公布的内部评测，raven-1 拿到了 **77.3 分**，大约是 Claude Opus 5.5（85.3 分）九成的准确率，但成本压到了大约 **1/450**，每 1,000 条轨迹只要 **1.14 美元**左右。精度少一成、价格便宜四百多倍，在线监控这笔账一下就从“只能抽查”变成了“全量兜底”。
- **边界感很强。** 作为企业级观测平台，客户最忌讳的就是“你拿我的生产日志去训自家模型”。LangChain 明确声明 raven-1 的 38.5 万条训练问答对里**没有用任何客户数据**（83% 来自 NVIDIA 开源的 Open-SWE-Traces 和 Nemotron-SFT-Agentic-v4 等公开 Agent 轨迹数据集，其余是合成与公开分类数据），同时承诺零数据留存（ZDR）。
- **延续“不绑死生态”的打法。** raven-1 既原生集成在 LangSmith 的在线评估器里，也通过 System One API 直接上线了 OpenRouter 和 Vercel AI Gateway，你甚至不需要注册 LangSmith 账号，直接调 API 就能用。

![raven-1 在准确率与成本上的帕累托前沿表现](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/20261217-raven-1-pareto.png)

*LangChain 内部 Agent 轨迹评测结果（横轴为每 1,000 条轨迹的对数成本）：raven-1 以 1.14 美元拿到 77.3 分，拿下了接近 Claude Opus 5.5 九成的准确率，成本却打了约 450 倍的折。图源：[LangChain 官方博客](https://www.langchain.com/blog/raven-1-evaluating-agent-trajectories)。*

---

## 三、总结一下

看完 LangChain 这四年，从 800 行被吐槽的胶水代码，到 LangGraph，到 LangSmith，再到今天的 raven-1，我有几个很深的感触。

**1. 留在牌桌上，本身就是一种极高价值的期权。**

技术人员很容易有一种“架构洁癖”，看到一个东西封装粗糙、没有核心壁垒、迟早会被上游吞掉，就觉得这公司没戏。我在 2023 年对 LangChain 就是这个看法。

但商业世界和写代码不一样。LangChain 早期那个不完美的开源库，帮它换来了几亿次月下载量、十几万 Star，以及最重要的：**全世界最早一批真正在生产环境折腾 AI 应用的开发者。** 这些人虽然嘴上骂着 LangChain，却把最真实的工作流痛点源源不断地喂给了这个团队。如果你因为觉得早期产品不够优雅、壁垒不够高就早早离场，你连看到后面那些真实需求的机会都没有。

**2. 真正靠谱的 Pivot，不是拍脑袋换赛道，而是从用户手里“长”出来的。**

创业圈常说 Pivot（转型），但很多团队的 Pivot 是做不下去就原地 180 度大转弯，今天做 AI 客服、明天做 AI 漫剧，每一次都要从零积累认知和客户。

LangChain 的几次转向完全不是这样，它们是一根连续的藤：

- 用户用 Chain 做复杂 Agent 撞墙了 → 长出 **LangGraph**；
- 用户把 Agent 推上线发现没法调试和监控 → 长出 **LangSmith**；
- 用户在 LangSmith 里做在线评估，撞上了百万 token 的成本墙 → 长出 **raven-1**。

每一步都是站在上一阶段攒下的客户和场景上，顺藤摸瓜。只要你离真实客户够近，下一代产品的需求往往不需要你闭门造车去发明，客户撞墙撞出来的声音自然会告诉你。

**3. 敢于自我解绑，不要在旧产品上死守阵地。**

很多工具型创业团队最容易犯的错，是把所有产品强绑定在自己最早起家的那块业务上，生怕用户跑了。但 LangChain 反而极其清醒：用户想删掉 LangChain 脚手架？行，LangSmith 照样兼容原生代码；用户不想被 LangSmith 平台锁死？行，raven-1 直接挂上 OpenRouter，单卖 API。

这种克制其实很反人性，但极有效：**与其和用户的技术选型较劲，不如把收费站修在他们绕不开的真痛点上。**

**4. 应用层和基础设施公司，终局未必只是“套壳”。**

以前大家总担心，没有千亿美金买卡训练基座模型，创业公司永远只能给 OpenAI、Anthropic 打工。raven-1 算是一个很漂亮的样本：在开源基座（像 Qwen3.6-35B-A3B 这样的高效 MoE 模型）足够好用的今天，懂垂直场景、懂系统约束的团队，完全可以围绕自己最核心的商业瓶颈，用“小模型预筛 + 开源模型裁剪微调”的工程组合，做出在特定指标上把通用旗舰模型成本打穿几百倍的专用模型。

这不靠豪赌 AGI，靠的是对业务账本的透彻理解。

---

回头想想，AI 这波浪潮才走了三四年，技术栈几乎每半年就洗一次牌。2023 年大家都以为 Prompt 工程是护城河，2024 年都在卷 RAG，2025 年全面转向 Agent，2026 年开始拼长程 Harness、可观测性和轨迹评估。

没有人能站在起点就精准预测三年后的终局。LangChain 的故事最打动我的地方，恰恰在于它**并不完美**：它犯过所有早期创业项目会犯的错，也挨过社区最毒的打，但它没有死在原地，也没有离场，而是靠着手里攒下的用户、声量和现金流，一遍遍把牌打活。

对每一个还在 AI 里摸索的开发者和创业者来说，这或许是最实在的安慰和提醒：早期做的东西显得粗糙、甚至后来证明方向不对，真没什么丢人的。**先把东西推上牌桌，攒住真实用户，听清楚他们下一步在哪里卡壳——只要你还坐在桌子上，好牌总会发到你手里。**
