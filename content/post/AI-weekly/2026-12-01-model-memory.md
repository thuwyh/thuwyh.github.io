---
title: "大模型的脑子里装着多少条街？"
description: "我们拿掉地图工具，让八种模型配置猜 60 个被语音识别听错的地址。"
date: "2026-12-01T00:00:00+08:00"
draft: false
categories:
- AI
tags:
- 大语言模型
- 模型记忆
ShowToc: true
cover:
  image: "https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/20261201-model-memory-cover.jpg"
  alt: "夜幕下的美国小镇，一条明亮的主干道穿过住宅区的支路"
---

[English version]({{< relref "2026-12-01-model-memory-en.md" >}})

一次关于模型大小和记忆粒度的小实验

## 一道让我们想了很久的题

美国田纳西州 Knox County 的消防电台有这么一段调度。语音识别转出来是这样的：

> Engine 234, be en route to East Country Road at Hazel Park. Allergic reaction. They're pulled over in the Exxon parking lot, a gray minivan.

我们的系统要把这类事件钉到地图上。问题是，Knox County 找不到 East Country Road，也找不到 Hazel Park。两个路名都听错了。实际位置是 **East Emory Road 和 Tazewell Pike 的路口**，那里确实有一家 Exxon 加油站。

线上是个带地图工具的 agent，用的是 OpenAI 的旗舰档模型，下面叫它 Sol。我翻了一下日志，它第一次搜的就是 `Exxon "East Emory" "Tazewell"`。地图还没返回，两个路名就已经写在查询里了。

我们想换个便宜得多的模型，前后给它补了四轮工具，包括按读音找路名、列出当地主干道、查两条路相不相交。工具都有了，它还是拿着听错的原文搜了八遍，最后放弃了。

我一直想知道，Sol 到底是怎么想到 Tazewell Pike 的？是顺着线索推出来的，还是它本来就记得？

## 实验：把工具全部拿走

我们把电台频道、对话全文和抽出来的错误地址原样给模型，关掉所有工具，就问它一句：这个地址是不是听错了？应该是什么？

我们挑了 60 个事件。这些事件里，带工具的 Sol 最终都找对了位置。输入里没出现正确路名，关掉工具以后，模型得自己想。每个模型每题问三次。

|模型（都不给工具）|第一猜就对|三次都对|思考 token（中位数）|
|---|---|---|---|
|GPT-6.1 Sol，低思考|50 / 60|47|103|
|GPT-6.1 Terra，低思考|38|33|156|
|GPT-6 Sol，低思考|36|28|206|
|GPT-6 Sol，关闭思考|27|17|0|
|GPT-6 Luna，高思考|20|11|1,595|
|GPT-6 Luna，低思考|15|7|365|
|GLM-5.3-Flash，高思考|11|4|552|
|GPT-6 Luna，关闭思考|1|0|0|

Sol、Terra、Luna 是 OpenAI 从贵到便宜的三档。GLM-5.3-Flash 是我们原本想用来替换 Sol 的便宜模型。

这批题是从带工具的 Sol 做对的案例里挑的，选题本身就对它有利。这张表主要看的是：线上 Sol 已经找对的这批难题，拿掉工具以后，各模型还剩多少本事？在这批题里，档位更高、版本更新的模型总体上答得更好。

Hazel Park 那道题，Sol 三次都直接回答 "East Emory Road and Tazewell Pike"，只用了 140 个思考 token。Luna 和 GLM 多数时候能想到 East Emory Road，但没有一次说出 Tazewell Pike；中档的 Terra 在这道题上也没答出来。

更意外的是那些很小的街道。亚利桑那州 Litchfield Park 的 Castano Court、得州 Spring 的 Mantana Drive、加州 Anaheim 的 South Loara Street 和 West Lorane Way，Sol 都是不查任何东西直接说出来的。

## 发现一：记忆是按路的大小分层的

我们用美国人口普查局的 TIGER 路网数据给每条路算了一个"知名度"：一条路在路网里占的节点越多，说明它越长、越主要。每个电台覆盖的区域里，路名的中位数大约是 7,000 条。

把正确答案按"是不是当地前 300 名的主干道"分成两组，再看每个模型第一猜的命中数：

|模型（不给工具）|主干道（16 条）|其余的路（25 条）|
|---|---|---|
|GPT-6.1 Sol，低思考|16|18|
|GPT-6.1 Terra，低思考|13|14|
|GPT-6 Sol，关闭思考|11|8|
|GPT-6 Luna，高思考|9|5|
|GLM-5.3-Flash，高思考|5|4|
|GPT-6 Luna，关闭思考|1|1|

![无工具时各模型在主干道和其余道路上的首次命中率。](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/20261201-model-memory-road-results.png)

把两组放在一起看，差距就出来了。

- **主干道**：最大的模型全部记得，中档记得八成，最小的模型开足思考能想起一半多。
- **其余的路**：最大的模型还能说出七成，最小的模型只剩两成。

我更愿意把这个差别理解成地图的精度。小模型手上的地图大致能看到主干道。到了大模型那里，放大还能看见住宅区的小巷。

## 发现二：思考能帮人回想，但不能无中生有

Luna 关闭思考时 60 题只对 1 题，说明这些路名基本不在它"张口就来"的记忆里。打开思考后升到 15 题，开到高档升到 20 题。

代价是什么？高思考的 Luna 每题要输出约 1,700 个 token、花 43 秒；低思考的 Sol 每题约 210 个 token、6 秒。按表里的中位数算，Luna 花了 Sol 大约十五倍的思考 token，答对的题还不到一半。三次都答对的只有 11 题。

我想到的是平时回想一个名字。你隐约记得，多给自己几秒，说不定就想起来了。压根没听过的名字就难办了。当然，光看答案，我们没法判断模型到底想起了什么，又是从线索里拼出了什么。

OpenAI 自己也说过类似的话。2024 年发布小型推理模型 o1-mini 时，官方写的是：它在日期、人物生平、冷知识这类非理工科事实上的水平"和 GPT-4o mini 这样的小模型相当"，适合"需要推理但不需要广博世界知识"的应用。推理能力和知识量是两件可以分开的事。

## 这些模型到底有多大？

这几个模型到底有多少参数？我们没找到官方数字。OpenAI 从 GPT-4 开始就没再公开这些旗舰模型的参数量，下面能找到的都只是外界估计。

**来自论文的"泄露"。** 2024 年底微软一篇医学论文（MEDEC）在介绍实验设置时顺手列了一组参数量：GPT-4o 约 2,000 亿，GPT-4o-mini 约 80 亿，o1-mini 约 1,000 亿，o1-preview 约 3,000 亿，Claude 3.5 Sonnet 约 1,750 亿，GPT-4 约 1.76 万亿。论文脚注写明这些数字"只是从公开文章里搜集来的"，作者"不能担保其准确性"。GPT-4 的 1.76 万亿最早来自 2023 年的坊间传言（8 个各 2,200 亿参数的子模型），从未得到证实。

如果这组数字大致靠谱，同一家公司的旗舰和 mini 之间差了 25 倍。

**用知识量反推参数量。** 2026 年 4 月有一篇预印本（Incompressible Knowledge Probes）的思路和我们的实验几乎一样：准备 1,400 道从常见到冷僻分成 7 级的事实题，先在 93 个公开参数量的开源模型上拟合"答对率和参数量"的关系（R² = 0.91），再用这条线反推闭源模型的大小。它早期版本给出的估计是 GPT-5.5 约 9.7 万亿参数。

这个数字很快被质疑。LessWrong 上有人复查代码后发现打分有问题，修正之后 GPT-5.5 的估计掉到约 1.5 万亿，而且 90% 的置信区间从 2,560 亿一直到 8.3 万亿。论文的新版摘要只给区间、不给点估计，并写明 90% 的预测区间在上下三倍左右。

在这批开源模型里，冷知识答对率和参数量确实很相关。到了闭源模型，区间宽成这样，我就不太敢信某个具体数字了。

**关于 Sol、Terra、Luna。** 我们没有找到任何有依据的参数量估计。网上流传 GPT-6 有"10 万亿参数"的说法，检索到的报道都指向单一爆料来源，OpenAI 没有确认。唯一公开的信号是价格：第三方价格页列出的 GPT-6 Sol 是每百万 token 输入 2 美元、输出 10 美元，GPT-6 Luna 是 0.10 美元和 0.50 美元，相差 20 倍（这些价格我们没有对照官方页面核实）。价格不等于参数量，但 20 倍的价差和上面"旗舰比 mini 大 25 倍"的旧估计在同一个量级。

## 学术界怎么解释

### 一个参数能存多少东西

有两组研究直接量过这个数。

- Allen-Zhu 和 Li（ICLR 2025）用人造的"人物小传"数据训练模型，结论是每个参数稳定地存 **2 比特**知识。按这个比例，一个 70 亿参数的模型能存 140 亿比特，按他们的估计已经超过英文维基百科和教科书加起来的知识量。
- Morris 等人（Meta、Google DeepMind、康奈尔等，2025）用另一种方法量出来是每个参数约 **3.6 比特**。

我一开始以为这是个容量问题。可一条街的名字能占多少地方？我算了笔账。美国有多少路名？一位爱好者用 2010 年的 TIGER 数据数过，按县去重后大约 233 万个（非官方数字）。就算每条路连名字带位置要用几百比特，总量也只有几亿比特，是一个 70 亿参数模型理论容量的几十分之一。这是我们自己的粗算，只用来说明量级。

那为什么小模型还是记不住？模型有多少容量是一回事，训练时喂什么数据才能用好这些容量，又是另一回事。

### 不是装不下，是没见够

Allen-Zhu 和 Li 的 2 比特有一个前提：每条知识在训练中要出现大约 1,000 次。只出现 100 次时，容量就掉到每参数 1 比特。

Kandpal 等人（ICML 2023）在真实模型上量了同一件事。他们统计了每道问答题在训练语料里有多少篇相关文档，发现答对率和相关文档数强相关：对 1,760 亿参数的 BLOOM 模型，相关文档从 10 篇增加到 1 万篇，答对率从 25% 升到 55% 以上。他们还发现答对率和参数量的对数成正比，按这个趋势外推，要靠堆参数答好冷门问题，模型得做到 10 的 15 次方个参数的量级（论文引言里的数字），这在现实中不可能。

2026 年 5 月的一篇预印本（Smith 等，测了 38 个模型）把两个因素写进了一个公式：答对的概率由"参数量的对数"和"这个话题在训练数据里的出现频率"共同决定，作者的说法是，记忆的信号强度取决于概念出现的频率，噪声水平取决于模型容量。

拿这个思路回看我们的两张表，有个解释说得通。

- 主干道在网上被提到的次数多，信号强，小模型也能记住一部分。
- 住宅区的小路只出现在零星的房产页面和地方新闻里，信号弱，只有容量足够大、噪声足够低的模型才留得住。
- 路名还要和互联网上所有其他知识争夺同一份容量。

更早的研究也指向同一个方向。Carlini 等人（ICLR 2023）发现，模型容量越大、一条数据在训练集里重复的次数越多，被模型逐字记住的训练数据就越多。Lu 等人（2024）量出事实记忆的容量和模型大小成线性关系，并估计要把整个 Wikidata 的事实都记住，需要约 1 万亿（不含嵌入层）参数的模型训练 100 轮。

### 地理知识也遵循这个规律

- Gurnee 和 Tegmark（ICLR 2024）在 Llama-2 的内部表示里找到了近似线性的经纬度坐标，数据集从世界、美国一直细到纽约市内的地点。
- Godey 等人（2024）专门研究了地理知识随模型大小的变化：很小的模型里就能观察到地理知识，并且随模型变大稳定增长；但更大的模型消除不了训练数据带来的地域偏差。
- Sun 等人的 Head-to-Tail 基准（1.8 万道题）按知名度把实体分成头部、腰部、尾部，结论是现有模型对事实的掌握离完美还很远，腰部到尾部的事实尤其如此。

## 对做工程的人意味着什么

**一、便宜模型加工具，不一定能补上大模型的记忆。** 我们给便宜模型配了完整的路名库和读音匹配，它的整体正确率停在 77% 左右，Sol 是 87%。差的那一截主要就是这类"得先知道答案才知道该搜什么"的题。检索确实能缓解长尾问题（Kandpal 等人也这么建议），但前提是模型能提出对的查询。

**二、知识探测可以当作一把尺子。** 换模型之前，拿自己领域里的冷知识做一次不给工具的探测，成本很低（我们每个模型只问了 213 次），却能直接告诉你这个模型在你的领域里"地图画到了哪一级"。

**三、蒸馏传不走记忆。** 让小模型模仿大模型的操作轨迹，它学得会"怎么搜"，学不会"搜什么"。更糟的是，它可能学会大模型那种"直接报出一个路名"的语气，而它其实并不知道，这就是幻觉的来源之一。

**四、记忆可以单独买。** 既然差距集中在"想出名字"这一步，一个可行的办法是只在这一步调用一次大模型（或中档模型），其余步骤交给便宜模型。这一点我们还没有测。

## 这个实验的局限

- **样本小**：60 个事件，按路的大小分组后每组只有十几到二十几条。
- **有选择偏差**：题目是按"带工具的 Sol 最终答对了"挑出来的，所以 Sol 的 50 / 60 偏乐观。它更适合用来比较各模型在这批题上的表现。
- **自动判分**：按关键词匹配判对错，只人工抽查了一部分。
- **混了两代模型**：Sol 和 Terra 是 6.1 代，Luna 是 6 代（没有 6.1 的 Luna）。6.1 Sol 不支持关闭思考，所以"关闭思考"那一行用的是 6 代 Sol。
- **GLM 的差距不一定是大小造成的**：它来自另一家公司，训练语料里美国地方信息的比重可能本来就低。我们不知道它的参数量。
- **所有参数量都是外界猜测**，没有一个得到官方确认。

## 参考资料

- Ben Abacha 等，MEDEC（微软，2024）：[https://arxiv.org/abs/2412.19260](https://arxiv.org/abs/2412.19260)
- The Decoder 对 GPT-4 架构传言的报道：[https://the-decoder.com/gpt-4-architecture-datasets-costs-and-more-leaked/](https://the-decoder.com/gpt-4-architecture-datasets-costs-and-more-leaked/)
- Bojie Li，Incompressible Knowledge Probes（2026）：[https://arxiv.org/abs/2604.24827](https://arxiv.org/abs/2604.24827)
- Sturb、LawrenceC，Sanity-checking "Incompressible Knowledge Probes"（LessWrong，2026）：[https://www.lesswrong.com/posts/veFMEzDDyWaer2Sms/sanity-checking-incompressible-knowledge-probes](https://www.lesswrong.com/posts/veFMEzDDyWaer2Sms/sanity-checking-incompressible-knowledge-probes)
- Allen-Zhu、Li，Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws：[https://arxiv.org/abs/2404.05405](https://arxiv.org/abs/2404.05405)
- Morris 等，How much do language models memorize?：[https://arxiv.org/abs/2505.24832](https://arxiv.org/abs/2505.24832)
- Kandpal 等，Large Language Models Struggle to Learn Long-Tail Knowledge：[https://arxiv.org/abs/2211.08411](https://arxiv.org/abs/2211.08411)
- Smith 等，Predictable Confabulations（2026）：[https://arxiv.org/abs/2605.18732](https://arxiv.org/abs/2605.18732)
- Lu 等，Scaling Laws for Fact Memorization of Large Language Models：[https://arxiv.org/abs/2406.15720](https://arxiv.org/abs/2406.15720)
- Carlini 等，Quantifying Memorization Across Neural Language Models：[https://arxiv.org/abs/2202.07646](https://arxiv.org/abs/2202.07646)
- Gurnee、Tegmark，Language Models Represent Space and Time：[https://arxiv.org/abs/2310.02207](https://arxiv.org/abs/2310.02207)
- Godey 等，On the Scaling Laws of Geographical Representation in Language Models：[https://arxiv.org/abs/2402.19406](https://arxiv.org/abs/2402.19406)
- Sun 等，Head-to-Tail: How Knowledgeable are Large Language Models?：[https://arxiv.org/abs/2308.10168](https://arxiv.org/abs/2308.10168)
- OpenAI，o1-mini 发布说明（2024）：[https://openai.com/index/openai-o1-mini-advancing-cost-efficient-reasoning/](https://openai.com/index/openai-o1-mini-advancing-cost-efficient-reasoning/)
- GPT-6 Luna 第三方价格页：[https://pricepertoken.com/pricing-page/model/openai-gpt-6-luna](https://pricepertoken.com/pricing-page/model/openai-gpt-6-luna)
- The New Stack 对 GPT-6 Sol 和 Luna 发布的报道：[https://thenewstack.io/openai-gpt-6-sol-luna-release/](https://thenewstack.io/openai-gpt-6-sol-luna-release/)
- AARoads 论坛上的美国路名统计（非官方）：[https://www.aaroads.com/forum/index.php?msg=92794](https://www.aaroads.com/forum/index.php?msg=92794)
