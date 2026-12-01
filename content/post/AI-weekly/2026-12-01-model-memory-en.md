---
title: "How Many Streets Does a Language Model Know?"
description: "We took away the map tools and asked eight model configurations to fix 60 addresses that speech recognition got wrong."
date: "2026-12-01T00:00:00+08:00"
draft: false
categories:
- AI
tags:
- language models
- model memory
ShowToc: true
cover:
  image: "https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/20261201-model-memory-cover.jpg"
  alt: "An American town at dusk, with one brightly lit main road running through a network of residential streets"
---

[中文版]({{< relref "2026-12-01-model-memory.md" >}})

A small experiment on model size and how finely models remember things.

## The case we kept coming back to

Here's a fire dispatch call from Knox County, Tennessee, as transcribed by speech recognition:

> Engine 234, be en route to East Country Road at Hazel Park. Allergic reaction. They're pulled over in the Exxon parking lot, a gray minivan.

Our system has to put calls like this on a map. The trouble is, Knox County has neither an East Country Road nor a Hazel Park. Both names came out wrong. The actual location was **East Emory Road and Tazewell Pike**, and there really is an Exxon at that intersection.

In production, an agent with map tools fixes these addresses. It runs an OpenAI flagship model I'll call Sol. When I checked the logs, its very first search was `Exxon "East Emory" "Tazewell"`. Both names were already in the query before the map tool returned a thing.

We wanted to switch to a much cheaper model, so we spent four rounds adding tools. It could find names that sound alike, list major roads in the area, and check whether two roads intersect. It took those tools and searched the misheard transcript eight times before giving up.

I kept wondering how Sol came up with Tazewell Pike. Did it piece the name together from the clues, or did it already know the road?

## The experiment: Take all the tools away

We gave the model the radio channel, the full transcript, and the address extracted from it, exactly as the agent saw them. We turned off the tools and asked: Did the transcription get the address wrong? What should it be?

We picked 60 calls. Sol had located all of them with tools, and the correct street names never appeared in the input. With the tools off, the model had to come up with those names itself. We asked each model three times per case.

| Model (no tools) | First guess right | All three right | Median reasoning tokens |
|---|---:|---:|---:|
| GPT-6.1 Sol, low | 50 / 60 | 47 | 103 |
| GPT-6.1 Terra, low | 38 | 33 | 156 |
| GPT-6 Sol, low | 36 | 28 | 206 |
| GPT-6 Sol, off | 27 | 17 | 0 |
| GPT-6 Luna, high | 20 | 11 | 1,595 |
| GPT-6 Luna, low | 15 | 7 | 365 |
| GLM-5.3-Flash, high | 11 | 4 | 552 |
| GPT-6 Luna, off | 1 | 0 | 0 |

Sol, Terra, and Luna are OpenAI's three tiers, from most to least expensive. GLM-5.3-Flash was the cheaper model we'd originally hoped to use in place of Sol.

We picked cases Sol had already solved with tools, so the sample favors it. The table answers a narrower question: on this particular set of hard cases, what can each model still do once the tools are gone? Higher-tier and newer models generally did better on these cases.

On the Hazel Park case, Sol answered “East Emory Road and Tazewell Pike” all three times, using just 140 reasoning tokens. Luna and GLM could usually come up with East Emory Road. Neither ever named Tazewell Pike, and Terra didn't get the intersection either.

The tiny streets surprised me more. Castano Court in Litchfield Park, Arizona. Mantana Drive in Spring, Texas. South Loara Street and West Lorane Way in Anaheim, California. Sol named them without looking anything up.

## Finding one: The smaller the road, the wider the gap

We used the U.S. Census Bureau's TIGER road data to give each road a rough prominence score. A road with more nodes in the network tends to be longer and more prominent. The median dispatch coverage area had around 7,000 distinct road names.

We split the correct roads by whether they ranked among the local top 300, then counted first-guess hits for each model.

| Model (no tools) | Major roads (16) | Other roads (25) |
|---|---:|---:|
| GPT-6.1 Sol, low | 16 | 18 |
| GPT-6.1 Terra, low | 13 | 14 |
| GPT-6 Sol, off | 11 | 8 |
| GPT-6 Luna, high | 9 | 5 |
| GLM-5.3-Flash, high | 5 | 4 |
| GPT-6 Luna, off | 1 | 1 |

![First-guess accuracy without tools for major roads and other roads.](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/20261201-model-memory-road-results-en.png)

Put the two groups side by side and the gap becomes obvious.

- **Major roads.** Sol got all of them, Terra got about 80%, and Luna with high reasoning got a little over half.
- **Other roads.** Sol still got about 70%, while Luna dropped to 20%.

I think of it as the resolution of a map. The smaller model can make out the main roads. Zoom in on the larger model's map and the streets inside the neighborhoods are still there.

## Finding two: More reasoning can help with recall

With reasoning off, Luna got one out of 60. These road names rarely came to it right away. Set reasoning to low and it got 15. On high it got 20.

What did that cost? Luna on high produced about 1,700 tokens and took 43 seconds per case. Sol on low produced about 210 tokens and took six seconds. Going by the medians in the table, Luna used about 15 times as many reasoning tokens and got fewer than half as many cases right. It answered correctly on all three tries in just 11 cases.

It reminds me of trying to recall a name. If you vaguely remember it, a few more seconds might do the trick. A name you've never heard is a harder proposition. From the answer alone, we can't tell what the model recalled and what it pieced together from the clues.

OpenAI made a similar observation when it released o1-mini in 2024. On non-STEM facts such as dates, biographies, and trivia, it put o1-mini roughly on par with small models like GPT-4o mini. The suggested use case was reasoning-heavy work with little need for broad world knowledge. You can be good at reasoning and still have gaps in what you know.

## How big are these models, anyway?

We couldn't find official parameter counts for these models. OpenAI stopped disclosing the counts for its flagship models starting with GPT-4. All we have here are outside estimates.

**Numbers that made it into a paper.** In late 2024, Microsoft's MEDEC medical paper listed a set of estimates in its experimental setup: about 200 billion parameters for GPT-4o, 8 billion for GPT-4o mini, 100 billion for o1-mini, 300 billion for o1-preview, 175 billion for Claude 3.5 Sonnet, and 1.76 trillion for GPT-4. A footnote says the figures came from public articles and the authors could not vouch for them. GPT-4's 1.76 trillion goes back to a 2023 rumor about eight components of 220 billion parameters each. It was never confirmed.

If those estimates are roughly right, the flagship and its mini counterpart differ by a factor of 25.

**Working backward from what the model knows.** An April 2026 preprint, *Incompressible Knowledge Probes*, starts from much the same idea as our experiment. It uses 1,400 factual questions across seven tiers of obscurity. The author fits the relationship between accuracy and parameter count on 93 open-weight models (R² = 0.91), then uses that fit to estimate the size of closed models. An early version put GPT-5.5 at about 9.7 trillion parameters.

People questioned that number pretty quickly. A LessWrong code review found problems in the scoring. After a correction, the estimate for GPT-5.5 came down to about 1.5 trillion, with a reported 90% interval running from 256 billion to 8.3 trillion. The revised paper's abstract gives prediction bands and puts its 90% prediction interval at roughly a factor of three in either direction.

On that set of open-weight models, accuracy on obscure facts really did track parameter count. With estimates for closed models spanning that much ground, I wouldn't put much weight on any single number.

**On Sol, Terra, and Luna.** We couldn't find a well-supported parameter estimate for any of them. The reports we found about a 10-trillion-parameter GPT-6 trace back to one source, and OpenAI hasn't confirmed it. One public clue is pricing. A third-party price tracker lists GPT-6 Sol at $2 per million input tokens and $10 per million output tokens, and GPT-6 Luna at $0.10 and $0.50. That's a 20-fold difference at both ends. We didn't check those prices against an official page. Pricing can't tell you parameter count, though the 20-fold gap is in the same ballpark as that old 25-fold estimate for flagship versus mini.

## How researchers explain it

### How much can one parameter hold?

Two groups have tried to measure it directly.

- Allen-Zhu and Li (ICLR 2025) trained models on synthetic biographies and found that each parameter could reliably store about **2 bits** of knowledge. At that rate, a 7-billion-parameter model could hold 14 billion bits, which by their estimate exceeds the knowledge in English Wikipedia and textbooks combined.
- Morris and colleagues (Meta, Google DeepMind, Cornell, and others, 2025) used a different method and got about **3.6 bits** per parameter.

My first thought was that this was about capacity. But how much room can a street name take up? I did a little back-of-the-envelope math. How many road names are there in the United States? One hobbyist counted roughly 2.33 million by deduplicating names within each county in the 2010 TIGER data. That's an unofficial count. Even if you need a few hundred bits for each name and location, you end up with a few hundred million bits, a small fraction of the theoretical capacity of a 7-billion-parameter model. The calculation is just to get a sense of the scale.

So why does the small model still have trouble remembering those roads? Having the capacity is one thing. Figuring out what training data makes good use of it is another.

### How often did it see the name?

Allen-Zhu and Li's two bits came with a condition. Each fact appeared about 1,000 times in training. At 100 appearances, the capacity fell to one bit per parameter.

Kandpal and colleagues (ICML 2023) studied the same issue in models trained on real data. They counted how many training documents were relevant to each question and found a strong relationship with accuracy. On the 176-billion-parameter BLOOM model, accuracy rose from 25% to over 55% as the number of relevant documents went from 10 to 10,000. Accuracy also scaled with the logarithm of the parameter count. The paper's introduction gives a sense of where that trend leads: answering rare questions well by scaling alone could take a model on the order of 10¹⁵ parameters. That's nowhere near practical.

A May 2026 preprint from Smith and colleagues combines the two factors in a formula, tested on 38 models. The chance of getting a fact right depends on both the log of the parameter count and how often the topic appears in training. In the authors' terms, frequency determines the strength of the memory signal, and model capacity determines the noise level.

That gives us a way to read our two tables.

- Major roads show up more often on the web. The signal is strong enough for a smaller model to remember some of them.
- A residential side street may only appear in a few real estate listings and local stories. A larger model may be better able to hold on to that weaker signal.
- All those road names are competing for the same capacity as everything else on the internet.

Earlier work points in the same direction. Carlini and colleagues (ICLR 2023) found that larger models and more repetitions in training led to more verbatim memorization. Lu and colleagues (2024) found that factual memory capacity scales linearly with model size. They estimated that memorizing all the facts in Wikidata would take around a trillion non-embedding parameters and 100 passes through the data.

### What about geographic knowledge?

- Gurnee and Tegmark (ICLR 2024) found approximately linear representations of latitude and longitude inside Llama-2, from places around the world down to sites within New York City.
- Godey and colleagues (2024) found geographic knowledge even in very small models. It improved steadily with size, while geographic biases from the training data persisted.
- Sun and colleagues' 18,000-question Head-to-Tail benchmark groups entities by prominence. The models have plenty of room to improve on factual knowledge, especially in the middle and tail of the distribution.

## What this means in practice

**1. A cheaper model with tools may still fall short.** We gave it a full road-name database and phonetic matching, and its overall accuracy stalled around 77%. Sol was at 87%. Much of the gap came from cases where you almost had to know the answer to know what to search for. Retrieval helps with long-tail facts, as Kandpal and colleagues suggest. You still need the model to come up with a good query.

**2. A knowledge probe gives you something to measure.** Before swapping models, ask a few obscure questions from your domain with the tools off. It's cheap. We made only 213 calls per model, and it gave us a pretty direct sense of how far down the map each model could see.

**3. Distillation can teach the search routine.** Show a small model the larger model's traces and it can learn the steps of a search. It's harder to pass along the knowledge that made the larger model think of those particular words. The small model might even pick up the habit of confidently naming a street it doesn't know. That's one way you get hallucinations.

**4. You can pay for recall separately.** If the gap is mostly in coming up with names, one option is to call a larger or mid-tier model for that step and let the cheap model do the rest. We haven't tested that yet.

## Limitations

- **Small sample.** We used 60 calls, and the road groups contained only 16 and 25 cases.
- **Selection bias.** We chose calls that Sol could locate with tools, which favors its 50 / 60 result. The comparison is most useful as a view of how the models handled this particular set of questions.
- **Automatic scoring.** We used keyword matching and checked only a subset by hand.
- **Mixed model generations.** The main Sol and Terra results use 6.1. Luna is from the 6 generation, since there was no 6.1 Luna. GPT-6.1 Sol doesn't support turning reasoning off, so that row uses GPT-6 Sol.
- **GLM's gap could have other causes.** It comes from a different company and may have seen less local U.S. information during training. We don't know its parameter count.
- **All parameter counts cited for proprietary models are outside estimates.** None of them is officially confirmed.

## References

- [Ben Abacha et al., MEDEC (Microsoft, 2024)](https://arxiv.org/abs/2412.19260)
- [The Decoder, reporting on rumored GPT-4 architecture](https://the-decoder.com/gpt-4-architecture-datasets-costs-and-more-leaked/)
- [Bojie Li, Incompressible Knowledge Probes (2026)](https://arxiv.org/abs/2604.24827)
- [Sturb and LawrenceC, Sanity-checking “Incompressible Knowledge Probes” (LessWrong, 2026)](https://www.lesswrong.com/posts/veFMEzDDyWaer2Sms/sanity-checking-incompressible-knowledge-probes)
- [Allen-Zhu and Li, Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws](https://arxiv.org/abs/2404.05405)
- [Morris et al., How Much Do Language Models Memorize?](https://arxiv.org/abs/2505.24832)
- [Kandpal et al., Large Language Models Struggle to Learn Long-Tail Knowledge](https://arxiv.org/abs/2211.08411)
- [Smith et al., Predictable Confabulations (2026)](https://arxiv.org/abs/2605.18732)
- [Lu et al., Scaling Laws for Fact Memorization of Large Language Models](https://arxiv.org/abs/2406.15720)
- [Carlini et al., Quantifying Memorization Across Neural Language Models](https://arxiv.org/abs/2202.07646)
- [Gurnee and Tegmark, Language Models Represent Space and Time](https://arxiv.org/abs/2310.02207)
- [Godey et al., On the Scaling Laws of Geographical Representation in Language Models](https://arxiv.org/abs/2402.19406)
- [Sun et al., Head-to-Tail: How Knowledgeable Are Large Language Models?](https://arxiv.org/abs/2308.10168)
- [OpenAI, o1-mini announcement (2024)](https://openai.com/index/openai-o1-mini-advancing-cost-efficient-reasoning/)
- [PricePerToken, third-party GPT-6 Luna pricing](https://pricepertoken.com/pricing-page/model/openai-gpt-6-luna)
- [The New Stack, reporting on the release of GPT-6 Sol and Luna](https://thenewstack.io/openai-gpt-6-sol-luna-release/)
- [AARoads forum, unofficial count of U.S. street names](https://www.aaroads.com/forum/index.php?msg=92794)
