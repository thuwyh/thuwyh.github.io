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

We wanted to switch an address-finding agent in production to a cheaper model. Four rounds of tooling later, it could match street names by sound, look up local roads, and check whether two streets intersected. Then it hit a case where it searched for the same two misheard street names eight times. The model we were trying to replace got both names right in its first search.

I kept thinking about that example. If both models have the map, where does a gap like that come from?

## Two misheard street names

Here's what speech recognition made of a fire dispatch call in Knox County, Tennessee:

> Engine 234, be en route to East Country Road at Hazel Park. Allergic reaction. They're pulled over in the Exxon parking lot, a gray minivan.

Our job was to put that call on a map. Knox County has neither an East Country Road nor a Hazel Park. The intersection was **East Emory Road and Tazewell Pike**. There really is an Exxon there.

We were running an OpenAI flagship model in production. I'll call it Sol. When I went back through the logs, its first query was `Exxon "East Emory" "Tazewell"`. It had both names before the map tool returned anything. I can see how you might get from East Country to East Emory by sound. How do you get from Hazel Park to Tazewell Pike?

## Take away the map and ask again

We gave each model the radio channel, the full transcript, and the misheard address. Then we turned off the tools and asked for the correct address.

We picked 60 cases from production. Sol had found the right location with tools in all 60, and the correct street names never appeared in the input. We asked each model configuration three times per case, scored the answers with keyword matching, and spot-checked some by hand.

| Model | First answer correct | All three correct | Median reasoning tokens |
|---|---:|---:|---:|
| GPT-6.1 Sol, low | 50 / 60 | 47 / 60 | 103 |
| GPT-6.1 Terra, low | 38 / 60 | 33 / 60 | 156 |
| GPT-6 Sol, low | 36 / 60 | 28 / 60 | 206 |
| GPT-6 Sol, off | 27 / 60 | 17 / 60 | 0 |
| GPT-6 Luna, high | 20 / 60 | 11 / 60 | 1,595 |
| GPT-6 Luna, low | 15 / 60 | 7 / 60 | 365 |
| GLM-5.3-Flash, high | 11 / 60 | 4 / 60 | 552 |
| GPT-6 Luna, off | 1 / 60 | 0 / 60 | 0 |

On the Hazel Park case, Sol named the correct intersection all three times. Luna and GLM sometimes came up with East Emory Road. Neither ever came up with Tazewell Pike. Terra missed the intersection too.

A few other cases surprised me more. Castano Court is a small street in Litchfield Park, Arizona. Mantana Drive is in Spring, Texas. Sol came up with both on its own. I'd need to have a map open for either of those.

The way we picked the cases matters. We started with calls that Sol had already located with tools, so the sample favors Sol. The table answers a narrower question: on these hard cases where Sol succeeded in production, what can each model still do once you take the tools away?

## The side streets go first

Using the U.S. Census Bureau's TIGER road network, we ranked local street names by the number of network nodes on each road. More nodes generally mean a longer road. We used the top 300 as a rough definition of a major road. Forty-one cases went into this split.

![First-answer accuracy without tools. GPT-6.1 Sol at low effort got 16 of 16 major roads and 18 of 25 other roads. GPT-6 Luna at high effort got 9 of 16 and 5 of 25, respectively.](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/20261201-model-memory-road-results-en.png)

Look at GPT-6.1 Sol and Luna on high. Sol got every major road, and Luna still got more than half. Of the other roads, Sol got 18 and Luna got five. When you switch models, the first things to disappear from the map are the streets inside the neighborhoods.

Does giving Luna more time help? Yes. With reasoning off, it got one case right. On low it got 15, and on high it got 20. At that point it was using about 15 times as many reasoning tokens per case as GPT-6.1 Sol on low, going by the medians, and still getting far fewer cases right.

I think of it as trying to remember a name. If it sounds vaguely familiar, a little more time might get you there. From the final answer alone, though, we can't tell which street names the model had memorized and which ones it pieced together from the clues.

## How often does a model see a side street?

My first thought was that this was about capacity. But how much room can a street name take up?

Allen-Zhu and Li trained models on synthetic biographies. In their setup, one parameter could store about two bits of factual knowledge. The number comes from a controlled experiment, so I wouldn't use it to estimate a production model's storage. It did get me thinking about a simpler problem. Even if there's room for the street name, it has to show up in training somewhere. [Knowledge capacity study](https://arxiv.org/abs/2404.05405)

Kandpal and colleagues counted relevant documents in the training data. The more documents they found for a factual question, the more likely a model was to answer it correctly. Larger models did better on long-tail facts, but closing the gap by adding parameters alone gets expensive when relevant documents are scarce. Think of all the places a main road might get mentioned online, then think of a street with a dozen houses. That could help explain what we saw. We don't have the training data to check how many times any of these models saw Tazewell Pike. [Long-tail knowledge study](https://arxiv.org/abs/2211.08411)

We don't have reliable public parameter counts for Sol, Terra, or Luna either. One study fit a relationship between obscure-fact accuracy and parameter count across 93 open-weight models, with an R² of 0.91, then used it to estimate the size of closed models. Even so, its revised 90% prediction interval spans roughly a factor of three in either direction. I'm happy using obscure questions to see how much a model knows about my own domain. I'd be a lot less confident using them to guess how many parameters it has. [Incompressible Knowledge Probes](https://arxiv.org/abs/2604.24827)

## Pay for the first guess

Back to the model swap. The cheaper model had a road database, phonetic matching, and an intersection checker. Our overall accuracy still stalled around 77%, compared with 87% for Sol. Looking back at those eight searches, the question I care about is this: after the first seven searches came up empty, why was the eighth still using the same wrong name?

Here's what I'd try next. Ask the larger model for a few possible street names on the hardest calls. Then hand the rest to the cheaper model: look up the roads, check that they intersect, and find the gas station nearby. We'd have to run it to find out how much of the gap it closes. At least we wouldn't be paying for the larger model at every step.

Next time I swap a model, I'll pull a batch of failures like these and ask it the same questions with the tools off. See which names it comes up with on its own. Then decide whether it needs another tool or a different model before the first search.
