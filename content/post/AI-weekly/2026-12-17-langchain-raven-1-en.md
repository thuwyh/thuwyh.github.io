---
title: "From a Mocked Wrapper to Its Own Trajectory Model: What LangChain Teaches Builders"
description: "LangChain just shipped raven-1, an in-house trajectory evaluation model. Looking back at how a mocked 2023 glue library pivoted into LangGraph, LangSmith ($3B valuation), and now vertical models, and why staying at the table matters."
date: "2026-12-17T16:30:00+08:00"
draft: false
categories:
- AI
tags:
- AI
- LangChain
- Agents
- Startups
- Reflections
ShowToc: true
cover:
  image: "https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/20261217-raven-1-cover.png"
  alt: "LangChain releases raven-1, an in-house model for evaluating agent trajectories"
---

[中文版]({{< relref "2026-12-17-langchain-raven-1.md" >}})

LangChain just released its first in-house model, **raven-1**.

It is not a general-purpose LLM trying to compete with GPT or Claude at chat. It is a specialized **Trajectory Model** built specifically to evaluate how AI agents behave across an entire run. When the announcement dropped, it hit me harder than I expected, not because the model itself is earth-shattering, but because the company shipping it is **LangChain**.

If you started building LLM apps back in 2023, you probably have complicated feelings about LangChain. It showed up early, generated enormous noise, and split the developer community straight down the middle. Honestly, my own first impression after trying it was pretty dismissive: the abstractions felt awkward, and I could not see much real value in it.

What followed in the industry largely confirmed that instinct. Plenty of teams used LangChain to throw together a quick demo, then ripped it out the moment they moved to production.

Yet here is the plot twist. The same company that programmers routinely roasted as an "over-engineered wrapper" and declared dead every few months just raised a **$300 million Series C led by Alphabet's CapitalG at a $3 billion valuation** in November 2026. Its commercial platform, LangSmith, now serves more than 7,000 organizations and had already crossed the eight-figure ARR mark by mid-2025. And now it is building vertical models directly out of its own product bottlenecks.

Looking back at LangChain's four-year arc, I think it offers a far more useful case study for developers, and especially founders, than most smooth-sailing startup darlings.

---

## 1. Why Everyone Complained About LangChain

Rewind to October 2022, a month before ChatGPT launched. Harrison Chase, then a machine learning engineer at Robust Intelligence, noticed developers rewriting the same glue code over and over: stitching together prompts, API calls, and external documents. He published an ~800-line Python package on GitHub and called it LangChain.

When ChatGPT exploded weeks later, those 800 lines caught a historic wave of developer attention. By April 2023, Benchmark led a $10 million seed round.

The honeymoon did not last long, and the backlash was fierce. Throughout 2023 and 2024, if you spent time on Hacker News, a new post-mortem tearing into LangChain seemed to hit the front page every few weeks. The most famous was Octomind's *"Why we no longer use LangChain"*.

The complaints boiled down to three consistent points:

- **Over-abstraction that made simple things painful.** What took a dozen lines of plain Python and direct API calls became buried under `LLMChain` and `ConversationalRetrievalChain`. When something broke, digging through the stack trace felt like opening Russian nesting dolls.
- **Inventing a proprietary syntax nobody asked for.** To fix composition, the team introduced LCEL (LangChain Expression Language), chaining components with pipe operators (`|`). Developers joked that they had to learn a custom DSL just to make an HTTP call.
- **Model APIs moved faster than the wrapper could survive.** OpenAI shipped native Function Calling, then JSON Mode. Features that once needed framework hacks became single parameters overnight. Trying to keep up, LangChain pushed constant breaking changes that left its own docs perpetually behind.

The consensus hardened quickly: **use LangChain for demos, rewrite in plain code for production.** Purely from a software engineering taste perspective, that critique was spot on.

If the story had ended in early 2024, LangChain would have been another textbook cautionary tale of an early hype winner crushed by the underlying platform.

---

## 2. Staying at the Table

What separated LangChain from dozens of forgotten early frameworks was how the team responded to criticism. Harrison Chase later admitted candidly in interviews that their early abstractions, rushed out in the middle of the initial LLM gold rush, really were messy. Instead of clinging stubbornly to making linear chains prettier, the team followed the new walls their users kept hitting and executed three pragmatic pivots.

### Pivot 1: Admitting Linear Chains Were Not Enough, and Shipping LangGraph

By early 2024, the industry was shifting from single-shot Q&A and basic RAG toward agents that loop, call tools, recover from errors, and coordinate across roles. Unidirectional linear chains simply could not express that: real-world agents need cycles, branching, persistent state, and human-in-the-loop checkpoints.

In January 2024, LangChain launched **LangGraph**. At its core, this was an act of self-correction. If developers hated rigid, black-box high-level wrappers, give them a lower-level runtime built on **state machines and cyclic graphs** and hand control back to the engineer.

The bet paid off. LangGraph grew into one of the de facto standards for stateful agent orchestration, passing 46,000 GitHub stars. In the second half of 2025, the team followed up with LangChain/LangGraph 1.0 and Deep Agents for long-horizon tasks, pulling their open-source stack out of the toy era and into serious agent engineering.

### Pivot 2: Monetizing with LangSmith, and Daring to Unbundle

No matter how popular an open-source library gets, turning GitHub stars into revenue is notoriously hard. The move that truly decided LangChain's fate came in February 2024, when **LangSmith** reached general availability alongside a $25 million Series A led by Sequoia.

LangSmith tackled a deeply unglamorous, unavoidable production problem: **observability, tracing, evaluation, and live monitoring.** Writing raw Python to call an LLM is easy. Running non-deterministic agents in production across a dozen tool calls, silent hallucinations, and infinite loops without proper tracing and evals leaves any engineering team flying blind.

The smartest decision LangChain made was building **LangSmith to be completely framework-agnostic**.

Even if you hated LangChain's codebase, stripped every last import out of your repo, and switched to raw OpenAI/Anthropic SDKs or a competing framework, you could still pipe your traces into LangSmith via a lightweight SDK or OpenTelemetry. And if you *did* use LangChain or LangGraph, two environment variables gave you zero-config instrumentation.

That single decision neutralized lock-in resistance and turned early open-source reach into a real enterprise business:

- By mid-2025, industry reports put LangChain's ARR at **$12M to $16M**;
- In October 2025, IVP led a $125M Series B at a **$1.25B valuation**, with strategic backing from enterprise heavyweights including Cisco, Datadog, Databricks, ServiceNow, and Workday;
- In November 2026, CapitalG led a $300M Series C at a **$3B valuation**, with over **7,000 organizations** using LangSmith, from NVIDIA, Toyota, Salesforce, and Workday to AI-native standouts like Harvey, Rippling, and Clay (with Clay alone monitoring hundreds of millions of agent runs per month).

Pause and appreciate the twist here: **the critics who said the wrapper was clunky were not wrong, but LangChain never needed the wrapper itself to be the business.** The wrapper was the entry ticket. The real SaaS moat was the production control plane. Most founders struggle with this because ego runs deep, and staying attached to what you originally built is usually celebrated as a virtue.

![LangChain's product stack: open-source libraries are just the entry point, while the commercial core revolves around LangSmith](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/20261217-langchain-product-stack.png)

*LangChain's product architecture from its Series C announcement: open-source libraries (`langchain`, `langgraph`, `deepagents`) occupy only the top-left corner, while the platform has expanded into an enterprise LangSmith suite spanning Agent Runtime, Improvement, and Governance. Source: [LangChain Series C Blog](https://blog.langchain.com/series-c/).*

### Pivot 3: Growing a Vertical Model (raven-1) Out of a Real Bottleneck

Once you see where LangSmith sits, **raven-1** makes complete sense.

Through 2025 and 2026, as long-running coding and research agents entered production at scale, LangSmith customers ran straight into a new wall: **agent trajectories became massive.** A single task involving dozens of tool calls, file reads, web searches, and subagent runs routinely produces hundreds of thousands of tokens. LangChain's own internal agents logged single trajectories reaching **6.6 million tokens**.

![Distribution of trajectory token lengths across LangChain's internal production agents](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/20261217-raven-1-trajectory-lengths.png)

*Token-length distribution per trajectory across LangChain's internal agents (log scale). Long-horizon agents like Robin (coding) hit a median of 186K tokens and a 90th percentile of 1.0M tokens, with tails stretching into the millions. Source: [LangChain Blog](https://www.langchain.com/blog/raven-1-evaluating-agent-trajectories).*

That broke online evaluation completely:

- Running a frontier model like Claude Opus 5.5 as an online judge on every trace is accurate, but economically unworkable: roughly **$497 per 1,000 trajectories**, plus high latency. Most teams are forced into tiny random samples, leaving silent production failures invisible;
- Stuffing giant traces into cheaper small models with truncation drops the exact tool call or error buried deep inside a million-token log.

So LangChain trained its own specialized model built solely to read trajectories and render structured verdicts.

![How raven-1's 70M projection model filters a 23.3K-token trajectory down to a 1.4K-token shared view](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/20261217-raven-1-projection-model.png)

*The core cost-saving step in raven-1: a lightweight 70M projection model scores chunks against the evaluation questions (A and B), compressing a 23.3K-token trace into a 1.4K-token shared view before the decision model ever runs. Source: [How we built raven-1](https://www.langchain.com/blog/how-we-built-raven-1-million-token-trajectories).*

What stands out about **raven-1** is how pragmatic the engineering is. There is zero ego about competing with frontier labs on general intelligence, just laser focus on unit economics:

- **A two-stage funnel that runs on a single GPU.** First, a lightweight **70M-parameter projection model** scans 128-token chunks of the trajectory against your evaluation questions and drops irrelevant noise (compressing, say, 23.3K tokens down to 1.4K). Only the surviving chunks go to the decision model, which is built on **Qwen3.6-35B-A3B** (the same efficient MoE family I [wrote about recently]({{< relref "/post/deeplearning/2026-12-07-why-models-get-stronger-at-the-same-size-en.md" >}})), pruned from 40 layers down to 32 and fine-tuned for this exact job.
- **No prose, just structured answers and citations.** It natively ingests trajectories up to **5 million tokens**, answers up to 10 typed questions in a single pass (booleans, multiple-choice, or scores with calibrated probabilities), and outputs exact **evidence spans** pointing straight to the offending message or tool call so engineers can debug immediately.
- **Unit economics that unlock 100% production coverage.** On LangChain's internal benchmark, raven-1 scores **77.3**, roughly 90% of Claude Opus 5.5's accuracy (85.3), at about **450x lower cost**, around **$1.14 per 1,000 trajectories**. Giving up 10% accuracy to cut cost by over 400x flips online evaluation from "sparse spot-checking" to "auditing every single run."
- **Clear enterprise data boundaries.** Enterprise customers would never tolerate an observability vendor training on their private production traces. LangChain explicitly trained raven-1 on 385,200 Q&A pairs using **zero customer data** (83% derived from NVIDIA's public Open-SWE-Traces and Nemotron-SFT-Agentic-v4 datasets, plus synthetic and public classification data), with Zero Data Retention (ZDR).
- **The same unbundled distribution playbook.** raven-1 plugs natively into LangSmith Online Evaluators, yet it also launched on OpenRouter and Vercel AI Gateway via the System One API. You do not even need a LangSmith account to call it.

![raven-1 on the accuracy-vs-cost Pareto frontier](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/20261217-raven-1-pareto.png)

*LangChain's internal agent trajectory benchmark (log cost per 1,000 trajectories on the horizontal axis): raven-1 hits 77.3 at $1.14, reaching ~90% of Claude Opus 5.5's score at roughly 450x lower cost. Source: [LangChain Blog](https://www.langchain.com/blog/raven-1-evaluating-agent-trajectories).*

---

## 3. Takeaways for Developers and Founders

Tracing LangChain from 800 lines of mocked glue code to LangGraph, LangSmith, and now raven-1 leaves me with four takeaways.

**1. Staying at the table is itself an enormously valuable option.**

Engineers tend to have strong architectural taste. When we see a product with clunky abstractions, thin moats, and obvious platform risk, we write the company off. That is exactly what I thought about LangChain in 2023.

Business does not play by the same rules as clean code. That imperfect early library earned LangChain hundreds of millions of monthly downloads, well over a hundred thousand GitHub stars, and most importantly: **direct contact with the very first wave of engineers putting AI into production.** Those users roasted LangChain loudly, and in doing so fed the team a nonstop stream of real workflow pain points. If you walk away early because version one looks ugly or defensibility looks weak, you never even get to see the real problems that emerge two years later.

**2. The best pivots are not random leaps; they grow straight out of your existing users.**

Startup culture talks endlessly about pivoting, yet plenty of pivots are just desperate 180-degree turns from one hot buzzword to the next, resetting domain knowledge and distribution to zero every time.

LangChain's shifts form one continuous vine:

- Users hit a wall building complex agents with linear chains → **LangGraph**;
- Users shipped agents to production and could not debug or monitor them → **LangSmith**;
- Users ran online evals in LangSmith and hit a million-token cost wall → **raven-1**.

Every step built directly on the customers and context earned in the previous one. When you stay close to real production users, you rarely have to invent the next product from thin air. Listen to where your customers keep banging their heads.

**3. Dare to unbundle, and stop defending legacy turf.**

One of the easiest traps for developer-tool startups is forcing every new product to lock into their original wedge out of fear of losing users. LangChain did the exact opposite. Want to rip out the LangChain library? Fine, LangSmith works with raw SDKs. Don't want to buy into the LangSmith platform? Fine, call raven-1 directly through OpenRouter.

That restraint goes against human instinct, yet it works remarkably well: **instead of fighting your users' stack choices, place your tollbooth at the unavoidable pain point.**

**4. Application and infra companies do not have to end up as "just wrappers."**

For years, the prevailing anxiety was that without tens of billions of dollars for GPU clusters, startups would forever remain thin wrappers around OpenAI and Anthropic. raven-1 shows a compelling third path. With open-weight base models like Qwen3.6-35B-A3B already this strong, a team that deeply understands a vertical bottleneck and its system constraints can combine a tiny filter model with a pruned, fine-tuned open backbone to beat frontier models on cost by orders of magnitude on the exact job that matters.

That does not require betting the farm on AGI. It requires knowing your own unit economics cold.

---

Stepping back, this AI wave is barely three or four years old, and the stack reshuffles every six months. In 2023 everyone thought prompt engineering was the moat; in 2024 it was RAG; in 2025 it was agents; in 2026 the frontier moved to long-horizon harnesses, observability, and trajectory evaluation.

Nobody standing at the starting line can predict the endgame three years out. What resonates most about LangChain's story is precisely that it was **never polished from day one**: the team made all the classic early mistakes and took some of the harshest criticism in tech, yet they neither froze in place nor left the table. With the users, distribution, and revenue they accumulated along the way, they kept playing the next hand better than the last.

For anyone building in AI right now, that is both reassuring and practical. Shipping something rough early, or realizing your first thesis was off, is nothing to be ashamed of. **Get on the table, hold onto real users, and pay attention to where they get stuck next—as long as you stay in the game, better cards will eventually come your way.**
