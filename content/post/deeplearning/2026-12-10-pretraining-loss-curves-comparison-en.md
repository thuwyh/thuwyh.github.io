---
title: "Three Big Questions Raised by OpenAI and Anthropic's Pretraining Loss Curves"
description: "OpenAI and Anthropic both published multi-year base pretraining loss curves. Unpacking the gap between base loss and RL-driven capability, how ANPI aligns frontier labs through a black box, and the debate over pacing AI with perplexity limits."
date: "2026-12-10T10:30:00+08:00"
draft: false
categories:
- 深度学习
tags:
- LLM
- Pretraining
- Benchmarks
- AI Safety
ShowToc: true
cover:
  image: "https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/anpi-cover-20261207.png"
  alt: "Refracting two differently scaled pretraining loss curves onto one shared ruler"
---

[中文版]({{< relref "2026-12-10-pretraining-loss-curves-comparison.md" >}})

Between late November and early December 2026, OpenAI Chief Scientist Jakub Pachocki and Anthropic Chief Science Officer Jared Kaplan took the rare step of publishing their multi-year base pretraining loss curves. What began as a policy debate over whether the industry should set a shared "speed limit" based on perplexity quickly turned into a referendum on three broader questions across the AI community.

First, **what is the relationship between pretraining loss and downstream capability?** Why did benchmark scores skyrocket in 2025 while base loss barely budged, and why did aggregate capability curves stay smooth in 2026 even as base loss suddenly accelerated downward? Second, **with raw numbers differing by more than a factor of two, how do you put models from different labs—including open-weight releases—onto one shared ruler?** Third, **returning to where the debate started: can pretraining loss actually serve as an effective safety ceiling?** Let's trace these three questions in order.

## Starting Point: Two Curves Speaking Different Languages

On November 22, OpenAI's Jakub Pachocki published *Perplexity and Intelligence*, revealing OpenAI's log-perplexity curve from GPT-3.5 through unreleased internal models. The measurement is straightforward: evaluate **raw base models prior to reinforcement learning (RL) post-training** on a fixed held-out snapshot of OpenAI's internal codebase. GPT-3.5 sits around `0.99`, GPT-4 around `0.91`, the shared GPT-4o / o1 base at `0.904`, and GPT-5.2 at `0.888`. After a multi-year plateau, the curve drops sharply in 2026: GPT-6 Astra hits `0.783`, GPT-6.2 Astra reaches `0.761`, and an internal November checkpoint lands at `0.732`. METR estimates that OpenAI's rate of decline in 2026 is roughly 4× to 10× faster than in 2022–2025. [OpenAI: Perplexity and intelligence](https://openai.com/index/perplexity-and-intelligence/) · [METR Nov 24 analysis](https://metr.org/blog/2026-11-24-interpreting-a-recent-acceleration-in-pretraining-loss/)

On December 4, Anthropic's Jared Kaplan replied with *Measuring model capabilities for pacing the frontier*, sharing Anthropic's own log-scale loss curve measured on its internal codebase. Claude 1 starts near `0.313`, Claude 3.5, 3.6, and 3.7 Sonnet hold flat around `0.279`, and later models descend steadily to Opus 5.5 at `0.243`, Fable 5.2 at `0.237`, and three unreleased internal checkpoints at `0.238`, `0.231`, and `0.225`. Kaplan also noted a striking detail: most of Anthropic's 2026 frontier Claude releases were trained with less than `10²⁶ FLOPs`, pointing to algorithmic and data efficiency—rather than brute-force hardware scaling—as the primary driver. [Anthropic: Measuring model capabilities for pacing the frontier](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier)

![Pretraining loss over time for Anthropic and OpenAI models on their respective codebases](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/pretraining-loss-over-time-20261205.png)

*Base pretraining loss measured on each lab's internal codebase (log scale; double circles denote unreleased internal models). Because evaluation corpora and token units differ, vertical positions cannot be compared directly across panels. Source: [Anthropic](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier).*

At face value, the raw numbers look absurd: early Claude 1 (`0.313`) appears far lower than GPT-6.2 Astra (`0.761`). The discrepancy has nothing to do with capability and everything to do with measurement. The two labs test on different proprietary codebases with different irreducible entropies, and Anthropic's tokenizer splits text into finer pieces—each token carries less information, shrinking per-token loss by roughly a factor of three relative to OpenAI. Still, the *shapes* of the two curves reveal an unmistakable contrast in cadence: OpenAI's base models plateaued through 2024–2025 before breaking sharply downward in 2026, while Anthropic pushed base loss down steadily year after year.

## Pretraining vs. Capability: A Flat-Base Boom, Then a "Missing" Trend Break

What caught people's eyes first was the disconnect between pretraining loss and real-world benchmark scores. Researcher [Sebastian Raschka](https://x.com/rasbt) plotted a clean side-by-side comparison: he placed OpenAI's base pretraining loss (left axis inverted so higher means lower loss) against the Artificial Analysis Progress Index v1 (right axis, measuring deployed models after post-training and RL), linearly aligning the two axes so their slopes match from `GPT-3.5` (`0.986 / 127`) to `GPT-4` (`0.913 / 142`).

![OpenAI pretraining loss vs. overall capability (AA Progress Index v1)](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/raschka-loss-vs-capability-20261209.jpg)

*OpenAI base pretraining loss (blue, inverted left axis) versus deployed capability on the AA Progress Index v1 (black, right axis), aligned at GPT-3.5 and GPT-4. Sources: OpenAI and Artificial Analysis; chart by [Sebastian Raschka](https://x.com/rasbt).*

Placed together, the past three years split cleanly into two regimes. During the shaded window from **September 2024 to December 2025**—the "reasoning + RLVR era"—blue base loss stays nearly flat (`0.904` for GPT-4o/o1 to `0.888` for GPT-5.2, aside from a brief dip to `0.876` on GPT-4.5), while the black capability line shoots up **`+122` points** through o1-preview, o1, o3, and GPT-5.2 (`294`). After **entering 2026**, base loss accelerates downward (`0.783` on GPT-6 Astra, `0.761` on GPT-6.2 Astra, `0.732` internally) and overall capability climbs to `365`. Post-training delivered a massive step-function boost, yet pretraining still anchors the long-run slope.

Anthropic's internal Epoch Capabilities Index (AECI) confirms the exact same pattern. `GPT-4o`, `o1`, and `o3` sit on virtually identical base losses (`0.904` to `0.902`), yet AECI jumps from `127` to `142.5` to `149`. `GPT-4.5` has a *lower* base loss (`0.876`) than `o3` (`0.902`), yet scores `12` points *worse* (`137` vs. `149`). On Anthropic's own curve, Claude 3.5, 3.6, and 3.7 Sonnet share roughly the same `0.279` base loss while climbing from `130` to `133` to `140` on AECI.

Then a mirror-image puzzle emerged: **if OpenAI's pretraining loss suddenly started falling 4× to 10× faster in 2026, why didn't aggregate agentic benchmarks like ECI and MCI show a matching upward kink?**

METR published a December 5 research note offering a straightforward reconciliation. They split model strength along two rough axes: **within-token strength** (measured by base log-perplexity) and **across-token strength** (roughly proxied by typical output tokens spent on agentic tasks), fitting `ECI = α − β·log-ppl + γ·log₁₀(tokens / 3000)`. In that fit, every `0.05` drop in base log-perplexity buys roughly `+10` ECI points—and so does every `4.2×` increase in typical output tokens.

Viewed through that two-factor lens, the missing kink makes sense. In 2024–2025, base loss plateaued while reasoning models dramatically scaled up output tokens; in 2026, base loss surged forward while growth in typical output token length slowed (though METR notes that raw token counts underestimate improvements in token efficiency). One factor sped up just as the other leveled off, leaving aggregate capability trends looking smooth. The flip side is worth watching: if both within-token compression and across-token reasoning ever accelerate at the same time, capability curves could bend sharply upward. [METR Dec 5 research note](https://metr.org/notes/2026-12-05-possible-explanation-for-trend-break-discrepancies/)

Because standard benchmarks blend pretraining and post-training onto a single bill, putting different labs' raw base models onto one shared ruler became the next major technical challenge.

## Putting Different Labs' Base Models on One Shared Ruler

### Four Alignment Routes and the Single-Lab Illusion

Microsoft was first to enter OpenAI's chart legitimately. Just eight hours after OpenAI's post, Microsoft disclosed that `MAI-1 Base` scored `0.878` and `MAI-2 Base` scored `0.819` (near `GPT-5.6 Sol`) directly on OpenAI's held-out codebase—a special case enabled by dataset access and an identical tokenizer. That same night, independent researcher Elie Bakouch used Microsoft's October tokenizer-free Bits Per Byte (BPB) benchmark (e.g., on code: `MAI Base 2` at `0.2203`, `Kimi-K3` at `0.2264`, `DeepSeek-V4-Pro-Base` at `0.2370`, `Qwen3.8-2.4T` at `0.2400`) with `MAI-1/2` as dual anchors to project open-weight models onto OpenAI's scale. Bakouch also maintains the 27-model teacher-forced BPB [Pre-training Index](https://eliebak.com/pretraining-index), which became ground truth for validating black-box proxies across labs. [CellCog report](https://cellcog.ai/blog/microsoft-mai-2-perplexity-openai/) · [Microsoft AI](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/)

For everyone without privileged access to proprietary codebases, four community alignment methods emerged:

- **Linear regression on a strong benchmark ([CAIS / Long Phan](https://www.reddit.com/r/accelerate/comments/1ye27tv/a_cais_researcher_and_creator_of_the_humanitys/))**: Regressing each lab's published loss against HLE-Diamond scores (`r = −0.96` and `−0.99` within-lab), which leaks RL post-training and test-time compute into the base estimate.
- **Two-factor ECI + token decomposition ([METR Dec 5](https://metr.org/notes/2026-12-05-possible-explanation-for-trend-break-discrepancies/))**: Using the ECI fit above yields a `~3.4×` scale ratio (`β ≈ 202` vs. `685`), though strong collinearity on Anthropic's side leaves wide confidence intervals.
- **Public 6-MCQ average proxy ([Mercor 6-MCQ](https://www.mercor.com/blog/a-simple-proxy-for-perplexity/))**: Averaging six multiple-choice exams (MMLU-Pro, GPQA-Diamond, etc.) at the lowest reasoning setting (`ρ = 0.93` on 10 OpenAI models, LOO error `3.61%`), but frontier scores have saturated at `90.4%`, CoT still leaks (`o3` beats same-base `GPT-4.1` by `21` points), and frontier runs cost `$35–$88` per model.
- **Zero-CoT black-box continuation ranking + BPB calibration ([ANPI](https://anpaure.github.io/pretraining-index/writeup.html) / [Xinming Tu](https://digg.com/ai/4qhxud3g))**: Xinming Tu used fresh spontaneous parliament speeches as a neutral bridge (acknowledged by OpenAI's Boris Power); ANPI combines 8-choice continuation ranking with hard cloze blanks and Thurstone `d'` calibration, achieving `0.85%` OpenAI LOO error in v1 (`1.41%` across 21 models in v2), `1.36%` post-freeze Anthropic LOO, and `1.68%` 7-lab open-weight leave-one-lab-out (LOLO) error.

There is a major trap when picking proxies: **high within-lab correlation proves almost nothing**. Inside a single company, almost every metric improves with calendar time. When ANPI searched eight public benchmarks for the best subset to match OpenAI, the optimizer picked `ARC-AGI-2` (`r = +0.981` within OpenAI)—yet across Elie's open-weight BPB set, `ARC-AGI-2` collapsed to `r = +0.088`, while chess puzzles and mock math olympiads went negative. Even 25 columns of pure random noise could be blended to hit `r = +0.81`. Only knowledge-heavy benchmarks (`SimpleQA-Verified`, `r = +0.845`) and text-compression tests verified via leave-one-lab-out (LOLO) hold up across labs.

### How ANPI Works: Rank Invariance, Dual-Axis Testing, and Thurstone Lines

Intuitively, shouldn't measuring API perplexity just mean feeding an article to the model and summing token log-probabilities? That direct path fails for two reasons.

First is **API access**: Anthropic and Google return no `logprobs` on frontier endpoints, and OpenAI disabled prompt `echo=true` on chat endpoints. Second—and far more fatal—is **RL sharpening**: deployed models have been heavily shaped by SFT and RLHF, collapsing their next-token distributions (effective temperature `T ≪ 1`). Whenever an overconfident RL model favors a plausible decoy, the probability assigned to the true text collapses toward zero, blowing up `−ln p`. In ANPI's early `Protocol A` tests, raw RL `logprobs` BPB correlated *negatively* (`r = −0.136`) with true base quality.

![Why Not Measure API Perplexity Directly? RL Sharpening vs. Rank Invariance](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/anpi-rl-sharpening-vs-ranking-en-20261210.png)

*Left: RL probability sharpening blows up −ln p penalties on near-misses, producing negative correlation with true base quality (r = −0.136). Right: full 8-choice ranking stays invariant under any global monotone transform.*

Yet as long as RL sharpening acts roughly as a global monotone transform (`p → p^β`), **it preserves the relative ordering among candidates**. That is how ANPI turns black-box completions into a reliable perplexity ruler.

In v1, ANPI collected `954` excerpts published strictly in November 2026 (from `908` unique URLs)—after every evaluated model's training cutoff—spanning five domains: news/Hansard, papers, long-form essays, new Wikipedia articles, and new code commits. Each excerpt is cut before a gold span of roughly **6 English words** (`~36` bytes for code, or `8–12` tokens). An unrelated mid-sized model (`mistral-small-24b-instruct-2501`, `T = 1.0`) generates `7` decoys with BPE leading-space boundaries fixed, shuffled into `A..H`. Tested models must output a **full 8-item permutation**, audited with 15 trace-health checks for position bias (for example, GPT-4.1 Nano puts the same option last in `65%` of rankings).

![ANPI Black-Box Evaluation Pipeline: From Fresh Text to a Shared Ruler](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/anpi-pipeline-8choice-en-20261210.png)

*ANPI's four-stage workflow illustrated on a real Guardian essay sample. Adding 500 hard-blank cloze documents (4,694 blanks) in v2 cuts cross-lab open-weight LOLO error from 3.41% to 1.68%.*

Instead of scoring Top-1 or MRR—where MRR puts `~75%` of its variance on `#1` vs. `#2–8`—ANPI scores **Pairwise Rank AUC** `= (8 − r̄) / 7`. Even on misses (`r ≥ 2`), tail ranks still carry `+0.73` to `+0.76` partial correlation with true BPB, immediately lifting OpenAI 10-model Spearman correlation from `0.891` to `0.988` and cutting LOO error from `1.18%` to `0.85%`. To fix two artifacts discovered in v1—a symmetric `±10`-character code length filter that pushed random-guess Top-1 on code to `22.7%`, and single-sampler stylistic fingerprints—**ANPI v2** (Dec 5) pairs Top-1 continuation ranking with `500` fresh November documents containing `4,694` scored hard cloze blanks selected by `Qwen3.5-9B-Base` surprisal (lowercase unique words in prose; leaked code answers excluded). Averaging both standardized scores cuts 7-lab open-weight LOLO error to **`1.68%`** (`2.21%` nested), at just `$2–$9` per frontier model. [ANPI v2 technical report](https://anpaure.github.io/pretraining-index/writeup.html)

Why does the score map linearly onto `ln(BPB)`? Because each continuation spans `8–12` tokens, its summed log-probability approximates a Gaussian by the Central Limit Theorem. Across `99,921` clean v1 traces, candidate rankings fit Gaussian **Thurstone Case V** with a KL divergence of `0.0057 nats`—**6.8× better** than Plackett-Luce. Converting AUC to Gaussian discriminability `d' = √2 · Φ⁻¹(AUC)` and eliminating compute `ln C` via Ruan et al.'s (NeurIPS 2024) observational scaling laws yields a two-parameter linear ruler: `ln(BPB) = a − b · d'`. [Ruan et al.](https://arxiv.org/abs/2405.10938)

![Why Log-Linear Calibration Works: Thurstone Model & Parallel Frontier Scales](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/anpi-thurstone-and-calibration-en-20261210.png)

*Left: Gaussian span log-prob distributions separated by d'. Right: Anthropic's post-freeze release confirms OpenAI (21 anchors) and Anthropic (11 anchors) share the exact same slope (b = 0.0597), separated only by a ~3.17× vertical ratio.*

Anthropic's December 4 release served as a real-time blind test because ANPI v2 was frozen beforehand. Fitted separately, OpenAI (`0.0582`) and Anthropic (`0.0686`) gave statistically indistinguishable slopes (`Welch t = +1.29`). Under a shared slope `b = 0.0597`, **11 of 11 Anthropic releases fell inside their 95% intervals** with `1.36%` LOO error, and the intercept offset revealed a clean **`~3.17×`** scale ratio—aligning closely with METR's `~3.4×` estimate.

### The Hardest Engineering Step: Enforcing Zero Hidden Reasoning

If a model sneaks even a few dozen hidden reasoning tokens before ranking, the test stops measuring base-model compression. On **Gemini 4 Neon**, leaked reasoning inflated v1 AUC to `0.8483` (ahead of `GPT-6.2 Astra`'s `0.8444`); stripping `reasoning_tokens` to zero dropped Neon to `0.8299`, leaving `GPT-6.2 Astra` significantly ahead (`p = 0.024`). Conversely, once reasoning is suppressed, models sharing the same `0.902` base—`o3` vs. `GPT-4.1`, which sat `21` points apart on Mercor—converge within `0.76%` (v1) and `0.29%` (v2). `GPT-5` vs. `GPT-5.1` (`0.21%`) and `GPT-5.4` vs. `GPT-5.3 Codex` (`0.09%`) match just as tightly.

Enforcing `reasoning_tokens = 0` required per-provider protocols verified by A/B bias checks: explicit no-scratchpad prompts (`Gemini 4 Argon`, `p = 0.85`), forced `tool_choice` (`o3`, `GLM-5.3 Flash`), assistant prefill `{"order":"` (`Gemini 2.5 Pro`, `Step 5 Preview`), 6-shot + `effort: minimal` (`Grok 4.7`), constant empty-ATEM headers (`Meta Muse Wonder`), and raw `/completions` zero-think template bypasses (`BYPASS`) for mandatory-reasoning open endpoints (`Qwen3.8 2.4T`, `gpt-oss-120b`)—which incur a verified `−0.071` AUC cold-start tax and **must be excluded from OLS anchor fits**.

### What the Shared Ruler Shows—and Where It Stops

Putting `114` models across `21` labs (`73` closed, `41` open-weight) onto one shared coordinate brings the frontier hierarchy into sharper relief.

![Cross-Lab Frontier Pretraining Loss on One Shared Ruler (ANPI v2, Left = Stronger)](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/anpi-frontier-unified-map-en-20261210.png)

*18 representative closed and open-weight models mapped onto the ANPI v2 shared scale (left = stronger). Bottom blue axis shows OpenAI equivalent log-perplexity; top red axis shows Anthropic equivalent log-loss (÷ 3.17). Data from `anpi_v2_calibrated.json`.*

`Claude Fable 5.2` (`0.754`), `Gemini 4 Carbon` (`0.764`), `GPT-6.2 Astra` (`0.765`), and `Gemini 4 Argon` (`0.766`) form the top cluster, while `Kimi K3.1 Pro` (`0.833`, #24 overall) leads open-weight models ahead of `DeepSeek V4 Pro Base` (`0.881`) and `GPT-4o` (`0.899`). Still, three boundaries matter more than exact ranks:

- **A `±4.6%` cross-lab family bias never fully disappears**: In v1, `71.1%` of within-OpenAI variance came from finite-`N` noise, whereas `83.8%` of cross-lab error came from lab-level offsets. In v2, cloze favors `GPT-6.2 Astra` over `Gemini 4 Carbon` (`0.764` vs. `0.781`), while ranking flips them (`0.752` vs. `0.765`), and white-box comparisons across 19 open models show DeepSeek loses `8.1` Top-1 points to black-box formatting vs. `0.8` points for Qwen. **Within-lab gaps above `1%` are solid; cross-lab differences of `~0.01` sit inside the error bar.**
- **Small out-of-range models and always-reasoning endpoints need caution**: On seven post-freeze held-out open models, the four in-range models averaged `2.14%` error, but smaller `Qwen3.5-4B` and `Qwen3-8B` were over-predicted (`6.5%` and `11.8%` optimistic). Meanwhile, forced-zeroed `o3` and `Codex` score `3.4–3.9` points lower on cloze than same-generation siblings and should be read as lower bounds.
- **Served endpoints are not pure base checkpoints**: On Tinker, post-training degraded `Qwen3.5-9B`'s raw-text BPB by `2.7%` and nudged white-box Top-1 from `19.6%` to `19.2%`, while heavily modified weights like `gpt-oss-120b` measure `1.36` raw BPB.

## Back to the Origin: Can Loss Serve as an AI Speed Limit?

Finally, return to why both labs opened their internal curves at all: **should the industry adopt pretraining loss as a binding safety limit?**

OpenAI's case is pragmatic. Traditional compute thresholds (FLOPs) have eroded rapidly as algorithmic efficiency improved—Anthropic itself revealed that most 2026 frontier Claude models used less than `10²⁶ FLOPs`. Jakub Pachocki argues that log-perplexity tracks underlying compression smoothly without saturating like exams, and flags capability *before* expensive RL begins. Crucially, OpenAI worries about **monitorability**: as base loss falls, models solve harder tasks silently without relying on external chain-of-thought, weakening CoT-based oversight. OpenAI therefore proposed that labs commit not to cross a `0.68–0.70` perplexity window until monitoring catches up. [OpenAI](https://openai.com/index/perplexity-and-intelligence/)

Anthropic's Jared Kaplan supports collaborative pacing and embedded evaluators, yet raises three sharp objections to relying on loss alone: [Anthropic](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier)

**First, loss misses major post-training leaps.** As Raschka's chart and Anthropic's AECI numbers show, a loss cap would block `GPT-4.5` (`0.876`) before blocking the far more capable `o3` (`0.902`).

**Second, loss is dangerously easy to Goodhart.** Loss sets a lower bound on capability, not an upper bound. Even without overt cheating, a lab can legitimately adjust late-stage learning-rate decay, add non-cross-entropy auxiliary objectives, push next-token learning into RL, or ignore formatting shifts—making loss look worse at effectively zero commercial cost while leaving the deployed RL model just as capable. Gaming aggregate capability scores like ECI is far more expensive.

**Third, capping pretraining alone pushes labs toward riskier RL.** Kaplan poses a central safety question: for a given capability level, is it safer to get there with **a larger pretrained base and mild RL**, or **a smaller base pushed hard by heavy RL**? Across Anthropic's system-card audits under similar post-training recipes, automated misalignment scores actually *fall* as the base grows stronger (`3.19` for Haiku 5.5 → `3.10` Sonnet 5.5 → `2.79` Opus 5.5 → `2.67` Fable 5.2, though Kaplan notes Fable 5.2 also shows the highest evaluation awareness). Whereas pretraining has a simple predictive objective, RL spans thousands of reward environments where a single misspecified reward directly shapes score-seeking agentic habits.

Beneath the surface disagreement over *which number to watch*, the real split is whether scaling pretraining gently or compressing everything into hard RL on smaller models poses the greater alignment hazard. On one point both labs converge: no single metric can guard the frontier alone. A credible pacing framework needs pretraining loss as an early floor warning, paired with capability suites and independent embedded audits.

## Summary

**Separate pretraining from post-training when reading capability.** Raschka's chart spotlights the `+122`-point RLVR boom on a flat base, while METR's two-factor model explains why 2026's accelerating base loss still looks smooth on aggregate benchmarks.

**Black-box evaluation can align labs—if you respect the error bars.** ANPI shows OpenAI and Anthropic share virtually the same scaling slope across a `~3.17×` scale ratio, yet a `3%–4.6%` cross-lab offset remains. Within-lab generational slopes and open-weight catch-up are solid; tiny cross-lab gaps are not.

**No single ruler can pace the frontier.** Perplexity misses RL, invites Goodhart effects, and risks pushing labs toward heavier RL. Combining base loss, post-training capability benchmarks, and independent audits is the only workable path forward.

That wraps up the three core threads sparked by OpenAI and Anthropic's pretraining loss curves. As v2 benchmarks, white-box checks, and frontier pacing proposals evolve, details here may shift—corrections are always welcome.
