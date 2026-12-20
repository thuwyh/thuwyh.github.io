---
title: "Why AI-Written LLM Inference Engines Can Beat vLLM and SGLang: A Practical Guide for Local AI Users and Small Infra Teams"
description: "Breaking down MetaInfer, Baseten VibeQwen, megakernel-zoo, the MLSys 2026 FlashInfer contest, and volta-forever (running CUDA 13 on V100), with practical playbooks for consumer GPU users and cost-conscious ML infra teams."
date: "2026-12-20T11:00:00+08:00"
draft: false
categories:
- 深度学习
tags:
- LLM Inference
- vLLM
- SGLang
- Megakernel
- CUDA
- V100
ShowToc: true
cover:
  image: "https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/ai_infer_cover_20261220_1797733560139.jpg"
  alt: "AI compiler distilling a heavy general-purpose framework into a razor-sharp GPU megakernel"
---

[中文版]({{< relref "2026-12-20-why-ai-written-llm-inference-engines-beat-vllm-sglang.md" >}})

A counterintuitive trend has been making the rounds in AI infrastructure circles lately: low-level LLM inference performance, once the exclusive domain of systems engineers staring at CUDA manuals until 3 a.m., is now being beaten by custom engines written autonomously by coding agents.

On a single NVIDIA B200, Baseten used Claude Code paired with MetaInfer skills to build a Qwen 3.6 inference engine from scratch, beating vLLM by up to 90% on decode speed and 2.3× on Time-to-First-Token (TTFT). In another open-source project, `megakernel-zoo`, agent-optimized single-model engines outperformed vLLM and SGLang by 1.13× to 2.05× on single-stream decoding. Meanwhile, a parallel storyline caught fire: right after CUDA 13 officially dropped native support for the aging Tesla V100, developers combined runtime compatibility proxies with AI coding agents to run unmodified CUDA 13 builds of PyTorch and vLLM right back on Volta silicon.

Hype aside, if you belong to either of the two groups below, headlines matter far less than what you can actually put to work:

- **Local AI users**: running consumer GPUs like an RTX 3090, 4090, or 5090 (or bargain-hunted 32GB V100s) for solo or home use. You care about single-stream tokens per second, fitting larger models into VRAM, and keeping older hardware alive.
- **ML and Infra engineers at small-to-midsize companies**: operating on tight budgets with datacenter GPUs (A100, H100, L40S, B200, or legacy V100 clusters). You want to know whether AI-written inference engines are worth adopting, how the engineering ROI actually pencils out, and whether they survive production traffic.

This post breaks down the flagship projects, the mechanics behind their speedups, the reality of resurrecting legacy V100 GPUs, and a concrete playbook tailored to each group.

## 1. Four Representative Tracks Already Delivering Real Numbers

The wave of "AI-written inference engines and kernels" has crystallized into four distinct tracks, each backed by public repos or published benchmarks.

![Reported speedups of AI-generated inference engines relative to vLLM and SGLang](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/ai-infer-speedup-en-20261220.png)

*Reported speedups across representative projects. All figures come from constrained setups (single GPU, fixed model, single-stream or low-concurrency decode), so read them with those boundary conditions in mind.*

### 1. Bespoke Engine Generation: MetaInfer and Baseten VibeQwen

[MetaInfer](https://github.com/HuangPuStar/MetaInfer) (arXiv:2607.12875), developed by DatenLord, HuangPuStar, and Pazhou Lab, frames the problem as **LLM-as-Compiler**. Rather than shipping another monolithic runtime, it provides a knowledge-only SKILL toolbox and Contract Knowledge Base (CKB). You declare your exact deployment constraints (one model, one GPU architecture, one quantization scheme, and target latency), and a multi-agent loop (such as Claude Code) generates a lean C++/CUDA/Rust engine tailored exclusively to that tuple.

Inference cloud provider Baseten put this workflow to the test in its **VibeQwen** experiment: running Claude Code (powered by Fable 5) with MetaInfer skills on a single NVIDIA B200 for Qwen 3.6. Relative to a standard vLLM baseline, the agent-authored engine delivered **50% to 90% faster decode speeds** and up to a **2.3× reduction in TTFT**.

### 2. Autonomous Megakernel Zoo: `megakernel-zoo`

The open-source repository [dangxingyu/megakernel-zoo](https://github.com/dangxingyu/megakernel-zoo) takes single-kernel fusion to its logical extreme. Covering models from 8B to 594B parameters, every engine in the repo was written and iteratively tuned by a coding agent (Claude) against a fixed evaluator, and ships with `mkserve`, an OpenAI-compatible serving wrapper.

On single-sequence decode benchmarks against vLLM and SGLang:

- **Track A (native weight formats)**: achieves **1.13× to 1.77×** the decode speed of general-purpose baselines.
- **Track B (lossless model-specific weight storage)**: by also reorganizing how weights sit in memory, pushes speedups up to **2.05×**.

### 3. Consumer Single-GPU Extremes: MegaQwen and KernelBench

Closer to home for local AI builders is Elliot Arledge's **MegaQwen** work. By fusing entire Transformer layers into a single cooperative CUDA kernel (using `grid.sync()`), intermediate activations stay resident in registers and L2 cache instead of bouncing through global memory. On a single consumer RTX 3090, MegaQwen drove Qwen3-0.6B single-stream decode to roughly **530 tok/s**, beating TensorRT-LLM and vLLM at short contexts; on an RTX 5090, single-stream throughput clears **1,000 tok/s**. His companion project, **KernelBench**, has also become a standard proving ground for frontier models writing raw GPU kernels.

### 4. Head-to-Head Operator Contests: MLSys 2026 FlashInfer Kernel Contest

If full custom engines can still be criticized as winning on narrow workloads, the **MLSys 2026 FlashInfer AI Kernel Generation Contest** tested pure operator-level engineering on NVIDIA B200 GPUs across cutting-edge primitives (Gated DeltaNet linear attention, DeepSeek Sparse Attention, and fused MoE). **Team UW SyFI** (University of Washington) won 1st place in the GDN full-agent track and 3rd in DSA without a single human-written line of kernel code, relying purely on Claude Code and Codex CLI to generate CUDA, Triton, and PTX. **HAN Lab Kernel Mafia** took 1st place in the MoE track. AI-authored kernels have officially moved past toy demos into expert-competitive territory.

## 2. Why Can AI-Written Engines Outrun vLLM and SGLang?

The first reaction from most engineers is healthy skepticism: vLLM and SGLang represent years of engineering by hundreds of top systems contributors. How can an AI agent beat them in days?

The answer is neither magic nor poor engineering on vLLM's part. The two sides are simply **solving different problems**.

![Execution path comparison between general frameworks and AI-generated megakernels, plus the agent optimization loop](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/ai-infer-megakernel-vs-vllm-en-20261220.png)

*Top: how GPU kernel launches and HBM traffic differ during single-token decode. Bottom: the permission-isolated optimization loop shared by MetaInfer, megakernel-zoo, and winning contest entries.*

### 1. Eliminating the "Abstraction Tax" of Runtime Generality

vLLM and SGLang are built around **Runtime Generality**: one codebase must support 200+ model architectures, a dozen quantization schemes, flexible tensor and pipeline parallelism, dynamic multi-tenant traffic, and an ever-growing plugin ecosystem. Once you lock down a production deployment to one specific model, one GPU SKU, and one quantization format, more than 90% of that compatibility scaffolding, Python orchestration, and dynamic dispatch becomes dead weight. Every generated token still pays an "abstraction tax" on the host and device.

AI-generated engines flip the paradigm to **Generation-Time Specialization**. Because coding agents have driven the marginal cost of writing and rewriting code near zero, you no longer need one giant runtime to cover every case. You bake model dimensions, tensor shapes, and hardware constants directly into a few thousand lines of thin C++, CUDA, or Rust, reducing host scheduling overhead to almost nothing.

### 2. Megakernel Fusion: Killing Launch Bubbles and HBM Round-Trips

In conventional layer-by-layer execution, producing a single token triggers dozens or hundreds of separate small CUDA kernels (RMSNorm, QKV projection, RoPE, Attention, MLP, and so on). That creates two major drags:

- **Kernel launch bubbles**: tiny idle gaps and host-device synchronization stalls accumulate between consecutive kernel launches.
- **Repeated HBM round-trips**: one operator writes intermediate activations back to global memory, and the next immediately reads them back out. During memory-bandwidth-bound single-stream decoding, general engines often struggle to cross 50% bandwidth utilization.

A megakernel collapses multiple layers, or the entire decode loop, into a **single persistent GPU kernel**. Once launched, activations flow through registers and L2 cache on-chip, pushing execution much closer to the physical memory-bandwidth ceiling.

### 3. Special-Ops Tuning for New Silicon and Custom Weight Layouts

Whenever new hardware arrives (such as Blackwell B200 with native NVFP4) or new model structures emerge (Qwen 3.6, DeepSeek MLA/DSA, Gated DeltaNet), general frameworks often need months to stabilize peak performance across all code paths. A coding agent can target that exact GPU and checkpoint immediately, even repacking weights into custom memory layouts (as in `megakernel-zoo` Track B) to match Tensor Core access patterns.

### 4. The Real Engineering Secret: An Immutable Evaluator Loop

Letting an AI agent freely edit CUDA code without guardrails is a recipe for silent numerical drift or reward hacking (such as skipping computations to fake higher speed). Every successful project enforces strict **permission isolation**: the agent can modify engine and kernel code, but cannot touch the **Immutable Evaluator (Execution Oracle)**.

On every iteration, the harness compiles with `nvcc`, verifies numerical accuracy against a PyTorch reference, profiles real hardware bottlenecks with Nsight and roofline analysis, and feeds those metrics back to the agent. Running 50 to 100+ automated rounds of this closed loop lets agents grind through tedious micro-optimizations that human engineers rarely have the patience to exhaust.

### 5. The Asymmetric Battlefield You Cannot Ignore

Always read the fine print behind those 1.9× and 2.3× headlines: **almost all dramatic wins happen on a single GPU, a single fixed model, and Batch Size = 1 (or very low concurrency)**.

Under messy, high-concurrency production traffic, the equation flips. When dozens or hundreds of variable-length requests arrive simultaneously, you need **PagedAttention** to prevent KV-cache fragmentation, **RadixAttention** to reuse massive shared system prompts across multi-turn agent loops, plus continuous batching and chunked prefill to protect tail latency. In that systems-scheduling arena, vLLM and SGLang still hold a commanding lead.

## 3. The Viral Detour: Porting CUDA 13 Back to Legacy V100 GPUs

Alongside squeezing record speeds out of flagship B200s, a second trend has captured the community's imagination: **resurrecting old datacenter GPUs**.

The trigger is practical. Starting with **CUDA 13.0**, NVIDIA officially dropped offline compilation and native support for Maxwell, Pascal (P100, `sm_60`), and Volta (V100, `sm_70`). Modern PyTorch, vLLM, and FlashAttention-2/3 releases have similarly set their floor at Ampere (`sm_80`, such as A100 and RTX 3090). Yet on the secondary market, **32GB HBM2 Tesla V100** cards remain dirt-cheap compared to modern 24GB+ GPUs, making them irresistible to budget-minded homelabbers and cost-conscious teams.

Two community paths have emerged to keep the V100 alive, with AI coding agents playing a central role.

![How volta-forever runs unmodified CUDA 13 workloads on Tesla V100](https://blog-1316632367.cos.ap-nanjing.myqcloud.com/obsidian/ai-infer-volta-forever-en-20261220.png)

*Left: the official CUDA 13 path rejects Volta (`sm_70`) outright. Right: `volta-forever` intercepts module loads, lowers PTX/SASS, and emulates missing Tensor Core instructions at runtime.*

### Path 1: Runtime Binary Translation Proxy (`volta-forever`)

The viral GitHub project [nbald/volta-forever](https://github.com/nbald/volta-forever) (invoked via the `vf` CLI prefix) is the real-world source behind rumors of "AI porting CUDA 13 to V100." Instead of downgrading drivers or manually rebuilding PyTorch and vLLM from source, you simply prefix standard commands with `vf`:

```bash
vf python3 -c "import torch; print(torch.cuda.get_device_name())"
vf vllm serve <model_name>
```

Under the hood, it injects a lightweight `libcuda` proxy layer that performs three tricks at runtime:

- **Module load interception**: hooks CUDA module loading to bypass the `sm_70` architecture gate.
- **PTX rewriting and SASS lowering**: retargets PTX and translates Turing/Ampere machine code down to Volta (`sm_70`).
- **Software emulation of modern Tensor Core ops**: because V100 Tensor Cores only speak FP16/FP32 natively, `volta-forever` emulates newer instructions required by BF16, FP8, and NVFP4.

Equally notable is how the project scales maintenance: binary translation layers inevitably hit obscure edge-case kernels, so the repo ships with a structured `AGENTS.md` instructing users to hand crash logs directly to coding agents like Claude to diagnose missing translations and draft PRs.

### Path 2: Community Volta-First Forks

If you prefer native compilation over runtime translation, several dedicated forks keep `sm_70` alive directly:

- **[1Cat-vLLM (now 1Cat-LLM)](https://github.com/1CatAI/1Cat-vLLM)**: a vLLM fork treating the V100 as a first-class target, preserving multi-GPU tensor parallelism and modern model support.
- **[ai-bond/flash-attention-v100](https://github.com/ai-bond/flash-attention-v100)** and **zhinianqin/flash-attention-v100**: since upstream FlashAttention-2 relies on Ampere's `m16n8k16` MMA instructions, these forks rewrite the CUDA templates for Volta's `m8n8k4` layout so V100s can still tap into FlashAttention speedups.

### Reality Check: Great for Compatibility, Not a Hardware Miracle

Resurrection layers solve a genuine pain point: preventing 32GB of perfectly good HBM2 VRAM from turning into e-waste due to software lockouts. Still, physics applies. Software-emulated BF16 and FP8 carry real instruction overhead and will never rival native Hopper or Blackwell throughput. A V100's true strengths remain native FP16 compute and 900 GB/s of HBM2 bandwidth: run FP16 or INT4 models natively when you want speed, and use `volta-forever` to bridge compatibility gaps rather than chasing H100-class throughput.

## 4. Practical Playbooks for Both Audiences

Once the mechanics are clear, the right move depends entirely on who you are and what workload you run.

### 1. For Local AI Users (Consumer GPUs / Solo & Home Setups)

Here is a perhaps surprising takeaway: **right now, local AI users are the biggest immediate beneficiaries of AI-written inference engines.**

Your daily workload is almost by definition **Batch Size = 1, one or two favorite models, and a single fixed GPU** (an RTX 3090/4090/5090 or a multi-V100 rig). You do not need vLLM's multi-tenant scheduler. The exact constraints that let AI-generated megakernels post 1.5× to 2× wins are your everyday reality.

Concrete steps:

- **RTX 3090 / 4090 / 5090 owners**: keep `llama.cpp`, `Ollama`, or `LM Studio` as your reliable daily driver. When you rely heavily on one specific model (such as a Qwen checkpoint for local code completion or personal agents), try `megakernel-zoo` (serving via `mkserve` straight into your IDE) or `MegaQwen`-style engines for a noticeable jump in single-stream responsiveness.
- **Tinkerers using Claude Code or Codex**: borrow the `megakernel-zoo` pattern. Lock down an immutable correctness and latency benchmark script first, then let your agent optimize a single hot kernel for your exact GPU and model rather than asking it to write an entire serving stack in one shot.
- **Budget homelabbers eyeing used 32GB V100s**: 64GB or 128GB of HBM2 on the cheap is still compelling, just do not blindly `pip install` bleeding-edge wheels. The rock-solid golden stack is **proprietary driver 550–580 + CUDA 12.4 + PyTorch 2.4/2.5**, paired with `llama.cpp` (compiled with `-DCMAKE_CUDA_ARCHITECTURES="70"`) or `1Cat-vLLM`. Reach for `volta-forever` (`vf`) when you specifically need to test unmodified CUDA 13 software, not as your primary heavy-load engine.

### 2. For ML & Infra Engineers at Small-to-Midsize Companies (Datacenter GPUs / ROI-Driven)

For a lean engineering team, GPUs are expensive, headcount is tight, and production SLAs are unforgiving. Seeing "90% faster than vLLM" makes it tempting to spin up a project to have AI write a bespoke company inference engine.

Run the honest ROI math first. Generating a custom engine burns substantial agent tokens and profiling GPU hours, and the hidden maintenance bill is even steeper: the moment you upgrade from Qwen 3.5 to 3.6, raise context limits, or hit a burst of mixed-length concurrent requests, hunting down subtle floating-point drift, memory leaks, or race conditions in a custom C++/CUDA codebase can easily swamp a three-person infra team.

The highest-ROI strategy for small and midsize teams is a **hybrid architecture: battle-tested general serving base + AI-specialized hot kernels**:

- **Keep vLLM or SGLang as your production backbone**: choose **vLLM** if you serve diverse models, need broad hardware portability, and prioritize rock-solid standard APIs; choose **SGLang** if your traffic is heavy on multi-turn agent tool loops, shared system prompts, RAG, or strict JSON structured outputs (where RadixAttention prefix caching saves far more compute than any single micro-kernel).
- **Aim coding agents at bottleneck operators, not the whole engine**: profile your real production traffic with Nsight to isolate the top one or two hotspots (a custom fine-tuned attention variant, a newly adopted quantization GEMM, or a fresh MoE block). Following the FlashInfer contest and SGLang's `.claude/skills` pattern, build an immutable accuracy-and-speed sandbox, let a coding agent optimize that isolated kernel, and plug it directly into vLLM or SGLang. You capture most of the hardware speedup while keeping proven scheduling and fault tolerance.
- **When does a full MetaInfer or megakernel pilot actually make sense?** Only when three conditions hold together: a single flagship model stays pinned in production for months, your fleet runs uniform modern GPUs (like B200 or H100), and single-stream latency directly drives revenue (such as real-time voice agents or ultra-fast inline code completion). Even then, shadow-test on a small slice of machines using replayed production traces rather than synthetic Batch=1 benchmarks.
- **Getting value out of legacy V100 clusters**: if you still have older V100 racks sitting in your datacenter, do not scrap them, and do not force `volta-forever` onto high-concurrency customer-facing APIs. Pin them to `1Cat-vLLM` or a CUDA 12.4 container image and dedicate them to **offline batch data cleaning, synthetic data generation, embeddings, and internal dev/staging**, reserving every dollar of A100/H100/B200 budget for live production traffic.

## Closing Thoughts

Zooming out, the 2026 wave of AI-written inference engines is really a shift in software economics. Historically, engineering time was so expensive that we had to amortize it across massive, general-purpose black-box runtimes. Now that coding agents have collapsed the cost of writing hardware-specific code for a single model, generation-time specialization has become economically viable for the first time.

Even so, the endgame is unlikely to be bespoke AI scripts wiping out vLLM and SGLang. Instead, the two worlds are converging fast: **humans maintain the resilient foundation for high-concurrency scheduling, memory management, and distributed fault tolerance, while AI agents take over the grueling, hardware-intimate work of kernel fusion and megakernel generation**. Local AI users can enjoy single-GPU speedups right away; small infra teams will get the best return by holding onto general serving engines and pointing AI agents straight at their hottest bottlenecks.
