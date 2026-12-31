---
title: "How a GPU Works (From a Simple CPU Task to Running LLMs): A Plain-English Guide"
date: 2026-12-31 17:20:00 +0530
categories: [generative-ai]
tags: [GPU, CPU vs GPU, How GPUs Work, LLM Inference, VRAM, Memory Bandwidth, Tensor Cores, KV Cache, Quantization, CUDA, Generative AI]
description: "A plain-English visual guide to how a GPU works: starting with a simple task on a CPU, moving it onto thousands of GPU cores, understanding VRAM and memory bandwidth, and seeing how LLMs actually use GPUs during prefill and decode."
header:
  teaser: "/assets/images/2026-12-31/cpu-vs-gpu-factory.jpg"
---

**TL;DR:** A **CPU** is built like a handful of ultra-smart generalists that finish tricky, step-by-step tasks fast, while a **GPU** packs thousands of simpler math cores that repeat the exact same operation across millions of numbers at once. Modern **LLMs** rely on GPUs in two completely different ways: reading your prompt (**Prefill**, limited by compute speed) and typing words back one by one (**Decode**, limited by how fast weights and the KV cache stream out of **VRAM**).

---

Everyone talks about GPUs powering ChatGPT, Claude, Gemini, and local models, yet most explanations jump straight into hardware jargon like FLOPS, warps, and HBM3e.

You do not need an electrical engineering degree to understand what a GPU actually does. The easiest way to grasp it is to start with one dead-simple job on a **CPU**, hand that same job to a **GPU**, peek inside the chip, and then watch what happens when an **LLM** takes over.

---

## Part 1: Start With One Simple Task on a CPU

Suppose you open a high-resolution **4K photo** (`3840 x 2160` pixels = **8,294,400 pixels**) and ask your computer to make the picture slightly brighter by adding `30` to every pixel.

If you write that in plain Python on a CPU, it looks conceptually like this:

```python
# Conceptual CPU approach: walk through 8.3 million pixels sequentially
for i in range(len(pixels)):
    pixels[i] = min(255, pixels[i] + 30)
```

### How the CPU Solves It

Think of a modern **CPU** (with 8 to 16 cores) as a team of **8 Formula-1 race cars** (or 8 PhD problem solvers):

* Each CPU core has a **giant brain for control logic**: branch predictors (guessing what `if/else` path comes next), out-of-order execution, and big local caches (**L1/L2/L3**) so data stays close at hand.
* That design is unbeatable when Task B depends directly on Task A: running Windows/macOS, managing network packets, compiling code, or executing complex database queries with thousands of `if/else` branches.
* **The bottleneck on our photo:** Brightening pixel `#500,000` has *zero* dependency on pixel `#1`. Even if you split the 8.3 million pixels across all 16 CPU cores, each core still has to chew through over **500,000 pixels** one after another. The CPU's fancy branch-prediction circuitry sits mostly idle because adding `30` is trivial math.

---

## Part 2: Move That Exact Same Task to a GPU

Now hand those exact **8,294,400 pixels** to a **GPU**.

Instead of 8 or 16 Formula-1 race cars, a GPU trades away most of the complex control circuitry on the silicon chip and fills that space with **thousands of small, simple math workers**, like **10,000 delivery scooters** moving together down a wide highway.

![CPU vs GPU Analogy: Few Fast Generalist Cores vs Thousands of Parallel Workers](/assets/images/2026-12-31/cpu-vs-gpu-factory.jpg)

### Step-by-Step: How the GPU Solves the 8.3M Pixel Task

1. **Move data to the GPU's own warehouse (`VRAM`):** The CPU sends the pixel array over the PCIe slot (or shared unified memory on Apple Silicon / NVIDIA DGX Spark) into high-speed GPU memory (**VRAM**).
2. **Launch one tiny instruction (`kernel`):** Instead of writing a `for` loop from `0` to `8,294,399`, the programmer gives every worker the exact same tiny recipe: *"Look at your assigned worker ID `idx`, grab `pixels[idx]`, add `30`, clamp to `255`, and save it back."*
3. **Run thousands in parallel:** The GPU schedules massive waves of workers at the same time. While one small group waits a few nanoseconds for pixels to arrive from VRAM, the scheduler instantly swaps in another ready group so cores stay busy.

Instead of stepping through 8.3 million items nearly one at a time, the GPU sweeps across the image in giant parallel waves and finishes in a tiny fraction of the time.

### CPU vs. GPU at a Glance

| Feature | CPU (Central Processing Unit) | GPU (Graphics Processing Unit) |
| :--- | :--- | :--- |
| **Core Count** | Few (typically 4 to 64 complex cores) | Thousands (often 2,000 to 16,000+ small cores) |
| **Core Specialty** | Complex logic, branching (`if/else`), low latency | Simple math (`+`, `*`) repeated on huge arrays |
| **Everyday Analogy** | A few Formula-1 cars / PhD generalists | A fleet of 10,000 delivery scooters |
| **Best At** | Operating systems, web servers, sequential logic | Graphics, 3D rendering, physics, training & running AI |
| **Memory Design** | Big L1/L2/L3 caches, larger system RAM (DDR5) | Tiny per-core cache, ultra-wide **VRAM** highway |

---

## Part 3: Inside a GPU (Cores, Warps, SRAM & Memory Bandwidth)

To understand why GPUs behave the way they do with AI, you only need four simple building blocks inside the chip:

![Inside a GPU: VRAM Warehouse, Memory Bandwidth Highway, Streaming Multiprocessors, SRAM, and Warps](/assets/images/2026-12-31/gpu-inside-memory-vs-cores.jpg)

### 1. Streaming Multiprocessors (SMs): The Teams
A GPU does not manage 10,000 workers individually. It groups cores into dozens of identical **Streaming Multiprocessors (SMs)** (think of them as factory floor teams). Each SM has its own pool of math units and its own ultra-fast local workbench.

### 2. Warps (`SIMT`): 32 Workers Marching in Lockstep
Inside an NVIDIA GPU, threads are scheduled in squads of **32 threads called a Warp**. All 32 workers in a warp execute the **exact same instruction at the exact same clock tick**, just on 32 different numbers.

* **Why GPUs hate messy `if/else` code:** If 16 workers in a warp take the `if` branch and 16 take the `else` branch, the squad cannot split up cleanly. Half the squad sits paused while the other half runs, then they swap. That slowdown is called **warp divergence**. AI workloads avoid it because neural networks are mostly pure math with minimal branching.

### 3. Tensor Cores: Matrix Multipliers Built in Silicon
Early GPUs added or multiplied two single numbers at a time (great for pixel colors). Modern AI GPUs include dedicated **Tensor Cores**.

Instead of computing `a * b + c` one number at a time, a single Tensor Core multiplies **whole small grids (matrices) of numbers in one clock cycle**. Because neural networks are fundamentally giant stacks of matrix multiplications, Tensor Cores deliver a massive leap in raw AI math speed (**TFLOPS**).

### 4. VRAM Warehouse vs. Shared SRAM Desk vs. Memory Bandwidth
This is the single most important concept that trips people up: **compute cores do nothing while waiting for numbers to arrive.**

* **VRAM (HBM or GDDR memory):** The huge warehouse holding your model weights and conversation history (for example, 16GB, 24GB, 80GB, or 128GB). Huge capacity, relatively slower to walk to.
* **Shared SRAM (on-chip cache):** The tiny desk sitting right next to the math workers inside each SM. Tiny capacity (kilobytes/megabytes), astronomically fast.
* **Memory Bandwidth (`GB/s` or `TB/s`):** The width of the highway connecting the VRAM warehouse to the compute desks.

Notice why hardware engineers obsess over **FlashAttention** and **SRAM tiling**: clever GPU code pulls a small tile of numbers from VRAM onto the fast SRAM desk once, finishes lots of math on it before putting it back, and avoids redundant trips across the VRAM highway.

---

## Part 4: How an LLM Actually Uses a GPU

Now let's connect the hardware directly to what happens when you type a prompt into an LLM (like Gemini, Claude, Gemma, or Llama).

Inside an LLM, every word (token) becomes a list of numbers (a vector), and every layer multiplies that vector against huge **weight matrices** plus past context memory (**KV Cache**).

### Step 0: Everything Must Fit in VRAM First

Before a GPU can generate a single word, the LLM's **weights** (the knowledge frozen during training) must live in **VRAM**. If weights spill out of VRAM onto regular system RAM or SSD, inference slows down dramatically.

Here is the simple VRAM math rule of thumb:

`Weights Memory (GB) ~ Parameters (Billions) * Bytes per Parameter`

| Precision Format | Bytes per Parameter | 8B Model (Weights Only) | 70B Model (Weights Only) |
| :--- | :--- | :--- | :--- |
| **FP16 / BF16 (Standard 16-bit)** | `2 bytes` | ~16 GB VRAM | ~140 GB VRAM |
| **INT8 / FP8 (8-bit)** | `1 byte` | ~8 GB VRAM | ~70 GB VRAM |
| **INT4 / Q4 (4-bit Quantized)** | `0.5 bytes` | ~4 GB VRAM | ~35 GB VRAM |

*(In practice, you also add extra VRAM headroom on top of weights for the **KV Cache**, activations, and CUDA runtime overhead.)*

### The Two-Act Story: Prefill vs. Decode

Running an LLM prompt uses the GPU in **two completely different modes**:

![How LLMs Use a GPU: Stage 1 Prefill (Compute-Bound) vs Stage 2 Decode (Memory-Bandwidth-Bound)](/assets/images/2026-12-31/llm-prefill-vs-decode-gpu.jpg)

#### Stage 1: Prefill (Reading Your Prompt): Compute-Bound
Suppose you paste a 2,000-word document and hit Enter.

* Because all 2,000 input words are already known at the exact same moment, the GPU processes **all 2,000 tokens in parallel as one giant matrix-by-matrix multiplication**.
* **What limits speed here:** Every Tensor Core lights up near 100% utilization. Each weight loaded from VRAM gets reused across 2,000 tokens at once, so the data highway keeps up easily.
* **Key takeaway:** **Time to First Token (TTFT)** is mainly **compute-bound** (driven by GPU **TFLOPS**).

#### Stage 2: Decode (Generating Your Answer Word by Word): Memory-Bandwidth-Bound
Now the LLM begins typing its answer: token 1, then token 2, then token 3. Because token `N + 1` depends on token `N`, the model cannot generate word #50 until it finishes word #49.

* For **every single generated token** (for a single user), the GPU has to stream **tens of gigabytes of model weights plus the growing KV cache** from VRAM into the cores, do one relatively small vector-matrix multiply, and write 1 token out!
* **The surprise:** During single-user text generation, most of the GPU's expensive Tensor Cores sit **waiting 90%+ of the time** for data to travel across the VRAM highway!
* **Key takeaway:** **Tokens per second** is almost purely **memory-bandwidth-bound** (driven by **VRAM GB/s or TB/s**).

*(That exact physics rule explains why Apple Silicon Ultra chips and [NVIDIA DGX Spark]({{ '/generative-ai/spark/' | relative_url }}) with high unified memory bandwidth feel surprisingly fast on 70B–120B local models, while an older card with slower bandwidth struggles even if its peak TFLOPS looks decent on paper.)*

---

## Part 5: Three Clever Tricks Modern AI Uses to Help the GPU

Because GPU decode is starved by VRAM size and memory bandwidth, almost every major AI engineering breakthrough over 2025 and 2026 focuses on relieving that highway bottleneck:

1. **Quantization (`FP16` -> `INT4` / `FP4`):** Storing each weight in 4 bits instead of 16 bits cuts the data traveling from VRAM per token by **4x**, making local generation dramatically faster while fitting huge models into a single workstation.
2. **KV Cache Compression (`GQA`, `MLA`, `Sparse Attention`):** Long chats build a massive **KV Cache** in VRAM so the GPU does not have to re-compute past tokens. Techniques like DeepSeek's **MLA** and **Native Sparse Attention** shrink what sits in VRAM (we broke those down in plain English in [Sparse Attention, MLA & Linear Hybrids]({{ '/generative-ai/sparse-attention-mla-hybrid-llms-explained/' | relative_url }})).
3. **Continuous Batching & Speculative Decoding:** Cloud APIs pack 32 or 128 different users' decode requests into one shared pass, so reading weights out of VRAM *once* produces 64 tokens across 64 users instead of 1 token, swinging utilization back toward compute efficiency.

---

## Quick Wrap-Up

* **CPU:** A few hyper-intelligent generalist cores built for branching logic and low latency.
* **GPU:** Thousands of parallel workers organized in Streaming Multiprocessors and Tensor Cores built to repeat matrix math at huge throughput.
* **LLMs on GPUs:** **VRAM capacity** decides *which models can fit*, **Tensor Core TFLOPS** decides *how fast your prompt is read (Prefill)*, and **Memory Bandwidth** decides *how fast tokens stream out (Decode)*.

### Related Posts to Read Next

* [Beyond Classic Transformers: mHC, Extreme MoE, Latent Reasoning & Diffusion LLMs Explained]({{ '/generative-ai/llm-architecture-breakthroughs-2025-2026/' | relative_url }})
* [How Modern LLMs Slashed Memory & Context Costs: Sparse Attention, MLA & Linear Hybrids]({{ '/generative-ai/sparse-attention-mla-hybrid-llms-explained/' | relative_url }})
* [Run a 120 Billion Parameter LLM from your iPhone using NVIDIA DGX Spark + LM Studio + LM Link!]({{ '/generative-ai/run-120b-llm-iphone-dgx-spark-lm-link/' | relative_url }})
* [Forget CUDA! Run Gemma on a Free TPU Using Plain PyTorch (TorchTPU Tutorial)]({{ '/generative-ai/run-gemma-on-tpu-with-torchtpu/' | relative_url }})
