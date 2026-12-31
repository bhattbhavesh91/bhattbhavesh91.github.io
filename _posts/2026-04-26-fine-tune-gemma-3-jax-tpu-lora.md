---
title: "Stop Using GPUs for LLMs: Fine-Tune Gemma 3 with JAX on a TPU"
date: 2026-04-26 10:30:35
categories: [generative-ai]
tags: [Gemma 3, JAX, TPU, LoRA, PEFT, Fine-Tuning, Google Colab, Kaggle]
description: Step-by-step tutorial on fine-tuning Google's Gemma 3 model on a free Google Colab or Kaggle TPU using JAX and LoRA, with complete notebook code included.
---

**TL;DR:** You can fine-tune **Google Gemma 3** on a **free TPU** (Colab TPU v2 or Kaggle TPU v3) in ~15 minutes using **JAX** and **LoRA (Low-Rank Adaptation)**, leveraging TPU Matrix Multiplication Units (MXUs) and XLA JIT compilation for up to 3x better performance per dollar without needing A100 GPUs.

---

Fine-tuning open-weight LLMs doesn't require expensive GPU clusters. Using **JAX** on **Google TPUs** with **LoRA**, we freeze base **Gemma 3** weights and train compact rank-decomposition adapters (`r = 4` to `8` as a starting point) in minutes.

* **Companion Notebook:** [gemma-tpu-finetuning.ipynb on GitHub](https://github.com/bhattbhavesh91/gemma-finetune-jax/blob/main/gemma-tpu-finetuning.ipynb){:target="_blank"}

### Why JAX + LoRA on TPUs?

* **Built for TPU MXUs:** JAX's JIT compilation and automatic differentiation map naturally onto TPU hardware.
* **90%+ fewer trainable parameters:** LoRA injects low-rank matrices into target layers while freezing pre-trained weights, slashing memory and compute requirements.
* **Free TPU access:** The workflow runs directly on **Google Colab** (free TPU v2) or **Kaggle** (free TPU v3).

### Choosing the Right Gemma 3 Variant

| Variant | Context Length | Best For |
| :--- | :--- | :--- |
| **1B** | `32K` tokens | Fast text-only experiments and custom assistants |
| **4B / 12B / 27B** | `128K` tokens | Multimodal **vision + language** tasks and higher-capacity fine-tuning |

### Walkthrough Stages

1. **TPU Environment & Dependencies:** Configure the Colab/Kaggle TPU runtime and install JAX libraries.
2. **Dataset & Gemma 3 Weights:** Load your training dataset and fetch Gemma 3 base weights.
3. **LoRA Wrapping & Training Loop:** Configure LoRA adapters in JAX and run the JIT-compiled training loop.
4. **Inference & Saving:** Evaluate the fine-tuned Gemma 3 model and save your custom weights.

## To view the video
* [Click here](https://www.youtube.com/watch?v=jywZlc8daRQ){:target="_blank"}
* Click on the image below

[![Stop Using GPUs for LLMs: Fine-Tune Gemma 3 with JAX on a TPU](https://img.youtube.com/vi/jywZlc8daRQ/0.jpg)](https://www.youtube.com/watch?v=jywZlc8daRQ){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
