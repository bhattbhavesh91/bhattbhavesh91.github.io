---
title: "LLM Basics: Top-p vs. Top-K Sampling Explained for Beginners"
date: 2024-06-07 07:15:02
categories: [generative-ai]
tags: [LLM, Top-p sampling, Top-K sampling, nucleus sampling, decoding, generative AI]
description: "Understand how Top-K and Top-p (nucleus) sampling control creativity, coherence, and token selection in Large Language Models like GPT-3 and GPT-4."
---

**TL;DR:** **Top-K sampling** restricts next-token choices to a fixed `K` highest-probability tokens, whereas **Top-p (nucleus) sampling** dynamically selects the smallest set of top tokens whose cumulative probability reaches `p`, balancing creativity and coherence across different prompt entropies.

---

When generating text, an LLM predicts a probability distribution over its entire vocabulary at every token step. Choosing how to sample from that distribution has a major impact on output quality.

### Top-K vs. Top-p (Nucleus) Sampling

| Parameter | How It Works | Best When |
| :--- | :--- | :--- |
| **Top-K (`K`)** | Keeps only the fixed top `K` most likely tokens at every step | You want a strict upper bound on candidate vocabulary size |
| **Top-p (`p`)** | Keeps the smallest dynamic set of top tokens whose cumulative probability `≥ p` | Prompt certainty varies, narrowing choices on factual prompts and widening them on open-ended tasks |

### Video Breakdown

* **0:00** - What is Top-K Sampling?
* **2:10** - What is Top-p (Nucleus) Sampling?
* **4:42** - Comparing Top-p and Top-K Sampling with practical examples and selection tips

## To view the video
* [Click here](https://www.youtube.com/watch?v=_3DWwb96exY){:target="_blank"}
* Click on the image below

[![LLM Basics: Top-p vs. Top-K Sampling Explained for Beginners](https://img.youtube.com/vi/_3DWwb96exY/0.jpg)](https://www.youtube.com/watch?v=_3DWwb96exY){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
