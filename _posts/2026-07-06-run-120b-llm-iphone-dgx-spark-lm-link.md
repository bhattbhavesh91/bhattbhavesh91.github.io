---
title: "Run a 120 Billion Parameter LLM from your iPhone using NVIDIA DGX Spark + LM Studio + LM Link!"
date: 2026-07-06 12:30:09
categories: [generative-ai]
tags: [NVIDIA DGX Spark, LM Studio, LM Link, Tailscale, Local LLM, 120B LLM, iPhone, Locally, GB10, Edge AI]
description: Connect your iPhone to a 120B parameter LLM running locally on NVIDIA DGX Spark using LM Studio, LM Link over Tailscale's encrypted mesh network, and the Locally iOS app.
---

**TL;DR:** Host a **120B parameter LLM** locally on **NVIDIA DGX Spark** (128GB unified memory on the Grace Blackwell GB10 superchip) with **LM Studio**, and stream private, zero-cloud-cost inference directly to a MacBook and an **iPhone** (via the **Locally** iOS app) over **LM Link** and **Tailscale**.

---

Running a 120-billion-parameter language model on a phone directly is impossible, but you can bridge desktop supercomputing with mobile convenience without exposing ports or sending data to cloud providers. In this guide, we connect **NVIDIA DGX Spark** to **LM Studio**, **LM Link**, and **Locally** on iOS.

### Tech Stack

| Component | Role |
| :--- | :--- |
| **NVIDIA DGX Spark** | Local host powered by the Grace Blackwell **GB10** superchip with **128GB unified memory** (1 petaFLOP) |
| **LM Studio** | Downloads and serves the **120B parameter LLM** on DGX Spark and connects via MacBook |
| **LM Link + Tailscale** | End-to-end encrypted mesh networking for private remote inference without exposed ports |
| **Locally (iOS App)** | Streams responses from DGX Spark directly on an **Apple iPhone** |

### Setup Workflow

1. **Configure LM Studio & LM Link on DGX Spark:** Set up LM Studio on the GB10-powered DGX Spark and enable LM Link.
2. **Download the 120B LLM:** Pull the 120B parameter model into LM Studio on the Spark's 128GB unified memory.
3. **Pair MacBook & iPhone:** Set up LM Studio on MacBook and link the **Locally** iOS app on iPhone through LM Link's Tailscale-backed mesh network.
4. **Stream & Benchmark:** Stream responses from DGX Spark to MacBook and run a 120B model speed and latency test directly on iOS.

### Why This Setup Matters

* **100% private:** Prompts and outputs never touch third-party cloud APIs.
* **No exposed public ports:** Tailscale encryption handles device-to-device routing cleanly.
* **Workstation power in your pocket:** Access 120B-class reasoning from mobile devices without recurring token fees.

## To view the video
* [Click here](https://www.youtube.com/watch?v=29wB7M8d7FI){:target="_blank"}
* Click on the image below

[![Run a 120 Billion Parameter LLM from your iPhone using NVIDIA DGX Spark + LM Studio + LM Link!](https://img.youtube.com/vi/29wB7M8d7FI/0.jpg)](https://www.youtube.com/watch?v=29wB7M8d7FI){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
