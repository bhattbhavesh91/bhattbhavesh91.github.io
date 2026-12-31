---
title: "Boosting Polars Performance with RAPIDS cuDF: Running Polars on a GPU"
date: 2024-09-17 07:25:00
categories: [data-science]
tags: [Polars, RAPIDS cuDF, NVIDIA GPU, dataframes, data processing, Python]
description: "Run your existing Polars lazy queries on NVIDIA GPUs powered by RAPIDS cuDF for up to 10x faster data processing on large datasets with zero code changes."
---

**TL;DR:** Polars' GPU engine, backed by **NVIDIA RAPIDS cuDF**, accelerates large-scale DataFrame queries by up to **10x** over CPU execution, processing hundreds of millions of rows in seconds with zero rewrites to your existing Polars code.

* **Companion Notebook:** [polars-cudf-gpu-notebook.ipynb on GitHub](https://github.com/bhattbhavesh91/polars-on-gpu/blob/main/polars-cudf-gpu-notebook.ipynb){:target="_blank"}

---

**Polars** is already famous for fast multi-threaded CPU execution in Python. Pairing Polars' lazy API with the **RAPIDS cuDF** GPU engine unlocks GPU-accelerated aggregations, joins, and filters on massive datasets without changing your DataFrame logic.

### Why Polars + RAPIDS cuDF?

* **Zero code rewrites:** Keep your existing Polars expressions and run them on the GPU engine.
* **Massive throughput:** Process hundreds of millions of rows in seconds with up to **10x** speedups compared to CPU execution.
* **Automatic CPU fallback:** Queries seamlessly fall back to CPU for operations not yet supported on GPU.

## To view the video
* [Click here](https://www.youtube.com/watch?v=SFdKFhOjVLQ){:target="_blank"}
* Click on the image below

[![Boosting Polars Performance with RAPIDS cuDF: Running Polars on a GPU](https://img.youtube.com/vi/SFdKFhOjVLQ/0.jpg)](https://www.youtube.com/watch?v=SFdKFhOjVLQ){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
