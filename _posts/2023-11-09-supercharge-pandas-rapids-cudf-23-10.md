---
title: "Supercharge Your Pandas Code with RAPIDS cuDF 23.10 & Pandas Accelerator Mode"
date: 2023-11-09 05:15:00
categories: [data-science]
tags: [RAPIDS cuDF, pandas, NVIDIA GPU, data processing, Python]
description: "Accelerate existing pandas workflows by up to 150x with zero code changes using RAPIDS cuDF 23.10 and cudf.pandas accelerator mode."
---

**TL;DR:** **RAPIDS cuDF 23.10** introduces **pandas accelerator mode (`cudf.pandas`)**, speeding up standard pandas workflows by nearly **150x** on NVIDIA GPUs with zero changes to your DataFrame code and automatic CPU fallback.

* **Companion Notebook:** [rapids-23-10-cudf-pandas-accelerator-mode-notebook.ipynb on GitHub](https://github.com/bhattbhavesh91/rapids-cudf-23-10-release-demo/blob/main/rapids-23-10-cudf-pandas-accelerator-mode-notebook.ipynb){:target="_blank"}

---

Large pandas pipelines often stall on single-threaded CPU bottlenecks. With **RAPIDS cuDF 23.10**, loading the `cudf.pandas` extension accelerates supported operations on the GPU while transparently falling back to CPU pandas for everything else.

### Key Highlights

* **Zero code rewrites:** Keep `import pandas as pd` and all existing pandas syntax.
* **Massive GPU speedups:** Up to ~150x faster aggregations, joins, and transforms on large datasets.
* **Seamless fallback:** Unsupported operations run on CPU automatically without crashing your pipeline.

## To view the video
* [Click here](https://www.youtube.com/watch?v=aUK0RLZrWPI){:target="_blank"}
* Click on the image below

[![Supercharge Your Pandas Code with RAPIDS cuDF 23.10 & Pandas Accelerator Mode](https://img.youtube.com/vi/aUK0RLZrWPI/0.jpg)](https://www.youtube.com/watch?v=aUK0RLZrWPI){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
