---
title: "Faster Data Manipulation Using NVIDIA RAPIDS cuDF"
date: 2020-09-13 00:00:00
categories: [data-science]
tags: [RAPIDS cuDF, NVIDIA GPU, pandas, Apache Arrow, data manipulation, Python]
description: "Speed up large-dataset pandas DataFrame loading, filtering, and aggregation workflows on GPUs using NVIDIA RAPIDS cuDF."
---

**TL;DR:** **NVIDIA RAPIDS cuDF** uses **Apache Arrow** columnar GPU memory to accelerate pandas-style loading, joining, filtering, and grouping on large datasets that bog down CPU pandas.

* **Companion Repo:** [bhattbhavesh91/cuDF-RAPIDS-demo on GitHub](https://github.com/bhattbhavesh91/cuDF-RAPIDS-demo){:target="_blank"}

---

When CSVs and parquet tables grow into tens of millions of rows, pandas CPU operations become painfully slow. **cuDF** mirrors the pandas API while executing DataFrame kernels across thousands of GPU cores.

## To view the video
* [Click here](https://www.youtube.com/watch?v=ZRIjLzsZ2Pc){:target="_blank"}
* Click on the image below

[![Faster Data Manipulation Using NVIDIA RAPIDS cuDF](https://img.youtube.com/vi/ZRIjLzsZ2Pc/0.jpg)](https://www.youtube.com/watch?v=ZRIjLzsZ2Pc){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
