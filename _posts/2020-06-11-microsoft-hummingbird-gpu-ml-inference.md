---
title: "Accelerate Traditional ML Inference on GPUs with Microsoft Hummingbird"
date: 2020-06-11 00:00:00
categories: [machine-learning]
tags: [Microsoft Hummingbird, PyTorch, scikit-learn, XGBoost, LightGBM, GPU inference, Python]
description: "Compile trained scikit-learn, XGBoost, and LightGBM models into PyTorch tensor computations for fast GPU inference using Microsoft Hummingbird."
---

**TL;DR:** **Microsoft Hummingbird** compiles trained traditional ML models (`scikit-learn`, `XGBoost`, `LightGBM`) directly into **PyTorch tensor operations**, unlocking fast **GPU-accelerated batch inference** without retraining.

* **Companion Repo:** [bhattbhavesh91/hummingbird-demo on GitHub](https://github.com/bhattbhavesh91/hummingbird-demo){:target="_blank"}
* **Upstream Library:** [microsoft/hummingbird on GitHub](https://github.com/microsoft/hummingbird){:target="_blank"}

---

Tree ensembles and scikit-learn pipelines typically infer on CPU even when GPUs sit idle in production. **Hummingbird** translates decision trees and preprocessors into vectorized tensor ops that execute directly on PyTorch GPUs.

## To view the video
* [Click here](https://www.youtube.com/watch?v=U2as6yzmZyU){:target="_blank"}
* Click on the image below

[![Accelerate Traditional ML Inference on GPUs with Microsoft Hummingbird](https://img.youtube.com/vi/U2as6yzmZyU/0.jpg)](https://www.youtube.com/watch?v=U2as6yzmZyU){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
