---
title: "Rectified Linear Unit (ReLU) Activation Function Explained"
date: 2020-06-30 00:00:00
categories: [deep-learning]
tags: [ReLU, activation function, deep learning, neural networks, Python]
description: "Why ReLU (f(x) = max(0, x)) became the default hidden-layer activation in deep neural networks, computational simplicity, sparsity, and avoiding positive-region saturation."
---

**TL;DR:** **ReLU (`f(x) = max(0, x)`)** replaced `sigmoid` and `tanh` in most hidden layers because it avoids gradient saturation for positive inputs, induces sparse activations, and requires only a cheap threshold check.

* **Companion Repo:** [bhattbhavesh91/activiation-functions on GitHub](https://github.com/bhattbhavesh91/activiation-functions){:target="_blank"}

---

Every deep learning practitioner uses `ReLU`, yet understanding both its strengths (unit gradient on `x > 0`, fast computation) and its edge case (the dying ReLU issue when `x < 0`) is essential for tuning architectures cleanly.

## To view the video
* [Click here](https://www.youtube.com/watch?v=pU_Czj2_RuI){:target="_blank"}
* Click on the image below

[![Rectified Linear Unit (ReLU) Activation Function Explained](https://img.youtube.com/vi/pU_Czj2_RuI/0.jpg)](https://www.youtube.com/watch?v=pU_Czj2_RuI){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
