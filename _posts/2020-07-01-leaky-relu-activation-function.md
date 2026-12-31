---
title: "Leaky ReLU Activation Function in Neural Networks"
date: 2020-07-01 00:00:00
categories: [deep-learning]
tags: [Leaky ReLU, dying ReLU, activation function, deep learning, Python]
description: "How Leaky ReLU solves the 'dying ReLU' problem by allowing a small non-zero slope for negative pre-activations."
---

**TL;DR:** **Leaky ReLU (`f(x) = max(αx, x)` with small `α` such as `0.01`)** fixes the **dying ReLU** problem by keeping a small non-zero gradient when `x < 0` so inactive neurons can still recover during training.

* **Companion Repo:** [bhattbhavesh91/activiation-functions on GitHub](https://github.com/bhattbhavesh91/activiation-functions){:target="_blank"}

---

Standard ReLU outputs `0` (with zero gradient) for all negative inputs, so if a neuron's weights shift negative across all samples, it can permanently stop learning. **Leaky ReLU** keeps gradients flowing across the negative region.

## To view the video
* [Click here](https://www.youtube.com/watch?v=sNDJrzK1H0A){:target="_blank"}
* Click on the image below

[![Leaky ReLU Activation Function in Neural Networks](https://img.youtube.com/vi/sNDJrzK1H0A/0.jpg)](https://www.youtube.com/watch?v=sNDJrzK1H0A){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
