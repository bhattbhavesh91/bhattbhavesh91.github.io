---
title: "Adam Optimizer (Adaptive Moment Estimation) Explained Visually"
date: 2020-07-21 00:00:00
categories: [deep-learning]
tags: [Adam optimizer, optimization, Momentum, RMSProp, gradient descent, deep learning]
description: "Understand how the Adam optimizer combines Momentum and RMSProp adaptive learning rates for fast, stable neural network training."
---

**TL;DR:** **Adam** (*Adaptive Moment Estimation*) combines **Momentum** (exponentially decaying average of past gradients) with **RMSProp** (exponentially decaying average of squared gradients) plus bias correction, making it the go-to default optimizer in deep learning.

---

Tuning a single global learning rate across parameters with very different gradient scales is hard. **Adam** tracks both the first moment (mean) and second moment (uncentered variance) of gradients per parameter, adapting step sizes automatically.

## To view the video
* [Click here](https://www.youtube.com/watch?v=Syom0iwanHo){:target="_blank"}
* Click on the image below

[![Adam Optimizer (Adaptive Moment Estimation) Explained Visually](https://img.youtube.com/vi/Syom0iwanHo/0.jpg)](https://www.youtube.com/watch?v=Syom0iwanHo){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
