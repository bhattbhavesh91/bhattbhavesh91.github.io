---
title: "Pros & Cons of the Sigmoid Activation Function"
date: 2020-06-29 00:00:00
categories: [deep-learning]
tags: [sigmoid, activation function, vanishing gradient, deep learning, Python]
description: "Examine the strengths of the Sigmoid activation function for probability outputs alongside its drawbacks: vanishing gradients, non-zero-centered outputs, and exp() cost."
---

**TL;DR:** The **Sigmoid** function (`1 / (1 + e⁻ˣ)`) maps values smoothly into `(0, 1)`, ideal for binary classification output layers, but struggles in deep hidden layers due to **vanishing gradients** (max derivative `0.25`) and **non-zero-centered** outputs.

* **Companion Repo:** [bhattbhavesh91/activiation-functions on GitHub](https://github.com/bhattbhavesh91/activiation-functions){:target="_blank"}

---

Understanding why `sigmoid` shines in logistic output layers yet hurts gradient flow in deep hidden stacks explains the entire motivation behind `tanh` and `ReLU`.

## To view the video
* [Click here](https://www.youtube.com/watch?v=84T5l_bGhP0){:target="_blank"}
* Click on the image below

[![Pros & Cons of the Sigmoid Activation Function](https://img.youtube.com/vi/84T5l_bGhP0/0.jpg)](https://www.youtube.com/watch?v=84T5l_bGhP0){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
