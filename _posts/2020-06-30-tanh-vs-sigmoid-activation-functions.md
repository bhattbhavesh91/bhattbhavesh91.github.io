---
title: "Tanh vs. Sigmoid Activation Functions in Neural Networks"
date: 2020-06-30 00:00:00
categories: [deep-learning]
tags: [tanh, sigmoid, activation functions, deep learning, neural networks, Python]
description: "Compare Tanh and Sigmoid activation functions, why Tanh's zero-centered (-1, 1) output and steeper gradient often converge faster than Sigmoid's (0, 1)."
---

**TL;DR:** **`tanh(x)`** outputs **zero-centered** values in `(-1, 1)` with a steeper maximum derivative (`1.0` vs. `0.25` for `sigmoid`), avoiding strictly positive-only activations that cause zig-zagging weight updates in hidden layers.

* **Companion Repo:** [bhattbhavesh91/activiation-functions on GitHub](https://github.com/bhattbhavesh91/activiation-functions){:target="_blank"}

---

While both `sigmoid` and `tanh` share smooth S-shaped curves, centering activations around zero makes `tanh` noticeably easier to optimize in hidden layers (whereas `sigmoid` remains useful for binary probability outputs).

## To view the video
* [Click here](https://www.youtube.com/watch?v=nD5ag-Q1sms){:target="_blank"}
* Click on the image below

[![Tanh vs. Sigmoid Activation Functions in Neural Networks](https://img.youtube.com/vi/nD5ag-Q1sms/0.jpg)](https://www.youtube.com/watch?v=nD5ag-Q1sms){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
