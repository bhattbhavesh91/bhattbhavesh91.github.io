---
title: "Why Is ReLU a Non-Linear Activation Function?"
date: 2020-07-12 00:00:00
categories: [deep-learning]
tags: [ReLU, non-linear activation, neural networks, deep learning]
description: "An intuitive mathematical explanation of why f(x) = max(0, x) (ReLU) is strictly non-linear despite looking piecewise linear."
---

**TL;DR:** Even though **ReLU (`f(x) = max(0, x)`)** consists of two straight line segments, it violates additivity (`f(a + b) ≠ f(a) + f(b)` when `a` and `b` have opposite signs), making it a **non-linear** activation capable of universal function approximation.

---

A common misconception is that ReLU looks "linear" because its graph has straight segments. Checking the linearity property `f(-1 + 2) = f(1) = 1`, whereas `f(-1) + f(2) = 0 + 2 = 2`, immediately proves why ReLU introduces true non-linearity into neural networks.

## To view the video
* [Click here](https://www.youtube.com/watch?v=dD07lnA-Rgk){:target="_blank"}
* Click on the image below

[![Why Is ReLU a Non-Linear Activation Function?](https://img.youtube.com/vi/dD07lnA-Rgk/0.jpg)](https://www.youtube.com/watch?v=dD07lnA-Rgk){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
