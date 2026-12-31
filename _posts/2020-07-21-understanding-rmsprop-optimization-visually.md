---
title: "Understanding RMSProp Optimization Algorithm Visually"
date: 2020-07-21 00:00:00
categories: [deep-learning]
tags: [RMSProp, optimization, gradient descent, deep learning, neural networks]
description: "Visual intuition for how the RMSProp optimizer scales parameter learning rates using a moving average of squared gradients."
---

**TL;DR:** **RMSProp** (*Root Mean Square Propagation*) dampens oscillations along steep dimensions and speeds up movement along gentle slopes by dividing each parameter's learning rate by the root mean square of its recent gradients.

---

Unlike plain SGD, which uses the same step size along every axis, or AdaGrad, whose learning rate decays monotonically to zero, **RMSProp** maintains an exponentially weighted moving average of squared gradients so training keeps progressing smoothly.

## To view the video
* [Click here](https://www.youtube.com/watch?v=oYWmIaKX_OY){:target="_blank"}
* Click on the image below

[![Understanding RMSProp Optimization Algorithm Visually](https://img.youtube.com/vi/oYWmIaKX_OY/0.jpg)](https://www.youtube.com/watch?v=oYWmIaKX_OY){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
