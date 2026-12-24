---
title: "Nesterov Accelerated Gradient (NAG) Explained Visually"
date: 2020-07-20 00:00:00
categories: [deep-learning]
tags: [Nesterov Accelerated Gradient, NAG, momentum, optimization, gradient descent, deep learning]
description: "How Nesterov Accelerated Gradient (NAG) uses look-ahead gradients to reduce overshooting compared to standard Momentum."
---

**TL;DR:** **Nesterov Accelerated Gradient (NAG)** improves on standard Momentum by computing the gradient at the **look-ahead position** (`w - γ * v`), allowing the optimizer to slow down early before overshooting minima.

---

Standard Momentum pushes blindly down a steep hill and can overshoot the valley floor. By evaluating the slope *after* taking the momentum step first, **NAG** applies an early corrective brake and converges more cleanly.

## To view the video
* [Click here](https://www.youtube.com/watch?v=uHOTRHqnakQ){:target="_blank"}
* Click on the image below

[![Nesterov Accelerated Gradient (NAG) Explained Visually](https://img.youtube.com/vi/uHOTRHqnakQ/0.jpg)](https://www.youtube.com/watch?v=uHOTRHqnakQ){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
