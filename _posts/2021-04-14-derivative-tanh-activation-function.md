---
title: "Derivative of the Tanh Activation Function in Deep Learning"
date: 2021-04-14 00:00:00
categories: [deep-learning]
tags: [tanh, activation function, calculus, backpropagation, deep learning]
description: "Step-by-step mathematical derivation of the derivative of the hyperbolic tangent (tanh) activation function used in backpropagation."
---

**TL;DR:** A step-by-step derivation showing how `d/dx tanh(x) = 1 - tanh²(x)`, why the `tanh` activation outputs zero-centered values in `(-1, 1)`, and how its derivative behaves during backpropagation.

---

Activation function derivatives control how gradients flow backward through deep neural networks. Here we derive the derivative of the **hyperbolic tangent (`tanh`)** function cleanly from `sinh(x) / cosh(x)`:

```text
tanh(x) = (eˣ - e⁻ˣ) / (eˣ + e⁻ˣ)
d/dx tanh(x) = 1 - tanh²(x)
```

Notice that because `tanh(x)` outputs values centered around `0` in `(-1, 1)`, it often converges faster than standard logistic sigmoid (`(0, 1)`), though large `|x|` values still saturate toward zero gradient.

## To view the video
* [Click here](https://www.youtube.com/watch?v=u0VsKSoSM4Y){:target="_blank"}
* Click on the image below

[![Derivative of the Tanh Activation Function in Deep Learning](https://img.youtube.com/vi/u0VsKSoSM4Y/0.jpg)](https://www.youtube.com/watch?v=u0VsKSoSM4Y){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
