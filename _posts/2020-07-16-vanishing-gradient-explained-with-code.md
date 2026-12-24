---
title: "Vanishing Gradient Problem Explained with Code in Keras"
date: 2020-07-16 00:00:00
categories: [deep-learning]
tags: [vanishing gradient, sigmoid, tanh, ReLU, Keras, backpropagation, Python]
description: "Demonstrate why deep networks with sigmoid or tanh activations suffer from vanishing gradients during backpropagation using Keras and Python."
---

**TL;DR:** Stacking many layers with **`sigmoid` or `tanh`** activations multiplies derivatives smaller than `1` (at most `0.25` for sigmoid) repeatedly during backpropagation, causing gradients in early layers to vanish toward zero.

* **Companion Repo:** [bhattbhavesh91/vanishing-gradient-problem on GitHub](https://github.com/bhattbhavesh91/vanishing-gradient-problem/){:target="_blank"}

---

When early layers receive near-zero gradients, their weights stop updating and deep networks fail to train. Using a Keras demo, we inspect layer-by-layer weight changes to see vanishing gradients directly in code.

## To view the video
* [Click here](https://www.youtube.com/watch?v=wTyZqtJyp5g){:target="_blank"}
* Click on the image below

[![Vanishing Gradient Problem Explained with Code in Keras](https://img.youtube.com/vi/wTyZqtJyp5g/0.jpg)](https://www.youtube.com/watch?v=wTyZqtJyp5g){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
