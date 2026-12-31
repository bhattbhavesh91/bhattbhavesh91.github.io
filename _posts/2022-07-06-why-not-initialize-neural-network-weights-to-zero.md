---
title: "Why Don't We Initialize Neural Network Weights to Zero?"
date: 2022-07-06 00:00:00
categories: [deep-learning]
tags: [weight initialization, backpropagation, neural networks, deep learning, symmetry breaking, Python]
description: "Understand why initializing all weights in a neural network to zero breaks backpropagation through symmetry and stalls learning, with a Python notebook demo."
---

**TL;DR:** Initializing all weights of a neural network to **zero** causes every neuron in a layer to compute the exact same activation and receive the exact same gradient during **backpropagation**, preventing symmetry breaking so the network behaves like a single linear unit.

* **Companion Repo:** [bhattbhavesh91/zero-weight-neural-network-demo on GitHub](https://github.com/bhattbhavesh91/zero-weight-neural-network-demo){:target="_blank"}

---

A classic deep learning interview question asks what happens if you set every weight matrix to `0` before training. In this notebook walkthrough, we trace the forward and backward pass step by step to see symmetry in action.

### What Goes Wrong with Zero Initialization

1. **Identical activations:** Every hidden unit in a layer outputs the exact same value on the forward pass.
2. **Identical gradients:** Backpropagation computes identical weight updates for every hidden unit in that layer.
3. **No feature diversity:** Even after thousands of epochs, neurons remain clones of each other instead of learning distinct features, which is why random initialization (such as Xavier/Glorot or He initialization) is essential.

## To view the video
* [Click here](https://www.youtube.com/watch?v=LBMVyXfZQy0){:target="_blank"}
* Click on the image below

[![Why Don't We Initialize Neural Network Weights to Zero?](https://img.youtube.com/vi/LBMVyXfZQy0/0.jpg)](https://www.youtube.com/watch?v=LBMVyXfZQy0){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
