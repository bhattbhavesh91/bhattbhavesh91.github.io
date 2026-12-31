---
title: "Softmax Function in Deep Learning Explained Intuitively"
date: 2020-08-09 00:00:00
categories: [deep-learning]
tags: [Softmax, activation function, multi-class classification, deep learning, neural networks]
description: "Understand how the Softmax (normalized exponential) function converts raw logits into a valid probability distribution for multi-class classification."
---

**TL;DR:** The **Softmax** function transforms a vector of `K` arbitrary real-valued logits into a probability distribution of `K` positive values that sum to `1`, making it the standard output layer for multi-class classification and Transformer attention scores.

---

Raw output layer logits can be negative, zero, or arbitrarily large. Exponentiating each logit (`e^(zᵢ)`) and dividing by the sum across all `K` classes guarantees non-negative probabilities summing to `1` while amplifying the largest score smoothly.

## To view the video
* [Click here](https://www.youtube.com/watch?v=EuZZ6plg2Tk){:target="_blank"}
* Click on the image below

[![Softmax Function in Deep Learning Explained Intuitively](https://img.youtube.com/vi/EuZZ6plg2Tk/0.jpg)](https://www.youtube.com/watch?v=EuZZ6plg2Tk){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
