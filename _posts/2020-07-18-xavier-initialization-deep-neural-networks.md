---
title: "Advantages of Xavier (Glorot) Weight Initialization in Neural Networks"
date: 2020-07-18 00:00:00
categories: [deep-learning]
tags: [Xavier initialization, Glorot initialization, weight initialization, deep learning, Keras, Python]
description: "Why Xavier/Glorot weight initialization keeps activation variances balanced across layers and avoids saturated sigmoid or tanh neurons."
---

**TL;DR:** **Xavier (Glorot) initialization** scales initial weights based on layer fan-in and fan-out (`1 / sqrt(n_in)` or `2 / (n_in + n_out)`), keeping activation and gradient variances stable so `tanh`/`sigmoid` neurons don't start saturated.

* **Companion Repo:** [bhattbhavesh91/xavier-initialization-walkthrough on GitHub](https://github.com/bhattbhavesh91/xavier-initialization-walkthrough){:target="_blank"}

---

If initial weights are too large, activations explode into saturated flat tails; if too small, signals shrink to zero across deep layers. **Xavier initialization** balances variance forward and backward right from epoch 0.

## To view the video
* [Click here](https://www.youtube.com/watch?v=NbvytSx8xhQ){:target="_blank"}
* Click on the image below

[![Advantages of Xavier (Glorot) Weight Initialization in Neural Networks](https://img.youtube.com/vi/NbvytSx8xhQ/0.jpg)](https://www.youtube.com/watch?v=NbvytSx8xhQ){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
