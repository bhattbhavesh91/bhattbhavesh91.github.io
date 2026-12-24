---
title: "Batch Normalization in TensorFlow and Keras"
date: 2020-08-02 00:00:00
categories: [deep-learning]
tags: [Batch Normalization, TensorFlow, Keras, deep learning, training stability, Python]
description: "How BatchNormalization layers stabilize deep neural network training, accelerate convergence, and act as mild regularization in TensorFlow/Keras."
---

**TL;DR:** **Batch Normalization (`tf.keras.layers.BatchNormalization`)** normalizes layer activations per mini-batch (re-centering and re-scaling with learnable `gamma` and `beta`), letting deep networks train with higher learning rates and stronger stability.

* **Companion Repo:** [bhattbhavesh91/batch-normalization-demo on GitHub](https://github.com/bhattbhavesh91/batch-normalization-demo/){:target="_blank"}

---

As earlier layers update during training, the distribution of inputs to deeper layers shifts continuously. Adding **Batch Normalization** layers stabilizes activation scales across epochs and speeds up convergence in TensorFlow/Keras.

## To view the video
* [Click here](https://www.youtube.com/watch?v=UgSi1Xah-c0){:target="_blank"}
* Click on the image below

[![Batch Normalization in TensorFlow and Keras](https://img.youtube.com/vi/UgSi1Xah-c0/0.jpg)](https://www.youtube.com/watch?v=UgSi1Xah-c0){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
