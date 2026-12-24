---
title: "Dropout in Keras to Prevent Overfitting in Neural Networks"
date: 2020-07-18 00:00:00
categories: [deep-learning]
tags: [Dropout, regularization, Keras, TensorFlow, overfitting, deep learning, Python]
description: "How Dropout randomly disables neurons during training in TensorFlow/Keras to reduce co-adaptation and improve generalization."
---

**TL;DR:** **Dropout (`tf.keras.layers.Dropout`)** randomly zeroes a fraction of layer activations during each training step, forcing the network to learn redundant, robust features instead of relying on brittle neuron co-adaptation.

* **Companion Repo:** [bhattbhavesh91/dropout-walkthrough on GitHub](https://github.com/bhattbhavesh91/dropout-walkthrough/){:target="_blank"}

---

Dense neural networks have high capacity and easily memorize small datasets. Adding **Dropout** layers acts like training an exponential ensemble of thinned sub-networks during training while running the full scaled network at inference time.

## To view the video
* [Click here](https://www.youtube.com/watch?v=DNVTeGOMbLE){:target="_blank"}
* Click on the image below

[![Dropout in Keras to Prevent Overfitting in Neural Networks](https://img.youtube.com/vi/DNVTeGOMbLE/0.jpg)](https://www.youtube.com/watch?v=DNVTeGOMbLE){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
