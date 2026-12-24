---
title: "L2 Regularization with Keras to Reduce Overfitting"
date: 2020-07-17 00:00:00
categories: [deep-learning]
tags: [L2 regularization, weight decay, Keras, TensorFlow, overfitting, Python]
description: "Apply L2 kernel regularization (tf.keras.regularizers.l2) in Keras to penalize large weights and improve neural network generalization."
---

**TL;DR:** **L2 regularization (`kernel_regularizer=tf.keras.regularizers.l2(...)`)** adds the squared magnitude of weights to the loss function, discouraging overly complex decision boundaries and improving generalization on unseen data.

* **Companion Repo:** [bhattbhavesh91/regularization-neural-networks on GitHub](https://github.com/bhattbhavesh91/regularization-neural-networks){:target="_blank"}

---

Unconstrained weights can grow arbitrarily large to fit training noise. Adding an **L2 penalty** keeps weight magnitudes small and smooths the learned function in Keras.

## To view the video
* [Click here](https://www.youtube.com/watch?v=b4HXoFW04-g){:target="_blank"}
* Click on the image below

[![L2 Regularization with Keras to Reduce Overfitting](https://img.youtube.com/vi/b4HXoFW04-g/0.jpg)](https://www.youtube.com/watch?v=b4HXoFW04-g){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
