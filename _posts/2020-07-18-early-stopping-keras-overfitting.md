---
title: "Early Stopping in Keras to Prevent Overfitting in Neural Networks"
date: 2020-07-18 00:00:00
categories: [deep-learning]
tags: [Early Stopping, Keras, TensorFlow, overfitting, regularization, Python]
description: "Use tf.keras.callbacks.EarlyStopping in Python to halt training automatically when validation loss stops improving and restore best weights."
---

**TL;DR:** **Early Stopping (`tf.keras.callbacks.EarlyStopping`)** monitors validation metrics (`val_loss` / `val_accuracy`) and stops training once progress stalls for `patience` epochs, preventing overfitting without manually guessing the ideal epoch count.

* **Companion Repo:** [bhattbhavesh91/early-stopping-demo on GitHub](https://github.com/bhattbhavesh91/early-stopping-demo){:target="_blank"}

---

Training for too few epochs leaves a network underfit; training too long memorizes training noise. **Early Stopping** tracks validation performance automatically and can restore the best checkpoint weights (`restore_best_weights=True`).

## To view the video
* [Click here](https://www.youtube.com/watch?v=KKS9m2XChig){:target="_blank"}
* Click on the image below

[![Early Stopping in Keras to Prevent Overfitting in Neural Networks](https://img.youtube.com/vi/KKS9m2XChig/0.jpg)](https://www.youtube.com/watch?v=KKS9m2XChig){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
