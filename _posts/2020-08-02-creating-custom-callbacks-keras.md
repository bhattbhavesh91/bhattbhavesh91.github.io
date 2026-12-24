---
title: "Creating Custom Callbacks in Keras and TensorFlow"
date: 2020-08-02 00:00:00
categories: [deep-learning]
tags: [Keras callbacks, TensorFlow, deep learning, training hooks, Python]
description: "Write custom tf.keras.callbacks.Callback classes in Python to hook into epoch, batch, and training lifecycle events."
---

**TL;DR:** Subclass **`tf.keras.callbacks.Callback`** in Python to inject custom logging, metric thresholds, early-stop rules, or notifications at `on_epoch_end`, `on_batch_end`, and other training hooks.

* **Companion Repo:** [bhattbhavesh91/keras-callback-simple-example on GitHub](https://github.com/bhattbhavesh91/keras-callback-simple-example){:target="_blank"}

---

Built-in Keras callbacks like `ModelCheckpoint` and `EarlyStopping` cover common needs, yet custom callbacks take only ~10 lines of Python when you want custom validation stopping criteria or custom epoch telemetry.

## To view the video
* [Click here](https://www.youtube.com/watch?v=o8bVb9NYzDw){:target="_blank"}
* Click on the image below

[![Creating Custom Callbacks in Keras and TensorFlow](https://img.youtube.com/vi/o8bVb9NYzDw/0.jpg)](https://www.youtube.com/watch?v=o8bVb9NYzDw){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
