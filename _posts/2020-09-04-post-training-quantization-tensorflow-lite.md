---
title: "Post-Training Quantization in TensorFlow Lite (TFLite)"
date: 2020-09-04 00:00:00
categories: [deep-learning]
tags: [TensorFlow Lite, TFLite, quantization, edge AI, model compression, Python]
description: "Shrink TensorFlow Lite model sizes and speed up mobile CPU inference using post-training quantization with minimal accuracy drop."
---

**TL;DR:** **Post-training quantization** in **TensorFlow Lite (TFLite)** converts float32 weights/activations to smaller representations (like float16 or int8), cutting binary size dramatically and accelerating mobile and IoT CPU inference.

* **Companion Notebook:** [tflite-part-2.ipynb on GitHub](https://github.com/bhattbhavesh91/tflite-tutorials/blob/master/tflite-part-2.ipynb){:target="_blank"}

---

Edge and IoT devices have tight RAM, flash storage, and battery constraints. Applying `tf.lite.Optimize.DEFAULT` during TFLite conversion shrinks model footprints significantly with minimal loss in predictive accuracy.

## To view the video
* [Click here](https://www.youtube.com/watch?v=IuyTC-_otGw){:target="_blank"}
* Click on the image below

[![Post-Training Quantization in TensorFlow Lite (TFLite)](https://img.youtube.com/vi/IuyTC-_otGw/0.jpg)](https://www.youtube.com/watch?v=IuyTC-_otGw){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
