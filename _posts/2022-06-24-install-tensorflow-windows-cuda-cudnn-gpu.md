---
title: "Installing TensorFlow on Windows with CUDA, cuDNN & GPU Support"
date: 2022-06-24 00:00:00
categories: [deep-learning]
tags: [TensorFlow, CUDA, cuDNN, Windows, GPU setup, deep learning]
description: "Step-by-step guide to configuring NVIDIA CUDA, cuDNN, and TensorFlow GPU support on Windows."
---

**TL;DR:** A complete walkthrough for matching NVIDIA GPU drivers, **CUDA**, **cuDNN**, and **TensorFlow** versions on **Windows** so your deep learning models train on the GPU instead of falling back to CPU.

---

Version mismatches between Python, TensorFlow, CUDA, and cuDNN are the most common reason GPU detection fails on Windows. This step-by-step setup guide covers installing compatible NVIDIA libraries and verifying `tf.config.list_physical_devices('GPU')`.

## To view the video
* [Click here](https://www.youtube.com/watch?v=w2bRDhmkh2s){:target="_blank"}
* Click on the image below

[![Installing TensorFlow on Windows with CUDA, cuDNN & GPU Support](https://img.youtube.com/vi/w2bRDhmkh2s/0.jpg)](https://www.youtube.com/watch?v=w2bRDhmkh2s){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
