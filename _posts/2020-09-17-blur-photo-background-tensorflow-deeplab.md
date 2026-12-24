---
title: "How to Blur Photo Backgrounds Using TensorFlow DeepLab (Portrait Bokeh)"
date: 2020-09-17 00:00:00
categories: [computer-vision]
tags: [TensorFlow, DeepLab, semantic segmentation, portrait mode, bokeh, computer vision, Python]
description: "Create a smartphone-style portrait mode background blur (bokeh effect) in Python using DeepLab semantic segmentation models in TensorFlow."
---

**TL;DR:** Implement a DSLR/smartphone-style **portrait background blur** in Python by running **DeepLab** semantic segmentation in **TensorFlow** to separate foreground people from the background and applying Gaussian blur only to background pixels.

* **Companion Notebook:** [background-blur-notebook.ipynb on GitHub](https://github.com/bhattbhavesh91/portrait-mode-tensorflow/blob/master/background-blur-notebook.ipynb){:target="_blank"}

---

Semantic segmentation predicts a per-pixel class mask across an image. Using a pretrained **DeepLab** TensorFlow model, we extract the foreground person mask and blend a sharply focused subject onto a blurred background.

## To view the video
* [Click here](https://www.youtube.com/watch?v=75wSW5dBQZs){:target="_blank"}
* Click on the image below

[![How to Blur Photo Backgrounds Using TensorFlow DeepLab (Portrait Bokeh)](https://img.youtube.com/vi/75wSW5dBQZs/0.jpg)](https://www.youtube.com/watch?v=75wSW5dBQZs){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
