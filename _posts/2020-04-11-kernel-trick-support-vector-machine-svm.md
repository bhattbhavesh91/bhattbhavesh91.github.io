---
title: "The Kernel Trick in Support Vector Machines (SVM)"
date: 2020-04-11 00:00:00
categories: [machine-learning]
tags: [SVM, Kernel Trick, RBF kernel, polynomial kernel, non-linear classification, Python]
description: "Understand how the Kernel Trick lets Support Vector Machines separate non-linear datasets by computing inner products in higher dimensions implicitly."
---

**TL;DR:** When classes are not linearly separable in input space, the **SVM Kernel Trick** (`RBF`, `polynomial`, `sigmoid`) computes inner products in an implicit higher-dimensional feature space efficiently, drawing non-linear decision boundaries without explicitly materializing high-dimensional coordinates.

* **Companion Repo:** [bhattbhavesh91/svm-kernel-trick on GitHub](https://github.com/bhattbhavesh91/svm-kernel-trick){:target="_blank"}

---

Concentric circles or XOR patterns cannot be separated by a straight line in 2D. Mapping points via a kernel function makes them linearly separable in higher dimensions at low computational cost.

## To view the video
* [Click here](https://www.youtube.com/watch?v=aglNRO18R7g){:target="_blank"}
* Click on the image below

[![The Kernel Trick in Support Vector Machines (SVM)](https://img.youtube.com/vi/aglNRO18R7g/0.jpg)](https://www.youtube.com/watch?v=aglNRO18R7g){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
