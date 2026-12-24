---
title: "Hyperparameters C & Gamma in Support Vector Machines (SVM)"
date: 2021-01-13 00:00:00
categories: [machine-learning]
tags: [SVM, Support Vector Machine, hyperparameters, C, gamma, RBF kernel, Python]
description: "An intuitive explanation and Python demo of how C and gamma control margin width, decision boundary curvature, and overfitting in RBF-kernel SVMs."
---

**TL;DR:** In an RBF-kernel **Support Vector Machine (SVM)**, **`C`** controls the penalty for misclassifications (margin hardness vs. bias-variance), while **`gamma`** controls how far a single training sample's influence reaches (smooth vs. tightly curved decision boundaries).

* **Companion Repo:** [bhattbhavesh91/svm-c-gamma-hyperparameters-tutorial on GitHub](https://github.com/bhattbhavesh91/svm-c-gamma-hyperparameters-tutorial){:target="_blank"}

---

Tuning an RBF-kernel SVM comes down to understanding the interaction between `C` and `gamma`:

| Hyperparameter | Low Value | High Value |
| :--- | :--- | :--- |
| **`C`** (regularization) | Wider margin, allows more training misclassifications (higher bias, lower variance) | Narrower margin, tries to classify every point correctly (risks overfitting) |
| **`gamma`** (kernel width) | Broad Gaussian influence, smoother decision boundary | Tight influence around support vectors, wiggly islands (risks overfitting) |

## To view the video
* [Click here](https://www.youtube.com/watch?v=fqhHBCfNy6s){:target="_blank"}
* Click on the image below

[![Hyperparameters C & Gamma in Support Vector Machines (SVM)](https://img.youtube.com/vi/fqhHBCfNy6s/0.jpg)](https://www.youtube.com/watch?v=fqhHBCfNy6s){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
