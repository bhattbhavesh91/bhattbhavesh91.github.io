---
title: "NumPy vs. Base Python: When Scalar Math Beats np.sqrt"
date: 2021-08-27 00:00:00
categories: [python]
tags: [NumPy, Python performance, math.sqrt, benchmarking, PyTorch DataLoader]
description: "Benchmarking NumPy's sqrt against Python's built-in math.sqrt on scalar values, inspired by Andrej Karpathy's 10% DataLoader speedup tip."
---

**TL;DR:** Inspired by Andrej Karpathy's observation that switching scalar `np.sqrt` calls to Python's built-in `math.sqrt` sped up a PyTorch DataLoader by 10%, this quick benchmark compares **NumPy vs. base Python** for scalar vs. vectorized math.

---

**NumPy** excels at vectorized array operations, yet calling `np.sqrt` on single scalar numbers inside tight Python loops incurs array-dispatch overhead. Benchmarking `math.sqrt` vs. `np.sqrt` shows why knowing when to use scalar stdlib math matters.

## To view the video
* [Click here](https://www.youtube.com/watch?v=1L209EoGxiU){:target="_blank"}
* Click on the image below

[![NumPy vs. Base Python: When Scalar Math Beats np.sqrt](https://img.youtube.com/vi/1L209EoGxiU/0.jpg)](https://www.youtube.com/watch?v=1L209EoGxiU){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
