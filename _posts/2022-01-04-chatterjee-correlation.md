---
title: "Estimating Non-linear Correlation using Chatterjee's Correlation Coefficient"
date: 2022-01-04 22:00:00
last_modified_at: 2026-12-24
categories: [correlation]
tags: [correlation, chatterjee correlation, non-linear correlation, statistics, python]
description: Learn how Chatterjee's Correlation Coefficient (xi) detects non-linear and non-monotonic functional relationships between two variables where Pearson and Spearman fail.
---

**TL;DR:** **Chatterjee's Correlation Coefficient** (`ξₙ`), introduced by Stanford statistician **Sourav Chatterjee** (*"A New Coefficient of Correlation"*, 2019; *Journal of the American Statistical Association*, 2021), is a fast, nonparametric rank-based metric that detects **general non-linear and non-monotonic functional relationships** between two variables, returning values in `[0, 1]` without distributional assumptions.

---

## Why Traditional Correlation Metrics Fall Short

Standard correlation coefficients only capture restricted types of dependence:

* **Pearson Correlation Coefficient (`r`):** Measures only **linear** relationships and is sensitive to outliers.
* **Spearman's `ρ` and Kendall's `τ`:** Measure **monotonic** relationships (always increasing or always decreasing).

When two variables share a strong non-monotonic functional pattern, such as `Y = X²`, `Y = sin(X)`, or a circular/oscillatory relationship, Pearson, Spearman, and Kendall often return values close to `0`, falsely suggesting independence.

## How Chatterjee's Correlation Coefficient Works

Given `n` paired observations `(Xᵢ, Yᵢ)`:

1. **Sort by `X`:** Order the pairs in ascending order of `X` so that `X₍₁₎ ≤ X₍₂₎ ≤ ... ≤ X₍ₙ₎`, yielding the re-ordered response values `Y₍₁₎, Y₍₂₎, ..., Y₍ₙ₎`.
2. **Rank `Y`:** Compute the rank `rᵢ` of each `Y₍ᵢ₎` among all `Y` values.
3. **Measure adjacent rank jumps:** When there are no ties, the sample coefficient is defined as:

```text
ξₙ(X, Y) = 1 - (3 * Σ |rᵢ₊₁ - rᵢ|) / (n² - 1)   (summed for i = 1 to n - 1)
```

If `Y` is a deterministic function of `X`, sorting by `X` causes consecutive `Y₍ᵢ₎` ranks to vary smoothly, keeping `Σ |rᵢ₊₁ - rᵢ|` small and driving `ξₙ(X, Y)` toward `1`. If `X` and `Y` are independent, consecutive ranks jump erratically and `ξₙ(X, Y)` stays near `0`.

## Key Properties & Comparison

| Property | Pearson (`r`) | Spearman (`ρ`) | Chatterjee (`ξₙ`) |
| :--- | :--- | :--- | :--- |
| **Relationship detected** | Linear | Monotonic | Any functional (linear, non-linear, non-monotonic) |
| **Range** | `[-1, 1]` | `[-1, 1]` | `[0, 1]` (asymptotically) |
| **Symmetry** | Symmetric | Symmetric | **Asymmetric** (`ξₙ(X, Y) ≠ ξₙ(Y, X)`) |
| **Distributional assumptions** | Linearity / bivariate normality for inference | Nonparametric | Nonparametric |
| **Complexity** | `O(n)` | `O(n log n)` | `O(n log n)` |

## Limitations to Keep in Mind

* **Asymmetry is intentional:** `ξₙ(X, Y)` measures how well `Y` can be expressed as a measurable function of `X`, not the reverse.
* **No sign of direction:** Because `ξₙ ∈ [0, 1]`, it tells you the strength of functional dependence, not whether a trend is positive or negative.
* **Sample size sensitivity:** Under heavy noise, larger sample sizes may be needed compared to parametric tests designed specifically for linear trends.

In this video, I'll show you how you can estimate Non-linear Correlation using Chatterjee's Correlation Coefficient.

I hope you all like it 🙂

## To view the video

<p> <a href="https://www.youtube.com/watch?v=rqT_eh8qbvw">Click here to view the video</a>.</p>

<div style="position: relative; padding-bottom: 56.25%; height: 0; overflow: hidden;">
  <iframe loading="lazy" src="https://www.youtube.com/embed/rqT_eh8qbvw" style="position: absolute; top: 0; left: 0; width: 100%; height: 100%; border:0;" allowfullscreen title="YouTube Video"></iframe>
</div>

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>