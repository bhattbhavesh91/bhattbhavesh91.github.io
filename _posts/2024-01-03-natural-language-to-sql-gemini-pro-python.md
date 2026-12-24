---
title: "Natural Language to SQL using Google's Gemini Pro Model and Python"
date: 2024-01-03 08:00:11
categories: [generative-ai]
tags: [Google Gemini, Gemini Pro, text-to-SQL, SQL, Python, database]
description: "Build a Python system that translates plain English questions into SQL queries against a SQL database using Google's Gemini Pro model."
---

**TL;DR:** Connect **Google's Gemini Pro** model to a SQL database in Python so non-technical users can ask plain-English questions and receive accurate SQL queries and answers automatically.

* **Companion Notebook:** [n2sql-google-gemini-notebook.ipynb on GitHub](https://github.com/bhattbhavesh91/n2sql-google-gemini/blob/main/n2sql-google-gemini-notebook.ipynb){:target="_blank"}

---

Writing complex `JOIN` and aggregation queries slows down everyday analytics. In this tutorial, we prompt **Google Gemini Pro** with database schema context in Python to turn natural-language questions into executable SQL.

### What You'll Build

1. **Schema-aware prompt construction:** Pass table and column definitions cleanly to Gemini Pro.
2. **Natural-language query translation:** Generate valid SQL from user questions.
3. **Database execution:** Run the generated SQL safely against your SQL database and inspect results.

## To view the video
* [Click here](https://www.youtube.com/watch?v=NUbYDCqojew){:target="_blank"}
* Click on the image below

[![Natural Language to SQL using Google's Gemini Pro Model and Python](https://img.youtube.com/vi/NUbYDCqojew/0.jpg)](https://www.youtube.com/watch?v=NUbYDCqojew){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
