---
title: "How to Chat with YouTube Videos Using LlamaIndex, Llama 2, OpenAI Whisper & Python"
date: 2023-11-06 06:00:19
categories: [generative-ai]
tags: [YouTube chatbot, LlamaIndex, Llama 2, OpenAI Whisper, Astra DB, RAG, Python]
description: "Build a YouTube video Q&A chatbot in Python using OpenAI Whisper for transcription, Apache Cassandra / Astra DB for vector storage, LlamaIndex, and Llama 2."
---

**TL;DR:** Turn any YouTube video into an interactive Q&A chatbot by transcribing audio with **OpenAI Whisper**, indexing transcript embeddings in **Astra DB (Apache Cassandra)** via **LlamaIndex**, and answering questions with **Llama 2** (via Gradient).

* **Companion Notebook:** [youtube-q-a-notebook.ipynb on GitHub](https://github.com/bhattbhavesh91/youtube-q-a-gradient-astradb/blob/main/youtube-q-a-notebook.ipynb){:target="_blank"}

---

Long technical talks and lectures contain dense information that is hard to scrub through manually. In this RAG project, we build a complete pipeline to transcribe a YouTube video and query it conversationally.

### Pipeline Overview

1. **Transcribe audio:** Convert the video's spoken audio into clean text with **OpenAI Whisper**.
2. **Index chunks:** Store transcript embeddings in **DataStax Astra DB / Apache Cassandra** through **LlamaIndex**.
3. **Query with Llama 2:** Retrieve relevant transcript segments and synthesize grounded answers using **Llama 2**.

## To view the video
* [Click here](https://www.youtube.com/watch?v=SQFIwDMEJko){:target="_blank"}
* Click on the image below

[![How to Chat with YouTube Videos Using LlamaIndex, Llama 2, OpenAI Whisper & Python](https://img.youtube.com/vi/SQFIwDMEJko/0.jpg)](https://www.youtube.com/watch?v=SQFIwDMEJko){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
