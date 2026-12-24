---
title: "Encrypting Secret Text Inside an Image Using MS-DOS"
date: 2017-11-18 00:00:00
categories: [python]
tags: [steganography, MS-DOS, command line, image file]
description: "A simple Windows command-prompt trick to append and hide plain text inside an image file using copy /b."
---

**TL;DR:** A classic lightweight steganography trick on Windows MS-DOS using `copy /b image.jpg + secret.txt output.jpg` to embed hidden text at the end of an image file without breaking image rendering.

---

Because JPEG decoders stop reading at the end-of-image marker (`FFD9`), appending a small text file onto an image binary via the MS-DOS command prompt leaves the picture viewable while keeping the hidden message readable in a text editor.

## To view the video
* [Click here](https://www.youtube.com/watch?v=1bt_BdSbcZA){:target="_blank"}
* Click on the image below

[![Encrypting Secret Text Inside an Image Using MS-DOS](https://img.youtube.com/vi/1bt_BdSbcZA/0.jpg)](https://www.youtube.com/watch?v=1bt_BdSbcZA){:target="_blank"}

### Want to know more about me?
## Follow Me
<a href="https://twitter.com/_bhaveshbhatt" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/tw.png" width="30"></a>
<a href="https://www.youtube.com/bhaveshbhatt8791/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/ytb.png" width="30"></a>
<a href="https://www.youtube.com/PythonTricks/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/python_logo.png" width="30"></a>
<a href="https://github.com/bhattbhavesh91" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/gthb.png" width="30"></a>
<a href="https://www.linkedin.com/in/bhattbhavesh91/" target="_blank"><img class="ai-subscribed-social-icon" src="/assets/images/lnkdn.png" width="30"></a>
