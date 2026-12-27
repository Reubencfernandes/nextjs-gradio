---
title: Next.js on ZeroGPU
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
---

A Next.js page and a Python GPU function in one Space, with `nextjs-gradio`.

- `app.py`: the Python functions. `generate` streams text from a small language model.
- `frontend`: a normal Next.js app. `app/generate.jsx` calls the Python functions.

Run it with `pip install -r requirements.txt` and `python app.py`, then open http://127.0.0.1:7860. Without a GPU, the model runs on the CPU.
