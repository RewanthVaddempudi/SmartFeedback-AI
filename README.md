---
title: SmartFeedback AI
emoji: 💬
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
---

# SmartFeedback AI

A sentiment and emotion analysis web app built with **Gradio**, **Hugging Face Transformers**, **PyTorch**, **Pandas**, and **Plotly**.

## Features

- **Single Review Analyzer**
  - 3-class sentiment classification (`Positive` / `Neutral` / `Negative`) using `cardiffnlp/twitter-roberta-base-sentiment-latest`.
  - Multi-class emotion detection using `j-hartmann/emotion-english-distilroberta-base`.
  - Built-in example reviews and an automated summary insight with a recommended action.
- **Batch CSV Analytics**
  - Upload a CSV file and choose the review column name.
  - Analyzes up to 50 rows per run.
  - Interactive Plotly **pie chart** for sentiment distribution and **bar chart** for emotion distribution.
  - Enriched results table and downloadable `smartfeedback_enriched.csv`.

## Setup & Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Then open **http://127.0.0.1:7860** in your browser.

> Note: On the first run, the two Hugging Face models are downloaded and cached locally.
