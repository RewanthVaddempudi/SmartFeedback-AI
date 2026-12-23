# SmartFeedback AI

A sentiment and emotion analysis web app powered by **Hugging Face Transformers**, **PyTorch**, **Pandas**, and **Plotly** — available in both **Gradio** (`app.py`) and **Streamlit** (`streamlit_app/app.py`).

[![Live App](https://img.shields.io/badge/Live%20App-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://smartfeedback-ai-gwqc2tk2nl98m5il2qbn7x.streamlit.app/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RewanthVaddempudi/SmartFeedback-AI/blob/main/SmartFeedback_AI.ipynb)

**Live Demo:** https://smartfeedback-ai-gwqc2tk2nl98m5il2qbn7x.streamlit.app/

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

## Free Deployment Options

### 1. Streamlit Community Cloud (Free permanent public URL)
1. Sign in at [share.streamlit.io](https://share.streamlit.io/) with GitHub.
2. Click **Create app** → **Yup, I have an app**.
3. Choose:
   - **Repository:** `RewanthVaddempudi/SmartFeedback-AI`
   - **Branch:** `main`
   - **Main file path:** `streamlit_app/app.py`
4. Click **Deploy!** (uses `streamlit_app/requirements.txt` with CPU-only PyTorch).

### 2. Google Colab (Free Gradio public share link)
Click the **Open in Colab** badge at the top of this README and run the single code cell to launch the original Gradio app with a live `*.gradio.live` link.

## Run Locally (Gradio)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Then open **http://127.0.0.1:7860** in your browser.
