import os
import tempfile
from functools import lru_cache

import gradio as gr
import pandas as pd
import plotly.express as px
import torch
from transformers import pipeline

SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"
MAX_BATCH_ROWS = 50

SENTIMENT_LABEL_MAP = {
    "positive": "Positive",
    "neutral": "Neutral",
    "negative": "Negative",
    "label_2": "Positive",
    "label_1": "Neutral",
    "label_0": "Negative",
}

SENTIMENT_COLORS = {
    "Positive": "#22c55e",
    "Neutral": "#94a3b8",
    "Negative": "#ef4444",
}

EMOTION_EMOJI = {
    "joy": "😄",
    "anger": "😠",
    "sadness": "😢",
    "fear": "😨",
    "surprise": "😲",
    "disgust": "🤢",
    "neutral": "😐",
}

EXAMPLE_REVIEWS = [
    ["Absolutely love this product! Setup took two minutes and support answered my question instantly."],
    ["The delivery was delayed by a week and the package arrived damaged. Very disappointed."],
    ["It works as described. Nothing extraordinary, but gets the job done for the price."],
    ["Wait, did it really just double my battery life overnight? That update was unexpected!"],
    ["I'm worried about the recent privacy policy changes and whether my data is safe."],
]


def _get_device() -> int:
    return 0 if torch.cuda.is_available() else -1


@lru_cache(maxsize=1)
def load_sentiment_pipeline():
    return pipeline(
        "sentiment-analysis",
        model=SENTIMENT_MODEL,
        tokenizer=SENTIMENT_MODEL,
        top_k=None,
        truncation=True,
        max_length=512,
        device=_get_device(),
    )


@lru_cache(maxsize=1)
def load_emotion_pipeline():
    return pipeline(
        "text-classification",
        model=EMOTION_MODEL,
        tokenizer=EMOTION_MODEL,
        top_k=None,
        truncation=True,
        max_length=512,
        device=_get_device(),
    )


def _normalize_sentiment(label: str) -> str:
    return SENTIMENT_LABEL_MAP.get(label.strip().lower(), label.capitalize())


def _build_insight(sentiment_label: str, sentiment_score: float, emotion_label: str, emotion_score: float) -> str:
    emo_key = emotion_label.lower()
    emo_icon = EMOTION_EMOJI.get(emo_key, "💬")

    if sentiment_label == "Positive":
        action = "Strong candidate for a testimonial, case study, or referral prompt."
    elif sentiment_label == "Negative":
        if emo_key == "anger":
            action = "High urgency: prioritize outreach and offer a concrete resolution."
        elif emo_key in {"fear", "sadness"}:
            action = "Respond empathetically, reassure the customer, and clarify next steps."
        elif emo_key == "disgust":
            action = "Investigate product quality or policy friction immediately."
        else:
            action = "Follow up to gather specifics and turn the experience around."
    else:
        action = "Opportunity to probe for what would turn a neutral experience into delight."

    return (
        f"### Summary Insight\n"
        f"- **Sentiment:** **{sentiment_label}** ({sentiment_score:.1%} confidence)\n"
        f"- **Dominant Emotion:** {emo_icon} **{emotion_label.capitalize()}** ({emotion_score:.1%} confidence)\n"
        f"- **Recommended Action:** {action}"
    )


def analyze_single(text: str):
    if not text or not text.strip():
        return {}, {}, "Please enter a review to analyze."

    sentiment_pipe = load_sentiment_pipeline()
    emotion_pipe = load_emotion_pipeline()

    cleaned = text.strip()
    s_raw = sentiment_pipe(cleaned)[0]
    e_raw = emotion_pipe(cleaned)[0]

    s_scores = {_normalize_sentiment(item["label"]): round(float(item["score"]), 4) for item in s_raw}
    e_scores = {item["label"].capitalize(): round(float(item["score"]), 4) for item in e_raw}

    # Sort descending so the top prediction is clear
    s_scores = dict(sorted(s_scores.items(), key=lambda x: x[1], reverse=True))
    e_scores = dict(sorted(e_scores.items(), key=lambda x: x[1], reverse=True))

    top_s_label, top_s_score = next(iter(s_scores.items()))
    top_e_label, top_e_score = next(iter(e_scores.items()))

    insight = _build_insight(top_s_label, top_s_score, top_e_label, top_e_score)
    return s_scores, e_scores, insight


def analyze_batch(csv_file, column_name: str):
    if csv_file is None:
        raise gr.Error("Please upload a CSV file first.")

    file_path = csv_file if isinstance(csv_file, str) else csv_file.name
    try:
        df = pd.read_csv(file_path)
    except Exception as exc:
        raise gr.Error(f"Could not read CSV file: {exc}")

    if df.empty:
        raise gr.Error("The uploaded CSV file is empty.")

    col = (column_name or "").strip()
    if not col:
        raise gr.Error("Please specify the review column name.")
    if col not in df.columns:
        available = ", ".join(map(str, df.columns.tolist()))
        raise gr.Error(f"Column '{col}' not found. Available columns: {available}")

    work_df = df.head(MAX_BATCH_ROWS).copy()
    texts = work_df[col].fillna("").astype(str).tolist()

    sentiment_pipe = load_sentiment_pipeline()
    emotion_pipe = load_emotion_pipeline()

    sentiments, sentiment_scores = [], []
    emotions, emotion_scores = [], []

    for text in texts:
        cleaned = text.strip()
        if not cleaned:
            sentiments.append("Neutral")
            sentiment_scores.append(0.0)
            emotions.append("Neutral")
            emotion_scores.append(0.0)
            continue

        s_res = sentiment_pipe(cleaned)[0]
        e_res = emotion_pipe(cleaned)[0]

        top_s = max(s_res, key=lambda x: x["score"])
        top_e = max(e_res, key=lambda x: x["score"])

        sentiments.append(_normalize_sentiment(top_s["label"]))
        sentiment_scores.append(round(float(top_s["score"]), 4))
        emotions.append(top_e["label"].capitalize())
        emotion_scores.append(round(float(top_e["score"]), 4))

    work_df["sentiment"] = sentiments
    work_df["sentiment_confidence"] = sentiment_scores
    work_df["emotion"] = emotions
    work_df["emotion_confidence"] = emotion_scores

    # Sentiment pie chart
    s_counts = work_df["sentiment"].value_counts().reset_index()
    s_counts.columns = ["Sentiment", "Count"]
    sentiment_fig = px.pie(
        s_counts,
        names="Sentiment",
        values="Count",
        title=f"Sentiment Distribution ({len(work_df)} rows)",
        color="Sentiment",
        color_discrete_map=SENTIMENT_COLORS,
        hole=0.35,
    )
    sentiment_fig.update_traces(textposition="inside", textinfo="percent+label")

    # Emotion bar chart
    e_counts = work_df["emotion"].value_counts().reset_index()
    e_counts.columns = ["Emotion", "Count"]
    emotion_fig = px.bar(
        e_counts,
        x="Emotion",
        y="Count",
        color="Emotion",
        title=f"Emotion Distribution ({len(work_df)} rows)",
        text="Count",
    )
    emotion_fig.update_traces(textposition="outside")
    emotion_fig.update_layout(showlegend=False, xaxis_title="Emotion", yaxis_title="Count")

    # Save enriched CSV to a temporary file for download
    tmp_dir = tempfile.mkdtemp(prefix="smartfeedback_")
    output_csv_path = os.path.join(tmp_dir, "smartfeedback_enriched.csv")
    work_df.to_csv(output_csv_path, index=False)

    note = (
        f"Analyzed **{len(work_df)}** row(s) from column **`{col}`**"
        + (f" (capped at {MAX_BATCH_ROWS} rows from {len(df)} total)." if len(df) > MAX_BATCH_ROWS else ".")
    )
    return note, sentiment_fig, emotion_fig, work_df, output_csv_path


def build_app() -> gr.Blocks:
    with gr.Blocks(title="SmartFeedback AI") as demo:
        gr.Markdown(
            "# SmartFeedback AI\n"
            "Sentiment & emotion intelligence powered by "
            f"`{SENTIMENT_MODEL}` and `{EMOTION_MODEL}`."
        )

        with gr.Tabs():
            with gr.TabItem("Single Review Analyzer"):
                with gr.Row():
                    with gr.Column(scale=2):
                        review_input = gr.Textbox(
                            label="Customer Review",
                            placeholder="Paste or type a customer review here...",
                            lines=5,
                        )
                        analyze_btn = gr.Button("Analyze Review", variant="primary")
                        gr.Examples(
                            examples=EXAMPLE_REVIEWS,
                            inputs=[review_input],
                            label="Example Reviews",
                        )
                    with gr.Column(scale=2):
                        sentiment_out = gr.Label(num_top_classes=3, label="Sentiment (3-Class)")
                        emotion_out = gr.Label(num_top_classes=7, label="Emotion Breakdown")
                insight_out = gr.Markdown(label="Summary Insight")

                analyze_btn.click(
                    fn=analyze_single,
                    inputs=[review_input],
                    outputs=[sentiment_out, emotion_out, insight_out],
                )

            with gr.TabItem("Batch CSV Analytics"):
                gr.Markdown(
                    f"Upload a CSV file and enter the column containing customer reviews. "
                    f"Up to **{MAX_BATCH_ROWS} rows** will be analyzed per run."
                )
                with gr.Row():
                    csv_input = gr.File(
                        label="Upload CSV File",
                        file_types=[".csv"],
                    )
                    with gr.Column():
                        col_input = gr.Textbox(
                            label="Review Column Name",
                            placeholder="e.g., review, text, feedback",
                            value="review",
                        )
                        batch_btn = gr.Button("Run Batch Analysis", variant="primary")

                batch_status = gr.Markdown()

                with gr.Row():
                    sentiment_plot = gr.Plot(label="Sentiment Distribution (Pie)")
                    emotion_plot = gr.Plot(label="Emotion Distribution (Bar)")

                results_table = gr.Dataframe(label="Enriched Results", interactive=False)
                download_csv = gr.File(label="Download Enriched CSV")

                batch_btn.click(
                    fn=analyze_batch,
                    inputs=[csv_input, col_input],
                    outputs=[batch_status, sentiment_plot, emotion_plot, results_table, download_csv],
                )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="127.0.0.1", server_port=7860)
