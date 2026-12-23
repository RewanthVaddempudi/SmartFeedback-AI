import pandas as pd
import plotly.express as px
import streamlit as st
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
    "Absolutely love this product! Setup took two minutes and support answered my question instantly.",
    "The delivery was delayed by a week and the package arrived damaged. Very disappointed.",
    "It works as described. Nothing extraordinary, but gets the job done for the price.",
    "Wait, did it really just double my battery life overnight? That update was unexpected!",
    "I'm worried about the recent privacy policy changes and whether my data is safe.",
]

st.set_page_config(page_title="SmartFeedback AI", page_icon="💬", layout="wide")


def _get_device() -> int:
    return 0 if torch.cuda.is_available() else -1


@st.cache_resource(show_spinner="Loading sentiment model...")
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


@st.cache_resource(show_spinner="Loading emotion model...")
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


def analyze_text(text: str):
    sentiment_pipe = load_sentiment_pipeline()
    emotion_pipe = load_emotion_pipeline()

    cleaned = text.strip()
    s_raw = sentiment_pipe(cleaned)[0]
    e_raw = emotion_pipe(cleaned)[0]

    s_scores = {_normalize_sentiment(item["label"]): round(float(item["score"]), 4) for item in s_raw}
    e_scores = {item["label"].capitalize(): round(float(item["score"]), 4) for item in e_raw}

    s_scores = dict(sorted(s_scores.items(), key=lambda x: x[1], reverse=True))
    e_scores = dict(sorted(e_scores.items(), key=lambda x: x[1], reverse=True))
    return s_scores, e_scores


st.title("SmartFeedback AI")
st.caption(
    f"Sentiment & emotion intelligence powered by `{SENTIMENT_MODEL}` and `{EMOTION_MODEL}`."
)

tab1, tab2 = st.tabs(["Single Review Analyzer", "Batch CSV Analytics"])

with tab1:
    if "review_text_area" not in st.session_state:
        st.session_state.review_text_area = ""

    def _set_example(text: str):
        st.session_state.review_text_area = text

    col_left, col_right = st.columns(2)

    with col_left:
        review_input = st.text_area(
            "Customer Review",
            placeholder="Paste or type a customer review here...",
            height=150,
            key="review_text_area",
        )
        analyze_clicked = st.button("Analyze Review", type="primary")

        st.markdown("**Example Reviews**")
        for i, ex in enumerate(EXAMPLE_REVIEWS):
            st.button(
                ex,
                key=f"ex_{i}",
                use_container_width=True,
                on_click=_set_example,
                args=(ex,),
            )

    with col_right:
        if analyze_clicked:
            if not review_input or not review_input.strip():
                st.warning("Please enter a review to analyze.")
            else:
                with st.spinner("Analyzing review..."):
                    s_scores, e_scores = analyze_text(review_input)

                top_s_label, top_s_score = next(iter(s_scores.items()))
                top_e_label, top_e_score = next(iter(e_scores.items()))

                st.subheader("Sentiment (3-Class)")
                for label, score in s_scores.items():
                    st.write(f"**{label}** — {score:.1%}")
                    st.progress(min(max(score, 0.0), 1.0))

                st.subheader("Emotion Breakdown")
                for label, score in e_scores.items():
                    icon = EMOTION_EMOJI.get(label.lower(), "💬")
                    st.write(f"{icon} **{label}** — {score:.1%}")
                    st.progress(min(max(score, 0.0), 1.0))

                st.markdown(_build_insight(top_s_label, top_s_score, top_e_label, top_e_score))

with tab2:
    st.write(
        f"Upload a CSV file and enter the column containing customer reviews. "
        f"Up to **{MAX_BATCH_ROWS} rows** will be analyzed per run."
    )

    upload_col, cfg_col = st.columns([2, 1])
    with upload_col:
        uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])
    with cfg_col:
        col_name = st.text_input("Review Column Name", value="review", placeholder="e.g., review, text, feedback")
        run_batch = st.button("Run Batch Analysis", type="primary")

    if run_batch:
        if uploaded_file is None:
            st.error("Please upload a CSV file first.")
        else:
            try:
                df = pd.read_csv(uploaded_file)
            except Exception as exc:
                st.error(f"Could not read CSV file: {exc}")
                df = None

            if df is not None:
                col = (col_name or "").strip()
                if df.empty:
                    st.error("The uploaded CSV file is empty.")
                elif not col:
                    st.error("Please specify the review column name.")
                elif col not in df.columns:
                    st.error(f"Column '{col}' not found. Available columns: {', '.join(map(str, df.columns))}")
                else:
                    work_df = df.head(MAX_BATCH_ROWS).copy()
                    texts = work_df[col].fillna("").astype(str).tolist()

                    sentiment_pipe = load_sentiment_pipeline()
                    emotion_pipe = load_emotion_pipeline()

                    sentiments, sentiment_scores = [], []
                    emotions, emotion_scores = [], []

                    progress = st.progress(0, text="Starting batch analysis...")
                    total = len(texts)
                    for idx, text in enumerate(texts):
                        cleaned = text.strip()
                        if not cleaned:
                            sentiments.append("Neutral")
                            sentiment_scores.append(0.0)
                            emotions.append("Neutral")
                            emotion_scores.append(0.0)
                        else:
                            s_res = sentiment_pipe(cleaned)[0]
                            e_res = emotion_pipe(cleaned)[0]
                            top_s = max(s_res, key=lambda x: x["score"])
                            top_e = max(e_res, key=lambda x: x["score"])
                            sentiments.append(_normalize_sentiment(top_s["label"]))
                            sentiment_scores.append(round(float(top_s["score"]), 4))
                            emotions.append(top_e["label"].capitalize())
                            emotion_scores.append(round(float(top_e["score"]), 4))
                        progress.progress((idx + 1) / total, text=f"Analyzed {idx + 1}/{total} row(s)")
                    progress.empty()

                    work_df["sentiment"] = sentiments
                    work_df["sentiment_confidence"] = sentiment_scores
                    work_df["emotion"] = emotions
                    work_df["emotion_confidence"] = emotion_scores

                    cap_note = (
                        f" (capped at {MAX_BATCH_ROWS} rows from {len(df)} total)."
                        if len(df) > MAX_BATCH_ROWS
                        else "."
                    )
                    st.success(f"Analyzed **{len(work_df)}** row(s) from column **`{col}`**{cap_note}")

                    chart_left, chart_right = st.columns(2)
                    with chart_left:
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
                        st.plotly_chart(sentiment_fig, use_container_width=True)

                    with chart_right:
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
                        st.plotly_chart(emotion_fig, use_container_width=True)

                    st.subheader("Enriched Results")
                    st.dataframe(work_df, use_container_width=True)

                    csv_bytes = work_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="Download Enriched CSV",
                        data=csv_bytes,
                        file_name="smartfeedback_enriched.csv",
                        mime="text/csv",
                    )
