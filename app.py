import streamlit as st
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax

# ----------------------------------
# PAGE CONFIG
# ----------------------------------
st.set_page_config(
    page_title="AI Sentiment Analysis Dashboard",
    page_icon="😊",
    layout="wide"
)

# ----------------------------------
# LOAD MODEL
# ----------------------------------
MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment"


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    return tokenizer, model


tokenizer, model = load_model()

# ----------------------------------
# SIDEBAR
# ----------------------------------
with st.sidebar:

    st.title("About")

    st.info(
        """
        AI Sentiment Analysis Dashboard

        Model:
        CardiffNLP Twitter RoBERTa

        Classes:
        • Negative
        • Neutral
        • Positive
        """
    )

# ----------------------------------
# SENTIMENT FUNCTION
# ----------------------------------
def analyze_sentiment(text):

    encoded_text = tokenizer(
        str(text),
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        output = model(**encoded_text)

    scores = output.logits.detach().numpy()[0]
    scores = softmax(scores)

    negative = float(scores[0])
    neutral = float(scores[1])
    positive = float(scores[2])

    if positive > negative and positive > neutral:
        sentiment = "Positive 😊"

    elif negative > positive and negative > neutral:
        sentiment = "Negative 😡"

    else:
        sentiment = "Neutral 😐"

    return negative, neutral, positive, sentiment


# ----------------------------------
# TITLE
# ----------------------------------
st.title("😊 AI Sentiment Analysis Dashboard")

st.write(
    "Analyze sentiment using CardiffNLP Twitter RoBERTa Transformer."
)

# ==================================
# SINGLE TEXT ANALYSIS
# ==================================
st.header("✍️ Analyze Single Text")

text = st.text_area(
    "Enter text below",
    height=180,
    placeholder="Type your review, tweet, comment, or message..."
)

if st.button("Analyze Sentiment"):

    if text.strip() == "":
        st.warning("Please enter text.")
    else:

        with st.spinner("Analyzing..."):

            negative, neutral, positive, sentiment = analyze_sentiment(
                text
            )

        st.subheader("Prediction Scores")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Negative 😡",
            f"{negative:.2%}"
        )

        col2.metric(
            "Neutral 😐",
            f"{neutral:.2%}"
        )

        col3.metric(
            "Positive 😊",
            f"{positive:.2%}"
        )

        if "Positive" in sentiment:
            st.success(f"Overall Sentiment: {sentiment}")

        elif "Negative" in sentiment:
            st.error(f"Overall Sentiment: {sentiment}")

        else:
            st.info(f"Overall Sentiment: {sentiment}")

        chart_df = pd.DataFrame(
            {
                "Sentiment": [
                    "Negative",
                    "Neutral",
                    "Positive"
                ],
                "Score": [
                    negative,
                    neutral,
                    positive
                ]
            }
        )

        st.subheader("Visualization")

        st.bar_chart(
            chart_df.set_index("Sentiment")
        )

# ==================================
# FILE ANALYSIS
# ==================================
st.header("📂 Upload CSV or Excel File")

uploaded_file = st.file_uploader(
    "Choose a CSV or Excel file",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:

    try:

        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)

        else:
            df = pd.read_excel(uploaded_file)

        st.subheader("Preview of Uploaded Data")

        st.dataframe(df.head())

        text_column = st.selectbox(
            "Select the text column",
            df.columns
        )

        if st.button("Analyze File"):

            results = []

            progress = st.progress(0)

            total_rows = len(df)

            for idx, value in enumerate(df[text_column]):

                negative, neutral, positive, sentiment = analyze_sentiment(
                    value
                )

                results.append(
                    [
                        negative,
                        neutral,
                        positive,
                        sentiment
                    ]
                )

                progress.progress(
                    (idx + 1) / total_rows
                )

            result_df = pd.DataFrame(
                results,
                columns=[
                    "Negative",
                    "Neutral",
                    "Positive",
                    "Sentiment"
                ]
            )

            final_df = pd.concat(
                [df, result_df],
                axis=1
            )

            st.success("Analysis Complete!")

            st.subheader("Results")

            st.dataframe(final_df)

            st.subheader("Sentiment Distribution")

            sentiment_counts = (
                final_df["Sentiment"]
                .value_counts()
            )

            st.bar_chart(sentiment_counts)

            csv_file = final_df.to_csv(
                index=False
            )

            st.download_button(
                label="📥 Download Results CSV",
                data=csv_file,
                file_name="sentiment_results.csv",
                mime="text/csv"
            )

    except Exception as e:
        st.error(f"Error: {e}")

# ----------------------------------
# FOOTER
# ----------------------------------
st.markdown("---")
st.caption(
    "Powered by CardiffNLP Twitter RoBERTa Sentiment Model"
)