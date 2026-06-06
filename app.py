import streamlit as st
import pandas as pd
from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification
from scipy.special import softmax

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="AI Sentiment Analyzer",
    page_icon="😊",
    layout="wide"
)

# -------------------------------
# Load Model
# -------------------------------
MODEL = "cardiffnlp/twitter-roberta-base-sentiment"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL)
    return tokenizer, model

tokenizer, model = load_model()

# -------------------------------
# Sidebar
# -------------------------------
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

# -------------------------------
# Main Page
# -------------------------------
st.title("😊 AI Sentiment Analysis Dashboard")

st.write(
    "Analyze the sentiment of any text using a RoBERTa Transformer model."
)

text = st.text_area(
    "Enter text below",
    height=200,
    placeholder="Type your review, comment, tweet, or message..."
)

# -------------------------------
# Prediction
# -------------------------------
if st.button("Analyze Sentiment"):

    if text.strip() == "":
        st.warning("Please enter some text.")
        st.stop()

    with st.spinner("Analyzing..."):

        encoded_text = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        output = model(**encoded_text)

        scores = output.logits.detach().numpy()[0]

        scores = softmax(scores)

        negative = float(scores[0])
        neutral = float(scores[1])
        positive = float(scores[2])

    # ---------------------------
    # Metrics
    # ---------------------------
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

    # ---------------------------
    # Final Result
    # ---------------------------
    highest = max(negative, neutral, positive)

    if highest == positive:
        st.success("Overall Sentiment: POSITIVE 😊")

    elif highest == negative:
        st.error("Overall Sentiment: NEGATIVE 😡")

    else:
        st.info("Overall Sentiment: NEUTRAL 😐")

    # ---------------------------
    # Chart
    # ---------------------------
    df = pd.DataFrame(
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
        df.set_index("Sentiment")
    )

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.caption(
    "Powered by CardiffNLP Twitter RoBERTa Sentiment Model"
)