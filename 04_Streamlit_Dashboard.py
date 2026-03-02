import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords
import json

# ------------- PAGE CONFIG -------------
st.set_page_config(
    page_title="Customer Feedback Insights",
    page_icon="📊",
    layout="wide"
)

# ------------- LOAD DATA -------------
DATA_PATH = "data/processed/reviews_clean.csv"
THEME_PATH = "results/theme_samples.txt"
SUMMARY_PATH = "results/llm_summaries.txt"
METRICS_PATH = "results/sentiment_metrics.json"

df = pd.read_csv(DATA_PATH)

with open(THEME_PATH, "r", encoding="utf-8") as f:
    themes = f.read()

with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
    summaries = f.read()

with open(METRICS_PATH, "r", encoding="utf-8") as f:
    metrics = json.load(f)

# ------------- CSS STYLING -------------
st.markdown(
    """
    <style>
        .metric-card {
            padding: 18px;
            border-radius: 15px;
            color: white;
            font-weight: bold;
            text-align: center;
        }
        .blue { background: linear-gradient(135deg,#3498DB,#1F618D); }
        .green { background: linear-gradient(135deg,#27AE60,#1E8449); }
        .red { background: linear-gradient(135deg,#E74C3C,#922B21); }
        .yellow { background: linear-gradient(135deg,#F1C40F,#B7950B); }
    </style>
    """,
    unsafe_allow_html=True
)

# ------------- HEADER -------------
st.markdown("<h1 style='text-align:center;'>✨ Customer Feedback Insights Dashboard ✨</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align:center;color:gray;'>End-to-end NLP pipeline with Classical ML + LLMs</h4>", unsafe_allow_html=True)
st.markdown("---")

# ------------- SIDEBAR FILTERS -------------
st.sidebar.header("🔧 Dashboard Controls")
sentiment_filter = st.sidebar.selectbox("Filter Sentiment", ["All", "Positive", "Negative"])

if sentiment_filter == "Positive":
    display_df = df[df["sentiment"] == 1]
elif sentiment_filter == "Negative":
    display_df = df[df["sentiment"] == 0]
else:
    display_df = df

# ------------- KPI CARDS -------------
total_reviews = len(df)
pos_reviews = len(df[df["sentiment"] == 1])
neg_reviews = len(df[df["sentiment"] == 0])
sentiment_score = round(df["sentiment"].mean() * 100, 2)

c1, c2, c3, c4 = st.columns(4)
c1.markdown(f"<div class='metric-card blue'>Total Reviews<br>{total_reviews}</div>", unsafe_allow_html=True)
c2.markdown(f"<div class='metric-card green'>Positive Reviews<br>{pos_reviews}</div>", unsafe_allow_html=True)
c3.markdown(f"<div class='metric-card red'>Negative Reviews<br>{neg_reviews}</div>", unsafe_allow_html=True)
c4.markdown(f"<div class='metric-card yellow'>Overall Positive %<br>{sentiment_score}%</div>", unsafe_allow_html=True)

st.markdown("---")

# ------------- TABS -------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 Sentiment Overview",
    "🔎 Search Reviews",
    "☁ WordCloud & Keywords",
    "🤖 LLM Insights",
    "📉 Model Performance",
    "📥 Download"
])

# ------------- TAB 1: SENTIMENT OVERVIEW -------------
with tab1:
    st.subheader("📊 Sentiment Gauge")

    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=sentiment_score,
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#1ABC9C"},
                "steps": [
                    {"range": [0, 40], "color": "#E74C3C"},
                    {"range": [40, 70], "color": "#F1C40F"},
                    {"range": [70, 100], "color": "#2ECC71"},
                ],
            },
        )
    )
    st.plotly_chart(fig_gauge, use_container_width=True)

    c5, c6 = st.columns(2)

    with c5:
        st.subheader("👍 Positive vs 👎 Negative")
        fig_pie = px.pie(
            df,
            names="sentiment",
            color="sentiment",
            color_discrete_map={0: "#E74C3C", 1: "#2ECC71"},
        )
        fig_pie.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_pie, use_container_width=True)

    with c6:
        st.subheader("📝 Review Length Distribution")
        fig_hist = px.histogram(
            df,
            x="review_len",
            nbins=60,
            title="Distribution of Review Lengths",
            color_discrete_sequence=["#8E44AD"]
        )
        st.plotly_chart(fig_hist, use_container_width=True)

# ------------- TAB 2: SEARCH REVIEWS -------------
with tab2:
    st.subheader("🔎 Search Reviews by Keyword")
    keyword = st.text_input("Enter a keyword (e.g., 'delivery', 'taste', 'refund')")

    if keyword:
        results = display_df[display_df["Text"].str.contains(keyword, case=False, na=False)]
        st.write(f"Found **{len(results)}** matching reviews:")
        st.dataframe(results[["Text", "sentiment"]])
    else:
        st.info("Type a keyword above to search relevant reviews.")

# ------------- TAB 3: WORDCLOUD & KEYWORDS -------------
with tab3:
    st.subheader("☁ WordCloud (Memory-Safe Version)")

    # ---- MEMORY-SAFE WORDCLOUD ----
    subset = df["Text"].astype(str).head(1000)     # Limit to 1000 reviews
    display_text = " ".join(subset)[:5000]         # Limit to 5000 characters

    wc = WordCloud(
        background_color="white",
        colormap="rainbow",
        max_words=60,
        width=900,
        height=400
    ).generate(display_text)

    plt.figure(figsize=(10, 4))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    st.pyplot(plt)

    st.subheader("📊 Top Keywords (Positive vs Negative)")

    nltk.download("stopwords", quiet=True)
    stop_words = set(stopwords.words("english"))

    # ---- MEMORY-SAFE TOP WORDS ----
    def top_words(text_series, n=15):
        # Limit to 2000 reviews to avoid memory explosion
        subset = text_series.astype(str).head(2000)
        text_block = " ".join(subset).lower()[:20000]  # Limit size
        words = text_block.split()
        words = [w for w in words if w not in stop_words and len(w) > 3]
        return pd.Series(words).value_counts().head(n)

    pos_top = top_words(df[df["sentiment"] == 1]["Text"])
    neg_top = top_words(df[df["sentiment"] == 0]["Text"])

    c7, c8 = st.columns(2)
    with c7:
        st.write("😊 **Positive Reviews**")
        st.bar_chart(pos_top)

    with c8:
        st.write("😡 **Negative Reviews**")
        st.bar_chart(neg_top)

# ------------- TAB 4: LLM INSIGHTS -------------
with tab4:
    st.subheader("🎯 LLM-Extracted Themes")
    st.code(themes, language="text")

    st.subheader("📝 LLM Summaries")
    st.code(summaries, language="text")

# ------------- TAB 5: MODEL PERFORMANCE -------------
with tab5:
    st.subheader("📉 Classical Sentiment Model Performance (TF-IDF + Logistic Regression)")

    acc = metrics["accuracy"]
    st.write(f"**Accuracy:** {acc:.4f}")

    report = pd.DataFrame(metrics["report"]).T
    st.dataframe(report)

# ------------- TAB 6: DOWNLOADS -------------
with tab6:
    st.subheader("📥 Download Project Artifacts")

    st.download_button(
        "⬇️ Download Cleaned Dataset (CSV)",
        data=df.to_csv(index=False),
        file_name="reviews_clean.csv",
        mime="text/csv"
    )

    st.download_button(
        "⬇️ Download LLM Themes (TXT)",
        data=themes,
        file_name="llm_themes.txt",
        mime="text/plain"
    )

    st.download_button(
        "⬇️ Download LLM Summaries (TXT)",
        data=summaries,
        file_name="llm_summaries.txt",
        mime="text/plain"
    )

st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:gray;'>Dashboard powered by TF-IDF + Logistic Regression and Llama 3.1 via Groq</p>",
    unsafe_allow_html=True
)
