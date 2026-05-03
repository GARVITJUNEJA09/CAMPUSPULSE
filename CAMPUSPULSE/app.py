import streamlit as st
import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import numpy as np

st.set_page_config(page_title="CampusPulse Dashboard", layout="wide")
st.title("CampusPulse Dashboard")
st.caption("Upload a CSV file to train the model, then analyze one feedback sentence")

@st.cache_data
def load_csv(uploaded_file):
    return pd.read_csv(uploaded_file)

uploaded_file = st.file_uploader("Upload your training CSV file", type="csv")

df = None
model = None

if uploaded_file is not None:
    df = load_csv(uploaded_file)

    st.sidebar.header("Filters")

    if "category" in df.columns:
        selected_category = st.sidebar.selectbox(
            "Select Category",
            ["All"] + sorted(df["category"].astype(str).unique().tolist())
        )
    else:
        selected_category = "All"

    if selected_category != "All" and "category" in df.columns:
        filtered_df = df[df["category"].astype(str) == selected_category].copy()
    else:
        filtered_df = df.copy()

    st.subheader("Uploaded Data Preview")
    st.dataframe(filtered_df.head(10), use_container_width=True)

    required_columns = {"feedback", "sentiment"}

    if not required_columns.issubset(df.columns):
        st.error("CSV file must contain 'feedback' and 'sentiment' columns.")
    else:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Rows", len(filtered_df))
        with col2:
            st.metric("Columns", len(filtered_df.columns))
        with col3:
            st.metric("Unique Sentiments", filtered_df["sentiment"].nunique())

        sentiment_counts = filtered_df["sentiment"].astype(str).value_counts().reset_index()
        sentiment_counts.columns = ["sentiment", "count"]

        c1, c2 = st.columns(2)

        with c1:
            st.subheader("Sentiment Distribution")
            fig1 = px.pie(
                sentiment_counts,
                names="sentiment",
                values="count",
                hole=0.35
            )
            st.plotly_chart(fig1, use_container_width=True)

        with c2:
            st.subheader("Sentiment Counts")
            fig2 = px.bar(
                sentiment_counts,
                x="sentiment",
                y="count",
                color="sentiment"
            )
            st.plotly_chart(fig2, use_container_width=True)

        if "category" in filtered_df.columns:
            st.subheader("Category-wise Sentiment View")
            cat_counts = filtered_df.groupby(["category", "sentiment"]).size().reset_index(name="count")
            fig3 = px.bar(
                cat_counts,
                x="category",
                y="count",
                color="sentiment",
                barmode="group"
            )
            st.plotly_chart(fig3, use_container_width=True)

        st.subheader("Word Cloud")
        positive_text = " ".join(
            filtered_df[filtered_df["sentiment"].astype(str).str.lower() == "positive"]["feedback"].astype(str).tolist()
        )

        if positive_text.strip():
            wordcloud = WordCloud(width=1000, height=400, background_color="white").generate(positive_text)
            fig, ax = plt.subplots(figsize=(12, 5))
            ax.imshow(wordcloud, interpolation="bilinear")
            ax.axis("off")
            st.pyplot(fig)
        else:
            st.info("No positive feedback available for word cloud.")

        if st.button("Train Model"):
            X = df["feedback"].astype(str)
            y = df["sentiment"].astype(str)

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

            model = Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english")),
                ("classifier", MultinomialNB())
            ])

            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)

            joblib.dump(model, "sentiment_model.pkl")

            st.success("Model trained and saved as sentiment_model.pkl")
            st.write(f"Test Accuracy: {acc:.2f}")

if os.path.exists("sentiment_model.pkl"):
    st.subheader("Predict One Feedback Sentence")
    user_feedback = st.text_area("Enter feedback here")

    if st.button("Predict Sentiment"):
        if user_feedback.strip() == "":
            st.warning("Please enter some feedback.")
        else:
            model = joblib.load("sentiment_model.pkl")
            prediction = model.predict([user_feedback])[0]
            probs = model.predict_proba([user_feedback])[0]
            classes = model.classes_

            st.success(f"Predicted Sentiment: {prediction}")
            st.write("Confidence Scores:")

            conf_df = pd.DataFrame({
                "sentiment": classes,
                "confidence": probs
            }).sort_values("confidence", ascending=False)

            st.dataframe(conf_df, use_container_width=True)

            conf_fig = px.bar(conf_df, x="sentiment", y="confidence", color="sentiment")
            st.plotly_chart(conf_fig, use_container_width=True)
else:
    st.info("Upload a CSV file and train the model first.")

if df is not None and "feedback" in df.columns:
    with st.expander("View Raw Data"):
        st.dataframe(df, use_container_width=True)