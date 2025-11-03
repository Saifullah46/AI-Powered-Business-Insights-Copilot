import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from groq import Groq
from dotenv import load_dotenv
import os

# ----------------------------
# Load environment variables
# ----------------------------
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

# Initialize Groq Client
client = Groq(api_key=groq_api_key)

# ----------------------------
# Streamlit App Config
# ----------------------------
st.set_page_config(page_title="AI Business Insights Copilot", page_icon="💼", layout="wide")

st.title("💼 AI-Powered Business Insights Copilot (Groq Edition)")
st.write("Upload your business dataset (CSV format) to generate automated visual insights and ask AI-powered business questions.")

# ----------------------------
# File Upload Section
# ----------------------------
uploaded_file = st.file_uploader("📂 Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file, encoding='latin1', on_bad_lines='skip')
        st.success("✅ Data loaded successfully!")
        st.write("### 🔍 Data Preview")
        st.dataframe(df.head())

        # ----------------------------
        # Auto Visual Insights
        # ----------------------------
        st.subheader("📊 Auto Visual Insights")

        if not df.empty:
            numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
            categorical_cols = df.select_dtypes(include=['object']).columns

            if len(numeric_cols) > 0:
                st.write("### Distribution of Numeric Columns")
                for col in numeric_cols[:3]:
                    fig, ax = plt.subplots()
                    sns.histplot(df[col].dropna(), kde=True, ax=ax, color="skyblue")
                    ax.set_title(f"Distribution of {col}")
                    st.pyplot(fig)

            if len(categorical_cols) > 0:
                st.write("### Top Categories")
                for col in categorical_cols[:2]:
                    top_categories = df[col].value_counts().head(5)
                    fig, ax = plt.subplots()
                    sns.barplot(x=top_categories.values, y=top_categories.index, ax=ax, palette="viridis")
                    ax.set_title(f"Top 5 {col}")
                    st.pyplot(fig)

            if len(numeric_cols) > 1:
                st.write("### Heatmap of Numeric Correlations")
                fig, ax = plt.subplots()
                sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", ax=ax)
                st.pyplot(fig)
        else:
            st.warning("⚠️ No data found in uploaded file.")

        # ----------------------------
        # AI Insights Section
        # ----------------------------
        st.subheader("🧠 AI Insights (Groq LLaMA 3.1)")
        st.write("Ask AI any business-related question about your uploaded dataset.")

        user_query = st.text_input("💬 Enter your question here:")

        if user_query and groq_api_key:
            with st.spinner("Analyzing with AI..."):
                try:
                    prompt = f"""
                    You are an AI data analyst. Analyze the following business dataset and answer user queries.
                    Dataset Preview:
                    {df.head(5).to_markdown()}
                    Question: {user_query}
                    """

                    response = client.chat.completions.create(
                        model="llama-3.1-8b-instant",
                        messages=[{"role": "user", "content": prompt}],
                    )

                    ai_output = response.choices[0].message.content
                    st.success("✅ AI Analysis Complete!")
                    st.write(ai_output)

                except Exception as e:
                    st.error(f"❌ AI request failed: {e}")
        elif not groq_api_key:
            st.warning("⚠️ Please add your GROQ_API_KEY in a .env file.")

    except Exception as e:
        st.error(f"❌ Failed to read CSV file: {e}")
else:
    st.info("📤 Please upload a CSV file to begin analysis.")
