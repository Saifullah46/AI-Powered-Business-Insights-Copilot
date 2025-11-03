import streamlit as st
import pandas as pd
import altair as alt
import os
import sys
import subprocess
from groq import Groq

# --- Auto install 'tabulate' if missing ---
try:
    import tabulate
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "tabulate"])
    import tabulate

# --- Streamlit page setup ---
st.set_page_config(
    page_title="AI-Powered Business Insights Copilot",
    page_icon="💼",
    layout="wide",
)

st.title("💼 AI-Powered Business Insights Copilot")
st.write("Analyze your business data with **AI-powered insights** using Groq’s LLaMA 3 model.")

# --- API Setup ---
api_key = st.secrets.get("GROQ_API_KEY", None)
if not api_key:
    api_key = st.text_input("🔑 Enter your Groq API Key", type="password")
if not api_key:
    st.warning("Please enter your Groq API key to continue.")
    st.stop()

client = Groq(api_key=api_key)

# --- File Upload Section ---
st.markdown("### 📂 Upload your sales dataset (CSV format)")
uploaded_file = st.file_uploader("Drag and drop or browse your file", type=["csv"])

if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file, encoding="latin1")
    except Exception:
        df = pd.read_csv(uploaded_file, encoding="ISO-8859-1")

    st.success("✅ File uploaded successfully!")
    st.dataframe(df.head())

    # --- Auto Visual Insights ---
    st.markdown("### 📊 Auto Visual Insights")

    numeric_cols = df.select_dtypes(include=["number"]).columns
    if len(numeric_cols) >= 2:
        col_x = st.selectbox("Select X-axis", options=numeric_cols, index=0)
        col_y = st.selectbox("Select Y-axis", options=numeric_cols, index=1)

        chart = (
            alt.Chart(df)
            .mark_circle(size=70, color="#1f77b4")
            .encode(
                x=alt.X(col_x, title=col_x),
                y=alt.Y(col_y, title=col_y),
                tooltip=[col_x, col_y],
            )
            .properties(width=550, height=350)
            .interactive()
        )

        st.altair_chart(chart, use_container_width=True)
    else:
        st.info("Not enough numeric columns to generate visualizations.")

    # --- AI Insights Section ---
    st.markdown("### 🤖 Ask AI About Your Data")
    user_question = st.text_input("💬 Enter your business-related question:")

    if user_question:
        with st.spinner("Analyzing with AI..."):
            try:
                system_prompt = """
                You are a data analyst assistant. The user will ask questions about a dataset.
                Use the given dataset insights (like columns, stats, and trends) to give short, clear, and professional answers.

                Rules:
                - Answer concisely in 2–5 lines maximum.
                - Focus only on the data insights.
                - Avoid storytelling, explanations, or code.
                - Do not use phrases like 'As an AI model' or 'Based on the data provided'.
                - Use emojis only if relevant to business KPIs (💰📊📈📉🏆).
                - If the question is about totals or trends, include exact numeric values if calculable.
                - Format the response clearly using markdown and bold numbers.
                """

                user_prompt = f"""
                Dataset Preview:
                {df.head(5).to_markdown(index=False)}

                Columns: {', '.join(df.columns)}

                User Question: {user_question}
                """

                response = client.chat.completions.create(
                    model="llama-3.1-70b-versatile",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.3,
                    max_tokens=400,
                )

                answer = response.choices[0].message.content.strip()
                st.markdown(f"### 💡 AI Insight\n{answer}")

            except Exception as e:
                st.error(f"❌ AI request failed: {e}")

else:
    st.info("👆 Upload a CSV file to get started.")
