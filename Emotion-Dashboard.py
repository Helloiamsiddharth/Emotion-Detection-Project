import streamlit as st
import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification
import numpy as np
import plotly.express as px
import pandas as pd

# -----------------------------
# Load tokenizer & model safely
# -----------------------------
@st.cache_resource
def load_model():
    tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
    # Make sure this folder has pytorch_model.bin
    model = RobertaForSequenceClassification.from_pretrained("./results/model")  
    model.eval()  # critical to avoid meta tensor issues
    return tokenizer, model

tokenizer, model = load_model()

# -----------------------------
# Page styling
# -----------------------------
st.set_page_config(page_title="Patient Feedback Analyzer", page_icon="🩺", layout="wide")

st.markdown("""
<style>
.main {background-color: #f5f7fa;}
h1 {color: #2e4057; text-align: center;}
.stButton>button {background-color: #4CAF50; color:white; font-weight:bold;}
.stTextArea>textarea {background-color: #ffffff; border-radius: 8px;}
</style>
""", unsafe_allow_html=True)

st.title("🏥 Patient Feedback Emotion Analyzer")

# -----------------------------
# Sample emotion counts (fake/example data)
# -----------------------------
emotion_counts = {
    "happy": 120,
    "anxious": 45,
    "neutral": 60,
    "frustrated": 30,
    "angry": 25,
    "sad": 15,
    "sarcastic": 5
}

# -----------------------------
# Show metrics in columns
# -----------------------------
st.subheader("Emotion Metrics")
cols = st.columns(7)
for i, emo in enumerate(emotion_counts.keys()):
    cols[i].metric(label=emo.capitalize(), value=emotion_counts[emo])

# -----------------------------
# Pie chart for emotions
# -----------------------------
st.subheader("Emotion Distribution")
df_counts = pd.DataFrame({
    "emotion": list(emotion_counts.keys()),
    "count": list(emotion_counts.values())
})
fig = px.pie(df_counts, names='emotion', values='count', color='emotion',
             color_discrete_map={
                 "happy": "#4CAF50",
                 "anxious": "#FF9800",
                 "neutral": "#9E9E9E",
                 "frustrated": "#F44336",
                 "angry": "#B71C1C",
                 "sad": "#2196F3",
                 "sarcastic": "#9C27B0"
             })
st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# User input
# -----------------------------
st.subheader("Enter patient feedback:")
user_input = st.text_area("Feedback", height=150, placeholder="Type something like 'I AM FINE!!!'...")

# -----------------------------
# Classify emotion safely
# -----------------------------
def classify_emotion(text):
    # Match training preprocessing: wrap in list
    inputs = tokenizer([text], padding=True, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits.detach(), dim=-1).cpu().numpy()[0]
        pred_label = probs.argmax()
    # Map label indices to emotion names (match your label encoder order)
    emotion_map = {
        0: "angry",
        1: "anxious",
        2: "frustrated",
        3: "happy",
        4: "neutral",
        5: "sad",
        6: "sarcastic"
    }
    return emotion_map[pred_label]

# -----------------------------
# Submit button
# -----------------------------
if st.button("Analyze Emotion") and user_input.strip() != "":
    emotion = classify_emotion(user_input)
    
    # Color-coded emotion display
    color_map = {
        "happy": "#4CAF50",
        "anxious": "#FF9800",
        "neutral": "#9E9E9E",
        "frustrated": "#F44336",
        "angry": "#B71C1C",
        "sad": "#2196F3",
        "sarcastic": "#9C27B0"
    }

    st.markdown(f"### Predicted Emotion: **{emotion.upper()}**")
    st.markdown(f"<h2 style='color:{color_map[emotion]}; text-align:center;'>{emotion.upper()}</h2>", unsafe_allow_html=True)

# -----------------------------
# Optional: sample feedback table
# -----------------------------
st.subheader("Sample Previous Feedback")
if st.checkbox("Show sample data"):
    sample_data = [
        {"feedback": "I AM FINE!!!", "emotion": "frustrated"},
        {"feedback": "The doctors were amazing", "emotion": "happy"},
        {"feedback": "I waited for 3 hours!!!", "emotion": "angry"},
        {"feedback": "Sure, that was exactly what I wanted", "emotion": "sarcastic"}
    ]
    st.table(sample_data)
