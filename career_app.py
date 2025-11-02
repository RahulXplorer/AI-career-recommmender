import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
import base64
import os

# 🎨 Set PNG Background
def set_background(png_file):
    if os.path.exists(png_file):
        with open(png_file, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()
        st.markdown(f"""
            <style>
            .stApp {{
                background-image: url("data:image/png;base64,{encoded}");
                background-size: cover;
                background-position: center;
                background-repeat: no-repeat;
                background-attachment: fixed;
            }}
            .white-box {{
                background-color: white;
                padding: 15px 25px;
                border-radius: 12px;
                box-shadow: 0 4px 12px rgba(0,0,0,0.1);
                margin: 20px auto;
                width: fit-content;
                color: #2c2c2c;
                font-weight: 600;
                font-size: 20px;
            }}
            </style>
        """, unsafe_allow_html=True)

set_background("C:/Users/pr597/Downloads/my_background.png")

# 📊 Load and Prepare Dataset
df = pd.read_csv("career_data.csv")

# Split multi-value fields
df['Skills'] = df['Skills'].apply(lambda x: x.split('|'))
df['Interests'] = df['Interests'].apply(lambda x: x.split('|'))

# Encode multi-label features
skill_mlb = MultiLabelBinarizer()
interest_mlb = MultiLabelBinarizer()

X_skills = skill_mlb.fit_transform(df['Skills'])
X_interests = interest_mlb.fit_transform(df['Interests'])

X = pd.concat([pd.DataFrame(X_skills), pd.DataFrame(X_interests)], axis=1)
y = df['Career']

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# 🧊 White Box Helper
def white_box(content, size="20px"):
    st.markdown(f'<div class="white-box" style="font-size:{size};">{content}</div>', unsafe_allow_html=True)

# 🧊 Title
white_box("🎯 AI Career Recommendation System", size="28px")

# 🔁 Single Skill + Multi Interest Inputs
white_box("🛠️ Choose One Skill")
selected_skill = st.selectbox("", skill_mlb.classes_)

white_box("💡 Choose Multiple Interests")
selected_interests = st.multiselect("", interest_mlb.classes_)

# 🚀 Prediction
if st.button("🚀 Recommend Career"):
    input_skills = skill_mlb.transform([[selected_skill]])
    input_interests = interest_mlb.transform([selected_interests])
    user_input = pd.concat([pd.DataFrame(input_skills), pd.DataFrame(input_interests)], axis=1)
    prediction = model.predict(user_input)
    white_box(f"🎓 Recommended Career: <strong>{prediction[0]}</strong>", size="22px")