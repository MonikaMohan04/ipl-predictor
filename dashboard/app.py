import streamlit as st
import joblib
import pandas as pd

# Page configuration
st.set_page_config(page_title="IPL Match Predictor", page_icon="🏏", layout="centered")

# Custom CSS for styling
st.markdown("""
    <style>
    .stButton > button {
        background-color: #1f77b4;
        color: white;
        font-weight: bold;
        font-size: 18px;
        padding: 0.6em 2em;
        border-radius: 8px;
        border: none;
        width: 100%;
        margin-top: 10px;
    }
    .stButton > button:hover {
        background-color: #145a86;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# Load models and encoders
clf = joblib.load('models/winner_model.pkl')
reg = joblib.load('models/score_model.pkl')
winner_enc = joblib.load('models/winner_encoders.pkl')
score_enc = joblib.load('models/score_encoders.pkl')

# Title
st.title("🏏 IPL Match Predictor")
st.markdown("Predict the winner and first innings score based on match conditions.")
st.markdown("---")

teams = list(winner_enc['team1'].classes_)
venues = list(winner_enc['venue'].classes_)
cities = list(winner_enc['city'].classes_)

# Layout in two columns
col1, col2 = st.columns(2)

with col1:
    team1 = st.selectbox("Team 1", teams)
    toss_winner = st.selectbox("Toss Winner", teams)
    venue = st.selectbox("Venue", venues)

with col2:
    team2 = st.selectbox("Team 2", teams)
    toss_decision = st.selectbox("Toss Decision", winner_enc['toss_decision'].classes_)
    city = st.selectbox("City", cities)

st.markdown("")

if st.button("🔮 Predict"):
    input_df = pd.DataFrame([{
        'team1': winner_enc['team1'].transform([team1])[0],
        'team2': winner_enc['team2'].transform([team2])[0],
        'toss_winner': winner_enc['toss_winner'].transform([toss_winner])[0],
        'toss_decision': winner_enc['toss_decision'].transform([toss_decision])[0],
        'venue': winner_enc['venue'].transform([venue])[0],
        'city': winner_enc['city'].transform([city])[0],
    }])

    pred = clf.predict(input_df)[0]
    proba = clf.predict_proba(input_df)[0]
    winner_pred = winner_enc['winner'].inverse_transform([pred])[0]
    confidence = round(max(proba) * 100, 1)

    st.success(f"🏆 Predicted Winner: **{winner_pred}** ({confidence}% confidence)")

    score_input = pd.DataFrame([{
        'batting_team': score_enc['batting_team'].transform([team1])[0],
        'bowling_team': score_enc['bowling_team'].transform([team2])[0],
        'venue': score_enc['venue'].transform([venue])[0],
    }])
    score_pred = reg.predict(score_input)[0]
    st.info(f"📊 Predicted First Innings Score: **{round(score_pred)}**")