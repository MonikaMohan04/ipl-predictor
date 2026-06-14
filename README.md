# 🏏 IPL Match Predictor

An end-to-end machine learning project that predicts the **winner** and 
**first innings score** of an IPL match, built on historical match and 
ball-by-ball data and served through an interactive Streamlit dashboard.

---

## 🎯 Overview

Given basic pre-match information — the two teams, toss winner, toss 
decision, venue, and city — this project predicts:
- The **likely winning team**
- The **expected first innings total score**

It demonstrates a complete ML workflow: data exploration, feature 
engineering, model training and evaluation, model persistence, and 
deployment via a web dashboard.

---

## 🧠 How It Works

1. **Data Exploration** (`notebooks/eda.ipynb`) — Explored two datasets:
   - `matches.csv`: match-level data (teams, toss, venue, result)
   - `deliveries.csv`: ball-by-ball data for every IPL match

2. **Winner Prediction Model** — A `RandomForestClassifier` trained on 
   match-level features (`team1`, `team2`, `toss_winner`, `toss_decision`, 
   `venue`, `city`) to predict the match winner.

3. **Score Prediction Model** — A `RandomForestRegressor` trained on 
   aggregated first-innings totals (from ball-by-ball data) using 
   `batting_team`, `bowling_team`, and `venue` to estimate the final score.

4. **Dashboard** (`dashboard/app.py`) — A Streamlit app where users select 
   match conditions via dropdowns and get instant predictions.

---

## 🛠️ Tech Stack

| Component        | Tool/Library          |
|-------------------|------------------------|
| Data handling     | Pandas, NumPy          |
| Modeling          | scikit-learn (Random Forest) |
| Model persistence | Joblib                  |
| Dashboard         | Streamlit               |
| Language          | Python 3                |

---

## 📂 Project Structure
ipl-predictor/

├── dashboard/

│   └── app.py              # Streamlit dashboard

├── data/

│   ├── matches.csv

│   └── deliveries.csv

├── models/

│   ├── winner_model.pkl

│   ├── score_model.pkl

│   ├── winner_encoders.pkl

│   └── score_encoders.pkl

├── notebooks/

│   └── eda.ipynb           # EDA + model training

├── requirements.txt

└── README.md
---

## 🚀 Getting Started

```bash
git clone https://github.com/MonikaMohan04/ipl-predictor.git
cd ipl-predictor
python -m venv venv
venv\Scripts\activate      # On Windows
pip install -r requirements.txt
streamlit run dashboard/app.py
```

The app will open at `http://localhost:8501`.

---

## 📸 Screenshot

![Dashboard Screenshot](screenshot.png)

---

## 📊 Dataset

IPL ball-by-ball and match dataset (Kaggle), covering historical IPL 
seasons including team matchups, toss decisions, venues, and match outcomes.

---

## 🔮 Future Improvements

- Display prediction confidence (win probability)
- Add live/second-innings chase prediction
- Incorporate player-level features (form, head-to-head stats)
- Improve UI with custom styling and visualizations

---

## 👩‍💻 Author

**Monika Mohan**  
[GitHub](https://github.com/MonikaMohan04)