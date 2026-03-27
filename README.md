# FitLife Analytics Dashboard 🏋️

## Business Idea Validation — Streamlit App

This dashboard validates the **FitLife Health & Wellness Subscription Box** startup idea
using synthetic customer & sales data, covering Tasks 1, 2, and 3 of the assignment.

---

## How to Run Locally

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
streamlit run app.py
```

---

## How to Deploy on Streamlit Cloud

1. Push this folder to a **GitHub repository**
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **"New App"** → select your repo
4. Set **Main file path** to: `app.py`
5. Click **Deploy** ✅

---

## Files Included

| File | Description |
|---|---|
| `app.py` | Main Streamlit dashboard (5 tabs) |
| `fitlife_raw_data.csv` | Synthetic dataset (355 rows, intentionally messy) |
| `requirements.txt` | Python package dependencies |

---

## Dashboard Tabs

| Tab | Contents |
|---|---|
| 📊 Overview | Raw data preview + KPI cards + descriptive stats |
| 🧹 Data Cleaning | Before/after comparison of cleaning steps |
| 📈 EDA & Insights | 7 graphs with business insights |
| 🔗 Correlation | Heatmap + scatter plots |
| 🎯 Sales Funnel | End-to-end funnel analysis + city breakdown |
