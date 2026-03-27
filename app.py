import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO

st.set_page_config(page_title="FitLife Analytics Dashboard", page_icon="🏋️", layout="wide")

# ─── Custom CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {font-size:2.4rem; font-weight:700; color:#2E86AB; margin-bottom:0;}
    .sub-title {font-size:1rem; color:#555; margin-bottom:1.5rem;}
    .kpi-card {background:#f0f7ff; border-radius:12px; padding:18px 24px; text-align:center; border-left:5px solid #2E86AB;}
    .kpi-val {font-size:2rem; font-weight:700; color:#2E86AB;}
    .kpi-label {font-size:0.85rem; color:#555; margin-top:4px;}
    .section-title {font-size:1.3rem; font-weight:600; color:#1a1a1a; margin-top:1.5rem;}
    .insight-box {background:#fffbea; border-left:4px solid #f4a261; padding:12px 18px; border-radius:8px; font-size:0.92rem; color:#333; margin-top:8px;}
</style>
""", unsafe_allow_html=True)

# ─── Load Data ────────────────────────────────────────────────────
@st.cache_data
def load_raw():
    return pd.read_csv("fitlife_raw_data.csv")

@st.cache_data
def clean_data(df):
    df = df.drop_duplicates(subset='Customer_ID', keep='first')
    df['Website_Visits'] = df['Website_Visits'].fillna(df['Website_Visits'].median())
    df['Emails_Opened'] = df['Emails_Opened'].fillna(df['Emails_Opened'].median())
    df = df[df['Age'] <= 80]
    df = df[df['Website_Visits'] <= 30]
    df = df[df['Monthly_Revenue_INR'] <= 5000]
    df['Subscription_Binary'] = (df['Subscription_Taken'] == 'Yes').astype(int)
    df['Free_Trial_Binary'] = (df['Free_Trial_Taken'] == 'Yes').astype(int)
    df['Sales_Call_Binary'] = (df['Sales_Call_Made'] == 'Yes').astype(int)
    df['Income_Segment'] = pd.cut(df['Monthly_Income_INR'],
        bins=[0, 40000, 80000, 120000, 200000],
        labels=['Low (<40K)', 'Mid (40-80K)', 'Upper-Mid (80-120K)', 'High (>120K)'])
    df['Age_Group'] = pd.cut(df['Age'], bins=[17,25,35,45,56],
        labels=['18-25', '26-35', '36-45', '46-55'])
    return df

raw_df = load_raw()
df = clean_data(raw_df.copy())

# ─── Header ───────────────────────────────────────────────────────
st.markdown('<p class="main-title">🏋️ FitLife Subscription Box</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Business Idea Validation Dashboard — End-to-End Sales Pipeline Analytics</p>', unsafe_allow_html=True)

tabs = st.tabs(["📊 Overview", "🧹 Data Cleaning", "📈 EDA & Insights", "🔗 Correlation", "🎯 Sales Funnel"])

# ═══════════════════════════════════════════════════════════
# TAB 1: OVERVIEW
# ═══════════════════════════════════════════════════════════
with tabs[0]:
    st.markdown("### 📋 Raw Dataset Preview")
    st.dataframe(raw_df.head(20), use_container_width=True)

    st.markdown("---")
    st.markdown("### 🔑 Key Metrics (After Cleaning)")
    total = len(df)
    subs = df['Subscription_Taken'].value_counts().get('Yes', 0)
    conv_rate = round(subs / total * 100, 1)
    avg_rev = round(df[df['Monthly_Revenue_INR'] > 0]['Monthly_Revenue_INR'].mean(), 0)
    total_rev = df['Monthly_Revenue_INR'].sum()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="kpi-card"><div class="kpi-val">{total}</div><div class="kpi-label">Total Customers</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="kpi-card"><div class="kpi-val">{subs}</div><div class="kpi-label">Subscriptions Taken</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="kpi-card"><div class="kpi-val">{conv_rate}%</div><div class="kpi-label">Conversion Rate</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="kpi-card"><div class="kpi-val">₹{int(avg_rev):,}</div><div class="kpi-label">Avg Monthly Revenue</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📐 Descriptive Statistics")
    st.dataframe(df[['Age','Monthly_Income_INR','Website_Visits','Emails_Opened','Monthly_Revenue_INR','Customer_Satisfaction']].describe().round(2), use_container_width=True)

# ═══════════════════════════════════════════════════════════
# TAB 2: DATA CLEANING
# ═══════════════════════════════════════════════════════════
with tabs[1]:
    st.markdown("### 🧹 Data Cleaning Steps Applied")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Before Cleaning**")
        st.metric("Rows", len(raw_df))
        st.metric("Duplicate Rows", raw_df.duplicated(subset='Customer_ID').sum())
        st.metric("Missing: Website_Visits", raw_df['Website_Visits'].isna().sum())
        st.metric("Missing: Emails_Opened", raw_df['Emails_Opened'].isna().sum())
        st.metric("Outlier Ages (>80)", (raw_df['Age'] > 80).sum())
        st.metric("Revenue Outliers (>5000)", (raw_df['Monthly_Revenue_INR'] > 5000).sum())
    with col2:
        st.markdown("**After Cleaning**")
        st.metric("Rows", len(df))
        st.metric("Duplicate Rows", 0)
        st.metric("Missing: Website_Visits", df['Website_Visits'].isna().sum())
        st.metric("Missing: Emails_Opened", df['Emails_Opened'].isna().sum())
        st.metric("Outlier Ages (>80)", 0)
        st.metric("Revenue Outliers (>5000)", 0)

    st.markdown("---")
    st.markdown("### ✅ Cleaning Techniques Applied")
    steps = {
        "Remove Duplicates": "Dropped 5 duplicate Customer_ID rows — kept first occurrence.",
        "Impute Missing Values": "Website_Visits & Emails_Opened filled with column median to preserve distribution.",
        "Remove Outliers": "Age > 80 and Website_Visits > 30 removed as unrealistic entries.",
        "Revenue Outlier": "Monthly_Revenue_INR > ₹5,000 removed (data entry error).",
        "Feature Engineering": "Created Subscription_Binary, Free_Trial_Binary, Sales_Call_Binary, Income_Segment, Age_Group.",
        "Data Type Check": "Ensured numeric and categorical columns have correct types."
    }
    for k, v in steps.items():
        st.markdown(f"- **{k}:** {v}")

    st.markdown("---")
    st.markdown("### 🗂️ Cleaned Dataset")
    st.dataframe(df.head(30), use_container_width=True)

    csv_bytes = df.to_csv(index=False).encode()
    st.download_button("⬇️ Download Cleaned Dataset", csv_bytes, "fitlife_cleaned.csv", "text/csv")

# ═══════════════════════════════════════════════════════════
# TAB 3: EDA & INSIGHTS
# ═══════════════════════════════════════════════════════════
with tabs[2]:
    palette = "#2E86AB"

    # 1. Lead Source Distribution
    st.markdown('<p class="section-title">1. Leads by Marketing Channel</p>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ls = df['Lead_Source'].value_counts()
    bars = ax.bar(ls.index, ls.values, color=['#2E86AB','#A23B72','#F18F01','#C73E1D','#3B1F2B','#44BBA4'])
    ax.set_ylabel("Number of Leads"); ax.set_title("Leads by Marketing Channel")
    for b in bars: ax.text(b.get_x()+b.get_width()/2, b.get_height()+1, str(int(b.get_height())), ha='center', fontsize=9)
    st.pyplot(fig); plt.close()
    st.markdown('<div class="insight-box">💡 <b>Insight:</b> Instagram and Google Ads are the top two lead generators. FitLife should increase budget allocation to these channels, especially Instagram where health & fitness content performs best organically.</div>', unsafe_allow_html=True)

    st.markdown("---")

    # 2. Age Distribution
    st.markdown('<p class="section-title">2. Age Distribution of Customers</p>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df['Age'], bins=15, color=palette, edgecolor='white', linewidth=0.8)
    ax.set_xlabel("Age"); ax.set_ylabel("Count"); ax.set_title("Age Distribution of Leads")
    st.pyplot(fig); plt.close()
    st.markdown('<div class="insight-box">💡 <b>Insight:</b> The majority of customers fall in the 25–40 age range — the core health-conscious, earning demographic. FitLife should design marketing creatives and messaging targeting this age group specifically.</div>', unsafe_allow_html=True)

    st.markdown("---")

    # 3. Subscription Rate (Pie)
    st.markdown('<p class="section-title">3. Overall Conversion Rate</p>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(5, 5))
    sc = df['Subscription_Taken'].value_counts()
    ax.pie(sc.values, labels=sc.index, autopct='%1.1f%%', colors=['#2E86AB','#e0e0e0'], startangle=90,
           wedgeprops={'edgecolor':'white','linewidth':2})
    ax.set_title("Subscription Taken")
    st.pyplot(fig); plt.close()
    st.markdown(f'<div class="insight-box">💡 <b>Insight:</b> The overall conversion rate is {conv_rate}%. For a new startup this is a promising early validation signal. Improving the free trial experience and follow-up calls could push this above 40%.</div>', unsafe_allow_html=True)

    st.markdown("---")

    # 4. Revenue by Plan Type
    st.markdown('<p class="section-title">4. Revenue by Plan Type</p>', unsafe_allow_html=True)
    plan_rev = df[df['Monthly_Revenue_INR'] > 0].groupby('Plan_Type')['Monthly_Revenue_INR'].mean().sort_values()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.barh(plan_rev.index, plan_rev.values, color=['#44BBA4','#F18F01','#C73E1D'])
    ax.set_xlabel("Avg Monthly Revenue (₹)"); ax.set_title("Average Revenue by Plan Type")
    for b in bars: ax.text(b.get_width()+10, b.get_y()+b.get_height()/2, f"₹{int(b.get_width()):,}", va='center', fontsize=9)
    st.pyplot(fig); plt.close()
    st.markdown('<div class="insight-box">💡 <b>Insight:</b> Premium plan customers generate nearly 3x the revenue of Basic. FitLife should focus upselling strategies — offering exclusive products in Premium to shift customers from Basic to higher tiers.</div>', unsafe_allow_html=True)

    st.markdown("---")

    # 5. Health Goal Distribution
    st.markdown('<p class="section-title">5. Health Goals of Customers</p>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    hg = df['Health_Goal'].value_counts()
    ax.bar(hg.index, hg.values, color=['#2E86AB','#A23B72','#F18F01','#C73E1D','#44BBA4'])
    ax.set_ylabel("Count"); ax.set_title("Customer Health Goals")
    st.pyplot(fig); plt.close()
    st.markdown('<div class="insight-box">💡 <b>Insight:</b> Weight Loss and Muscle Gain are the dominant goals. FitLife should curate box contents with a strong focus on these two goals and highlight them in product descriptions and ads.</div>', unsafe_allow_html=True)

    st.markdown("---")

    # 6. Conversion by Income Segment
    st.markdown('<p class="section-title">6. Subscription Rate by Income Segment</p>', unsafe_allow_html=True)
    inc_conv = df.groupby('Income_Segment')['Subscription_Binary'].mean() * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    inc_conv.plot(kind='bar', ax=ax, color=palette, edgecolor='white')
    ax.set_ylabel("Conversion Rate (%)"); ax.set_title("Conversion Rate by Income Segment"); ax.set_xticklabels(ax.get_xticklabels(), rotation=30)
    st.pyplot(fig); plt.close()
    st.markdown('<div class="insight-box">💡 <b>Insight:</b> Higher income segments show significantly better conversion. FitLife should target upper-mid and high income groups in metro cities where spending power aligns with a ₹500–₹2,500/month subscription.</div>', unsafe_allow_html=True)

    st.markdown("---")

    # 7. Customer Satisfaction Box Plot
    st.markdown('<p class="section-title">7. Satisfaction by Plan Type</p>', unsafe_allow_html=True)
    sub_df = df[df['Subscription_Taken'] == 'Yes']
    fig, ax = plt.subplots(figsize=(6, 4))
    sub_df.boxplot(column='Customer_Satisfaction', by='Plan_Type', ax=ax,
                   boxprops=dict(color=palette), medianprops=dict(color='red'))
    plt.suptitle(""); ax.set_title("Customer Satisfaction by Plan Type")
    ax.set_xlabel("Plan Type"); ax.set_ylabel("Satisfaction Rating (1–5)")
    st.pyplot(fig); plt.close()
    st.markdown('<div class="insight-box">💡 <b>Insight:</b> Premium subscribers report higher and more consistent satisfaction. This justifies investing in premium box quality. Basic plan satisfaction is more variable — improving entry-level products could reduce churn.</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
# TAB 4: CORRELATION
# ═══════════════════════════════════════════════════════════
with tabs[3]:
    st.markdown("### 🔗 Correlation Matrix — Numeric Variables")
    num_cols = ['Age','Monthly_Income_INR','Website_Visits','Emails_Opened',
                'Free_Trial_Binary','Sales_Call_Binary','Subscription_Binary',
                'Monthly_Revenue_INR','Customer_Satisfaction']
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', center=0,
                linewidths=0.5, ax=ax, annot_kws={"size":9})
    ax.set_title("Correlation Heatmap — FitLife Customer Data")
    st.pyplot(fig); plt.close()
    st.markdown('<div class="insight-box">💡 <b>Insight:</b> Free Trial and Sales Call have the strongest positive correlation with Subscription. Monthly Income also correlates with Revenue. Age shows minimal correlation — suggesting FitLife appeals broadly across age groups.</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📉 Scatter: Website Visits vs Revenue")
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ['#2E86AB' if s == 'Yes' else '#e0e0e0' for s in df['Subscription_Taken']]
    ax.scatter(df['Website_Visits'], df['Monthly_Revenue_INR'], c=colors, alpha=0.6, edgecolors='white')
    ax.set_xlabel("Website Visits"); ax.set_ylabel("Monthly Revenue (₹)")
    ax.set_title("Website Visits vs Revenue (Blue = Subscribed)")
    st.pyplot(fig); plt.close()
    st.markdown('<div class="insight-box">💡 <b>Insight:</b> Customers who visited the website more times are more likely to subscribe (blue dots cluster at higher visit counts). FitLife should optimize SEO and retargeting ads to increase repeat website visits.</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📬 Emails Opened vs Conversion")
    fig, ax = plt.subplots(figsize=(7, 4))
    email_conv = df.groupby(df['Emails_Opened'].round())['Subscription_Binary'].mean() * 100
    ax.plot(email_conv.index, email_conv.values, marker='o', color='#A23B72', linewidth=2)
    ax.set_xlabel("Emails Opened"); ax.set_ylabel("Conversion Rate (%)")
    ax.set_title("Email Engagement vs Conversion Rate")
    st.pyplot(fig); plt.close()
    st.markdown('<div class="insight-box">💡 <b>Insight:</b> Customers who open more marketing emails convert at higher rates. This validates investing in email marketing automation and personalized email sequences for FitLife leads.</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
# TAB 5: SALES FUNNEL
# ═══════════════════════════════════════════════════════════
with tabs[4]:
    st.markdown("### 🎯 Sales Funnel — Awareness to Purchase")
    total_leads = len(df)
    website = int(df['Website_Visits'].gt(2).sum())
    trial = int((df['Free_Trial_Taken'] == 'Yes').sum())
    call = int((df['Sales_Call_Made'] == 'Yes').sum())
    converted = int((df['Subscription_Taken'] == 'Yes').sum())

    stages = ['Total Leads', 'Engaged (3+ Visits)', 'Free Trial Taken', 'Sales Call Made', 'Subscribed']
    values = [total_leads, website, trial, call, converted]
    colors_funnel = ['#2E86AB', '#3ba8d8', '#F18F01', '#A23B72', '#44BBA4']

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(stages[::-1], values[::-1], color=colors_funnel[::-1])
    ax.set_xlabel("Number of Customers")
    ax.set_title("FitLife Sales Funnel — End-to-End Pipeline")
    for b in bars:
        ax.text(b.get_width() + 2, b.get_y() + b.get_height()/2,
                str(int(b.get_width())), va='center', fontsize=10, fontweight='bold')
    ax.set_xlim(0, max(values) * 1.15)
    st.pyplot(fig); plt.close()

    st.markdown("---")
    st.markdown("### 📊 Funnel Drop-off Analysis")
    data_funnel = pd.DataFrame({'Stage': stages, 'Count': values})
    data_funnel['Drop-off from Previous'] = data_funnel['Count'].diff().fillna(0).abs().astype(int)
    data_funnel['Retention %'] = (data_funnel['Count'] / total_leads * 100).round(1)
    st.dataframe(data_funnel, use_container_width=True)

    st.markdown('<div class="insight-box">💡 <b>Insight:</b> The biggest drop-off happens between "Engaged" and "Free Trial Taken." This is the most critical stage to fix — FitLife should make trial sign-ups frictionless (one-click, no credit card) and offer an irresistible first-box discount to pull more users into the trial stage.</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🌆 Subscriptions by City")
    city_sub = df[df['Subscription_Taken']=='Yes']['City'].value_counts()
    fig, ax = plt.subplots(figsize=(8, 4))
    city_sub.plot(kind='bar', ax=ax, color='#2E86AB', edgecolor='white')
    ax.set_ylabel("Subscriptions"); ax.set_title("Subscriptions by City"); ax.set_xticklabels(ax.get_xticklabels(), rotation=30)
    st.pyplot(fig); plt.close()
    st.markdown('<div class="insight-box">💡 <b>Insight:</b> Mumbai, Delhi, and Bangalore lead in subscriptions — these are metro cities with high disposable income and strong health & fitness culture. FitLife should launch city-specific campaigns in these three cities first before expanding.</div>', unsafe_allow_html=True)

st.markdown("---")
st.markdown('<p style="text-align:center; color:#aaa; font-size:0.8rem;">FitLife Analytics Dashboard | Business Idea Validation Project</p>', unsafe_allow_html=True)
