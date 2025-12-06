import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Airbnb LA Investor Tool", layout="wide", page_icon="🏡")

# --- 1. LOAD & CLEAN DATA ---
@st.cache_data
def load_data():
    # Load Data (Direct Link)
    file_id = '1E__Uu-WG_aZHIfA7w74wJtnXO_sABMci'
    url = f'https://drive.google.com/uc?id={file_id}'
    df = pd.read_csv(url)
    
    # Cleaning
    df = df.dropna(subset=['price'])
    df['price'] = df['price'].astype(float)
    df = df[(df['price'] > 10) & (df['price'] < 10000)]
    
    # Imputation
    df['bedrooms'] = df['bedrooms'].fillna(df['bedrooms'].median())
    df['bathrooms'] = df['bathrooms'].fillna(df['bathrooms'].median())
    df['review_scores_rating'] = df['review_scores_rating'].fillna(df['review_scores_rating'].mean())
    df['host_is_superhost'] = df['host_is_superhost'].map({'t': 1, 'f': 0}).fillna(0)
    
    # Text Mining for Q2 (Marketing)
    df['name_lower'] = df['name'].astype(str).str.lower()
    df['has_luxury'] = df['name_lower'].str.contains('luxury|view|stunning|ocean|villa').astype(int)
    
    return df

df = load_data()

# --- 2. TRAIN MODEL (Q4) ---
@st.cache_resource
def train_model(df):
    features = ['bedrooms', 'bathrooms', 'accommodates', 'number_of_reviews', 'host_is_superhost']
    X = df[features]
    y = df['price']
    
    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(X, y)
    return model

model = train_model(df)

# --- SIDEBAR NAVIGATION ---
st.sidebar.header("🔍 Project Navigation")
page = st.sidebar.radio("Select Analysis:", 
    ["1. Market Overview", 
     "2. Hidden Gems (Q1)", 
     "3. Market Insights (Q2 & Q3)", 
     "4. Price Predictor (Q4)", 
     "5. Red Flag Scanner (Q5)"])

st.sidebar.markdown("---")
st.sidebar.info("Data Source: Inside Airbnb (Los Angeles)")

# ==========================================
# PAGE 1: MARKET OVERVIEW
# ==========================================
if page == "1. Market Overview":
    st.title("🏡 Los Angeles Market Overview")
    st.write("Exploratory Data Analysis of 37,000+ listings.")
    
    # Top Stats
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Listings", f"{len(df):,}")
    col2.metric("Average Price", f"${df['price'].mean():.2f}")
    col3.metric("Avg Rating", f"{df['review_scores_rating'].mean():.2f}")
    col4.metric("Superhosts", f"{df['host_is_superhost'].sum():,}")
    
    # Map
    st.subheader("📍 Interactive Map")
    map_data = df[['latitude', 'longitude']].dropna()
    map_data.columns = ['lat', 'lon']
    st.map(map_data)
    
    # Price Distribution
    st.subheader("📊 Price Distribution")
    fig, ax = plt.subplots(figsize=(10, 3))
    sns.histplot(df['price'], bins=50, log_scale=True, color='teal', ax=ax)
    st.pyplot(fig)

# ==========================================
# PAGE 2: HIDDEN GEMS (Q1)
# ==========================================
elif page == "2. Hidden Gems (Q1)":
    st.title("💎 Question 1: The 'Hidden Gems'")
    st.markdown("### *\"Where can I find a 5-star stay for a cheap price?\"*")
    
    # Filters
    col1, col2 = st.columns(2)
    max_price = col1.slider("Max Budget ($)", 50, 500, 150)
    min_rating = col2.slider("Min Rating", 4.0, 5.0, 4.8)
    
    # Logic
    gems = df[(df['price'] <= max_price) & (df['review_scores_rating'] >= min_rating)]
    
    st.success(f"We found {len(gems)} hidden gems matching your criteria!")
    
    # Display Table
    st.dataframe(gems[['name', 'price', 'review_scores_rating', 'neighbourhood_cleansed', 'room_type']].head(50))
    
    # Visual
    st.subheader("Visualizing the 'Gold Zone'")
    fig, ax = plt.subplots()
    sns.scatterplot(x='price', y='review_scores_rating', data=df, color='grey', alpha=0.1, ax=ax)
    sns.scatterplot(x='price', y='review_scores_rating', data=gems, color='gold', edgecolor='black', ax=ax)
    plt.xlim(0, 500)
    plt.ylim(3.5, 5)
    st.pyplot(fig)

# ==========================================
# PAGE 3: MARKET INSIGHTS (Q2 & Q3)
# ==========================================
elif page == "3. Market Insights (Q2 & Q3)":
    st.title("🧠 Market Psychology & Hosts")
    
    # --- QUESTION 2 ---
    st.header("Q2: The 'Marketing Effect' 🏷️")
    st.write("*Do fancy words like 'Luxury' or 'View' actually increase price?*")
    
    avg_luxury = df[df['has_luxury'] == 1]['price'].mean()
    avg_normal = df[df['has_luxury'] == 0]['price'].mean()
    diff = avg_luxury - avg_normal
    
    col1, col2 = st.columns(2)
    col1.metric("Price with 'Luxury' Title", f"${avg_luxury:.2f}")
    col2.metric("Premium Earned", f"+${diff:.2f}", delta_color="normal")
    
    st.info("💡 Insight: Simply adding premium keywords to the title correlates with significantly higher prices.")

    # --- QUESTION 3 ---
    st.markdown("---")
    st.header("Q3: The Superhost Advantage 🌟")
    st.write("*Do Superhosts actually provide a better experience?*")
    
    # Stats
    sh_rating = df[df['host_is_superhost'] == 1]['review_scores_rating'].mean()
    reg_rating = df[df['host_is_superhost'] == 0]['review_scores_rating'].mean()
    
    col1, col2 = st.columns(2)
    col1.metric("Superhost Avg Rating", f"{sh_rating:.2f}")
    col2.metric("Regular Host Avg Rating", f"{reg_rating:.2f}")
    
    # Visual
    fig, ax = plt.subplots(figsize=(6, 3))
    sns.boxplot(x='host_is_superhost', y='review_scores_rating', data=df, palette='coolwarm', ax=ax, showfliers=False)
    plt.xticks([0, 1], ['Regular', 'Superhost'])
    st.pyplot(fig)

# ==========================================
# PAGE 4: PRICE PREDICTOR (Q4)
# ==========================================
elif page == "4. Price Predictor (Q4)":
    st.title("🤖 Question 4: AI Price Consultant")
    st.markdown("### *\"What is the fair market value of this property?\"*")
    
    # Input Form
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        beds = col1.number_input("Bedrooms", 1, 10, 2)
        baths = col2.number_input("Bathrooms", 1, 10, 1)
        guests = col1.number_input("Accommodates", 1, 16, 4)
        is_superhost = col2.checkbox("Is the host a Superhost?")
        
        submitted = st.form_submit_button("Predict Price")
        
    if submitted:
        input_data = pd.DataFrame([[beds, baths, guests, 50, int(is_superhost)]], 
                                columns=['bedrooms', 'bathrooms', 'accommodates', 'number_of_reviews', 'host_is_superhost'])
        pred = model.predict(input_data)[0]
        
        st.balloons()
        st.metric("Recommended Nightly Price", f"${pred:.2f}")
        
    # Feature Importance (The "Why")
    st.markdown("---")
    st.subheader("What drives this price?")
    importance = pd.Series(model.feature_importances_, index=['Bedrooms', 'Bathrooms', 'Guests', 'Reviews', 'Superhost'])
    st.bar_chart(importance)

# ==========================================
# PAGE 5: RED FLAG SCANNER (Q5)
# ==========================================
elif page == "5. Red Flag Scanner (Q5)":
    st.title("🚩 Question 5: Anomaly Detection")
    st.markdown("### *\"Can we detect potential scams or outliers?\"*")
    
    st.warning("Displaying listings priced > $1,000 with ZERO reviews.")
    
    sus = df[(df['price'] > 1000) & (df['number_of_reviews'] == 0)]
    
    st.write(f"⚠️ We detected **{len(sus)}** suspicious listings.")
    st.dataframe(sus[['name', 'price', 'neighbourhood_cleansed', 'room_type']].sort_values('price', ascending=False))
    
    # Visual
    fig, ax = plt.subplots()
    sns.scatterplot(x='number_of_reviews', y='price', data=df, color='green', alpha=0.3, ax=ax)
    sns.scatterplot(x='number_of_reviews', y='price', data=sus, color='red', marker='x', s=100, ax=ax)
    st.pyplot(fig)