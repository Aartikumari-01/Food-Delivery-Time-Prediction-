import streamlit as st
import pandas as pd
import joblib
import time

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Food Delivery Time Prediction",
    page_icon="🍔",
    layout="wide"
)

# =====================================================
# BACKGROUND + UI (ADDED FROM FIRST CODE)
# =====================================================

page_bg_img = """
<style>

[data-testid="stAppViewContainer"]{
background-image:
linear-gradient(rgba(0,0,0,0.65), rgba(0,0,0,0.65)),
url("https://images.unsplash.com/photo-1559339352-11d035aa65de?q=80&w=1974");
background-size: cover;
background-position: center;
background-repeat: no-repeat;
background-attachment: fixed;
}

[data-testid="stHeader"]{
background: rgba(0,0,0,0);
}

.block-container{
padding-top: 2rem;
padding-left: 4rem;
padding-right: 4rem;
padding-bottom: 2rem;
}

div[data-testid="stVerticalBlock"]{
background: transparent !important;
}

h1,h2,h3,h4,h5,h6,p,label,div{
color: white !important;
}

.stSelectbox div[data-baseweb="select"]{
background-color: rgba(255,255,255,0.08);
border-radius: 10px;
}

.stButton>button{
width: 100%;
background-color: #ff4b4b;
color: white;
font-size: 20px;
font-weight: bold;
border-radius: 12px;
border: none;
padding: 14px;
transition: 0.3s;
}

.stButton>button:hover{
background-color: #ff2b2b;
transform: scale(1.02);
}

.stSuccess{
background-color: rgba(0,128,0,0.18);
border-radius: 12px;
padding: 15px;
}

.stInfo{
background-color: rgba(0,0,255,0.12);
border-radius: 12px;
padding: 15px;
}

.stWarning{
border-radius: 12px;
padding: 15px;
}

.simple-card{
background: rgba(255,255,255,0.06);
padding: 18px;
border-radius: 12px;
margin-top: 20px;
text-align: center;
}

</style>
"""

st.markdown(page_bg_img, unsafe_allow_html=True)

# =====================================================
# LOAD MODEL
# =====================================================

model = joblib.load("food_delivery_model.pkl")

# =====================================================
# TITLE
# =====================================================

st.title("🍔 Food Delivery Time Prediction")
st.markdown("### Predict your food delivery time instantly 🚴")

# =====================================================
# LAYOUT
# =====================================================

col1, col2 = st.columns([2,1])

# =====================================================
# LEFT SIDE (UNCHANGED LOGIC)
# =====================================================

with col1:

    food_name = st.selectbox(
        "🍽 Select Food Item",
        ["Pizza","Burger","Biryani","Pasta","Fried Rice","Momos","Dosa",
         "Ice Cream","Sandwich","Noodles","Paneer Butter Masala",
         "Chicken Curry","Butter Chicken","French Fries","Shawarma",
         "Chicken Wings","Coffee","Tacos","Wrap","Pav Bhaji",
         "Chole Bhature","Veg Burger","Chicken Biryani","Mango Shake",
         "Chocolate Cake","Donut","Waffles","Tea"]
    )

    distance = st.slider("📍 Distance From Restaurant (km)", 1.0, 20.0, 5.0)
    prep_time = st.slider("👨‍🍳 Food Preparation Time (minutes)", 5, 60, 20)

    if st.button("🚀 Predict Delivery Time"):

        progress = st.progress(0)
        for i in range(100):
            time.sleep(0.01)
            progress.progress(i + 1)

        input_data = pd.DataFrame({
            'Distance_km': [distance],
            'Preparation_Time_Min': [prep_time]
        })

        model_time = model.predict(input_data)[0]

        # =================================================
        # YOUR RULE LOGIC (UNCHANGED)
        # =================================================

        if distance <= 10:
            predicted_time = min(model_time, 30)
            status = "✅ On Time"
            message = "Your order will arrive on time!"

        elif 10 < distance <= 15:
            predicted_time = min(max(model_time, 30), 45)
            status = "Slightly Delayed"
            message = "Delivery might be थोड़ा late."

        else:
            predicted_time = max(model_time, 45)
            status = "Delayed"
            message = "High delay due to distance."

        # =================================================
        # RESULT
        # =================================================

        st.success(f"""
🍽 Food Ordered: {food_name}

📍 Distance: {distance} km  
👨‍🍳 Prep Time: {prep_time} min  

⏰ Estimated Delivery Time:
{predicted_time:.2f} minutes

{status}
""")

        if "On Time" in status:
            st.info(message)
        elif "Slightly" in status:
            st.warning(message)
        else:
            st.error(message)

# =====================================================
# RIGHT SIDE (UPDATED STYLE)
# =====================================================

with col2:

    st.markdown("""
    <div class="simple-card">
        <h3>Fresh Food</h3>
        <p>Hot & Delicious Meals</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="simple-card">
        <h3>Smart Analysis</h3>
        <p>Distance + Prep Time Based</p>
        <p>Smart Delivery Estimation</p>       
    </div>
    """, unsafe_allow_html=True)