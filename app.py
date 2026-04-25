import streamlit as st
import pandas as pd
import joblib
import requests
from datetime import datetime
import calendar
import plotly.express as px
import plotly.graph_objects as go

# Set Page Config
st.set_page_config(page_title="Pest Outbreak Predictor", layout="wide", page_icon="🌾")

# Custom CSS for UI Improvements
st.markdown("""
<style>
    /* Styling for metric cards */
    div[data-testid="metric-container"] {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.05);
        text-align: center;
    }
    
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    /* Hide top padding */
    .block-container {
        padding-top: 2rem;
    }
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2c3e50;
        text-align: center;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Helper function
def get_season_encoding(month):
    if month in [3, 4, 5]:
        return pd.Series({"season_Rabi": 0, "season_Summer": 1})
    elif month in [11, 12, 1, 2]:
        return pd.Series({"season_Rabi": 1, "season_Summer": 0})
    else:
        return pd.Series({"season_Rabi": 0, "season_Summer": 0})

@st.cache_resource
def load_model():
    return joblib.load("pest_model.pkl")

model = load_model()

st.markdown("<div class='main-header'>🌾 Pest Outbreak Early Warning System</div>", unsafe_allow_html=True)

# Session state initialization
if "temperature" not in st.session_state: st.session_state.temperature = 30.0
if "humidity" not in st.session_state: st.session_state.humidity = 70.0
if "temp_avg" not in st.session_state: st.session_state.temp_avg = 30.0
if "hum_avg" not in st.session_state: st.session_state.hum_avg = 70.0
if "selected_date" not in st.session_state: st.session_state.selected_date = datetime.today().date()
if "predict_clicked" not in st.session_state: st.session_state.predict_clicked = False

# Layout structure
col_input, col_results = st.columns([1, 2], gap="large")

with col_input:
    st.subheader("⚙️ Data Input")
    
    mode = st.radio(
        "Choose Input Method:",
        ["Manual Entry", "Use City (OpenWeatherMap API)"],
        horizontal=True
    )
    
    if mode == "Manual Entry":
        st.session_state.selected_date = st.date_input("Select Date", value=st.session_state.selected_date)
        
        col1, col2 = st.columns(2)
        with col1:
            st.session_state.temperature = st.number_input("Temp (°C)", value=float(st.session_state.temperature))
            st.session_state.temp_avg = st.session_state.temperature
        with col2:
            st.session_state.humidity = st.number_input("Humidity (%)", value=float(st.session_state.humidity))
            st.session_state.hum_avg = st.session_state.humidity

    elif mode == "Use City (OpenWeatherMap API)":
        API_KEY = "5f1305ef2cb17f01514be72e83746414"
        city = st.text_input("Enter City (Example: Salem,IN)")
        
        st.session_state.selected_date = st.date_input("Select Date", value=st.session_state.selected_date)
        
        if st.button("🌦️ Fetch Weather"):
            if city:
                current_url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"
                current_res = requests.get(current_url)
                
                forecast_url = f"http://api.openweathermap.org/data/2.5/forecast?q={city}&appid={API_KEY}&units=metric"
                forecast_res = requests.get(forecast_url)
                
                if current_res.status_code == 200 and forecast_res.status_code == 200:
                    current_data = current_res.json()
                    st.session_state.temperature = current_data["main"]["temp"]
                    st.session_state.humidity = current_data["main"]["humidity"]
                    
                    forecast_data = forecast_res.json()
                    temps = [entry["main"]["temp"] for entry in forecast_data["list"]]
                    hums = [entry["main"]["humidity"] for entry in forecast_data["list"]]
                    
                    st.session_state.temp_avg = sum(temps) / len(temps)
                    st.session_state.hum_avg = sum(hums) / len(hums)
                    st.success("Weather data fetched successfully!")
                else:
                    st.error("API Error - Could not fetch weather.")
            else:
                st.warning("Please enter a city name first.")
    
    st.markdown("---")
    
    # Display Current Active Data
    st.markdown("#### Chosen Parameters")
    m1, m2 = st.columns(2)
    m1.metric("Temperature", f"{st.session_state.temperature:.1f} °C")
    m2.metric("Humidity", f"{st.session_state.humidity:.1f} %")
    
    if st.button("🚀 Analyze Risk"):
        st.session_state.predict_clicked = True


with col_results:
    if st.session_state.predict_clicked:
        st.subheader("📊 Analysis Results")
        
        date = pd.to_datetime(st.session_state.selected_date)
        temp = st.session_state.temperature
        hum = st.session_state.humidity
        temp_avg = st.session_state.temp_avg
        hum_avg = st.session_state.hum_avg
        
        # Current Date Prediction
        month = date.month
        day = date.day
        day_of_year = date.timetuple().tm_yday
        season = get_season_encoding(month)
        
        input_df = pd.DataFrame({
            "mean_temperature_c": [temp],
            "relative_humidity_pct": [hum],
            "month": [month],
            "day": [day],
            "day_of_year": [day_of_year],
            "season_Rabi": [season["season_Rabi"]],
            "season_Summer": [season["season_Summer"]],
            "temp_7day_avg": [temp_avg],
            "humidity_7day_avg": [hum_avg]
        })
        
        prob = model.predict_proba(input_df)[0][1]
        
        # 1. Gauge Chart for the specific date
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = prob * 100,
            title = {'text': f"Risk Probability for {date.strftime('%Y-%m-%d')}"},
            gauge = {
                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                'bar': {'color': "rgba(0,0,0,0)"},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "gray",
                'steps': [
                    {'range': [0, 40], 'color': "rgba(144, 238, 144, 0.7)"},  # Light green
                    {'range': [40, 70], 'color': "rgba(255, 255, 102, 0.7)"}, # Yellow
                    {'range': [70, 100], 'color': "rgba(255, 99, 71, 0.7)"}   # Red
                ],
                'threshold': {
                    'line': {'color': "black", 'width': 4},
                    'thickness': 0.75,
                    'value': prob * 100
                }
            }
        ))
        fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_gauge, use_container_width=True)
        
        if prob > 0.5:
            st.error(f"⚠️ High pest outbreak risk detected for {date.strftime('%b %d')}! Preventive measures are recommended.")
        else:
            st.success(f"✅ Low pest outbreak risk for {date.strftime('%b %d')}. Conditions are currently safe.")

        st.markdown("---")
        
        # 2. Monthly Trend Visualization
        year = date.year
        _, num_days = calendar.monthrange(year, month)
        
        month_dates = []
        month_probs = []
        
        for d in range(1, num_days + 1):
            curr_d = datetime(year, month, d)
            month_dates.append(curr_d)
            curr_doy = curr_d.timetuple().tm_yday
            
            # Predict for the day assuming temp and humidity stay constant
            day_df = pd.DataFrame({
                "mean_temperature_c": [temp],
                "relative_humidity_pct": [hum],
                "month": [month],
                "day": [d],
                "day_of_year": [curr_doy],
                "season_Rabi": [season["season_Rabi"]],
                "season_Summer": [season["season_Summer"]],
                "temp_7day_avg": [temp_avg],
                "humidity_7day_avg": [hum_avg]
            })
            
            p = model.predict_proba(day_df)[0][1]
            month_probs.append(p)
            
        trend_df = pd.DataFrame({
            "Date": month_dates,
            "Probability": month_probs
        })
        
        st.subheader(f"📅 Potential Risk Trend for entire {date.strftime('%B %Y')}")
        st.info("Trend generated by varying the day of year while keeping current weather inputs constant.")
        
        fig_area = px.area(trend_df, x="Date", y="Probability", 
                           title=f"Monthly Risk Analysis (Threshold = 0.5)",
                           color_discrete_sequence=['#ff7f0e'])
                           
        # Add a threshold line
        fig_area.add_hline(y=0.5, line_dash="dash", line_color="red", annotation_text="High Risk")
        fig_area.update_layout(hovermode="x unified", height=400)
        
        fig_area.update_yaxes(range=[0, min(1.0, max(month_probs) + 0.2)])
        st.plotly_chart(fig_area, use_container_width=True)
        
    else:
        st.info("👈 Enter data and click **Analyze Risk** to see predictions and visualizations.")