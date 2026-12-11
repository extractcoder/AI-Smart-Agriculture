
import json
from pathlib import Path
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from modules.crop import predict_crop
from modules.fertilizer import fertilizer_guidance
from modules.disease import predict_disease
from modules.weather import get_weather
from utils.db import init_db, save_record, load_history

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="AI Smart Agriculture", page_icon="🌱", layout="wide")
init_db()

st.markdown("""
<style>
.main {background-color:#f7faf7;}
[data-testid="stSidebar"] {background:#edf5ed;}
.hero {padding:1.3rem 1.5rem;border-radius:16px;background:linear-gradient(110deg,#174d2b,#438b4d);color:white;}
.hero h1 {color:white;margin:0;}
.small-muted {color:#627268;font-size:.9rem;}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("🌱 Smart Agriculture")
    page = st.radio("Navigation", ["Dashboard","Crop Recommendation","Fertilizer Guidance",
                                  "Plant Disease Detection","Weather Advisory","History","About"])
    st.divider()
    st.caption("CSE (Data Science) project")

if page == "Dashboard":
    st.markdown('<div class="hero"><h1>AI-Based Smart Agriculture System</h1><p>Data-driven decision support for smarter farming</p></div>', unsafe_allow_html=True)
    st.write("")
    c1,c2,c3 = st.columns(3)
    c1.metric("Core modules","4")
    c2.metric("ML crop model","Random Forest")
    c3.metric("History storage","SQLite")
    st.subheader("Explore the modules")
    cols=st.columns(2)
    cards=[
        ("🌾 Crop recommendation","Estimate a suitable crop from N-P-K, pH and climate inputs."),
        ("🧪 Fertilizer guidance","Review illustrative nutrient gaps for a selected crop."),
        ("🍃 Disease detection","Upload a leaf image when a trained CNN is installed."),
        ("🌦️ Weather advisory","View current conditions and a short forecast for a city.")
    ]
    for col,(title,desc) in zip(cols*2,cards):
        with col:
            st.info(f"**{title}**\n\n{desc}")
    st.warning("Academic prototype: verify every recommendation with local agricultural experts and soil testing. The bundled crop data is synthetic demonstration data.")

elif page == "Crop Recommendation":
    st.title("🌾 Crop Recommendation")
    st.write("Enter soil and climate measurements. The model returns its best matching crop class.")
    with st.form("crop_form"):
        a,b,c=st.columns(3)
        N=a.number_input("Nitrogen (N)",0.0,200.0,50.0)
        P=b.number_input("Phosphorus (P)",0.0,200.0,40.0)
        K=c.number_input("Potassium (K)",0.0,250.0,40.0)
        d,e,f=st.columns(3)
        temp=d.number_input("Temperature (°C)",-5.0,60.0,25.0)
        humidity=e.number_input("Humidity (%)",0.0,100.0,70.0)
        ph=f.number_input("Soil pH",0.0,14.0,6.5)
        rainfall=st.number_input("Rainfall (mm)",0.0,5000.0,100.0)
        submitted=st.form_submit_button("Recommend crop",type="primary")
    if submitted:
        vals={"N":N,"P":P,"K":K,"temperature":temp,"humidity":humidity,"ph":ph,"rainfall":rainfall}
        try:
            crop,confidence=predict_crop(vals)
            st.success(f"Predicted crop: **{crop.replace('_',' ').title()}**")
            if confidence is not None: st.metric("Model confidence (demo model)",f"{confidence:.1%}")
            st.caption("Confidence is not a probability of real-world success. The bundled training data is synthetic.")
            save_record("Crop recommendation",str(vals),crop)
        except Exception as ex: st.error(str(ex))

elif page == "Fertilizer Guidance":
    st.title("🧪 Fertilizer Guidance")
    st.write("An illustrative nutrient-gap screen. It does not calculate application rates.")
    with st.form("fert_form"):
        crop=st.selectbox("Crop",["rice","maize","wheat","cotton","sugarcane","potato","tomato","chickpea","banana","mungbean","groundnut","mustard"])
        a,b,c=st.columns(3)
        n=a.number_input("Soil N (illustrative units)",0.0,300.0,40.0)
        p=b.number_input("Soil P (illustrative units)",0.0,300.0,30.0)
        k=c.number_input("Soil K (illustrative units)",0.0,300.0,30.0)
        submit=st.form_submit_button("Check nutrient gaps",type="primary")
    if submit:
        result=fertilizer_guidance(crop,n,p,k)
        st.subheader(result["message"])
        st.write("Illustrative reference profile:",result["reference"])
        st.write("Entered values:",result["entered"])
        st.warning(result["caution"])
        save_record("Fertilizer guidance",f"crop={crop}, N={n}, P={p}, K={k}",result["message"])

elif page == "Plant Disease Detection":
    st.title("🍃 Plant Disease Detection")
    st.write("Upload a clear leaf photo. A trained CNN model must be installed to generate a prediction.")
    uploaded=st.file_uploader("Choose a leaf image",type=["jpg","jpeg","png"])
    if uploaded:
        st.image(uploaded,caption="Uploaded leaf image",width=320)
        if st.button("Analyze leaf",type="primary"):
            try:
                label,score=predict_disease(uploaded)
                st.success(f"Model class: **{label.replace('_',' ')}**")
                st.metric("Model score",f"{score:.1%}")
                st.warning("This is an experimental image classification result, not a confirmed diagnosis. Seek local agricultural advice.")
                save_record("Disease detection",uploaded.name,f"{label} ({score:.3f})")
            except Exception as ex: st.error(str(ex))
    with st.expander("How to activate this module"):
        st.markdown("1. Prepare labelled leaf images in class-named folders under `datasets/plant_disease/`.\n2. Install TensorFlow: `pip install tensorflow`.\n3. Run `python scripts/train_disease_model.py --data datasets/plant_disease`.\n4. Restart the app. See README for details.")

elif page == "Weather Advisory":
    st.title("🌦️ Weather Advisory")
    city=st.text_input("Enter city or district", "Patna")
    if st.button("Get weather",type="primary"):
        try:
            place,data=get_weather(city)
            cur=data.get("current",{})
            st.subheader(f"{place['name']}, {place.get('admin1','')}, {place.get('country','')}")
            a,b,c,d=st.columns(4)
            a.metric("Temperature",f"{cur.get('temperature_2m','—')} °C")
            b.metric("Humidity",f"{cur.get('relative_humidity_2m','—')} %")
            c.metric("Precipitation",f"{cur.get('precipitation','—')} mm")
            d.metric("Wind",f"{cur.get('wind_speed_10m','—')} km/h")
            daily=data.get("daily",{})
            if daily:
                frame=pd.DataFrame({"Date":daily["time"],"Rain probability (%)":daily["precipitation_probability_max"],
                                    "Rain (mm)":daily["precipitation_sum"],
                                    "Min temp (°C)":daily["temperature_2m_min"],"Max temp (°C)":daily["temperature_2m_max"]})
                st.dataframe(frame,use_container_width=True,hide_index=True)
                st.info("Advisory: check the local forecast before irrigation or spraying. Avoid field operations during unsafe weather; this prototype does not issue crop-specific alerts.")
            save_record("Weather",city,f"Current: {cur}")
        except Exception as ex: st.error(f"Weather lookup failed: {ex}")

elif page == "History":
    st.title("📋 Prediction History")
    rows=load_history(200)
    if rows:
        df=pd.DataFrame(rows,columns=["Date/time","Module","Inputs","Result"])
        st.dataframe(df,use_container_width=True,hide_index=True)
        if st.button("Refresh history"): st.rerun()
    else: st.info("No predictions saved yet.")

else:
    st.title("About the Project")
    st.markdown("""
**Project title:** AI-Based Smart Agriculture System

**Domain:** Computer Science and Engineering (Data Science)

**Problem statement:** Farmers may lack easy access to integrated decision-support tools for crop selection, nutrient screening, plant-health image analysis and weather information.

**Proposed solution:** A modular web application combining a supervised machine-learning crop classifier, transparent rule-based nutrient screening, optional CNN image classification and a public weather API.

**Algorithms:** Random Forest for crop classification; MobileNetV2 transfer-learning CNN training pipeline for leaf images.

**Database:** SQLite stores user-submitted prediction history locally.

**Future scope:** Integrate calibrated soil sensors, regional soil-test data, multilingual support, offline inference, expert-validated fertilizer rates and field-tested disease datasets.
""")
    st.subheader("Responsible use")
    st.write("This is an academic prototype. Validate datasets, model performance and agronomic advice with qualified local experts before real-world use.")
