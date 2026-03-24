import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. Load the saved model and preprocessors
model = joblib.load('bean_model.pkl')
scaler = joblib.load('bean_scaler.pkl')
le = joblib.load('bean_encoder.pkl')
max_vals = joblib.load('max_vals.pkl')

# 2. Set up the Streamlit UI
st.set_page_config(page_title="Dry Bean Classifier", page_icon="🫘", layout="centered")
st.title("🫘 AI Dry Bean Classifier")
st.write("Enter the physical measurements of the bean below to predict its exact class!")

# 3. Create input sliders/number boxes in the Sidebar
st.sidebar.header("Input Bean Measurements")

# We use standard default values roughly based on the dataset averages
Area = st.sidebar.number_input("Area", value=53000.0)
Perimeter = st.sidebar.number_input("Perimeter", value=850.0)
MajorAxisLength = st.sidebar.number_input("Major Axis Length", value=320.0)
MinorAxisLength = st.sidebar.number_input("Minor Axis Length", value=200.0)
AspectRatio = st.sidebar.number_input("Aspect Ratio", value=1.5)
Eccentricity = st.sidebar.number_input("Eccentricity", value=0.7)
ConvexArea = st.sidebar.number_input("Convex Area", value=53800.0)
EquivDiameter = st.sidebar.number_input("Equivalent Diameter", value=250.0)
Extent = st.sidebar.number_input("Extent", value=0.7)
Solidity = st.sidebar.number_input("Solidity", value=0.98)
Roundness = st.sidebar.number_input("Roundness", value=0.87)
Compactness = st.sidebar.number_input("Compactness", value=0.8)
ShapeFactor1 = st.sidebar.number_input("ShapeFactor1", value=0.006)
ShapeFactor2 = st.sidebar.number_input("ShapeFactor2", value=0.001)
ShapeFactor3 = st.sidebar.number_input("ShapeFactor3", value=0.6)
ShapeFactor4 = st.sidebar.number_input("ShapeFactor4", value=0.99)

# 4. Create a Prediction Button
if st.button("Predict Bean Class 🚀"):
    # Put inputs into a dataframe
    input_data = pd.DataFrame([[Area, Perimeter, MajorAxisLength, MinorAxisLength, AspectRatio, Eccentricity, 
                                ConvexArea, EquivDiameter, Extent, Solidity, Roundness, Compactness, 
                                ShapeFactor1, ShapeFactor2, ShapeFactor3, ShapeFactor4]], 
                              columns=['Area', 'Perimeter', 'MajorAxisLength', 'MinorAxisLength', 'AspectRation', 'Eccentricity', 
                                       'ConvexArea', 'EquivDiameter', 'Extent', 'Solidity', 'roundness', 'Compactness', 
                                       'ShapeFactor1', 'ShapeFactor2', 'ShapeFactor3', 'ShapeFactor4'])
    
    # --- APPLY THE EXACT SAME PREPROCESSING FROM TASK 4 ---
    
    # Log transform for right skew
    pos_skewed = ['Area', 'Perimeter', 'MajorAxisLength', 'ConvexArea', 'EquivDiameter']
    for col in pos_skewed:
        input_data[col] = np.log1p(input_data[col])

    # Reflection + Log transform for left skew (using the saved max values!)
    neg_skewed = ['Extent', 'Solidity', 'ShapeFactor4']
    for col in neg_skewed:
        input_data[col] = np.log1p(max_vals[col] + 1 - input_data[col])
        
    # Scale features
    input_scaled = scaler.transform(input_data)
    
    # Predict
    prediction_encoded = model.predict(input_scaled)
    prediction_name = le.inverse_transform(prediction_encoded)[0]
    
    # Show output
    st.success(f"### The predicted bean class is: **{prediction_name.upper()}** 🌾")
    st.balloons()
