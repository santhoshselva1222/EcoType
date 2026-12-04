
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="EcoType - Forest Prediction",
    page_icon="🌲",
    layout="wide"
)

# Load model files from project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_model():
    model_path = os.path.join(BASE_DIR, "ecotype_random_forest.pkl")
    features_path = os.path.join(BASE_DIR, "ecotype_features.pkl")

    if not os.path.exists(model_path):
        with open(model_path, "wb") as output:
            for i in range(1, 5):
                part_path = os.path.join(BASE_DIR, f"model_part_{i}.bin")

                with open(part_path, "rb") as part:
                    while True:
                        chunk = part.read(1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)

    model = joblib.load(model_path)
    features = joblib.load(features_path)

    return model, features
model, feature_names = load_model()

cover_types = {
    1: "Spruce/Fir",
    2: "Lodgepole Pine",
    3: "Ponderosa Pine",
    4: "Cottonwood/Willow",
    5: "Aspen",
    6: "Douglas-fir",
    7: "Krummholz"
}

st.title("🌲 EcoType")
st.subheader("Forest Cover Type Prediction Using Machine Learning")

st.write(
    "Enter environmental and geographical features "
    "to predict the forest cover type."
)

st.divider()

st.header("1. Terrain Information")

col1, col2 = st.columns(2)

with col1:
    elevation = st.number_input("Elevation", 0, 5000, 2500)
    aspect = st.number_input("Aspect", 0, 360, 180)
    slope = st.number_input("Slope", 0, 90, 15)
    horizontal_hydrology = st.number_input(
        "Horizontal Distance to Hydrology", 0, 10000, 200
    )
    vertical_hydrology = st.number_input(
        "Vertical Distance to Hydrology", -1000, 1000, 20
    )

with col2:
    roadways = st.number_input(
        "Horizontal Distance to Roadways", 0, 10000, 1000
    )
    hillshade_9am = st.number_input("Hillshade 9 AM", 0, 255, 220)
    hillshade_noon = st.number_input("Hillshade Noon", 0, 255, 230)
    hillshade_3pm = st.number_input("Hillshade 3 PM", 0, 255, 140)
    fire_points = st.number_input(
        "Horizontal Distance to Fire Points", 0, 10000, 1500
    )

st.header("2. Environmental Information")

col3, col4 = st.columns(2)

with col3:
    wilderness = st.selectbox(
        "Wilderness Area",
        options=[0, 1, 2, 3],
        format_func=lambda x: f"Wilderness Area {x}"
    )

with col4:
    soil = st.selectbox(
        "Soil Type",
        options=list(range(40)),
        format_func=lambda x: f"Soil Type {x}"
    )

if st.button("Predict Forest Cover Type", type="primary"):

    input_data = {feature: 0 for feature in feature_names}

    numerical_values = {
        "Elevation": elevation,
        "Aspect": aspect,
        "Slope": slope,
        "Horizontal_Distance_To_Hydrology": horizontal_hydrology,
        "Vertical_Distance_To_Hydrology": vertical_hydrology,
        "Horizontal_Distance_To_Roadways": roadways,
        "Hillshade_9am": hillshade_9am,
        "Hillshade_Noon": hillshade_noon,
        "Hillshade_3pm": hillshade_3pm,
        "Horizontal_Distance_To_Fire_Points": fire_points
    }

    input_data.update(numerical_values)

    input_data[f"Wilderness_Area_{wilderness}"] = 1
    input_data[f"Soil_Type_{soil}"] = 1

    input_df = pd.DataFrame([input_data], columns=feature_names)

    prediction = int(model.predict(input_df)[0])

    st.success("Prediction Completed!")
    st.subheader("Predicted Forest Cover Type")
    st.title(f"Class {prediction}: {cover_types[prediction]}")

    st.info(
        f"The model predicts {cover_types[prediction]} "
        "for the selected geographical conditions."
    )

st.divider()

st.caption(
    "EcoType | Machine Learning Project | Random Forest Classifier"
)
