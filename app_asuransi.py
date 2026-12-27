import streamlit as st
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="Prediksi Biaya Asuransi Kesehatan", page_icon="🏥", layout="centered")

@st.cache_resource
def load_model():
    df = pd.read_csv("insurance.csv")
    X = df.drop("charges", axis=1)
    y = df["charges"]

    categorical_features = ["sex", "smoker", "region"]
    numeric_features = ["age", "bmi", "children"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features),
        ]
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=100, random_state=42)),
    ])
    model.fit(X, y)
    return model

model = load_model()

st.title("🏥 Prediksi Biaya Asuransi Kesehatan")
st.write("Masukkan data diri di bawah ini untuk memprediksi estimasi biaya asuransi kesehatan tahunan menggunakan model **Random Forest Regressor**.")

st.divider()

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Usia (Tahun)", min_value=18, max_value=100, value=30, step=1)
    sex = st.selectbox("Jenis Kelamin", options=["male", "female"], format_func=lambda x: "Laki-laki" if x == "male" else "Perempuan")
    bmi = st.number_input("BMI (Body Mass Index)", min_value=10.0, max_value=60.0, value=25.0, step=0.1)

with col2:
    children = st.number_input("Jumlah Anak / Tanggungan", min_value=0, max_value=10, value=1, step=1)
    smoker = st.selectbox("Apakah Perokok?", options=["no", "yes"], format_func=lambda x: "Tidak" if x == "no" else "Ya")
    region = st.selectbox("Wilayah Tempat Tinggal", options=["southeast", "southwest", "northeast", "northwest"])

st.divider()

if st.button("Prediksi Biaya Asuransi", type="primary", use_container_width=True):
    input_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region,
    }])

    prediksi = model.predict(input_data)[0]

    st.success(f"### Estimasi Biaya Asuransi Tahunan: **${prediksi:,.2f}**")
    st.caption("Catatan: Nilai prediksi di atas merupakan estimasi berdasarkan model machine learning dari dataset Medical Cost Personal Datasets.")