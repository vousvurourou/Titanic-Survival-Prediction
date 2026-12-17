import os
import streamlit as st
import pandas as pd
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_titanic.pkl")

model = joblib.load(MODEL_PATH)

st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="centered"
)

st.title("🚢 Titanic Survival Prediction")
st.write(
    "Masukkan karakteristik penumpang untuk "
    "memprediksi apakah penumpang akan selamat."
)

st.info(
    "Aplikasi ini merupakan demonstrasi machine learning "
    "berdasarkan dataset historis Titanic."
)

with st.form("form_penumpang"):
    st.subheader("Data Penumpang")

    jenis_kelamin = st.selectbox(
        "Jenis kelamin",
        ["male", "female"],
        format_func=lambda x: {
            "male": "laki-laki",
            "female": "perempuan"
        }[x]
    )

    usia = st.number_input(
        "Usia (tahun)",
        min_value=0,
        max_value=100,
        value=25
    )

    kelas = st.selectbox(
        "Kelas tiket",
        [1, 2, 3]
    )

    saudara_pasangan = st.number_input(
        "Jumlah saudara/pasangan di kapal",
        min_value=0,
        max_value=10,
        value=0
    )

    orang_tua_anak = st.number_input(
        "Jumlah orang tua/anak di kapal",
        min_value=0,
        max_value=10,
        value=0
    )

    tarif = st.number_input(
        "Tarif tiket",
        min_value=0.0,
        max_value=600.0,
        value=30.0,
        step=1.0
    )

    pelabuhan = st.selectbox(
        "Pelabuhan keberangkatan",
        ["S", "C", "Q"],
        format_func=lambda x: {
            "S": "Southampton",
            "C": "Cherbourg",
            "Q": "Queenstown"
        }[x]
    )

    tombol_prediksi = st.form_submit_button(
        "Prediksi Keselamatan"
    )

if tombol_prediksi:
    data_baru = pd.DataFrame([{
        "Pclass": kelas,
        "Sex": jenis_kelamin,
        "Age": usia,
        "SibSp": saudara_pasangan,
        "Parch": orang_tua_anak,
        "Fare": tarif,
        "Embarked": pelabuhan
    }])

    hasil = model.predict(data_baru)[0]
    probabilitas = model.predict_proba(data_baru)[0]
    keyakinan_model = probabilitas[int(hasil)] * 100

    st.subheader("Hasil Prediksi")

    if hasil == 1:
        st.success("Hasil model: diprediksi selamat")
    else:
        st.error("Hasil model: diprediksi tidak selamat")

    st.write(
        f"Probabilitas untuk kelas prediksi: "
        f"{keyakinan_model:.2f}%"
    )

    st.caption(
        "Hasil ini adalah prediksi statistik model, "
        "bukan jaminan keselamatan individu."
    )
