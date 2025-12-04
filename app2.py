import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io.wavfile import write
import tempfile
import os

st.title("🩺 Sistem Deteksi Anomali Tekanan Darah + Prediksi RK4")

st.write("Masukkan data tensi secara manual untuk dianalisis.")

# ============================
# 1. INPUT DATA MANUAL
# ============================
nama = st.text_input("Nama Pasien")

st.subheader("Input Data Tekanan Darah")
sys1 = st.number_input("Systolic 1", min_value=0.0)
dia1 = st.number_input("Diastolic 1", min_value=0.0)
sys2 = st.number_input("Systolic 2", min_value=0.0)
dia2 = st.number_input("Diastolic 2", min_value=0.0)
sys3 = st.number_input("Systolic 3", min_value=0.0)
dia3 = st.number_input("Diastolic 3", min_value=0.0)
sys4 = st.number_input("Systolic 4", min_value=0.0)
dia4 = st.number_input("Diastolic 4", min_value=0.0)

if st.button("🔍 Analisis"):
    systolic = [sys1, sys2, sys3, sys4]
    diastolic = [dia1, dia2, dia3, dia4]
    tanggal = list(range(1, 5))

    df = pd.DataFrame({
        "Nama": nama,
        "Tanggal": tanggal,
        "Systolic": systolic,
        "Diastolic": diastolic
    })

    st.subheader("📄 Data Tensi")
    st.dataframe(df)

    # ============================
    # 2. DETEKSI ANOMALI
    # ============================
    df['Anomali_Threshold'] = (df['Systolic'] >= 160) | (df['Diastolic'] >= 100)

    df['Z_Sys'] = (df['Systolic'] - df['Systolic'].mean()) / df['Systolic'].std()
    df['Z_Dia'] = (df['Diastolic'] - df['Diastolic'].mean()) / df['Diastolic'].std()

    df['Anomali_Zscore'] = (abs(df['Z_Sys']) > 2.5) | (abs(df['Z_Dia']) > 2.5)

    df['Delta_Sys'] = df['Systolic'].diff().abs()
    df['Delta_Dia'] = df['Diastolic'].diff().abs()

    df['Anomali_Lonjakan'] = (df['Delta_Sys'] > 20) | (df['Delta_Dia'] > 15)

    df['Anomali_Total'] = (
        df['Anomali_Threshold'] | df['Anomali_Zscore'] | df['Anomali_Lonjakan']
    )

    anomali = df['Anomali_Total'].sum()

    # ============================
    # 3. PREDIKSI RK4
    # ============================
    def rk4_predict(last, prev):
        slope = last - prev
        def f(t, y): return slope
        
        h = 1
        k1 = f(0, last)
        k2 = f(0.5, last + 0.5 * k1)
        k3 = f(0.5, last + 0.5 * k2)
        k4 = f(1, last + k3)
        return last + (1/6) * (k1 + 2*k2 + 2*k3 + k4)

    pred_sys = rk4_predict(df['Systolic'].iloc[-1], df['Systolic'].iloc[-2])
    pred_dia = rk4_predict(df['Diastolic'].iloc[-1], df['Diastolic'].iloc[-2])

    df.loc[df.index[-1], "Prediksi_Sys"] = pred_sys
    df.loc[df.index[-1], "Prediksi_Dia"] = pred_dia

    st.subheader("📊 Hasil Analisis Lengkap")
    st.dataframe(df)

    # ============================
    # 4. ALARM
    # ============================
    if anomali > 0:
        st.error(f"🚨 TERDETEKSI {anomali} ANOMALI!")

        # Buat file audio sementara
        sr = 44100
        t = np.linspace(0, 1, sr)
        tone = 0.5 * np.sin(2 * np.pi * 800 * t)

        temp_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        write(temp_wav.name, sr, tone.astype(np.float32))

        st.audio(temp_wav.name)

    else:
        st.success("✔ Tidak ada anomali. Data aman.")

    # ============================
    # 5. GRAFIK
    # ============================
    st.subheader("📈 Grafik Tekanan Darah")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df["Tanggal"], df["Systolic"], label="Systolic")
    ax.plot(df["Tanggal"], df["Diastolic"], label="Diastolic")

    # titik anomali
    anomaly_idx = df[df["Anomali_Total"]].index
    ax.scatter(df["Tanggal"].iloc[anomaly_idx],
               df["Systolic"].iloc[anomaly_idx],
               color='red', s=100, label="Anomali")

    ax.set_xlabel("Pengukuran ke-")
    ax.set_ylabel("Tekanan Darah (mmHg)")
    ax.set_title(f"Grafik Tensi {nama}")
    ax.grid(True)
    ax.legend()

    st.pyplot(fig)
