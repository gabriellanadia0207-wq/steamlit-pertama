import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris, load_diabetes, load_wine
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neural_network import MLPClassifier 
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
import pymongo
from groq import Groq

# ==========================================
# ⚠️ MASUKKAN KUNCI RAHASIA KAMU DI SINI ⚠️
# ==========================================

# 1. Setup MongoDB (Password sudah diganti jadi simpel)
MONGO_URI = "mongodb+srv://gabriellanadia0207_db_user:membara0404@sensordata.bv5lggd.mongodb.net/"

# 2. Setup Groq AI (WAJIB GANTI DENGAN API KEY GROQ KAMU YANG ASLI!)
GROQ_API_KEY = "gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx" 

# --- SETUP KONEKSI DATABASE & AI (Pakai Cache biar ringan) ---
@st.cache_resource
def init_connections():
    # Koneksi MongoDB
    client = pymongo.MongoClient(MONGO_URI)
    db = client["database_ta"] 
    koleksi_komentar = db["komentar"] 
    
    # Koneksi Groq AI
    ai_client = Groq(api_key=GROQ_API_KEY)
    
    return koleksi_komentar, ai_client

# Panggil fungsinya
koleksi_komentar, ai_client = init_connections()

# --- 1. KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Tugas Akhir ML", layout="wide")

# --- 2. SIDEBAR ---
st.sidebar.header("⚙️ Pengaturan Model")
st.sidebar.write("Atur parameter di bawah, lalu klik Train Model")

jenis_analisis = st.sidebar.radio("Pilih Jenis Model", ["Regresi", "Klasifikasi", "Clustering (K-Means)"])

if jenis_analisis == "Regresi":
    pilihan_dataset = st.sidebar.selectbox("Pilih Dataset", ["Diabetes"])
    pilihan_algo = st.sidebar.selectbox("Pilih Model", ["Linear Regression", "Random Forest Regressor"])
    data = load_diabetes()
else:
    pilihan_dataset = st.sidebar.selectbox("Pilih Dataset", ["Iris", "Wine (UCI Repository)"])
    if pilihan_dataset == "Iris":
        data = load_iris()
    else:
        data = load_wine() 
        
    if jenis_analisis == "Klasifikasi":
        pilihan_algo = st.sidebar.selectbox("Pilih Model", ["Logistic Regression", "Random Forest Classifier", "Deep Learning (MLP Neural Network)"])
    else:
        pilihan_algo = st.sidebar.selectbox("Pilih Model", ["K-Means Clustering"])

if jenis_analisis == "Clustering (K-Means)":
    n_clusters = st.sidebar.slider("Jumlah Cluster (K)", 2, 5, 3)
else:
    test_size = st.sidebar.slider("Test Size", 0.1, 0.5, 0.2, 0.05)

random_state = st.sidebar.number_input("Random State", value=42)
train_button = st.sidebar.button("🚀 Train Model")

# --- 3. KONTEN UTAMA ---
st.title(f"⚙️ {jenis_analisis.upper()} MACHINE LEARNING")
st.write("Aplikasi demo Machine Learning menggunakan dataset dari UCI Repository & Scikit-Learn")
st.info("💡 Silakan atur parameter di sidebar, lalu klik tombol **Train Model** untuk memulai.")

# --- 4. FITUR KOMENTAR PUBLIK (MONGO DB & GROQ AI) ---
with st.expander("💬 Buka Bagian Komentar & Feedback Publik (MongoDB + AI)", expanded=False):
    st.write("Silakan tinggalkan komentar. Komentar akan dianalisa oleh AI Groq.")
    
    nama = st.text_input("Nama Kamu:", key="mongo_nama")
    pesan = st.text_area("Komentar:", key="mongo_pesan")
    
    if st.button("Kirim Komentar"):
        if nama and pesan:
            # Simpan ke MongoDB
            komentar_baru = {"nama": nama, "pesan": pesan}
            koleksi_komentar.insert_one(komentar_baru)
            st.success("Komentar berhasil disimpan ke Database MongoDB!")
        else:
            st.error("Nama dan Komentar tidak boleh kosong!")

    st.write("### Daftar Komentar (Dari Database):")
    
    # Ambil data dari MongoDB
    semua_komentar = list(koleksi_komentar.find({}, {"_id": 0}))
    
    if not semua_komentar:
        st.info("Belum ada komentar.")
    else:
        for k in reversed(semua_komentar):
            st.info(f"**{k['nama']}**: {k['pesan']}")
        
        # FITUR GROQ AI: Auto-Summary & Sentiment Analysis
        st.divider()
        st.subheader("🤖 Analisa AI (Groq)")
        if st.button("Analisa Semua Komentar dengan AI"):
            with st.spinner("AI sedang membaca dan menganalisa komentar..."):
                teks_gabungan = " | ".join([f"{k['nama']}: {k['pesan']}" for k in semua_komentar])
                
                prompt = f"Tolong buatkan ringkasan singkat (maksimal 2 kalimat) dan analisa sentimen (Positif/Negatif/Netral) dari kumpulan komentar berikut ini: \n\n{teks_gabungan}"
                
                chat_completion = ai_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="llama3-8b-8192", 
                )
                
                hasil_ai = chat_completion.choices[0].message.content
                st.success(hasil_ai)

st.divider()

# Tampilkan Tabel Data
st.subheader(f"📊 Preview Dataset: {pilihan_dataset}")
df = pd.DataFrame(data.data, columns=data.feature_names)
if jenis_analisis != "Clustering (K-Means)":
    df['target'] = data.target
st.dataframe(df.head())

csv = df.to_csv(index=False).encode('utf-8')
st.download_button(label="📥 Download Dataset (CSV)", data=csv, file_name=f'dataset_{pilihan_dataset}.csv', mime='text/csv')
st.divider()

# --- 5. LOGIKA TRAINING MODEL ---
if train_button:
    with st.spinner("Sedang memproses data..."):
        if jenis_analisis == "Clustering (K-Means)":
            X = df
            kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
            df['Cluster'] = kmeans.fit_predict(X)
            st.success(f"✅ Clustering berhasil dengan {n_clusters} cluster!")
            st.subheader("Visualisasi Clustering")
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.scatterplot(x=df.iloc[:, 0], y=df.iloc[:, 1], hue=df['Cluster'], palette='viridis', ax=ax, s=100)
            st.pyplot(fig)
        else:
            X = df.drop('target', axis=1)
            y = df['target']
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
            
            if jenis_analisis == "Regresi":
                model = LinearRegression() if pilihan_algo == "Linear Regression" else RandomForestRegressor(random_state=random_state)
            else:
                if pilihan_algo == "Logistic Regression":
                    model = LogisticRegression(max_iter=1000, random_state=random_state)
                elif pilihan_algo == "Random Forest Classifier":
                    model = RandomForestClassifier(random_state=random_state)
                else:
                    model = MLPClassifier(hidden_layer_sizes=(10, 10), max_iter=1000, random_state=random_state)
                
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            st.success(f"✅ Model **{pilihan_algo}** berhasil dilatih pada dataset **{pilihan_dataset}**!")
            
            if jenis_analisis == "Regresi":
                col1, col2 = st.columns(2)
                col1.metric("MSE", f"{mean_squared_error(y_test, y_pred):.2f}")
                col2.metric("R²", f"{r2_score(y_test, y_pred):.2f}")
            else:
                st.metric("Akurasi Model", f"{accuracy_score(y_test, y_pred)*100:.2f}%")
                st.text(classification_report(y_test, y_pred))