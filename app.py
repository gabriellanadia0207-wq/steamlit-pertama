import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score

# 1. Konfigurasi Halaman Web (Seperti di PDF)
st.set_page_config(page_title="Regresi/Klasifikasi ML", layout="wide")

# 2. Sidebar Dinamis (Persis seperti di gambar PDF)
st.sidebar.header("⚙️ Pengaturan Model")
st.sidebar.write("Atur parameter di bawah, lalu klik Train Model")

# Pilihan Jenis Model
jenis_model = st.sidebar.radio("Pilih Jenis Model", ["Regresi", "Klasifikasi"])

# Pilihan Dataset
if jenis_model == "Regresi":
    pilihan_dataset = st.sidebar.selectbox("Pilih Dataset", ["Diabetes"])
    pilihan_algo = st.sidebar.selectbox("Pilih Model", ["Linear Regression", "Random Forest Regressor"])
    data = load_diabetes()
else:
    pilihan_dataset = st.sidebar.selectbox("Pilih Dataset", ["Iris"])
    pilihan_algo = st.sidebar.selectbox("Pilih Model", ["Logistic Regression", "Random Forest Classifier"])
    data = load_iris()

# Parameter Lainnya
test_size = st.sidebar.slider("Test Size", 0.1, 0.5, 0.2, 0.05)
random_state = st.sidebar.number_input("Random State", value=42)

# Tombol Train Model
train_button = st.sidebar.button("🚀 Train Model")

# 3. Konten Utama
st.title(f"⚙️ {jenis_model.upper()} / KLASIFIKASI MACHINE LEARNING")
st.write("Aplikasi demo Machine Learning menggunakan dataset dari scikit-learn")

st.info("💡 Silakan atur parameter di sidebar, lalu klik tombol **Train Model** untuk memulai training.")

# Membuat 3 Kolom Info
col1, col2, col3 = st.columns(3)
col1.subheader("📊 Dataset")
col1.write(f"Pilihan saat ini: **{pilihan_dataset}**")
col2.subheader("🧠 Model")
col2.write(f"Algoritma: **{pilihan_algo}**")
col3.subheader("📈 Evaluasi")
col3.write("Metrik lengkap + visualisasi")

st.divider()

# 4. Logika Training Model
if train_button:
    with st.spinner("Sedang melatih model..."):
        # Siapkan Data
        X = pd.DataFrame(data.data, columns=data.feature_names)
        y = data.target
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
        
        # Pilih Model yang sesuai
        if jenis_model == "Regresi":
            if pilihan_algo == "Linear Regression":
                model = LinearRegression()
            else:
                model = RandomForestRegressor(random_state=random_state)
        else:
            if pilihan_algo == "Logistic Regression":
                # Logistic regression butuh max_iter lebih tinggi untuk dataset tertentu
                model = LogisticRegression(max_iter=1000, random_state=random_state)
            else:
                model = RandomForestClassifier(random_state=random_state)
                
        # Latih Model
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Tampilkan Hasil Evaluasi
        st.success(f"✅ Model **{pilihan_algo}** berhasil dilatih pada dataset **{pilihan_dataset}**!")
        
        if jenis_model == "Regresi":
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            st.metric("Mean Squared Error (MSE)", f"{mse:.2f}")
            st.metric("R-squared (R²)", f"{r2:.2f}")
        else:
            acc = accuracy_score(y_test, y_pred)
            st.metric("Akurasi", f"{acc*100:.2f}%")
            st.subheader("Classification Report")
            st.text(classification_report(y_test, y_pred))
            
        st.subheader("Preview Data Uji & Prediksi")
        hasil = pd.DataFrame({'Aktual': y_test, 'Prediksi': y_pred})
        st.dataframe(hasil.head(10))
else:
    st.warning("👈 Silakan klik tombol **Train Model** di sidebar kiri untuk memulai.")
    