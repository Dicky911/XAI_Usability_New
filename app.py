import streamlit as st
import pandas as pd
import numpy as np
import pickle
import shap
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
import requests

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="XAI Movie Recommender", layout="wide")

# --- 1. FUNGSI TARIK DATA API ---
@st.cache_data
def fetch_movie_metadata(movielens_imdb_id):
    if pd.isna(movielens_imdb_id):
        return None
    # Format ID agar sesuai standar IMDb (tt + 7 digit angka)
    formatted_imdb_id = f"tt{str(int(movielens_imdb_id)).zfill(7)}"
    
    # UBAH BAGIAN INI DENGAN API KEY ANDA
    API_KEY = "b97d7d45"  # Ganti dengan API Key Anda sendiri dari OMDb API
    
    url = f"http://www.omdbapi.com/?i={formatted_imdb_id}&apikey={API_KEY}"
    try:
        response = requests.get(url)
        data = response.json()
        if data.get("Response") == "True":
            return {
                "title": data.get("Title", "Judul Tidak Diketahui"),
                "poster": data.get("Poster", "N/A"),
                "plot": data.get("Plot", "Sinopsis tidak tersedia."),
                "director": data.get("Director", "Tidak diketahui"),
                "year": data.get("Year", "")
            }
    except Exception as e:
        pass
    return None

# --- 2. LOAD ASSETS (Model, Data, & Explainer) ---
@st.cache_resource
def load_assets():
    with open('model_rf.pkl', 'rb') as f:
        model = pickle.load(f)
    # index_col=0 karena kolom pertama di CSV sekarang adalah movieId
    X_train = pd.read_csv('data/X_train.csv', index_col=0)
    X_test = pd.read_csv('data/X_test_sample.csv', index_col=0)
    movie_ref = pd.read_csv('data/movie_reference.csv')
    
    # OPTIMASI: LIME hanya diinisialisasi SATU KALI saat web pertama dibuka
    explainer_lime = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train.values,
        feature_names=X_train.columns.tolist(),
        mode='regression',
        random_state=42
    )
    return model, X_train, X_test, movie_ref, explainer_lime

try:
    model, X_train, X_test, movie_ref, explainer_lime = load_assets()
except FileNotFoundError:
    st.error("Error: File model_rf.pkl atau folder data tidak ditemukan. Jalankan train_model.py terlebih dahulu.")
    st.stop()

# --- 3. SIDEBAR: PANEL EKSPERIMEN ---
st.sidebar.title("Panel Eksperimen")
st.sidebar.info("Pilih film di bawah ini untuk menampilkan prediksi dan penjelasan AI.")

# Filter movie_reference hanya untuk film yang ada di X_test_sample
test_movies = movie_ref[movie_ref['movieId'].isin(X_test.index)]

# Buat dropdown yang menampilkan Judul Film, tapi yang ditangkap sistem adalah movieId-nya
selected_movie_id = st.sidebar.selectbox(
    "Pilih Film (Data Uji):", 
    options=test_movies['movieId'].tolist(),
    format_func=lambda x: test_movies[test_movies['movieId'] == x]['title'].values[0]
)

# Ambil data input dan meta berdasarkan movieId terpilih
input_data = X_test.loc[[selected_movie_id]]
movie_meta = test_movies[test_movies['movieId'] == selected_movie_id].iloc[0]

# --- 4. DASHBOARD UTAMA (METADATA & PREDIKSI) ---
st.title("Sistem Rekomendasi Film Berbasis XAI")
st.write("Aplikasi ini membandingkan visualisasi **SHAP** dan **LIME** untuk menjelaskan prediksi rating.")

# Tarik data dari API
movie_info = fetch_movie_metadata(movie_meta['imdbId'])

# Membagi layar jadi 2 kolom (Kolom kiri untuk Poster, kanan untuk info)
col1, col2 = st.columns([1, 2.5])

with col1:
    if movie_info and movie_info['poster'] != "N/A":
        st.image(movie_info['poster'], use_container_width=True)
    else:
        st.info("🎬 Poster tidak tersedia.")
        
with col2:
    if movie_info:
        st.subheader(f"{movie_info['title']} ({movie_info['year']})")
        st.write(f"**Sutradara:** {movie_info['director']}")
        st.write(f"**Sinopsis:** {movie_info['plot']}")
    else:
        st.subheader(f"{movie_meta['title']} ({int(movie_meta['year'])})")
        st.write("Metadata gagal dimuat dari API.")
        
    st.divider()
    prediction = model.predict(input_data)[0]
    st.metric("🌟 Estimasi Rating Sistem", f"{prediction:.2f} / 5.0")
    
    active_genres = input_data.columns[(input_data == 1).iloc[0]].tolist()
    st.write(f"**Genre Film Ini:** {', '.join(active_genres) if active_genres else '-'}")

st.divider()

# --- 5. VISUALISASI XAI (KOMPARASI) ---
tab1, tab2 = st.tabs(["[TEKNIK A] Penjelasan SHAP", "[TEKNIK B] Penjelasan LIME"])

# --- TAB 1: SHAP ---
with tab1:
    st.subheader("Visualisasi SHAP (Force Plot)")
    st.write("Grafik ini menunjukkan fitur mana yang mendorong rating naik (merah) atau turun (biru).")
    
    explainer_shap = shap.TreeExplainer(model)
    shap_values = explainer_shap.shap_values(input_data)
    
    fig_shap, ax = plt.subplots(figsize=(10, 3))
    shap.force_plot(
        explainer_shap.expected_value, 
        shap_values[0], 
        input_data.iloc[0], 
        matplotlib=True, 
        show=False
    )
    st.pyplot(plt.gcf())
    plt.clf()

# --- TAB 2: LIME ---
with tab2:
    st.subheader("Visualisasi LIME (Feature Importance)")
    st.write("Grafik ini menunjukkan pengaruh fitur terhadap prediksi dalam bentuk bar chart.")
    
    exp = explainer_lime.explain_instance(
        input_data.values[0], 
        model.predict, 
        num_features=10
    )
    
    fig_lime = exp.as_pyplot_figure()
    st.pyplot(fig_lime)
    plt.clf()

# --- 6. FOOTER UNTUK RISET ---
st.sidebar.divider()
if st.sidebar.button("⏱️ Mulai Timer Tugas"):
    st.sidebar.success("Waktu dimulai! Catat waktu partisipan secara manual.")