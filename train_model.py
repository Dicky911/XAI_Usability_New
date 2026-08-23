import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import pickle
import os

print("Memulai proses persiapan data...")

# --- 1. LOAD DATA DARI FOLDER 'data' ---
movies = pd.read_csv('data/movies.csv')
ratings = pd.read_csv('data/ratings.csv')
links = pd.read_csv('data/links.csv')

# --- 2. EKSTRAK TAHUN DAN FILTER ---
# Mengambil empat angka dalam kurung sebagai tahun
movies['year'] = movies['title'].str.extract(r'\((\d{4})\)')
movies['year'] = pd.to_numeric(movies['year'], errors='coerce')

# Tahun Paling Baru di Dataset
max_year = movies['year'].max()
print(f"Info: Tahun film paling baru di dataset adalah {max_year}")

# UBAH BATAS TAHUN (> 2015 ke atas)
movies_2020s = movies[movies['year'] >= 2015].copy()

if len(movies_2020s) == 0:
    print("Error: Masih tidak ada data! Coba turunkan lagi batas tahunnya.")
    exit()
else:
    print(f"Ditemukan {len(movies_2020s)} film setelah difilter.")

# --- 3. HITUNG RATA-RATA RATING PER FILM ---
# Kita prediksi skor rata-rata yang diberikan penonton untuk setiap film
avg_ratings = ratings.groupby('movieId')['rating'].mean().reset_index()
avg_ratings.rename(columns={'rating': 'avg_rating'}, inplace=True)

# Gabungkan data film dengan rata-rata ratingnya
df_merged = pd.merge(movies_2020s, avg_ratings, on='movieId', how='inner')

# Gabungkan dengan links.csv untuk mendapatkan imdbId
df_merged = pd.merge(df_merged, links[['movieId', 'imdbId']], on='movieId', how='left')

# --- 4. FEATURE ENGINEERING (ONE-HOT ENCODING GENRE) ---
# Mengubah format 'Action|Adventure|Sci-Fi' menjadi kolom-kolom biner (0 dan 1)
genres_encoded = df_merged['genres'].str.get_dummies(sep='|')

# Hapus kolom '(no genres listed)' jika ada karena tidak berguna untuk model
if '(no genres listed)' in genres_encoded.columns:
    genres_encoded.drop(columns=['(no genres listed)'], inplace=True)

# --- 5. PERSIAPAN DATA LATIH & UJI ---
X = genres_encoded
X.index = df_merged['movieId'] # Gunakan movieId sebagai index baris
y = df_merged['avg_rating']
y.index = df_merged['movieId']

# Bagi data: 80% untuk latih, 20% untuk uji coba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Data siap! Melatih Random Forest dengan {len(X_train)} film latih...")

# --- 6. LATIH MODEL RANDOM FOREST ---
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# --- 7. SIMPAN HASIL (EKSPOR FILE) ---
# Pastikan folder 'data' ada 
if not os.path.exists('data'):
    os.makedirs('data')

# 7A. Simpan Model di direktori utama 
with open('model_rf.pkl', 'wb') as f:
    pickle.dump(rf_model, f)

# 7B. Data Latih (X_train) untuk background LIME ke dalam folder data
X_train.to_csv('data/X_train.csv')

# 7C. Data Uji (X_test) untuk pilihan di Sidebar Streamlit ke dalam folder data
# Kita ambil sampel 50 film saja agar dropdown di web tidak terlalu panjang
X_test_sample = X_test.head(50)
X_test_sample.to_csv('data/X_test_sample.csv')

# 7D. Referensi Metadata ke dalam folder data (Untuk ditarik oleh Streamlit)
df_merged[['movieId', 'title', 'year', 'imdbId', 'avg_rating']].to_csv('data/movie_reference.csv', index=False)

print("✅ PELATIHAN SELESAI!")
print("File model_rf.pkl dan file pendukung di dalam folder /data berhasil dibuat/diperbarui.")

# Mengahsilkan ringkasan data
import matplotlib.pyplot as plt
import pandas as pd

# 1. Ambil bobot pentingnya fitur dari model terlatih
importances = rf_model.feature_importances_
feature_names = X_train.columns

# 2. Masukkan ke dalam DataFrame dan urutkan dari yang terbesar
df_importance = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values(by='Importance', ascending=True) # Ascending agar teratas di grafik horizontal

# 3. Buat Grafik Bar Horizontal
plt.figure(figsize=(8, 7))
bars = plt.barh(df_importance['Feature'], df_importance['Importance'], color='#2b7bba')

# 4. Tambahkan angka di samping kanan setiap batang
for bar in bars:
    width = bar.get_width()
    plt.text(
        width + 0.001,                   # Posisi sumbu X (sedikit di kanan batang)
        bar.get_y() + bar.get_height()/2, # Posisi sumbu Y (tengah batang)
        f'{width:.4f}',                  # Format 4 angka di belakang koma (misal: 0.0870)
        va='center', 
        fontsize=8
    )

plt.title("Kontribusi Fitur Genre terhadap Prediksi Model\n(Random Forest Regressor)")
plt.xlabel("Feature Importance")
plt.tight_layout()

# 5. Simpan Grafik sebagai file gambar
plt.savefig('Gambar_4.1_Kontribusi_Fitur_Genre.png', dpi=300)
plt.show()