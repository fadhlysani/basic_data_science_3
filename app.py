import streamlit as st
import pandas as pd
import numpy as np
import pickle

# --- 1. Muat Semua Objek (Model, Scaler, dan Encoders) ---
# Pastikan Anda sudah menyimpan file-file ini dari tahap sebelumnya
try:
    with open('model_huber.pkl', 'rb') as f:
        loaded_model = pickle.load(f)

    with open('scaler.pkl', 'rb') as f:
        loaded_scaler = pickle.load(f)

    with open('label_encoders.pkl', 'rb') as f:
        loaded_label_encoders = pickle.load(f)

    # Ambil urutan kolom yang diharapkan scaler secara otomatis
    feature_cols_order = loaded_scaler.feature_names_in_.tolist()
except FileNotFoundError:
    st.error("File model, scaler, atau label encoder tidak ditemukan. Pastikan Anda telah menjalankan bagian 'Mengekspor Model Terbaik dan Penskalaan' di notebook.")
    st.stop()
except Exception as e:
    st.error(f"Terjadi kesalahan saat memuat objek: {e}")
    st.stop()


# --- 2. Fungsi Prediksi ---
def predict_new_data(new_raw_data, label_encoders, scaler, model, expected_order):
    # Ubah input dict ke DataFrame
    df_new = pd.DataFrame([new_raw_data])
    
    # a. Label Encoding untuk kolom yang sudah di-Label Encode saat training
    for col in ['Pendidikan', 'Jurusan']:
        if col in df_new.columns and col in label_encoders:
            # Menggunakan transform, bukan fit_transform!
            # Memastikan nilai kategori ada di kelas encoder yang sudah dilatih
            for val in df_new[col]:
                if val not in label_encoders[col].classes_:
                    # Handle unseen labels by adding them to classes, or assign a default (e.g., -1 or mode)
                    # For simplicity, here we'll just add it, but in a real app, you might want a more robust strategy
                    label_encoders[col].classes_ = np.append(label_encoders[col].classes_, val)

            df_new[col] = label_encoders[col].transform(df_new[col].astype(str))
        elif col in df_new.columns and col not in label_encoders: 
            st.warning(f"Warning: Label encoder for {col} not found. Skipping Label Encoding for this column.")

    # b. One-Hot Encoding untuk kolom yang sudah di-One-Hot Encode saat training
    one_hot_cols_names = ['Jenis_Kelamin', 'Status_Bekerja']
    
    # Buat dummy variables dari data baru
    df_new_one_hot = pd.get_dummies(df_new[one_hot_cols_names], prefix=one_hot_cols_names, dtype=int)
    
    # Drop kolom asli yang akan diganti one-hot
    df_new = df_new.drop(columns=one_hot_cols_names)
    
    # Gabungkan dengan kolom one-hot
    df_new = pd.concat([df_new, df_new_one_hot], axis=1)
    
    # c. Sinkronisasi Kolom (Krusial!)
    # Pastikan semua kolom yang ada saat training tersedia di sini
    # dan diurutkan sesuai urutan expected_order
    
    # Untuk setiap kolom di expected_order yang tidak ada di df_new, tambahkan dengan nilai 0
    for col in expected_order:
        if col not in df_new.columns:
            df_new[col] = 0
    
    # Urutkan kolom df_new agar sesuai dengan urutan fitur saat training
    df_new_processed = df_new[expected_order]

    # d. Scaling & Predict
    X_scaled = scaler.transform(df_new_processed)
    prediction = model.predict(X_scaled)
    
    return prediction[0]

# --- 3. Streamlit App Interface ---
st.title('Prediksi Gaji Awal Lulusan Pelatihan Vokasi')
st.markdown('Aplikasi untuk memprediksi gaji awal berdasarkan data peserta pelatihan.')

with st.sidebar:
    st.header('Input Data Peserta')

    # Input numerik
    usia = st.number_input('Usia', min_value=17.0, max_value=45.0, value=25.0, step=0.1)
    durasi_jam = st.number_input('Durasi Pelatihan (Jam)', min_value=37.0, max_value=89.0, value=60.0, step=1.0)
    nilai_ujian = st.number_input('Nilai Ujian', min_value=71.0, max_value=100.0, value=85.0, step=0.1)

    # Input kategorikal (combobox)
    pendidikan_options = ['SMK', 'SMA', 'D3', 'S1'] # From df['Pendidikan'].value_counts()
    pendidikan = st.selectbox('Pendidikan', options=pendidikan_options, index=pendidikan_options.index('SMK'))

    jurusan_options = ['otomotif', 'desain grafis', 'teknik las', 'teknik listrik', 'administrasi'] # From df['Jurusan'].value_counts()
    jurusan = st.selectbox('Jurusan', options=jurusan_options, index=jurusan_options.index('otomotif'))

    jenis_kelamin_options = ['Laki-laki', 'Wanita'] # From df['Jenis_Kelamin'].value_counts()
    jenis_kelamin = st.selectbox('Jenis Kelamin', options=jenis_kelamin_options, index=jenis_kelamin_options.index('Laki-laki'))

    status_bekerja_options = ['Belum Bekerja', 'Sudah Bekerja'] # From df['Status_Bekerja'].value_counts()
    status_bekerja = st.selectbox('Status Bekerja', options=status_bekerja_options, index=status_bekerja_options.index('Belum Bekerja'))


    # Tombol prediksi
    if st.button('Prediksi Gaji Awal'):
        # Siapkan data baru dalam format dictionary
        new_data = {
            'Usia': usia,
            'Durasi_Jam': durasi_jam,
            'Nilai_Ujian': nilai_ujian,
            'Pendidikan': pendidikan,
            'Jurusan': jurusan,
            'Jenis_Kelamin': jenis_kelamin,
            'Status_Bekerja': status_bekerja,
        }

        try:
            predicted_gaji = predict_new_data(new_data, loaded_label_encoders, loaded_scaler, loaded_model, feature_cols_order)
            st.success(f"Prediksi Gaji_Pertama_Juta: {predicted_gaji:.2f} Juta Rupiah")
        except Exception as e:
            st.error(f"Terjadi kesalahan saat melakukan prediksi: {e}")

st.info("Gunakan sidebar di kiri untuk memasukkan data dan memprediksi gaji awal.")
