
import streamlit as st
import pandas as pd
import pickle
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

# --- 1. Memuat Model, Scaler, dan Label Encoder yang Telah Disimpan ---
# Menggunakan st.cache_resource untuk menghindari memuat ulang model setiap kali aplikasi di-refresh
@st.cache_resource
def load_assets():
    try:
        with open('huber_regressor_model.pkl', 'rb') as file:
            model = pickle.load(file)

        with open('standard_scaler.pkl', 'rb') as file:
            scaler = pickle.load(file)

        with open('label_encoder.pkl', 'rb') as file:
            label_encoders = pickle.load(file)
        return model, scaler, label_encoders
    except FileNotFoundError as e:
        st.error(f"Error: File model/scaler/encoder tidak ditemukan. Pastikan file .pkl ada di direktori kerja yang sama. Detail: {e}")
        st.stop()

model_loaded, scaler_loaded, label_encoder_loaded = load_assets()

# --- 2. Menentukan Parameter Pra-pemrosesan dari Tahap Training ---
# Batas outlier (dari kernel state notebook sebelumnya)
# These values are derived from `_ZPxR7co_bUS` cell output.
batas_atas_usia = 45.62828188722618
batas_bawah_usia = 17.508830281391
batas_atas_jam = 89.5
batas_bawah_jam = 37.5
batas_atas_nilai = 100.34794375657984
batas_bawah_nilai = 71.27876481054804

# Urutan kolom yang diharapkan oleh model (dari x_train selama training)
# This comes from the definition in cell `IxiDtLb8bpVz`
x_train_columns = [
    'Usia', 'Durasi_Jam', 'Nilai_Ujian', 'Pendidikan', 'Jurusan',
    'Jenis_Kelamin_Laki-laki', 'Jenis_Kelamin_Wanita',
    'Status_Bekerja_Belum Bekerja', 'Status_Bekerja_Sudah Bekerja'
]

# Semua kolom one-hot yang mungkin muncul dari data training
# This comes from the definition in cell `IxiDtLb8bpVz`
full_one_hot_columns = [
    'Jenis_Kelamin_Laki-laki', 'Jenis_Kelamin_Wanita',
    'Status_Bekerja_Belum Bekerja', 'Status_Bekerja_Sudah Bekerja'
]

# List of categorical columns for label and one-hot encoding
# Based on cell `2kVrdta45EGf`
list_label_enc = ['Pendidikan', 'Jurusan']
list_one_hot = ['Jenis_Kelamin', 'Status_Bekerja']

# Define actual categories for dropdowns based on label_encoder_loaded and direct observation from df_bersih
pendidikan_options = label_encoder_loaded['Pendidikan'].classes_
jurusan_options = label_encoder_loaded['Jurusan'].classes_
jenis_kelamin_options = ['Laki-laki', 'Wanita'] # Standardized values
status_bekerja_options = ['Sudah Bekerja', 'Belum Bekerja']

# --- 3. Fungsi Pra-pemrosesan Data Baru ---
def preprocess_for_prediction(new_data_dict, scaler, label_encoders, model_input_columns, one_hot_cols_expected):
    df_new = pd.DataFrame([new_data_dict])

    # a. Standarisasi Teks
    # Mapping Jenis_Kelamin
    mapping_gender = {"L": 'Laki-laki', 'Pria': 'Laki-laki', 'P': 'Wanita'}
    # Apply mapping only if the input contains non-standardized values
    if df_new['Jenis_Kelamin'].iloc[0] in mapping_gender:
        df_new['Jenis_Kelamin'] = df_new['Jenis_Kelamin'].replace(mapping_gender)
    # Mengubah Jurusan ke Title Case (as was done in training)
    df_new['Jurusan'] = df_new['Jurusan'].str.title()
    # Menghapus whitespace di kolom kategorikal
    for col in ['Jenis_Kelamin', 'Pendidikan', 'Jurusan', 'Status_Bekerja']:
        df_new[col] = df_new[col].str.strip()

    # b. Penanganan Outlier (Clipping) untuk fitur numerik
    df_new['Usia'] = df_new['Usia'].clip(lower=batas_bawah_usia, upper=batas_atas_usia)
    df_new['Durasi_Jam'] = df_new['Durasi_Jam'].clip(lower=batas_bawah_jam, upper=batas_atas_jam)
    df_new['Nilai_Ujian'] = df_new['Nilai_Ujian'].clip(lower=batas_bawah_nilai, upper=batas_atas_nilai)

    # c. Encoding Fitur Kategorikal
    # Label Encoding
    for col in list_label_enc: # Use the global list_label_enc
        df_new[col] = label_encoders[col].transform(df_new[col])

    # One-Hot Encoding
    # Use the global list_one_hot for columns to process
    one_hot_df_processed = pd.get_dummies(df_new[list_one_hot], prefix = list_one_hot)
    one_hot_df_processed = one_hot_df_processed.astype(int)

    # Memastikan semua kolom one-hot yang diharapkan ada, isi 0 jika tidak ada
    one_hot_df_final = pd.DataFrame(0, index=one_hot_df_processed.index, columns=one_hot_cols_expected)
    for col in one_hot_df_processed.columns:
        if col in one_hot_cols_expected:
            one_hot_df_final[col] = one_hot_df_processed[col]

    # Menggabungkan semua fitur setelah pra-pemrosesan
    numerical_features_for_scaling = ['Usia', 'Durasi_Jam', 'Nilai_Ujian']
    other_processed_features = list_label_enc # These are now label encoded

    # Drop the original categorical columns that were one-hot encoded
    df_features_temp = df_new.drop(columns=list_one_hot)
    
    final_input_df = pd.concat([
        df_features_temp[numerical_features_for_scaling + other_processed_features],
        one_hot_df_final
    ], axis=1)

    # d. Penskalaan Fitur Numerik
    final_input_df[numerical_features_for_scaling] = scaler.transform(final_input_df[numerical_features_for_scaling])

    # e. Memastikan urutan kolom sesuai dengan data training
    final_input_df = final_input_df[model_input_columns]

    return final_input_df

# --- 4. Streamlit UI ---
st.title("Prediksi Gaji Awal Lulusan Pelatihan Vokasi")
st.write("Aplikasi untuk memprediksi gaji awal berdasarkan profil peserta pelatihan.")

# Input dari pengguna
st.header("Informasi Peserta Pelatihan")

col1, col2 = st.columns(2)

with col1:
    usia = st.number_input("Usia", min_value=17, max_value=60, value=25)
    durasi_pelatihan = st.number_input("Durasi Pelatihan (Jam)", min_value=30, max_value=100, value=60)
    nilai_ujian = st.number_input("Nilai Ujian", min_value=0, max_value=100, value=85)
    pendidikan = st.selectbox("Pendidikan", options=pendidikan_options)

with col2:
    jurusan = st.selectbox("Jurusan", options=jurusan_options)
    jenis_kelamin = st.selectbox("Jenis Kelamin", options=jenis_kelamin_options)
    status_bekerja = st.selectbox("Status Bekerja", options=status_bekerja_options)


# --- 5. Prediksi ---
if st.button("Prediksi Gaji"):
    new_input_data = {
        'Usia': usia,
        'Durasi_Jam': durasi_pelatihan,
        'Nilai_Ujian': nilai_ujian,
        'Pendidikan': pendidikan,
        'Jurusan': jurusan,
        'Jenis_Kelamin': jenis_kelamin,
        'Status_Bekerja': status_bekerja
    }

    processed_data = preprocess_for_prediction(
        new_input_data,
        scaler_loaded,
        label_encoder_loaded,
        x_train_columns,
        full_one_hot_columns
    )

    predicted_salary = model_loaded.predict(processed_data)[0]

    st.subheader("Hasil Prediksi Gaji Awal")
    st.success(f"Gaji awal yang diprediksi adalah: **Rp {predicted_salary * 1_000_000:,.2f}**")
    st.info(f"(Setara dengan {predicted_salary:.2f} Juta Rupiah)")

st.markdown("---")
st.markdown("Aplikasi ini dibuat menggunakan model Huber Regressor.")
