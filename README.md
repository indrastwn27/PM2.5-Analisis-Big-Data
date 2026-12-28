# Prediksi Tingkat Keparahan PM2.5 pada Fenomena Kabut Asap Kubu Raya (XGBoost vs MLP)

Proyek Tugas Akhir Big Data: Perbandingan algoritma **Extreme Gradient Boosting (XGBoost)** dan **Multi-Layer Perceptron (MLP)** untuk klasifikasi 5 kategori tingkat keparahan $\text{PM}_{2.5}$ berdasarkan standar ISPU (Permen LHK No. 14 Tahun 2020) di Kabupaten Kubu Raya, Kalimantan Barat.

## Struktur Proyek
- `Eksperimen_XGBoost_vs_MLP_PM25_KubuRaya.ipynb` — Notebook Jupyter lengkap (telah dieksekusi beserta seluruh grafik dan tabel output).
- `app.py` — Aplikasi Dashboard Web Interaktif berbasis **Streamlit**.
- `requirements.txt` — Daftar pustaka Python untuk *deployment* ke **Streamlit Community Cloud**.
- `Laporan_TA_BigData_XGBoost_vs_MLP_PM25_KubuRaya.docx` — Dokumen Laporan Lengkap (Times New Roman 12pt, Margin 3, 3, 4, 4 cm, Bab 1–6 + Lampiran).
- `data/dataset_pm25_kuburaya_normalized.xlsx` — Dataset gabungan hasil ekstraksi fitur & normalisasi Min-Max `[0, 1]` untuk Lampiran.
- `models/` — Model terlatih (`xgboost_pm25_model.joblib`, `mlp_pm25_model.joblib`, `minmax_scaler.joblib`, dan `evaluation_summary.json`).
- `figures/` — Seluruh grafik beresolusi tinggi hasil eksperimen & *flowchart* penelitian.

## Cara Menjalankan Dashboard Streamlit Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Cara Deploy ke Streamlit Community Cloud
1. Unggah seluruh isi folder ini ke repositori **GitHub** baru.
2. Buka https://share.streamlit.io dan masuk menggunakan akun GitHub.
3. Klik **Create app**, pilih repositori Anda, cabang `main`, dan isi **Main file path** dengan `app.py`.
4. Klik **Deploy!** untuk mendapatkan URL publik aplikasi (`https://<nama-app>.streamlit.app`).
# PM2.5-Analisis-Big-Data
