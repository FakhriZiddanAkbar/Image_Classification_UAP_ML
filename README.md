# NatureVision AI

Website Streamlit untuk proyek **Natural Landscape Image Classification Using CNN and MobileNetV2**.

## Struktur proyek

```text
NatureVision_Streamlit/
├── app.py
├── requirements.txt
├── assets/
├── models/
│   ├── best_natural_landscape_model.keras
│   ├── custom_cnn_best.keras
│   └── mobilenetv2_best.keras
└── .streamlit/config.toml
```

## Persiapan model

Salin model dari:

```text
MyDrive/UAP_Natural_Landscape/outputs
```

ke folder `models`. File minimal yang wajib tersedia adalah:

```text
best_natural_landscape_model.keras
```

## Menjalankan di Windows

```powershell
cd NatureVision_Streamlit
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Kemudian buka `http://localhost:8501`.

## Deployment Streamlit Community Cloud

1. Pastikan seluruh folder proyek dan model sudah diunggah ke GitHub.
2. Buka https://share.streamlit.io/ dan pilih **Create app**.
3. Pilih repository dan branch GitHub.
4. Isi entrypoint dengan `app.py`.
5. Pada **Advanced settings**, gunakan Python 3.12.
6. Klik **Deploy**.

`requirements.txt` harus berada satu folder dengan `app.py` karena Streamlit Community Cloud membangun environment baru dari daftar dependensi tersebut.

## Kelas prediksi

Urutan kelas model harus tetap:

```python
["forest", "glacier", "mountain", "sea"]
```
