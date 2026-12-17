# Titanic Survival Prediction

## Deskripsi
Proyek klasifikasi untuk memprediksi status keselamatan penumpang Titanic berdasarkan karakteristik penumpang.

## Struktur folder
- `dataset/`: dataset Titanic
- `persiapan_data/`: pemeriksaan dan preprocessing data
- `algoritma/`: eksperimen Random Forest, Decision Tree, ANN, SVM, KNN, dan perbandingan model
- `buat_model.py`: melatih model final dan menyimpan `model_titanic.pkl`
- `app.py`: aplikasi prediksi menggunakan Streamlit

## Fitur dan target
Fitur: `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`.
Target: `Survived` (0 = tidak selamat, 1 = selamat).

## Cara menjalankan
Jalankan perintah dari folder `titanic/`:

```bash
pip install -r requirements.txt
python buat_model.py
streamlit run app.py
```

Untuk membuka notebook, jalankan:

```bash
jupyter notebook
```

Lalu buka notebook pada folder `persiapan_data/` dan `algoritma/`.

## Hasil eksperimen
Dengan pembagian data 80% training dan 20% testing serta `random_state=42`, hasil akurasi yang tercatat:
- Random Forest: 81.56%
- Decision Tree: 82.68%
- ANN: 81.01%
- SVM: 81.56%
- KNN: 81.56%

Decision Tree memperoleh akurasi tertinggi pada eksperimen ini. Nilai tersebut merupakan hasil pada pembagian data yang digunakan, bukan jaminan performa pada data baru.

## Catatan
Notebook persiapan data melakukan imputasi nilai kosong, standarisasi fitur numerik, dan One-Hot Encoding fitur kategorikal. Setiap notebook algoritma memiliki pipeline preprocessing agar transformasi dipelajari hanya dari data training.
