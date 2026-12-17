
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


df = pd.read_csv("dataset/Titanic-Dataset.csv")

fitur = [
    "Pclass", "Sex", "Age", "SibSp",
    "Parch", "Fare", "Embarked"
]

X = df[fitur]
y = df["Survived"]

kolom_numerik = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
kolom_kategori = ["Sex", "Embarked"]


proses_numerik = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

proses_kategori = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numerik", proses_numerik, kolom_numerik),
    ("kategori", proses_kategori, kolom_kategori)
])

model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", DecisionTreeClassifier(random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model.fit(X_train, y_train)

prediksi = model.predict(X_test)
akurasi = accuracy_score(y_test, prediksi)

print(f"Akurasi Decision Tree: {akurasi:.4f}")
print(f"Persentase akurasi: {akurasi * 100:.2f}%")

joblib.dump(model, "model_titanic.pkl")

print("Model berhasil disimpan.")


#kode jalanin webnya -> streamlit run app.py