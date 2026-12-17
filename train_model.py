"""Melatih model prediksi keselamatan penumpang Titanic dan menyimpannya.

Pemakaian:
    python train_model.py              # membaca train.csv di folder ini
    python train_model.py data/train.csv
"""
import sys

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PATH = sys.argv[1] if len(sys.argv) > 1 else "train.csv"
FITUR = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
NUMERIK = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
KATEGORIK = ["Sex", "Embarked"]

df = pd.read_csv(PATH)
X, y = df[FITUR], df["Survived"]


def buat_praproses(skala=False):
    langkah_num = [("imp", SimpleImputer(strategy="median"))]
    if skala:
        langkah_num.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(langkah_num), NUMERIK),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), KATEGORIK),
    ])


# Baseline pembanding
baseline = Pipeline([("prep", buat_praproses()),
                     ("clf", DummyClassifier(strategy="most_frequent"))])
logreg = Pipeline([("prep", buat_praproses(skala=True)),
                   ("clf", LogisticRegression(max_iter=1000))])

# Model utama
model_titanic = Pipeline([
    ("prep", buat_praproses()),
    ("rf", RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42)),
])

print("Perbandingan akurasi CV 5-fold:")
for nama, m in [("Baseline (kelas terbanyak)", baseline),
                ("Logistic Regression", logreg),
                ("Random Forest (model utama)", model_titanic)]:
    print(f"  {nama:28s} {cross_val_score(m, X, y, cv=5).mean():.3f}")

model_titanic.fit(X, y)
joblib.dump(model_titanic, "model_titanic.joblib")
print("Model disimpan ke model_titanic.joblib")

contoh = pd.DataFrame([
    {"Pclass": 1, "Sex": "female", "Age": 29, "SibSp": 0, "Parch": 0, "Fare": 80.0, "Embarked": "C"},
    {"Pclass": 3, "Sex": "male", "Age": 25, "SibSp": 0, "Parch": 0, "Fare": 7.25, "Embarked": "S"},
])
print("Peluang selamat contoh:", model_titanic.predict_proba(contoh)[:, 1].round(3))
