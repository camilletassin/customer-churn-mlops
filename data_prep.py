"""
data_prep.py - Preparation commune des donnees
(meme split et meme pretraitement pour les deux modeles)
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
RANDOM_STATE = 42


def load_and_prepare(path=DATA_PATH):
    # 1. Chargement
    df = pd.read_csv(path)

    # 2. Valeurs manquantes : TotalCharges contient des espaces vides 
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"])

    # 3. Suppression de l'identifiant client 
    df = df.drop(columns=["customerID"])

    # 4. Encodage de la cible : Yes -> 1, No -> 0
    y = df["Churn"].map({"Yes": 1, "No": 0})
    X = df.drop(columns=["Churn"])

    # 5. Variables categorielles -> one-hot encoding
    X = pd.get_dummies(X, drop_first=True, dtype=int)

    # 6. Decoupage 60 % train / 20 % validation / 20 % test (stratifie)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=RANDOM_STATE)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=RANDOM_STATE)

    # 7. Normalisation : le scaler est ajuste (fit) sur le TRAIN uniquement
    scaler = StandardScaler()
    X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
    X_val = pd.DataFrame(scaler.transform(X_val), columns=X.columns, index=X_val.index)
    X_test = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)

    return X_train, X_val, X_test, y_train, y_val, y_test