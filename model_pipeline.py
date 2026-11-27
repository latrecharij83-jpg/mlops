"""model_pipeline.py : fonctions modulaires du pipeline ML (Customer Churn)."""

import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

TARGET = "Exited"
COLUMNS_TO_DROP = ["Surname", "Geography", "RowNumber", "CustomerId"]


def prepare_data(csv_path, test_size=0.2, random_state=1):
    """Charge et prétraite les données.

    Args:
        csv_path (str): chemin du fichier CSV.
        test_size (float): proportion du jeu de test.
        random_state (int): graine aléatoire du split.

    Returns:
        tuple: x_train, x_test, y_train, y_test.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")

    df = pd.read_csv(csv_path)
    if TARGET not in df.columns:
        raise ValueError(f"La colonne cible '{TARGET}' est absente du fichier.")

    # Encodage de Gender (Female=0, Male=1)
    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])

    # Suppression des colonnes inutiles
    df = df.drop(columns=[c for c in COLUMNS_TO_DROP if c in df.columns])

    x = df.drop(columns=[TARGET])
    y = df[TARGET]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )
    print(f"[prepare_data] x_train : {x_train.shape} | x_test : {x_test.shape}")
    return x_train, x_test, y_train, y_test


def train_model(x_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un RandomForestClassifier et le retourne."""
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    rf.fit(x_train, y_train)
    print("[train_model] Entraînement terminé.")
    return rf


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle : accuracy, matrice de confusion, rapport.

    Returns:
        float: l'accuracy.
    """
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"[evaluate_model] Accuracy : {accuracy * 100:.2f} %")
    print("Matrice de confusion :\n", confusion_matrix(y_test, y_pred))
    print("Rapport de classification :\n", classification_report(y_test, y_pred))
    return accuracy


def save_model(model, path="classifier.joblib"):
    """Sauvegarde le modèle avec joblib."""
    joblib.dump(model, path)
    print(f"[save_model] Modèle sauvegardé : {path}")


def load_model(path="classifier.joblib"):
    """Charge un modèle sauvegardé avec joblib."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Modèle introuvable : {path}. Lancez d'abord --train.")
    model = joblib.load(path)
    print(f"[load_model] Modèle chargé : {path}")
    return model
