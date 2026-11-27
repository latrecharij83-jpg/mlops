"""pipeline_prefect.py : orchestration du pipeline ML avec Prefect.

Exemples :
    python pipeline_prefect.py --flow install
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow train
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow predict
    python pipeline_prefect.py --flow all
"""

import argparse
import os
import subprocess  # nosec B404
import sys

import pandas as pd
from prefect import flow, get_run_logger, task

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"
# Les étapes qualité / sécurité ne ciblent que ces trois fichiers
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
LINE_LENGTH = "100"

# Exemple de client (cellule 36 du notebook)
SAMPLE_CLIENT = {
    "CreditScore": 850,
    "Gender": 0,
    "Age": 43,
    "Tenure": 2,
    "Balance": 125510.82,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 79084.10,
}


def run_command(cmd):
    """Exécute une commande système et lève une erreur si elle échoue."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)  # nosec B603
    if result.stdout:
        logger.info(result.stdout)
    if result.stderr:
        logger.info(result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"Échec ({result.returncode}) : {' '.join(cmd)}")


# ----------------------------------------------------------------------
# TASKS : étape 06 (optionnelle), récupération du projet depuis Git
# ----------------------------------------------------------------------
@task(name="Récupérer le projet Git")
def fetch_project(repo_url, target_dir="."):
    """Clone le dépôt s'il est absent, sinon fait un git pull."""
    if os.path.isdir(os.path.join(target_dir, ".git")):
        run_command(["git", "-C", target_dir, "pull"])
    else:
        run_command(["git", "clone", repo_url, target_dir])


# ----------------------------------------------------------------------
# TASKS : suivi du code (étapes 1 et 4)
# ----------------------------------------------------------------------
@task(name="Installer les dépendances")
def install_dependencies():
    run_command([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code")
def format_code():
    run_command([sys.executable, "-m", "black", "--line-length", LINE_LENGTH, *CODE_FILES])


@task(name="Qualité du code")
def check_quality():
    run_command([sys.executable, "-m", "flake8", "--max-line-length", LINE_LENGTH, *CODE_FILES])


@task(name="Sécurité du code")
def check_security():
    # -ll : ne remonte que les problèmes de sévérité moyenne ou haute
    run_command([sys.executable, "-m", "bandit", "-q", "-ll", *CODE_FILES])


@task(name="Tests unitaires")
def run_unit_tests():
    run_command([sys.executable, "-m", "pytest", "-q", "test_model_pipeline.py"])


# ----------------------------------------------------------------------
# TASKS : données et modèle
# ----------------------------------------------------------------------
@task(name="Préparation des données")
def prepare_data_task(data_path=DATA_PATH):
    return prepare_data(data_path)


@task(name="Entraînement du modèle")
def train_model_task(x_train, y_train):
    return train_model(x_train, y_train)


@task(name="Sauvegarder le modèle")
def save_model_task(model, path=MODEL_PATH):
    save_model(model, path)


@task(name="Charger le modèle")
def load_model_task(path=MODEL_PATH):
    return load_model(path)


@task(name="Évaluer le modèle")
def evaluate_model_task(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)


@task(name="Prédiction")
def predict_task(model):
    client = pd.DataFrame([SAMPLE_CLIENT])[list(model.feature_names_in_)]
    prediction = int(model.predict(client)[0])
    label = "Le client va partir (Exited=1)" if prediction else "Le client reste (Exited=0)"
    get_run_logger().info("Prédiction : %s", label)
    return prediction


# ----------------------------------------------------------------------
# FLOWS
# ----------------------------------------------------------------------
@flow(name="install", log_prints=True)
def install_flow():
    install_dependencies()


@flow(name="code", log_prints=True)
def code_flow():
    """Dépendances, formatage, qualité, sécurité, tests unitaires."""
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_unit_tests()


@flow(name="train", log_prints=True)
def train_flow():
    """Préparation des données et entraînement du modèle."""
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)


@flow(name="evaluate", log_prints=True)
def evaluate_flow():
    """Chargement du modèle et évaluation."""
    _, x_test, _, y_test = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(model, x_test, y_test)


@flow(name="predict", log_prints=True)
def predict_flow():
    """Chargement du modèle et prédiction sur un client exemple."""
    model = load_model_task()
    predict_task(model)


@flow(name="all", log_prints=True)
def all_flow():
    """Suivi du code, puis préparation, entraînement, sauvegarde et évaluation."""
    repo_url = os.getenv("REPO_URL")
    if repo_url:
        fetch_project(repo_url)
    code_flow()
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)
    evaluate_model_task(model, x_test, y_test)


FLOWS = {
    "install": install_flow,
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
    "all": all_flow,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline Prefect - Churn")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all", help="Flow à lancer")
    return parser.parse_args()


if __name__ == "__main__":
    FLOWS[parse_args().flow]()
