"""Tests unitaires de model_pipeline.py."""

import numpy as np
import pandas as pd
import pytest

from model_pipeline import evaluate_model, load_model, prepare_data, save_model, train_model


@pytest.fixture
def sample_csv(tmp_path):
    """Crée un petit CSV factice au format Churn_Modelling."""
    rng = np.random.default_rng(0)
    n = 100
    df = pd.DataFrame(
        {
            "RowNumber": range(1, n + 1),
            "CustomerId": range(1000, 1000 + n),
            "Surname": ["Test"] * n,
            "CreditScore": rng.integers(350, 850, n),
            "Geography": rng.choice(["France", "Spain", "Germany"], n),
            "Gender": rng.choice(["Male", "Female"], n),
            "Age": rng.integers(18, 80, n),
            "Tenure": rng.integers(0, 10, n),
            "Balance": rng.uniform(0, 200000, n),
            "NumOfProducts": rng.integers(1, 4, n),
            "HasCrCard": rng.integers(0, 2, n),
            "IsActiveMember": rng.integers(0, 2, n),
            "EstimatedSalary": rng.uniform(10000, 200000, n),
            "Exited": rng.integers(0, 2, n),
        }
    )
    path = tmp_path / "churn.csv"
    df.to_csv(path, index=False)
    return str(path)


def test_prepare_data_shapes(sample_csv):
    x_train, x_test, y_train, y_test = prepare_data(sample_csv)
    assert x_train.shape == (80, 9)
    assert x_test.shape == (20, 9)
    assert len(y_train) == 80 and len(y_test) == 20
    assert "Geography" not in x_train.columns


def test_prepare_data_missing_file():
    with pytest.raises(FileNotFoundError):
        prepare_data("fichier_inexistant.csv")


def test_train_and_evaluate(sample_csv):
    x_train, x_test, y_train, y_test = prepare_data(sample_csv)
    model = train_model(x_train, y_train, n_estimators=10)
    accuracy = evaluate_model(model, x_test, y_test)
    assert 0.0 <= accuracy <= 1.0


def test_save_and_load_model(sample_csv, tmp_path):
    x_train, _, y_train, _ = prepare_data(sample_csv)
    model = train_model(x_train, y_train, n_estimators=10)
    path = str(tmp_path / "model.joblib")
    save_model(model, path)
    loaded = load_model(path)
    assert (loaded.predict(x_train) == model.predict(x_train)).all()
