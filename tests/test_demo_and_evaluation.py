"""Unit tests for demo data generation and ML utility evaluation."""

import pandas as pd
import pytest

from src.synthetic_data.evaluate_models import (
    evaluate_generic_ml_task,
    evaluate_ml_utility,
    recommend_ml_targets,
)
from src.synthetic_data.generate_demo_data import generate_demo_data
from src.synthetic_data.schema import REQUIRED_COLUMNS
from src.synthetic_data.validation import validate_student_data


def test_generate_demo_data_valid_and_reproducible():
    df1 = generate_demo_data(number_of_students=30, random_seed=7)
    df2 = generate_demo_data(number_of_students=30, random_seed=7)

    assert len(df1) == 30
    assert set(df1.columns) == set(REQUIRED_COLUMNS)
    assert validate_student_data(df1) == []
    pd.testing.assert_frame_equal(df1, df2)


def test_generate_demo_data_rejects_non_positive_count():
    with pytest.raises(ValueError):
        generate_demo_data(number_of_students=0)


def test_evaluate_ml_utility_returns_expected_metrics():
    train_df = generate_demo_data(number_of_students=60, random_seed=1)
    test_df = generate_demo_data(number_of_students=20, random_seed=2)

    metrics = evaluate_ml_utility(train_df, test_df)

    expected_keys = {
        "status_accuracy",
        "status_precision",
        "status_recall",
        "status_macro_f1",
        "final_score_mae",
        "final_score_rmse",
        "final_score_r2",
    }
    assert expected_keys.issubset(metrics.keys())
    assert 0.0 <= metrics["status_accuracy"] <= 1.0
    assert 0.0 <= metrics["status_macro_f1"] <= 1.0
    assert metrics["final_score_rmse"] >= 0.0


def _make_students_performance_df(n=40):
    rows = []
    for i in range(n):
        prep = "completed" if i % 2 == 0 else "none"
        math = 60 + (i % 30) + (10 if prep == "completed" else 0)
        rows.append(
            {
                "student_id": f"IN7{i:05d}",
                "gender": "female" if i % 3 == 0 else "male",
                "lunch": "standard" if i % 4 != 0 else "free/reduced",
                "test preparation course": prep,
                "math score": float(math) if i % 10 != 0 else None,
                "reading score": float(math + 3),
                "writing score": float(math + 2),
            }
        )
    return pd.DataFrame(rows)


def test_generic_ml_regression_classification_missing_values_and_errors():
    df = _make_students_performance_df(40)
    recs = recommend_ml_targets(df, identifier_columns=["student_id"])
    rec_cols = {r["column"]: r["task_type"] for r in recs}
    assert rec_cols["reading score"] == "regression"
    assert rec_cols["test preparation course"] == "classification"
    assert "student_id" not in rec_cols

    train_df = df.iloc[:30].copy()
    test_df = df.iloc[30:].copy()

    reg = evaluate_generic_ml_task(
        train_df, test_df, target_column="reading score", task_type="regression", identifier_columns=["student_id"]
    )
    assert {"mae", "rmse", "r2"}.issubset(reg.keys())

    clf = evaluate_generic_ml_task(
        train_df,
        test_df,
        target_column="test preparation course",
        task_type="classification",
        identifier_columns=["student_id"],
    )
    assert {"accuracy", "precision", "recall", "macro_f1", "roc_auc"}.issubset(clf.keys())

    with pytest.raises(ValueError, match="missing from training data"):
        evaluate_generic_ml_task(train_df, test_df, target_column="nonexistent", task_type="regression")

    with pytest.raises(ValueError, match="Regression requires a numeric target"):
        evaluate_generic_ml_task(train_df, test_df, target_column="gender", task_type="regression")
