
import csv
import json
from pathlib import Path
from time import perf_counter

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


RESULTS_DIR = Path("results")


def evaluate_model(model, texts, targets, target_names):

    start_time = perf_counter()
    predictions = model.predict(texts)
    prediction_time = perf_counter() - start_time

    report = classification_report(
        targets,
        predictions,
        labels=list(range(len(target_names))),
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    per_class_metrics = {}

    for category in target_names:
        per_class_metrics[category] = {
            "precision": report[category]["precision"],
            "recall": report[category]["recall"],
            "f1-score": report[category]["f1-score"],
            "support": report[category]["support"],
        }

    metrics = {
        "accuracy": accuracy_score(targets, predictions),
        "macro_f1": f1_score(
            targets,
            predictions,
            average="macro",
            zero_division=0,
        ),
        "macro_precision": precision_score(
            targets,
            predictions,
            average="macro",
            zero_division=0,
        ),
        "macro_recall": recall_score(
            targets,
            predictions,
            average="macro",
            zero_division=0,
        ),
        "prediction_time": prediction_time,
        "per_class_metrics": per_class_metrics,
    }

    return metrics, predictions


def save_metrics(metrics, model_name, config=None, filepath=None):

    if filepath is None:
        filepath = RESULTS_DIR / "metrics.csv"

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "model": model_name,
        "config": json.dumps(config or {}, ensure_ascii=False),
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "prediction_time": metrics["prediction_time"],
        "per_class_metrics": json.dumps(
            metrics["per_class_metrics"],
            ensure_ascii=False,
        ),
    }

    fieldnames = list(row.keys())
    file_exists = filepath.exists() and filepath.stat().st_size > 0

    with filepath.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def save_cv_results(results, filepath=None):

    if filepath is None:
        filepath = RESULTS_DIR / "cv_results.csv"

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "model": results["model"],
        "vectorizer": results["vectorizer"],
        "ngram_range": json.dumps(results["ngram_range"]),
        "min_df": results["min_df"],
        "C": results.get("C", 1.0),
        "accuracy_folds": json.dumps(
            results["accuracy_folds"].tolist()
        ),
        "accuracy_mean": results["accuracy_mean"],
        "accuracy_std": results["accuracy_std"],
        "macro_f1_folds": json.dumps(
            results["macro_f1_folds"].tolist()
        ),
        "macro_f1_mean": results["macro_f1_mean"],
        "macro_f1_std": results["macro_f1_std"],
        "fit_time_mean": results["fit_time_mean"],
        "score_time_mean": results["score_time_mean"],
    }

    fieldnames = list(row.keys())
    file_exists = filepath.exists() and filepath.stat().st_size > 0

    with filepath.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def save_predictions(
    texts,
    targets,
    predictions,
    target_names,
    filepath=None,
):

    if filepath is None:
        filepath = RESULTS_DIR / "predictions.csv"

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with filepath.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "text",
            "true_label",
            "predicted_label",
            "correct",
        ])

        for text, true_target, prediction in zip(
            texts,
            targets,
            predictions,
        ):
            writer.writerow([
                text,
                target_names[true_target],
                target_names[prediction],
                bool(true_target == prediction),
            ])


def save_confusion_matrix(
    targets,
    predictions,
    target_names,
    model_name,
    filepath=None,
):
    if filepath is None:
        safe_model_name = model_name.replace(" ", "_").lower()

        filepath = (
            RESULTS_DIR
            / "confusion_matrices"
            / f"{safe_model_name}.csv"
        )

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    matrix = confusion_matrix(
        targets,
        predictions,
        labels=list(range(len(target_names))),
    )

    with filepath.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow(["true / predicted"] + list(target_names))

        for category, row in zip(target_names, matrix):
            writer.writerow([category] + row.tolist())

    return matrix


def analyze_errors(texts, targets, predictions, target_names):
    errors = []

    for text, true_target, prediction in zip(
        texts,
        targets,
        predictions,
    ):
        if true_target != prediction:
            errors.append({
                "text": text,
                "true_label": target_names[true_target],
                "predicted_label": target_names[prediction],
            })

    return errors
