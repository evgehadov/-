
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt


RESULTS_FILE = Path("results/experiment_summary.csv")
PLOTS_DIR = Path("results/plots")


def load_results():
    if not RESULTS_FILE.exists():
        raise FileNotFoundError(
            f"Не найден файл с результатами: {RESULTS_FILE}"
        )

    with RESULTS_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("Файл experiment_summary.csv пуст.")

    return rows


def get_experiment(rows, letter):
    selected = []

    for row in rows:
        experiment = row["experiment"].strip().lower()
        match = re.search(r"\b([abcd])\b", experiment)

        if match and match.group(1) == letter.lower():
            selected.append(row)

    return selected


def save_figure(filename):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    path = PLOTS_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"Сохранён график: {path}")


def plot_experiment_a(rows):
    data = get_experiment(rows, "a")

    models = ["logistic_regression", "linear_svm"]
    ngrams = ["(1, 1)", "(1, 2)"]

    values = {}

    for model in models:
        values[model] = []

        for ngram in ngrams:
            matching = [
                row for row in data
                if row["model"] == model
                and row["ngram_range"].replace(" ", "")
                == ngram.replace(" ", "")
            ]

            if not matching:
                raise ValueError(
                    f"Нет результата A: {model}, {ngram}"
                )

            values[model].append(
                float(matching[0]["macro_f1"])
            )

    positions = [0, 1]
    width = 0.35

    plt.figure(figsize=(9, 5))

    plt.bar(
        [p - width / 2 for p in positions],
        values["logistic_regression"],
        width,
        label="Logistic Regression",
    )

    plt.bar(
        [p + width / 2 for p in positions],
        values["linear_svm"],
        width,
        label="Linear SVM",
    )

    plt.xticks(positions, ["Unigrams", "Unigrams + bigrams"])
    plt.ylabel("Macro-F1")
    plt.title("Experiment A: Unigrams vs Bigrams")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    save_figure("experiment_a_ngrams.png")


def plot_experiment_b_vocabulary(rows):
    data = get_experiment(rows, "b")

    data = sorted(
        data,
        key=lambda row: int(row["min_df"]),
    )

    min_df = [int(row["min_df"]) for row in data]
    vocabulary = [
        int(row["vocabulary_size"]) for row in data
    ]

    plt.figure(figsize=(8, 5))

    plt.plot(
        min_df,
        vocabulary,
        marker="o",
    )

    plt.xlabel("min_df")
    plt.ylabel("Vocabulary size")
    plt.title("Experiment B: Vocabulary size")
    plt.xticks(min_df)
    plt.grid(alpha=0.3)

    save_figure("experiment_b_vocabulary.png")


def plot_experiment_b_quality(rows):
    data = get_experiment(rows, "b")

    plt.figure(figsize=(9, 5))

    for model, label in [
        ("logistic_regression", "Logistic Regression"),
        ("linear_svm", "Linear SVM"),
    ]:
        model_data = sorted(
            [row for row in data if row["model"] == model],
            key=lambda row: int(row["min_df"]),
        )

        plt.plot(
            [int(row["min_df"]) for row in model_data],
            [float(row["macro_f1"]) for row in model_data],
            marker="o",
            label=label,
        )

    plt.xlabel("min_df")
    plt.ylabel("Macro-F1")
    plt.title("Experiment B: Classification quality")
    plt.xticks([1, 2, 5, 10])
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(alpha=0.3)

    save_figure("experiment_b_quality.png")


def plot_experiment_b_training_time(rows):
    data = get_experiment(rows, "b")

    plt.figure(figsize=(9, 5))

    for model, label in [
        ("logistic_regression", "Logistic Regression"),
        ("linear_svm", "Linear SVM"),
    ]:
        model_data = sorted(
            [row for row in data if row["model"] == model],
            key=lambda row: int(row["min_df"]),
        )

        plt.plot(
            [int(row["min_df"]) for row in model_data],
            [float(row["fit_time"]) for row in model_data],
            marker="o",
            label=label,
        )

    plt.xlabel("min_df")
    plt.ylabel("Mean training time (seconds)")
    plt.title("Experiment B: Training time")
    plt.xticks([1, 2, 5, 10])
    plt.legend()
    plt.grid(alpha=0.3)

    save_figure("experiment_b_training_time.png")


def plot_experiment_c(rows):
    data = get_experiment(rows, "c")

    models = ["logistic_regression", "linear_svm"]
    vectorizers = ["counts", "tfidf"]

    values = {}

    for model in models:
        values[model] = []

        for vectorizer in vectorizers:
            matching = [
                row for row in data
                if row["model"] == model
                and row["vectorizer"] == vectorizer
            ]

            if not matching:
                raise ValueError(
                    f"Нет результата C: {model}, {vectorizer}"
                )

            values[model].append(
                float(matching[0]["macro_f1"])
            )

    positions = [0, 1]
    width = 0.35

    plt.figure(figsize=(9, 5))

    plt.bar(
        [p - width / 2 for p in positions],
        values["logistic_regression"],
        width,
        label="Logistic Regression",
    )

    plt.bar(
        [p + width / 2 for p in positions],
        values["linear_svm"],
        width,
        label="Linear SVM",
    )

    plt.xticks(positions, ["CountVectorizer", "TF-IDF"])
    plt.ylabel("Macro-F1")
    plt.title("Experiment C: CountVectorizer vs TF-IDF")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    save_figure("experiment_c_vectorizers.png")

def plot_experiment_d_quality(rows):
    data = get_experiment(rows, "d")

    plt.figure(figsize=(9, 5))

    for model, label in [
        ("logistic_regression", "Logistic Regression"),
        ("linear_svm", "Linear SVM"),
    ]:
        model_data = sorted(
            [row for row in data if row["model"] == model],
            key=lambda row: float(row["C"]),
        )

        if not model_data:
            raise ValueError(
                f"Нет результатов D для модели {model}"
            )

        plt.plot(
            [float(row["C"]) for row in model_data],
            [float(row["macro_f1"]) for row in model_data],
            marker="o",
            label=label,
        )

    plt.xscale("log")
    plt.xlabel("C (inverse regularization strength)")
    plt.ylabel("Macro-F1")
    plt.title("Experiment D: Influence of C on classification quality")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(alpha=0.3)

    save_figure("experiment_d_quality.png")


def plot_experiment_d_training_time(rows):
    data = get_experiment(rows, "d")

    plt.figure(figsize=(9, 5))

    for model, label in [
        ("logistic_regression", "Logistic Regression"),
        ("linear_svm", "Linear SVM"),
    ]:
        model_data = sorted(
            [row for row in data if row["model"] == model],
            key=lambda row: float(row["C"]),
        )

        if not model_data:
            raise ValueError(
                f"Нет результатов D для модели {model}"
            )

        plt.plot(
            [float(row["C"]) for row in model_data],
            [float(row["fit_time"]) for row in model_data],
            marker="o",
            label=label,
        )

    plt.xscale("log")
    plt.xlabel("C (inverse regularization strength)")
    plt.ylabel("Mean training time (seconds)")
    plt.title("Experiment D: Influence of C on training time")
    plt.legend()
    plt.grid(alpha=0.3)

    save_figure("experiment_d_training_time.png")

def main():
    rows = load_results()

    print("Количество загруженных результатов:", len(rows))
    print("\nПостроение графиков...")

    plot_experiment_a(rows)
    plot_experiment_b_vocabulary(rows)
    plot_experiment_b_quality(rows)
    plot_experiment_b_training_time(rows)
    plot_experiment_c(rows)
    plot_experiment_d_quality(rows)
    plot_experiment_d_training_time(rows)

    print("\nВсе графики успешно построены.")


if __name__ == "__main__":
    main()
