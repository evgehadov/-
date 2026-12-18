
import csv
from pathlib import Path

from sklearn.model_selection import StratifiedKFold

from data import load_data, print_dataset_info
from experiments import (
    build_pipeline,
    run_cv_experiment,
    get_oof_predictions,
    get_vocabulary_size,
)
from evaluation import (
    evaluate_model,
    save_cv_results,
    save_metrics,
    save_predictions,
    save_confusion_matrix,
    analyze_errors,
)
from plots import main as build_plots


def save_experiment_summary(rows):

    filepath = Path("results/experiment_summary.csv")

    fieldnames = [
        "experiment",
        "model",
        "vectorizer",
        "ngram_range",
        "min_df",
        "C",
        "vocabulary_size",
        "accuracy",
        "macro_f1",
        "fit_time",
    ]

    with filepath.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nСводная таблица сохранена: {filepath}")


def main():
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    for filename in ["cv_results.csv", "metrics.csv"]:
        filepath = results_dir / filename

        if filepath.exists():
            filepath.unlink()

    train, test = load_data()

    print_dataset_info(train, test)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    summary_rows = []


    print("\nExperiment A — Unigram vs Bigram")

    experiment_a_configs = [
        {
            "model": "logistic_regression",
            "ngram_range": (1, 1),
            "name": "logistic_regression_unigram",
        },
        {
            "model": "logistic_regression",
            "ngram_range": (1, 2),
            "name": "logistic_regression_bigram",
        },
        {
            "model": "linear_svm",
            "ngram_range": (1, 1),
            "name": "linear_svm_unigram",
        },
        {
            "model": "linear_svm",
            "ngram_range": (1, 2),
            "name": "linear_svm_bigram",
        },
    ]

    for config in experiment_a_configs:
        model = config["model"]
        ngram_range = config["ngram_range"]

        result = run_cv_experiment(
            texts=train.data,
            targets=train.target,
            model_type=model,
            vectorizer_type="counts",
            ngram_range=ngram_range,
            min_df=1,
            cv=cv,
        )

        vocabulary_size = get_vocabulary_size(
            train.data,
            vectorizer_type="counts",
            ngram_range=ngram_range,
            min_df=1,
        )

        summary_rows.append({
            "experiment": "A",
            "model": model,
            "vectorizer": "counts",
            "ngram_range": str(ngram_range).replace(" ", ""),
            "min_df": 1,
            "C": 1.0,
            "vocabulary_size": vocabulary_size,
            "accuracy": result["accuracy_mean"],
            "macro_f1": result["macro_f1_mean"],
            "fit_time": result["fit_time_mean"],
        })

        predictions = get_oof_predictions(
            train.data,
            train.target,
            model_type=model,
            vectorizer_type="counts",
            ngram_range=ngram_range,
            min_df=1,
            cv=cv,
        )

        matrix = save_confusion_matrix(
            train.target,
            predictions,
            train.target_names,
            config["name"],
            filepath=(
                f"results/confusion_matrices/"
                f"{config['name']}.csv"
            ),
        )

        print(f"\nКонфигурация: {config['name']}")
        print("Количество предсказаний:", len(predictions))
        print("Accuracy:", result["accuracy_mean"])
        print("Macro-F1:", result["macro_f1_mean"])
        print("Матрица ошибок:")
        print(matrix)


    print("\nExperiment B — Vocabulary reduction")

    min_df_values = [1, 2, 5, 10]

    models = [
        "logistic_regression",
        "linear_svm",
    ]

    for model in models:
        for min_df in min_df_values:
            print(
                f"\nМодель: {model}, min_df: {min_df}"
            )

            result = run_cv_experiment(
                texts=train.data,
                targets=train.target,
                model_type=model,
                vectorizer_type="counts",
                ngram_range=(1, 1),
                min_df=min_df,
                cv=cv,
            )

            vocabulary_size = get_vocabulary_size(
                train.data,
                vectorizer_type="counts",
                ngram_range=(1, 1),
                min_df=min_df,
            )

            summary_rows.append({
                "experiment": "B",
                "model": model,
                "vectorizer": "counts",
                "ngram_range": "(1,1)",
                "min_df": min_df,
                "C": 1.0,
                "vocabulary_size": vocabulary_size,
                "accuracy": result["accuracy_mean"],
                "macro_f1": result["macro_f1_mean"],
                "fit_time": result["fit_time_mean"],
            })

            print("Размер словаря:", vocabulary_size)
            print("Accuracy:", result["accuracy_mean"])
            print("Macro-F1:", result["macro_f1_mean"])
            print("Среднее время обучения:", result["fit_time_mean"])


    print("\nExperiment C — Counts vs TF-IDF")

    configurations = [
        {
            "model_type": "dummy",
            "vectorizer_type": "none",
        },
        {
            "model_type": "logistic_regression",
            "vectorizer_type": "counts",
        },
        {
            "model_type": "logistic_regression",
            "vectorizer_type": "tfidf",
        },
        {
            "model_type": "linear_svm",
            "vectorizer_type": "counts",
        },
        {
            "model_type": "linear_svm",
            "vectorizer_type": "tfidf",
        },
    ]

    cv_results = []

    for config in configurations:
        model = config["model_type"]
        vectorizer = config["vectorizer_type"]

        print(
            f"\nМодель: {model}, "
            f"векторизатор: {vectorizer}"
        )

        result = run_cv_experiment(
            texts=train.data,
            targets=train.target,
            model_type=model,
            vectorizer_type=vectorizer,
            ngram_range=(1, 1),
            min_df=1,
            cv=cv,
        )

        cv_results.append(result)
        save_cv_results(result)

        if model == "dummy":
            experiment_name = "Baseline"
            vocabulary_size = ""
            ngram_range = ""
            min_df = ""
        else:
            experiment_name = "C"
            vocabulary_size = get_vocabulary_size(
                train.data,
                vectorizer_type=vectorizer,
                ngram_range=(1, 1),
                min_df=1,
            )
            ngram_range = "(1,1)"
            min_df = 1

        summary_rows.append({
            "experiment": experiment_name,
            "model": model,
            "vectorizer": vectorizer,
            "ngram_range": ngram_range,
            "min_df": min_df,
            "C": "" if model == "dummy" else result["C"],
            "vocabulary_size": vocabulary_size,
            "accuracy": result["accuracy_mean"],
            "macro_f1": result["macro_f1_mean"],
            "fit_time": result["fit_time_mean"],
        })

        print("Accuracy:", result["accuracy_mean"])
        print("Macro-F1:", result["macro_f1_mean"])
        print("Стандартное отклонение Macro-F1:", result["macro_f1_std"])
        print("Среднее время обучения:", result["fit_time_mean"])

    print("\nExperiment D — Influence of regularization parameter C")

    C_VALUES = [0.01, 0.1, 1, 10, 100]
    models = [
        "logistic_regression",
        "linear_svm",
    ]

    vocabulary_size = get_vocabulary_size(
        train.data,
        vectorizer_type="tfidf",
        ngram_range=(1, 1),
        min_df=1,
    )

    for model in models:
        for c_value in C_VALUES:
            print(f"\nМодель: {model}, C: {c_value}")

            result = run_cv_experiment(
                texts=train.data,
                targets=train.target,
                model_type=model,
                vectorizer_type="tfidf",
                ngram_range=(1, 1),
                min_df=1,
                cv=cv,
                C=c_value,
            )

            cv_results.append(result)
            save_cv_results(result)

            summary_rows.append({
                "experiment": "D",
                "model": model,
                "vectorizer": "tfidf",
                "ngram_range": "(1,1)",
                "min_df": 1,
                "C": c_value,
                "vocabulary_size": vocabulary_size,
                "accuracy": result["accuracy_mean"],
                "macro_f1": result["macro_f1_mean"],
                "fit_time": result["fit_time_mean"],
            })

            print("Accuracy:", result["accuracy_mean"])
            print("Macro-F1:", result["macro_f1_mean"])
            print(
                "Стандартное отклонение Macro-F1:",
                result["macro_f1_std"],
            )
            print("Среднее время обучения:", result["fit_time_mean"])

    model_results = [
        result for result in cv_results
        if result["model"] != "dummy"
    ]

    best_result = max(
        model_results,
        key=lambda result: result["macro_f1_mean"],
    )

    print("\nЛучшая конфигурация по CV:")
    print("Модель:", best_result["model"])
    print("Векторизатор:", best_result["vectorizer"])
    print("C:", best_result["C"])
    print("Macro-F1:", best_result["macro_f1_mean"])

    final_model = build_pipeline(
        model_type=best_result["model"],
        vectorizer_type=best_result["vectorizer"],
        ngram_range=best_result["ngram_range"],
        min_df=best_result["min_df"],
        C=best_result["C"],
    )

    print("\nОбучение выбранной модели на всей train-выборке...")
    final_model.fit(train.data, train.target)

    print("\nИтоговая оценка на test:")

    metrics, predictions = evaluate_model(
        final_model,
        test.data,
        test.target,
        train.target_names,
    )

    print("Accuracy:", metrics["accuracy"])
    print("Macro-F1:", metrics["macro_f1"])
    print("Macro-Precision:", metrics["macro_precision"])
    print("Macro-Recall:", metrics["macro_recall"])
    print("Время предсказания:", metrics["prediction_time"])

    config = {
        "vectorizer": best_result["vectorizer"],
        "ngram_range": best_result["ngram_range"],
        "min_df": best_result["min_df"],
        "C": best_result["C"],
        "selection_metric": "macro_f1",
        "selection_method": "5-fold cross-validation",
    }

    model_name = best_result["model"]

    save_metrics(
        metrics,
        model_name,
        config=config,
    )

    save_predictions(
        test.data,
        test.target,
        predictions,
        train.target_names,
    )

    matrix = save_confusion_matrix(
        test.target,
        predictions,
        train.target_names,
        model_name,
    )

    errors = analyze_errors(
        test.data,
        test.target,
        predictions,
        train.target_names,
    )

    print("\nМатрица ошибок:")
    print(matrix)

    print("\nКоличество ошибок:", len(errors))

    print("\nПримеры ошибок:")

    for error in errors[:5]:
        print("\nИстинный класс:", error["true_label"])
        print("Предсказанный класс:", error["predicted_label"])
        print("Текст:", error["text"][:300])


    save_experiment_summary(summary_rows)

    print("\nПостроение графиков...")
    build_plots()

    print("\nВсе эксперименты и графики успешно завершены.")


if __name__ == "__main__":
    main()
