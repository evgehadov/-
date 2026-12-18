
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def build_pipeline(
    model_type="logistic_regression",
    vectorizer_type="counts",
    ngram_range=(1, 1),
    min_df=1,
    C=1.0,
):

    if model_type == "dummy":
        return Pipeline([
            ("classifier", DummyClassifier(strategy="most_frequent"))
        ])

    if vectorizer_type == "counts":
        vectorizer = CountVectorizer(
            ngram_range=ngram_range,
            min_df=min_df,
        )
    elif vectorizer_type == "tfidf":
        vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            min_df=min_df,
        )
    else:
        raise ValueError(
            "vectorizer_type должен быть 'counts' или 'tfidf'"
        )

    if model_type == "logistic_regression":
        classifier = LogisticRegression(
            alpha=1.0 / C,
            max_iter=1000,
        )

    elif model_type == "linear_svm":
        classifier = LinearSVC(
            C=C,
            max_iter=10000,
        )
    else:
        raise ValueError(
            "model_type должен быть 'dummy', "
            "'logistic_regression' или 'linear_svm'"
        )

    return Pipeline([
        ("vectorizer", vectorizer),
        ("classifier", classifier),
    ])


def run_cv_experiment(
    texts,
    targets,
    model_type="logistic_regression",
    vectorizer_type="counts",
    ngram_range=(1, 1),
    min_df=1,
    cv=None,
    C=1.0,
):

    if cv is None:
        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=42,
        )

    pipeline = build_pipeline(
        model_type=model_type,
        vectorizer_type=vectorizer_type,
        ngram_range=ngram_range,
        min_df=min_df,
        C=C,
    )

    scores = cross_validate(
        pipeline,
        texts,
        targets,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "f1_macro": "f1_macro",
        },
        return_train_score=False,
    )

    return {
        "model": model_type,
        "vectorizer": vectorizer_type,
        "ngram_range": ngram_range,
        "min_df": min_df,
        "C": C,
        "accuracy_folds": scores["test_accuracy"],
        "accuracy_mean": scores["test_accuracy"].mean(),
        "accuracy_std": scores["test_accuracy"].std(),
        "macro_f1_folds": scores["test_f1_macro"],
        "macro_f1_mean": scores["test_f1_macro"].mean(),
        "macro_f1_std": scores["test_f1_macro"].std(),
        "fit_time_mean": scores["fit_time"].mean(),
        "score_time_mean": scores["score_time"].mean(),
    }


def get_oof_predictions(
    texts,
    targets,
    model_type="logistic_regression",
    vectorizer_type="counts",
    ngram_range=(1, 1),
    min_df=1,
    cv=None,
    C=1.0,
):

    if cv is None:
        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=42,
        )

    pipeline = build_pipeline(
        model_type=model_type,
        vectorizer_type=vectorizer_type,
        ngram_range=ngram_range,
        min_df=min_df,
        C=C,
    )

    return cross_val_predict(
        pipeline,
        texts,
        targets,
        cv=cv,
        method="predict",
    )


def get_vocabulary_size(
    texts,
    vectorizer_type="counts",
    ngram_range=(1, 1),
    min_df=1,
):

    if vectorizer_type == "counts":
        vectorizer = CountVectorizer(
            ngram_range=ngram_range,
            min_df=min_df,
        )
    elif vectorizer_type == "tfidf":
        vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            min_df=min_df,
        )
    else:
        raise ValueError(
            "vectorizer_type должен быть 'counts' или 'tfidf'"
        )

    vectorizer.fit(texts)

    return len(vectorizer.vocabulary_)
