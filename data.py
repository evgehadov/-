
from sklearn.datasets import fetch_20newsgroups


CATEGORIES = [
    "comp.graphics",
    "comp.windows.x",
    "rec.autos",
    "rec.motorcycles",
]

REMOVE = ("headers", "footers", "quotes")


def load_data():
    train = fetch_20newsgroups(
        subset="train",
        categories=CATEGORIES,
        remove=REMOVE,
    )

    test = fetch_20newsgroups(
        subset="test",
        categories=CATEGORIES,
        remove=REMOVE,
    )

    return train, test


def print_dataset_info(train, test):
    print("Категории:", train.target_names)
    print("Количество объектов train:", len(train.data))
    print("Количество объектов test:", len(test.data))

    print("\nРаспределение классов:")

    for i, category in enumerate(train.target_names):
        train_count = sum(train.target == i)
        test_count = sum(test.target == i)

        print(
            f"{category}: "
            f"train={train_count}, test={test_count}"
        )
