"""
data_utils.py — Loading and preprocessing for the UCI Adult (Census Income) dataset.

Dataset: Kohavi & Becker (1996), 48,842 instances, 14 attributes + class label.
Task: predict whether an individual earns >50K USD per year.

Missing values are recorded as '?' in three attributes (workclass, occupation,
native-country). Two handling strategies are supported and reported in the paper:
  * 'drop'  — remove incomplete records (cf. adult.names: 30,162 / 15,060)
  * 'impute' — replace with a designated default category ('Missing')

The official train/test split (adult.data / adult.test) is preserved throughout.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

ATTRIBUTE_NAMES = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country",
]

# Attributes treated as continuous (integer-valued) vs categorical.
CONTINUOUS = {"age", "fnlwgt", "education-num", "capital-gain",
              "capital-loss", "hours-per-week"}
CATEGORICAL = {"workclass", "education", "marital-status", "occupation",
               "relationship", "race", "sex", "native-country"}

CLASS_POSITIVE = ">50K"
CLASS_NEGATIVE = "<=50K"


@dataclass
class Dataset:
    """A split of the Adult dataset as parallel attribute lists."""
    X: List[dict]          # list of {attr: value} dicts
    y: List[str]           # class labels, normalised (no trailing '.')
    name: str = ""

    def __len__(self) -> int:
        return len(self.X)


def _normalise_label(raw: str) -> str:
    """adult.test labels carry a trailing '.' (e.g. '>50K.')."""
    return raw.strip().rstrip(".")


def load_split(path: Path, name: str, missing: str = "drop") -> Dataset:
    """Load one Adult split.

    missing : 'drop' removes rows containing '?'; 'impute' replaces '?' with
              a literal 'Missing' category (keeps all instances).
    """
    if missing not in {"drop", "impute"}:
        raise ValueError("missing must be 'drop' or 'impute'")

    X: List[dict] = []
    y: List[str] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("|"):      # header/comment lines
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 15:
                continue
            if missing == "drop" and "?" in parts:
                continue
            record = {}
            for attr, value in zip(ATTRIBUTE_NAMES, parts):
                if value == "?":
                    value = "Missing"
                elif attr in CONTINUOUS:
                    value = int(value)
                record[attr] = value
            X.append(record)
            y.append(_normalise_label(parts[-1]))
    return Dataset(X, y, name=name)


def load_data(missing: str = "drop") -> Tuple[Dataset, Dataset]:
    """Return (train, test) using the official split."""
    train = load_split(DATA_DIR / "adult.data", "train", missing=missing)
    test = load_split(DATA_DIR / "adult.test", "test", missing=missing)
    return train, test


def majority_baseline(y_train: Sequence[str], y_test: Sequence[str]) -> str:
    """The majority-class label of the training set (the 'always guess' rule)."""
    return max(set(y_train), key=list(y_train).count)


if __name__ == "__main__":
    for strategy in ("drop", "impute"):
        tr, te = load_data(missing=strategy)
        pos_tr = sum(1 for c in tr.y if c == CLASS_POSITIVE)
        pos_te = sum(1 for c in te.y if c == CLASS_POSITIVE)
        print(f"[{strategy}] train={len(tr)} (+{pos_tr} = {pos_tr/len(tr):.1%})  "
              f"test={len(te)} (+{pos_te} = {pos_te/len(te):.1%})")
