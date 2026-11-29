"""
select_hyperparameters.py — Model-selection protocol for SCRL (Algorithm 2).

The beam width, minimum coverage, rule-count cap and maximum rule length are
chosen by maximising macro-F1 on an 80/20 validation split of the official
training set. The official test split is never consulted during selection;
it is evaluated exactly once by run_experiment.py after the configuration
has been frozen.

Outputs ../results/scrl_selection.json with the selected configuration.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from data_utils import load_data, Dataset
from rule_learner import SequentialCoveringLearner
from run_experiment import metrics

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

CANDIDATES = [
    dict(beam_width=3, min_coverage=20, max_rules=60,  max_conditions=5),
    dict(beam_width=3, min_coverage=25, max_rules=80,  max_conditions=4),
    dict(beam_width=5, min_coverage=25, max_rules=120, max_conditions=4),
    dict(beam_width=3, min_coverage=35, max_rules=80,  max_conditions=4),
    dict(beam_width=3, min_coverage=30, max_rules=100, max_conditions=5),
]


def main() -> None:
    random.seed(42)
    train, _ = load_data(missing="drop")

    idx = list(range(len(train)))
    random.shuffle(idx)
    cut = int(0.8 * len(idx))
    tr_sub = Dataset([train.X[i] for i in idx[:cut]],
                     [train.y[i] for i in idx[:cut]], "train-split")
    va_sub = Dataset([train.X[i] for i in idx[cut:]],
                     [train.y[i] for i in idx[cut:]], "val-split")

    best = None
    rows = []
    for cfg in CANDIDATES:
        model = SequentialCoveringLearner(**cfg)
        model.fit(tr_sub)
        r = metrics(va_sub.y, model.predict(va_sub.X))
        n, mc = model.complexity
        rows.append({"config": cfg, "val_macro_f1": r["macro_f1"],
                     "val_accuracy": r["accuracy"], "rules": n})
        print(f"{cfg}: val_macroF1={r['macro_f1']:.3f} "
              f"val_acc={r['accuracy']:.3f} rules={n}")
        if best is None or r["macro_f1"] > best[1]["val_macro_f1"]:
            best = (cfg, {"val_macro_f1": r["macro_f1"],
                          "val_accuracy": r["accuracy"], "rules": n})

    out = {"selection_metric": "macro-F1 on 20% validation split of train",
           "seed": 42, "candidates": rows, "selected": best[0],
           "selected_val_scores": best[1]}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "scrl_selection.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSELECTED: {best[0]}  (val macro-F1 {best[1]['val_macro_f1']:.3f})")


if __name__ == "__main__":
    main()
