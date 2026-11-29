"""
run_experiment.py — Runs both rule-based algorithms on the Adult dataset
and reports comparable metrics on the official test split.

Outputs (written to ../results/):
  * results.json        — machine-readable metrics for both algorithms
  * results.md          — human-readable summary tables
  * ers_rules.txt       — the full expert rule list
  * scrl_rules.txt      — the induced rule list with coverage statistics

Metrics (per brief: "appropriate metrics to support your research claims"):
  accuracy, precision / recall / F1 for the >50K class, macro-averaged F1,
  confusion matrix (TN, FP, FN, TP), plus rule-system complexity
  (rule count, mean conditions per rule) as an interpretability proxy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence

from data_utils import load_data, majority_baseline, CLASS_POSITIVE
from expert_rules import ExpertRuleSystem
from rule_learner import SequentialCoveringLearner

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def confusion(y_true: Sequence[str], y_pred: Sequence[str],
              positive: str = CLASS_POSITIVE) -> Dict[str, int]:
    tn = fp = fn = tp = 0
    for t, p in zip(y_true, y_pred):
        if t == positive and p == positive:
            tp += 1
        elif t != positive and p == positive:
            fp += 1
        elif t == positive and p != positive:
            fn += 1
        else:
            tn += 1
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp}


def metrics(y_true: Sequence[str], y_pred: Sequence[str],
            positive: str = CLASS_POSITIVE) -> Dict[str, float]:
    cm = confusion(y_true, y_pred, positive)
    tp, fp, fn, tn = cm["TP"], cm["FP"], cm["FN"], cm["TN"]
    n = len(y_true)
    accuracy = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1_pos = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    # Negative-class F1 (macro component).
    prec_neg = tn / (tn + fn) if (tn + fn) else 0.0
    rec_neg = tn / (tn + fp) if (tn + fp) else 0.0
    f1_neg = (2 * prec_neg * rec_neg / (prec_neg + rec_neg)) \
        if (prec_neg + rec_neg) else 0.0
    return {
        "accuracy": round(accuracy, 4),
        "precision_>50K": round(prec, 4),
        "recall_>50K": round(rec, 4),
        "f1_>50K": round(f1_pos, 4),
        "f1_<=50K": round(f1_neg, 4),
        "macro_f1": round((f1_pos + f1_neg) / 2, 4),
        "confusion": cm,
    }


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train, test = load_data(missing="drop")
    print(f"Train: {len(train)}  Test: {len(test)}")

    results: Dict = {
        "dataset": {
            "train_n": len(train),
            "test_n": len(test),
            "positive_rate_train": round(
                sum(1 for c in train.y if c == CLASS_POSITIVE) / len(train), 4),
            "positive_rate_test": round(
                sum(1 for c in test.y if c == CLASS_POSITIVE) / len(test), 4),
            "missing_value_policy": "listwise deletion (drop)",
        },
        "systems": {},
    }

    # ---- Baseline: majority class ---------------------------------------
    maj = majority_baseline(train.y, test.y)
    pred_base = [maj] * len(test.y)
    results["systems"]["baseline_majority"] = {
        "description": f"Always predict majority class '{maj}'",
        **metrics(test.y, pred_base),
        "rules": 1,
        "mean_conditions": 0.0,
    }

    # ---- Algorithm 1: Expert Rule System --------------------------------
    ers = ExpertRuleSystem()
    pred_ers = ers.predict(test.X)
    n_rules, mean_conds = ers.complexity
    results["systems"]["ERS"] = {
        "description": "Hand-crafted ordered production rules (first-match)",
        **metrics(test.y, pred_ers),
        "rules": n_rules,
        "mean_conditions": round(mean_conds, 2),
    }
    (RESULTS_DIR / "ers_rules.txt").write_text(
        "\n".join(ers.describe()) + "\n", encoding="utf-8")

    # ---- Algorithm 2: Sequential Covering Rule Learner -------------------
    # Hyper-parameters selected on an 80/20 validation split of the *training*
    # data (maximising validation macro-F1); see scrl_selection.json.
    scrl = SequentialCoveringLearner(
        beam_width=5, min_coverage=25, max_rules=120, max_conditions=4)
    scrl.fit(train)
    pred_scrl = scrl.predict(test.X)
    n_rules2, mean_conds2 = scrl.complexity
    results["systems"]["SCRL"] = {
        "description": "CN2-style sequential covering (separate-and-conquer)",
        **metrics(test.y, pred_scrl),
        "rules": n_rules2,
        "mean_conditions": round(mean_conds2, 2),
    }
    (RESULTS_DIR / "scrl_rules.txt").write_text(
        "\n".join(scrl.describe()) + "\n", encoding="utf-8")

    # ---- Agreement between the two rule systems -------------------------
    agree = sum(1 for a, b in zip(pred_ers, pred_scrl) if a == b) / len(pred_ers)
    results["ers_scrl_agreement"] = round(agree, 4)

    # ---- Persist ---------------------------------------------------------
    with open(RESULTS_DIR / "results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    lines = ["# Experiment results — Adult Dataset (official test split)", ""]
    lines.append("| System | Acc | Prec (>50K) | Rec (>50K) | F1 (>50K) | Macro F1 | Rules | Mean conds |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for key, r in results["systems"].items():
        lines.append(
            f"| {key} | {r['accuracy']:.3f} | {r['precision_>50K']:.3f} "
            f"| {r['recall_>50K']:.3f} | {r['f1_>50K']:.3f} "
            f"| {r['macro_f1']:.3f} | {r['rules']} | {r['mean_conditions']} |")
    lines.append("")
    for key, r in results["systems"].items():
        cm = r["confusion"]
        lines.append(f"**{key}** confusion: TN={cm['TN']}, FP={cm['FP']}, "
                     f"FN={cm['FN']}, TP={cm['TP']}")
    lines.append("")
    lines.append(f"ERS/SCRL prediction agreement: "
                 f"{results['ers_scrl_agreement']:.1%}")
    (RESULTS_DIR / "results.md").write_text("\n".join(lines) + "\n",
                                            encoding="utf-8")

    # ---- Console report --------------------------------------------------
    print("\n=== TEST SPLIT RESULTS ===")
    for key, r in results["systems"].items():
        cm = r["confusion"]
        print(f"\n{key}:")
        print(f"  accuracy={r['accuracy']:.3f}  "
              f"precision={r['precision_>50K']:.3f}  "
              f"recall={r['recall_>50K']:.3f}  "
              f"f1={r['f1_>50K']:.3f}  macro_f1={r['macro_f1']:.3f}")
        print(f"  confusion TN={cm['TN']} FP={cm['FP']} "
              f"FN={cm['FN']} TP={cm['TP']}")
        print(f"  rules={r['rules']}  mean_conditions={r['mean_conditions']}")
    print(f"\nERS/SCRL agreement: {results['ers_scrl_agreement']:.1%}")
    print(f"Written: {RESULTS_DIR / 'results.json'}")
    print(f"Written: {RESULTS_DIR / 'results.md'}")


if __name__ == "__main__":
    main()
