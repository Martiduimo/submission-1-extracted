"""
rule_learner.py — Algorithm 2: Sequential Covering Rule Learner (SCRL).

A CN2-style separate-and-conquer learner (Michie, Spiegelhalter & Taylor,
1994; Cohen, 1995) that *induces* an ordered rule list from training data.

Algorithm
---------
1. Discretise continuous attributes into quantile bins (Q1–Q4) so that every
   condition is a discrete, human-readable proposition.
2. Repeatedly search for the single best rule with a beam search:
     - start from an empty condition list,
     - greedily extend it with the (attribute, value) condition that
       maximises the Laplace-estimated accuracy on the *positive* class,
       subject to a minimum coverage constraint (statistical significance),
     - keep the top-k candidates per expansion (beam width).
   Stop extending when no addition improves the heuristic.
3. Append the rule, then *remove every training example it covers*
   (the "covering" step) and repeat until the positive class is exhausted
   or no useful rule can be found.
4. Classify by first-match over the induced list; uncovered examples fall
   through to the training-set majority class (the default rule).

The Laplace heuristic (Cohen, 1995) penalises rules supported by very few
examples, trading raw training accuracy for generalisation.
"""

from __future__ import annotations

from math import log2
from typing import Dict, List, Optional, Sequence, Tuple

from data_utils import CONTINUOUS, CATEGORICAL, CLASS_POSITIVE, CLASS_NEGATIVE

Condition = Tuple[str, str, object]  # (attribute, operator, value)


# ---------------------------------------------------------------------------
# Discretisation
# ---------------------------------------------------------------------------

def fit_bins(train_records: Sequence[dict], n_bins: int = 4) -> Dict[str, List[int]]:
    """Quantile cut-points for each continuous attribute (training data only)."""
    bins: Dict[str, List[int]] = {}
    for attr in CONTINUOUS:
        values = sorted(r[attr] for r in train_records)
        cuts = []
        for i in range(1, n_bins):
            idx = int(len(values) * i / n_bins)
            cut = values[idx]
            if not cuts or cut > cuts[-1]:
                cuts.append(cut)
        bins[attr] = cuts
    return bins


def discretise(record: dict, bins: Dict[str, List[int]]) -> dict:
    """Map continuous values to ordinal bin labels 'b0'.. 'bk'."""
    out = dict(record)
    for attr, cuts in bins.items():
        v = record[attr]
        b = 0
        for cut in cuts:
            if v > cut:
                b += 1
        out[attr] = f"b{b}"
    return out


def bin_label(attr: str, bin_idx: int, bins: Dict[str, List[int]]) -> str:
    """Human-readable range for bin `bin_idx` of `attr`."""
    cuts = bins[attr]
    lo = "-inf" if bin_idx == 0 else cuts[bin_idx - 1]
    hi = "+inf" if bin_idx >= len(cuts) else cuts[bin_idx]
    return f"{attr} in ({lo}, {hi}]"


# ---------------------------------------------------------------------------
# Rule search
# ---------------------------------------------------------------------------

def laplace_accuracy(pos: int, total: int) -> float:
    """(p + 1) / (n + 2) — the Laplace estimate of rule precision."""
    if total == 0:
        return 0.0
    return (pos + 1) / (total + 2)


def candidate_conditions(discretised: Sequence[dict]) -> List[Condition]:
    """All single (attribute, value) propositions over the training data."""
    conds: List[Condition] = []
    for attr in CATEGORICAL:
        values = sorted({r[attr] for r in discretised})
        for v in values:
            conds.append((attr, "==", v))
    # Discretised continuous attributes are already categorical bin labels.
    for attr in CONTINUOUS:
        values = sorted({r[attr] for r in discretised})
        for v in values:
            conds.append((attr, "==", v))
    return conds


def rule_covers(conditions: Sequence[Condition], record: dict) -> bool:
    return all(record.get(a) == v for a, _, v in conditions)


def covers(conditions: Sequence[Condition], records: Sequence[dict]) -> List[int]:
    return [i for i, r in enumerate(records) if rule_covers(conditions, r)]


def grow_rule(
    X: Sequence[dict],
    y: Sequence[str],
    beam_width: int = 3,
    min_coverage: int = 20,
    max_conditions: int = 5,
) -> Optional[Tuple[List[Condition], float, int, int]]:
    """Beam search for the best single rule predicting the positive class.

    Returns (conditions, laplace_score, covered_positive, covered_total)
    or None if no rule meets the coverage floor.
    """
    pos_total = sum(1 for label in y if label == CLASS_POSITIVE)
    if pos_total == 0:
        return None

    # Beam entries: (score, conditions, covered_index_list)
    initial_cov = list(range(len(X)))
    beam: List[Tuple[float, List[Condition], List[int]]] = [
        (laplace_accuracy(pos_total, len(X)), [], initial_cov)
    ]
    best = beam[0]
    all_conds = candidate_conditions(X)

    for _ in range(max_conditions):
        expanded = []
        for score, conds, cov in beam:
            used = {(a, v) for a, _, v in conds}
            for cond in all_conds:
                if (cond[0], cond[2]) in used:
                    continue
                new_conds = conds + [cond]
                # Only score within the currently covered region (CN2-style).
                new_cov = [i for i in cov if X[i].get(cond[0]) == cond[2]]
                if len(new_cov) < min_coverage:
                    continue
                pos_cov = sum(1 for i in new_cov if y[i] == CLASS_POSITIVE)
                s = laplace_accuracy(pos_cov, len(new_cov))
                expanded.append((s, new_conds, new_cov))
        if not expanded:
            break
        expanded.sort(key=lambda t: (-t[0], len(t[1])))
        # Deduplicate identical condition sets.
        seen = set()
        beam = []
        for s, conds, cov in expanded:
            key = frozenset((a, v) for a, _, v in conds)
            if key in seen:
                continue
            seen.add(key)
            beam.append((s, conds, cov))
            if len(beam) >= beam_width:
                break
        if beam and beam[0][0] > best[0] + 1e-12:
            best = beam[0]
        # Stop when extensions only shrink coverage without gaining score.
        if beam and beam[0][0] <= best[0] and len(beam[0][1]) > len(best[1]):
            break

    score, conds, cov = best
    if not conds or len(cov) < min_coverage:
        return None
    pos_cov = sum(1 for i in cov if y[i] == CLASS_POSITIVE)
    return conds, score, pos_cov, len(cov)


class SequentialCoveringLearner:
    """Separate-and-conquer rule learner (Algorithm 2)."""

    name = "SCRL — Sequential Covering Rule Learner"

    def __init__(
        self,
        beam_width: int = 3,
        min_coverage: int = 20,
        max_rules: int = 60,
        max_conditions: int = 5,
        n_bins: int = 4,
    ):
        self.beam_width = beam_width
        self.min_coverage = min_coverage
        self.max_rules = max_rules
        self.max_conditions = max_conditions
        self.n_bins = n_bins
        self.bins: Dict[str, List[int]] = {}
        self.rules: List[Tuple[List[Condition], str]] = []
        self.default: str = CLASS_NEGATIVE
        self.rule_stats: List[Tuple[int, int, float]] = []  # (pos, total, score)

    # -- training ---------------------------------------------------------
    def fit(self, train) -> "SequentialCoveringLearner":
        self.bins = fit_bins(train.X, self.n_bins)
        Xd = [discretise(r, self.bins) for r in train.X]
        y = list(train.y)
        self.default = max(set(y), key=y.count)

        self.rules, self.rule_stats = [], []
        for _ in range(self.max_rules):
            result = grow_rule(
                Xd, y,
                beam_width=self.beam_width,
                min_coverage=self.min_coverage,
                max_conditions=self.max_conditions,
            )
            if result is None:
                break
            conds, score, pos_cov, total_cov = result
            # Remove every covered example (positives *and* negatives).
            keep = [i for i in range(len(Xd)) if not rule_covers(conds, Xd[i])]
            Xd = [Xd[i] for i in keep]
            y = [y[i] for i in keep]
            self.rules.append((conds, CLASS_POSITIVE))
            self.rule_stats.append((pos_cov, total_cov, score))
            if not any(label == CLASS_POSITIVE for label in y):
                break
        return self

    # -- inference --------------------------------------------------------
    def predict_one(self, record: dict) -> str:
        rec = discretise(record, self.bins)
        for conds, label in self.rules:
            if rule_covers(conds, rec):
                return label
        return self.default

    def predict(self, records: Sequence[dict]) -> List[str]:
        return [self.predict_one(r) for r in records]

    def describe(self) -> List[str]:
        lines = []
        for i, (conds, label) in enumerate(self.rules, 1):
            body = " AND ".join(
                bin_label(a, int(v[1]), self.bins) if a in CONTINUOUS
                else f"{a} == {v}"
                for a, _, v in conds
            )
            pos, total, score = self.rule_stats[i - 1]
            lines.append(
                f"R{i}: IF {body} THEN {label}   "
                f"[cov={total}, pos={pos}, Laplace={score:.3f}]"
            )
        lines.append(f"DEFAULT -> {self.default}")
        return lines

    @property
    def complexity(self) -> Tuple[int, float]:
        if not self.rules:
            return 0, 0.0
        total = sum(len(c) for c, _ in self.rules)
        return len(self.rules), total / len(self.rules)
