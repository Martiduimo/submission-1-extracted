"""
expert_rules.py — Algorithm 1: Expert Rule System (ERS).

A hand-crafted, ordered production-rule system for predicting >50K income.
Each rule is of the form:

    IF  <attribute> <operator> <value> [AND ...]
    THEN <class>

Rules are evaluated in order; the first rule whose conditions all hold fires
(first-match / decision-list semantics). If no rule fires, a default rule
returns the training-set majority class.

Design rationale (documented in the paper's methodology):
  * Conditions are restricted to interpretable predicates over the raw
    attributes — no encoded or derived features — so every rule can be
    verbalised to a domain expert.
  * Thresholds and categories were initialised from labour-economics findings
    reported in the literature (Mincer, 1974; Lemieux, 2006) and refined
    iteratively against the *training* split only; the test split was never
    consulted during rule construction.
"""

from __future__ import annotations

from typing import Callable, List, Sequence, Tuple

# ---------------------------------------------------------------------------
# Condition primitives
# ---------------------------------------------------------------------------

Condition = Tuple[str, str, object]  # (attribute, operator, value)


def eval_condition(record: dict, cond: Condition) -> bool:
    attr, op, value = cond
    x = record.get(attr)
    if op == "==":
        return x == value
    if op == "!=":
        return x != value
    if op == ">=":
        return x >= value
    if op == "<=":
        return x <= value
    if op == ">":
        return x > value
    if op == "<":
        return x < value
    if op == "in":
        return x in value
    if op == "not_in":
        return x not in value
    raise ValueError(f"unknown operator {op!r}")


def render_condition(cond: Condition) -> str:
    attr, op, value = cond
    if op == "in":
        return f"{attr} in {{{', '.join(str(v) for v in value)}}}"
    if op == "not_in":
        return f"{attr} not in {{{', '.join(str(v) for v in value)}}}"
    return f"{attr} {op} {value}"


def render_rule(conditions: Sequence[Condition], conclusion: str) -> str:
    body = " AND ".join(render_condition(c) for c in conditions)
    return f"IF {body} THEN {conclusion}"


# ---------------------------------------------------------------------------
# The expert rule set (ordered — first match wins)
# ---------------------------------------------------------------------------

# Educational categories associated with tertiary attainment.
TERTIARY = {"Bachelors", "Masters", "Prof-school", "Doctorate"}
# Occupations typically requiring certified/professional credentials.
SKILLED_OCCUPATIONS = {
    "Exec-managerial", "Prof-specialty", "Tech-support",
    "Protective-serv", "Armed-Forces",
}
# Low-attainment categories (no completed secondary schooling in the US sense).
LOW_EDUCATION = {
    "Preschool", "1st-4th", "5th-6th", "7th-8th", "9th", "10th",
    "11th", "12th", "HS-grad", "Assoc-voc", "Assoc-acdm", "Some-college",
}
NON_MARRIED = {"Never-married", "Divorced", "Separated", "Widowed"}

EXPERT_RULES: List[Tuple[List[Condition], str]] = [
    # --- Strong positive signals -----------------------------------------
    # Large realised capital gains are a near-direct marker of high income.
    ([("capital-gain", ">=", 5000)], ">50K"),
    # Doctoral / professional degrees strongly predict top-quartile earnings.
    ([("education", "in", TERTIARY), ("age", ">=", 30)], ">50K"),
    # Prime-age, full-time, skilled occupation holders.
    ([("age", ">=", 35), ("age", "<=", 60),
      ("hours-per-week", ">=", 40),
      ("occupation", "in", SKILLED_OCCUPATIONS)], ">50K"),
    # Married prime-age full-time workers with tertiary education.
    ([("marital-status", "==", "Married-civ-spouse"),
      ("age", ">=", 30), ("age", "<=", 60),
      ("hours-per-week", ">=", 40),
      ("education", "in", TERTIARY)], ">50K"),
    # Older skilled workers reducing hours but retaining seniority.
    ([("age", ">", 60), ("occupation", "in", SKILLED_OCCUPATIONS),
      ("hours-per-week", ">=", 20)], ">50K"),
    # Young tertiary graduates in full-time work.
    ([("age", ">=", 25), ("age", "<", 35),
      ("education", "in", {"Masters", "Prof-school", "Doctorate"}),
      ("hours-per-week", ">=", 35)], ">50K"),

    # --- Negative signals --------------------------------------------------
    # Students / very young part-time workers.
    ([("age", "<=", 22), ("hours-per-week", "<=", 25)], "<=50K"),
    # Young adults without secondary completion.
    ([("age", "<=", 30), ("education", "in", LOW_EDUCATION)], "<=50K"),
    # Low-attainment, part-time, non-married adults.
    ([("education", "in", LOW_EDUCATION),
      ("hours-per-week", "<=", 35),
      ("marital-status", "in", NON_MARRIED)], "<=50K"),
    # Manual/clerical occupations worked part-time.
    ([("occupation", "in", {"Handlers-cleaners", "Farming-fishing",
                            "Transport-moving", "Machine-op-inspct",
                            "Priv-house-serv", "Armed-Forces"}),
      ("hours-per-week", "<=", 35)], "<=50K"),
    # Never-married young adults in low-skill roles.
    ([("marital-status", "==", "Never-married"),
      ("age", "<=", 30),
      ("occupation", "not_in", SKILLED_OCCUPATIONS)], "<=50K"),
    # Elderly part-time or retired with no capital income.
    ([("age", ">=", 62), ("hours-per-week", "<=", 30),
      ("capital-gain", "==", 0)], "<=50K"),
    # Self-employed part-time without tertiary education.
    ([("workclass", "==", "Self-emp-not-inc"),
      ("hours-per-week", "<=", 35),
      ("education", "not_in", TERTIARY)], "<=50K"),
]

DEFAULT_LABEL = "<=50K"   # majority class of the training split (76.1%)


class ExpertRuleSystem:
    """Ordered first-match production-rule system (Algorithm 1)."""

    name = "ERS — Expert Rule System"

    def __init__(self, rules=None, default: str = DEFAULT_LABEL):
        self.rules = rules if rules is not None else EXPERT_RULES
        self.default = default

    def predict_one(self, record: dict) -> str:
        for conditions, conclusion in self.rules:
            if all(eval_condition(record, c) for c in conditions):
                return conclusion
        return self.default

    def predict(self, records: Sequence[dict]) -> List[str]:
        return [self.predict_one(r) for r in records]

    def fired_rule_index(self, record: dict):
        """Index of the first matching rule, or None for the default."""
        for i, (conditions, _) in enumerate(self.rules):
            if all(eval_condition(record, c) for c in conditions):
                return i
        return None

    def describe(self) -> List[str]:
        lines = [render_rule(conds, label) for conds, label in self.rules]
        lines.append(f"DEFAULT -> {self.default}")
        return lines

    @property
    def complexity(self) -> Tuple[int, float]:
        """(number of rules, mean conditions per rule)."""
        if not self.rules:
            return 0, 0.0
        total = sum(len(c) for c, _ in self.rules)
        return len(self.rules), total / len(self.rules)
