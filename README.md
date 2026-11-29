# Rule-Based AI Scientific Paper — Adult Dataset

**Assessment:** CPU5006-20P — Rule-Based AI Scientific Research Paper (Nov-CA, Tri 1, 2026–2027)

## Research question

*How well can transparent rule-based systems predict whether a person earns over
50,000 USD per year on the Adult census dataset, and how do hand-crafted expert
rules compare with automatically induced rules?*

## Package contents

| Path | Description |
|---|---|
| `paper/paper.docx` | **The scientific paper** (2,835 words; sections: introduction, literature review, methodology, results, discussion, conclusion, Harvard references; UK English) |
| `paper/draft.md` | Markdown source of the paper |
| `paper/build_docx.py` | Renders `draft.md` → `paper.docx` |
| `code/data_utils.py` | Dataset loader (official split, missing-value policies) |
| `code/expert_rules.py` | **Algorithm 1 — Expert Rule System (ERS):** 13 ordered hand-crafted production rules + default |
| `code/rule_learner.py` | **Algorithm 2 — Sequential Covering Rule Learner (SCRL):** CN2-style beam-search separate-and-conquer inducer |
| `code/run_experiment.py` | Runs both algorithms + majority baseline; writes metrics and rule lists to `results/` |
| `code/select_hyperparameters.py` | Validation-based hyper-parameter selection (80/20 split of train, seed 42) |
| `results/results.json` / `results.md` | Experiment outcomes (metrics, confusion matrices, complexity) |
| `results/ers_rules.txt` / `scrl_rules.txt` | Full rule lists produced by each system |
| `results/scrl_selection.json` | Hyper-parameter selection trace |
| `data/` | Sample/primary data: `adult.data` (train), `adult.test` (test), `adult.names` (documentation) |

## How to run

```bash
cd code
python3 data_utils.py            # dataset sanity check
python3 select_hyperparameters.py  # SCRL model selection (writes scrl_selection.json)
python3 run_experiment.py        # full experiment → ../results/
```

Requires Python 3.13 (standard library only — no third-party packages).

## Headline results (official test split, n = 15,060)

| System | Accuracy | F1 (>50K) | Macro-F1 | Rules |
|---|---|---|---|---|
| Majority baseline | 0.754 | 0.000 | 0.430 | 1 |
| ERS (hand-crafted) | 0.773 | **0.591** | 0.717 | **13** |
| SCRL (induced) | **0.827** | 0.574 | **0.733** | 120 |

Robustness check with an alternative missing-value policy (imputation) preserves
every ranking (ERS 0.780/0.719; SCRL 0.835/0.735).
