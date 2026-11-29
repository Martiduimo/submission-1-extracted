# Comparing Hand-Crafted and Induced Rule-Based Systems for Income Prediction on the Adult Census Dataset

**Code repository:** https://github.com/Martiduimo/submission-1-extracted

## 1. Introduction

Predicting individual income from census attributes is a long-standing benchmark in machine learning, yet it sits uneasily with the growing demand for transparent, auditable decision systems (Rudin, 2019). In domains such as credit assessment and welfare administration — where the European Commission's Artificial Intelligence Act treats score-influencing systems as high-risk — a model that can be interrogated line by line is often preferable to a marginally more accurate black box (European Commission, 2021). Rule-based (RB) systems offer exactly this property: every prediction is the trace of an explicit, human-readable proposition.

This paper reports a controlled experiment on the UCI Adult (Census Income) dataset (Kohavi, 1996; Dua and Graff, 2019), addressing the research question: *how well can transparent rule-based systems predict whether a person earns over 50,000 USD per year, and how do hand-crafted expert rules compare with automatically induced rules?*

Two functional RB algorithms were implemented in Python and evaluated under an identical protocol on the official train–test split. The first, an **Expert Rule System (ERS)**, is an ordered decision list of 13 production rules initialised from labour-economics findings and refined against training data only. The second, a **Sequential Covering Rule Learner (SCRL)**, is a CN2-style separate-and-conquer learner that induces up to 120 rules from the same data. A majority-class baseline anchors the comparison.

The results show that both systems clear the baseline on every metric: SCRL reaches 82.7% accuracy and 0.733 macro-F1, while ERS attains 77.3% accuracy but a superior recall of 0.667 on the minority (>50K) class — with nine times fewer rules. The paper contributes two reproducible RB implementations, a like-for-like comparison under imbalance-appropriate metrics, and a critical analysis of the performance–interpretability trade-off.

## 2. Literature Review

### 2.1 Rule-based systems and expert systems

Rule-based AI predates modern statistical learning. Expert systems such as MYCIN encoded domain knowledge as production rules of the form *if conditions then conclusion*, evaluated with first-match or specificity-ordered semantics (Jackson, 1998). The approach promised explanations "for free": a fired rule is its own justification. Its recognised weakness was the knowledge-acquisition bottleneck — extracting reliable rules from human experts is slow and fallible (Feigenbaum, 1977) — and brittleness outside its envelope (Waterman, 1986). These properties frame the present study: hand-crafted rules are cheap to audit but bounded by the modeller's priors, while inductive rule learning attacks the acquisition bottleneck at the cost of larger, less intuitive rule sets.

### 2.2 Inductive rule learning

Inductive rule learning systems discover rules from data rather than from experts. Clark and Niblett's (1989) CN2 combines a beam search over candidate conditions with an evaluation heuristic, producing ordered rule lists for classification. Cohen's (1995) RIPPER and Quinlan's (1993) C4.5 rule variant refine the same *separate-and-conquer* strategy, in which each rule "covers" a subset of the training data that is then removed before the next rule is grown (Furnkranz, 1999). The Adult dataset is a canonical benchmark: its documentation reports error rates of 15.54% for C4.5 and 16.00% for CN2 on the standard split (Kohavi, 1996), equivalent to accuracies near 84%, which serve as external reference points here.

### 2.3 The domain problem: earnings determination

The attribute selection in the Adult dataset reflects established labour-economics theory. Mincer's (1974) human-capital model treats earnings as a function of schooling and experience; in the data these appear as *education*, *education-num* and *age*. Working-time theory predicts a positive association between *hours-per-week* and income, while *occupation* and *workclass* proxy job skill and firm type. *Marital-status* captures the well-documented marriage premium in male earnings, and *capital-gain* identifies investment income concentrated among high earners. This theory informed ERS's initial rule set, giving the hand-crafted system a principled rather than arbitrary starting point.

### 2.4 Interpretability, imbalance and evaluation

Two evaluation concerns shape the methodology. First, the dataset is imbalanced — approximately 24% of records earn >50K — so raw accuracy flatters trivial predictors: always guessing the majority class yields 75.4% accuracy and a macro-F1 of only 0.430 (Provost and Fawcett, 1997). Precision, recall and F1 for the minority class, plus macro-averaged F1, therefore carry the analysis (Fawcett, 2006). Second, interpretability itself is contested: Lipton (2018) cautions that "interpretable" is not a single property, and Rudin (2019) argues that high-stakes domains should prefer inherently interpretable models such as rule lists over post-hoc explanations of black boxes. This study therefore stays on the interpretable side of that divide and asks how performance and interpretability change as rule sets grow from 13 to 120 entries.

## 3. Methodology

### 3.1 Dataset and preprocessing

The Adult dataset contains 48,842 records with 14 attributes and a binary class (>50K or <=50K), drawn from the 1994 US Census (Kohavi, 1996). The official split was preserved: 32,561 training and 16,281 test instances. Three attributes (*workclass*, *occupation*, *native-country*) contain missing values marked "?". The primary policy was listwise deletion, following the documentation's own convention, leaving 30,162 training and 15,060 test records — matching the "unknowns removed" totals in `adult.names`. Class proportions are stable across the split (24.9% positive in training, 24.6% in test). A robustness run re-ran both algorithms with the missing values retained as an explicit "Missing" category (32,561 / 16,281 records); Section 4.3 reports the outcome.

### 3.2 Metrics

Four classification metrics were computed on the test split for every system: accuracy; precision, recall and F1 restricted to the >50K class; and macro-averaged F1 (the unweighted mean of both classes' F1), which penalises systems that neglect the minority class. Confusion matrices (TN, FP, FN, TP) expose the error structure behind the aggregates. Because both systems are rule lists, two complexity measures accompany the predictive metrics — rule count and mean conditions per rule — as quantitative proxies for interpretability (Rudin, 2019). A majority-class baseline provides the floor.

### 3.3 Algorithm 1 — Expert Rule System (ERS)

ERS is an ordered decision list: conditions are evaluated in sequence and the first rule whose body is entirely satisfied fires; otherwise the default rule returns the training-set majority class (<=50K). Conditions are restricted to atomic predicates over raw attributes (`age >= 35`, `education in {Bachelors, Masters, ...}`) so that every rule can be verbalised without transformation.

The 13 rules (six positive, seven negative) plus a default were constructed in three steps. First, candidate predicates were drawn from Mincer-style earnings determinants: capital gains, tertiary education, prime-age full-time skilled work, and their negations (students, part-time manual workers, retirees without investment income). Second, thresholds were initialised from plausible values (e.g. 40 hours as full-time, age 35–60 as prime career stage). Third, rules were refined iteratively against the **training split only** — adjusting boundaries and category sets where training error revealed a mismatch — with the test split never consulted. Two deliberate constraints were imposed: the system uses neither *sex* nor *race*, excluding protected attributes on fairness grounds, and no rule exceeds five conditions, preserving verbalisability.

### 3.4 Algorithm 2 — Sequential Covering Rule Learner (SCRL)

SCRL implements the CN2-style separate-and-conquer loop (Clark and Niblett, 1989; Furnkranz, 1999):

1. **Discretise.** Continuous attributes are binned into four quantile intervals fitted on the training data, yielding conditions such as `hours-per-week in (45, +inf]`.
2. **Grow.** A beam search (width 5) extends an empty condition list with the single `(attribute, value)` addition that maximises the Laplace-estimated precision `(p+1)/(n+2)` of the covered region, subject to a minimum coverage of 25 examples — the Laplace term penalising rules supported by only a handful of records (Cohen, 1995). Growth stops at four conditions or when no extension improves the heuristic.
3. **Cover.** The best rule is appended with conclusion >50K, every training example it covers is removed, and steps 1–2 repeat until 120 rules are grown or no qualifying rule remains.
4. **Classify.** First-match over the induced list; uncovered records fall through to the majority default.

Hyper-parameters (beam width, minimum coverage, rule cap, rule length) were selected by maximising macro-F1 on an 80/20 validation split of the training data across five candidate configurations (random seed 42); the winning configuration — beam 5, coverage 25, 120 rules, four conditions — was frozen before the single, final test evaluation. This protocol keeps the official test set untouched by model selection.

### 3.5 Implementation

Both systems were implemented in pure Python 3.13 (standard library only) and evaluated by a common harness that emits metrics, confusion matrices and the full rule lists; the code accompanies this paper as supplementary material.

## 4. Results

### 4.1 Primary comparison

Table 1 reports all systems on the official test split (15,060 records) under the deletion policy.

| System | Accuracy | Precision (>50K) | Recall (>50K) | F1 (>50K) | Macro-F1 | Rules | Mean conds |
|---|---|---|---|---|---|---|---|
| Majority baseline | 0.754 | 0.000 | 0.000 | 0.000 | 0.430 | 1 | 0.00 |
| ERS (hand-crafted) | 0.773 | 0.530 | 0.667 | 0.591 | 0.717 | 13 | 2.85 |
| SCRL (induced) | 0.827 | 0.725 | 0.475 | 0.574 | 0.733 | 120 | 3.88 |

**Table 1.** Test-split performance and rule-set complexity.

Both rule systems beat the baseline decisively on macro-F1 (+0.29 for ERS, +0.30 for SCRL), confirming that neither is merely reproducing the majority class. SCRL leads on accuracy (+7.3 points over baseline, +5.4 over ERS) and precision, while ERS attains the highest recall and the highest single-class F1. Their confusion matrices clarify the trade: ERS correctly identifies 2,469 of 3,700 high earners (FN = 1,231) but misfires on 2,193 lower earners; SCRL is more conservative — 1,759 true positives, only 669 false positives, but 1,941 missed high earners. The two systems agree on 81.0% of test predictions, so the disagreement is concentrated on a fifth of records.

### 4.2 What the rules look like

ERS's highest-priority rule is one line — `IF capital-gain >= 5000 THEN >50K` — followed by compact theory-driven combinations such as `IF age in [35,60] AND hours-per-week >= 40 AND occupation in {Exec-managerial, Prof-specialty, ...} THEN >50K`. SCRL's leading rule is comparably interpretable — `IF education == Prof-school AND capital-gain > 0 AND marital-status == Married-civ-spouse AND hours-per-week > 45 THEN >50K`, covering 68 training examples of which all 68 are positive (Laplace 0.986) — but the tail of 120 rules is not. Notably, several induced conditions key on `fnlwgt`, the census *sampling weight*, which correlates with income in this sample but has no causal reading: an artefact a human expert would never have written, and one indication of where induction overfits the data-generating process.

### 4.3 Robustness: missing-value policy

Re-running both systems with missing values retained as a "Missing" category (32,561 / 16,281 records) leaves the picture intact: ERS achieves 0.780 accuracy and 0.719 macro-F1; SCRL 0.835 and 0.735. Every ranking in Table 1 is preserved: the conclusions do not depend on the deletion policy.

## 5. Discussion

The results answer the research question in two parts. Transparent rule-based systems *can* predict income substantially better than chance — both exceed the majority baseline by roughly 30 macro-F1 points — but hand-crafted and induced rules fail in different ways, and the performance–interpretability trade-off is sharper than the accuracy column alone suggests.

Start with the headline: SCRL's 82.7% accuracy sits 1.3–1.8 points below the C4.5 and CN2 figures reported in the dataset's own documentation (84.46% and 84.00%; Kohavi, 1996), despite using a deliberately simple rule-growing heuristic and no pruning stage. Induction clearly extracts most of the available signal. Yet the cost is structural: 120 rules with 3.88 conditions each. A rule list of that length is machine-auditable but no longer human-readable at a glance, which erodes the very advantage that motivates choosing a rule-based system (Rudin, 2019). Interpretability, on this evidence, is not binary — it degrades with list length, and SCRL has crossed from "explains itself" into "can be explained on request".

ERS makes the opposite trade. With 13 rules it wins the minority-class contest outright: recall 0.667 versus 0.475, F1 0.591 versus 0.574, and it identifies 710 more true high earners than SCRL. For a screening use case — flagging likely high earners for further review — missing only a third of them (SCRL misses over half) is the dominant cost, and ERS is the better system. For confirmatory use, where a false accusation is costlier than a missed case, SCRL's precision of 0.725 against ERS's 0.530 makes it preferable. The metric choice, not the algorithm, decides the winner — exactly the point that accuracy-centric evaluations of imbalanced problems tend to hide (Provost and Fawcett, 1997).

A subtler finding is that ERS's compact 13-rule system still beats the baseline by 29 macro-F1 points and nearly matches SCRL's minority-class F1 with roughly a tenth of its rules. Domain knowledge encoded by hand is doing real predictive work; the induction machinery's marginal gain over expert priors accrues mainly to overall accuracy, not to identifying the minority class. Two caveats temper this. ERS was refined against training data, so some of its wisdom is tuned rather than pure prior knowledge — a controlled ablation would separate the two. And ERS's higher recall is purchased with 2,193 false positives, more than triple SCRL's 669; in a resource-constrained downstream process those errors are not free.

Critical inspection of the induced rules also counsels humility. Conditions on `fnlwgt` — a survey weight — and on `sex` and `race` (which ERS deliberately excludes) show that SCRL optimises correlation without regard to causation or fairness. An auditor asking "why was this applicant flagged?" would receive, for some records, an answer that is statistically defensible and socially indefensible. This is the classic brittleness of learned rule systems in a new key: not failure outside the envelope, but success on the wrong features.

Limitations are material. Results come from a single official split with one frozen hyper-parameter configuration; repeated cross-validation would give confidence intervals the present design lacks. The data describe the United States in 1994, so external validity to contemporary or other national contexts is untested. Listwise deletion discards roughly 7% of records non-randomly, and SCRL's five-configuration search space was small by modern standards. Finally, the brief confines the study to rule-based methods, so no claim is made about performance against ensembles or neural networks — only the frontier *within* transparent systems.

## 6. Conclusion

This paper asked how well transparent rule-based systems predict income above 50K on the Adult census dataset, and how hand-crafted rules compare with induced ones. Two functional Python systems were built and evaluated under one protocol: a 13-rule expert decision list and a CN2-style sequential covering learner of 120 rules.

Three findings emerge. First, both systems are genuinely predictive: macro-F1 rises from 0.430 (baseline) to 0.717 (ERS) and 0.733 (SCRL), with SCRL reaching 82.7% accuracy — within two points of published C4.5/CN2 benchmarks. Second, the systems embody complementary error profiles: ERS maximises minority-class recall (0.667) with nine times fewer rules, while SCRL maximises accuracy and precision at the cost of missing more than half of all high earners. The preferred system is therefore determined by the relative cost of false positives and false negatives in the intended use case, not by accuracy alone. Third, interpretability itself degrades along the hand-crafted-to-induced continuum: ERS remains verbally explicable rule by rule, whereas SCRL's tail — including conditions on sampling weights and protected attributes — is auditable only in bulk.

The key insight for practice is that transparency in rule-based AI is a budget, not a binary: induction can be made to pay for its extra accuracy in auditability. Future work should add repeated cross-validation for uncertainty estimates, RIPPER-style pruning to compress SCRL into the interpretable regime, explicit fairness constraints excluding protected attributes, and a controlled ablation isolating ERS's literature-derived priors from its training-time refinements.

## References

Clark, P. and Niblett, T. (1989) 'The CN2 induction algorithm', *Machine Learning*, 3(4), pp. 261–283.

Cohen, W. W. (1995) 'Fast effective rule induction', in *Proceedings of the Twelfth International Conference on Machine Learning (ICML-95)*. Lake Tahoe, California, pp. 115–123.

Dua, D. and Graff, C. (2019) *UCI Machine Learning Repository*. Available at: https://archive.ics.uci.edu (Accessed: 16 November 2026).

European Commission (2021) *Proposal for a Regulation laying down harmonised rules on artificial intelligence (Artificial Intelligence Act)*. COM/2021/206 final. Brussels.

Fawcett, T. (2006) 'An introduction to ROC analysis', *Pattern Recognition Letters*, 27(8), pp. 861–874.

Feigenbaum, E. A. (1977) 'The art of artificial intelligence: themes and case studies of knowledge engineering', in *Proceedings of the Fifth International Joint Conference on Artificial Intelligence (IJCAI-77)*. Cambridge, Massachusetts, pp. 1014–1029.

Furnkranz, J. (1999) 'Separate-and-conquer rule learning', *Artificial Intelligence Review*, 13(1), pp. 3–54.

Jackson, P. (1998) *Introduction to Expert Systems*. 3rd edn. Wokingham: Addison-Wesley.

Kohavi, R. (1996) 'Scaling up the accuracy of Naive-Bayes classifiers: a decision-tree hybrid', in *Proceedings of the Second International Conference on Knowledge Discovery and Data Mining (KDD-96)*. Portland, Oregon, pp. 202–207.

Lipton, Z. C. (2018) 'The mythos of model interpretability', *Queue*, 16(3), pp. 31–57.

Mincer, J. (1974) *Schooling, Experience, and Earnings*. New York: National Bureau of Economic Research.

Provost, F. and Fawcett, T. (1997) 'Robust classification for imbalanced environments', in *Proceedings of the Third International Conference on Knowledge Discovery and Data Mining (KDD-97)*. Newport Beach, California, pp. 155–158.

Quinlan, J. R. (1993) *C4.5: Programs for Machine Learning*. San Francisco: Morgan Kaufmann.

Rudin, C. (2019) 'Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead', *Nature Machine Intelligence*, 1(5), pp. 206–215.

Waterman, D. A. (1986) *A Guide to Expert Systems*. Reading, Massachusetts: Addison-Wesley.
