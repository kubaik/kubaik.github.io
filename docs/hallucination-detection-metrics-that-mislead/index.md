# Hallucination detection: metrics that mislead

## The symptom: a high score that predicts nothing

A common failure pattern in retrieval-augmented generation (RAG) pipelines: a hallucination detector scores well offline, is deployed, and then misses the exact errors users report. The detector never flags a confident claim that a refund policy allows 90-day returns when the retrieved document says 30.

The score was real. It was measuring the wrong thing. If the evaluation set was balanced—half the examples hallucinations, half not—while production traffic contains few hallucinations, a detector can learn to predict "not hallucination" for anything fluent and still score high. The number reflects class balance, not usefulness.

Hallucination detection metrics diverge from production behavior for structural reasons, not because the model is secretly broken. Understanding what each metric measures, where detection approaches fail, and how to build an evaluation that mirrors deployment is the difference between a detector that looks good and one that works.

## Why detection metrics diverge from production reality

Most detector evaluations start with a labeled dataset built by human annotators or synthetic generation. Three structural issues drive the gap between offline scores and production behavior.

**Class imbalance.** In many applications hallucinations are rare. If 2% of responses contain a hallucination, a detector that always predicts "no hallucination" achieves 98% accuracy while being useless. Precision, recall and F1 are more informative, but they too mislead if the evaluation set's prevalence differs from production. A model's precision depends directly on the prevalence of the positive class in the data it is scored on.

**Annotation ambiguity.** What counts as a hallucination? A response saying "the Eiffel Tower is in Paris" when the retrieved document says "the Eiffel Tower is located in Paris" is paraphrasing, not hallucinating. A strict string-matching annotator might label it unsupported. Borderline cases—partially supported statements, reasonable inferences, outdated-but-once-true facts—produce disagreement, and that noise propagates into training and evaluation. Without an explicit definition and a measured inter-annotator agreement, the evaluation measures annotator interpretation, not detection quality.

**Distribution shift.** Detectors trained on one domain often fail on another. Hallucination in legal contracts tends to involve misstated dates or clause numbers; in encyclopedic QA it tends to involve invented entities. An evaluation on the wrong domain gives false confidence, and a detector can learn surface cues (hedged language, response length) that correlate with labels in one domain and not another.

A typical failure mode: a team validates a detector on a public benchmark, deploys it on customer support transcripts, and finds it flagging the wrong things. The benchmark rewarded surface patterns that do not transfer.

## The likely causes, in order of probability

When production performance falls short of evaluation, causes usually stack in this order:

1. **The evaluation set does not match production distribution**—different class balance, domain or query types. This is the most common cause.
2. **The metric hides failure**—accuracy or ROC-AUC on imbalanced data masks poor recall at the operating threshold.
3. **Annotation guidelines are underspecified**—annotators label inconsistently, so the detector learns noise.
4. **The detector overfits superficial features**—it latches onto artifacts such as response length or specific phrases that correlate with labels in the training set but not in production.
5. **The threshold is miscalibrated**—the probability output is fine, but the chosen cutoff does not match the cost trade-off in production.

## Confirming each cause

### Cause 1: Distribution mismatch

**Symptom:** Offline F1 is high, but production precision and recall (measured via spot checks or user feedback) are much lower, and the detector flags different error types than expected.

**Confirmation:** Compare the evaluation set's distribution to production logs on class prevalence, query length and type, and response length. Compute the detector's positive rate (fraction flagged) on both sets. If it flags half the evaluation set and a small fraction of production traffic, the threshold is likely miscalibrated for production prevalence.

### Cause 2: Misleading metric

**Symptom:** The headline metric is accuracy, ROC-AUC or another aggregate that does not reflect the operational goal.

**Confirmation:** Recompute precision, recall, F1 and the full confusion matrix at the chosen threshold. Compute average precision (the area under the precision-recall curve) instead of ROC-AUC; the precision-recall curve is more sensitive to class imbalance because precision is prevalence-dependent. If recall is low while accuracy is above 0.9, the metric is hiding the problem.

### Cause 3: Annotation noise

**Symptom:** The detector's errors look random; human review finds many flagged examples are not hallucinations, and missed hallucinations are borderline. Inter-annotator agreement is low.

**Confirmation:** Have two annotators label a sample of 100 examples independently and compute Cohen's kappa or percentage agreement. Low agreement means labels are too noisy for reliable evaluation. Inspect the guidelines for ambiguous categories such as "partially supported."

### Cause 4: Overfitting to superficial features

**Symptom:** Strong evaluation performance but failure on adversarial or out-of-distribution examples; the detector seems triggered by phrases like "according to" rather than factual consistency.

**Confirmation:** Run an ablation—truncate responses, shuffle sentences, strip formatting—and see whether detection performance drops. Test a small set of hand-crafted examples where the hallucination is subtle but the surface form is normal. If those are missed, the detector is overfit. A useful split: evaluate separately on numeric errors (wrong date, wrong amount) and entity swaps. A robust detector handles both; one that catches only one type is overfit.

### Cause 5: Threshold miscalibration

**Symptom:** Raw scores are informative (hallucinations score lower), but the chosen threshold yields too many false positives or false negatives in production.

**Confirmation:** Plot score distributions for positive and negative classes on a production sample and check where the threshold sits. Heavy overlap means no single threshold works well; a cost-sensitive threshold or a different detector is needed.

## Fixes for each cause

### Fix 1: Align evaluation with production

Rebuild the evaluation set by sampling from production logs. Where labels are unavailable, combine weak supervision (user feedback, downstream task success) with targeted human annotation. Match class prevalence to production. If hallucinations are rare, use stratified sampling to include enough positives for stable estimates, then reweight metrics to reflect true prevalence.

A practical approach: collect a few hundred recent production responses, label them or use a reliable proxy, and treat that as the new gold standard. Refresh it periodically as traffic shifts.

### Fix 2: Choose metrics that reflect costs

Define the operational cost of a false positive (flagging a correct answer) and a false negative (missing a hallucination), then select the threshold that minimizes expected cost. Report precision, recall and F1 at that threshold, not aggregate accuracy. For imbalanced settings, average precision is more informative than ROC-AUC.

If the detector outputs a probability, calibrate it on a held-out set—isotonic regression and Platt scaling are standard approaches—so scores are interpretable as probabilities and thresholds can be set from risk tolerance.

### Fix 3: Improve annotation quality

Write explicit guidelines with borderline examples. Use multiple annotators, measure agreement, and add adjudication for disagreements. If agreement stays low, the task may be too subjective; reframe the target from "hallucination" to "unsupported by retrieved evidence," which is checkable against a source. Ensure annotators see the same context the model had—labelling without the retrieved documents produces inconsistent judgments.

### Fix 4: Reduce overfitting with diverse data

Augment training data with paraphrases, adversarial examples and domain shifts. Use cross-validation across domains and evaluate on a held-out set that differs in style or topic. For LLM-as-judge detectors, test with several prompt formulations; a judge whose verdict flips with phrasing is measuring the prompt, not the response.

### Fix 5: Calibrate thresholds per deployment

Instead of one global threshold, derive it from expected prevalence and cost. If a false negative costs ten times a false positive, lower the threshold to favour recall. Compute the optimal cutoff from the precision-recall curve given the cost ratio and prevalence. In production, monitor the flag rate; a large deviation from expected prevalence signals drift or a broken detector.

## A worked example: cost-sensitive threshold selection

*Illustrative example.* A detector outputs a score between 0 and 1. On a validation set of 1,000 examples with 50 hallucinations (5% prevalence), at threshold 0.5 the confusion matrix is:

| | Predicted positive | Predicted negative |
|---|---|---|
| Actual positive | 30 (TP) | 20 (FN) |
| Actual negative | 50 (FP) | 900 (TN) |

Precision = 30 / (30 + 50) = 0.375. Recall = 30 / (30 + 20) = 0.6. Accuracy = (30 + 900) / 1,000 = 0.93.

Assume a false negative costs 100 units (customer churn, compliance exposure) and a false positive costs 10 units (manual review). Expected cost at threshold 0.5 = 20 × 100 + 50 × 10 = 2,500 units.

Lower the threshold to 0.3 and suppose the counts become 45 TP, 5 FN, 150 FP, 800 TN. Expected cost = 5 × 100 + 150 × 10 = 2,000 units. The lower threshold is better despite 100 more false positives.

This is why accuracy alone misleads: the higher-accuracy operating point is the more expensive one. The arithmetic depends entirely on the stated cost assumptions; substitute your own and recompute rather than importing these numbers.

## Prevention: an evaluation harness that stays honest

Treat detector evaluation as a continuous process, not a one-time benchmark.

- **Maintain a production-representative test set.** Sample regularly from live traffic, label a subset, and track metrics over time against a fixed holdout for comparability.
- **Report multiple metrics.** Always include precision, recall, F1 and average precision, plus the confusion matrix at the operating threshold.
- **Monitor drift.** Track score distributions and flag rates. A sudden change in flag rate often precedes a drop in precision.
- **Version annotation guidelines.** Measure inter-annotator agreement on a sample each time the guidelines change.
- **Test robustness.** Evaluate on adversarial and out-of-domain samples to catch overfitting.

A lightweight snippet to compute the key metrics from true labels and scores, using scikit-learn:

```python
from sklearn.metrics import precision_recall_fscore_support, average_precision_score
import numpy as np

def evaluate_detector(y_true, y_scores, threshold=0.5):
    y_pred = (np.array(y_scores) >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='binary', zero_division=0
    )
    pr_auc = average_precision_score(y_true, y_scores)
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'pr_auc': pr_auc
    }

# Example usage
# y_true = [0, 1, 0, 1, ...]
# y_scores = [0.1, 0.8, 0.3, 0.9, ...]
# print(evaluate_detector(y_true, y_scores, threshold=0.5))
```

Run this on the production-representative set, not just the original benchmark. The scikit-learn documentation covers the definitions and averaging options for these functions ([scikit-learn: precision, recall and F-measure](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html), [average precision score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)).

## Which detection approach fits which failure mode

Detection methods differ in what they can catch and where they break.

| Approach | How it works | Strengths | Weaknesses |
|----------|--------------|-----------|------------|
| Retrieval-based consistency | Checks whether the response is entailed by retrieved documents, typically with an NLI model | Directly targets factual grounding; interpretable | Fails when retrieval is incomplete; struggles with paraphrase |
| Self-consistency | Samples multiple responses and checks agreement | No external knowledge needed; catches some hallucinations | Expensive; misses consistent hallucinations; sensitive to temperature |
| LLM-as-judge | Prompts a strong model to assess factual accuracy | Flexible; handles nuanced cases | Costly; judge has its own biases; prompt-sensitive |
| Uncertainty-based | Uses token probabilities or entropy | Cheap; no extra model | Poorly calibrated; hallucinations can be confident |
| Trained classifier | Fine-tunes a model on labelled hallucination data | Accurate if data is representative | Needs labels; prone to overfitting and distribution shift |

No single approach dominates. Combining a retrieval-based check with a trained classifier often improves the precision-recall trade-off over either alone—but only if the evaluation is designed to measure that trade-off correctly.

For retrieval-based checks, the underlying task is natural language inference, where the retrieved passage is the premise and the response is the hypothesis; the label "not entailed" is the detection signal. The task definitions and standard evaluation conventions are documented in the MultiNLI corpus description ([MultiNLI](https://cims.nyu.edu/~sbowman/multinli/)) and in the original entailment-architecture paper ([Bowman et al., 2015](https://arxiv.org/abs/1509.06664)). For benchmark-based sanity checks, note that the behaviour of these datasets is documented by their authors—TruthfulQA was designed to measure truthfulness and explicitly targets imitative falsehoods ([Lin et al., 2021](https://arxiv.org/abs/2109.07958))—so treating a benchmark score as a proxy for production performance is a category error, not a validation.

## Frequently Asked Questions

**How many examples are needed to evaluate a detector reliably?**

It depends on prevalence and desired confidence. If 5% of responses are hallucinations, a few hundred positive examples are needed to estimate recall with reasonable confidence. A common rule of thumb is at least 100 positives and 100 negatives. For a proportion near 0.5, a sample of 400 gives a margin of error of roughly ±5 percentage points at 95% confidence; rarer events need more examples or stratified sampling. The exact interval depends on the estimator; the standard reference for binomial proportion intervals is the NIST/SEMATECH e-Handbook ([NIST/SEMATECH e-Handbook of Statistical Methods](https://www.itl.nist.gov/div898/handbook/)).

**Can an LLM label the evaluation set?**

LLM labelling scales cheaply but introduces its own errors. Use it only after validating against a human-labelled subset and measuring agreement. Agreement in the high 80s or 90s may be acceptable for rough monitoring, not for final evaluation. LLM judges may also share biases with the model being evaluated, especially within the same model family.

**What is the difference between hallucination detection and factuality evaluation?**

Hallucination detection usually asks whether a response is unsupported or false relative to a provided source or world knowledge. Factuality evaluation is broader: it asks whether the response is true, which may require external verification. Detection is typically constrained to retrieved evidence and checked with entailment or similarity; factuality may require knowledge bases or search. The metrics overlap, but the tasks differ in what counts as a valid label.

**Why does a detector perform well on the test set but fail in production?**

Most often distribution shift: the test set differs from production in class balance, domain or query style. Other causes are annotation noise, overfitting to superficial features, threshold miscalibration, or leakage between training and test sets. Compare distributions and recompute metrics on a production sample before retraining.

## Audit the evaluation set first

Before tuning another detector, audit the evaluation set. Compute its class prevalence and compare it to a sample of 100 recent production responses. If prevalence differs by more than a few percentage points, the metrics are likely misleading. Rebuild the test set from production samples, relabel a subset against explicit guidelines, and recompute precision, recall and average precision at the operating threshold. That single step reveals more about real detector performance than any new model architecture.
