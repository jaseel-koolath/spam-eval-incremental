# Evaluating Pre-trained Spam Classification Models Under Incremental Input Conditions

**Author:** Teena Gigy Madassery | x25141970  
**Programme:** Data Mining and Machine Learning (MSCDAD_A_JAN26I)  
**Date:** April 2026

---

## 1. Overview

This report presents the findings from a quartile-based incremental evaluation framework applied to seven spam classification models. The central question is: *at what point during email composition can each model produce a reliable spam prediction?* Emails from the Enron-Spam corpus were segmented into four stages — 25%, 50%, 75%, and 100% of the full text — and each model's classification label and confidence score were recorded at every stage.

---

## 2. Dataset and Experimental Setup

| Item | Detail |
|------|--------|
| Primary corpus | Enron-Spam (MWiechmann, Kaggle) |
| Filtered size | 32,698 emails (≥ 20 words) |
| Class distribution | 52.5% spam, 47.5% ham |
| Train / test split | 80% / 20%, stratified |
| Trajectory sample | 200 emails (100 spam + 100 ham, stratified) |
| Second dataset | Not evaluated — `spam_ham_dataset.csv` not found |

Quartile segmentation takes the first *N%* of whitespace-delimited tokens at each stage. Classical models (Naive Bayes, SVM) use a TF-IDF vectoriser (5,000 features, English stop-words removed) fitted on the Enron training split.

---

## 3. Models Evaluated

| ID | Model | Type | Source |
|----|-------|------|--------|
| NB | MultinomialNB + TF-IDF | Probabilistic | Trained on Enron |
| SVM | SVC (RBF, C=1.0) + TF-IDF | Margin-based | Trained on Enron |
| BERT-tiny-sms | bert-tiny-finetuned-sms-spam-detection | Transformer | mrm8488 / HuggingFace |
| BERT-tiny-enron | bert-tiny-finetuned-enron-spam-detection | Transformer | mrm8488 / HuggingFace |
| SetFit | setfit-mpnet-base-v2-finetuned-spam-detection | SetFit | mrm8488 / HuggingFace |
| RoBERTa | roberta-spam | Transformer | mshenoda / HuggingFace |
| DistilBERT | phishing-email-detection-distilbert_v2.4.1 | Transformer (4-label) | cybersectony / HuggingFace |

---

## 4. Results

### 4.1 Accuracy Across Quartile Stages (full test set)

| Model | 25% | 50% | 75% | 100% |
|-------|-----|-----|-----|------|
| Naive Bayes | 0.981 | 0.985 | 0.986 | **0.983** |
| SVM | 0.654 | 0.889 | 1.000 | **1.000** |
| BERT-tiny-sms | 0.539 | 0.441 | 0.396 | 0.402 |
| BERT-tiny-enron | 0.455 | 0.465 | 0.467 | 0.469 |
| SetFit-mpnet-spam | 0.609 | 0.590 | 0.567 | 0.558 |
| roberta-spam | 0.471 | 0.473 | 0.474 | 0.474 |
| distilbert-phishing | 0.457 | 0.466 | 0.470 | 0.471 |

Naive Bayes achieves near-peak accuracy at the very first quartile (25%) and remains stable throughout. SVM starts low at 25% — reflecting its dependence on sufficient TF-IDF feature signal — but converges to near-perfect accuracy by 75%. All five transformer models remain below 61% accuracy across all stages, barely above the majority-class baseline of ~52.5%.

### 4.2 Detailed Metrics at 100% Input (full test set)

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Naive Bayes | 0.983 | 0.969 | 1.000 | 0.984 |
| SVM | **1.000** | **0.999** | **1.000** | **1.000** |
| BERT-tiny-sms | 0.402 | 0.420 | 0.365 | 0.390 |
| BERT-tiny-enron | 0.469 | 0.000 | 0.000 | 0.000 |
| SetFit-mpnet-spam | 0.558 | 0.543 | 1.000 | 0.704 |
| roberta-spam | 0.474 | 0.000 | 0.000 | 0.000 |
| distilbert-phishing | 0.471 | 0.000 | 0.000 | 0.000 |

Three transformer models — BERT-tiny-enron, roberta-spam, and distilbert-phishing — return Precision = Recall = F1 = 0.000. This means they classified **every email as ham** (no spam ever predicted), producing a 100% false-negative rate. Their reported accuracy (~47%) simply reflects the ham class proportion. These models are non-functional on the Enron evaluation corpus under the current label mapping.

SetFit achieves perfect recall (1.000) but only 0.543 precision — it flags nearly everything as spam, generating a very high false positive rate.

### 4.3 False Positive and False Negative Rates Across Quartile Stages

**False Positive Rate** — legitimate emails wrongly flagged as spam:

| Model | 25% | 50% | 75% | 100% |
|-------|-----|-----|-----|------|
| Naive Bayes | 0.041 | 0.031 | 0.030 | 0.035 |
| SVM | 0.000 | 0.000 | 0.000 | 0.001 |
| BERT-tiny-sms | 0.330 | 0.450 | 0.470 | 0.590 |
| BERT-tiny-enron | 0.030 | 0.010 | 0.020 | 0.020 |
| SetFit-mpnet-spam | 0.840 | 0.890 | 0.910 | 0.940 |
| roberta-spam | 0.000 | 0.000 | 0.000 | 0.000 |
| distilbert-phishing | 0.010 | 0.010 | 0.010 | 0.010 |

**False Negative Rate** — spam emails that go undetected:

| Model | 25% | 50% | 75% | 100% |
|-------|-----|-----|-----|------|
| Naive Bayes | 0.000 | 0.000 | 0.000 | 0.000 |
| SVM | 0.658 | 0.211 | 0.000 | 0.000 |
| BERT-tiny-sms | 0.610 | 0.700 | 0.700 | 0.610 |
| BERT-tiny-enron | 1.000 | 1.000 | 1.000 | 1.000 |
| SetFit-mpnet-spam | 0.090 | 0.000 | 0.000 | 0.000 |
| roberta-spam | 1.000 | 1.000 | 1.000 | 1.000 |
| distilbert-phishing | 1.000 | 1.000 | 1.000 | 1.000 |

Key observations:
- **Naive Bayes** achieves zero false negatives at every quartile — it misses no spam — while keeping false positives low (~3–4%).
- **SVM** eliminates false negatives by 75% input, with virtually zero false positives throughout.
- **BERT-tiny-enron, roberta-spam, distilbert-phishing** maintain a 100% false-negative rate at all stages — confirming they never predict spam on this corpus.
- **SetFit** shows the opposite extreme: near-zero false negatives (all spam caught) but a 94% false-positive rate at 100% input — it classifies almost all emails as spam.
- **BERT-tiny-sms** produces a worsening FP rate as more text is revealed (0.33 → 0.59), suggesting it is unstable and biased towards spam predictions for longer text.

### 4.4 Prediction Stability Threshold (RQ1)

The stability threshold is the **earliest quartile** at which a model's prediction is (a) correct and (b) stays correct through all remaining stages. NaN indicates the model never achieved stable correct classification for a given email.

| Model | Spam Mean Threshold | Ham Mean Threshold | Overall Mean | Never Stable (of 200) |
|-------|--------------------|--------------------|--------------|----------------------|
| Naive Bayes | **25.0%** | 25.8% | **25.4%** | 2 |
| SVM | 45.5% | **25.0%** | 35.2% | 0 |
| BERT-tiny-sms | 42.3% | 34.1% | 38.1% | 120 |
| BERT-tiny-enron | NaN | 25.5% | 25.5% | 102 |
| SetFit-mpnet-spam | 27.2% | 33.3% | 27.6% | 94 |
| roberta-spam | NaN | **25.0%** | 25.0% | 100 |
| distilbert-phishing | NaN | **25.0%** | 25.0% | 101 |

**RQ1 findings:**

- **Naive Bayes** converges earliest and most reliably: mean threshold of 25% for spam and 25.8% for ham, with only 2 emails never stabilised. This model is suitable for author-side early feedback.
- **SVM** exhibits a clear spam/ham asymmetry: ham emails stabilise at 25% (first quartile), but spam emails require a mean of 45.5% input before stable detection — reflecting the SVM's requirement for cumulative TF-IDF signal to distinguish spam from ham.
- **BERT-tiny-enron, roberta-spam, distilbert-phishing** record NaN spam thresholds because they never correctly classified any spam emails. Their ham thresholds are low (25–25.5%) because labelling everything as ham means ham predictions are trivially "correct and stable."
- **SetFit** shows moderate stability (Spam=27.2%, Ham=33.3%) but 94 emails never stabilised, reflecting its aggressive spam-prediction bias.
- **BERT-tiny-sms** has the most uncertainty — 120 of 200 emails never stabilised — indicating high prediction volatility across quartile stages.

---

## 5. Answers to Research Questions

### RQ1: At what quartile do pre-trained spam classifiers first produce stable correct classification, and does this differ between spam and ham?

**Answer:** Among functional models, Naive Bayes achieves stable classification at the earliest stage (25%) for both spam and ham with near-perfect reliability. SVM shows a systematic class asymmetry: ham emails stabilise at 25% while spam emails require ~45.5% of text on average, achieving full stability by 75%.

The spam/ham gap is present in all models that correctly classify both classes. Models that classify all emails as ham (BERT-tiny-enron, roberta-spam, distilbert-phishing) show artificially low ham thresholds and undefined spam thresholds — they do not represent genuine early detection capability.

**Conclusion for RQ1:** Stable early spam detection from partial email text is achievable — Naive Bayes demonstrates it from the first quartile. The stability threshold does differ systematically between spam and ham for the SVM, with spam detection requiring more text. This asymmetry has practical implications: if spam detection is the primary goal, Naive Bayes is more suitable than SVM for early-stage (25–50%) author-side feedback.

### RQ2: How do probabilistic, margin-based, and transformer-based models compare in early-detection capability under incremental input?

**Answer:**

| Approach | Early Detection Capability | Suitability for Author-Side Feedback |
|----------|---------------------------|--------------------------------------|
| Naive Bayes (probabilistic) | Excellent — ~98% accuracy from 25% input, 0% FN rate | High |
| SVM (margin-based) | Good after 75% input — near-perfect, but weak at 25–50% | Moderate (delayed) |
| Transformer models | Poor on this corpus — most either never detect spam or generate extreme FP rates | Low |

The transformer models evaluated in this study — trained on SMS, phishing, or small email corpora — failed to generalise reliably to the Enron evaluation corpus. Three models defaulted to predicting every email as ham. One (SetFit) detected all spam but flagged nearly all ham as spam too. Only BERT-tiny-sms attempted balanced classification, but with below-chance accuracy.

**Conclusion for RQ2:** Classical models — particularly Naive Bayes trained on corpus-matched data — substantially outperform the tested pre-trained transformer models under incremental input conditions on this dataset. For an author-side, real-time feedback system, a corpus-matched Naive Bayes model offers the earliest and most reliable incremental predictions. Transformer models would require retraining or fine-tuning on the same email domain to be viable.

---

## 6. Key Conclusions

1. **Naive Bayes is the most suitable model for author-side, incremental spam feedback.** It achieves near-perfect accuracy from the very first quartile (25% of email text) with zero false negatives and a low, stable false positive rate (~3.5%). It converges immediately and requires no additional text to improve further.

2. **SVM is the strongest model at full text but has a delayed spam-detection window.** It achieves essentially perfect accuracy and zero errors by 75% input, but at 25% input it misses 65.8% of spam. For an author feedback system, this delay reduces its value in the early composition phase.

3. **The pre-trained transformer models evaluated did not generalise to the Enron corpus** under the current label configurations. Three models never predicted spam; one (SetFit) over-predicted spam to the extent of being practically unusable. Domain mismatch between training data (SMS, phishing URLs, general web text) and Enron corporate email is the most likely explanation.

4. **The quartile-based incremental evaluation framework successfully differentiates model behaviours** that would be invisible in a standard whole-email accuracy evaluation. Notably, SVM scores near-identically to Naive Bayes at 100% input (~98–100% accuracy) but behaves fundamentally differently at 25% and 50% — a difference only revealed by this framework.

5. **Class-level asymmetry is a meaningful dimension of evaluation.** The spam/ham stability gap observed in SVM (spam requires more text than ham for stable detection) reflects the model's decision boundary characteristics and has direct implications for when author-side warnings can be triggered reliably.

---

## 7. Limitations

- **Training data overlap:** Naive Bayes and SVM were trained on the same Enron corpus used for evaluation. Their high accuracy reflects in-distribution performance and cannot be directly compared with the transformer models' out-of-distribution accuracy. The quartile convergence analysis remains valid as it evaluates *trajectory*, not absolute accuracy.
- **Transformer label mismatch:** Several transformer models use generic label IDs (LABEL_0, LABEL_1) without explicit spam/ham documentation in their model cards. The label-index assumption (1 = spam) was verified empirically using test inputs, but mismatch cannot be entirely ruled out for all models.
- **Second dataset unavailable:** The planned cross-corpus validation using a post-2022 dataset (Venky73 Spam Mails Dataset) could not be conducted. Findings are limited to the Enron corpus and cannot be confirmed as generalisable.
- **Trajectory sample size:** The stability analysis used 200 emails (100 spam, 100 ham). Transformer inference was the runtime bottleneck. A larger sample would improve the statistical reliability of mean threshold estimates.
- **SetFit confidence scores:** SetFit does not natively expose class probabilities; a placeholder confidence of 1.0 was used. This limits the interpretability of confidence-based analysis for this model.

---

## 8. References

1. M. Wiechmann, "Enron Spam Dataset," Kaggle. Available: https://www.kaggle.com/datasets/wcukierski/enron-email-dataset/data  
2. Venky73, "Spam Mails Dataset," Kaggle. Available: https://www.kaggle.com/datasets/venky73/spam-mails-dataset/data  
3. mrm8488, "bert-tiny-finetuned-sms-spam-detection," HuggingFace.  
4. mrm8488, "bert-tiny-finetuned-enron-spam-detection," HuggingFace.  
5. mrm8488, "setfit-mpnet-base-v2-finetuned-spam-detection," HuggingFace.  
6. mshenoda, "roberta-spam," HuggingFace.  
7. cybersectony, "phishing-email-detection-distilbert_v2.4.1," HuggingFace.  
