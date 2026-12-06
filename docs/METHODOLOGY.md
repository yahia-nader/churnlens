# Methodology

## Synthetic data-generating process

The generator samples fictional customer attributes using a fixed random seed. A logistic function converts tenure, monthly charges, support tickets, contract type and autopay status into a churn probability. A Bernoulli draw produces the binary target. The data is intentionally synthetic and must not be represented as observed customer behaviour.

## Baseline model

The baseline is logistic regression with class balancing. Numeric features are median-imputed and standardised; categorical features are mode-imputed and one-hot encoded. All preprocessing is fitted within a scikit-learn pipeline using only the training split, avoiding the common mistake of fitting transformations on the full dataset.

## Evaluation

The package reports precision, recall, F1, ROC-AUC and average precision (PR-AUC). Threshold-based metrics depend on the selected threshold. A lower threshold typically flags more customers, potentially increasing recall while reducing precision. The threshold should be chosen using business costs and validation data, not by maximising a single metric blindly.

## Limitations and responsible use

This is an educational baseline, not a production churn system. Synthetic patterns are not evidence of causal drivers. A production system would need:
- time-based train/validation/test splits;
- calibration and threshold selection based on intervention capacity and costs;
- subgroup performance and fairness review;
- data minimisation, consent, retention and access controls;
- monitoring for data drift and performance decay;
- human review before customer-impacting action.

The project intentionally excludes names, contact details, precise location and protected attributes.
