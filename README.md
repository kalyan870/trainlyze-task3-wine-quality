![Wine Quality Grading](assets/project_header.svg)

[![Live demo](https://img.shields.io/badge/LIVE_DEMO-Open_App-087F70?style=for-the-badge)](https://kalyan870.github.io/trainlyze-task3-wine-quality/)

🌐 **Live app:** [https://kalyan870.github.io/trainlyze-task3-wine-quality/](https://kalyan870.github.io/trainlyze-task3-wine-quality/)

# Trainlyze Task 3 — Project 2: Wine Quality Grading

<!-- live-demo:start -->
[![Live Demo](https://img.shields.io/badge/LIVE_DEMO-Open_App-087F6D?style=for-the-badge)](https://kalyan870.github.io/trainlyze-task3-wine-quality/)

🌐 **Live App:** [https://kalyan870.github.io/trainlyze-task3-wine-quality/](https://kalyan870.github.io/trainlyze-task3-wine-quality/)

<!-- live-demo:end -->


[Notebook](notebooks/wine_quality.ipynb) · [Metrics](results/metrics.json) · [Reports](docs/) · [Source](train_project.py)

**Held-out accuracy** 91.25%  |  **ROC-AUC** 0.939  |  **Recall** 79.07%

This project grades red wine as premium when its recorded sensory quality score is at least 7. It uses the UCI Wine Quality dataset, with 1,599 samples and 11 physicochemical predictors.

## Method

A stratified 80/20 split with seed 42 reserves 320 samples for evaluation. Five-fold stratified cross-validation tunes the number of trees, maximum depth and minimum split size using balanced accuracy. The selected forest is refitted on training data with bootstrap sampling and out-of-bag scoring.

Best parameters: `{'max_depth': 8, 'min_samples_split': 5, 'n_estimators': 150}`

## Held-out results

| Metric | Value |
|---|---|
| Accuracy | 91.25% |
| Balanced accuracy | 86.11% |
| Precision | 64.15% |
| Recall | 79.07% |
| F1 | 0.708 |
| ROC-AUC | 0.939 |
| Average precision | 0.817 |
| OOB accuracy | 85.14% |
| 5-fold CV balanced accuracy | 79.57% ± 4.70% |

### Class distribution

![Class distribution](results/class_balance.png)

### Chemical correlations

![Chemical correlations](results/correlation.png)

### Feature importance

![Feature importance](results/feature_importance.png)

### Confusion matrix

![Confusion matrix](results/confusion_matrix.png)

### ROC and precision-recall curves

![ROC and precision-recall curves](results/roc_pr.png)

### Tree disagreement

![Tree disagreement](results/tree_variance.png)

## Run locally

```bash
python -m pip install -r requirements.txt
python train_project.py
python -m jupyter notebook notebooks/wine_quality.ipynb
```

## Files

- `notebooks/wine_quality.ipynb` — executed analysis and inference examples
- `train_project.py` — training, evaluation and prediction
- `data/` — original UCI CSV and sample
- `results/` — metrics, predictions, feature rankings, fitted model and PNG charts
- `docs/` — PDF and editable Word reports

## Source and limitations

[UCI Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality). These labels reflect sensory scores in a historical red wine dataset. Results may not generalize to other vineyards or white wines. Feature importance measures impurity reduction and does not establish causality. Tree disagreement is descriptive, not calibrated uncertainty.

## Predict from a JSON file

```bash
python predict.py example.json
```

The included example contains one real dataset feature record. The command loads the saved model and prints a probability and predicted class. Train first if the model file is missing.
