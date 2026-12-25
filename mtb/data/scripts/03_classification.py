"""Пункт 4.3: классификация, 5-fold CV, repeated CV и holdout."""

import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    RocCurveDisplay,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split,
)

from common import (
    DRUGS, DRUG_LABELS, N_CV_REPEATS, N_CV_SPLITS, RANDOM_STATE,
    get_models, load_filtered_data, output_path, save_figure,
)


def run(drug: str = 'streptomycin') -> None:
    X, y, sample_id, _ = load_filtered_data(drug)
    models = get_models()

    # Один 5-fold цикл: ROC AUC, PR AUC, balanced accuracy и F1.
    cv = StratifiedKFold(
        n_splits=N_CV_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    metrics_rows = []
    oof = pd.DataFrame({'sample_id': sample_id, 'y_true': y})
    for name, estimator in models.items():
        probabilities = np.empty(len(y), dtype=float)
        for train_idx, test_idx in cv.split(X, y):
            model = clone(estimator)
            model.fit(X[train_idx], y[train_idx])
            probabilities[test_idx] = model.predict_proba(X[test_idx])[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        metrics_rows.append({
            'model': name,
            'roc_auc': roc_auc_score(y, probabilities),
            'pr_auc': average_precision_score(y, probabilities),
            'balanced_accuracy': balanced_accuracy_score(y, predictions),
            'f1': f1_score(y, predictions, zero_division=0),
        })
        oof[f'prob_{name}'] = probabilities

    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(output_path(drug, f'classification_metrics_5fold_{drug}.csv'), index=False)
    oof.to_csv(output_path(drug, f'oof_predictions_5fold_{drug}.csv'), index=False)

    # 5 повторов по 5 фолдов: отдельно сохраняем ROC AUC каждого повтора и сводку.
    repeated_cv = RepeatedStratifiedKFold(
        n_splits=N_CV_SPLITS, n_repeats=N_CV_REPEATS,
        random_state=RANDOM_STATE,
    )
    splits = list(repeated_cv.split(X, y))
    repeated_rows = []
    for name, estimator in models.items():
        for repeat in range(N_CV_REPEATS):
            probabilities = np.empty(len(y), dtype=float)
            repeat_splits = splits[
                repeat * N_CV_SPLITS:(repeat + 1) * N_CV_SPLITS
            ]
            for train_idx, test_idx in repeat_splits:
                model = clone(estimator)
                model.fit(X[train_idx], y[train_idx])
                probabilities[test_idx] = model.predict_proba(X[test_idx])[:, 1]
            repeated_rows.append({
                'model': name,
                'repeat': repeat + 1,
                'roc_auc': roc_auc_score(y, probabilities),
            })
    repeated = pd.DataFrame(repeated_rows)
    repeated.to_csv(output_path(drug, f'repeated_cv_roc_auc_by_repeat_{drug}.csv'), index=False)
    repeated_summary = (
        repeated.groupby('model')['roc_auc']
        .agg(
            mean_roc_auc='mean',
            sd_roc_auc=lambda values: values.std(ddof=0),
        )
        .reset_index()
    )
    repeated_summary.to_csv(
        output_path(drug, f'repeated_cv_roc_auc_summary_{drug}.csv'), index=False
    )

    # Отложенная четверть данных: матрица ошибок и ROC-кривая случайного леса.
    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=0.25, stratify=y,
        random_state=RANDOM_STATE,
    )
    rf = clone(models['случайный лес'])
    rf.fit(X[train_idx], y[train_idx])
    holdout_prob = rf.predict_proba(X[test_idx])[:, 1]
    holdout_pred = (holdout_prob >= 0.5).astype(int)
    cm = confusion_matrix(y[test_idx], holdout_pred, labels=[1, 0])
    sensitivity = recall_score(y[test_idx], holdout_pred, pos_label=1, zero_division=0)
    specificity = recall_score(y[test_idx], holdout_pred, pos_label=0, zero_division=0)
    holdout_metrics = pd.DataFrame([{
        'drug': drug,
        'model': 'случайный лес',
        'roc_auc': roc_auc_score(y[test_idx], holdout_prob),
        'sensitivity_resistant': sensitivity,
        'specificity_susceptible': specificity,
        'false_negative': int(cm[0, 1]),
        'false_positive': int(cm[1, 0]),
        'n_test': len(test_idx),
    }])
    holdout_metrics.to_csv(output_path(drug, f'holdout_metrics_{drug}.csv'), index=False)
    pd.DataFrame(
        cm,
        index=['истина 1 (устойчивый)', 'истина 0 (чувствительный)'],
        columns=['предсказано 1', 'предсказано 0'],
    ).to_csv(output_path(drug, f'rf_confusion_matrix_{drug}.csv'))

    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y[test_idx], holdout_prob, ax=ax)
    ax.set_title(f'ROC-кривая, holdout 75/25: {DRUG_LABELS[drug]}')
    save_figure(fig, drug, f'rf_roc_curve_{drug}.png')

    print(f'[{DRUG_LABELS[drug]}] Метрики, обычная стратифицированная 5-fold CV:')
    print(metrics.round(3).to_string(index=False))
    print('\nROC AUC, повторная 5×5 CV (mean ± SD):')
    print(repeated_summary.round(3).to_string(index=False))
    print('\nМатрица ошибок случайного леса на holdout 75/25 [строки/столбцы: 1, 0]:')
    print(cm)
    print(f'Полнота по устойчивым: {sensitivity:.3f}; специфичность: {specificity:.3f}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drug', choices=DRUGS, default='streptomycin')
    args = parser.parse_args()
    run(args.drug)


if __name__ == '__main__':
    main()
