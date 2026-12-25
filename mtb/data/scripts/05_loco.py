"""Пункт 4.5: проверка leave-one-cluster-out по четырём K-means-кластерам."""

import argparse

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from common import DRUGS, DRUG_LABELS, get_models, load_filtered_data, load_population_data, output_path


def run(drug: str = 'streptomycin') -> None:
    X, y, _, _ = load_filtered_data(drug)
    population = load_population_data(drug)
    groups = population['labels4'].astype(int)
    if len(groups) != len(y):
        raise ValueError('Число меток K-means не совпадает с числом штаммов.')

    cv = GroupKFold(n_splits=4)
    models = get_models()
    overall_rows = []
    fold_rows = []
    for name, estimator in models.items():
        probabilities = np.empty(len(y), dtype=float)
        for train_idx, test_idx in cv.split(X, y, groups):
            model = clone(estimator)
            model.fit(X[train_idx], y[train_idx])
            fold_probabilities = model.predict_proba(X[test_idx])[:, 1]
            probabilities[test_idx] = fold_probabilities
            y_test = y[test_idx]
            fold_auc = (
                roc_auc_score(y_test, fold_probabilities)
                if len(np.unique(y_test)) == 2 else np.nan
            )
            fold_rows.append({
                'model': name,
                'held_out_cluster': int(groups[test_idx][0]),
                'n_test': len(test_idx),
                'resistant_fraction': float(y_test.mean()),
                'roc_auc': fold_auc,
            })
        overall_rows.append({
            'model': name,
            'loco_roc_auc': roc_auc_score(y, probabilities),
        })

    overall = pd.DataFrame(overall_rows)
    folds = pd.DataFrame(fold_rows)
    overall.to_csv(output_path(drug, f'loco_overall_{drug}.csv'), index=False)
    folds.to_csv(output_path(drug, f'loco_by_cluster_{drug}.csv'), index=False)

    random_cv_path = output_path(drug, f'classification_metrics_5fold_{drug}.csv')
    random_cv = pd.read_csv(random_cv_path)
    comparison = random_cv[['model', 'roc_auc']].merge(overall, on='model', how='inner')
    comparison = comparison.rename(columns={'roc_auc': 'random_5fold_roc_auc'})
    comparison['roc_auc_drop'] = (
        comparison['random_5fold_roc_auc'] - comparison['loco_roc_auc']
    )
    comparison.to_csv(output_path(drug, f'loco_vs_random_{drug}.csv'), index=False)

    print(f'[{DRUG_LABELS[drug]}] ROC AUC leave-one-cluster-out:')
    print(overall.round(3).to_string(index=False))
    print('\nСравнение со случайной 5-fold CV:')
    print(comparison.round(3).to_string(index=False))
    print('\nROC AUC по исключённому кластеру:')
    print(folds.pivot(index='model', columns='held_out_cluster', values='roc_auc').round(3))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drug', choices=DRUGS, default='streptomycin')
    args = parser.parse_args()
    run(args.drug)


if __name__ == '__main__':
    main()
