"""Пункт 4.4: важность SNP, каталог известных мутаций и permutation importance."""

import argparse

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from common import (
    DRUGS, DRUG_LABELS, PERMUTATION_REPEATS, RANDOM_STATE,
    get_models, load_filtered_data, load_population_data, output_path,
)
from load_data import data_path

STREP_SELECTED_SNPS = [
    '4215433:C>T', '4046007:C>T', '3056767:G>T', '1523817:C>T',
    '3813266:C>T', '1446733:G>A', '166565:A>G',
]


def run(drug: str = 'streptomycin') -> None:
    X, y, sample_id, snps = load_filtered_data(drug)
    ann = pd.read_csv(data_path('mtb_snp_annotation.tsv.gz'), sep='\t')
    required_annotation = {'snp_id', 'gene', 'effect'}
    if not required_annotation.issubset(ann.columns):
        raise ValueError(
            'mtb_snp_annotation.tsv.gz должен содержать столбцы '
            'snp_id, gene и effect.'
        )
    ann = ann.fillna('').drop_duplicates('snp_id').set_index('snp_id')

    models = get_models()
    rf = clone(models['случайный лес']).fit(X, y)
    l1 = clone(models['LR L1']).fit(X, y)
    table = snps.copy()
    table['importance'] = rf.feature_importances_
    table['coef_L1'] = l1.coef_[0]
    table['af_resistant'] = X[y == 1].mean(axis=0)
    table['af_susceptible'] = X[y == 0].mean(axis=0)
    table = table.join(ann[['gene', 'effect']], on='snp_id')
    table = table.sort_values('importance', ascending=False).reset_index(drop=True)
    table.to_csv(output_path(drug, f'snp_importance_all_{drug}.csv'), index=False)
    table.head(15).to_csv(output_path(drug, f'top15_snps_{drug}.csv'), index=False)

    known = pd.read_csv(data_path('mtb_canonical_resistance_mutations.csv'))
    required_known = {'drug', 'snp_id', 'present_in_data'}
    if not required_known.issubset(known.columns):
        raise ValueError(
            'mtb_canonical_resistance_mutations.csv должен содержать '
            'drug, snp_id и present_in_data.'
        )
    present = known['present_in_data'].astype(str).str.strip().str.lower().isin(
        {'true', '1', 'yes', 'да'}
    )
    known_drug = known.loc[(known['drug'] == drug) & present].copy()
    rank = table.set_index('snp_id')['importance'].rank(method='min', ascending=False)
    known_hits = table[table['snp_id'].isin(known_drug['snp_id'])].copy()
    known_hits['rank_importance'] = known_hits['snp_id'].map(rank)
    known_hits = known_hits.merge(
        known_drug.drop_duplicates('snp_id'), on='snp_id', how='left', suffixes=('', '_catalog')
    )
    known_hits.to_csv(output_path(drug, f'known_mutations_{drug}.csv'), index=False)

    # Перестановочная важность: фиксированный holdout, 10 перемешиваний каждого из top-10 SNP.
    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=0.25, stratify=y,
        random_state=RANDOM_STATE,
    )
    rf_perm = clone(models['случайный лес']).fit(X[train_idx], y[train_idx])
    baseline_auc = roc_auc_score(
        y[test_idx], rf_perm.predict_proba(X[test_idx])[:, 1]
    )
    top_indices = np.argsort(rf_perm.feature_importances_)[::-1][:10]
    rng = np.random.default_rng(RANDOM_STATE)
    permutation_rows = []
    for index in top_indices:
        drops = []
        for _ in range(PERMUTATION_REPEATS):
            X_permuted = X[test_idx].copy()
            X_permuted[:, index] = rng.permutation(X_permuted[:, index])
            permuted_auc = roc_auc_score(
                y[test_idx], rf_perm.predict_proba(X_permuted)[:, 1]
            )
            drops.append(baseline_auc - permuted_auc)
        permutation_rows.append({
            'snp_id': snps['snp_id'].iloc[index],
            'mean_auc_drop': float(np.mean(drops)),
            'sd_auc_drop': float(np.std(drops, ddof=1)),
            'baseline_auc': float(baseline_auc),
            'n_permutations': PERMUTATION_REPEATS,
        })
    permutation = pd.DataFrame(permutation_rows)
    permutation.to_csv(
        output_path(drug, f'permutation_importance_top10_{drug}.csv'), index=False
    )

    # Дополнительная проверка группы заранее выделенных SNP из ноутбука для стрептомицина.
    if drug == 'streptomycin':
        present_ids = snps['snp_id'].tolist()
        selected = [snp for snp in STREP_SELECTED_SNPS if snp in present_ids]
        missing = [snp for snp in STREP_SELECTED_SNPS if snp not in present_ids]
        if selected:
            indices = [present_ids.index(snp) for snp in selected]
            n_carriers = X[:, indices].sum(axis=1)
            carrier_summary = pd.DataFrame([{
                'n_selected_snps_found': len(selected),
                'n_strains_with_all_found': int((n_carriers == len(selected)).sum()),
                'n_strains_with_at_least_one': int((n_carriers > 0).sum()),
                'n_strains_total': len(y),
                'missing_snp_ids': ';'.join(missing),
            }])
            carrier_summary.to_csv(
                output_path(drug, 'selected_snps_carrier_summary_streptomycin.csv'),
                index=False,
            )
            try:
                labels4 = load_population_data(drug)['labels4']
                cross = pd.crosstab(
                    pd.Series(labels4, name='kmeans_cluster'),
                    pd.Series(X[:, indices[0]], name=selected[0]),
                )
                cross.to_csv(
                    output_path(drug, 'selected_snp_by_cluster_streptomycin.csv')
                )
            except FileNotFoundError:
                print('Предупреждение: для таблицы по кластерам сначала выполните 02_population.py.')

    print(f'[{DRUG_LABELS[drug]}] Топ-15 SNP по impurity importance:')
    print(table.head(15).round(4).to_string(index=False))
    print('\nИзвестные мутации из каталога, присутствующие в матрице:')
    print(known_hits.round(4).to_string(index=False))
    print(f'\nPermutation importance (baseline ROC AUC = {baseline_auc:.4f}):')
    print(permutation.round(4).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drug', choices=DRUGS, default='streptomycin')
    args = parser.parse_args()
    run(args.drug)


if __name__ == '__main__':
    main()
