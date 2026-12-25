"""Пункт 4.1: загрузка матрицы и фильтрация SNP по AF >= 1%."""

import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import AF_THRESHOLD, DRUGS, DRUG_LABELS, filtered_data_path, output_path, save_figure
from load_data import load_drug_data


def run(drug: str = 'streptomycin') -> None:
    dosage, sample_id, snps, y = load_drug_data(drug)
    af = dosage.mean(axis=0)
    keep = af >= AF_THRESHOLD
    X = dosage[:, keep]
    selected_snps = snps.loc[keep].reset_index(drop=True)

    if X.shape[1] == 0:
        raise ValueError(f'После фильтра AF >= {AF_THRESHOLD:.1%} не осталось SNP.')

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(np.log10(np.maximum(af, 1e-4)), bins=60)
    ax.axvline(np.log10(AF_THRESHOLD), color='red', linestyle='--', label='AF = 1%')
    ax.set_xlabel('log10 частоты мутации')
    ax.set_ylabel('Число SNP')
    ax.set_title(f'Частоты SNP: {DRUG_LABELS[drug]}')
    ax.legend()
    save_figure(fig, drug, f'hist_af_{drug}.png')

    payload = {
        'X': X,
        'y': y,
        'sample_id': sample_id.astype(str),
        'af': af[keep],
    }
    for column in selected_snps.columns:
        values = selected_snps[column].to_numpy()
        if values.dtype.kind in {'O', 'S', 'U'}:
            values = values.astype(str)
        payload[f'snp__{column}'] = values
    np.savez_compressed(filtered_data_path(drug), **payload)

    summary = pd.DataFrame([{
        'drug': drug,
        'n_strains': len(y),
        'n_resistant': int(y.sum()),
        'resistant_fraction': float(y.mean()),
        'n_snp_original': int(dosage.shape[1]),
        'n_snp_retained': int(X.shape[1]),
        'af_threshold': AF_THRESHOLD,
        'constant_baseline_accuracy': float((y == 0).mean()),
    }])
    summary.to_csv(output_path(drug, f'filter_summary_{drug}.csv'), index=False)

    print(f'[{DRUG_LABELS[drug]}]')
    print(f'Исходная матрица: {dosage.shape}; устойчивых: {y.sum()} ({y.mean():.1%})')
    print(f'После AF >= {AF_THRESHOLD:.1%}: {X.shape[1]} SNP из {dosage.shape[1]}')
    print(f'Точность константной модели: {(y == 0).mean():.3f}')
    print(f'Сохранено: {filtered_data_path(drug)}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drug', choices=DRUGS, default='streptomycin')
    args = parser.parse_args()
    run(args.drug)


if __name__ == '__main__':
    main()
