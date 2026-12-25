"""Пункт 4.2: PCA, K-means, HDBSCAN и UMAP."""

import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from umap import UMAP

from common import (
    DRUGS, DRUG_LABELS, N_KMEANS_CLUSTERS, N_PCA_COMPONENTS,
    RANDOM_STATE, load_filtered_data, output_path, population_data_path,
    save_figure,
)


def run(drug: str = 'streptomycin') -> None:
    X, y, sample_id, _ = load_filtered_data(drug)
    if min(X.shape) < N_PCA_COMPONENTS:
        raise ValueError(
            f'Для PCA({N_PCA_COMPONENTS}) требуется не менее {N_PCA_COMPONENTS} '
            f'наблюдений и признаков; получено {X.shape}.'
        )

    Z = PCA(n_components=N_PCA_COMPONENTS, random_state=RANDOM_STATE).fit_transform(
        X - X.mean(axis=0)
    )
    rows = []
    for k in range(2, 11):
        labels = KMeans(
            n_clusters=k, n_init=10, random_state=RANDOM_STATE
        ).fit_predict(Z[:, :10])
        rates = pd.Series(y).groupby(labels).mean()
        rows.append({
            'k': k,
            'silhouette': silhouette_score(Z[:, :10], labels),
            'res_min': rates.min(),
            'res_max': rates.max(),
        })
    k_metrics = pd.DataFrame(rows)
    k_metrics.to_csv(output_path(drug, f'kmeans_k_metrics_{drug}.csv'), index=False)

    fig, ax = plt.subplots(figsize=(6, 5))
    scatter = ax.scatter(Z[:, 0], Z[:, 1], s=4, c=y, cmap='coolwarm', alpha=0.8)
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_title(f'PCA: {DRUG_LABELS[drug]}')
    fig.colorbar(scatter, ax=ax, label='Устойчивость')
    save_figure(fig, drug, f'pca_pc1_pc2_{drug}.png')

    labels4 = KMeans(
        n_clusters=N_KMEANS_CLUSTERS, n_init=10, random_state=RANDOM_STATE
    ).fit_predict(Z[:, :10])
    cluster_table = pd.crosstab(
        pd.Series(labels4, name='cluster'), pd.Series(y, name='phenotype')
    ).reindex(columns=[0, 1], fill_value=0)
    cluster_table['n'] = cluster_table.sum(axis=1)
    cluster_table['resistant_fraction'] = cluster_table[1] / cluster_table['n']
    cluster_table.to_csv(output_path(drug, f'kmeans4_cluster_phenotype_{drug}.csv'))

    Z_scaled = StandardScaler().fit_transform(Z[:, :10])
    hdbscan_labels = HDBSCAN(min_cluster_size=15).fit_predict(Z_scaled)
    hdb_counts = pd.Series(hdbscan_labels, name='cluster').value_counts().sort_index()
    hdb_summary = hdb_counts.rename('n').reset_index()
    hdb_summary['is_noise'] = hdb_summary['cluster'] == -1
    hdb_summary.to_csv(output_path(drug, f'hdbscan_summary_{drug}.csv'), index=False)

    embedding = UMAP(
        n_neighbors=20, min_dist=0.3, random_state=RANDOM_STATE
    ).fit_transform(Z[:, :20])

    fig, ax = plt.subplots(figsize=(6, 5))
    scatter = ax.scatter(embedding[:, 0], embedding[:, 1], s=4, c=labels4, cmap='tab10')
    ax.set_xlabel('UMAP1')
    ax.set_ylabel('UMAP2')
    ax.set_title(f'UMAP по кластерам K-means: {DRUG_LABELS[drug]}')
    fig.colorbar(scatter, ax=ax, label='Кластер K-means')
    save_figure(fig, drug, f'umap_kmeans4_{drug}.png')

    fig, ax = plt.subplots(figsize=(6, 5))
    scatter = ax.scatter(embedding[:, 0], embedding[:, 1], s=4, c=y, cmap='coolwarm')
    ax.set_xlabel('UMAP1')
    ax.set_ylabel('UMAP2')
    ax.set_title(f'UMAP по фенотипу: {DRUG_LABELS[drug]}')
    fig.colorbar(scatter, ax=ax, label='Устойчивость')
    save_figure(fig, drug, f'umap_phenotype_{drug}.png')

    chi2, p_value, dof, _ = chi2_contingency(pd.crosstab(labels4, y))
    cluster_summary = cluster_table.reset_index().rename(columns={'cluster': 'cluster_id'})
    cluster_summary.to_csv(output_path(drug, f'kmeans4_cluster_summary_{drug}.csv'), index=False)

    np.savez_compressed(
        population_data_path(drug),
        sample_id=sample_id.astype(str),
        pca=Z,
        labels4=labels4,
        hdbscan_labels=hdbscan_labels,
        umap=embedding,
    )

    print(f'[{DRUG_LABELS[drug]}] Сводка K-means k=2..10:')
    print(k_metrics.round(3).to_string(index=False))
    print('\nКластер × фенотип (K-means, k=4):')
    print(cluster_table.round(3).to_string())
    print(
        f'\nHDBSCAN: {len(set(hdbscan_labels[hdbscan_labels >= 0]))} кластеров, '
        f'шум {(hdbscan_labels < 0).mean():.1%}'
    )
    print(f'χ² = {chi2:.2f}; df = {dof}; p = {p_value:.3e}')
    print(f'Сохранены PCA/UMAP, таблицы и {population_data_path(drug)}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drug', choices=DRUGS, default='streptomycin')
    args = parser.parse_args()
    run(args.drug)


if __name__ == '__main__':
    main()
