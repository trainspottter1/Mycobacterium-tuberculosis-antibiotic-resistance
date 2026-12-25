"""Сводные таблицы и графики сравнения стрептомицина и канамицина."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from common import DRUGS, DRUG_LABELS, PROJECT_ROOT, results_dir
from common import output_path


def read_result(drug: str, filename: str) -> pd.DataFrame:
    path = output_path(drug, filename)
    if not path.is_file():
        raise FileNotFoundError(
            f'Не найден {path}. Сначала выполните полный анализ для обоих препаратов '
            '(python scripts/run_all.py).'
        )
    return pd.read_csv(path)


def main() -> None:
    metrics = []
    loco = []
    repeated = []
    kmeans = []
    for drug in DRUGS:
        drug_metrics = read_result(drug, f'classification_metrics_5fold_{drug}.csv')
        drug_metrics.insert(0, 'drug', DRUG_LABELS[drug])
        metrics.append(drug_metrics)

        drug_loco = read_result(drug, f'loco_vs_random_{drug}.csv')
        drug_loco.insert(0, 'drug', DRUG_LABELS[drug])
        loco.append(drug_loco)

        drug_repeated = read_result(drug, f'repeated_cv_roc_auc_summary_{drug}.csv')
        drug_repeated.insert(0, 'drug', DRUG_LABELS[drug])
        repeated.append(drug_repeated)

        drug_kmeans = read_result(drug, f'kmeans_k_metrics_{drug}.csv')
        drug_kmeans.insert(0, 'drug', DRUG_LABELS[drug])
        kmeans.append(drug_kmeans)

    metrics_all = pd.concat(metrics, ignore_index=True)
    loco_all = pd.concat(loco, ignore_index=True)
    repeated_all = pd.concat(repeated, ignore_index=True)
    kmeans_all = pd.concat(kmeans, ignore_index=True)

    compare_dir = results_dir('comparison')
    metrics_all.to_csv(compare_dir / 'model_metrics_both_drugs.csv', index=False)
    loco_all.to_csv(compare_dir / 'loco_vs_random_both_drugs.csv', index=False)
    repeated_all.to_csv(compare_dir / 'repeated_cv_roc_auc_both_drugs.csv', index=False)
    kmeans_all.to_csv(compare_dir / 'kmeans_metrics_both_drugs.csv', index=False)

    # Графики выбора k: силуэт и диапазон долей устойчивых в кластерах.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)
    for ax, drug in zip(axes, DRUGS):
        subset = kmeans_all[kmeans_all['drug'] == DRUG_LABELS[drug]]
        ax.plot(subset['k'], subset['silhouette'], 'o-', label='Silhouette')
        ax.set_xlabel('Число кластеров k')
        ax.set_ylabel('Silhouette')
        ax.axvline(4, color='gray', linestyle='--', alpha=0.6)
        ax.set_title(DRUG_LABELS[drug])
        ax2 = ax.twinx()
        ax2.plot(subset['k'], subset['res_min'], 's--', alpha=0.7, label='Минимум доли устойчивых')
        ax2.plot(subset['k'], subset['res_max'], '^--', alpha=0.7, label='Максимум доли устойчивых')
        ax2.set_ylabel('Доля устойчивых')
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc='best')
    fig.suptitle('Выбор числа кластеров K-means')
    fig.tight_layout()
    fig.savefig(compare_dir / 'kmeans_cluster_selection_both_drugs.png', dpi=160, bbox_inches='tight')
    plt.close(fig)

    # Сопоставление ROC AUC четырёх классификаторов в стандартной 5-fold CV.
    pivot = metrics_all.pivot(index='model', columns='drug', values='roc_auc')
    ax = pivot.plot(kind='bar', figsize=(8, 5), ylim=(0.5, 1.0), rot=0)
    ax.set_ylabel('ROC AUC')
    ax.set_xlabel('Модель')
    ax.set_title('Сравнение классификаторов: стратифицированная 5-fold CV')
    ax.legend(title='Препарат')
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(compare_dir / 'roc_auc_models_both_drugs.png', dpi=160, bbox_inches='tight')
    plt.close(fig)

    print('Сводные метрики (обычная 5-fold CV):')
    print(metrics_all.round(3).to_string(index=False))
    print('\nROC AUC повторной 5×5 CV:')
    print(repeated_all.round(3).to_string(index=False))
    print('\nСлучайная CV против LOCO:')
    print(loco_all.round(3).to_string(index=False))
    print(f'\nСводные результаты сохранены в {compare_dir}')


if __name__ == '__main__':
    main()
