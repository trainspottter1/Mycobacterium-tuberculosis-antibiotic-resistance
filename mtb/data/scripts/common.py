"""Общие настройки, модели, пути и загрузка промежуточных результатов."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from load_data import PROJECT_ROOT

RANDOM_STATE = 1
AF_THRESHOLD = 0.01
N_PCA_COMPONENTS = 20
N_KMEANS_CLUSTERS = 4
N_CV_SPLITS = 5
N_CV_REPEATS = 5
N_JOBS = 2
PERMUTATION_REPEATS = 10
DRUGS = ('streptomycin', 'kanamycin')
DRUG_LABELS = {
    'streptomycin': 'стрептомицин',
    'kanamycin': 'канамицин',
}


def results_dir(drug: str | None = None) -> Path:
    path = PROJECT_ROOT / 'results'
    if drug:
        path = path / drug
    path.mkdir(parents=True, exist_ok=True)
    return path


def output_path(drug: str, filename: str) -> Path:
    return results_dir(drug) / filename


def filtered_data_path(drug: str) -> Path:
    return output_path(drug, f'filtered_data_{drug}.npz')


def population_data_path(drug: str) -> Path:
    return output_path(drug, f'population_{drug}.npz')


def get_models() -> dict:
    """Создать свежие экземпляры классификаторов с параметрами ноутбука."""
    return {
        'LR L2': LogisticRegression(
            C=1.0, max_iter=3000, class_weight='balanced',
            random_state=RANDOM_STATE,
        ),
        'LR L1': LogisticRegression(
            penalty='l1', solver='liblinear', C=0.1,
            max_iter=3000, random_state=RANDOM_STATE,
        ),
        'случайный лес': RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=N_JOBS,
        ),
        'XGBoost': XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.5,
            random_state=RANDOM_STATE, eval_metric='logloss',
            n_jobs=N_JOBS,
        ),
    }


def load_filtered_data(drug: str):
    """Загрузить отфильтрованную матрицу и связанные с ней SNP-метаданные."""
    path = filtered_data_path(drug)
    if not path.is_file():
        raise FileNotFoundError(
            f'Не найден промежуточный файл {path}. Сначала выполните '
            f'python scripts/01_load_filter.py --drug {drug}.'
        )
    with np.load(path, allow_pickle=False) as archive:
        X = archive['X']
        y = archive['y'].astype(int)
        sample_id = archive['sample_id'].astype(str)
        snp_columns = {
            key.removeprefix('snp__'): archive[key]
            for key in archive.files if key.startswith('snp__')
        }
    snps = pd.DataFrame(snp_columns)
    if len(X) != len(y) or len(X) != len(sample_id):
        raise ValueError(f'{path.name}: размеры X, y и sample_id не совпадают.')
    if X.shape[1] != len(snps):
        raise ValueError(f'{path.name}: число SNP в X не совпадает с метаданными.')
    return X, y, sample_id, snps


def load_population_data(drug: str):
    path = population_data_path(drug)
    if not path.is_file():
        raise FileNotFoundError(
            f'Не найден файл кластеризации {path}. Сначала выполните '
            f'python scripts/02_population.py --drug {drug}.'
        )
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def save_figure(fig, drug: str, filename: str, dpi: int = 160) -> Path:
    path = output_path(drug, filename)
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return path


def read_bool(series: pd.Series) -> pd.Series:
    """Надёжно преобразовать булев столбец CSV, в том числе строки True/False."""
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin({'true', '1', 'yes', 'да'})
