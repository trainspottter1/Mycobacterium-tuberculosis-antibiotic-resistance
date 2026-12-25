"""Загрузка исходных генотипов и фенотипов M. tuberculosis."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DRUG_FILES = {
    'streptomycin': 'mtb_streptomycin_genotypes.npz',
    'kanamycin': 'mtb_kanamycin_genotypes.npz',
}


def data_dir() -> Path:
    """Каталог с исходными файлами: MTB_DATA_DIR или <project>/data."""
    configured = os.environ.get('MTB_DATA_DIR')
    return Path(configured).expanduser().resolve() if configured else PROJECT_ROOT / 'data'


def data_path(filename: str) -> Path:
    """Вернуть полный путь к исходному файлу и дать понятную ошибку, если его нет."""
    path = data_dir() / filename
    if not path.is_file():
        raise FileNotFoundError(
            f'Не найден файл данных: {path}\n'
            'Поместите исходные файлы в папку data/ или задайте MTB_DATA_DIR '
            'путём к каталогу, где они непосредственно лежат.'
        )
    return path


def load_genotypes(path: str | Path) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Загрузить NPZ и вернуть dosage, sample_id и таблицу SNP.

    Ожидаемые ключи NPZ заданы в README исходного набора: sample_id, dosage,
    snp_id; chrom, pos, ref и alt используются, если присутствуют.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Не найден файл генотипов: {path}')

    with np.load(path, allow_pickle=False) as archive:
        required = {'sample_id', 'dosage', 'snp_id'}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(
                f'{path.name}: в NPZ отсутствуют обязательные массивы: '
                f'{", ".join(sorted(missing))}. Найдены ключи: {archive.files}'
            )

        dosage = np.asarray(archive['dosage'])
        sample_id = np.asarray(archive['sample_id']).astype(str)
        snp_id = np.asarray(archive['snp_id']).astype(str)
        snps = pd.DataFrame({'snp_id': snp_id})

        for column in ('chrom', 'pos', 'ref', 'alt'):
            if column in archive.files:
                values = np.asarray(archive[column])
                if values.dtype.kind in {'O', 'S', 'U'}:
                    values = values.astype(str)
                snps[column] = values

    if dosage.ndim != 2:
        raise ValueError(f'{path.name}: dosage должен быть двумерной матрицей, получено {dosage.shape}')
    if dosage.shape[0] != len(sample_id):
        raise ValueError('Число строк dosage не совпадает с длиной sample_id.')
    if dosage.shape[1] != len(snps):
        raise ValueError('Число столбцов dosage не совпадает с числом SNP.')
    if not np.isin(dosage, [0, 1]).all():
        raise ValueError('В dosage обнаружены значения вне 0/1; ожидалась бинарная гаплоидная матрица.')
    if snps['snp_id'].duplicated().any():
        raise ValueError(f'{path.name}: обнаружены повторяющиеся snp_id.')

    return dosage, sample_id, snps


def load_drug_data(drug: str):
    """Загрузить генотипы и соответствующие известные фенотипы препарата."""
    if drug not in DRUG_FILES:
        raise ValueError(f'Неизвестный препарат {drug!r}. Доступно: {", ".join(DRUG_FILES)}')

    dosage, sample_id, snps = load_genotypes(data_path(DRUG_FILES[drug]))
    phenotypes = pd.read_csv(data_path('mtb_phenotypes.csv'), dtype={'strain_id': str})
    if 'strain_id' not in phenotypes.columns or drug not in phenotypes.columns:
        raise ValueError(
            f'mtb_phenotypes.csv должен содержать столбцы strain_id и {drug}.'
        )
    phenotypes = phenotypes.set_index('strain_id')
    missing_ids = pd.Index(sample_id).difference(phenotypes.index)
    if len(missing_ids):
        raise ValueError(
            f'Для {len(missing_ids)} sample_id нет строки в mtb_phenotypes.csv; '
            f'примеры: {missing_ids[:5].tolist()}'
        )

    labels = pd.to_numeric(phenotypes.loc[sample_id, drug], errors='coerce')
    if labels.isna().any():
        raise ValueError(
            f'Для части штаммов из {DRUG_FILES[drug]} не найдена метка {drug}; '
            'проверьте соответствие sample_id и strain_id.'
        )
    y = labels.to_numpy(dtype=np.int8)
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f'В столбце {drug} ожидаются только значения 0 и 1.')

    return dosage, sample_id, snps, y
