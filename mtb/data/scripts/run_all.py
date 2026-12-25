"""Запустить весь анализ для стрептомицина и канамицина одной командой."""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
STREPTO_STAGES = (
    ('01_load_filter.py', 'streptomycin'),
    ('02_population.py', 'streptomycin'),
    ('03_classification.py', 'streptomycin'),
    ('04_interpretation.py', 'streptomycin'),
    ('05_loco.py', 'streptomycin'),
)


def main() -> None:
    for script, drug in STREPTO_STAGES:
        command = [sys.executable, str(SCRIPT_DIR / script), '--drug', drug]
        print(f'\n>>> {" ".join(command)}', flush=True)
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)

    for script in ('06_kanamycin.py', '07_compare.py'):
        command = [sys.executable, str(SCRIPT_DIR / script)]
        print(f'\n>>> {" ".join(command)}', flush=True)
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)

    print('\nАнализ завершён. Результаты находятся в папке results/.')


if __name__ == '__main__':
    main()
