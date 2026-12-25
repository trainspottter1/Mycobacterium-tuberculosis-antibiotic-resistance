"""Пункт 4.6: выполнить этапы 4.1–4.5 для канамицина."""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
STAGES = (
    '01_load_filter.py',
    '02_population.py',
    '03_classification.py',
    '04_interpretation.py',
    '05_loco.py',
)


def main() -> None:
    for stage in STAGES:
        command = [sys.executable, str(SCRIPT_DIR / stage), '--drug', 'kanamycin']
        print(f'\n>>> {" ".join(command)}', flush=True)
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


if __name__ == '__main__':
    main()
