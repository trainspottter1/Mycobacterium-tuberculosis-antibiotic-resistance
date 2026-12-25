# Mycobacterium-tuberculosis-antibiotic-resistance



Устойчивость Mycobacterium tuberculosis к антибиотикам: предсказание по однонуклеотидным полиморфизмам Контрольное задание курса «Машинное обучение в задачах геномики»



Для воспроизводимого запуска анализа добавлены отдельные скрипты для пунктов 4.1–4.6 задания. Первые пять скриптов выполняют соответствующие этапы для стрептомицина; отдельный 06_kanamycin.py повторяет этапы 4.1–4.5 для канамицина. 07_compare.py формирует сравнительные таблицы двух препаратов.




Структура проекта



```text
mtb/
├── data/                         # исходные файлы задания (или внешний каталог)
├── scripts/
│   ├── load_data.py              # загрузка NPZ и поиск каталога данных
│   ├── common.py                 # общие настройки и функции
│   ├── 01_load_filter.py         # 4.1: загрузка, частоты SNP, AF-фильтр
│   ├── 02_population.py          # 4.2: PCA, K-means, HDBSCAN, UMAP
│   ├── 03_classification.py      # 4.3: классификаторы и метрики
│   ├── 04_interpretation.py      # 4.4: важность SNP и каталог ВОЗ
│   ├── 05_loco.py                # 4.5: leave-one-cluster-out
│   ├── 06_kanamycin.py           # 4.6: повторение анализа для канамицина
│   └── 07_compare.py             # сравнение двух препаратов
├── results/                      # создаётся автоматически
├── requirements.txt
├── mtb_resistance_colab.ipynb    # интерактивная версия анализа в Colab/Jupyter
└── README.md
```




Установка зависимостей
python -m pip install -r requirements.txt


Размещение данных
По умолчанию скрипты ищут исходные файлы в data/ в корне репозитория. Если данные хранятся отдельно, задайте переменную окружения MTB_DATA_DIR, указав папку, в которой непосредственно лежат файлы mtb_streptomycin_genotypes.npz, mtb_kanamycin_genotypes.npz, mtb_phenotypes.csv, mtb_snp_annotation.tsv.gz и mtb_canonical_resistance_mutations.csv

Linux/macOS:
export MTB_DATA_DIR="/путь/к/папке/с/данными"
В Google Colab перед запуском скриптов:
from google.colab import drive
drive.mount('/content/drive')
import os
os.environ['MTB_DATA_DIR'] = '/content/drive/MyDrive/ML'
Последовательность запуска
Из корневой папки репозитория выполните:


# Пункты 4.1–4.5: стрептомицин

python scripts/01_load_filter.py --drug streptomycin

python scripts/02_population.py --drug streptomycin

python scripts/03_classification.py --drug streptomycin

python scripts/04_interpretation.py --drug streptomycin

python scripts/05_loco.py --drug streptomycin


# Пункт 4.6: повторение пунктов 4.1–4.5 для канамицина

python scripts/06_kanamycin.py


# Сравнение препаратов

python scripts/07_compare.py

Первые пять скриптов принимают аргумент --drug (streptomycin или kanamycin). По умолчанию используется стрептомицин. Скрипт 06_kanamycin.py последовательно запускает те же пять этапов для канамицина. Скрипт 07 использует уже сохранённые результаты и не переобучает модели.


Скрипты 04 и 05 используют файл меток K-means, сохранённый скриптом 02; соблюдайте порядок запуска

Что сохраняется в results/

- частотные гистограммы и сводки фильтрации SNP;

- таблицы silhouette и долей устойчивых для k=2...10;

- PCA- и UMAP-графики, таблицы «кластер × фенотип», метки K-means и HDBSCAN;

- метрики четырёх классификаторов, out-of-fold предсказания, ROC-кривые и матрицы ошибок;

- таблицы важности SNP, сопоставление с каталогом известных мутаций и permutation importance;

- результаты LOCO в целом и отдельно по каждому исключённому кластеру;

- сводные таблицы сравнения стрептомицина и канамицина

Числа для итоговых таблиц рассчитываются самими скриптами из текущих данных. Они не прописаны вручную в коде.

Jupyter / Google Colab

В репозитории также находится ноутбук mtb_resistance_colab.ipynb — интерактивная версия анализа для запуска и просмотра ячеек в Google Colab или Jupyter. Он служит дополнением к отдельным Python-скриптам; для последовательного воспроизводимого запуска всего анализа рекомендуется использовать скрипты из scripts/
