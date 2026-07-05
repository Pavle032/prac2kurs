# Сравнительный анализ моделей глубокого обучения для классификации медицинских изображений

Учебная практика (технологическая) · МТУСИ · кафедра МКиИТ
Направление 09.03.01 «Информатика и вычислительная техника», профиль «Инженерия систем искусственного интеллекта».

Проект реализует полный цикл ML (Данные → Предобработка → Модели → Обучение → Оценка → Анализ) для **двух задач** медицинской диагностики:

- **Классификация** — рентгенограммы грудной клетки (норма / пневмония), 5 моделей: ResNet-50, EfficientNet-B0, MobileNetV3, DenseNet-121, ViT-B/16. Ноутбук `notebooks/CV_medical_classification.ipynb`.
- **Детектирование** — клетки крови BCCD (RBC / WBC / Platelets), 5 моделей: YOLOv8, Faster R-CNN, SSD, EfficientDet, DETR. Ноутбук `notebooks/Detection_BCCD_5models.ipynb`.

## Датасет

[PneumoniaMNIST](https://medmnist.com/) (коллекция MedMNIST v2): рентгенограммы грудной клетки, 2 класса (normal / pneumonia), разрешение 224×224. Загружается автоматически.

| Выборка | Изображений |
|---------|-------------|
| train | 4 708 |
| val | 524 |
| test | 624 |

## Сравниваемые модели

ResNet-50, EfficientNet-B0, MobileNetV3-Large, DenseNet-121, ViT-B/16 — с предобученными на ImageNet весами (transfer learning).

## Результаты (тест, 5 эпох, GPU T4)

| Модель | Accuracy | Precision | Recall | F1 | AUC | Парам., M |
|--------|:--------:|:---------:|:------:|:--:|:---:|:---------:|
| **ResNet-50** | **0.941** | 0.919 | 0.992 | **0.954** | 0.982 | 23.5 |
| EfficientNet-B0 | 0.933 | 0.905 | 0.997 | 0.949 | 0.986 | 4.0 |
| DenseNet-121 | 0.928 | 0.906 | 0.987 | 0.945 | 0.980 | 7.0 |
| MobileNetV3 | 0.864 | 0.822 | 0.997 | 0.902 | 0.993 | 4.2 |
| ViT-B/16 | 0.779 | 0.742 | 0.990 | 0.848 | 0.942 | 85.8 |

Лучшая модель по F1 — **ResNet-50**. Лучший баланс качества и стоимости — **EfficientNet-B0** (почти то же качество при 4 M параметров).

## Результаты детекции (BloodCell, 6019 изображений, тест)

| Модель | mAP@0.5 | mAP@0.5:0.95 | Парам., M |
|--------|:-------:|:------------:|:---------:|
| **YOLOv8** | **0.725** | 0.580 | 3.0 |
| RetinaNet | 0.704 | 0.518 | 32.3 |
| Faster R-CNN | 0.700 | 0.518 | 41.3 |
| SSD | 0.678 | 0.491 | 24.0 |
| EfficientDet-D0 | 0.678 | 0.533 | 3.8 |
| DETR | 0.586 | 0.357 | 41.5 |

Лучший детектор — **YOLOv8**. **DETR** дал 0.586 на большом наборе против ≈0 на малом (364 изображения) — трансформеру нужны данные. Графики в `results/plots/`.

## Структура репозитория

```
cv-pneumonia-classification/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/default.yaml        # гиперпараметры эксперимента
├── data/                       # данные (скачиваются автоматически)
├── notebooks/
│   ├── CV_medical_classification.ipynb    # классификация (5 моделей)
│   └── Detection_BloodCells_Kaggle.ipynb  # детекция (6 моделей, Kaggle)
├── docs/
│   ├── Отчет_по_практике.docx              # научный отчёт
│   └── Дневник_практики_заполненный.docx   # дневник практики
├── src/
│   ├── dataset/dataset.py       # загрузка и предобработка
│   ├── models/models.py         # фабрика моделей
│   ├── training/train.py        # цикл обучения
│   ├── evaluation/metrics.py    # метрики и матрицы ошибок
│   └── utils/utils.py           # seed, конфиг, визуализация
├── results/
│   ├── plots/                   # графики
│   └── logs/                    # результаты (json, csv)
└── main.py                      # точка входа
```

## Запуск

```bash
pip install -r requirements.txt

python main.py                  # обучить все 5 моделей
python main.py --model resnet50 # обучить одну модель
```

Рекомендуется среда с GPU. Обучение выполнялось в **Google Colab** (GPU T4). Ноутбуки: `notebooks/CV_medical_classification.ipynb` (классификация) и `notebooks/Detection_BloodCells_Kaggle.ipynb` (детекция).

## Воспроизводимость

Зафиксирован `seed = 42` (random, NumPy, PyTorch) и детерминированный режим cuDNN. Все настройки вынесены в `configs/default.yaml`.

## Как запушить в GitHub

```bash
cd cv-pneumonia-classification
git init
git add .
git commit -m "CV practice: сравнение 5 моделей на PneumoniaMNIST"
git branch -M main
git remote add origin https://github.com/<ваш-логин>/cv-pneumonia-classification.git
git push -u origin main
```
