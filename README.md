# Img Slop Detect

Веб-приложение на **FastAPI** и ноутбук для обучения в **Google Colab** для определения настоящих фотографий vs изображений, сгенерированных ИИ.

## Структура проекта

```text
img_slop_detect/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI-приложение (/, /api/health, /api/predict)
│   ├── model.py             # Загрузка чекпоинта timm и инференс
│   ├── static/
│   │   ├── app.js           # Drag-and-drop, Ctrl+V, вызов API
│   │   └── style.css        # Тёмная тема интерфейса
│   └── templates/
│       └── index.html       # Главная страница
├── training/
│   └── kaggle_train.ipynb   # Ноутбук для обучения на Kaggle (2× T4 GPU)
├── weights/
│   └── .gitkeep             # Сюда положить best_model.pt из Colab / Kaggle
├── requirements.txt
└── README.md
```

## Датасеты

1. **`HumaisK/AI-Generated-vs-Real-Images-Datasets`** — `RealArt` (Real = 0) и `AiArtData` (AI = 1).
2. **`rk34th/ai-generated-ecommerce-images`** — дефекты e-commerce, сгенерированные ИИ (AI = 1).
3. **`ANWERFATEHY/768px-AI-generated-images`** — PNG-изображения из современных генераторов (`FLUX.1-schnell`, `FLUX.2-klein-4B`, `stable-diffusion-3.5-medium`, `sdxl-turbo`, `Kolors`, `PixArt`, `Z-Image-Turbo` и др., AI = 1). Загружается через `huggingface_hub.snapshot_download(..., allow_patterns=["**/*.png"])`, так как стандартный загрузчик и Parquet-эндпоинт индексируют только `.txt` промпты.
4. **`detection-datasets/coco`** *(добавлен для баланса)* — реальные фотографии MS-COCO 2017 (Real = 0, стриминг-выборка).
5. **`ashraq/fashion-product-images-small`** *(добавлен для баланса)* — реальные фото товаров e-commerce (Real = 0, стриминг-выборка), компенсирует доменный сдвиг от `rk34th/ai-generated-ecommerce-images`.

## Локальный запуск сайта

```powershell
python -m pip install -r requirements.txt
uvicorn app.main:app --reload
```

Откройте http://127.0.0.1:8000 в браузере.

### API

- `GET /api/health` — статус сервера и информация о загруженной модели.
- `POST /api/predict` — `multipart/form-data` с полем `file`. Возвращает вердикт (`real` / `ai`), вероятности, порог и время инференса.

### Переопределение пути к весам

Можно задать переменную окружения `MODEL_CHECKPOINT_PATH`, если `best_model.pt` лежит в другом месте.
