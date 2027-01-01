from __future__ import annotations

import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError

from app.model import SlopDetector

BASE_DIR = Path(__file__).resolve().parent
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB
Image.MAX_IMAGE_PIXELS = 40_000_000  # защита от decompression bomb

detector = SlopDetector()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    detector.load()
    yield


app = FastAPI(
    title="ImgSlopDetct",
    description="Определение реальных фотографий и изображений, созданных с помощью ИИ или графики.",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next) -> Response:
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    metrics = detector.test_metrics or {}
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "service_ready": detector.is_loaded,
            "test_roc_auc": metrics.get("roc_auc"),
            "test_accuracy": metrics.get("accuracy"),
        },
    )


@app.get("/api/health")
async def health() -> dict:
    return {
        "status": "ok" if detector.is_loaded else "unavailable",
        "ready": detector.is_loaded,
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    if not detector.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Сервис временно недоступен. Попробуйте позже.",
        )

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Загружен пустой файл.")
    if len(raw) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=400,
            detail="Файл слишком большой. Максимальный размер — 20 МБ.",
        )

    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Не удалось прочитать изображение. Поддерживаются PNG, JPG, WEBP, BMP.",
        ) from exc

    result = detector.predict(image)
    safe_name = Path(file.filename or "image").name[:120]
    result["filename"] = safe_name
    return result
