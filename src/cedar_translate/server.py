from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .schemas import EnToLebaneseRequest, EnToLebaneseResponse, LebaneseToEnglishRequest, LebaneseToEnglishResponse
from .service import TranslationService

app = FastAPI(title="Cedar Levanti Translator")
service = TranslationService.build()

static_dir = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
def index():
    return FileResponse(static_dir / "index.html")


@app.get("/favicon.svg")
def favicon():
    return FileResponse(static_dir / "favicon.svg", media_type="image/svg+xml")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/translate/en-to-leb", response_model=EnToLebaneseResponse)
def translate_en_to_leb(req: EnToLebaneseRequest):
    return service.english_to_lebanese(req.text, req.speaker_gender, req.subject_gender)


@app.post("/api/translate/leb-to-en", response_model=LebaneseToEnglishResponse)
def translate_leb_to_en(req: LebaneseToEnglishRequest):
    return service.lebanese_to_english(req.text, req.input_mode)
