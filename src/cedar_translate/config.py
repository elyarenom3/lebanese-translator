from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv(override=True)


@dataclass
class Settings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
    openai_min_interval_seconds: float = float(os.getenv("OPENAI_MIN_INTERVAL_SECONDS", "0.6"))
    openai_max_retries: int = int(os.getenv("OPENAI_MAX_RETRIES", "5"))
    openai_timeout_seconds: float = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "60"))
    en_ar_model: str = os.getenv("EN_AR_MODEL", "nllb_en_to_lebanese")
    ar_en_model: str = os.getenv("AR_EN_MODEL", "nllb_lebanese_ar_to_en")
    torch_device: str = os.getenv("TORCH_DEVICE", "auto")


settings = Settings()
