from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

Gender = Literal["male", "female", "unknown"]
InputMode = Literal["auto", "arabic_script", "transliterated"]


class EnToLebaneseRequest(BaseModel):
    text: str = Field(min_length=1)
    speaker_gender: Gender = "unknown"
    subject_gender: Gender = "unknown"


class EnToLebaneseResponse(BaseModel):
    arabic_script: str
    transliterated: str


class LebaneseToEnglishRequest(BaseModel):
    text: str = Field(min_length=1)
    input_mode: InputMode = "auto"


class LebaneseToEnglishResponse(BaseModel):
    english: str
    arabic_script: str
    input_was_transliterated: bool
