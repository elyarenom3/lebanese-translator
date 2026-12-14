from __future__ import annotations

from dataclasses import dataclass

from .levanti import LevantiTranslator
from .openai_layer import OpenAILebaneseEditor
from .schemas import EnToLebaneseResponse, LebaneseToEnglishResponse
from .util import contains_arabic


@dataclass
class TranslationService:
    levanti: LevantiTranslator
    llm: OpenAILebaneseEditor

    @classmethod
    def build(cls) -> "TranslationService":
        return cls(levanti=LevantiTranslator(), llm=OpenAILebaneseEditor())

    def english_to_lebanese(self, text: str, speaker_gender: str, subject_gender: str) -> EnToLebaneseResponse:
        arabic_script = self.levanti.english_to_lebanese(text)
        transliterated = self.llm.arabic_to_arabizi(
            text=arabic_script,
            english_source=text,
            speaker_gender=speaker_gender,
            subject_gender=subject_gender,
        )
        return EnToLebaneseResponse(
            arabic_script=arabic_script,
            transliterated=transliterated,
        )

    def lebanese_to_english(self, text: str, input_mode: str) -> LebaneseToEnglishResponse:
        detected_translit = False
        if input_mode == "transliterated":
            arabic_script = self.llm.arabizi_to_arabic(text)
            detected_translit = True
        elif input_mode == "arabic_script":
            arabic_script = text.strip()
        else:
            if contains_arabic(text):
                arabic_script = text.strip()
            else:
                arabic_script = self.llm.arabizi_to_arabic(text)
                detected_translit = True
        english = self.levanti.lebanese_to_english(arabic_script)
        return LebaneseToEnglishResponse(
            english=english,
            arabic_script=arabic_script,
            input_was_transliterated=detected_translit,
        )
