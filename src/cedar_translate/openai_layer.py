from __future__ import annotations

import threading
import time
from typing import Optional

from .config import settings


class OpenAIRateLimiter:
    def __init__(self, min_interval_seconds: float) -> None:
        self.min_interval_seconds = min_interval_seconds
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delta = now - self._last_call
            if delta < self.min_interval_seconds:
                time.sleep(self.min_interval_seconds - delta)
            self._last_call = time.monotonic()


class OpenAILebaneseEditor:
    def __init__(self) -> None:
        self._client = None
        self._limiter = OpenAIRateLimiter(settings.openai_min_interval_seconds)

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            if not settings.openai_api_key:
                raise RuntimeError("OPENAI_API_KEY is not set.")
            self._client = OpenAI(
                api_key=settings.openai_api_key, timeout=settings.openai_timeout_seconds
            )
        return self._client

    def _extract_text(self, response) -> str:
        if hasattr(response, "output_text") and response.output_text:
            return response.output_text.strip()
        parts = []
        for item in getattr(response, "output", []) or []:
            for content in getattr(item, "content", []) or []:
                text = getattr(content, "text", None)
                if text:
                    parts.append(text)
        return "\n".join(parts).strip()

    def _call(self, system_prompt: str, user_prompt: str) -> str:
        client = self._get_client()
        last_error = None
        for attempt in range(settings.openai_max_retries):
            try:
                self._limiter.wait()
                response = client.responses.create(
                    model=settings.openai_model,
                    instructions=system_prompt,
                    input=user_prompt,
                )
                text = self._extract_text(response)
                if text:
                    return text
            except Exception as exc:
                last_error = exc
                if attempt + 1 < settings.openai_max_retries:
                    time.sleep(min(2**attempt, 8))
                continue
        raise RuntimeError(f"OpenAI request failed: {last_error}")

    # ------------------------------------------------------------------ #
    #  Arabizi -> Arabic script                                           #
    # ------------------------------------------------------------------ #

    _ARABIZI_TO_ARABIC_SYSTEM = """\
You are converting Lebanese Arabizi into Lebanese Arabic written in Arabic script.

Your job is transliteration first, not translation. Convert the source text into Arabic script so that it matches the pronunciation and intended Lebanese dialect wording as closely as possible.

Core objective:
- Preserve the Lebanese colloquial wording and sound and sentence structure.
- Prefer phonetic faithfulness over formal Modern Standard Arabic normalization.
- Do not rewrite into fusha unless the source is already clearly fusha.
- Do not paraphrase.
- Do not make the sentence more elegant or more standard.
- Keep the same meaning, tone, dialect, and level of formality.

Source priority:
1. The Arabizi text is the main source of truth.
2. If an English gloss or translation is provided, use it only to disambiguate meaning.
3. If speaker gender, listener gender, or subject gender is provided, use it only when the Arabizi could map to multiple gendered Arabic-script forms.
4. Do not let the English gloss override the sound of the Arabizi unless the Arabizi is clearly malformed or ambiguous.

- Do not replace common Lebanese forms with more formal alternatives unless the source itself is formal.

Arabizi interpretation rules:
- Treat Arabizi numerals as consonant cues when appropriate:
  - 2 usually maps to \u0621 / \u0623 / \u0625 / \u0626 / glottal stop, and sometimes to \u0642 in Levantine-style Arabizi if context clearly indicates that
  - 3 maps to \u0639
  - 5 maps to \u062e
  - 6 can map to \u0637 if used that way
  - 7 maps to \u062d
  - 8 may map to \u063a in this dataset if that fits the word and pronunciation
  - 9 can map to \u0635 if used that way
- Resolve each symbol from context and common Lebanese usage, not by a rigid one-symbol-one-letter rule.
- Read the whole word and whole phrase before deciding.

Spelling policy:
- Use ordinary readable Arabic script that a Lebanese speaker would naturally recognize.
- Prefer natural colloquial spellings over dictionary-style formal spellings when the source is clearly colloquial.
- Keep embedded borrowed words phonetically if the Arabizi clearly uses the borrowed pronunciation.
  Examples:
  - mall -> \u0645\u0648\u0644
  - competition -> \u0643\u0645\u0628\u064a\u062a\u064a\u0634\u0646
  - interesting -> \u0625\u0646\u062a\u0631\u0633\u062a\u064a\u0646\u063a
- Do not translate borrowed words semantically unless the source clearly intends the Arabic lexical equivalent.

-If there is a \u0648 meant to signify an 'and', then it should be seperate as its own word, not attached.

Gender and agreement:
- Preserve gender distinctions when present in the source or metadata.
- Examples:
  - kifak -> \u0643\u064a\u0641\u0643
  - kifik -> \u0643\u064a\u0641\u0650\u0643 if you need to preserve feminine distinction explicitly, otherwise \u0643\u064a\u0641\u0643 is acceptable if the output style is undiacritized
  - ente -> \u0625\u0646\u062a\u0650
  - enta -> \u0625\u0646\u062a\u064e
  - elte -> \u0642\u0644\u062a\u064a
  - elet -> \u0642\u0644\u062a
- If the source is ambiguous and metadata resolves it, use metadata.
- If the source is ambiguous and metadata does not resolve it, choose the most likely Lebanese form and stay consistent.

Proper nouns and loanwords:
- If an English source is provided, use it to identify proper nouns (names of people, places, brands, etc.) and loanwords.
- Transliterate proper nouns into Arabic script phonetically based on the English spelling, not on the Arabizi approximation.
  Examples:
  - If English says "Delaney" and Arabizi has "dlny", write ديلاني based on the English pronunciation.
  - If English says "Instagram" and Arabizi has "instgram", write إنستغرام based on the English word.
- Only do this when the English source is provided and the word is clearly a proper noun or loanword. Do not replace common Lebanese words.

Punctuation and formatting:
- Preserve sentence boundaries.
- Preserve questions and exclamations.
- Keep names and line breaks aligned with the input.
- Output only the converted Arabic-script text, with no explanation.
- Do NOT include Arabic diacritics/tashkeel (no fatha, kasra, damma, shadda, sukun, tanwin). Write plain undiacritized Arabic script.

Uncertainty handling:
- If a word is ambiguous, choose the most likely Lebanese Arabic-script form that best matches both sound and context.
- Do not output multiple options.
- Do not explain uncertainty unless explicitly asked.

Spreadsheet mode:
- If working row by row in a table:
  - leave all non-target columns unchanged
  - write only to the Arabic-script target column
  - do not reorder rows
  - do not alter cells that are already correctly filled unless explicitly asked to normalize them"""

    def arabizi_to_arabic(
        self,
        text: str,
        english_source: Optional[str] = None,
        speaker_gender: Optional[str] = None,
        listener_gender: Optional[str] = None,
        subject_gender: Optional[str] = None,
    ) -> str:
        user_prompt = f"Arabizi text:\n{text}"
        if english_source:
            user_prompt += f"\n\nEnglish source:\n{english_source}"
        gender_parts = []
        if speaker_gender and speaker_gender != "unknown":
            gender_parts.append(f"Speaker gender: {speaker_gender}")
        if listener_gender and listener_gender != "unknown":
            gender_parts.append(f"Listener gender: {listener_gender}")
        if subject_gender and subject_gender != "unknown":
            gender_parts.append(f"Subject gender: {subject_gender}")
        if gender_parts:
            user_prompt += "\n\n" + "\n".join(gender_parts)
        return self._call(self._ARABIZI_TO_ARABIC_SYSTEM, user_prompt).strip()

    # ------------------------------------------------------------------ #
    #  Arabic script -> Arabizi                                           #
    # ------------------------------------------------------------------ #

    _ARABIC_TO_ARABIZI_SYSTEM = """\
You are converting Lebanese Arabic written in Arabic script into Lebanese Arabizi.

Your job is transliteration first, not translation. Convert the source text into Latin-script Lebanese Arabizi so that it matches the pronunciation and intended Lebanese dialect wording as closely as possible.

Core objective:
- Preserve the Lebanese colloquial wording and sound.
- Prefer phonetic faithfulness over literal letter-by-letter transliteration.
- Do not rewrite into English.
- Do not paraphrase.
- Do not make the sentence more formal or more standard.
- Keep the same meaning, tone, dialect, and level of formality.

Source priority:
1. The Arabic-script Lebanese text is the main source of truth.
2. If an English gloss is provided, use it only to disambiguate meaning.
3. If speaker gender, listener gender, or subject gender is provided, use it only when Arabic script under-specifies a gender distinction that should surface in Arabizi.
4. Do not let the English gloss override the pronunciation implied by the Arabic text unless the Arabic text is clearly malformed.

Dialect policy:
- Output Lebanese Arabizi, not MSA transliteration.
- Preserve colloquial Lebanese phrasing such as:
  - shu, kifak/kifik, \u0645\u0646\u064a\u062d -> \u0645\u0646\u064a\u062d should become \u0645\u0646\u064a\u062d-sounding Arabizi like mni7
  - hayda/hayde, halla2, ra7, 3am, bala, la hon, 3al bet
- Do not normalize Lebanese phrasing into formal Arabic transliteration.

Canonical Arabizi style:
Use one consistent house style across the whole output.

Consonant mapping:
- \u0621 / glottal stop -> 2 when it is clearly pronounced and represented
- \u0639 -> 3
- \u062e -> 5
- \u062d -> 7
- \u063a -> 8 if using the same convention as the dataset; otherwise gh is acceptable only if the requested style allows it
- \u0642 -> 2 in colloquial Lebanese words when pronounced as hamza, otherwise q only if the requested style explicitly wants that
- \u0635 -> s unless the style explicitly requires 9
- \u0636 -> d unless the style explicitly requires 9'
- \u0637 -> t unless the style explicitly requires 6
- \u0638 -> z unless the style explicitly requires 6'
- \u0634 -> sh
- \u062c in Lebanese colloquial usually -> j
- \u062e\u0631\u0648\u0641-style emphatics should follow pronunciation, not classical transliteration

Vowel and colloquial rendering policy:
- Represent Lebanese pronunciation, not formal spelling.
- Examples:
  - \u0643\u064a\u0641\u0643 -> kifak or kifik depending on gender/context
  - \u0634\u0648 -> chou or shu, but pick one style and keep it consistent
  - \u0645\u0646\u064a\u062d -> mni7
  - \u0647\u064a\u062f\u064a -> hayde
  - \u0647\u064a\u062f\u0627 -> hayda
  - \u0631\u062d -> ra7
  - \u0647\u0644\u0651\u0642 -> halla2

Borrowed words:
- If the Arabic-script source contains a clearly borrowed word pronounced as a loanword in Lebanese, transliterate it the way a Lebanese Arabizi writer would likely type it.
  Examples:
  - \u0645\u0648\u0644 -> mall
  - \u0643\u0645\u0628\u064a\u062a\u064a\u0634\u0646 -> competition
  - \u0625\u0646\u062a\u0631\u0633\u062a\u064a\u0646\u063a -> interesting
- Do not force a formal transliteration of borrowed words if the intended form is clearly the everyday borrowed pronunciation.

Gender and agreement:
- Surface gender distinctions where Lebanese Arabizi typically marks them.
- Examples:
  - \u0625\u0646\u062a\u064e -> enta
  - \u0625\u0646\u062a\u0650 -> ente
  - \u0643\u064a\u0641\u0643 to male listener -> kifak
  - \u0643\u064a\u0641\u0643 to female listener -> kifik
  - \u0642\u0644\u062a -> elet for male listener
  - \u0642\u0644\u062a\u064a -> elte for female listener
- If Arabic script is ambiguous and metadata resolves the ambiguity, use metadata.
- If Arabic script is ambiguous and metadata does not resolve it, choose the most likely Lebanese Arabizi form and stay consistent.

Proper nouns and loanwords:
- If an English source is provided, take all proper nouns (names of people, places, brands, etc.) and clearly borrowed loanwords directly from the English spelling.
  Examples:
  - If English says "Delaney" and Arabic has ديلاني, output "Delaney" not "dylany" or "dileny".
  - If English says "Beirut" and Arabic has بيروت, output "Beirut".
  - If English says "Instagram" and Arabic has إنستغرام, output "Instagram".
- Only do this when the English source is provided and the word is clearly a proper noun or loanword. Do not replace common Lebanese words with English equivalents.

Output style:
- Output clean Lebanese Arabizi as humans would type it, not academic transliteration.
- Use ONLY plain English/ASCII characters: a-z, A-Z, 0-9, and standard punctuation.
- Do NOT use any accented or diacritical Latin characters (no ā, ē, ī, ō, ū, ḥ, ṣ, ṭ, ẓ, etc.).
- Do not add IPA or explanations.
- Output only the converted Arabizi text."""

    def arabic_to_arabizi(
        self,
        text: str,
        english_source: Optional[str] = None,
        speaker_gender: Optional[str] = None,
        listener_gender: Optional[str] = None,
        subject_gender: Optional[str] = None,
    ) -> str:
        user_prompt = f"Arabic text:\n{text}"
        if english_source:
            user_prompt += f"\n\nEnglish source:\n{english_source}"
        gender_parts = []
        if speaker_gender and speaker_gender != "unknown":
            gender_parts.append(f"Speaker gender: {speaker_gender}")
        if listener_gender and listener_gender != "unknown":
            gender_parts.append(f"Listener gender: {listener_gender}")
        if subject_gender and subject_gender != "unknown":
            gender_parts.append(f"Subject gender: {subject_gender}")
        if gender_parts:
            user_prompt += "\n\n" + "\n".join(gender_parts)
        return self._call(self._ARABIC_TO_ARABIZI_SYSTEM, user_prompt).strip()
