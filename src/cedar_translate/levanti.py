from __future__ import annotations

from pathlib import Path

from .config import settings

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"


class LevantiTranslator:
    def __init__(self) -> None:
        self._en_ar_tokenizer = None
        self._en_ar_model = None
        self._ar_en_tokenizer = None
        self._ar_en_model = None
        self._torch = None
        self._device = None

    def _resolve_device(self):
        import torch
        if settings.torch_device != "auto":
            return settings.torch_device
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _load_en_ar(self):
        if self._en_ar_model is not None:
            return
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self._torch = torch
        self._device = self._resolve_device()
        model_path = str(MODELS_DIR / settings.en_ar_model)
        self._en_ar_tokenizer = AutoTokenizer.from_pretrained(model_path, src_lang="eng_Latn", tgt_lang="arb_Arab")
        self._en_ar_model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
        self._en_ar_model.eval().to(self._device)

    def _load_ar_en(self):
        if self._ar_en_model is not None:
            return
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self._torch = torch
        self._device = self._resolve_device()
        model_path = str(MODELS_DIR / settings.ar_en_model)
        self._ar_en_tokenizer = AutoTokenizer.from_pretrained(model_path, src_lang="arb_Arab", tgt_lang="eng_Latn")
        self._ar_en_model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
        self._ar_en_model.eval().to(self._device)

    def english_to_lebanese(self, text: str, max_new_tokens: int = 128, num_beams: int = 4) -> str:
        self._load_en_ar()
        batch = self._en_ar_tokenizer(text.strip(), return_tensors="pt", truncation=True)
        batch = {k: v.to(self._device) for k, v in batch.items()}
        tgt_lang_id = self._en_ar_tokenizer.convert_tokens_to_ids("arb_Arab")
        with self._torch.no_grad():
            out = self._en_ar_model.generate(**batch, forced_bos_token_id=tgt_lang_id, max_new_tokens=max_new_tokens, num_beams=num_beams)
        return self._en_ar_tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()

    def lebanese_to_english(self, text: str, max_new_tokens: int = 128, num_beams: int = 4) -> str:
        self._load_ar_en()
        batch = self._ar_en_tokenizer(text.strip(), return_tensors="pt", truncation=True)
        batch = {k: v.to(self._device) for k, v in batch.items()}
        tgt_lang_id = self._ar_en_tokenizer.convert_tokens_to_ids("eng_Latn")
        with self._torch.no_grad():
            out = self._ar_en_model.generate(**batch, forced_bos_token_id=tgt_lang_id, max_new_tokens=max_new_tokens, num_beams=num_beams)
        return self._ar_en_tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()
