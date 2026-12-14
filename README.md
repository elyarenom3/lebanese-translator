# Translator

A full-stack repo for English ↔ Lebanese Arabic translation with OpenAI normalization / gender-adjustment passes, and Lebanese Arabizi transliteration.

## Pipeline

### English -> Lebanese Arabic script -> Lebanese Arabizi

1. Prefix the English input with `L ` and send it through `guymorlan/levanti_translate_en_ar`.
2. Send the Arabic-script output through a small OpenAI post-edit pass that only makes minimal gender-relevant adjustments when speaker or subject gender is supplied.
3. Output the adjusted Lebanese Arabic script.
4. Send that Arabic script through the transliteration engine to get Lebanese Arabizi.
5. If the transliterator has a near-tie between gendered Arabizi endings such as `ik` and `ak`, use the provided gender hints to break the tie.

### Lebanese Arabizi / Arabic script -> English

1. If the input is transliterated Lebanese, convert it to Arabic script with the transliteration engine.
2. Pass the Arabic script through a small OpenAI normalization pass to make only minor spelling corrections while preserving the wording and dialect as much as possible.
3. Send the normalized Arabic text through `guymorlan/levanti_translate_ar_en`.
4. Output English.

## Models

- `guymorlan/levanti_translate_en_ar`
- `guymorlan/levanti_translate_ar_en`
- OpenAI model for the lightweight post-editing steps

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Then edit `.env` and set:

- `OPENAI_API_KEY`
- optionally `OPENAI_MODEL`
- optionally transliteration lexicon paths if you want to train the converter from your own Excel / JSONL data

## Run

```bash
uvicorn cedar_translate.server:app --reload --app-dir src
```

Open:

```text
http://127.0.0.1:8000
```

## Optional transliteration lexicon bootstrapping

If you have an Excel or JSONL dataset with `arabizi` and `arabic` columns / keys, you can export a reusable lexicon:

```bash
python scripts/build_translit_lexicon.py   --input your_dataset.xlsx   --format excel   --arabizi-col arabizi   --arabic-col arabic   --output translit_lexicon.json
```

or

```bash
python scripts/build_translit_lexicon.py   --input your_dataset.jsonl   --format jsonl   --arabizi-key arabizi   --arabic-key arabic   --output translit_lexicon.json
```

Then point `.env` at it with `TRANSLIT_LEXICON_JSON`.

## Notes

- The OpenAI pass is intentionally conservative. It is instructed to keep edits minimal.
- If gender is not supplied, the app guesses when needed.
