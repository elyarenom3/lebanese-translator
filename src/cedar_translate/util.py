from __future__ import annotations

import re

ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


def contains_arabic(text: str) -> bool:
    return bool(ARABIC_RE.search(text))
