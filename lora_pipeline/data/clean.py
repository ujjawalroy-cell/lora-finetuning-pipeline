"""Text cleaning for raw LEDGAR clauses.

LEDGAR was extracted from HTML filings, and its text carries the usual artefacts of
that process. Measured on the 60,000 training rows:

    non-breaking spaces (U+00A0)        29% of clauses   "Section\xa05-1401" -> "Section 5-1401"
    typographic quotes (U+2019, U+201C)  26% / 14%       "Exhibit “B”"      -> 'Exhibit "B"'
    a space before punctuation           12%             "thereof ."        -> "thereof."
                                                          (left where an HTML tag was removed)

Lesson from building this: a Windows terminal rendered the non-breaking spaces and
curly quotes as "�", which looked like encoding damage (U+FFFD). It was not. Inspect
the actual characters (`repr()` / `ascii()`) before writing a cleaning rule. The
U+FFFD handling below stays as a guard for other sources; LEDGAR contains none.

Cleaning matters more for fine-tuning than for prompting: whatever quirks are in the
training data, the model learns to expect (and sometimes to produce).
"""

from __future__ import annotations

import re

_REPLACEMENT = "�"

# Possessives and contractions written with a lost apostrophe: Executive�s, don�t
_APOSTROPHE = re.compile(rf"(\w){_REPLACEMENT}(s|t|re|ll|ve|d|m)\b")
_SPACE_BEFORE_CLOSER = re.compile(r"\s+([)\],.;:])")
_SPACE_AFTER_OPENER = re.compile(r"([(\[])\s+")
_WS = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = text.replace(" ", " ")  # non-breaking space
    text = text.replace("“", '"').replace("”", '"')  # typographic double quotes
    text = text.replace("‘", "'").replace("’", "'")  # typographic single quotes
    text = _APOSTROPHE.sub(r"\1'\2", text)
    text = text.replace(_REPLACEMENT, " ")  # any other replacement char was a quote or space
    text = _WS.sub(" ", text).strip()
    text = _SPACE_BEFORE_CLOSER.sub(r"\1", text)
    text = _SPACE_AFTER_OPENER.sub(r"\1", text)
    return text


def word_count(text: str) -> int:
    return len(text.split())
