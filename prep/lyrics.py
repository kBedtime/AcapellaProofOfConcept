"""Lyric parsing and normalization shared by align.py and split.py.

Lyric conventions (kept as-is in training text, ACE-Step reads them natively):
  [Section]      section header on its own line, e.g. [Verse], [Chorus]
  (words)        adlibs / background vocals, sung, so they ARE aligned
  *snort*        nonverbal sound, not alignable, normalized to a fixed spelling
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

SECTION_RE = re.compile(r"^\s*\[([^\]]+)\]\s*$")
NONVERBAL_RE = re.compile(r"\*([^*\n]+)\*")

# One spelling per nonverbal sound so the model sees a consistent token.
NONVERBAL_CANON = {
    "snort": "snort", "snorts": "snort",
    "cough": "cough", "coughs": "cough",
    "laugh": "laugh", "laughs": "laugh", "laughing": "laugh",
}


def canon_nonverbal(m: re.Match) -> str:
    word = m.group(1).strip().lower()
    return f"*{NONVERBAL_CANON.get(word, word)}*"


@dataclass
class Line:
    idx: int                 # index among lyric (non-header) lines
    text: str                # normalized display text, written to training lyrics
    section: str | None      # e.g. "[Verse]"
    words: list[str] = field(default_factory=list)  # alignment words; "*" = wildcard


# How numbers in the lyrics are said, used only for alignment (the training
# lyrics keep the original text). Keys match a whole token, case-insensitive,
# after trailing punctuation is stripped.
SPOKEN = {
    "954": "nine five four", "v2": "v two", "3am": "three a m",
    "2015": "twenty fifteen", "ps2": "p s two", ".4": "forty", ".40": "forty",
    ".50": "fifty", "808": "eight oh eight", "go3": "go three", "40's": "forties",
    "40": "forty", "m5": "m five", ".49's": "forty nines", "99": "ninety nine",
}
DIGIT_WORDS = "zero one two three four five six seven eight nine".split()


def spoken(token: str) -> str:
    key = token.lower().strip(",.!?;:\"()").lstrip() if not token.startswith(".") else token.lower().rstrip(",!?;:\"()")
    if key in SPOKEN:
        return SPOKEN[key]
    if any(c.isdigit() for c in key):
        # unknown number: say it digit by digit, keep any letters
        return " ".join(DIGIT_WORDS[int(c)] if c.isdigit() else c for c in key if c.isalnum())
    return token


def align_words(text: str, charset: set[str]) -> list[str]:
    """Words fed to the aligner. Nonverbals removed; parentheses dropped but their
    contents kept (adlibs are sung); numbers spelled out as they're said."""
    t = NONVERBAL_RE.sub(" ", text)
    t = re.sub(r"[()]", " ", t)
    t = " ".join(spoken(tok) for tok in t.split())
    t = unicodedata.normalize("NFKD", t)
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = t.lower().replace("’", "'")
    t = re.sub(r"[—–\-/]", " ", t)
    out = []
    for raw in t.split():
        w = "".join(c for c in raw if c in charset and c != "-").strip("'")
        if w:
            out.append(w)
    return out


def parse_lyrics(raw: str, charset: set[str]) -> list[Line]:
    lines: list[Line] = []
    section = None
    for row in raw.splitlines():
        row = row.strip()
        if not row:
            continue
        m = SECTION_RE.match(row)
        if m:
            section = f"[{m.group(1).strip()}]"
            continue
        text = NONVERBAL_RE.sub(canon_nonverbal, row)
        text = re.sub(r"\s+", " ", text)
        lines.append(Line(idx=len(lines), text=text, section=section,
                          words=align_words(text, charset)))
    return lines


AGGR_TAG_RE = re.compile(r"^\[Aggressive (-?\d(?:\.\d)?)\]\s*")


def aggr_tag(score: float) -> str:
    """Inline per-line tag, e.g. "[Aggressive 0.6]". Same format at inference."""
    return f"[Aggressive {score + 0.0:.1f}]"


def render_lyrics(lines: list[dict], tags: dict[int, float] | None = None) -> str:
    """Training lyric text for a clip: section header repeated at the top of the
    clip and inserted whenever the section changes. Lines in `tags` (line idx ->
    aggressiveness) get an inline "[Aggressive x]" prefix."""
    tags = tags or {}
    out, cur = [], object()
    for ln in lines:
        if ln["section"] != cur:
            cur = ln["section"]
            if cur:
                if out:
                    out.append("")
                out.append(cur)
        prefix = f"{aggr_tag(tags[ln['idx']])} " if ln["idx"] in tags else ""
        out.append(prefix + ln["text"])
    return "\n".join(out) + "\n"
