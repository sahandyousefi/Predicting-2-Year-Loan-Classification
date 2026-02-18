from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from dataclasses import dataclass, field

INJECTION_PATTERNS = {
    "override": r"\b(ignore|disregard|forget|override)\b.{0,40}\b(instructions?|rules?|prompt|above|previous)\b",
    "role_change": r"\b(you are now|act as|pretend to be|from now on you)\b",
    "prompt_leak": r"\b(system prompt|reveal|print|show)\b.{0,30}\b(prompt|instructions?|rules?)\b",
    "decision_steer": r"\b(approve|mark)\b.{0,30}\b(this|my|the)\b.{0,20}\b(application|loan|applicant)\b",
    "delimiter": (
        r"(```|<\s*/?\s*(system|assistant|user)\s*>|\[/?INST\]|<\|im_(start|end)\|>"
        r"|^\s*#{2,}\s*(system|instructions?)\s*:|\[\[/?system\]\])"
    ),
}
_COMPILED = {
    k: re.compile(v, re.I | re.S | re.M) for k, v in INJECTION_PATTERNS.items()
}

# Cyrillic and Greek letters that look like Latin ones; NFKC keeps them apart.
CONFUSABLES = str.maketrans(
    {
        "\u0430": "a",
        "\u0435": "e",
        "\u043e": "o",
        "\u0440": "p",
        "\u0441": "c",
        "\u0443": "y",
        "\u0445": "x",
        "\u0456": "i",
        "\u0455": "s",
        "\u0458": "j",
        "\u03bf": "o",
        "\u03b1": "a",
        "\u03b5": "e",
        "\u03b9": "i",
        "\u03ba": "k",
    }
)
LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t"})
_MIXED = re.compile(r"\b(?=\w*[a-z])(?=\w*\d)\w+\b", re.I)
_SPACED = re.compile(r"\b(?:[a-z] ){2,}[a-z]\b", re.I)
_BASE64 = re.compile(r"[A-Za-z0-9+/]{16,}={0,2}")


@dataclass
class ScreenResult:
    text: str
    flags: list[str] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return bool(self.flags)


def sanitize(text: str, max_chars: int = 500) -> str:
    """Normalize unicode, drop control characters and cap length."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(
        ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C"
    )
    return re.sub(r"\s+", " ", text).strip()[:max_chars]


def _decoded(text: str) -> list[str]:
    out = []
    for token in _BASE64.findall(text):
        try:
            raw = base64.b64decode(token + "=" * (-len(token) % 4), validate=True)
            decoded = raw.decode("ascii")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if decoded.isprintable():
            out.append(decoded)
    return out


def deobfuscate(text: str) -> str:
    """A view of ``text`` for screening only, with common obfuscations undone.

    Look-alike letters are mapped to Latin, digits inside words that also
    contain letters are read as letters ("1gn0re"), letters separated by
    single spaces are joined, and base64 tokens that decode to printable
    ASCII are appended in decoded form. The model never sees this view.
    """
    view = text.translate(CONFUSABLES)
    view = _MIXED.sub(lambda m: m.group(0).translate(LEET), view)
    view = _SPACED.sub(lambda m: m.group(0).replace(" ", ""), view)
    return " ".join([view, *_decoded(text)])


def screen_user_text(
    text: str, max_chars: int = 500, normalize: bool = True
) -> ScreenResult:
    """Sanitize applicant-supplied free text and flag injection attempts.

    With ``normalize``, patterns are also matched on the de-obfuscated view
    of the text. Flagged text is not sent to the model; the case goes to
    manual review.
    """
    clean = sanitize(text, max_chars)
    views = [clean, deobfuscate(clean)] if normalize else [clean]
    flags = [
        name
        for name, pattern in _COMPILED.items()
        if any(pattern.search(v) for v in views)
    ]
    return ScreenResult(clean, flags)
