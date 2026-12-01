"""The languages the pattern recognizers know: their vocabulary and detection.

Pure Python, no model. `routellm.redact.recognizers` re-exports every
public name here.
"""

import re
from collections.abc import Iterable

__all__ = ["LANGUAGES", "detect_language", "languages_for"]

#: Languages the recognizers know the formats of.
LANGUAGES: frozenset[str] = frozenset({"fr", "en"})


def _check_language(language: str) -> None:
    if language not in LANGUAGES:
        raise ValueError(f"unsupported language {language!r}; expected one of {sorted(LANGUAGES)}")


_MONTHS = {
    "fr": {
        "janvier": 1,
        "février": 2,
        "fevrier": 2,
        "mars": 3,
        "avril": 4,
        "mai": 5,
        "juin": 6,
        "juillet": 7,
        "août": 8,
        "aout": 8,
        "septembre": 9,
        "octobre": 10,
        "novembre": 11,
        "décembre": 12,
        "decembre": 12,
    },
    "en": {
        "january": 1,
        "february": 2,
        "march": 3,
        "april": 4,
        "may": 5,
        "june": 6,
        "july": 7,
        "august": 8,
        "september": 9,
        "october": 10,
        "november": 11,
        "december": 12,
        "jan": 1,
        "feb": 2,
        "mar": 3,
        "apr": 4,
        "jun": 6,
        "jul": 7,
        "aug": 8,
        "sep": 9,
        "sept": 9,
        "oct": 10,
        "nov": 11,
        "dec": 12,
    },
}


# -- language detection ------------------------------------------------

_FR_WORDS = frozenset(
    "le la les un une des du de au aux et est sont je tu il elle nous vous ils elles ce cette ces "
    "mon ma mes ton ta tes sa ses notre nos votre vos leur leurs qui que quoi dont où ou mais donc "
    "car ne pas pour avec sans dans sur sous par chez très aussi bien comme être avoir fait faire "
    "peut pouvez voulez voici voilà merci bonjour bonsoir salut oui non svp quand comment pourquoi "
    "avez ont suis êtes sommes c'est qu'il qu'elle j'ai j'habite m'appelle dû dossier fichier "
    "réunion prévue demandés demandé veuillez cordialement".split()
)
_EN_WORDS = frozenset(
    "the a an and is are was were be been am i you he she it we they this that these those my your "
    "his her its our their who what which where when why how but or so because not no yes for with "
    "without in on at by from of to into about as than then there here have has had do does "
    "did can "
    "could will would should may might must please thanks thank hello hi dear regards live name "
    "tell me us them if just also very file documents asked scheduled meeting".split()
)
# Words that exist in both languages (`on`, `a`, `me`, `son`, `plus`).
_SHARED = frozenset({"a", "on", "me", "son", "plus", "an", "as", "do", "pas", "ma", "des", "ton"})
_EN_ONLY = _EN_WORDS - _SHARED
_FR_ONLY = _FR_WORDS - _SHARED
_WORD = re.compile(r"[A-Za-zÀ-ÿ]+(?:['\u2019][A-Za-zÀ-ÿ]+)?")
_FR_ELISION = re.compile(r"\b(?:[jltdnsmc]|qu|jusqu|lorsqu|puisqu)['\u2019]\w", re.I)
_EN_CONTRACTION = re.compile(r"\w(?:n['\u2019]t|['\u2019](?:ll|re|ve|m|d))\b|\w['\u2019]s\b", re.I)
_FR_ACCENT = re.compile("[éèêëàâçùûôîïœ]", re.I)
#: Evidence (in word hits) at which a one-sided result is fully confident.
_FULL_EVIDENCE = 5.0


def detect_language(text: str) -> tuple[str, float]:
    """Guess whether `text` is French or English: `(lang, confidence)`.

    Pure Python, no model: counts stop-words, elisions (`j'ai`, `l'été`),
    contractions (`don't`) and French diacritics. Confidence is in 0..1
    and grows with both how one-sided the evidence is and how much of it
    there is, so a short text, a name, a number or a mixed text scores
    low. With no evidence at all the result is `("en", 0.0)`: read the
    confidence, not the language, before trusting it.
    """
    fr = en = 0.0
    for m in _WORD.finditer(text):
        w = m.group().lower().replace("\u2019", "'")
        if w in _FR_ONLY:
            fr += 1
        elif w in _EN_ONLY:
            en += 1
    fr += len(_FR_ELISION.findall(text))
    en += len(_EN_CONTRACTION.findall(text))
    fr += min(len(_FR_ACCENT.findall(text)), 3) * 0.5
    total = fr + en
    if total == 0:
        return "en", 0.0
    lang = "fr" if fr > en else "en"
    margin = abs(fr - en) / total
    return lang, round(margin * min(1.0, total / _FULL_EVIDENCE), 4)


def languages_for(
    text: str, languages: Iterable[str], min_confidence: float = 0.7
) -> tuple[str, ...]:
    """Languages to analyse `text` under: the detected one, or all of them.

    Fails safe: below `min_confidence`, or when the detected language is
    not among `languages`, every configured language is returned, since
    over-detecting is the safe side. Order of `languages` is kept.
    """
    langs = tuple(languages)
    lang, confidence = detect_language(text)
    if confidence >= min_confidence and lang in langs:
        return (lang,)
    return langs
