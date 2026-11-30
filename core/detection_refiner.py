"""Corrections applied on top of PII_2's detections, for gaps found by probing it.

Adds: names in capitals, Indian postal addresses, UPI IDs.
Drops: durations tagged as dates, and IN_PAN hits that contain no digit.
"""
from __future__ import annotations

import re
from collections.abc import Callable

from presidio_analyzer import RecognizerResult

_NUMBER = (r"(?:\d+(?:[.,]\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|"
           r"forty|fifty|sixty|ninety)")
_UNIT = r"(?:second|sec|minute|min|hour|hr|day|week|fortnight|month|quarter|year|yr|decade)s?"
_DURATION = re.compile(
    rf"(?:(?:every|each|up|to|at|least|most|about|around|approximately|over|under|within|than|more|less|the|last|next|"
    rf"past|first|another|only|nearly|almost|older|newer|longer|shorter|fewer)\s+)*"
    rf"{_NUMBER}(?:\s*(?:-|–|to|or)\s*{_NUMBER})?[\s-]*(?:(?:working|business|calendar|full|consecutive)\s+)?{_UNIT}"
    rf"(?:\s+(?:later|earlier|before|after|long|only))?"
    rf"|(?:over\s+|in\s+|during\s+)?the\s+(?:last|next|past|previous|coming)\s+{_UNIT}", re.I)
_AGE_AFTER = re.compile(r"[\s-]*(?:old|of\s+age)\b", re.I)
_AGE_BEFORE = re.compile(r"\b(?:age|aged|ages)\b[\s:]*(?:is\s+|was\s+|about\s+)?$", re.I)

# Profile links identify a person even though plain web addresses are otherwise kept.
_PROFILE = re.compile(
    r"(?<![\w@.])(?:https?://)?(?:[a-z]{2,3}\.|www\.|m\.)?"
    r"(?:linkedin\.com/(?:in|pub|profile)|github\.com|gitlab\.com|bitbucket\.org|kaggle\.com|leetcode\.com(?:/u)?|"
    r"hackerrank\.com|codeforces\.com/profile|codechef\.com/users|geeksforgeeks\.org/user|stackoverflow\.com/users|"
    r"medium\.com|behance\.net|dribbble\.com|twitter\.com|x\.com|instagram\.com|facebook\.com|fb\.com|"
    r"threads\.net|t\.me|wa\.me|snapchat\.com/add|youtube\.com/@|orcid\.org|researchgate\.net/profile)"
    r"/?@?[A-Za-z0-9](?:[A-Za-z0-9_.%/?=&+~-]*[A-Za-z0-9_/])?", re.I)
_PROFILE_HOST_ONLY = re.compile(r"\.(?:com|org|net|me)$", re.I)

# A UPI ID has a bank handle with no dot after it, unlike an email domain.
_UPI = re.compile(r"(?<![\w.@-])[A-Za-z0-9][A-Za-z0-9._-]{1,255}@[A-Za-z][A-Za-z0-9]{1,63}(?![\w@-]|\.[A-Za-z0-9])")

_PIN = r"[1-9]\d{2}\s?\d{3}"
_ROAD = (r"(?:road|rd|street|st|lane|marg|nagar|colony|society|apartments?|apts?|residency|complex|tower|towers|"
         r"block|sector|phase|layout|cross|chowk|peth|vihar|enclave|bhavan|heights|avenue|path|gali|main)")
_DOOR = (r"(?:flat|house|h\.?\s?no|plot|door|d\.?\s?no|apartment|apt|room|shop|bungalow|villa|row\s+house|survey)"
         r"(?:\s*(?:no|number)\.?)?\s*[:#.-]?\s*(?=[A-Za-z0-9/-]{0,6}\d)[A-Za-z0-9][A-Za-z0-9/-]{0,9}")
_SEG = r"[^,\n.;:]{1,40}"
# Door number, then 1-6 comma-separated parts (which may wrap over a line), optionally a PIN code.
_ADDRESS_DOOR = re.compile(rf"\b{_DOOR}(?:\s*,\s*{_SEG}){{1,6}}?(?:(?:\s*,\s*|\s+|\s*-\s*){_PIN}\b|(?=[.;\n]|$))", re.I)
# Comma-separated parts that include a road word and end in a PIN code.
_RURAL = r"(?:village|vill|gram|post|p\.?o|taluka|tal|tehsil|mandal|dist|district)\.?"
# Village-style addresses: a rural word, then parts up to a PIN code. Abbreviation dots are allowed inside.
_ADDRESS_RURAL = re.compile(rf"\b(?:village|vill|gram|at\s+post|post|taluka|tehsil|mandal|district)\b\.?\s+[^,\n;:]{{1,40}}"
                            rf"(?:\s*,\s*(?:{_RURAL}\s*)?{_SEG}){{0,6}}?(?:\s*,\s*|\s+|\s*-\s*){_PIN}\b", re.I)
_ADDRESS_PIN = re.compile(rf"(?<![\w,])[^,\n.;:]{{0,40}}\b{_ROAD}\b[^,\n.;:]{{0,20}}(?:\s*,\s*{_SEG}){{0,4}}?"
                          rf"(?:\s*,\s*|\s+|\s*-\s*){_PIN}\b", re.I)
_PIN_LABEL = re.compile(rf"\b(?:pin|pin\s?code|postal\s?code)\b\s*[:.-]?\s*({_PIN})\b", re.I)

_CAPS_RUN = re.compile(r"\b[A-Z]{2,}(?:[ \t.]+[A-Z]+\b)+")
_LABEL_CAPS = re.compile(r"\b(?:name|patient|customer|employee|contact|participant|guardian|witness|father|mother|spouse|husband|wife|son|"
                         r"daughter|nominee|applicant|holder|signatory|doctor|mr|mrs|ms|dr|smt|shri)\b\s*[-–:.\s]\s*"
                         r"([A-Z]{2,}(?:[ \t]+[A-Z]{1,})*)\b", re.I)


def is_duration(text: str, start: int, end: int) -> bool:
    """True for "30 days" or "up to seven years", but not for an age such as "45 years old"."""
    span = text[start:end].strip()
    if not _DURATION.fullmatch(span):
        return False
    return not (_AGE_AFTER.match(text[end:end + 20]) or _AGE_BEFORE.search(text[max(0, start - 25):start])
                or re.search(r"\bold\b", span, re.I))


def _titled(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Title-case runs of capitalised words. Length never changes, so offsets stay valid."""
    runs = [m.span() for m in _CAPS_RUN.finditer(text)]
    out = list(text)
    for start, end in runs:
        out[start:end] = re.sub(r"[A-Z]+", lambda m: m.group().capitalize(), text[start:end])
    return "".join(out), runs


def refine(text: str, results: list, analyze: Callable[[str], list]) -> list:
    """Return corrected detections. analyze(text) must run the engine's own analyzer."""
    kept = [r for r in results
            if not (r.entity_type == "DATE_TIME" and is_duration(text, r.start, r.end))
            and not (r.entity_type == "IN_PAN" and not re.search(r"\d", text[r.start:r.end]))]

    titled, runs = _titled(text)
    if runs:
        for r in analyze(titled):
            if r.entity_type == "PERSON" and any(r.start < e and r.end > s for s, e in runs):
                kept.append(r)
    for m in _LABEL_CAPS.finditer(text):
        if len(m.group(1).split()) >= 2 and m.group(1).isupper():
            kept.append(RecognizerResult("PERSON", m.start(1), m.end(1), 0.6))
    for m in _PROFILE.finditer(text):
        if not _PROFILE_HOST_ONLY.search(m.group()):
            kept.append(RecognizerResult("SOCIAL_PROFILE", m.start(), m.end(), 0.95))
    for m in _UPI.finditer(text):
        kept.append(RecognizerResult("IN_UPI", m.start(), m.end(), 0.9))
    flat = text.replace("\n", " ")  # same length: an address in a PDF often wraps mid-part
    for pattern, where in ((_ADDRESS_DOOR, text), (_ADDRESS_DOOR, flat), (_ADDRESS_PIN, flat), (_ADDRESS_RURAL, flat)):
        for m in pattern.finditer(where):
            if where is flat and not re.search(rf"{_PIN}$", m.group()):
                continue  # across lines, only a closing PIN code shows where the address ends
            lead = len(m.group()) - len(m.group().lstrip())
            kept.append(RecognizerResult("IN_ADDRESS", m.start() + lead, m.end(), 0.8))
    for m in _PIN_LABEL.finditer(text):
        kept.append(RecognizerResult("IN_ADDRESS", m.start(1), m.end(1), 0.8))
    return kept
