"""Indian licence plate normalisation, positional OCR correction and burst voting.

Supported formats
  Standard / HSRP / commercial :  SS DD [L{0,3}] NNNN      e.g. TN37AB1234, DL1CAB1234, KA05M1234
                                  regex ^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}$
  Bharat series (BH)           :  YY BH NNNN L{1,2}       e.g. 22BH1234AB
                                  regex ^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$

OCR confusions (0/O, 1/I, 8/B, 5/S, 2/Z, 6/G, 4/A, 7/T) are fixed using the
character class expected at each position, trying every valid segmentation
and keeping the one that needs the fewest substitutions.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Optional

STANDARD_RE = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}$")
BH_RE = re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$")

STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ", "HP", "HR",
    "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR",
    "PB", "PY", "RJ", "SK", "TG", "TN", "TR", "TS", "UK", "UA", "UP", "WB",
}

TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "U": "0", "I": "1", "L": "1", "J": "1", "T": "7",
            "Z": "2", "S": "5", "B": "8", "G": "6", "A": "4", "E": "8"}
TO_ALPHA = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B"}

D, A = "D", "A"   # expected character class


@dataclass
class PlateCandidate:
    text: str                 # normalised plate (no spaces) or best raw text
    raw: str                  # OCR output
    confidence: float         # OCR confidence 0..1
    valid: bool
    kind: str = ""            # standard | bh | invalid
    corrections: int = 0

    @property
    def formatted(self) -> str:
        return format_plate(self.text)


def clean(raw: str) -> str:
    s = re.sub(r"[^A-Z0-9]", "", (raw or "").upper())
    # HSRP plates print "IND" next to the chakra hologram; OCR often reads it.
    if s.startswith("IND") and len(s) > 9:
        s = s[3:]
    elif s.endswith("IND") and len(s) > 9:
        s = s[:-3]
    return s


def _coerce(s: str, pattern: list[str]) -> tuple[Optional[str], int]:
    """Force each char to the expected class. Returns (text, corrections) or (None, _)."""
    out, fixes = [], 0
    for ch, want in zip(s, pattern):
        if want == D:
            if ch.isdigit():
                out.append(ch)
            elif ch in TO_DIGIT:
                out.append(TO_DIGIT[ch]); fixes += 1
            else:
                return None, 99
        else:
            if ch.isalpha():
                out.append(ch)
            elif ch in TO_ALPHA:
                out.append(TO_ALPHA[ch]); fixes += 1
            else:
                return None, 99
    return "".join(out), fixes


def _patterns(n: int) -> Iterable[tuple[str, list[str]]]:
    # Standard: 2 letters + 1-2 digits + 0-3 letters + 4 digits
    for dist in (2, 1):
        for series in (2, 1, 3, 0):
            if 2 + dist + series + 4 == n:
                yield "standard", [A, A] + [D] * dist + [A] * series + [D] * 4
    # BH: 2 digits + BH + 4 digits + 1-2 letters
    for tail in (2, 1):
        if 2 + 2 + 4 + tail == n:
            yield "bh", [D, D, A, A] + [D] * 4 + [A] * tail


def _score(kind: str, text: str, fixes: int) -> float:
    """Lower is better."""
    score = float(fixes)
    if kind == "standard":
        if text[:2] not in STATE_CODES:
            score += 2.5
        # two-digit districts (TN09) and 1-2 letter series are by far the most common;
        # single-digit districts / 3-letter series (DL3CAB) get a small tie-break penalty
        m = re.match(r"^[A-Z]{2}([0-9]{1,2})([A-Z]{0,3})[0-9]{4}$", text)
        if m:
            score += 0.6 * (len(m.group(1)) == 1) + 0.6 * (len(m.group(2)) == 3)
    elif kind == "bh":
        if text[2:4] != "BH":
            score += 3.0
    return score


def normalize(raw: str, confidence: float = 0.0) -> PlateCandidate:
    s = clean(raw)
    best: Optional[tuple[float, str, str, int]] = None
    # Try the full string and, if OCR added junk at the edges, trimmed windows.
    windows = [(s, 0)]
    for cut in (1, 2):
        if len(s) - cut >= 7:
            windows += [(s[cut:], cut), (s[:-cut], cut)]
    if len(s) - 2 >= 7:
        windows.append((s[1:-1], 2))
    for w, trim_pen in windows:
        for kind, pat in _patterns(len(w)):
            text, fixes = _coerce(w, pat)
            if text is None:
                continue
            if kind == "bh" and text[2:4] != "BH":
                # allow 8H / B4 style confusions on the "BH" literal
                fixed = text[:2] + "BH" + text[4:]
                fixes += sum(1 for a, b in zip(text[2:4], "BH") if a != b)
                text = fixed
            rx = STANDARD_RE if kind == "standard" else BH_RE
            if not rx.match(text):
                continue
            sc = _score(kind, text, fixes) + 1.5 * trim_pen
            if best is None or sc < best[0]:
                best = (sc, text, kind, fixes)
    if best is not None and best[0] < 6:
        _, text, kind, fixes = best
        return PlateCandidate(text, raw, float(confidence), True, kind, fixes)
    return PlateCandidate(s, raw, float(confidence), False, "invalid", 0)


def format_plate(text: str) -> str:
    """TN37AB1234 -> 'TN 37 AB 1234',  22BH1234AB -> '22 BH 1234 AB'."""
    if not text:
        return ""
    if BH_RE.match(text):
        return f"{text[:2]} BH {text[4:8]} {text[8:]}"
    m = re.match(r"^([A-Z]{2})([0-9]{1,2})([A-Z]{0,3})([0-9]{4})$", text)
    if m:
        return " ".join(p for p in m.groups() if p)
    return text


# ------------------------------------------------------------------ voting
@dataclass
class VoteResult:
    plate: str = ""
    formatted: str = ""
    confidence: float = 0.0
    valid: bool = False
    votes: int = 0
    frames: int = 0
    candidates: list[dict] = field(default_factory=list)


def vote_plates(cands: list[Optional[PlateCandidate]], allow_invalid: bool = True,
                min_length: int = 6) -> VoteResult:
    n_frames = len(cands)
    usable = [c for c in cands if c and c.text and len(c.text) >= min_length]
    res = VoteResult(frames=n_frames,
                     candidates=[{"text": c.text, "raw": c.raw, "conf": round(c.confidence, 3),
                                  "valid": c.valid} for c in usable])
    if not usable:
        return res
    pool = [c for c in usable if c.valid] or (usable if allow_invalid else [])
    if not pool:
        return res

    groups: dict[str, list[PlateCandidate]] = defaultdict(list)
    for c in pool:
        groups[c.text].append(c)
    # weight = summed confidence (agreement across frames wins over one lucky frame)
    best_text, members = max(groups.items(),
                             key=lambda kv: (sum(m.confidence for m in kv[1]), len(kv[1])))

    # No agreement at all -> character-level vote over same-length candidates
    if len(members) == 1 and len(pool) >= 3:
        lengths = Counter(len(c.text) for c in pool)
        L, cnt = lengths.most_common(1)[0]
        same = [c for c in pool if len(c.text) == L]
        if cnt >= 2:
            chars = []
            for i in range(L):
                tally: dict[str, float] = defaultdict(float)
                for c in same:
                    tally[c.text[i]] += c.confidence
                chars.append(max(tally.items(), key=lambda kv: kv[1])[0])
            merged = normalize("".join(chars), sum(c.confidence for c in same) / len(same))
            if merged.valid or not any(c.valid for c in pool):
                best_text, members = merged.text, same

    mean_conf = sum(m.confidence for m in members) / len(members)
    agree = len(members) / max(n_frames, 1)
    res.plate = best_text
    res.formatted = format_plate(best_text)
    res.valid = bool(STANDARD_RE.match(best_text) or BH_RE.match(best_text))
    res.confidence = round(min(1.0, mean_conf * (0.7 + 0.3 * agree)) * (1.0 if res.valid else 0.6), 4)
    res.votes = len(members)
    return res


def vote_label(values: list[tuple[str, float]], unknown_prefix: str = "Unknown") -> tuple[str, float]:
    """Weighted majority for vehicle type / colour. Unknown loses to any real label."""
    real = [(v, w) for v, w in values if v and not v.startswith(unknown_prefix)]
    pool = real or [(v, w) for v, w in values if v]
    if not pool:
        return "Unknown", 0.0
    tally: dict[str, float] = defaultdict(float)
    for v, w in pool:
        tally[v] += max(w, 0.01)
    label, score = max(tally.items(), key=lambda kv: kv[1])
    return label, round(score / sum(tally.values()), 3)
