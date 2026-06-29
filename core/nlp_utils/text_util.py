import re
import math
import string
from typing import Dict, Any, List, Tuple, Optional
from collections import Counter, defaultdict



_PATTERNS: Dict[str, re.Pattern] = {
    "email":    re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    "url":      re.compile(r"https?://[^\s\"'<>]+"),
    "date_iso": re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    "date_nat": re.compile(
        r"\b(?:January|February|March|April|May|June|July|August|September|"
        r"October|November|December)\s+\d{1,2},?\s+\d{4}\b", re.IGNORECASE,
    ),
    "money":    re.compile(
        r"[$€£¥]\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:million|billion|k|M|B))?\b",
        re.IGNORECASE,
    ),
    "percent":  re.compile(r"\b\d+(?:\.\d+)?%"),
    "version":  re.compile(r"\bv?\d+\.\d+(?:\.\d+)*(?:-[a-z0-9]+)?\b", re.IGNORECASE),
    "phone":    re.compile(
        r"\b(?:\+\d{1,3}\s?)?(?:\(?\d{3}\)?[\s.\-]?)?\d{3}[\s.\-]?\d{4}\b"
    ),
    "id_code":  re.compile(r"\b[A-Z]{2,5}-\d{3,8}\b"),
    "acronym":  re.compile(r"\b[A-Z]{2,6}\b"),
}

_SENT_RE = re.compile(
    r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|!)\s+(?=[A-Z"])',
)

# Noun-phrase: (optional det) (adj*) noun(s)  — all capitalised words
_NP_RE = re.compile(
    r"\b(?:the|a|an|this|that|these|those|our|your|their|its)?\s?"
    r"(?:[A-Z][a-z]+\s){0,2}[A-Z][a-z]{2,}(?:\s[A-Z][a-z]{2,}){0,2}\b"
)

_STOPWORDS = frozenset({
    "the","a","an","and","or","but","in","on","at","to","for","of","with",
    "by","from","as","is","was","are","were","be","been","being","have","has",
    "had","do","does","did","will","would","could","should","may","might",
    "shall","can","this","that","these","those","it","its","he","she","they",
    "we","you","i","not","no","so","if","then","than","there","their","also",
    "which","who","whom","what","when","where","how","why","all","each","any",
    "both","more","most","other","such","into","through","during","before",
    "after","above","below","between","out","up","down","about","just","only",
    "very","too",
})


# ─────────────────────────────────────────────────────────────────────────────
#  Utility helpers  (imported by ChunkScorer)
# ─────────────────────────────────────────────────────────────────────────────

def _tokenise(text: str) -> List[str]:
    return [
        w.strip(string.punctuation).lower()
        for w in text.split()
        if w.strip(string.punctuation)
    ]


def _sentences(text: str) -> List[str]:
    parts = _SENT_RE.split(text.strip())
    return [s.strip() for s in parts if s.strip()]


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    freq  = Counter(text)
    total = len(text)
    return -sum((c / total) * math.log2(c / total) for c in freq.values())


def _entity_density(sentence: str, entity_tokens: set) -> float:
    tokens = _tokenise(sentence)
    if not tokens:
        return 0.0
    return sum(1 for t in tokens if t in entity_tokens) / len(tokens)
