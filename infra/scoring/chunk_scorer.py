"""
Chunk Scorer — Decision Layer
──────────────────────────────
Evaluates a text chunk and produces a ScoreResult that decides
which enrichment path to take:

    ROUTE_RULE_BASED   →  lightweight, deterministic only
    ROUTE_LLM_LITE     →  small/fast LLM model (medium-value chunks)
    ROUTE_LLM_FULL     →  full LLM enrichment (high-value chunks)

Scoring dimensions
──────────────────
1. Information density     – Shannon entropy of characters
2. Lexical richness        – unique content-words / total content-words
3. Entity signal           – fast regex pre-scan for typed entity count
4. Semantic markers        – presence of claim / assertion / causal language
5. Structural richness     – headings, bullets, code blocks
6. Length adequacy         – too short or too long both reduce value
7. Domain specificity      – keyword hits against domain taxonomies
8. Boilerplate penalty     – common low-value patterns (copyright, headers…)
"""

import re
import math
import string
from typing import Dict, Any, Optional

# ScoreResult and Scorer live in domain.scoring — single source of truth
from domain.scoring import Scorer, ScoreResult


from infra.enrichment.rule_based_enricher import  DOMAIN_TAXONOMY

from core.nlp_utils.text_util import _tokenise,_STOPWORDS,_shannon_entropy,_PATTERNS



# ─────────────────────────────────────────────────────────────────────────────
#  Routing constants
# ─────────────────────────────────────────────────────────────────────────────

ROUTE_RULE_BASED = "rule_based"   # score < LOW_THRESHOLD
ROUTE_LLM_LITE   = "llm_lite"    # LOW_THRESHOLD <= score < HIGH_THRESHOLD
ROUTE_LLM_FULL   = "llm_full"    # score >= HIGH_THRESHOLD

DEFAULT_LOW_THRESHOLD  = 0.35
DEFAULT_HIGH_THRESHOLD = 0.65


# ─────────────────────────────────────────────────────────────────────────────
#  Boilerplate patterns  (penalised heavily)
# ─────────────────────────────────────────────────────────────────────────────

_BOILERPLATE_PATTERNS = [
    re.compile(r"all rights reserved", re.IGNORECASE),
    re.compile(r"copyright\s+\©?\s*\d{4}", re.IGNORECASE),
    re.compile(r"page\s+\d+\s+of\s+\d+", re.IGNORECASE),
    re.compile(r"table\s+of\s+contents?", re.IGNORECASE),
    re.compile(r"^\s*\d+\s*$", re.MULTILINE),
    re.compile(r"confidential|proprietary", re.IGNORECASE),
    re.compile(r"this\s+document\s+is\s+for\s+internal", re.IGNORECASE),
    re.compile(r"^\s*(header|footer|watermark)\s*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"click\s+here|see\s+appendix|refer\s+to", re.IGNORECASE),
]

# Semantic claim / assertion indicators
_CLAIM_PATTERNS = [
    re.compile(r"\b(because|therefore|thus|hence|consequently|as a result)\b", re.IGNORECASE),
    re.compile(r"\b(shows?|demonstrates?|indicates?|suggests?|proves?|reveals?)\b", re.IGNORECASE),
    re.compile(r"\b(however|although|despite|whereas|in contrast|on the other hand)\b", re.IGNORECASE),
    re.compile(r"\b(importantly|significantly|notably|critically|primarily)\b", re.IGNORECASE),
    re.compile(r"\b(increase|decrease|improve|reduce|enhance|optimis|optimiz)\w*\b", re.IGNORECASE),
    re.compile(r"\b(define[sd]?|means?|refers?\s+to|is\s+described\s+as)\b", re.IGNORECASE),
]


# ─────────────────────────────────────────────────────────────────────────────
#  ChunkScorer
# ─────────────────────────────────────────────────────────────────────────────

class ChunkScorer(Scorer):
    """
    Scores a text chunk across multiple dimensions and routes it
    to the appropriate enrichment tier.

    Inherits from Scorer (ABC) and returns ScoreResult — the single
    shared contract from domain.scoring.

    NOTE: ChunkScore (the old dataclass) has been removed. ChunkScorer
    IS the scorer; ScoreResult IS the output.  Do not conflate them.

    Default weights (sum to 1.0)
    ─────────────────────────────
    entropy          0.20
    lexical_richness 0.15
    entity_signal    0.20
    claim_density    0.15
    structural       0.10
    length           0.10
    domain           0.10
    """

    DEFAULT_WEIGHTS: Dict[str, float] = {
        "entropy":          0.20,
        "lexical_richness": 0.15,
        "entity_signal":    0.20,
        "claim_density":    0.15,
        "structural":       0.10,
        "length":           0.10,
        "domain":           0.10,
    }

    def __init__(
        self,
        low_threshold:   float = DEFAULT_LOW_THRESHOLD,
        high_threshold:  float = DEFAULT_HIGH_THRESHOLD,
        weights:         Optional[Dict[str, float]] = None,
        ideal_min_words: int = 40,
        ideal_max_words: int = 400,
    ) -> None:
        self.low_threshold   = low_threshold
        self.high_threshold  = high_threshold
        self.weights         = weights or self.DEFAULT_WEIGHTS.copy()
        self.ideal_min_words = ideal_min_words
        self.ideal_max_words = ideal_max_words

        # Normalise weights so they always sum to 1
        total = sum(self.weights.values())
        if abs(total - 1.0) > 1e-6:
            self.weights = {k: v / total for k, v in self.weights.items()}

        # Pre-compute flat domain keyword set
        self._domain_keywords = {
            kw.lower()
            for keywords in DOMAIN_TAXONOMY.values()
            for kw in keywords
        }

    # ── Public API (satisfies Scorer ABC) ────────────────────────────────────

    def score(self, text: str) -> ScoreResult:
        """
        Score a single text chunk.

        Args:
            text: raw chunk text

        Returns:
            ScoreResult with score, route, sub_scores, metadata
        """
        if not text or not text.strip():
            return ScoreResult(
                score=0.0,
                route=ROUTE_RULE_BASED,
                sub_scores={},
                metadata={"signals": {"empty": "chunk is empty"}},
            )

        text   = text.strip()
        tokens = _tokenise(text)
        words  = text.split()

        sub_scores: Dict[str, float] = {
            "entropy":          self._score_entropy(text),
            "lexical_richness": self._score_lexical_richness(tokens),
            "entity_signal":    self._score_entity_signal(text),
            "claim_density":    self._score_claim_density(text),
            "structural":       self._score_structural(text),
            "length":           self._score_length(len(words)),
            "domain":           self._score_domain(tokens),
        }

        # Weighted composite
        raw_score = sum(
            sub_scores[dim] * self.weights.get(dim, 0.0)
            for dim in sub_scores
        )

        # Boilerplate penalty
        boilerplate_hits = sum(
            1 for p in _BOILERPLATE_PATTERNS if p.search(text)
        )
        penalty     = min(boilerplate_hits * 0.12, 0.40)
        final_score = max(0.0, min(1.0, raw_score - penalty))

        # Route decision
        if final_score >= self.high_threshold:
            route = ROUTE_LLM_FULL
        elif final_score >= self.low_threshold:
            route = ROUTE_LLM_LITE
        else:
            route = ROUTE_RULE_BASED

        # Build signals BEFORE constructing the result (was dead code before)
        signals = self._build_signals(text, sub_scores, boilerplate_hits, penalty)

        return ScoreResult(
            score=round(final_score, 4),
            route=route,
            sub_scores={k: round(v, 4) for k, v in sub_scores.items()},
            metadata={
                "word_count":       len(words),
                "boilerplate_hits": boilerplate_hits,
                "penalty_applied":  round(penalty, 4),
                "signals":          signals,
            },
        )

    def score_batch(self, chunks: list) -> list:
        """Score a list of text chunks. Returns list of ScoreResult."""
        return [self.score(chunk) for chunk in chunks]

    # ── Dimension scorers ─────────────────────────────────────────────────────

    def _score_entropy(self, text: str) -> float:
        entropy = _shannon_entropy(text)
        return max(0.0, min(1.0, (entropy - 2.0) / 3.0))

    def _score_lexical_richness(self, tokens: list) -> float:
        content = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
        if not content:
            return 0.0
        unique  = len(set(content))
        total   = len(content)
        guiraud = unique / math.sqrt(total)
        return min(1.0, guiraud / 15.0)

    def _score_entity_signal(self, text: str) -> float:
        weights_by_type = {
            "money":    2,
            "date_iso": 1,
            "date_nat": 1,
            "email":    1,
            "url":      1,
            "version":  1,
            "id_code":  2,
            "phone":    1,
            "percent":  1,
            "acronym":  0,
        }
        hit_count = 0
        for ptype, pat in _PATTERNS.items():
            matches = pat.findall(text)
            if matches:
                hit_count += weights_by_type.get(ptype, 1) * min(len(matches), 3)
        return min(1.0, hit_count / 10.0)

    def _score_claim_density(self, text: str) -> float:
        total_patterns = len(_CLAIM_PATTERNS)
        hits           = sum(1 for p in _CLAIM_PATTERNS if p.search(text))
        word_count     = len(text.split())
        length_factor  = min(1.0, word_count / 30.0)
        return (hits / total_patterns) * length_factor

    def _score_structural(self, text: str) -> float:
        score = 0.0
        if re.search(r"^\s*[-*•]\s", text, re.MULTILINE):  score += 0.3
        if re.search(r"^\s*#{1,3}\s", text, re.MULTILINE): score += 0.3
        if re.search(r"```", text):                          score += 0.4
        if re.search(r"^\s*\d+\.\s", text, re.MULTILINE):  score += 0.2
        if re.search(r"\|.*\|.*\|", text):                  score += 0.3
        return min(1.0, score)

    def _score_length(self, word_count: int) -> float:
        lo = self.ideal_min_words
        hi = self.ideal_max_words
        if word_count < lo:
            return word_count / lo
        elif word_count <= hi:
            return 1.0
        else:
            overage = word_count - hi
            return max(0.2, 1.0 - (overage / hi) * 0.5)

    def _score_domain(self, tokens: list) -> float:
        bigrams = [
            tokens[i] + " " + tokens[i + 1]
            for i in range(len(tokens) - 1)
        ]
        hits = sum(
            1 for gram in tokens + bigrams
            if gram in self._domain_keywords
        )
        return min(1.0, hits / 5.0)

    # ── Signal explanations ───────────────────────────────────────────────────

    def _build_signals(
        self,
        text: str,
        sub_scores: Dict[str, float],
        boilerplate_hits: int,
        penalty: float,
    ) -> Dict[str, str]:
        signals: Dict[str, str] = {}

        if sub_scores["entropy"] < 0.3:
            signals["entropy"] = "Low entropy — text may be repetitive or near-empty"
        elif sub_scores["entropy"] > 0.7:
            signals["entropy"] = "High entropy — information-dense text"

        if sub_scores["lexical_richness"] > 0.6:
            signals["vocabulary"] = "Rich vocabulary — diverse content terms"
        elif sub_scores["lexical_richness"] < 0.2:
            signals["vocabulary"] = "Low lexical diversity — possibly boilerplate"

        if sub_scores["entity_signal"] > 0.5:
            signals["entities"] = "Strong entity presence (dates, amounts, IDs detected)"

        if sub_scores["claim_density"] > 0.5:
            signals["claims"] = "Contains causal / argumentative language"

        if sub_scores["structural"] > 0.3:
            signals["structure"] = "Structured content detected (lists / code / tables)"

        if boilerplate_hits:
            signals["boilerplate"] = (
                f"{boilerplate_hits} boilerplate pattern(s) detected — "
                f"penalty {penalty:.2f} applied"
            )

        return signals


# ─────────────────────────────────────────────────────────────────────────────
#  Convenience function
# ─────────────────────────────────────────────────────────────────────────────

def score_chunk(
    text: str,
    low_threshold:  float = DEFAULT_LOW_THRESHOLD,
    high_threshold: float = DEFAULT_HIGH_THRESHOLD,
) -> ScoreResult:
    return ChunkScorer(
        low_threshold=low_threshold,
        high_threshold=high_threshold,
    ).score(text)


