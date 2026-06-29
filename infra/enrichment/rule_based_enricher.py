"""
Rule-Based Enricher
-------------------
Deterministic, zero-dependency metadata extraction.
Implements the Enricher ABC as the guaranteed base layer
of the hybrid RAG ingestion pipeline.

Techniques used:
  - Regex entity extraction (dates, emails, URLs, money, versions, IDs)
  - Capitalisation heuristics for proper noun / named entity detection
  - YAKE-style statistical keyphrase extraction (co-occurrence + position)
  - POS-style noun-phrase chunking via lightweight regex grammar
  - Domain inference via curated keyword taxonomies
  - Sentence boundary detection for summary candidate selection
  - Shannon entropy as a text quality signal
  - Entity-density scoring for best-sentence summary selection
"""

import re
import math
import string
from collections import Counter, defaultdict
from typing import Dict, Any, List, Tuple, Optional
from core.nlp_utils.text_util import _sentences,_shannon_entropy,_SENT_RE,_STOPWORDS,_PATTERNS,_tokenise,_NP_RE,_entity_density
from domain.enrichment import Enricher


# ─────────────────────────────────────────────────────────────────────────────
#  Domain taxonomy  (extend freely)
# ─────────────────────────────────────────────────────────────────────────────

DOMAIN_TAXONOMY: Dict[str, List[str]] = {
    "legal": [
        "agreement", "contract", "clause", "liability", "plaintiff", "defendant",
        "jurisdiction", "arbitration", "indemnity", "covenant", "statute", "hereby",
        "whereas", "notwithstanding", "pursuant", "breach", "remedy", "injunction",
    ],
    "medical": [
        "patient", "diagnosis", "treatment", "symptom", "clinical", "dosage",
        "medication", "therapy", "prognosis", "pathology", "surgery", "physician",
        "contraindication", "adverse", "protocol", "trial", "placebo", "efficacy",
    ],
    "financial": [
        "revenue", "equity", "debt", "asset", "liability", "earnings", "dividend",
        "portfolio", "interest rate", "inflation", "fiscal", "audit", "balance sheet",
        "cash flow", "derivative", "hedge", "ipo", "valuation", "amortisation",
    ],
    "technical": [
        "algorithm", "latency", "throughput", "bandwidth", "api", "endpoint",
        "database", "schema", "architecture", "deployment", "container", "kubernetes",
        "function", "parameter", "exception", "module", "library", "framework",
        "cache", "index", "query", "pipeline", "microservice", "scalability",
    ],
    "scientific": [
        "hypothesis", "experiment", "observation", "variable", "correlation",
        "regression", "statistical", "sample", "control group", "methodology",
        "peer-reviewed", "findings", "analysis", "measure", "coefficient",
    ],
    "hr": [
        "employee", "performance", "onboarding", "payroll", "compensation", "policy",
        "leave", "appraisal", "recruitment", "talent", "workforce", "benefits",
        "termination", "grievance", "compliance",
    ],
}


# ─────────────────────────────────────────────────────────────────────────────
#  Regex patterns
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
#  YAKE-lite: statistical keyphrase extraction
# ─────────────────────────────────────────────────────────────────────────────

def _extract_keyphrases(
    text: str,
    top_n: int = 10,
    max_ngram: int = 3,
) -> List[Tuple[str, float]]:
    """
    Lightweight keyphrase extraction.

    Score factors (lower = more important):
      - Normalised term frequency
      - First-occurrence position (earlier = lower score)
      - Stopword contamination (penalised)
      - Capitalisation bonus
      - N-gram length bonus (longer phrases are more specific)
    """
    tokens = _tokenise(text)
    if not tokens:
        return []

    n      = len(tokens)
    tf     = Counter(tokens)
    max_tf = max(tf.values()) or 1

    first_pos: Dict[str, float] = {}
    for i, tok in enumerate(tokens):
        if tok not in first_pos:
            first_pos[tok] = i / n

    cap_tokens = {
        w.strip(string.punctuation).lower()
        for w in text.split()
        if w.strip(string.punctuation)
        and w.strip(string.punctuation)[0].isupper()
        and w.strip(string.punctuation).lower() not in _STOPWORDS
    }

    candidates: Dict[str, float] = {}
    for size in range(1, max_ngram + 1):
        for i in range(n - size + 1):
            gram = tokens[i: i + size]
            if gram[0] in _STOPWORDS or gram[-1] in _STOPWORDS:
                continue
            if sum(1 for g in gram if g in _STOPWORDS) / size > 0.5:
                continue

            phrase     = " ".join(gram)
            freq_score = 1 - (tf.get(gram[0], 1) / max_tf)
            pos_score  = first_pos.get(gram[0], 1.0)
            cap_bonus  = -0.15 if any(g in cap_tokens for g in gram) else 0.0
            len_bonus  = -0.05 * (size - 1)

            score = (freq_score + pos_score) / 2 + cap_bonus + len_bonus
            candidates[phrase] = min(candidates.get(phrase, score), score)

    return sorted(candidates.items(), key=lambda x: x[1])[:top_n]


# ─────────────────────────────────────────────────────────────────────────────
#  Rule-Based Enricher
# ─────────────────────────────────────────────────────────────────────────────

class RuleBasedEnricher(Enricher):
    """
    Deterministic, zero-LLM metadata enricher.

    Always runs for every chunk. Provides a guaranteed metadata
    floor so the pipeline never produces empty records.

    Output schema
    ─────────────
    {
        "text":            str,                  # original chunk text
        "summary":         str,
        "entities": {
            "proper_nouns":  List[str],
            "dates":         List[str],
            "emails":        List[str],
            "urls":          List[str],
            "money":         List[str],
            "percentages":   List[str],
            "versions":      List[str],
            "phones":        List[str],
            "id_codes":      List[str],
            "acronyms":      List[str],
            "noun_phrases":  List[str],
        },
        "concepts":        List[str],
        "relationships":   [],                   # rule-based produces none
        "domain":          str,
        "domain_scores":   Dict[str, int],
        "quality_signals": {
            "char_count":      int,
            "word_count":      int,
            "sentence_count":  int,
            "entropy":         float,
            "lexical_density": float,
            "avg_word_len":    float,
            "has_structure":   bool,
        },
        "enricher": "rule_based",
    }
    """

    def __init__(
        self,
        keyphrase_top_n:       int = 10,
        keyphrase_max_ngram:   int = 3,
        summary_max_sentences: int = 2,
        domain_taxonomy: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        self.keyphrase_top_n       = keyphrase_top_n
        self.keyphrase_max_ngram   = keyphrase_max_ngram
        self.summary_max_sentences = summary_max_sentences
        self._taxonomy = domain_taxonomy or DOMAIN_TAXONOMY

        self._domain_map: Dict[str, List[str]] = defaultdict(list)
        for domain, keywords in self._taxonomy.items():
            for kw in keywords:
                self._domain_map[kw.lower()].append(domain)

    # ── Public API ────────────────────────────────────────────────────────────

    def enrich(self, text: str) -> Dict[str, Any]:
        if not text or not text.strip():
            return self._empty_result()

        text     = text.strip()
        entities = self._extract_entities(text)
        concepts = self._extract_concepts(text)
        domain, domain_scores = self._infer_domain(text)
        summary  = self._build_summary(text, entities)
        quality  = self._quality_signals(text)

        # ✅ ✅ FIX START
        flat_entities = []
        entity_types = []

        for key, values in entities.items():
            for v in values:
                if v:
                    flat_entities.append(v)
                    entity_types.append(key)
        # ✅ ✅ FIX END

        result = {
            "text": text,
            "summary": summary,
            "entities": flat_entities,
            "entity_types": entity_types,
            "concepts": concepts,
            "relationships": [],
            "domain": domain,

        }

        self._validate_output(result)
        return result

    # ── Entity extraction ─────────────────────────────────────────────────────

    def _extract_entities(self, text: str) -> Dict[str, List[str]]:
        def _unique(items: List[str]) -> List[str]:
            seen: set = set()
            return [x for x in items if not (x in seen or seen.add(x))]  # type: ignore

        emails   = _unique(_PATTERNS["email"].findall(text))
        urls     = _unique(_PATTERNS["url"].findall(text))
        dates    = _unique(
            _PATTERNS["date_iso"].findall(text)
            + _PATTERNS["date_nat"].findall(text)
        )
        money    = _unique(_PATTERNS["money"].findall(text))
        percents = _unique(_PATTERNS["percent"].findall(text))
        versions = _unique(_PATTERNS["version"].findall(text))
        phones   = _unique(_PATTERNS["phone"].findall(text))
        id_codes = _unique(_PATTERNS["id_code"].findall(text))
        acronyms = _unique(_PATTERNS["acronym"].findall(text))

        # Capitalisation heuristic: mid-sentence capitalised words = proper nouns
        proper_nouns: List[str] = []
        for sent in _sentences(text):
            for i, word in enumerate(sent.split()):
                clean = word.strip(string.punctuation)
                if (
                    i > 0
                    and clean
                    and clean[0].isupper()
                    and clean.lower() not in _STOPWORDS
                    and len(clean) > 1
                    and not _PATTERNS["acronym"].fullmatch(clean)
                ):
                    proper_nouns.append(clean)

        noun_phrases = _unique(
            [
                m.group().strip()
                for m in _NP_RE.finditer(text)
                if len(m.group().strip().split()) >= 2
            ]
        )

        return {
            "proper_nouns": _unique(proper_nouns)[:20],
            "dates":        dates,
            "emails":       emails,
            "urls":         urls,
            "money":        money,
            "percentages":  percents,
            "versions":     versions,
            "phones":       phones,
            "id_codes":     id_codes,
            "acronyms":     acronyms[:15],
            "noun_phrases": noun_phrases[:15],
        }

    # ── Keyphrase / concept extraction ───────────────────────────────────────

    def _extract_concepts(self, text: str) -> List[str]:
        phrases = _extract_keyphrases(
            text,
            top_n=self.keyphrase_top_n,
            max_ngram=self.keyphrase_max_ngram,
        )
        return [p for p, _ in phrases]

    # ── Domain inference ──────────────────────────────────────────────────────

    def _infer_domain(self, text: str) -> Tuple[str, Dict[str, int]]:
        tokens  = _tokenise(text)
        bigrams = [" ".join(tokens[i:i+2]) for i in range(len(tokens) - 1)]

        scores: Dict[str, int] = defaultdict(int)
        for gram in tokens + bigrams:
            for domain in self._domain_map.get(gram, []):
                scores[domain] += 1

        if not scores:
            return "general", {}

        top = max(scores, key=lambda d: scores[d])
        return top, dict(scores)

    # ── Summary building ──────────────────────────────────────────────────────

    def _build_summary(self, text: str, entities: Dict[str, List[str]]) -> str:
        sents = _sentences(text)
        if not sents:
            return text[:200].strip() + ("…" if len(text) > 200 else "")
        if len(sents) == 1:
            return sents[0]

        # Flatten all entity values into a token set for density scoring
        entity_tokens = {
            tok
            for bucket in entities.values()
            for entity in bucket
            for tok in entity.lower().split()
        }

        scored = [
            (
                sent,
                _entity_density(sent, entity_tokens) + 0.05 * (1 / (i + 1)),
            )
            for i, sent in enumerate(sents)
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        top = [s for s, _ in scored[: self.summary_max_sentences]]

        order = {s: i for i, s in enumerate(sents)}
        top.sort(key=lambda s: order.get(s, 999))
        return " ".join(top)

    # ── Quality signals ───────────────────────────────────────────────────────

    def _quality_signals(self, text: str) -> Dict[str, Any]:
        tokens = _tokenise(text)
        words  = text.split()
        sents  = _sentences(text)

        word_count     = len(words)
        content_tokens = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
        unique_content = set(content_tokens)

        lexical_density = (
            len(unique_content) / len(content_tokens) if content_tokens else 0.0
        )
        avg_word_len = (
            sum(len(w.strip(string.punctuation)) for w in words) / word_count
            if word_count else 0.0
        )
        has_structure = bool(
            re.search(r"^\s*[-*•]\s",    text, re.MULTILINE)
            or re.search(r"^\s*#{1,3}\s", text, re.MULTILINE)
            or re.search(r"```",          text)
            or re.search(r"^\s*\d+\.\s",  text, re.MULTILINE)
        )

        return {
            "char_count":      len(text),
            "word_count":      word_count,
            "sentence_count":  max(len(sents), 1),
            "entropy":         round(_shannon_entropy(text), 4),
            "lexical_density": round(lexical_density, 4),
            "avg_word_len":    round(avg_word_len, 4),
            "has_structure":   has_structure,
        }

    # ── Empty result ──────────────────────────────────────────────────────────

    @staticmethod
    def _empty_result() -> Dict[str, Any]:
        return {
            "text":    "",
            "summary": "",
            "entities": {
                "proper_nouns": [], "dates": [], "emails": [], "urls": [],
                "money": [], "percentages": [], "versions": [], "phones": [],
                "id_codes": [], "acronyms": [], "noun_phrases": [],
            },
            "concepts":        [],
            "relationships":   [],
            "domain":          "general",
            "domain_scores":   {},
            "quality_signals": {
                "char_count": 0, "word_count": 0, "sentence_count": 0,
                "entropy": 0.0, "lexical_density": 0.0,
                "avg_word_len": 0.0, "has_structure": False,
            },
            "enricher": "rule_based",
        }


