"""
Metadata-driven rule-based query processor.

Learns vocabulary from chunk metadata (domain, concepts, entities, etc.)
so query processing aligns with indexed data.

Implements QueryProcessor.process(query) contract.
"""

from __future__ import annotations
import re
import json
from collections import defaultdict, Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Iterable


# ---------------------------------------------------------------------------
# Query Domain Object
# ---------------------------------------------------------------------------

@dataclass
class QueryDomain:
    query: str
    domain: str
    concepts: List[str]
    entity_type: Optional[str]
    intent: str

    domains: List[str] = field(default_factory=list)
    subdomain: Optional[str] = None
    entities: List[str] = field(default_factory=list)
    entity_types: List[str] = field(default_factory=list)
    content_type: str = "query"
    embedding_text: str = ""
    domain_scores: Dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Processor
# ---------------------------------------------------------------------------

_PUNCT = re.compile(r"[^\w\s]")
_WS = re.compile(r"\s+")


class MetadataRuleBasedQueryProcessor:

    STOPWORDS = {
        "what", "is", "are", "was", "were", "who", "whom", "whose", "how",
        "which", "why", "when", "where", "the", "a", "an", "of", "in", "on",
        "to", "for", "and", "or", "with", "by", "from", "as", "at", "it",
        "this", "that", "these", "those", "do", "does", "did", "can", "could",
        "should", "would", "will", "be", "been", "being", "i", "we", "you",
        "they", "he", "she", "about", "into", "used", "use",
    }

    SEED_DOMAIN_LEXICON: Dict[str, Set[str]] = {
        "legal": {"contract", "agreement", "liability", "clause"},
        "healthcare": {"patient", "disease", "treatment", "medical", "doctor", "healthcare"},
        "sports": {"team", "match", "player", "score"},
        "media": {"film", "movie", "actor", "character"},
        "technology": {"ai", "ml", "software", "algorithm", "model"},
    }

    SEED_ENTITY_TYPES: Dict[str, str] = {
        "film": "Film",
        "movie": "Film",
        "player": "Athlete",
        "contract": "Legal Document",
        "patient": "Person",
    }

    MAX_NGRAM = 3

    # ------------------------------------------------------------------

    def __init__(
        self,
        chunks: Optional[Iterable[dict]] = None,
        seed_domain_lexicon: Optional[Dict[str, Set[str]]] = None,
    ):

        self._phrase_domain: Dict[str, Counter] = defaultdict(Counter)
        self._entity_types: Dict[str, Set[str]] = defaultdict(set)
        self._surface: Dict[str, str] = {}
        self._domain_subdomain: Dict[str, Counter] = defaultdict(Counter)
        self._known_lengths: Set[int] = {1}

        # Seed lexicon
        lex = seed_domain_lexicon or self.SEED_DOMAIN_LEXICON

        for domain, words in lex.items():
            for w in words:
                self._register(w, domain=domain.lower(), count=1)

        for surf, etype in self.SEED_ENTITY_TYPES.items():
            self._entity_types[surf].add(etype)
            self._surface.setdefault(surf, surf)

        if chunks:
            self.index_chunks(chunks)

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index_chunks(self, chunks: Iterable[dict]):

        for ch in chunks:
            domains = self._chunk_domains(ch)
            subdomain = ch.get("subdomain")

            for d in domains:
                if subdomain:
                    self._domain_subdomain[d][subdomain] += 1

            for concept in ch.get("concepts", []):
                for d in domains:
                    self._register(concept, domain=d, count=1)

            entities = ch.get("entities", [])
            etypes = ch.get("entity_types", [])

            for i, ent in enumerate(entities):
                for d in domains:
                    self._register(ent, domain=d, count=1)

                key = self._norm(ent)
                if key and i < len(etypes):
                    self._entity_types[key].add(etypes[i])

        return self

    def index_from_json(self, path: str):
        with open(path) as f:
            data = json.load(f)

        if isinstance(data, dict):
            data = [data]

        return self.index_chunks(data)

    # ------------------------------------------------------------------

    @staticmethod
    def _chunk_domains(ch: dict) -> List[str]:
        ds = list(ch.get("domains") or [])

        if ch.get("domain"):
            ds.append(ch["domain"])

        ds = [d.lower() for d in ds if d]

        specific = [d for d in dict.fromkeys(ds) if d != "general"]
        return specific or (["general"] if ds else [])

    def _register(self, phrase: str, domain: str, count: int):
        key = self._norm(phrase)
        if not key:
            return

        self._phrase_domain[key][domain] += count
        self._surface.setdefault(key, phrase.strip())
        self._known_lengths.add(len(key.split()))

    # ------------------------------------------------------------------
    # Text helpers
    # ------------------------------------------------------------------

    def _norm(self, text: str) -> str:
        text = _PUNCT.sub(" ", text.lower())
        return _WS.sub(" ", text).strip()

    def _tokens(self, query: str) -> List[str]:
        return self._norm(query).split()

    def _ngrams(self, tokens: List[str]) -> List[str]:
        grams = []
        n = min(self.MAX_NGRAM, max(self._known_lengths))

        for size in range(n, 0, -1):
            for i in range(len(tokens) - size + 1):
                grams.append(" ".join(tokens[i:i + size]))

        return grams

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def _match_phrases(self, tokens: List[str]):
        matched = []
        entities = []

        for gram in self._ngrams(tokens):
            if gram in self._phrase_domain:
                matched.append(gram)
            if gram in self._entity_types:
                entities.append(gram)

        return matched, entities

    @staticmethod
    def _deduplicate(items: List[str]) -> List[str]:
        seen = set()
        result = []
        for x in items:
            key = x.lower()
            if key not in seen:
                seen.add(key)
                result.append(x)
        return result

    @staticmethod
    def _normalize_entity_type(etype: str) -> str:
        return etype.strip().lower().title()

 
    def _score_domains(self, phrases: List[str]) -> Counter:
        scores = Counter()

        for p in phrases:
            dom_counts = self._phrase_domain.get(p)

            if not dom_counts:
                continue

            total = sum(dom_counts.values())

            for d, c in dom_counts.items():
                # ✅ slightly stronger weighting
                scores[d] += (c / total) * 1.2

        return scores



    def _detect_concepts(self, tokens: List[str], matched: List[str]) -> List[str]:
        concepts = matched + [
            t for t in tokens
            if t not in self.STOPWORDS and len(t) > 2
        ]
        return self._deduplicate(concepts)



    def _detect_entities(self, entity_phrases: List[str]):
        entities = []
        types = []

        for p in entity_phrases:
            surface = self._surface.get(p, p)
            entities.append(surface)

            for et in self._entity_types.get(p, []):
                norm_type = self._normalize_entity_type(et)
                if norm_type not in types:
                    types.append(norm_type)

        return self._deduplicate(entities), types


    def _detect_intent(self, tokens: List[str]) -> str:
        if not tokens:
            return "search"

        if tokens[0] == "how":
            return "explanation"
        if tokens[0] == "what":
            return "information"

        return "search"

    # ------------------------------------------------------------------
    # MAIN
    # ------------------------------------------------------------------

    def process(self, query: str) -> QueryDomain:

        tokens = self._tokens(query)

        matched, entity_phrases = self._match_phrases(tokens)
        scores = self._score_domains(matched)

        if scores:
            best_domain = scores.most_common(1)[0][0]
        else:
            best_domain = "general"

        concepts = self._detect_concepts(tokens, matched)
        entities, entity_types = self._detect_entities(entity_phrases)
        
        embedding_parts = self._deduplicate([query] + concepts + entities)
        

        return QueryDomain(
            query=query,
            domain=best_domain,
            domains=[best_domain],
            concepts=concepts,
            entities=entities,
            entity_types=entity_types,
            entity_type=entity_types[0] if entity_types else None,
            intent=self._detect_intent(tokens),
            embedding_text = " ".join(embedding_parts),
            domain_scores=dict(scores),
        )