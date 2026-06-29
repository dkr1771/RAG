import re
from typing import List, Optional
from domain.query import QueryDomain
from domain.query_processor import QueryProcessor


class RuleBasedQueryProcessor(QueryProcessor):

    def __init__(self):
        self.domain_rules = {
            "Legal": {"contract", "agreement", "liability", "clause"},
            "Healthcare": {"patient", "disease", "treatment", "diabetes", "medical","doctor","doctors"},
            "Sports": {"team", "match", "player", "score", "tournament"},
            "Media": {"film", "movie", "actor", "character"}
        }

        self.stopwords = {
            "what", "is", "are", "who", "how", "which",
            "the", "a", "an", "of", "in", "to", "for"
        }

        # ✅ precompile regex (faster)
        self.punct_pattern = re.compile(r"[^\w\s]")

    # -------------------------
    # Preprocess once ✅
    # -------------------------

    def _clean_and_tokenize(self, query: str) -> List[str]:
        query = query.lower()
        query = self.punct_pattern.sub("", query)
        return query.split()

    # -------------------------
    # Domain Detection ✅ (faster)
    # -------------------------

    def _detect_domain(self, tokens: List[str]) -> str:
        token_set = set(tokens)

        for domain, keywords in self.domain_rules.items():
            if token_set & keywords:  # ✅ fast intersection
                return domain

        return "General"

    # -------------------------
    # Concepts ✅
    # -------------------------

    def _extract_concepts(self, tokens: List[str]) -> List[str]:
        return [
            w for w in tokens
            if w not in self.stopwords and len(w) > 2
        ]

    # -------------------------
    # Entity Type ✅
    # -------------------------

    def _detect_entity_type(self, tokens: List[str]) -> Optional[str]:

        if "film" in tokens or "movie" in tokens:
            return "Film"

        if "player" in tokens:
            return "Athlete"

        if "contract" in tokens:
            return "Legal Document"

        return None

    # -------------------------
    # Intent ✅
    # -------------------------

    def _detect_intent(self, tokens: List[str]) -> str:

        if not tokens:
            return "search"

        first = tokens[0]

        if first in {"what", "which"}:
            return "information"

        if first == "how":
            return "explanation"

        if first == "who":
            return "entity_lookup"

        return "search"

    # -------------------------
    # MAIN ✅
    # -------------------------

    def process(self, query: str) -> QueryDomain:

        tokens = self._clean_and_tokenize(query)

        return QueryDomain(
            query=query,
            domain=self._detect_domain(tokens),
            concepts=self._extract_concepts(tokens),
            entity_type=self._detect_entity_type(tokens),
            intent=self._detect_intent(tokens)
        )