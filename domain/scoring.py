from abc import ABC, abstractmethod
from typing import Dict, Any





class Scorer(ABC):
    """
    Abstract base class for all scorers.
    Defines the contract for scoring chunks.
    """

    @abstractmethod
    def score(self, text: str) -> ScoreResult:
        """Score a single chunk"""



class ScoreResult:
    """
    Standard output contract for all scorers.

    Attributes
    ----------
    score       Weighted composite in [0, 1].
    route       One of ROUTE_RULE_BASED / ROUTE_LLM_LITE / ROUTE_LLM_FULL.
    sub_scores  Individual dimension scores, each in [0, 1].
    metadata    Supplementary data (word_count, boilerplate_hits, signals, …).
    """

    def __init__(
        self,
        score: float,
        route: str,
        sub_scores: Dict[str, float],
        metadata: Dict[str, Any],
    ) -> None:
        self.score = score
        self.route = route
        self.sub_scores = sub_scores
        self.metadata = metadata

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def needs_llm(self) -> bool:
        """True when the chunk should be sent to any LLM tier."""
        return self.route != "rule_based"

    def is_full_llm(self) -> bool:
        """True only for the highest-value tier."""
        return self.route == "llm_full"

    @property
    def signals(self) -> Dict[str, str]:
        """Shortcut to the human-readable signal dict stored in metadata."""
        return self.metadata.get("signals", {})