from abc import ABC, abstractmethod
from typing import Dict, Any


class Enricher(ABC):
    """
    Generic interface for enrichment.
    Converts raw text into a structured semantic representation that is
    compatible with build_metadata() in infra.metadata.metadata_builder.

    Every concrete Enricher MUST return a dict with at minimum:

        {
            "text":          str,           # original or cleaned input text
            "summary":       str,           # one-sentence or short summary
            "entities":      list,          # list of str or {"name": ..., "type": ...}
            "concepts":      list,          # list of str or {"name": ...}
            "relationships": list,          # list of {"subject", "predicate", "object"}
        }

    Optional keys (ignored by metadata builder if absent):
        "keywords", "language", "sentiment", "topics", …
    """

    # Keys that build_metadata() depends on — validated at runtime
    REQUIRED_KEYS = {"text", "summary", "entities", "concepts", "relationships"}

    @abstractmethod
    def enrich(self, text: str) -> Dict[str, Any]:
        """
        Enrich input text with structured knowledge.

        Args:
            text: raw text chunk

        Returns:
            Dict[str, Any] conforming to the schema above.
        """

    # ------------------------------------------------------------------
    # Shared validation helper (call from concrete implementations)
    # ------------------------------------------------------------------

    def _validate_output(self, result: Dict[str, Any]) -> None:
        """
        Raise ValueError if required keys are missing or wrong type.
        Concrete enrichers should call this at the end of enrich().
        """
        missing = self.REQUIRED_KEYS - result.keys()
        if missing:
            raise ValueError(
                f"{self.__class__.__name__}.enrich() is missing required "
                f"output keys: {missing}"
            )
        for list_key in ("entities", "concepts", "relationships"):
            if not isinstance(result.get(list_key), list):
                raise TypeError(
                    f"{self.__class__.__name__}.enrich(): '{list_key}' must be a list, "
                    f"got {type(result.get(list_key)).__name__}"
                )
