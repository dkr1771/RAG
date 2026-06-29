from dataclasses import dataclass
from typing import List, Optional


@dataclass
class QueryDomain:
    """
    Represents structured understanding of a user query.
    """

    # Raw query
    query: str

    # Extracted semantics
    domain: str
    concepts: List[str]

    # Optional enrichments
    entity_type: Optional[str] = None
    intent: Optional[str] = None