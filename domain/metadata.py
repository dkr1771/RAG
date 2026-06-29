# metadata_domain.py

from dataclasses import dataclass
from typing import List, Dict


@dataclass
class MetadataDomain:
    chunk_id: str

    text: str
    summary: str

    entities: List[str]
    entity_types: List[str]
    concepts: List[str]

    relationships: List[Dict[str, str]]

    domain: str
    subdomain: str   
    content_type: str

    embedding_text: str