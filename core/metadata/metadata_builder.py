"""
Metadata Builder
────────────────
Converts an enriched dict (output of any Enricher) into a flat
metadata dict suitable for vector store insertion (e.g. Chroma).

Handles two entity shapes so it works with ALL enricher tiers:

  RuleBasedEnricher  →  entities is a NESTED DICT by type:
                         {"dates": [...], "emails": [...], "proper_nouns": [...], …}

  LLM enrichers      →  entities is a FLAT LIST of str or {"name", "type"} dicts:
                         ["Alice", "2024-01-01"] or [{"name": "Alice", "type": "PERSON"}]

Domain is taken directly from the enriched dict when present (RuleBasedEnricher
already computed it); the builder only runs its own inference as a fallback.
"""

from typing import Dict, Any, List, Tuple

from domain.metadata import MetadataDomain


# ─────────────────────────────────────────────────────────────────────────────
#  Entity type label map for the nested-dict shape
#  (maps bucket key → canonical TYPE label used in entity_types list)
# ─────────────────────────────────────────────────────────────────────────────

_BUCKET_TYPE_LABELS: Dict[str, str] = {
    "proper_nouns": "PERSON_OR_ORG",
    "dates":        "DATE",
    "emails":       "EMAIL",
    "urls":         "URL",
    "money":        "MONEY",
    "percentages":  "PERCENT",
    "versions":     "VERSION",
    "phones":       "PHONE",
    "id_codes":     "ID",
    "acronyms":     "ACRONYM",
    "noun_phrases": "NOUN_PHRASE",
}


# ─────────────────────────────────────────────────────────────────────────────
#  Fallback domain rules  (used only when enricher did not supply a domain)
# ─────────────────────────────────────────────────────────────────────────────

_FALLBACK_DOMAIN_RULES: Dict[str, List[str]] = {
    "legal":      ["contract", "agreement", "law", "court", "liability", "clause"],
    "medical":    ["patient", "treatment", "diagnosis", "disease", "medical", "clinical"],
    "financial":  ["revenue", "investment", "market", "stock", "profit", "loss"],
    "technical":  ["algorithm", "software", "system", "api", "database", "pipeline"],
    "scientific": ["hypothesis", "experiment", "variable", "correlation", "methodology"],
    "hr":         ["employee", "performance", "payroll", "recruitment", "compliance"],
}


# ─────────────────────────────────────────────────────────────────────────────
#  Normalisation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _extract_entities(enriched: Dict) -> Tuple[List[str], List[str]]:
    """
    Returns (entity_names, entity_types) from either entity shape:

    Shape A — nested dict (RuleBasedEnricher):
        {"dates": ["2024-01-01"], "emails": ["a@b.com"], "proper_nouns": ["Alice"], …}

    Shape B — flat list (LLM enrichers):
        ["Alice", "2024-01-01"]                         → type inferred as ""
        [{"name": "Alice", "type": "PERSON"}, …]        → type taken from dict
    """
    raw = enriched.get("entities", {})

    # ── Shape A: nested dict ──────────────────────────────────────────────────
    if isinstance(raw, dict):
        names:  List[str] = []
        types:  List[str] = []
        for bucket_key, items in raw.items():
            label = _BUCKET_TYPE_LABELS.get(bucket_key, bucket_key.upper())
            for item in (items or []):
                if item:
                    names.append(str(item))
                    types.append(label)
        return names, types

    # ── Shape B: flat list ────────────────────────────────────────────────────
    names, types = [], []
    for e in raw:
        if isinstance(e, dict):
            name  = e.get("name", "")
            etype = e.get("type", "")
        else:
            name  = str(e)
            etype = ""
        if name:
            names.append(name)
            types.append(etype)
    return names, types


def _extract_concepts(enriched: Dict) -> List[str]:
    """
    Accepts concepts as:
      - List[str]           (RuleBasedEnricher keyphrases)
      - List[{"name": str}] (LLM enrichers)
    Returns a deduplicated, order-preserving list of strings.
    """
    concepts: List[str] = []
    for c in enriched.get("concepts", []):
        name = c.get("name", "") if isinstance(c, dict) else str(c)
        if name:
            concepts.append(name)
    return list(dict.fromkeys(concepts))


def _extract_relationships(enriched: Dict) -> List[Dict[str, str]]:
    """
    Normalises relationship dicts — tolerates alternative key names.
    RuleBasedEnricher always returns [], so this is mainly for LLM tiers.
    """
    rels: List[Dict[str, str]] = []
    for r in enriched.get("relationships", []):
        if not isinstance(r, dict):
            continue
        rels.append({
            "subject":   r.get("subject")   or r.get("source")  or "",
            "predicate": r.get("predicate") or r.get("verb")    or r.get("type") or "",
            "object":    r.get("object")    or r.get("target")  or "",
        })
    return rels


def _serialize_relationships(relationships: List[Dict[str, str]]) -> List[str]:
    """Flatten to Chroma-safe strings: 'subject predicate object'."""
    return [
        f"{r['subject']} {r['predicate']} {r['object']}"
        for r in relationships
        if r.get("subject") and r.get("predicate") and r.get("object")
    ]


# ─────────────────────────────────────────────────────────────────────────────
#  Domain resolution
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_domains(enriched: Dict, text: str, concepts: List[str]) -> List[str]:
    """
    Use the domain already computed by the enricher when available.
    Falls back to keyword inference only if the enricher did not supply one.
    """
    enricher_domain = enriched.get("domain", "")
    if enricher_domain and enricher_domain != "general":
        # Enricher already did the work; wrap in a list for consistency
        return [enricher_domain]

    # Fallback: simple keyword scan
    combined = (text + " " + " ".join(concepts)).lower()
    words    = set(combined.split())
    matched  = [
        domain
        for domain, keywords in _FALLBACK_DOMAIN_RULES.items()
        if any(k in words for k in keywords)
    ]
    return matched or ["general"]


# ─────────────────────────────────────────────────────────────────────────────
#  Embedding text
# ─────────────────────────────────────────────────────────────────────────────

def _build_embedding_text(summary: str, entities: List[str], concepts: List[str]) -> str:
    return " ".join(filter(None, [summary, " ".join(entities), " ".join(concepts)]))


def safe_meta(value):
    if not value:
        return None
    if isinstance(value, list):
        return " | ".join(str(v) for v in value)
    return value



# ─────────────────────────────────────────────────────────────────────────────
#  Main builder
# ─────────────────────────────────────────────────────────────────────────────


def build_metadata(enriched: Dict[str, Any], chunk_id: str) -> Dict[str, Any]:
    """
    Convert an enriched dict into a flat metadata dict.
    Chroma-safe: converts lists to string and avoids empty values.
    """

    entities, entity_types = _extract_entities(enriched)
    concepts               = _extract_concepts(enriched)
    relationships          = _extract_relationships(enriched)

    text    = enriched.get("text", "")
    summary = enriched.get("summary", "")

    domains        = _resolve_domains(enriched, text, concepts)
    primary_domain = domains[0]
    subdomain      = "general"

    embedding_text = _build_embedding_text(summary, entities, concepts)

    meta = MetadataDomain(
        chunk_id=chunk_id,
        text=text,
        summary=summary,
        entities=entities,
        entity_types=entity_types,
        concepts=concepts,
        relationships=relationships,
        domain=primary_domain,
        subdomain=subdomain,
        content_type="general_text",
        embedding_text=embedding_text,
    )

    # ✅ Serialize relationships
    serialized_relationships = _serialize_relationships(meta.relationships)

    # ✅ Final flattened result
    result: Dict[str, Any] = {
        "chunk_id":       meta.chunk_id,
        "text":           meta.text,
        "summary":        meta.summary,

        # ✅ Chroma-safe fields
        "entities":       safe_meta(meta.entities),
        "entity_types":   safe_meta(meta.entity_types),
        "concepts":       safe_meta(meta.concepts),
        "relationships":  safe_meta(serialized_relationships),
        "domains":        safe_meta(domains),

        "domain":         primary_domain,
        "subdomain":      subdomain,

        "content_type":   meta.content_type,
        "embedding_text": meta.embedding_text,
    }

    # ✅ Bonus fields
    if "quality_signals" in enriched:
        result["quality_signals"] = enriched["quality_signals"]

    if "domain_scores" in enriched:
        result["domain_scores"] = enriched["domain_scores"]

    if "enricher" in enriched:
        result["enricher"] = enriched["enricher"]

    return result



