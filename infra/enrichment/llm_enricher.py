import json
from typing import Dict, Any

from langchain_core.prompts import PromptTemplate

from domain.enrichment import Enricher
from domain.llm import LLM  # ✅ your abstraction



ENRICHMENT_PROMPT = """
Analyze the following text and extract structured semantic information.

Return ONLY a valid JSON object.

STRICT RULES:
- Do NOT include explanation
- Do NOT include markdown (no ```json)
- Return only raw JSON
- Keys must be:
  entities, concepts, attributes, relationships, summary

  
ENTITY RULE:
- entities must be an array of objects: {{"name": "...", "type": "..."}}

relationships must be objects: {{"subject": "...", "predicate": "...", "object": "..."}}


Text:
{text}
"""


class LLMEnricher(Enricher):

    def __init__(self, llm, debug=False):   # ✅ add debug flag
        self.llm = llm.model
        self.debug = debug

        self.prompt = PromptTemplate(
            input_variables=["text"],
            template=ENRICHMENT_PROMPT
        )

        # ✅ create chain once (efficient)
        self.chain = self.prompt | self.llm


    def enrich(self, text: str):

        response = self.chain.invoke({"text": text})
        content = response.content.strip()

        # ✅ Debug print (controlled)
        if self.debug:
            print("\n🔍 ENRICHER DEBUG RAW OUTPUT:\n", content)

        # ✅ Clean Gemini output
        if content.startswith("```"):
            content = content.replace("```json", "")
            content = content.replace("```", "").strip()

        try:
            parsed = json.loads(content)

        except Exception as e:
            if self.debug:
                print("❌ ENRICHER PARSE ERROR:", e)

            parsed = {
                "entities": [],
                "concepts": [],
                "attributes": [],
                "relationships": [],
                "summary": "",
                "raw_output": content if self.debug else ""
            }

        # ✅ Optional structured debug output
        if self.debug:
            print("\n✅ ENRICHER PARSED OUTPUT:")
            print("Entities     :", parsed.get("entities", []))
            print("Concepts     :", parsed.get("concepts", []))
            print("Summary      :", parsed.get("summary", ""))

        return {
            "text": text,
            "entities": parsed.get("entities", []),
            "concepts": parsed.get("concepts", []),
            "attributes": parsed.get("attributes", []),
            "relationships": parsed.get("relationships", []),
            "summary": parsed.get("summary", "")
        }