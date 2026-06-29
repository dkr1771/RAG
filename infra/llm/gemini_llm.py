from domain.llm import LLM
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv


class GeminiLLM(LLM):
    load_dotenv()
    def __init__(self):
        self.model = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",  # ✅ fast & free tier
            temperature=0.2
        )

    def generate(self, prompt: str) -> str:
        response = self.model.invoke(prompt)
        return response.content
