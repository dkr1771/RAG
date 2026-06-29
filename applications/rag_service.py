from domain.llm import LLM
from domain.chunking import Chunker
from domain.retriever import Retriever
from domain.indexer import Indexer

class RAGService:

    def __init__(self, llm: LLM, chunker: Chunker, retriever: Retriever,indexer: Indexer):
        self.llm = llm
        self.chunker = chunker
        self.retriever = retriever
        self.indexer=indexer

    def ingest(self, text: str):
        chunks = self.chunker.split(text)
        self.indexer.index(chunks)  # temporary

    def query(self, question: str) -> str:
        docs = self.retriever.search(question)
        if not docs:
            return "No relevant info found"
        context = "\n\n".join(docs)
        prompt = f"""
        You are an AI assistant.


        Use the context below to answer the question in detail.
        Explain concepts clearly with examples


        Instructions:
        - Keep the answer clear and easy to understand
        - Use short paragraphs and bullet points
        - Avoid long explanations
        - Highlight key points using headings
        - Keep the answer concise but informative



        Context:
        {context}

        Question:
        {question}

        Answer:
        """ 

        return self.llm.generate(prompt)