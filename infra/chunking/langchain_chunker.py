from domain.chunking import Chunker
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List
from nltk.tokenize import sent_tokenize


class LangChainChunker(Chunker):

    def __init__(
        self,
        chunk_size: int = 275,
        chunk_overlap: int = 50,
        min_sentences: int = 2,
        max_sentences: int = 4
    ):
        self.chunk_size = chunk_size
        self.min_sentences = min_sentences
        self.max_sentences = max_sentences

        # ✅ Fallback splitter (ONLY for oversized sentences)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )

    def split(self, text: str) -> List[str]:
        """

        1. Paragraph split
        2. Sentence tokenization (NLTK)
        3. Sentence-safe chunk building
        4. Min/max sentence control
        5. Oversized sentence handling (no break issues)
        6. Optional topic-aware splitting
        """

        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks = []

        for para in paragraphs:
            sentences = sent_tokenize(para)

            current_chunk = ""
            sentence_count = 0

            for sent in sentences:
                sent = sent.strip()

                # ✅ STEP 1: Handle oversized sentence (CRITICAL FIX)
                if len(sent) > self.chunk_size:
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                        current_chunk = ""
                        sentence_count = 0

                    sub_chunks = self.splitter.split_text(sent)
                    chunks.extend([s.strip() for s in sub_chunks if s.strip()])
                    continue

                # ✅ STEP 2: Topic boundary split (optional but recommended)
                topic_starters = ("In the", "In ", "The ", "Despite", "However")

                if (
                    any(sent.startswith(t) for t in topic_starters)
                    and sentence_count >= self.min_sentences
                ):
                    chunks.append(current_chunk.strip())
                    current_chunk = sent
                    sentence_count = 1
                    continue

                # ✅ STEP 3: Normal chunk building
                if (
                    len(current_chunk) + len(sent) <= self.chunk_size
                    and sentence_count < self.max_sentences
                ):
                    if current_chunk:
                        current_chunk += " " + sent
                    else:
                        current_chunk = sent

                    sentence_count += 1
                else:
                    if sentence_count < self.min_sentences:
                        current_chunk += " " + sent
                        sentence_count += 1
                    else:
                        chunks.append(current_chunk.strip())
                        current_chunk = sent
                        sentence_count = 1

            # ✅ Final flush
            if current_chunk:
                chunks.append(current_chunk.strip())

        # ✅ Cleanup
        return [chunk for chunk in chunks if chunk.strip()]