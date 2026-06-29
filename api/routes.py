from fastapi import APIRouter, UploadFile, File
from api.schemas import QueryRequest, QueryResponse

from applications.rag_service import RAGService
from infra.llm.dummy_llm import SimpleLLM
from infra.chunking.langchain_chunker import LangChainChunker
from infra.retriever.vector_retriever import VectorRetriever


# ✅ Initialize components (simple DI)
llm = SimpleLLM()
chunker = LangChainChunker()
retriever = VectorRetriever()

rag_service = RAGService(llm, chunker, retriever)


router = APIRouter()


@router.get("/health")
async def health():
    return {"status": "ok"}


# ✅ Upload document → now integrates with RAG pipeline
@router.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    content = await file.read()

    try:
        # assuming text file for now
        text = content.decode("utf-8")
    except Exception:
        return {"error": "Only text files supported for now"}

    # ✅ Send to RAG ingestion
    rag_service.ingest(text)

    return {
        "filename": file.filename,
        "message": "Document ingested successfully ✅"
    }


# ✅ Query API → now uses RAGService
@router.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):

    answer = rag_service.query(req.query)

    return QueryResponse(
        answer=answer
    )