from fastapi import FastAPI
from api.routes import router
from dotenv import load_dotenv

load_dotenv()
app = FastAPI(
    title="Doc Intelligence API",
    version="1.0.0"
)

app.include_router(router, prefix="/api")


@app.get("/")
async def root():
    return {"message": "Doc Intelligence Service Running 🚀"}
