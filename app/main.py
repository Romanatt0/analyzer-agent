from fastapi import FastAPI

from app.routers.summaries import router as summaries_router


app = FastAPI(
    title="Document Summarization API",
    description="API para resumir varios documentos de texto com FastAPI + LangChain.",
    version="0.1.0",
)


@app.get("/health", tags=["health"])
def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


app.include_router(summaries_router)
