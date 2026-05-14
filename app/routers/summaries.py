from fastapi import APIRouter, HTTPException

from app.schemas import SummaryRequest, SummaryResponse
from app.services.summarizer import SummarizerService


router = APIRouter(prefix="/summaries", tags=["summaries"])


@router.post("", response_model=SummaryResponse)
def create_summary(payload: SummaryRequest) -> SummaryResponse:
    try:
        service = SummarizerService()
        return service.summarize_documents(payload)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
