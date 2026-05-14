from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class DocumentInput(BaseModel):
    id: str = Field(..., description="Unique document identifier")
    content: str = Field(..., description="Raw extracted text content")
    title: Optional[str] = Field(default=None, description="Optional document title")
    source: Optional[str] = Field(default=None, description="Optional source reference")
    language: Optional[str] = Field(default="pt-BR", description="Document language")

    @field_validator("content")
    @classmethod
    def content_must_not_be_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Document content must not be empty")
        return value.strip()


class SummaryRequest(BaseModel):
    documents: List[DocumentInput] = Field(..., min_length=1, description="List of documents")
    user_prompt: Optional[str] = Field(
        default="Resuma os documentos com foco nas principais ideias, riscos e decisoes.",
        description="Optional focus instruction from user",
    )
    max_output_tokens: Optional[int] = Field(default=700, ge=200, le=2000)


class DocumentSummary(BaseModel):
    id: str
    title: Optional[str]
    summary: str
    key_points: List[str]


class SummaryResponse(BaseModel):
    document_summaries: List[DocumentSummary]
    global_summary: str
    final_answer_to_user: str
