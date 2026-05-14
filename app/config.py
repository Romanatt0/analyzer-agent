from functools import lru_cache
from os import getenv

from dotenv import load_dotenv
from pydantic import BaseModel, Field


load_dotenv()


class Settings(BaseModel):
    openai_api_key: str = Field(default_factory=lambda: getenv("OPENAI_API_KEY", ""))
    model_name: str = Field(default_factory=lambda: getenv("MODEL_NAME", "gpt-4o-mini"))
    chunk_size: int = Field(default_factory=lambda: int(getenv("CHUNK_SIZE", "1200")))
    chunk_overlap: int = Field(default_factory=lambda: int(getenv("CHUNK_OVERLAP", "150")))
    max_documents: int = Field(default_factory=lambda: int(getenv("MAX_DOCUMENTS", "20")))
    max_content_length: int = Field(default_factory=lambda: int(getenv("MAX_CONTENT_LENGTH", "40000")))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
