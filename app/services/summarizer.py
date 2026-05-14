from typing import Dict, List

from fastapi import HTTPException
from langchain.prompts import ChatPromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

from app.config import get_settings
from app.schemas import DocumentInput, DocumentSummary, SummaryRequest, SummaryResponse


class SummarizerService:
    def __init__(self) -> None:
        self.settings = get_settings()
        if not self.settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured")

        self.llm = ChatOpenAI(
            model=self.settings.model_name,
            api_key=self.settings.openai_api_key,
            temperature=0.2,
        )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )

        self.chunk_summary_chain = self._build_chunk_summary_chain()
        self.document_reduce_chain = self._build_document_reduce_chain()
        self.global_summary_chain = self._build_global_summary_chain()

    def _build_chunk_summary_chain(self):
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Voce resume trechos de documentos em portugues brasileiro. Seja objetivo e fiel ao texto.",
                ),
                (
                    "human",
                    "Contexto do usuario: {user_prompt}\n\nTrecho:\n{chunk}\n\n"
                    "Retorne um resumo curto em 3 a 5 frases.",
                ),
            ]
        )
        return prompt | self.llm | StrOutputParser()

    def _build_document_reduce_chain(self):
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Voce consolida resumos parciais em um resumo unico do documento.",
                ),
                (
                    "human",
                    "Documento: {title}\n\nResumos parciais:\n{partial_summaries}\n\n"
                    "Retorne no formato:\n"
                    "Resumo: <texto objetivo em ate 8 linhas>\n"
                    "Pontos-chave:\n- <ponto 1>\n- <ponto 2>\n- <ponto 3>",
                ),
            ]
        )
        return prompt | self.llm | StrOutputParser()

    def _build_global_summary_chain(self):
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Voce atua como analista e sintetiza varios documentos com clareza.",
                ),
                (
                    "human",
                    "Instrucao do usuario: {user_prompt}\n\n"
                    "Resumos dos documentos:\n{document_summaries}\n\n"
                    "Retorne no formato:\n"
                    "Resumo Global: <texto objetivo com os principais temas>\n\n"
                    "Resposta Final ao Usuario: <resposta direta com contexto e recomendacoes praticas>",
                ),
            ]
        )
        return prompt | self.llm | StrOutputParser()

    def summarize_documents(self, request: SummaryRequest) -> SummaryResponse:
        self._validate_limits(request.documents)

        document_summaries: List[DocumentSummary] = []
        reduced_payload: List[str] = []

        for doc in request.documents:
            doc_summary = self._summarize_single_document(doc, request.user_prompt or "")
            document_summaries.append(doc_summary)
            reduced_payload.append(
                f"Documento {doc.id} ({doc.title or 'Sem titulo'}):\n"
                f"Resumo: {doc_summary.summary}\n"
                f"Pontos-chave: {'; '.join(doc_summary.key_points)}"
            )

        global_result = self.global_summary_chain.invoke(
            {
                "user_prompt": request.user_prompt or "Resuma os documentos de forma objetiva.",
                "document_summaries": "\n\n".join(reduced_payload),
            }
        )

        parsed_global = self._parse_global_result(global_result)

        return SummaryResponse(
            document_summaries=document_summaries,
            global_summary=parsed_global["global_summary"],
            final_answer_to_user=parsed_global["final_answer_to_user"],
        )

    def _validate_limits(self, documents: List[DocumentInput]) -> None:
        if len(documents) > self.settings.max_documents:
            raise HTTPException(
                status_code=422,
                detail=f"Maximum number of documents is {self.settings.max_documents}",
            )

        for doc in documents:
            if len(doc.content) > self.settings.max_content_length:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Document '{doc.id}' exceeds max content length "
                        f"({self.settings.max_content_length} characters)"
                    ),
                )

    def _summarize_single_document(self, doc: DocumentInput, user_prompt: str) -> DocumentSummary:
        chunks = self.splitter.split_text(doc.content)
        if not chunks:
            raise HTTPException(status_code=422, detail=f"Document '{doc.id}' has no valid content")

        partial_summaries = [
            self.chunk_summary_chain.invoke(
                {
                    "user_prompt": user_prompt,
                    "chunk": chunk,
                }
            )
            for chunk in chunks
        ]

        reduced = self.document_reduce_chain.invoke(
            {
                "title": doc.title or f"Documento {doc.id}",
                "partial_summaries": "\n\n".join(partial_summaries),
            }
        )
        summary_data = self._parse_document_reduce_result(reduced)

        return DocumentSummary(
            id=doc.id,
            title=doc.title,
            summary=summary_data["summary"],
            key_points=summary_data["key_points"],
        )

    @staticmethod
    def _parse_document_reduce_result(raw_text: str) -> Dict[str, List[str] | str]:
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        summary = ""
        key_points: List[str] = []
        key_points_mode = False

        for line in lines:
            if line.lower().startswith("resumo:"):
                summary = line.split(":", 1)[1].strip()
                key_points_mode = False
                continue
            if line.lower().startswith("pontos-chave") or line.lower().startswith("pontos chave"):
                key_points_mode = True
                continue

            if key_points_mode and line.startswith("-"):
                key_points.append(line[1:].strip())
            elif not summary:
                summary = line

        if not key_points:
            key_points = ["Nao foi possivel extrair pontos-chave estruturados."]

        return {
            "summary": summary or "Resumo nao estruturado retornado pelo modelo.",
            "key_points": key_points[:6],
        }

    @staticmethod
    def _parse_global_result(raw_text: str) -> Dict[str, str]:
        global_summary = ""
        final_answer = ""

        for line in [part.strip() for part in raw_text.splitlines() if part.strip()]:
            lowered = line.lower()
            if lowered.startswith("resumo global:"):
                global_summary = line.split(":", 1)[1].strip()
            elif lowered.startswith("resposta final ao usuario:"):
                final_answer = line.split(":", 1)[1].strip()

        if not global_summary:
            global_summary = raw_text.strip()
        if not final_answer:
            final_answer = raw_text.strip()

        return {
            "global_summary": global_summary,
            "final_answer_to_user": final_answer,
        }
