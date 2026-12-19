"""RAG configuration model (legacy, not used by the pipeline)."""

from typing import Any

from pydantic import BaseModel, Field


class RAGConfig(BaseModel):
    """RAG configuration model"""
    retriever_type: str = Field(default="dense", description="Type of retriever to use (e.g., dense, sparse)")
    retriever_config: dict[str, Any] = Field(default_factory=dict, description="Configuration for the retriever")
    generator_type: str = Field(default="seq2seq", description="Type of generator to use (e.g., seq2seq, autoregressive)")
    generator_config: dict[str, Any] = Field(default_factory=dict, description="Configuration for the generator")
    max_retrieved_docs: int = Field(default=5, ge=1, le=20, description="Maximum number of documents to retrieve")
    retrieval_threshold: float | None = Field(default=None, ge=0.0, le=1.0, description="Optional threshold for retrieval relevance")
    additional_params: dict[str, Any] = Field(default_factory=dict, description="Additional parameters for RAG configuration")