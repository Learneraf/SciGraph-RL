"""Shared baseline implementations (B1 Flat Text RAG, B2 Late-Fusion Multimodal RAG, B3 Prompt ReAct)."""

from .b1_text_rag import FlatTextRAGBaseline
from .b2_late_fusion import StaticMultimodalLateFusionBaseline
from .b3_react_agent import PromptReActGraphAgent
from .llm_client import OpenAICompatibleChatClient

__all__ = [
    "FlatTextRAGBaseline",
    "OpenAICompatibleChatClient",
    "PromptReActGraphAgent",
    "StaticMultimodalLateFusionBaseline",
]
