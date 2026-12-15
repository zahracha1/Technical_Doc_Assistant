import re

import requests

from src.retrieval.semantic_retriever import SemanticRetriever
from src.rag.context_builder import build_context
from src.rag.prompt_builder import build_prompt


class RAGPipeline:

    def __init__(
        self,
        retriever=None,
        model="qwen3:1.7b",
        ollama_url="http://localhost:11434/api/chat",
        top_k=5,
        temperature=0.1,
        request_timeout=400,
    ):
        """
        retriever : n'importe quel retriever exposant search(question, top_k).
                    S'il est omis, un SemanticRetriever est créé.
        """
        self.model = model
        self.ollama_url = ollama_url
        self.top_k = top_k
        self.temperature = temperature
        self.request_timeout = request_timeout

        if retriever is None:
            print("Initialisation du Semantic Retriever...")
            retriever = SemanticRetriever()

        self.retriever = retriever

    # ── Étape 1 : retrieval ─────────────────────────────────
    def retrieve(self, question, top_k=None):
        return self.retriever.search(question, top_k=top_k or self.top_k)

    # ── Étape 2 : augmentation (contexte + prompt) ──────────
    def build_messages(self, question, results):
        context = build_context(results)
        messages = build_prompt(question, context)
        return context, messages

    # ── Étape 3 : génération ────────────────────────────────
    def generate(self, messages):
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": self.temperature},
        }

        response = requests.post(
            self.ollama_url,
            json=payload,
            timeout=self.request_timeout,
        )
        response.raise_for_status()

        answer = response.json()["message"]["content"]

        # Retire un éventuel bloc de raisonnement <think>...</think> de Qwen3
        return re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()

    @staticmethod
    def format_sources(results):
        return [
            {
                "chunk_id": r.get("chunk_id"),
                "document_title": r.get("document_title"),
                "filename": r.get("metadata", {}).get("filename"),
                "score": r.get("score"),
            }
            for r in results
        ]

    # ── Pipeline complet (utilisé par run_rag_evaluation.py) ─
    def ask(self, question, top_k=None):
        if not question or not question.strip():
            raise ValueError("La question ne doit pas être vide.")

        question = question.strip()

        results = self.retrieve(question, top_k)
        _, messages = self.build_messages(question, results)
        answer = self.generate(messages)

        return {
            "question": question,
            "answer": answer,
            "sources": self.format_sources(results),
        }