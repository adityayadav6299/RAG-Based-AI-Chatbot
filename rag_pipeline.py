import re
import faiss
import numpy as np
from google import genai
from google.genai import types
from pypdf import PdfReader
from typing import List, Tuple


class RAGPipeline:
    """
    RAG Pipeline using google-genai >= 0.8 (new SDK syntax)
    Gemini embeddings + FAISS vector search + Gemini 1.5 Flash generation
    """

    CHUNK_SIZE = 800
    CHUNK_OVERLAP = 100
    TOP_K = 4
    EMBED_MODEL = "gemini-embedding-001"
    CHAT_MODEL  = "gemini-2.0-flash"

    def __init__(self, api_key: str):
        self.client = genai.Client(api_key=api_key)
        self.chunks: List[str] = []
        self.index = None

    # ── Document Loading ──────────────────────────────────────────────────────

    def load_documents(self, uploaded_files) -> None:
        raw_text = ""
        for file in uploaded_files:
            reader = PdfReader(file)
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    raw_text += text + "\n"

        if not raw_text.strip():
            raise ValueError("No readable text found in the uploaded PDF(s).")

        self.chunks = self._split_text(raw_text)

    def _split_text(self, text: str) -> List[str]:
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)
        chunks, start = [], 0
        while start < len(text):
            chunk = text[start: start + self.CHUNK_SIZE].strip()
            if chunk:
                chunks.append(chunk)
            start += self.CHUNK_SIZE - self.CHUNK_OVERLAP
        return chunks

    # ── Embeddings ────────────────────────────────────────────────────────────

    def _embed(self, text: str, task: str) -> np.ndarray:
        response = self.client.models.embed_content(
            model=self.EMBED_MODEL,
            contents=text,
            config=types.EmbedContentConfig(task_type=task)
        )
        return np.array(response.embeddings[0].values, dtype=np.float32)

    # ── Vector Store ──────────────────────────────────────────────────────────

    def build_vector_store(self) -> None:
        embeddings = [self._embed(c, "RETRIEVAL_DOCUMENT") for c in self.chunks]
        matrix = np.vstack(embeddings)
        self.index = faiss.IndexFlatL2(matrix.shape[1])
        self.index.add(matrix)

    # ── Retrieval + Generation ────────────────────────────────────────────────

    def _retrieve(self, query: str) -> List[str]:
        q_vec = self._embed(query, "RETRIEVAL_QUERY").reshape(1, -1)
        k = min(self.TOP_K, len(self.chunks))
        _, indices = self.index.search(q_vec, k)
        return [self.chunks[i] for i in indices[0] if i < len(self.chunks)]

    def query(self, question: str) -> Tuple[str, List[str]]:
        relevant_chunks = self._retrieve(question)
        context = "\n\n---\n\n".join(relevant_chunks)

        prompt = f"""You are a helpful assistant that answers questions based strictly on the provided document context.

CONTEXT FROM DOCUMENTS:
{context}

USER QUESTION: {question}

INSTRUCTIONS:
- Answer based only on the context provided above.
- If the answer is not in the context, say "I couldn't find this information in the uploaded documents."
- Be concise, clear, and accurate.
- Do not make up information.

ANSWER:"""

        response = self.client.models.generate_content(
            model=self.CHAT_MODEL,
            contents=prompt
        )
        return response.text, relevant_chunks