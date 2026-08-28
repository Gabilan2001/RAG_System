"""Core RAG system: document loading, embedding, retrieval, and Groq generation."""

import os
import re
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

BASE_DIR = Path(__file__).parent
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base"
CHROMA_DB_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "tomato_knowledge"

files = {
    # Model 1 — Nutrient Deficiency
    "nitrogen.txt":           "Nitrogen",
    "potassium.txt":          "Potassium",
    "phosphorus.txt":         "Phosphorus",
    "iron.txt":               "Iron_Deficiency",
    "nitrogen_potassium.txt": "Nitrogen_Potassium",
    "healthy.txt":            "Healthy",

    # Model 2 — Fruit Disease
    "anthracnose.txt":        "Anthracnose",
    "bacterial_spot.txt":     "Bacterial_Spot",
    "blossom_end_rot.txt":    "Blossom_end_rot",
    "spotted_wilt_virus.txt": "Spotted_wilt_Virus",
    "healthy_tomato.txt":     "Healthy_Tomato",
}

NUTRIENT_CLASSES = {
    "Nitrogen", "Potassium", "Phosphorus", "Iron_Deficiency",
    "Nitrogen_Potassium", "Healthy",
}
DISEASE_CLASSES = {
    "Anthracnose", "Bacterial_Spot", "Blossom_end_rot",
    "Spotted_wilt_Virus", "Healthy_Tomato",
}

CLASS_TO_FILE = {label: filename for filename, label in files.items()}


class RAGSystem:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set. Add it to your .env file.")

        self.groq_client = Groq(api_key=api_key)
        self.llm_model = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")

        KNOWLEDGE_BASE_DIR.mkdir(parents=True, exist_ok=True)
        CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)

        # Lazy-loaded only for /query and /rebuild (saves RAM on Render free tier).
        self.embedding_fn = None
        self.chroma_client = None
        self.collection = None

    def _ensure_vector_store(self) -> None:
        if self.collection is not None:
            return

        import chromadb
        from chromadb.utils import embedding_functions

        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        self.chroma_client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
        self.collection = self.chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

        if self.collection.count() == 0:
            self.build_index()

    @staticmethod
    def _chunk_text(text: str, filename: str, class_label: str) -> List[Dict]:
        sections = re.split(r"\n(?=[A-Z][A-Z ]+:\n)", text.strip())
        chunks = []

        for index, section in enumerate(sections):
            section = section.strip()
            if not section:
                continue

            chunks.append({
                "id": f"{class_label}_{index}",
                "text": section,
                "metadata": {
                    "filename": filename,
                    "class_label": class_label,
                    "model": "nutrient" if class_label in NUTRIENT_CLASSES else "disease",
                    "chunk_index": index,
                },
            })

        return chunks

    def build_index(self) -> int:
        self._ensure_vector_store()

        self.chroma_client.delete_collection(COLLECTION_NAME)
        self.collection = self.chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

        documents = []
        metadatas = []
        ids = []

        for filename, class_label in files.items():
            file_path = KNOWLEDGE_BASE_DIR / filename
            if not file_path.exists():
                raise FileNotFoundError(f"Missing knowledge base file: {file_path}")

            content = file_path.read_text(encoding="utf-8")
            for chunk in self._chunk_text(content, filename, class_label):
                documents.append(chunk["text"])
                metadatas.append(chunk["metadata"])
                ids.append(chunk["id"])

        if documents:
            self.collection.add(documents=documents, metadatas=metadatas, ids=ids)

        return len(documents)

    def get_class_document(self, class_label: str) -> str:
        if class_label not in CLASS_TO_FILE:
            raise ValueError(
                f"Unknown class '{class_label}'. Valid classes: {sorted(CLASS_TO_FILE)}"
            )

        file_path = KNOWLEDGE_BASE_DIR / CLASS_TO_FILE[class_label]
        return file_path.read_text(encoding="utf-8")

    def retrieve(self, question: str, class_label: Optional[str] = None, n_results: int = 4) -> List[Dict]:
        self._ensure_vector_store()

        where = {"class_label": class_label} if class_label else None
        results = self.collection.query(
            query_texts=[question],
            n_results=n_results,
            where=where,
        )

        chunks = []
        for index in range(len(results["documents"][0])):
            chunks.append({
                "text": results["documents"][0][index],
                "metadata": results["metadatas"][0][index],
                "distance": results["distances"][0][index],
            })

        return chunks

    def _generate_answer(self, question: str, context: str, class_label: Optional[str] = None) -> str:
        condition_line = f"Detected condition: {class_label}\n\n" if class_label else ""

        prompt = f"""You are an expert agricultural assistant helping tomato farmers.
Use ONLY the context below to answer the farmer's question.
If the context does not contain enough information, say so clearly.
Keep the answer practical, clear, and easy for farmers to follow.

{condition_line}CONTEXT:
{context}

FARMER QUESTION:
{question}

ANSWER:"""

        response = self.groq_client.chat.completions.create(
            model=self.llm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=800,
        )

        return response.choices[0].message.content.strip()

    def _generate_explain_answer(self, class_label: str, context: str) -> Dict:
        condition_name = class_label.replace("_", " ")

        prompt = f"""You are helping a tomato farmer through a mobile app.
The app already detected this problem: {condition_name}

Use ONLY the context below. Write a short, practical answer for the farmer.
Do NOT repeat all information from the document.
Do NOT write long paragraphs.

Use exactly this format:

PROBLEM:
(one short line)

WHY IT HAPPENED:
- reason 1
- reason 2

WHAT TO DO:
1. first action
2. second action
3. third action

Keep it simple. Use 2-4 bullets for why and 3-6 numbered steps for what to do.

CONTEXT:
{context}

ANSWER:"""

        response = self.groq_client.chat.completions.create(
            model=self.llm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=500,
        )

        answer = response.choices[0].message.content.strip()
        return self._parse_explain_answer(answer, condition_name)

    @staticmethod
    def _parse_explain_answer(answer: str, condition_name: str) -> Dict:
        problem_match = re.search(
            r"PROBLEM:\s*(.+?)(?=\n\s*WHY IT HAPPENED:|\Z)",
            answer,
            re.DOTALL | re.IGNORECASE,
        )
        why_match = re.search(
            r"WHY IT HAPPENED:\s*(.+?)(?=\n\s*WHAT TO DO:|\Z)",
            answer,
            re.DOTALL | re.IGNORECASE,
        )
        steps_match = re.search(
            r"WHAT TO DO:\s*(.+?)\Z",
            answer,
            re.DOTALL | re.IGNORECASE,
        )

        problem = problem_match.group(1).strip() if problem_match else condition_name
        why_text = why_match.group(1).strip() if why_match else ""
        steps_text = steps_match.group(1).strip() if steps_match else ""

        why = [
            line.lstrip("- ").strip()
            for line in why_text.splitlines()
            if line.strip().startswith("-")
        ]
        what_to_do = [
            re.sub(r"^\d+\.\s*", "", line).strip()
            for line in steps_text.splitlines()
            if re.match(r"^\d+\.", line.strip())
        ]

        return {
            "problem": problem,
            "why": why,
            "what_to_do": what_to_do,
            "answer": answer,
        }

    def explain_class(self, class_label: str, question: Optional[str] = None) -> Dict:
        document = self.get_class_document(class_label)

        if question:
            answer = self._generate_answer(
                question=question,
                context=document,
                class_label=class_label,
            )
            return {
                "class": class_label,
                "model": "nutrient" if class_label in NUTRIENT_CLASSES else "disease",
                "question": question,
                "answer": answer,
                "source": CLASS_TO_FILE[class_label],
            }

        explain_data = self._generate_explain_answer(class_label, document)

        return {
            "class": class_label,
            "model": "nutrient" if class_label in NUTRIENT_CLASSES else "disease",
            "problem": explain_data["problem"],
            "why": explain_data["why"],
            "what_to_do": explain_data["what_to_do"],
            "answer": explain_data["answer"],
            "source": CLASS_TO_FILE[class_label],
        }

    def query(self, question: str, class_label: Optional[str] = None, n_results: int = 4) -> Dict:
        chunks = self.retrieve(question, class_label=class_label, n_results=n_results)
        context = "\n\n".join(chunk["text"] for chunk in chunks)
        answer = self._generate_answer(question, context, class_label=class_label)

        return {
            "question": question,
            "class_filter": class_label,
            "answer": answer,
            "sources": [
                {
                    "class_label": chunk["metadata"]["class_label"],
                    "filename": chunk["metadata"]["filename"],
                    "distance": chunk["distance"],
                }
                for chunk in chunks
            ],
        }

    @staticmethod
    def list_classes() -> Dict:
        return {
            "nutrient_deficiency": sorted(NUTRIENT_CLASSES),
            "fruit_disease": sorted(DISEASE_CLASSES),
            "all": sorted(CLASS_TO_FILE),
        }
