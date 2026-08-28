"""Flask API for the Tomato RAG system."""

import os

from dotenv import load_dotenv
from flask import Flask, jsonify, request
from flask_cors import CORS

from rag_system import RAGSystem

load_dotenv()

app = Flask(__name__)
CORS(app)

rag = None


def get_rag() -> RAGSystem:
    global rag
    if rag is None:
        rag = RAGSystem()
    return rag


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Tomato RAG API",
        "status": "running",
        "endpoints": {
            "GET /classes": "List all supported classes",
            "POST /explain": "Explain a predicted class using RAG",
            "POST /query": "Ask a free-form question using RAG",
            "POST /rebuild": "Rebuild the ChromaDB index",
        },
    })


@app.route("/classes", methods=["GET"])
def classes():
    return jsonify(get_rag().list_classes())


@app.route("/explain", methods=["POST"])
def explain():
    data = request.get_json(silent=True) or {}
    class_label = data.get("class")

    if not class_label:
        return jsonify({"error": "Missing required field: class"}), 400

    try:
        result = get_rag().explain_class(
            class_label=class_label,
            question=data.get("question"),
        )
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Failed to generate explanation: {exc}"}), 500


@app.route("/query", methods=["POST"])
def query():
    data = request.get_json(silent=True) or {}
    question = data.get("question")

    if not question:
        return jsonify({"error": "Missing required field: question"}), 400

    try:
        result = get_rag().query(
            question=question,
            class_label=data.get("class"),
            n_results=int(data.get("n_results", 4)),
        )
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Failed to answer query: {exc}"}), 500


@app.route("/rebuild", methods=["POST"])
def rebuild():
    try:
        chunk_count = get_rag().build_index()
        return jsonify({
            "message": "Knowledge base index rebuilt successfully",
            "chunks_indexed": chunk_count,
        })
    except Exception as exc:
        return jsonify({"error": f"Failed to rebuild index: {exc}"}), 500


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5003))
    app.run(debug=True, host="0.0.0.0", port=port)
