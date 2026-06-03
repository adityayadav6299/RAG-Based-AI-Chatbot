# 🤖 RAG-Based AI Chatbot

A **Retrieval-Augmented Generation (RAG)** chatbot that lets you upload PDF documents and ask questions about them using **Google Gemini AI** and **FAISS** vector search.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red)
![Gemini](https://img.shields.io/badge/Google_Gemini-API-orange)
![FAISS](https://img.shields.io/badge/FAISS-Vector_DB-green)

---

## ✨ Features

- 📄 Upload **multiple PDF** documents at once
- 🔍 Semantic search using **FAISS** vector database
- 🧠 Powered by **Google Gemini 1.5 Flash** (free tier available)
- 💬 Conversational Q&A with **source chunk references**
- ⚡ Fast document retrieval with text chunking & overlapping

---

## 🏗️ Architecture

```
PDF Upload → Text Extraction → Chunking → Gemini Embeddings
                                                    ↓
User Question → Query Embedding → FAISS Search → Top-K Chunks
                                                    ↓
                              Gemini LLM (with context) → Answer
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/rag-chatbot.git
cd rag-chatbot
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Get a Free Gemini API Key

1. Go to [Google AI Studio](https://aistudio.google.com/)
2. Sign in with your Google account
3. Click **"Get API Key"** → **"Create API key"**
4. Copy the key — it's **free** with generous limits

### 4. Run the App

```bash
streamlit run app.py
```

### 5. Use the App

1. Paste your Gemini API key in the sidebar
2. Upload one or more PDF files
3. Click **"Process Documents"**
4. Ask any question about your documents!

---

## 📁 Project Structure

```
rag-chatbot/
├── app.py              # Streamlit UI
├── rag_pipeline.py     # RAG logic (chunking, embeddings, retrieval)
├── requirements.txt    # Dependencies
└── README.md
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Frontend UI | Streamlit |
| LLM | Google Gemini 1.5 Flash |
| Embeddings | Google `text-embedding-004` |
| Vector DB | FAISS (Facebook AI) |
| PDF Parsing | pypdf |
| Language | Python 3.9+ |

---

## 📊 How It Works

1. **Text Extraction** — PDFs are parsed and text is extracted page by page
2. **Chunking** — Text is split into overlapping 800-character chunks for better context
3. **Embedding** — Each chunk is converted to a vector using Gemini's embedding model
4. **FAISS Index** — All vectors are stored in a FAISS index for fast similarity search
5. **Retrieval** — Your question is embedded and the top-4 most similar chunks are retrieved
6. **Generation** — Gemini generates an answer using only the retrieved context

---

## 👨‍💻 Author

**Aditya Kumar Yadav**  
AI/ML Engineer | [LinkedIn](https://linkedin.com) | [GitHub](https://github.com)

---

## 📄 License

MIT License — feel free to use and modify!
