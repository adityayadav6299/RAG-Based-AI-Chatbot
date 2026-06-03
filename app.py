import streamlit as st
import os
from rag_pipeline import RAGPipeline

# --- Page Config ---
st.set_page_config(
    page_title="RAG AI Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 RAG-Based AI Chatbot")
st.markdown("Upload PDF documents and ask questions — powered by **Google Gemini + FAISS**")

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Google Gemini API Key", type="password", help="Get free key at https://aistudio.google.com/")

    st.markdown("---")
    st.header("📄 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    process_btn = st.button("🔄 Process Documents", use_container_width=True)

    st.markdown("---")
    st.markdown("**How to use:**")
    st.markdown("1. Enter your Gemini API key\n2. Upload PDF files\n3. Click Process Documents\n4. Ask your questions!")

# --- Session State ---
if "rag" not in st.session_state:
    st.session_state.rag = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "docs_processed" not in st.session_state:
    st.session_state.docs_processed = False

# --- Process Documents ---
if process_btn:
    if not api_key:
        st.sidebar.error("⚠️ Please enter your Gemini API key.")
    elif not uploaded_files:
        st.sidebar.error("⚠️ Please upload at least one PDF.")
    else:
        with st.spinner("Processing documents..."):
            try:
                rag = RAGPipeline(api_key=api_key)
                rag.load_documents(uploaded_files)
                rag.build_vector_store()
                st.session_state.rag = rag
                st.session_state.docs_processed = True
                st.session_state.chat_history = []
                st.sidebar.success(f"✅ {len(uploaded_files)} document(s) processed!")
            except Exception as e:
                st.sidebar.error(f"Error: {str(e)}")

# --- Chat Interface ---
if st.session_state.docs_processed:
    st.markdown("### 💬 Chat with your Documents")

    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # User input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Show user message
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response, sources = st.session_state.rag.query(prompt)
                    st.markdown(response)

                    if sources:
                        with st.expander("📚 Source Chunks Used"):
                            for i, src in enumerate(sources, 1):
                                st.markdown(f"**Chunk {i}:** {src[:300]}...")

                    st.session_state.chat_history.append({"role": "assistant", "content": response})
                except Exception as e:
                    error_msg = f"Error generating response: {str(e)}"
                    st.error(error_msg)
                    st.session_state.chat_history.append({"role": "assistant", "content": error_msg})

    # Clear chat button
    if st.session_state.chat_history:
        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()

else:
    st.info("👈 Upload PDFs and click **Process Documents** in the sidebar to get started.")
    st.markdown("""
    ### ✨ Features
    - 📄 Upload **multiple PDFs** at once
    - 🔍 Semantic search using **FAISS vector database**
    - 🧠 Powered by **Google Gemini 1.5 Flash** (free tier)
    - 💬 Conversational Q&A with **source references**
    - ⚡ Fast and accurate document retrieval
    """)
