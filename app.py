
import streamlit as st
import uuid
from pathlib import Path

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi
from src.rag_project.answer_generator import generate_answer


# ---------------- STREAMLIT PAGE ----------------

st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📚"
)

st.title("📚 RAG Document Q&A Assistant")
st.write("Upload multiple PDFs and ask questions about their content.")


# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "documents" not in st.session_state:
    st.session_state.documents = []

if "bm25" not in st.session_state:
    st.session_state.bm25 = None


# ---------------- EMBEDDING MODEL ----------------

@st.cache_resource
def load_embedding_model():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


embeddings = load_embedding_model()


# ---------------- PDF UPLOAD ----------------

uploaded_files = st.file_uploader(
    "Upload your PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)


# ---------------- PROCESS DOCUMENTS ----------------

if uploaded_files:

    st.write(f"Selected documents: {len(uploaded_files)}")

    for file in uploaded_files:
        st.write("📄", file.name)

    if st.button("Process Documents"):

        with st.spinner("Processing documents..."):

            all_chunks = []
            all_metadatas = []

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=700,
                chunk_overlap=100
            )

            # Extract PDF text
            for uploaded_file in uploaded_files:

                reader = PdfReader(uploaded_file)
                text = ""

                for page in reader.pages:
                    text += (page.extract_text() or "") + "\n"

                if not text.strip():
                    st.warning(
                        f"No readable text found in {uploaded_file.name}"
                    )
                    continue

                chunks = splitter.split_text(text)

                all_chunks.extend(chunks)

                all_metadatas.extend(
                    [{"source": uploaded_file.name} for _ in chunks]
                )

            if not all_chunks:
                st.error("No readable content found in uploaded PDFs.")
                st.stop()

            # Create ChromaDB collection
            collection_name = f"rag_app_{uuid.uuid4().hex}"

            vectorstore = Chroma.from_texts(
                texts=all_chunks,
                metadatas=all_metadatas,
                embedding=embeddings,
                collection_name=collection_name,
                persist_directory=str(Path(__file__).parent / "data" / "chroma_db")
            )

            # Create BM25 keyword search
            tokenized_chunks = [
                chunk.lower().split()
                for chunk in all_chunks
            ]

            bm25 = BM25Okapi(tokenized_chunks)

            # Save everything in session
            st.session_state.vectorstore = vectorstore
            st.session_state.documents = all_chunks
            st.session_state.bm25 = bm25
            st.session_state.messages = []

        st.success(
            f"Processed {len(uploaded_files)} PDFs "
            f"and created {len(all_chunks)} chunks!"
        )


# ---------------- CHAT SECTION ----------------

if st.session_state.vectorstore is not None:

    st.subheader("💬 Ask your documents")

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input("Ask something...")

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):

            casual_responses = {
                "hi": "Hi! 👋 How can I help you today?",
                "hello": "Hello! 😊 What can I help you with?",
                "hey": "Hey! 👋 Ask me anything about your documents.",
                "how are you": "I'm doing great! 😊 Ready to help you.",
                "good morning": "Good morning! ☀️ How can I help you?",
                "good afternoon": "Good afternoon! 😊 How can I help you?",
                "good evening": "Good evening! 🌙 How can I help you?",
                "thank you": "You're welcome! 😊",
                "thanks": "You're welcome! Happy to help!",
                "bye": "Goodbye! 👋 Have a great day!"
            }

            normalized_question = question.lower().strip()

            answer = casual_responses.get(normalized_question)

            if answer is None:

                with st.spinner("Searching your documents..."):

                    # Semantic retrieval
                    semantic_results = (
                        st.session_state.vectorstore
                        .similarity_search(
                            question,
                            k=8
                        )
                    )

                    # Keyword retrieval
                    tokenized_question = question.lower().split()

                    bm25_scores = st.session_state.bm25.get_scores(
                        tokenized_question
                    )

                    top_keyword_indices = sorted(
                        range(len(bm25_scores)),
                        key=lambda i: bm25_scores[i],
                        reverse=True
                    )[:8]

                    # Combine semantic and keyword results
                    combined_results = []
                    seen_chunks = set()

                    for doc in semantic_results:

                        if doc.page_content not in seen_chunks:
                            combined_results.append(doc)
                            seen_chunks.add(doc.page_content)

                    for index in top_keyword_indices:

                        chunk = st.session_state.documents[index]

                        if chunk not in seen_chunks:
                            from langchain_core.documents import Document

                            combined_results.append(
                                Document(
                                    page_content=chunk
                                )
                            )

                            seen_chunks.add(chunk)

                    # Limit context sent to Gemini
                    retrieved_chunks = combined_results[:10]

                    # Debug retrieval
                    print("\n========== HYBRID RETRIEVAL ==========")

                    for i, doc in enumerate(retrieved_chunks, 1):

                        print(f"\nCHUNK {i}")
                        print(doc.page_content)
                        print("--------------------------------------")

                    if not retrieved_chunks:

                        answer = (
                            "The uploaded document does not contain "
                            "this information."
                        )

                    else:

                        answer = generate_answer(
                            question,
                            retrieved_chunks
                        )

            st.write(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })


else:

    st.info("👆 Upload and process your PDF documents to start chatting.")
