
import streamlit as st
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
import faiss
import numpy as np

# -----------------------------
# Gemini API Key
# -----------------------------
API_KEY = "GEMINI_API_KEY"

genai.configure(api_key=API_KEY)

model = genai.GenerativeModel("gemini-1.5-flash")

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="AI Lab Manual Assistant")

st.title("📘 AI Lab Manual Assistant")

st.write("Upload PDFs and ask questions using AI.")

# -----------------------------
# Upload PDFs
# -----------------------------
pdf_docs = st.file_uploader(
    "Upload PDF Files",
    accept_multiple_files=True,
    type=["pdf"]
)

# -----------------------------
# Extract PDF Text
# -----------------------------
def get_pdf_text(pdf_docs):

    text = ""

    for pdf in pdf_docs:

        pdf_reader = PdfReader(pdf)

        for page in pdf_reader.pages:

            extracted_text = page.extract_text()

            if extracted_text:
                text += extracted_text

    return text

# -----------------------------
# Split Text into Chunks
# -----------------------------
def split_text(text, chunk_size=500, overlap=100):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunks.append(text[start:end])

        start += chunk_size - overlap

    return chunks

# -----------------------------
# Create Embeddings & FAISS
# -----------------------------
def create_vector_store(chunks):

    embedding_model = SentenceTransformer(
        'all-MiniLM-L6-v2'
    )

    embeddings = embedding_model.encode(chunks)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(np.array(embeddings))

    return index, embedding_model

# -----------------------------
# Retrieve Relevant Chunks
# -----------------------------
def retrieve_chunks(
    question,
    chunks,
    index,
    embedding_model,
    top_k=3
):

    question_embedding = embedding_model.encode([question])

    distances, indices = index.search(
        np.array(question_embedding),
        top_k
    )

    relevant_chunks = []

    for idx in indices[0]:
        relevant_chunks.append(chunks[idx])

    return relevant_chunks

# -----------------------------
# Generate AI Answer
# -----------------------------
def generate_answer(question, relevant_chunks):

    context = "\n".join(relevant_chunks)

    prompt = f"""
    Answer the question using the context.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    response = model.generate_content(prompt)

    return response.text

# -----------------------------
# Main Workflow
# -----------------------------
if pdf_docs:

    with st.spinner("Processing PDFs..."):

        raw_text = get_pdf_text(pdf_docs)

        chunks = split_text(raw_text)

        index, embedding_model = create_vector_store(chunks)

        st.success("PDFs Processed Successfully!")

        user_question = st.text_input(
            "Ask a Question from PDFs"
        )

        if user_question:

            relevant_chunks = retrieve_chunks(
                user_question,
                chunks,
                index,
                embedding_model
            )

            answer = generate_answer(
                user_question,
                relevant_chunks
            )

            st.subheader("Answer")

            st.write(answer)

            with st.expander("Retrieved Context"):

                for i, chunk in enumerate(relevant_chunks):

                    st.write(f"Chunk {i+1}")

                    st.write(chunk)

                    st.write("---")
