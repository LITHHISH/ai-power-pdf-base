import os
import fitz  # PyMuPDF
import faiss
import numpy as np
import requests
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# -------------------------------
# Load API Token
# -------------------------------
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
API_URL = "https://api-inference.huggingface.co/models/EleutherAI/gpt-neo-125M"
headers = {"Authorization": f"Bearer {HF_TOKEN}"}

# -------------------------------
# Embedding Model
# -------------------------------
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")


# -------------------------------
# Extract Text from PDF
# -------------------------------
def extract_text_from_pdf(pdf_file):
    doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text

# -------------------------------
# Create Vector Index
# -------------------------------
def create_faiss_index(text_chunks):
    embeddings = embedder.encode(text_chunks, convert_to_numpy=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index, embeddings

# -------------------------------
# Search Relevant Chunks
# -------------------------------
def search_chunks(query, index, text_chunks, embeddings, top_k=3):
    query_vec = embedder.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_vec, top_k)
    results = [text_chunks[i] for i in indices[0]]
    return results

# -------------------------------
# Generate Answer (Hugging Face API)
# -------------------------------
def query_hf_model(prompt):
    payload = {"inputs": prompt, "parameters": {"max_new_tokens": 200}}
    response = requests.post(API_URL, headers=headers, json=payload)
    return response.json()[0]["generated_text"]

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("📘 StudyMate - AI Powered Academic Assistant")
st.write("Upload PDFs and ask questions. Built for **CognitiveX GenAI Hackathon** 🚀")

uploaded_files = st.file_uploader("Upload PDF(s)", type=["pdf"], accept_multiple_files=True)

if uploaded_files:
    all_text = ""
    for file in uploaded_files:
        all_text += extract_text_from_pdf(file)

    # Split text into chunks
    text_chunks = [all_text[i:i+500] for i in range(0, len(all_text), 500)]

    # Build FAISS index
    index, embeddings = create_faiss_index(text_chunks)

    st.success("✅ Documents processed successfully!")

    user_query = st.text_input("Ask a question from your study material:")

    if st.button("Get Answer"):
        if user_query:
            # Retrieve relevant context
            relevant_chunks = search_chunks(user_query, index, text_chunks, embeddings)
            context = " ".join(relevant_chunks)

            # Generate answer
            prompt = f"Context: {context}\n\nQuestion: {user_query}\nAnswer:"
            answer = query_hf_model(prompt)

            st.subheader("Answer")
            st.write(answer)
