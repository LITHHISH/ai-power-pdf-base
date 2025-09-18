import os
import fitz  # PyMuPDF
import faiss
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM

# -------------------------------
# Embedding Model
# -------------------------------
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")

# -------------------------------
# Load Granite Model
# -------------------------------
@st.cache_resource
def load_granite_model():
    tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-3.3-2b-instruct")
    model = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-3.3-2b-instruct")
    return tokenizer, model

tokenizer, model = load_granite_model()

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
# Generate Answer (Granite Model)
# -------------------------------
def query_granite_model(prompt):
    messages = [
        {"role": "user", "content": prompt},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    outputs = model.generate(**inputs, max_new_tokens=200)
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)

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
            answer = query_granite_model(prompt)

            st.subheader("Answer")
            st.write(answer)


