import json
import os
import subprocess
import sys
import time
from pathlib import Path

import faiss
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

st.set_page_config(
    page_title="SupportAI: Customer Support Intelligence",
    page_icon="🎫",
    layout="wide"
)

st.title("🎫 SupportAI: Customer Support Intelligence")
st.write(
    "An AI-powered system for ticket classification, "
    "FAQ retrieval, and automated response generation."
)

# --------------------------------------------------
# 2. LOAD MODELS AND DATA
# --------------------------------------------------

@st.cache_resource
def load_resources():
    classifier = joblib.load(
        BASE_DIR / "models" / "ticket_classifier_final.pkl"
    )
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    index = faiss.read_index(
        str(BASE_DIR / "models" / "faq_index.faiss")
    )
    with open(
        BASE_DIR / "models" / "faq_metadata.json",
        "r",
        encoding="utf-8"
    ) as f:
        faq_data = json.load(f)

    return classifier, embedding_model, index, faq_data


@st.cache_data
def load_dataset():
    return pd.read_csv(BASE_DIR / "data" / "cleaned_tickets.csv")


classifier, embedding_model, index, faq_data = load_resources()

# --------------------------------------------------
# 3. API KEY CHECK
# --------------------------------------------------

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    st.error("Google API key not found. Check your .env file.")
    st.stop()

# --------------------------------------------------
# 4. FAQ RETRIEVAL
# --------------------------------------------------

def retrieve_faqs(question, top_k=3):
    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )
    query_embedding = np.array(query_embedding, dtype="float32")

    scores, indices = index.search(query_embedding, top_k)
    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        faq = faq_data[idx]
        category_part, remaining = faq.split(". Question: ", 1)
        question_part, answer_part = remaining.split(". Answer: ", 1)
        category = category_part.replace("Category: ", "", 1)

        results.append({
            "category": category,
            "question": question_part,
            "answer": answer_part,
            "similarity": float(score)
        })

    return results

# --------------------------------------------------
# 5. RESPONSE GENERATION (Isolated Subprocess)
# --------------------------------------------------

def generate_response(question, retrieved_faqs):
    if not retrieved_faqs or retrieved_faqs[0]["similarity"] < 0.30:
        return (
            "I could not find sufficiently relevant information "
            "in our knowledge base. Please contact our support "
            "team for further assistance."
        )

    context = "\n\n".join([
        f"FAQ: {faq['question']}\nAnswer: {faq['answer']}"
        for faq in retrieved_faqs
    ])

    prompt = f"""
    You are a professional customer support assistant.

    Answer the customer's question using ONLY the information
    provided in the company FAQ context below.

    Do not invent company policies, refund approvals, or order status.
    If the information is insufficient, ask the customer to contact
    the relevant support team.

    FAQ Context:
    {context}

    Customer Question:
    {question}

    Write a clear, polite, concise response.
    """

    worker_code = (
        "import sys, json; "
        "sys.stdout.reconfigure(encoding='utf-8'); "
        "from google import genai; "
        "data = json.loads(sys.stdin.read()); "
        "client = genai.Client(api_key=data['api_key']); "
        "res = client.interactions.create("
        "model=data['model'], input=data['prompt'], store=False"
        "); "
        "print(res.output_text)"
    )

    payload = json.dumps({
        "api_key": api_key,
        "model": "gemini-3.5-flash-lite",
        "prompt": prompt
    })

    try:
        t0 = time.time()
        print("[DEBUG] Launching standalone Gemini worker...")
        result = subprocess.run(
            [sys.executable, "-c", worker_code],
            input=payload,
            text=True,
            capture_output=True,
            encoding="utf-8",
            timeout=45
        )
        print(
            f"[DEBUG] Worker finished in {time.time() - t0:.2f}s "
            f"(code={result.returncode})"
        )

        if result.returncode != 0:
            return f"Gemini API Error: {result.stderr.strip()}"

        return result.stdout.strip()

    except subprocess.TimeoutExpired:
        print("[DEBUG] Worker timed out after 45s.")
        return "Gemini API Error: Request timed out after 45 seconds."

    except Exception as e:
        print(f"[DEBUG] Exception: {e}")
        return f"Gemini API Error: {str(e)}"

# --------------------------------------------------
# 6. APPLICATION INTERFACE
# --------------------------------------------------

if "analyzing" not in st.session_state:
    st.session_state.analyzing = False
if "results" not in st.session_state:
    st.session_state.results = None
if "warning_msg" not in st.session_state:
    st.session_state.warning_msg = None


def start_analysis():
    subject = st.session_state.get("ticket_subject", "").strip()
    description = st.session_state.get("ticket_description", "").strip()
    if not subject or not description:
        st.session_state.warning_msg = "Please enter both the subject and description."
        st.session_state.results = None
        st.session_state.analyzing = False
    else:
        st.session_state.warning_msg = None
        st.session_state.analyzing = True


st.divider()
st.subheader("🔍 Analyze a Customer Support Ticket")

ticket_subject = st.text_input(
    "Ticket Subject",
    placeholder="Example: Payment deducted twice",
    key="ticket_subject"
)

ticket_description = st.text_area(
    "Ticket Description",
    placeholder="Describe the customer's issue here...",
    height=150,
    key="ticket_description"
)

st.button(
    "Analyze Ticket",
    type="primary",
    disabled=st.session_state.analyzing,
    on_click=start_analysis
)

if st.session_state.warning_msg:
    st.warning(st.session_state.warning_msg)

if st.session_state.analyzing:
    try:
        ticket_text = ticket_subject + " " + ticket_description

        # Step 1: ML Prediction
        with st.spinner("Step 1/3: Classifying ticket..."):
            predicted_category = classifier.predict([ticket_text])[0]
            probabilities = classifier.predict_proba([ticket_text])[0]
            confidence = float(np.max(probabilities)) * 100

        # Step 2: FAQ Retrieval
        with st.spinner("Step 2/3: Searching knowledge base..."):
            retrieved_faqs = retrieve_faqs(ticket_text)

        # Step 3: Gemini Response
        with st.spinner("Step 3/3: Generating AI response..."):
            generated_response = generate_response(
                ticket_text,
                retrieved_faqs
            )

        st.session_state.results = {
            "predicted_category": predicted_category,
            "confidence": confidence,
            "retrieved_faqs": retrieved_faqs,
            "generated_response": generated_response,
        }
    finally:
        st.session_state.analyzing = False

    st.rerun()

if st.session_state.results:
    res = st.session_state.results
    st.success("Ticket analysis completed!")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Predicted Ticket Category", res["predicted_category"])
    with col2:
        st.metric("Model Confidence Estimate", f"{res['confidence']:.2f}%")

    st.divider()
    st.subheader("📚 Retrieved Knowledge Base Information")

    for i, faq in enumerate(res["retrieved_faqs"]):
        with st.expander(
            f"FAQ {i+1} — Similarity: {faq['similarity']:.3f}"
        ):
            st.write("**Question:**", faq["question"])
            st.write("**Answer:**", faq["answer"])

    st.divider()
    st.subheader("🤖 AI-Generated Customer Response")
    st.write(res["generated_response"])


# --------------------------------------------------
# 7. DATASET OVERVIEW
# --------------------------------------------------

st.divider()
st.subheader("📊 Dataset Overview")

df = load_dataset()

col1, col2 = st.columns(2)
with col1:
    st.metric("Total Training Records", len(df))
with col2:
    st.metric("Ticket Categories", df["Ticket Type"].nunique())

st.write("### Ticket Category Distribution")
category_counts = df["Ticket Type"].value_counts()
st.bar_chart(category_counts)

st.caption(
    "Dataset statistics describe the training dataset, "
    "not live customer-support traffic."
)
