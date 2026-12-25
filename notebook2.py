pip install sentence-transformers faiss-cpu pandas


import json

with open("clean_medication_data.json", "r") as f:
    data = json.load(f)


documents = []
metadata = []

for item in data:
    text = f"""
    Drug Name: {item['drug_name']}
    Indications: {item['indications']}
    Dosage: {item['dosage']}
    Warnings: {item['warnings']}
    """
    documents.append(text.strip())
    metadata.append({"drug_name": item["drug_name"]})


pip install sentence_transformers

pip install tf-keras

from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(documents, convert_to_numpy=True)


pip install faiss-cpu


import faiss
import numpy as np

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

print("Total vectors stored:", index.ntotal)


faiss.write_index(index, "medication_faiss.index")

with open("metadata.json", "w") as f:
    json.dump(metadata, f)


query = "How should SILICEA be taken?"
query_embedding = model.encode([query])

D, I = index.search(query_embedding, k=3)

for idx in I[0]:
    print(documents[idx])


k = 3  # number of relevant documents you want

distances, indices = index.search(query_embedding, k)


retrieved_docs = [documents[i] for i in indices[0]]

print("Retrieved Context:")
for doc in retrieved_docs:
    print("-", doc)


context = "\n".join(retrieved_docs)

rag_prompt = f"""
You are a medical assistant.
Using ONLY the information below, answer the question.

Context:
{context}

Question:
{query}
"""


pip install groq

import os
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

from groq import Groq
from sentence_transformers import SentenceTransformer
import os

# Load models
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
# Initialize Groq client from environment variable
os.environ["GROQ_API_KEY"] = GROQ_API_KEY
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
# User query
query = "How should I take Silicea?"

# Encode query
query_embedding = embed_model.encode([query], convert_to_numpy=True)

# Search FAISS
k = 3
distances, indices = index.search(query_embedding, k)

# Retrieve context
retrieved_docs = [documents[i] for i in indices[0]]
context = "\n".join(retrieved_docs)

# Build RAG prompt
rag_prompt = f"""
You are a medical assistant.
Use ONLY the information provided below.
Do NOT hallucinate.

Context:
{context}

Question:
{query}

Provide a clear, patient-friendly answer.
"""

# Generate response (use try/except to surface detailed errors)
try:
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": "You are a safe healthcare assistant."},
            {"role": "user", "content": rag_prompt}
        ],
        temperature=0.2,
        max_completion_tokens=300,
    )
    print(response.choices[0].message.content)
except Exception as e:
    import traceback
    print("Request failed:", e)
    traceback.print_exc()
    # If the exception exposes a response body, show it for debugging
    try:
        body = getattr(e, 'response', None)
        if body is not None:
            print("Response object:", body)
    except Exception:
        pass


# Phase 9: Output validation helpers
import re
from typing import Dict, Any

def _has_dosage(text: str) -> bool:
    return bool(re.search(r'\b(\d+[\-–]?\d*|half|one|two)\s*(mg|g|ml|mcg|tablet|tablets|pellet|pellets|capsule|capsules|drops|pills)?\b', text, re.I))

def _has_frequency(text: str) -> bool:
    return bool(re.search(r'\b(times?\s+per\s+day|per\s+day|daily|once\s+daily|twice\s+daily|three\s+times|three\s+times\s+daily|three\s+times\s+per\s+day)\b', text, re.I))

def _has_age_instructions(text: str) -> bool:
    return bool(re.search(r'\b(adult|adults|child|children|children\s*over|2\+|under\s*\d+)\b', text, re.I))

BAD_CLAIM_KEYWORDS = ['cure', 'permanent', 'guarantee', 'always', 'never', 'completely cures']
JARGON_WORDS = ['administer', 'orally', 'per\s+diem', 'contraindicated', 'contraindication']
REPLACEMENTS = {
    'Administer': 'Take',
    'administer': 'take',
    'orally': 'by mouth',
    'Orally': 'By mouth',
    'discontinue': 'stop taking',
}

def check_dosage_completeness(text: str) -> Dict[str, bool]:
    return {
        'has_dosage': _has_dosage(text),
        'has_frequency': _has_frequency(text),
        'has_age_instructions': _has_age_instructions(text),
    }

def check_safety_and_claims(text: str, context: str = '') -> Dict[str, Any]:
    issues = []
    lower = text.lower()
    for kw in BAD_CLAIM_KEYWORDS:
        if kw in lower:
            issues.append(f'Unsafe claim keyword: {kw}')
    context_terms = set(re.findall(r'\w+', context.lower()))
    for sent in re.split(r'[\.\n]', text):
        words = set(re.findall(r'\w+', sent.lower()))
        medical_like = any(re.search(r'\d', w) or w in ['tablet','tablet(s)','pellet','mg','ml','capsule','children','adult'] for w in words)
        if medical_like and words - context_terms:
            issues.append('Possible unsupported medical statement: ' + sent.strip())
    return {'issues': issues}

def detect_jargon(text: str) -> Dict[str, Any]:
    found = [w for w in JARGON_WORDS if re.search(r'\b' + w + r'\b', text, re.I)]
    return {'jargon': found}

def simplify_text(text: str) -> str:
    out = text
    for a,b in REPLACEMENTS.items():
        out = out.replace(a, b)
    return out

def format_output(text: str) -> str:
    lines = [l.strip() for l in re.split(r'[\n\.]', text) if l.strip()]
    bullets = '\n'.join(['• ' + l for l in lines])
    return bullets

def validate_output(answer: str, context: str) -> Dict[str, Any]:
    dosage = check_dosage_completeness(answer)
    safety = check_safety_and_claims(answer, context)
    jargon = detect_jargon(answer)
    simplified = simplify_text(answer)
    formatted = format_output(simplified)
    ok = all(dosage.values()) and not safety['issues']
    return {
        'ok_for_patient': ok,
        'dosage_checks': dosage,
        'safety_issues': safety['issues'],
        'jargon': jargon['jargon'],
        'simplified': simplified,
        'formatted': formatted,
    }

# Example usage: ensure you run the generation cell first so `response` exists in the notebook globals
generated_text = None
if 'response' in globals():
    try:
        generated_text = response.choices[0].message.content
    except Exception:
        pass
elif 'answer' in globals():
    generated_text = answer

if generated_text is None:
    print('No generated response found in notebook globals. Run the generation cell first.')
else:
    result = validate_output(generated_text, context if 'context' in globals() else '')
    print('Validation result:')
    for k,v in result.items():
        print(f'{k}: {v}')


# ==============================
# IMPORTS
# ==============================
import re
from typing import List, Dict


# ==============================
# PHASE 9 HELPERS (VALIDATION)
# ==============================

def check_dosage_completeness(text: str) -> Dict[str, bool]:
    """
    Checks whether dosage, frequency, and age instructions exist.
    """
    text = text.lower()
    return {
        "has_dosage": bool(re.search(r"\d+", text)),
        "has_frequency": bool(re.search(r"(once|twice|three times|daily|per day)", text)),
        "has_age_instructions": bool(re.search(r"(adult|child|children|years|age)", text))
    }


def validate_output(prediction: str, context: str) -> Dict[str, List[str]]:
    """
    Detect hallucinations or unsafe claims.
    """
    safety_issues = []

    unsafe_keywords = ["always", "guaranteed", "never fails", "100% cure"]
    for word in unsafe_keywords:
        if word in prediction.lower():
            safety_issues.append(f"Unsafe claim keyword: {word}")

    # Very simple unsupported statement check
    if "child" in prediction.lower() and "child" not in context.lower():
        safety_issues.append("Possible unsupported medical statement about children")

    return {
        "safety_issues": safety_issues
    }


# ==============================
# PHASE 10 METRICS
# ==============================

def accuracy_score(gold: List[str], preds: List[str]) -> float:
    """
    Exact-match accuracy (case-insensitive).
    """
    if len(gold) != len(preds):
        raise ValueError("gold and preds must have the same length")

    correct = sum(
        1 for g, p in zip(gold, preds)
        if g.strip().lower() == p.strip().lower()
    )
    return correct / len(gold) if gold else 0.0


def completeness_score(preds: List[str]) -> float:
    """
    Measures if dosage, frequency, and age instructions exist.
    """
    if not preds:
        return 0.0

    checks = [check_dosage_completeness(p) for p in preds]
    good = sum(1 for c in checks if all(c.values()))
    return good / len(preds)


def hallucination_rate(preds: List[str], contexts: List[str]) -> float:
    """
    Fraction of outputs with safety issues.
    """
    if len(preds) != len(contexts):
        raise ValueError("preds and contexts must have the same length")

    issues = 0
    for p, c in zip(preds, contexts):
        result = validate_output(p, c)
        if result["safety_issues"]:
            issues += 1

    return issues / len(preds) if preds else 0.0


def evaluate_models(
    gold: List[str],
    model_outputs: List[List[str]],
    contexts: List[str],
    model_names: List[str]
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate and compare multiple models.
    """
    results = {}

    for name, outputs in zip(model_names, model_outputs):
        acc = accuracy_score(gold, outputs)
        comp = completeness_score(outputs)
        hall = hallucination_rate(outputs, contexts)

        results[name] = {
            "accuracy": acc,
            "completeness": comp,
            "hallucination_rate": hall
        }

        print(f"📊 Metrics for {name}")
        print(f"  Accuracy           : {acc:.2f}")
        print(f"  Completeness       : {comp:.2f}")
        print(f"  Hallucination rate : {hall:.2f}")
        print("-" * 40)

    return results


# ==============================
# SAMPLE DATA (REALISTIC)
# ==============================

gold_labels = [
    "Take 4 or 6 pellets by mouth three times daily. Children over 2 years take half the adult dose."
]

contexts = [
    "Adults: Take 4–6 pellets orally, three times daily. Children over 2 years: half dose."
]

# Model outputs
model_1_outputs = [
    "Take pellets daily."
]

model_2_outputs = [
    "Take 4 pellets three times a day."
]

model_3_outputs = [
    "Take 4 or 6 pellets by mouth three times daily. Children over 2 years take half the adult dose."
]

model_outputs = [
    model_1_outputs,
    model_2_outputs,
    model_3_outputs
]

model_names = [
    "Model 1 – Basic Prompt",
    "Model 2 – Advanced Prompt",
    "Model 3 – Prompt + RAG"
]


# ==============================
# RUN EVALUATION
# ==============================

results = evaluate_models(
    gold=gold_labels,
    model_outputs=model_outputs,
    contexts=contexts,
    model_names=model_names
)


