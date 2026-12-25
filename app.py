import json
import faiss
import numpy as np
import os
import re
from sentence_transformers import SentenceTransformer
from typing import Dict, Any

# Phase 9 Validation Helpers
def _has_dosage(text: str) -> bool:
    return bool(re.search(r'\b(\d+[\-–]?\d*|half|one|two)\s*(mg|g|ml|mcg|tablet|tablets|pellet|pellets|capsule|capsules|drops|pills)?\b', text, re.I))

def _has_frequency(text: str) -> bool:
    return bool(re.search(r'\b(times?\s+per\s+day|per\s+day|daily|once\s+daily|twice\s+daily|three\s+times|three\s+times\s+daily|three\s+times\s+per\s+day)\b', text, re.I))

def _has_age_instructions(text: str) -> bool:
    return bool(re.search(r'\b(adult|adults|child|children|children\s*over|2\+|under\s*\d+)\b', text, re.I))

BAD_CLAIM_KEYWORDS = ['cure', 'permanent', 'guarantee', 'always', 'never', 'completely cures']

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

def validate_output(answer: str, context: str) -> Dict[str, Any]:
    dosage = check_dosage_completeness(answer)
    safety = check_safety_and_claims(answer, context)
    ok = all(dosage.values()) and not safety['issues']
    return {
        'ok_for_patient': ok,
        'dosage_checks': dosage,
        'safety_issues': safety['issues'],
    }

def main():
    print("Loading data...")
    if not os.path.exists("clean_medication_data.json"):
        print("Error: clean_medication_data.json not found.")
        return

    with open("clean_medication_data.json", "r") as f:
        data = json.load(f)

    documents = []
    for item in data:
        text = f"Drug Name: {item['drug_name']}\nIndications: {item['indications']}\nDosage: {item['dosage']}\nWarnings: {item['warnings']}"
        documents.append(text.strip())

    print("Loading embedding model (BAAI/bge-small-en-v1.5) for improved accuracy...")
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    embeddings = model.encode(documents, convert_to_numpy=True)

    print("Building FAISS index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    print(f"Total vectors stored: {index.ntotal}")

    GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
    os.environ["GROQ_API_KEY"] = GROQ_API_KEY
    
    try:
        from groq import Groq
        client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    except ImportError:
        print("Error: The 'groq' module is not installed. Please run: pip install groq")
        return

    print("\n" + "="*50)
    print("Welcome to the Interactive Medication RAG System!")
    print("Here you can ask questions about medication dosages, warnings, and indications.")
    print("Type 'quit' or 'exit' to stop.")
    print("="*50 + "\n")

    while True:
        try:
            query = input("Enter your medication query: ").strip()
            if query.lower() in ['quit', 'exit', 'q']:
                print("Exiting...")
                break
            if not query:
                continue
            
            # Encode and search
            query_embedding = model.encode([query], convert_to_numpy=True)
            k = min(3, len(documents))
            distances, indices = index.search(query_embedding, k)
            
            retrieved_docs = [documents[i] for i in indices[0]]
            context = "\n---\n".join(retrieved_docs)
            
            rag_prompt = f"""
You are a medical assistant.
Use ONLY the information provided below.
Do NOT hallucinate. Provide a clear, patient-friendly answer.

Context:
{context}

Question:
{query}
"""
            print("Fetching response from LLM...")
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
                answer = response.choices[0].message.content
                print("\n[AI Response]:")
                print(answer)
                print("-" * 50)
                
                # Phase 9 Validation Check
                val = validate_output(answer, context)
                if not val['ok_for_patient']:
                    print("[WARNING]: The response flagged potential safety issues or missing dosage info:")
                    if not all(val['dosage_checks'].values()):
                        print(f"  Missing required context: {val['dosage_checks']}")
                    if val['safety_issues']:
                        print(f"  Safety Issues Detected: {val['safety_issues']}")
                else:
                    print("[SUCCESS]: Response passed Phase 9 safety validation checks.")
                print("=" * 50 + "\n")
                
            except Exception as e:
                print(f"LLM API Error: {e}")

        except KeyboardInterrupt:
            print("\nExiting...")
            break

if __name__ == "__main__":
    main()
