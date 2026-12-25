# Enhanced LLM-Supported Medication Instructions (RAG System)

This project implements a Retrieval-Augmented Generation (RAG) system that produces accurate, safe, and patient-friendly medication instructions grounded in verified medical documents.

## 🎯 Overview

Medication instructions are a critical component of patient safety. Traditional digital systems often suffer from ambiguity or lack personalized, structured explanations. On the other hand, raw Large Language Models (LLMs) can generate fluent text but may produce unsafe or hallucinated medical instructions when operating without verified context.

This system addresses these challenges by:
1. **Retrieval**: Grounding responses in verified Patient Information Leaflets (PILs) such as indications, dosages, and warnings.
2. **Generation**: Using the advanced `Llama-3.1-8b-instant` LLM (via Groq API) to synthesize the retrieved context into a clear, patient-friendly response.
3. **Safety Validation**: Passing every generated response through a strict Phase 9 validation function to ensure no hallucinated claims are made and that the dosage is present and complete.

## ✨ Features

- **Interactive Modern AI Web Frontend**: A premium, glassmorphism-themed dark mode user interface built with HTML/CSS/JS that feels vibrant and professional.
- **Dynamic User Queries**: Users can ask natural language questions (e.g., *"How should I take Silicea?"* or *"What are the warnings for Acetaminophen?"*) through the chat interface.
- **Accurate Semantic Search**: Powered by `sentence-transformers` (`BAAI/bge-small-en-v1.5`) and **FAISS** (Facebook AI Similarity Search) for scalable, fast, and precise context matching.
- **Phase 9 AI Safety Guardrails**: Built-in regular expression validators to check the completeness of dosage, frequency, and age instructions, and rigorously flag missing info or unsafe keyword claims (e.g., "guaranteed cure").
- **Extended Medical Database**: Includes 15 detailed medications ranging from pain relievers (Ibuprofen, Aspirin) to antibiotics (Amoxicillin, Azithromycin) and chronic care medications (Lisinopril, Metformin, Atorvastatin).

## 🛠️ Technology Stack

- **Backend**: Python, Flask
- **Retrieval Engine**: `faiss-cpu`, `sentence-transformers` (`BAAI/bge-small-en-v1.5`)
- **Large Language Model API**: Groq Cloud (`llama-3.1-8b-instant`)
- **Frontend**: HTML5, Vanilla CSS3 (Glassmorphism & Flexbox), Vanilla JavaScript
- **Vector Math**: `numpy`, `pandas`, `scikit-learn`, `tf-keras`

## 📁 File Structure

- `server.py`: The main Flask backend. Handles initializing the embedding model, embedding the documents, starting the FAISS index, communicating with Groq, running the Phase 9 validation, and serving the routes.
- `templates/index.html`: The HTML structure, CSS properties, and JavaScript functionality for the dynamic Web Chat UI.
- `clean_medication_data.json`: The medical knowledge base that the system loads on startup. This file contains the Drug Name, Indications, Dosage, and Warnings for every medication in the system.
- `extracted_pdf.txt`: The text extracted from the Project Outline/Review PDF documentation for reference.

## 🚀 Installation & Setup

1. **Clone or Download the Repository** into your desired folder.
2. **Install Python 3.10 or 3.11** if you haven't already.
3. **Install Dependencies**: Open a terminal in the project directory and run the following pip command:
   ```bash
   pip install flask faiss-cpu sentence-transformers groq numpy pandas scikit-learn tf-keras
   ```
   *(Note: Ensure you are using `numpy<2` or you have the latest updated versions of `pandas` and `scikit-learn` that support NumPy 2.x and `tf-keras` backwards compatibility for Transformers).*
4. **Setup your Groq API Key**: The code already includes a Groq API Key hardcoded directly via Python's `os.environ` setter for demonstration, so no custom `.env` file is required.

## 💻 Usage Instructions

1. **Start the Flask Server**:
   ```bash
   python server.py
   ```
   *You should see output indicating that the FAISS index was successfully built and vectors were added.*
2. **Access the Chat Interface**: Open your web browser and navigate to:
   ```
   http://127.0.0.1:5000/
   ```
3. **Ask Questions**: Type your request into the text bar. The RAG pipeline will pull the top 3 most relevant context windows from the json database, pass them to LLaMA, display the response, and apply the strict safety validation rules.

## 🛡️ RAG Methodology Breakdown

- **Step 1: Embedding & Indexing**: The `clean_medication_data.json` items are embedded into dense semantic vectors using `bge-small-en-v1.5` and stored in a Flat L2 FAISS index.
- **Step 2: Query Processing**: A user's query is embedded into the identical vector space.
- **Step 3: Similarity Scoring**: FAISS performs cosine-similarity matching to pull the top `k=3` document chunks.
- **Step 4: Generation**: The retrieved text is pre-pended to a strict "no hallucination" prompt, and the AI answers strictly utilizing that text window.
- **Step 5: Validation Check**: Custom Python functions run Regex matching across the generated text to verify that age indicators, frequencies, and safe words are present. If validation fails, UI warnings appear specifically labeling the problem.
