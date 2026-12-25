import json
import subprocess
import sys

# Install PyPDF2 if not there
try:
    import PyPDF2
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "PyPDF2"])
    import PyPDF2

def extract_notebook(path, out_path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            d = json.load(f)
        with open(out_path, 'w', encoding='utf-8') as f:
            for cell in d.get('cells', []):
                if cell.get('cell_type') == 'code':
                    f.write("".join(cell.get('source', [])) + "\n\n")
        print(f"Extracted {path} to {out_path}")
    except Exception as e:
        print(f"Failed to extract {path}: {e}")

extract_notebook('llm_with_rag.ipynb', 'notebook1.py')
extract_notebook('llm with rag.ipynb', 'notebook2.py')

try:
    with open('cb.ps.i5das22143(1st_review).pdf', 'rb') as f:
        reader = PyPDF2.PdfReader(f)
        with open('extracted_pdf.txt', 'w', encoding='utf-8') as out:
            for i, page in enumerate(reader.pages):
                out.write(f"--- Page {i+1} ---\n")
                if page.extract_text():
                    out.write(page.extract_text() + "\n")
    print("Extracted PDF")
except Exception as e:
    print(f"Failed to extract PDF: {e}")
