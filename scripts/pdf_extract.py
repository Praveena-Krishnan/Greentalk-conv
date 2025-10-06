# scripts/pdf_extract.py
import pdfplumber
from pathlib import Path
import os
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw_docs"
OUT_DIR = ROOT / "data" / "extracted_text"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def extract_pdf(path: Path) -> str:
    text_parts = []
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    text_parts.append(text)
    except Exception as e:
        print("PDF extract failed:", path, e)
    return "\n".join(text_parts)

def extract_html(path: Path) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            html = f.read()
        soup = BeautifulSoup(html, "html.parser")
        # Remove scripts/styles
        for s in soup(["script", "style"]):
            s.decompose()
        text = soup.get_text(separator="\n")
        return text
    except Exception as e:
        print("HTML extract failed:", path, e)
        return ""

def main():
    for p in RAW_DIR.iterdir():
        if p.suffix.lower() in [".pdf"]:
            txt = extract_pdf(p)
        else:
            txt = extract_html(p)
        out = OUT_DIR / (p.stem + ".txt")
        with open(out, "w", encoding="utf-8") as f:
            f.write(txt)
        print("Wrote:", out)

if __name__ == "__main__":
    main()
