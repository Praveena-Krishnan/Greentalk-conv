# scripts/data_collect.py
import os
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlsplit
from pathlib import Path

# create folders
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw_docs"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# list of URLs to fetch (authoritative docs)
DOC_URLS = [
    # IPCC AR6 WGI SPM (PDF)
    "https://www.ipcc.ch/report/ar6/wg1/downloads/report/IPCC_AR6_WGI_SPM.pdf",
    # IPCC AR6 SYR SPM (PDF)
    "https://www.ipcc.ch/report/ar6/syr/downloads/report/IPCC_AR6_SYR_SPM.pdf",
    # EPA overview page (html)
    "https://www.epa.gov/ghgemissions/overview-greenhouse-gases",
    # EPA simplified guide (PDF)
    "https://www.epa.gov/system/files/documents/2022-09/Simplified_Guide_GHG_Management_Organizations.pdf",
    # NASA climate change overview (html)
    "https://climate.nasa.gov/",
    # UNFCCC reporting guidance (pdf)
    "https://unfccc.int/sites/default/files/resource/ReviewHandbook%20GHG%20Inventories%202021_clean.pdf"
]

def download(url):
    print("Downloading:", url)
    try:
        r = requests.get(url, stream=True, timeout=30)
        r.raise_for_status()
    except Exception as e:
        print("Failed:", e)
        return None

    # Extract filename safely
    filename = Path(urlsplit(url).path).name
    if not filename or "." not in filename:
        # fallback if no file name in URL
        filename = "doc_" + str(abs(hash(url))) + ".html"

    path = RAW_DIR / filename

    with open(path, "wb") as f:
        for chunk in r.iter_content(1024 * 64):
            if chunk:
                f.write(chunk)

    print("Saved to:", path)
    return path


def main():
    for url in DOC_URLS:
        download(url)

    print("All downloads attempted. Check data/raw_docs/")

if __name__ == "__main__":
    main()
