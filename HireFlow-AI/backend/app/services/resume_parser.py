
import re
import pymupdf

from pathlib import Path
from urllib.parse import urlparse

from app.services.url_classifier import classify_urls_with_ai


# 1. EXTRACT TEXT AND HYPERLINKS FROM PDF

def extract_pdf_text(file_path: str) -> dict:

    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError("Resume PDF not found")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported")

    extracted_pages = []
    extracted_links = []

    with pymupdf.open(pdf_path) as pdf:

        for page_number, page in enumerate(pdf, start=1):

            page_text = page.get_text("text")

            extracted_pages.append({
                "page": page_number,
                "text": page_text
            })

            # Extract clickable hyperlinks

            for link in page.get_links():

                url = link.get("uri")

                if url:
                    extracted_links.append({
                        "url": url,
                        "page": page_number
                    })

    full_text = "\n".join(
        page["text"] for page in extracted_pages
    )

    return {
        "text": full_text,
        "pages": extracted_pages,
        "total_pages": len(extracted_pages),
        "links": extracted_links
    }


# 2. CHECK EXTRACTED TEXT QUALITY

def check_text_quality(text: str) -> dict:

    clean_text = text.strip()

    word_count = len(clean_text.split())

    character_count = len(clean_text)

    is_readable = word_count >= 30

    return {
        "word_count": word_count,
        "character_count": character_count,
        "is_readable": is_readable,
        "requires_ocr": not is_readable
    }


# 3. EXTRACT URLS WITH CONTEXT

def extract_urls_with_context(text: str) -> list:

    pattern = r"https?://[^\s<>\"']+"

    matches = list(
        re.finditer(pattern, text, re.IGNORECASE)
    )

    results = []

    seen_urls = set()

    for match in matches:

        url = match.group().rstrip(".,;:)]}")

        normalized_url = url.lower().rstrip("/")

        if normalized_url in seen_urls:
            continue

        seen_urls.add(normalized_url)

        start = max(0, match.start() - 150)

        end = min(
            len(text),
            match.end() + 150
        )

        context = text[start:end]

        results.append({
            "url": url,
            "context": context
        })

    return results


# 4. CLASSIFY PROFESSIONAL URLS USING GROQ

def classify_resume_urls(
    text: str,
    embedded_links: list = None
) -> dict:

    extracted_urls = extract_urls_with_context(text)

    # Add hyperlinks embedded inside the PDF

    seen_urls = {
        item["url"].lower().rstrip("/")
        for item in extracted_urls
    }

    for link in embedded_links or []:

        url = link["url"]

        normalized_url = url.lower().rstrip("/")

        if normalized_url in seen_urls:
            continue

        seen_urls.add(normalized_url)

        extracted_urls.append({
            "url": url,
            "context": f"Embedded PDF hyperlink on page {link['page']}"
        })

    detected_urls = [
        item["url"]
        for item in extracted_urls
    ]

    if not detected_urls:

        return {
            "github_profiles": [],
            "github_repositories": [],
            "linkedin_profiles": [],
            "portfolio_urls": [],
            "live_project_urls": [],
            "other_professional_urls": [],
            "unclassified_urls": []
        }

    return classify_urls_with_ai(
        resume_text=text,
        detected_urls=detected_urls
    )


# 5. ANALYZE RESUME PDF

def analyze_resume(file_path: str) -> dict:

    pdf_data = extract_pdf_text(file_path)

    text = pdf_data["text"]

    quality = check_text_quality(text)

    professional_links = classify_resume_urls(
        text,
        pdf_data["links"]
    )

    return {
        "total_pages": pdf_data["total_pages"],
        "text_quality": quality,
        "embedded_links_count": len(pdf_data["links"]),
        "professional_links": professional_links,
        "extracted_text": text,
        "ocr_required": quality["requires_ocr"]
    }
