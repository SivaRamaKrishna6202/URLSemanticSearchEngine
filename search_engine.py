from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer, util

PROJECT_DIR = Path(__file__).parent
URLS_FILE = PROJECT_DIR / "urls.txt"
MODEL_NAME = "all-MiniLM-L6-v2"
MAX_RESULTS = 5
CHUNK_WORDS = 100
MAX_PAGE_CHARACTERS = 50000
REQUEST_TIMEOUT_SECONDS = 15

HEADERS = {
    "User-Agent": "URLSemanticSearchPrototype/1.0 (student project)"
}


def load_urls():
    """Read one HTTP or HTTPS URL per line from urls.txt."""
    urls = []
    for line in URLS_FILE.read_text(encoding="utf-8").splitlines():
        url = line.strip()
        if not url or url.startswith("#"):
            continue
        if urlparse(url).scheme not in {"http", "https"}:
            print(f"Skipping unsupported URL: {url}")
            continue
        urls.append(url)
    return list(dict.fromkeys(urls))


def fetch_page(url):
    """Download a page and extract readable text from its HTML."""
    response = requests.get(
        url,
        headers=HEADERS,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    for element in soup(["script", "style", "noscript", "svg", "nav", "footer", "header"]):
        element.decompose()

    title = soup.title.get_text(" ", strip=True) if soup.title else url
    main_content = soup.find("main") or soup.find("article") or soup.body or soup
    text = " ".join(main_content.get_text(" ", strip=True).split())
    return title, text[:MAX_PAGE_CHARACTERS]


def split_into_chunks(text):
    """Split long pages so the model can search all of their content."""
    words = text.split()
    return [
        " ".join(words[start:start + CHUNK_WORDS])
        for start in range(0, len(words), CHUNK_WORDS)
    ]


def load_web_pages():
    """Fetch URLs and create searchable text chunks."""
    urls = load_urls()
    if not urls:
        print("No URLs found. Add HTTP or HTTPS links to urls.txt.")
        return [], []

    chunks = []
    page_count = 0
    for number, url in enumerate(urls, start=1):
        print(f"Fetching page {number}/{len(urls)}: {url}")
        try:
            title, text = fetch_page(url)
        except requests.RequestException as error:
            print(f"  Could not fetch page: {error}")
            continue

        page_chunks = split_into_chunks(text)
        if not page_chunks:
            print("  No readable page text found.")
            continue

        page_count += 1
        for chunk in page_chunks:
            chunks.append({"url": url, "title": title, "text": chunk})

    print(f"Fetched {page_count} of {len(urls)} pages; indexed {len(chunks)} text chunks.")
    return urls, chunks


def search(query, model, chunks, chunk_embeddings):
    """Rank pages by the best cosine similarity of their text chunks."""
    query_embedding = model.encode(
        query,
        convert_to_tensor=True,
        normalize_embeddings=True,
    )
    scores = util.cos_sim(query_embedding, chunk_embeddings)[0].cpu().tolist()

    best_by_url = {}
    for chunk, score in zip(chunks, scores):
        url = chunk["url"]
        if url not in best_by_url or score > best_by_url[url]["score"]:
            best_by_url[url] = {**chunk, "score": score}

    return sorted(best_by_url.values(), key=lambda result: result["score"], reverse=True)


def main():
    _, chunks = load_web_pages()
    if not chunks:
        print("No pages were indexed. Check urls.txt and your internet connection.")
        return

    print(f"Loading embedding model: {MODEL_NAME}")
    print("The first run may download the model and take a little while.")
    model = SentenceTransformer(MODEL_NAME)
    chunk_texts = [chunk["text"] for chunk in chunks]
    chunk_embeddings = model.encode(
        chunk_texts,
        convert_to_tensor=True,
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=False,
    )

    print("\nURL-based semantic search is ready. Type 'exit' to quit.")
    while True:
        query = input("\nSearch: ").strip()
        if query.lower() == "exit":
            break
        if not query:
            print("Enter a search phrase.")
            continue

        results = search(query, model, chunks, chunk_embeddings)
        for rank, result in enumerate(results[:MAX_RESULTS], start=1):
            snippet = result["text"][:240].rstrip()
            if len(result["text"]) > 240:
                snippet += "..."
            print(f"\n{rank}. {result['title']} (similarity: {result['score']:.3f})")
            print(result["url"])
            print(snippet)


if __name__ == "__main__":
    main()
