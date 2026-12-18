# URL-Based Semantic Search Engine

A small command-line search engine that fetches pages from a URL list, extracts their readable text, and uses pretrained text embeddings to rank pages by how closely their meaning matches your query.

## Run on Windows

1. Edit `urls.txt` and add one public HTTP or HTTPS page URL per line.
2. Open Command Prompt in this folder and install the dependencies:

   ```cmd
   py -m pip install -r requirements.txt
   ```

3. Start the search engine:

   ```cmd
   py search_engine.py
   ```

You can also double-click `run_search_engine.bat`. The install downloads several Python packages, including PyTorch; the first run also downloads the embedding model. Both steps need internet access.

## How it works

- Downloads each URL listed in `urls.txt` and extracts visible text from its HTML page.
- Splits long pages into smaller text chunks and embeds each chunk once at startup.
- Embeds each query and compares it with page chunks using cosine similarity.
- Shows the best matching URL with a text excerpt. When a page has multiple matching chunks, it appears only once.

The score is a ranking signal, not a probability. This is a prototype for a small, manually selected URL collection. Some websites block automated requests or render their text with JavaScript, so those pages may fail or return little content. Use pages you are allowed to access, and respect their terms.

## Example searches

- `How do search systems find relevant information?`
- `How does Python help automate tasks?`
- `What is a compiler and how does it translate a program?`
