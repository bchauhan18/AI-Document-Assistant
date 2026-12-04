# AI-Document-Assistant (DocuRAG)

A Retrieval-Augmented Generation (RAG) chatbot built with **Flask**,
**LangChain**, **FAISS** and **Google Gemini**. Upload one or more PDF
documents and ask natural-language questions about their contents —
answers are generated strictly from the retrieved document context.

## How it works

1. **Upload** — PDF(s) are saved to `uploads/`.
2. **Extract** — text is pulled from each PDF with `pypdf`.
3. **Chunk** — text is split into overlapping ~500-character chunks
   (`langchain_text_splitters.RecursiveCharacterTextSplitter`).
4. **Embed** — chunks are embedded with
   `sentence-transformers/all-MiniLM-L6-v2` via `langchain_huggingface`.
5. **Index** — embeddings are stored in a FAISS vector index
   (`langchain_community.vectorstores.FAISS`).
6. **Retrieve & Answer** — on each question, the top-matching chunks are
   retrieved and passed as context to Gemini (`gemini-flash-latest`),
   which answers only from that context.

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your Gemini API key
#    Create a .env file in the project root with:
#    GEMINI_API_KEY=your_key_here

# 4. Run the app
python app.py
```

Then open `http://127.0.0.1:5000` in your browser.

## Usage

- Select one or more PDF files (multi-file upload is supported).
- Type a question and click **Ask Question**.
- The first submission processes and indexes the PDF(s); afterwards you
  can keep asking follow-up questions without re-uploading, as long as
  the server keeps running.
- Uploading new PDF(s) replaces the current index.

## Notes / current limitations

- Session state (the processed index) is kept **in memory** on the
  server, not per-browser-session — fine for local/single-user use, not
  for a multi-user deployment.
- Scanned/image-only PDFs with no extractable text are rejected with a
  clear error (OCR is not implemented).
- No persistence between server restarts — re-upload after restarting.

## Testing without the full ML stack

`test_app_logic.py` stubs out the RAG pipeline (no torch /
sentence-transformers / faiss required) so you can verify the Flask
upload -> process -> answer flow quickly:

```bash
python test_app_logic.py
```

## Project structure

```
app.py                  Flask routes / request handling
services/rag_service.py Orchestrates extract -> chunk -> embed -> index -> retrieve
utils/pdf_reader.py      PDF text extraction (pypdf)
utils/chunker.py         Text chunking (LangChain splitter)
utils/embeddings.py      Sentence-transformer embeddings
utils/vector_store.py    FAISS vector store
utils/gemini.py          Gemini API call + grounded-answer prompt
templates/index.html     UI
```
