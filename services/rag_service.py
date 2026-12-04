import re

from utils.pdf_reader import extract_text
from utils.chunker import chunk_text
from utils.embeddings import create_embeddings
from utils.vector_store import create_vector_store
from utils.gemini import ask_gemini


def process_pdf(pdf_path):
    return process_pdfs([pdf_path])


def process_pdfs(pdf_paths):

    all_chunks = []

    for pdf_path in pdf_paths:

        text = extract_text(pdf_path)

        if not text.strip():
            raise ValueError(
                f"No extractable text found in '{pdf_path}'. "
                "It may be a scanned/image-only PDF (OCR is not "
                "supported yet)."
            )

        chunks = chunk_text(text)

        all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError(
            "No text could be extracted from the uploaded PDF(s)."
        )

    embeddings = create_embeddings(all_chunks)

    index = create_vector_store(
        all_chunks,
        embeddings
    )

    return all_chunks, embeddings, index


BROAD_QUESTION = re.compile(
    r"\b(summar\w*|overview|overall|main (points?|ideas?|topics?)|key (points?|takeaways?)|"
    r"(what|which) (is|are) (this|the) (document|pdf|file|documents|pdfs|files)|"
    r"(about|explain|describe) (this|the) (document|pdf|file|documents|pdfs|files)|tell me about)\b",
    re.IGNORECASE,
)


def _spread(chunks, n):
    """Pick n evenly spaced chunks so a broad question sees the whole document(s)."""
    if len(chunks) <= n:
        return list(chunks)
    step = len(chunks) / n
    return [chunks[int(i * step)] for i in range(n)]


def search_chunks(question, chunks, index):

    # Retrieve more candidates when the index holds more chunks (e.g.
    # several PDFs merged together), so relevant content from any one
    # document isn't crowded out by a fixed low k.
    k = min(15, max(6, len(chunks) // 20))

    if BROAD_QUESTION.search(question):
        # Summary / overview questions have no specific topic to match, so
        # similarity search returns random chunks. Give the model an even
        # sample of the whole document(s) instead.
        selected = _spread(chunks, 20)
    else:
        try:
            # MMR = relevant AND diverse, so one passage repeated many times
            # (or one PDF) does not fill every slot.
            retriever = index.as_retriever(
                search_type="mmr",
                search_kwargs={"k": k, "fetch_k": max(k * 4, 30), "lambda_mult": 0.7},
            )
            documents = retriever.invoke(question)
        except Exception:
            retriever = index.as_retriever(search_kwargs={"k": k})
            documents = retriever.invoke(question)
        selected = [document.page_content for document in documents]

    print("QUESTION:", question)
    print("=" * 50)
    print("Retrieved Chunks")
    print("=" * 50)

    for text in selected:
        print(text)
        print("-" * 50)

    context = "\n\n".join(selected)

    answer = ask_gemini(question, context)

    return answer
