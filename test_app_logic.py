"""
Stubs out services.rag_service (which otherwise pulls in torch,
sentence-transformers, faiss and the Gemini SDK) so we can exercise
app.py's Flask routing / control-flow logic in isolation.
"""
import io
import sys
import types

# ---- Build a fake services.rag_service module before app.py imports it ----
calls = {}

def fake_process_pdfs(pdf_paths):
    calls["process_pdfs"] = list(pdf_paths)
    return (["chunk1", "chunk2"], ["emb1", "emb2"], object())

def fake_search_chunks(question, chunks, index):
    calls["search_chunks"] = (question, chunks)
    return f"Fake answer for: {question}"

fake_rag_service = types.ModuleType("services.rag_service")
fake_rag_service.process_pdfs = fake_process_pdfs
fake_rag_service.search_chunks = fake_search_chunks

fake_services_pkg = types.ModuleType("services")
fake_services_pkg.rag_service = fake_rag_service

sys.modules["services"] = fake_services_pkg
sys.modules["services.rag_service"] = fake_rag_service

# ---- Now import the real app ----
import app as appmod

client = appmod.app.test_client()

def reset_state():
    appmod.chunks = None
    appmod.embeddings = None
    appmod.index = None
    calls.clear()

# 1) GET request should render fine with no message/answer
reset_state()
resp = client.get("/")
assert resp.status_code == 200
assert b"AI Document Assistant" in resp.data
print("[PASS] GET / renders the page")

# 2) POST with a question but no PDF uploaded yet -> should ask for upload
reset_state()
resp = client.post("/", data={"question": "What is this about?"})
assert resp.status_code == 200
assert b"Please upload a PDF before asking a question." in resp.data
print("[PASS] Question without prior upload is handled")

# 3) POST with multiple PDFs + a question -> both files saved & processed,
#    and the question is answered using the processed chunks/index
reset_state()
data = {
    "pdf": [
        (io.BytesIO(b"%PDF-1.4 fake content 1"), "doc1.pdf"),
        (io.BytesIO(b"%PDF-1.4 fake content 2"), "doc2.pdf"),
    ],
    "question": "Summarize the documents",
}
resp = client.post("/", data=data, content_type="multipart/form-data")
assert resp.status_code == 200
assert "process_pdfs" in calls, "process_pdfs was never called"
assert len(calls["process_pdfs"]) == 2, f"expected 2 pdf paths, got {calls['process_pdfs']}"
assert calls["search_chunks"][0] == "Summarize the documents"
assert b"Fake answer for: Summarize the documents" in resp.data
assert b"2 PDF(s) uploaded and processed successfully" in resp.data
print("[PASS] Multi-file upload + question flow works end-to-end")

# 4) POST with an invalid (non-pdf) file -> rejected with a clear message
reset_state()
data = {
    "pdf": [(io.BytesIO(b"not a pdf"), "notes.txt")],
    "question": "irrelevant",
}
resp = client.post("/", data=data, content_type="multipart/form-data")
assert resp.status_code == 200
assert b"Please upload PDF files only" in resp.data
assert "process_pdfs" not in calls
print("[PASS] Non-PDF upload is rejected")

# 5) Asking a second question re-uses already-processed chunks/index
#    without needing to re-upload
reset_state()
appmod.chunks = ["existing chunk"]
appmod.embeddings = ["existing emb"]
appmod.index = object()
resp = client.post("/", data={"question": "Follow-up question"})
assert resp.status_code == 200
assert "process_pdfs" not in calls  # no new upload needed
assert calls["search_chunks"][0] == "Follow-up question"
assert b"Fake answer for: Follow-up question" in resp.data
print("[PASS] Follow-up question reuses existing index without re-upload")

print("\nAll logic tests passed.")
