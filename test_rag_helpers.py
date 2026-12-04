"""Tests retrieval routing and Gemini error handling without torch/faiss/network."""
import sys, types, importlib

# ---- stub heavy modules ----
for name in ["utils.pdf_reader", "utils.chunker", "utils.embeddings", "utils.vector_store"]:
    m = types.ModuleType(name)
    for fn in ["extract_text", "chunk_text", "create_embeddings", "create_vector_store"]:
        setattr(m, fn, lambda *a, **k: None)
    sys.modules[name] = m
sent = {}
fake_gem = types.ModuleType("utils.gemini")
fake_gem.ask_gemini = lambda q, ctx: (sent.update(q=q, ctx=ctx) or "ANSWER")
sys.modules["utils.gemini"] = fake_gem
rag = importlib.import_module("services.rag_service")

class Doc:  # minimal langchain Document
    def __init__(self, t): self.page_content = t
class Retriever:
    def __init__(self, fail_mmr, kw): self.fail, self.kw = fail_mmr, kw
    def invoke(self, q):
        if self.fail: raise RuntimeError("mmr unsupported")
        return [Doc("hit-%d" % i) for i in range(self.kw["k"])]
class Index:
    def __init__(self, fail_mmr=False): self.fail = fail_mmr; self.calls = []
    def as_retriever(self, search_type="similarity", search_kwargs=None):
        self.calls.append(search_type)
        return Retriever(self.fail and search_type == "mmr", search_kwargs)

chunks = ["c%d" % i for i in range(100)]

# broad question -> evenly spread sample, no retriever used
idx = Index()
rag.search_chunks("Summarize this document", chunks, idx)
assert idx.calls == [], idx.calls
assert sent["ctx"].count("\n\n") == 19  # 20 spread chunks
assert sent["ctx"].startswith("c0") and "c95" in sent["ctx"]
print("[PASS] broad question uses spread sample across whole document")

# normal question -> MMR retrieval
idx = Index()
rag.search_chunks("What is the chunk size?", chunks, idx)
assert idx.calls == ["mmr"]
assert sent["ctx"].startswith("hit-0")
print("[PASS] specific question uses MMR retrieval")

# MMR failure -> falls back to similarity
idx = Index(fail_mmr=True)
rag.search_chunks("What is the chunk size?", chunks, idx)
assert idx.calls == ["mmr", "similarity"]
print("[PASS] falls back to similarity search if MMR fails")

# broad-question detector
for q in ["Give me an overview", "what are the key points", "Explain the document", "main ideas?"]:
    assert rag.BROAD_QUESTION.search(q), q
for q in ["What is FAISS?", "Who is the author of chapter 2?"]:
    assert not rag.BROAD_QUESTION.search(q), q
print("[PASS] broad-question detector")

# ---- Gemini retry / error handling ----
import os, time
os.environ["GEMINI_API_KEY"] = "x"
gt = types.ModuleType("google"); gg = types.ModuleType("google.genai")
class FakeModels:
    def __init__(self, behaviour): self.b = behaviour; self.n = 0
    def generate_content(self, model, contents):
        r = self.b[min(self.n, len(self.b) - 1)]; self.n += 1
        if isinstance(r, Exception): raise r
        return types.SimpleNamespace(text=r)
holder = {"m": FakeModels(["init"])}
gg.Client = lambda api_key: types.SimpleNamespace(models=holder["m"])
gt.genai = gg
sys.modules["google"], sys.modules["google.genai"] = gt, gg
dm = types.ModuleType("dotenv"); dm.load_dotenv = lambda *a, **k: None; sys.modules["dotenv"] = dm
del sys.modules["utils.gemini"]
real = importlib.import_module("utils.gemini")
time.sleep = lambda s: None

class Rec(FakeModels):
    def __init__(self, behaviour):
        super().__init__(behaviour); self.models = []
    def generate_content(self, model, contents):
        self.models.append(model)
        return super().generate_content(model, contents)

# 503 once on the first model -> retried, then succeeds
holder["m"] = Rec([Exception("503 UNAVAILABLE overloaded"), "good answer"]); real.client.models = holder["m"]
assert real.ask_gemini("q", "c") == "good answer" and holder["m"].n == 2
print("[PASS] temporary 503 is retried and succeeds")

# first model overloaded twice -> falls back to the NEXT model
holder["m"] = Rec([Exception("503 UNAVAILABLE"), Exception("503 UNAVAILABLE"), "from second model"]); real.client.models = holder["m"]
out = real.ask_gemini("q", "c")
assert out == "from second model" and holder["m"].models[2] == real.MODELS[1], holder["m"].models
print("[PASS] overloaded model falls back to the next model")

# unknown model name (404) -> skipped immediately
holder["m"] = Rec([Exception("404 NOT_FOUND model"), "ok"]); real.client.models = holder["m"]
assert real.ask_gemini("q", "c") == "ok" and holder["m"].models == real.MODELS[:2]
print("[PASS] 404 model is skipped without retrying")

# every model busy -> friendly message (no raw error dump)
holder["m"] = Rec([Exception("503 UNAVAILABLE")]); real.client.models = holder["m"]
out = real.ask_gemini("q", "c")
assert "very busy" in out and "503" not in out and holder["m"].n == len(real.MODELS) * 2, (out, holder["m"].n)
print("[PASS] all models busy -> friendly message")

# quota on every model
holder["m"] = Rec([Exception("429 RESOURCE_EXHAUSTED")]); real.client.models = holder["m"]
out = real.ask_gemini("q", "c"); assert "rate limit" in out
print("[PASS] quota error gives a friendly message")

# bad key -> stops immediately
holder["m"] = Rec([Exception("400 API key not valid")]); real.client.models = holder["m"]
out = real.ask_gemini("q", "c"); assert "API key" in out and holder["m"].n == 1
print("[PASS] bad API key gives a clear message without retrying")
print("\nAll helper tests passed.")
