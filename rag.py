import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

DOCS_DIR = "./docs"
PERSIST_DIR = "./vector_db"
COLLECTION_NAME = "academic_appeals_policies"

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = Chroma(
    embedding_function=embeddings,
    persist_directory=PERSIST_DIR,
    collection_name=COLLECTION_NAME,
)

def ingest_policy_docs(docs_dir: str = DOCS_DIR) -> int:
    os.makedirs(docs_dir, exist_ok=True)
    pdf_files = [f for f in os.listdir(docs_dir) if f.lower().endswith(".pdf")]
    if not pdf_files:
        return 0

    all_docs = []
    for fname in pdf_files:
        loader = PyPDFLoader(os.path.join(docs_dir, fname))
        pages = loader.load()
        for p in pages:
            p.metadata["source_file"] = fname
        all_docs.extend(pages)

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=150)
    chunks = splitter.split_documents(all_docs)

    # Avoid duplicating identical chunks on repeated runs
    existing = vector_store.get(include=[])
    if not existing.get("ids"):
        vector_store.add_documents(chunks)

    return len(chunks)

def search_policies(query: str, k: int = 4) -> str:
    results = vector_store.similarity_search(query, k=k)
    if not results:
        return "No policy documents indexed yet in ./docs."
    formatted = []
    for i, doc in enumerate(results, 1):
        src = doc.metadata.get("source_file", "policy_doc")
        page = doc.metadata.get("page", "?")
        formatted.append(f"[{i}] ({src}, p.{page}): {doc.page_content.strip()}")
    return "\n\n".join(formatted)

if __name__ == "__main__":
    count = ingest_policy_docs()
    print(f"Indexed {count} policy chunks.")