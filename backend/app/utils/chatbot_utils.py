import os
from dotenv import load_dotenv
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import HuggingFaceHub
from langchain.chains import RetrievalQA

# --------------------------
# 1️⃣  Load .env and Hugging Face Token
# --------------------------
load_dotenv()  # ✅ This will load variables from .env file

hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
if not hf_token:
    raise ValueError("❌ HUGGINGFACEHUB_API_TOKEN not found in .env file")

os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

# --------------------------
# 2️⃣  Load Hugging Face Embeddings
# --------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# --------------------------
# 3️⃣  Load the FAISS Vector Store
# --------------------------
try:
    vectorstore = FAISS.load_local(
        "vectorstore",
        embeddings,
        allow_dangerous_deserialization=True
    )
    print("✅ Vector store loaded successfully!")
except Exception as e:
    print("❌ Error loading vectorstore:", e)
    raise

# --------------------------
# 4️⃣  Initialize Hugging Face LLM
# --------------------------
llm = HuggingFaceHub(
    repo_id="google/flan-t5-base",   # lightweight, great for QA
    model_kwargs={"temperature": 0.1, "max_new_tokens": 512}
)

# --------------------------
# 5️⃣  Build Retrieval QA Chain
# --------------------------
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True
)

# --------------------------
# 6️⃣  Define Chat Function
# --------------------------
def ask_chatbot(query: str) -> str:
    """Ask a question to the chatbot and get an answer with source context."""
    if not query.strip():
        return "⚠️ Please enter a valid question."

    result = qa_chain(query)
    answer = result["result"]
    
    # Optional: print the sources
    sources = result.get("source_documents", [])
    if sources:
        print("\n📚 Sources used:")
        for i, doc in enumerate(sources, 1):
            print(f"  {i}. {doc.metadata.get('source', 'Unknown')}")

    return answer

# --------------------------
# 7️⃣  Example Usage
# --------------------------
if __name__ == "__main__":
    while True:
        q = input("\n❓ Ask something (or type 'exit'): ")
        if q.lower() == "exit":
            break
        print("\n🤖 Answer:", ask_chatbot(q))
