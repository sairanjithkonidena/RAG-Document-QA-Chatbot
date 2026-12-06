
from langchain_chroma import Chroma
from answer_generator import generate_answer

# Connect to ChromaDB
vectorstore = Chroma(
    collection_name="rag_documents",
    persist_directory="./chroma_db"
)

# User question
query = "What are Python's data types?"

# Retrieve relevant chunks
results = vectorstore.similarity_search(query, k=3)

# Generate an answer
answer = generate_answer(query, results)

print("\nFinal Answer:")
print(answer)
