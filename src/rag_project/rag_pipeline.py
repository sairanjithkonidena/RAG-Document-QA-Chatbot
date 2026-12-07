
from pypdf import PdfReader
import os

# PDF file location
pdf_path = os.path.join(
    "data",
    "documents",
     "Tutorialpdf.pdf"
)

# Read the PDF
reader = PdfReader(pdf_path)

# Extract text from all pages
text = ""

for page in reader.pages:
    text += page.extract_text() or ""

print("PDF text extracted successfully!")
print("\nExtracted Content:\n")
print(text)

from langchain_text_splitters import RecursiveCharacterTextSplitter

# Split extracted text into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_text(text)

print("\nTotal chunks created:", len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\n--- Chunk {i + 1} ---")
    print(chunk)

from langchain_chroma import Chroma

# Store text chunks in ChromaDB
vectorstore = Chroma.from_texts(
    texts=chunks,
    collection_name="rag_documents",
    persist_directory=os.path.join("data", "chroma_db")
)

print("\nChunks successfully stored in ChromaDB!")
print("Total stored chunks:", vectorstore._collection.count())
