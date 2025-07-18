import os
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, load_index_from_storage
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb
from src.candidates import candidates

from src.custom_reader import CustomReader

PDF_DIR = "./cvs"  # Folder with your PDFs
COLLECTION_NAME = "cv_collection"

def get_or_create_index():
    # Initialize ChromaDB persistent client
    chroma_client = chromadb.Client()
    chroma_collection = chroma_client.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

    print("Get files")

    files = [
        os.path.join(root, name) 
        for root, _, filenames in os.walk(PDF_DIR)
        for name in filenames if name.endswith('.pdf')
    ]
    print(files)
  
    print("Parse PDFs and create new index")
    # Parse PDFs and create new index

    documents = SimpleDirectoryReader(input_files=files, file_extractor={".pdf": CustomReader(candidates)}).load_data()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
    print("Created new index and stored in ChromaDB.")
    return index

