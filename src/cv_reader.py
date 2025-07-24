import json
import os
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, load_index_from_storage
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb
from src.candidate import Candidate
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

def summarize_candidates():
    index = get_or_create_index()
    query_engine = index.as_query_engine()

    if not candidates:
        return "No candidates found."
    summary = []
    for candidate in candidates:
        response = query_engine.query(f"Summarize candidate {candidate.name} with ID {candidate.Id()}. Get the information about the candidate name , experience and his overall enriched summary on summary key and shorten summary version  on short_summary key. Use the candidate summary but enrich it with the analyzed experience and skills. Output the answer in the json format with array of skills, array of experience, and summary. Output should contain only json without any markup like ```json")
        print(response)
        cand = Candidate(
            name=candidate.name,
            email=candidate.email,
            phone=candidate.phone
        )
        json_response = json.loads(response.response)
        cand.SetSkills(json_response.get("skills", []))
        cand.SetExperience(json_response.get("experience", []))
        cand.SetSummary(json_response.get("summary", ""))
        cand.SetShortSummary(json_response.get("short_summary", ""))
        summary.append(cand)

    print("Summarized candidates:", summary)
    return summary

