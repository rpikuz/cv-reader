import json
import os
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.tools import FunctionTool, QueryEngineTool
from llama_index.core.agent import ReActAgent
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

    def general_question(query: str) -> str:
        """
        General question to the index.
        """
        llm = Settings.llm

        res = llm.complete(
            f"Answer to this quesion as general knowledge assistant: {query}",)

        return res.text
    
    def multiply(x: int) -> int:
        """
        Multiplies the input by 2.
        """
        print(f"Multiplying {x} by 2 using the multiply function.")
        return x * 2    
    general_tool = FunctionTool.from_defaults(
        general_question,
        name="general_question",
        description="Tool for general knowledge related quesions.",
    )

    def candidates_tools(query: str) -> str:
        """
        Tool for questions related to the candidates information.
        """
        response = query_engine.query(f"Search the information about the candidates, their experience, skills, and other information extracted from the CVs. You can also ask about the candidates in general, like how many candidates are there. Use the information extracted from the CVs to answer the questions and provide the details about found candidate. Extract additional information about candidate from the metadata and provide it.Answer to the question and specify the name and email the found candidate if any: {query}")
        return response.response

    multiply_tool = FunctionTool.from_defaults(
        lambda x: x * 2,
        name="multiply",
        description="Multiplies the input by 2.",
    )

    docs_tool  = FunctionTool.from_defaults(
        candidates_tools,
        name="Docs",
        description=("Tool for questions related to the candidates information.",
        "You can ask about the candidates, their experience, skills, and other information extracted from the CVs."
        "You can also ask about the candidates in general, like how many candidates are there",
        "Use the information extracted from the CVs to answer the questions and provide the details about found candidate")
    )

    agent = ReActAgent.from_tools(
        tools=[general_tool, docs_tool, multiply_tool],
        llm=Settings.llm,
        verbose=True,
    )
 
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
    return summary, agent, query_engine

