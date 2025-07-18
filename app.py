import logging
import os
import sys
from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.llms.azure_openai import AzureOpenAI
from llama_index.embeddings.azure_openai import AzureOpenAIEmbedding
from src.cv_reader import get_or_create_index
from src.candidates import candidates
import streamlit as st

load_dotenv()
logging.basicConfig(
    stream=sys.stdout, level=logging.INFO
)  # logging.DEBUG for more verbose output
logging.getLogger().addHandler(logging.StreamHandler(stream=sys.stdout))

api_key = os.getenv("AZURE_OPENAI_API_KEY")
azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_version = os.getenv("AZURE_OPENAI_API_VERSION")


llm = AzureOpenAI(
    model="gpt-4o-mini",
    deployment_name="gpt-4o-mini",
    api_key=api_key,
    azure_endpoint=azure_endpoint,
    api_version=api_version,
)

# You need to deploy your own embedding model as well as your own chat completion model
embed_model = AzureOpenAIEmbedding(
    model="text-embedding-3-small",
    deployment_name="text-embedding-3-small",
    api_key=api_key,
    azure_endpoint=azure_endpoint,
    api_version=api_version,
    embed_batch_size=100
)
Settings.llm = llm
Settings.embed_model = embed_model

@st.cache_resource
def load_data():
    """
    Load data from the specified directory and create an index.
    """
    index = get_or_create_index()
    return index

if __name__ == "__main__":
    index = load_data()
    st.session_state.candidates = candidates
    query_engine = index.as_query_engine()


    st.title("CV Reader")
    st.write("This application reads CVs from a specified directory and extracts candidate information.")
    st.data_editor(
        candidates,
        column_config={
            "Candidates": st.column_config.Column(
                "Candidates",
            
                width="medium",
                required=True,
                disabled=True
            )
        },
        hide_index=True,
        num_rows="dynamic",
    )