import logging
import os
import sys
from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.llms.azure_openai import AzureOpenAI
from llama_index.embeddings.azure_openai import AzureOpenAIEmbedding
from src.cv_reader import get_or_create_index, summarize_candidates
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
    return summarize_candidates()


if __name__ == "__main__":
    candidates, agent, query_engine = load_data()
    st.session_state.agent = agent
    st.session_state.query_engine = query_engine
    st.session_state.candidates = candidates

    st.title("CV Reader")
    st.write("This application reads CVs from a specified directory and extracts candidate information.")
    for candidate in st.session_state.candidates:
        with st.container():
            st.subheader(f"Candidate ID: {candidate.Id()}")
            st.write(f"Name: {candidate.Name()}")
            st.write(f"Email: {candidate.Email()}")
            st.write(f"Phone: {candidate.Phone()}")
            with st.expander(candidate.ShortSummary() or "Short Summary"):
                st.write(f"Summary: {candidate.Summary()}")
                st.write(f"Skills: {candidate.Skills()}")
                st.write(f"Experience: {candidate.Experience()}")
                st.image("https://static.streamlit.io/examples/dice.jpg")

    st.session_state.messages = st.session_state.get("messages", [])

    if prompt := st.chat_input("Ask a question about the candidates or general knowledge..."):
        response = st.session_state.agent.chat(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.session_state.messages.append({"role": "assistant", "content": response.response})   


    for message in st.session_state.messages:
        if message["role"] == "user":
            st.chat_message("user").write(message["content"])
        else:
            st.chat_message("assistant").write(message["content"])
    