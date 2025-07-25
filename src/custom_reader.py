import json
import uuid
from llama_index.readers.file.docs.base import PDFReader
from llama_index.core.readers.file.base import BaseReader
from llama_index.core import Document, Settings

from src.candidate import Candidate

class CustomReader(BaseReader):
    def __init__(self, candidates):
        self.candidates = candidates
        self._pdf_reader = PDFReader()

    def load_data(self, file_name, extra_info=None):
        print(f"Processing files: {file_name}")
        llm = Settings.llm
        docs = self._pdf_reader.load_data(file_name, extra_info=extra_info)
        res = llm.complete(
            f"Generate name, email and phone number for the candidate based on the following information: {docs}" +
                        "Format the output as the json object with keys: name, email, phone. Output should contain only JSON object without any additional text. Do not add any markup like ```json" +
                        "Sample output: \{'name': 'name', 'email': 'email', 'phone': 'phone'\}",)
        print(res)
        can = json.loads(res.text)
        candidate = Candidate(
            name=can["name"],
            email=can["email"],
            phone=can["phone"]
        )
        print(f"Created candidate: {candidate}")
        self.candidates.append(candidate)
        for doc in docs:
            doc.metadata["file_name"] = file_name
            doc.metadata["candidate_id"] = candidate.Id()
            doc.metadata["candidate_name"] = candidate.Name()
            doc.metadata["candidate_email"] = candidate.Email()
            doc.metadata["candidate_phone"] = candidate.Phone()
        return docs