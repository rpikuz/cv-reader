import uuid


class Candidate:
    def __init__(self, name, email, phone):
        self.name = name
        self.email = email
        self.phone = phone
        self.id = uuid.uuid4()

    def __repr__(self):
        return f"Candidate(name={self.name}, email={self.email}, phone={self.phone})"
    
    def Id(self):
        return str(self.id)