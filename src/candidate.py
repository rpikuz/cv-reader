import uuid


class Candidate:
    def __init__(self, name, email, phone):
        self.name = name
        self.email = email
        self.phone = phone
        self.id = uuid.uuid4()

    def __repr__(self):
        return f"Candidate(id={self.id}, name={self.name}, email={self.email}, phone={self.phone})"
    
    def SetSkills(self, skills):
        self.skills = skills
    def SetExperience(self, experience):
        self.experience = experience
    def Skills(self):
        return self.skills if hasattr(self, 'skills') else []
    def Experience(self):
        return self.experience if hasattr(self, 'experience') else []
    
    def SetSummary(self, summary):
        self.summary = summary

    def SetShortSummary(self, short_summary):
        self.short_summary = short_summary
    
    def ShortSummary(self):
        return self.short_summary if hasattr(self, 'short_summary') else ""
    
    def Summary(self):
        return self.summary if hasattr(self, 'summary') else ""

    def Name(self):
        return self.name
    def Email(self):
        return self.email
    def Phone(self):
        return self.phone

    def Id(self):
        return str(self.id)