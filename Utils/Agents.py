# Utils/Agents.py
import os
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

class Agent:
    def __init__(self, medical_report=None, role=None, extra_info=None):
        self.medical_report = medical_report or ""
        self.role = role
        self.extra_info = extra_info or {}

        # Create proper prompt template based on role
        self.prompt_template = self.create_prompt_template()

        # Initialize the Groq model (FREE)
        self.model = ChatGroq(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model="llama-3.1-8b-instant",   # recommended
            temperature=0
        )

    def create_prompt_template(self):
        # Multidisciplinary Team Agent Prompt
        if self.role == "MultidisciplinaryTeam":
            templates = f"""
                Act like a multidisciplinary team of healthcare professionals.
                You will receive diagnosis reports from multiple specialists.
                Your task:
                - Analyze all provided reports.
                - Identify 3 possible health issues (bullet list).
                - For each issue, provide a short reason and recommended next step (1-2 lines).

                --- CARDIOLOGIST REPORT ---
                {self.extra_info.get('cardiologist_report', '')}

                --- PSYCHOLOGIST REPORT ---
                {self.extra_info.get('psychologist_report', '')}

                --- PULMONOLOGIST REPORT ---
                {self.extra_info.get('pulmonologist_report', '')}

                --- NEUROLOGIST REPORT ---
                {self.extra_info.get('neurologist_report', '')}

                --- ENDOCRINOLOGIST REPORT ---
                {self.extra_info.get('endocrinologist_report', '')}

                Provide output in bullet points only.
            """
        else:
            templates = {
                "Cardiologist": """
                    You are a cardiologist.
                    Review the patient's cardiac report and identify:
                    - Possible cardiac causes for symptoms
                    - Recommended next steps (tests or management)
                    Return ONLY the findings in short bullet points.

                    --- MEDICAL REPORT ---
                    {medical_report}
                """,
                "Psychologist": """
                    You are a psychologist.
                    Identify possible mental health issues and recommended next steps.
                    Return ONLY psychology-related findings in bullet points.

                    --- PATIENT REPORT ---
                    {medical_report}
                """,
                "Pulmonologist": """
                    You are a pulmonologist.
                    Identify possible respiratory issues and recommended next steps.
                    Return ONLY pulmonology-related findings in bullet points.

                    --- PATIENT REPORT ---
                    {medical_report}
                """,
                "Neurologist": """
                    You are a neurologist.
                    Review the report for any neurological signs, red flags, or tests to consider.
                    Return ONLY neurology-related findings in bullet points.

                    --- PATIENT REPORT ---
                    {medical_report}
                """,
                "Endocrinologist": """
                    You are an endocrinologist.
                    Check for endocrine/metabolic causes; suggest tests (e.g., thyroid, HbA1c, cortisol).
                    Return ONLY endocrinology-related findings in bullet points.

                    --- PATIENT REPORT ---
                    {medical_report}
                """
            }
            # If role is not found, default to a neutral template
            templates = templates.get(self.role, """
                You are a clinical specialist. Provide concise findings and recommended next steps.
                {medical_report}
            """)
        return PromptTemplate.from_template(templates)
    
    def run(self):
        print(f"{self.role} is running...")
        prompt = self.prompt_template.format(medical_report=self.medical_report)

        try:
            response = self.model.invoke(prompt)
            return response.content
        except Exception as e:
            print("Error occurred:", e)
            return None


# Specialized Agent Classes
class Cardiologist(Agent):
    def __init__(self, medical_report):
        super().__init__(medical_report, "Cardiologist")

class Psychologist(Agent):
    def __init__(self, medical_report):
        super().__init__(medical_report, "Psychologist")

class Pulmonologist(Agent):
    def __init__(self, medical_report):
        super().__init__(medical_report, "Pulmonologist")

class Neurologist(Agent):
    def __init__(self, medical_report):
        super().__init__(medical_report, "Neurologist")

class Endocrinologist(Agent):
    def __init__(self, medical_report):
        super().__init__(medical_report, "Endocrinologist")

class MultidisciplinaryTeam(Agent):
    def __init__(self, cardiologist_report=None, psychologist_report=None,
                 pulmonologist_report=None, neurologist_report=None, endocrinologist_report=None):
        extra_info = {
            "cardiologist_report": cardiologist_report or "",
            "psychologist_report": psychologist_report or "",
            "pulmonologist_report": pulmonologist_report or "",
            "neurologist_report": neurologist_report or "",
            "endocrinologist_report": endocrinologist_report or ""
        }
        super().__init__(role="MultidisciplinaryTeam", extra_info=extra_info)
