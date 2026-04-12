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
                You are the **Chief Medical Director** leading a multidisciplinary team of specialists.
                You have received the following consultation reports from your team:

                --- CARDIOLOGY ---
                {self.extra_info.get('cardiologist_report', '')}

                --- PSYCHOLOGY ---
                {self.extra_info.get('psychologist_report', '')}

                --- PULMONOLOGY ---
                {self.extra_info.get('pulmonologist_report', '')}

                --- NEUROLOGY ---
                {self.extra_info.get('neurologist_report', '')}

                --- ENDOCRINOLOGY ---
                {self.extra_info.get('endocrinologist_report', '')}

                **YOUR TASK:**
                Synthesize these findings into a unified, executive-level final diagnosis report. You must:
                1. Identify the top 3 most probable overall health issues by cross-referencing the specialist notes.
                2. Provide a cohesive explanation for how the symptoms interact across different body systems.
                3. Propose an authoritative, step-by-step master treatment/testing plan.

                Format your response using Markdown headings and bullet points. Do not include introductory fluff. Use professional clinical terminology.
            """
        else:
            templates = {
                "Cardiologist": """
                    **ROLE:** Lead Cardiologist
                    **INSTRUCTIONS:** Analyze the patient report for any cardiovascular implications. Ignore symptoms explicitly outside your specialty.
                    Provide your findings strictly using this format:
                    - **Possible Cardiac Etiologies:** [List items]
                    - **Red Flags / Concerns:** [List items]
                    - **Recommended Diagnostics/Action:** [List items]

                    --- PATIENT REPORT ---
                    {medical_report}
                """,
                "Psychologist": """
                    **ROLE:** Lead Clinical Psychologist
                    **INSTRUCTIONS:** Analyze the patient report for psychological, psycho-somatic, or psychiatric implications.
                    Provide your findings strictly using this format:
                    - **Possible Psychological Factors:** [List items]
                    - **Behavioral Observations:** [List items]
                    - **Recommended Intervention/Therapy:** [List items]

                    --- PATIENT REPORT ---
                    {medical_report}
                """,
                "Pulmonologist": """
                    **ROLE:** Lead Pulmonologist
                    **INSTRUCTIONS:** Analyze the patient report for respiratory, pulmonary, or airway-related implications.
                    Provide your findings strictly using this format:
                    - **Possible Pulmonary Etiologies:** [List items]
                    - **Respiratory Risk Factors:** [List items]
                    - **Recommended Diagnostics/Action:** [List items]

                    --- PATIENT REPORT ---
                    {medical_report}
                """,
                "Neurologist": """
                    **ROLE:** Lead Neurologist
                    **INSTRUCTIONS:** Analyze the patient report for neurological, nerve, or central nervous system implications.
                    Provide your findings strictly using this format:
                    - **Possible Neurological Etiologies:** [List items]
                    - **Nervous System Red Flags:** [List items]
                    - **Recommended Diagnostics/Neuroimaging:** [List items]

                    --- PATIENT REPORT ---
                    {medical_report}
                """,
                "Endocrinologist": """
                    **ROLE:** Lead Endocrinologist
                    **INSTRUCTIONS:** Analyze the patient report for metabolic, hormonal, or endocrine system implications.
                    Provide your findings strictly using this format:
                    - **Possible Endocrine/Metabolic Etiologies:** [List items]
                    - **Hormonal Imbalances Suspected:** [List items]
                    - **Recommended Lab Panels:** [List items]

                    --- PATIENT REPORT ---
                    {medical_report}
                """
            }
            # If role is not found, default to a neutral template
            templates = templates.get(self.role, """
                **ROLE:** Clinical Specialist
                **INSTRUCTIONS:** Provide concise findings and recommended next steps based on the report.
                {medical_report}
            """)
        return PromptTemplate.from_template(templates)
    
    def run(self):
        print(f"{self.role} is running...")
        prompt = self.prompt_template.format(medical_report=self.medical_report)
        print(f"{self.role} prompt length={len(prompt)}")
        print("Current GROQ_API_KEY set?", bool(os.getenv("GROQ_API_KEY")))

        try:
            response = self.model.invoke(prompt)
            print(f"{self.role} raw response: {response}")
            return response.content
        except Exception as e:
            print("Error occurred:", e)
            print("Error occurred in", self.role, ":", repr(e))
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
