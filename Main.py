# main.py (CLI runner)
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed
from Utils.Agents import Cardiologist, Psychologist, Pulmonologist, Neurologist, Endocrinologist, MultidisciplinaryTeam
import os
import argparse

load_dotenv(dotenv_path="apikey.env")

def run_agents_on_text(medical_text, selected=None):
    if selected is None:
        selected = ["Cardiologist", "Psychologist", "Pulmonologist"]

    agent_map = {}
    for s in selected:
        if s == "Cardiologist":
            agent_map[s] = Cardiologist(medical_text)
        elif s == "Psychologist":
            agent_map[s] = Psychologist(medical_text)
        elif s == "Pulmonologist":
            agent_map[s] = Pulmonologist(medical_text)
        elif s == "Neurologist":
            agent_map[s] = Neurologist(medical_text)
        elif s == "Endocrinologist":
            agent_map[s] = Endocrinologist(medical_text)

    responses = {}
    with ThreadPoolExecutor(max_workers=min(6, len(agent_map))) as ex:
        futures = {ex.submit(agent.run): role for role, agent in agent_map.items()}
        for f in as_completed(futures):
            role = futures[f]
            try:
                res = f.result()
            except Exception as e:
                res = f"{role} error: {e}"
            responses[role] = res or f"{role} did not return a response."

    team_agent = MultidisciplinaryTeam(
        cardiologist_report=responses.get("Cardiologist", ""),
        psychologist_report=responses.get("Psychologist", ""),
        pulmonologist_report=responses.get("Pulmonologist", ""),
        neurologist_report=responses.get("Neurologist", ""),
        endocrinologist_report=responses.get("Endocrinologist", "")
    )
    summary = team_agent.run() or "No combined summary could be generated."

    # Save
    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", "final_diagnosis.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("=== Individual Specialist Results ===\n\n")
        for role, content in responses.items():
            f.write(f"--- {role} ---\n")
            f.write((content or "No response.") + "\n\n")
        f.write("=== Combined Summary ===\n\n")
        f.write(summary + "\n")
    return out_path, responses, summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", "-f", help="Path to medical report txt file", required=False)
    parser.add_argument("--specialists", nargs="+", help="List of specialists to run", required=False)
    args = parser.parse_args()

    print("Loaded GROQ_API_KEY:", os.getenv("GROQ_API_KEY"))
    print("Loaded OPENAI_API_KEY:", os.getenv("OPENAI_API_KEY"))

    text = ""
    if args.file:
        if not os.path.exists(args.file):
            raise FileNotFoundError(f"File not found: {args.file}")
        with open(args.file, "r", encoding="utf-8") as fh:
            text = fh.read()
    else:
        print("No file provided. Please provide --file or use the Streamlit UI.")
        exit(1)

    path, responses, summary = run_agents_on_text(text, selected=args.specialists)
    print(f"Results saved to {path}")
    print("Summary:")
    print(summary)
