import streamlit as st
import os
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed
from Utils.Agents import (
    Cardiologist,
    Psychologist,
    Pulmonologist,
    Neurologist,
    Endocrinologist,
    MultidisciplinaryTeam
)
from fpdf import FPDF
import datetime

# -----------------------------
# Environment
# -----------------------------
load_dotenv(dotenv_path="apikey.env")
os.makedirs("results", exist_ok=True)
os.makedirs("fonts", exist_ok=True)

st.set_page_config(page_title="AI Medical Multi-Agent", layout="wide")

st.title("🩺 AI Multi-Specialist Medical Diagnostic Assistant")
st.write("Upload or paste a medical report, choose specialists, and generate an AI-powered diagnosis report.")

# -----------------------------
# Safe MultiCell for Unicode text
# -----------------------------
def safe_multicell(pdf, w, h, text):
    if not text:
        pdf.multi_cell(w, h, "")
        return
    
    processed = []
    for word in text.split():
        if len(word) > 60:  # long word, force split
            chunks = [word[i:i+60] for i in range(0, len(word), 60)]
            processed.extend(chunks)
        else:
            processed.append(word)

    final_text = " ".join(processed)
    pdf.multi_cell(w, h, final_text)

# -----------------------------
# Generate PDF (Unicode Safe)
# -----------------------------
def generate_pdf(report_title, patient_text, responses, summary_text):

    font_path = "fonts/DejaVuSans.ttf"
    if not os.path.exists(font_path):
        raise FileNotFoundError(
            "Font file 'DejaVuSans.ttf' not found in /fonts folder. "
            "Download it and place it inside AI-AGENTS-FOR-MEDICAL-DIAGNOSTICS/fonts/"
        )

    now = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    filename = f"results/diagnosis_{now}.pdf"

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Load Unicode font
    pdf.add_font("DejaVu", "", font_path, uni=True)
    pdf.set_font("DejaVu", "", 16)

    # Title
    safe_multicell(pdf, 0, 10, report_title)
    pdf.ln(4)

    # Patient Input
    pdf.set_font("DejaVu", "", 12)
    pdf.cell(0, 8, "Patient Input:", ln=True)
    pdf.set_font("DejaVu", "", 10)
    safe_multicell(pdf, 0, 5, patient_text)
    pdf.ln(4)

    # Specialist Reports
    for role, content in responses.items():
        pdf.set_font("DejaVu", "", 12)
        pdf.cell(0, 8, f"{role} Findings:", ln=True)
        pdf.set_font("DejaVu", "", 10)
        safe_multicell(pdf, 0, 5, content or "No response.")
        pdf.ln(3)

    # Summary
    pdf.set_font("DejaVu", "", 12)
    pdf.cell(0, 8, "Multidisciplinary Summary:", ln=True)
    pdf.set_font("DejaVu", "", 10)
    safe_multicell(pdf, 0, 5, summary_text or "No summary.")
    pdf.output(filename)

    return filename

# -----------------------------
# UI INPUT SECTION
# -----------------------------
st.header("Patient Input")
upload = st.file_uploader("Upload medical report (.txt)", type=["txt"])
manual_input = st.text_area("Or paste the medical report/symptoms here:", height=200)

# -----------------------------
# Specialist Selector
# -----------------------------
st.header("Choose Specialists")

specialist_list = [
    "Cardiologist",
    "Psychologist",
    "Pulmonologist",
    "Neurologist",
    "Endocrinologist"
]

specialists = st.multiselect(
    "Select specialists to run:",
    options=specialist_list,
    default=["Cardiologist", "Psychologist", "Pulmonologist"]
)

run_btn = st.button("Run Agents & Generate Report")

# -----------------------------
# File Reader
# -----------------------------
def read_uploaded(uploaded_file):
    try:
        return uploaded_file.read().decode("utf-8")
    except:
        try:
            return uploaded_file.read().decode("latin-1")
        except:
            return ""

# -----------------------------
# Run When Button Clicked
# -----------------------------
if run_btn:

    if upload is None and not manual_input.strip():
        st.error("Please upload or paste a medical report before running.")
        st.stop()

    if not specialists:
        st.error("Please select at least one specialist.")
        st.stop()

    # Combine text sources
    user_text = ""
    if upload:
        user_text = read_uploaded(upload)
    if manual_input.strip():
        user_text = user_text + "\n\n" + manual_input

    with st.spinner("⏳ Running selected specialists..."):
        # Instantiate chosen agents
        agent_map = {}
        for s in specialists:
            if s == "Cardiologist":
                agent_map[s] = Cardiologist(user_text)
            elif s == "Psychologist":
                agent_map[s] = Psychologist(user_text)
            elif s == "Pulmonologist":
                agent_map[s] = Pulmonologist(user_text)
            elif s == "Neurologist":
                agent_map[s] = Neurologist(user_text)
            elif s == "Endocrinologist":
                agent_map[s] = Endocrinologist(user_text)

        # Run Agents concurrently
        responses = {}
        with ThreadPoolExecutor(max_workers=len(agent_map)) as executor:
            futures = {executor.submit(agent.run): name for name, agent in agent_map.items()}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    responses[name] = future.result() or "No response."
                except Exception as e:
                    responses[name] = f"Error: {e}"

        st.success("Specialist analysis completed.")

    # Generate final multidisciplinary summary
    with st.spinner("🧠 Generating Multidisciplinary Summary..."):
        team_agent = MultidisciplinaryTeam(
            cardiologist_report=responses.get("Cardiologist", ""),
            psychologist_report=responses.get("Psychologist", ""),
            pulmonologist_report=responses.get("Pulmonologist", ""),
            neurologist_report=responses.get("Neurologist", ""),
            endocrinologist_report=responses.get("Endocrinologist", "")
        )

        summary = team_agent.run() or "No combined summary could be generated."

    # Display Results
    st.markdown("---")
    st.header("🌟 Multidisciplinary Executive Summary")
    with st.container(border=True):
        st.markdown(summary)

    st.markdown("---")
    st.header("🔬 Individual Specialist Findings")
    st.info("Expand the sections below to review individual specialist consultation notes.")
    for role in specialists:
        with st.expander(f"View {role} Report"):
            st.markdown(responses.get(role, ""))


    # Generate PDF + TXT
    st.success("📄 Generating PDF & TXT Reports...")

    pdf_path = generate_pdf("AI Multidisciplinary Diagnosis Report", user_text, responses, summary)
    txt_path = pdf_path.replace(".pdf", ".txt")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Patient Input:\n\n")
        f.write(user_text + "\n\n")
        f.write("=== Specialist Results ===\n\n")
        for r, c in responses.items():
            f.write(f"{r}:\n{c}\n\n")
        f.write("=== Multidisciplinary Summary ===\n\n")
        f.write(summary)

    # Download Buttons
    st.header("Download Reports")

    with open(pdf_path, "rb") as f:
        st.download_button("📥 Download PDF", f, file_name=os.path.basename(pdf_path))

    with open(txt_path, "rb") as f:
        st.download_button("📥 Download TXT", f, file_name=os.path.basename(txt_path))

    st.success("✔ Reports generated successfully!")
