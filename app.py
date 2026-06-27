from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict
import logging
import uuid

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from PIL import Image, UnidentifiedImageError

from utils.chatbot import answer_medical_question
from utils.database import init_db, list_recent_analyses, save_analysis
from utils.groq_helper import DISCLAIMER, explain_medical_report, has_groq_key, summarize_healthcare
from utils.ocr_reader import OCRExtractionError, extract_text_from_image
from utils.pdf_reader import PDFExtractionError, extract_pdf_content
from utils.predictor import available_models, FEATURES, predict_all, results_to_dict
from utils.preprocessing import abnormal_flags, clean_text, extract_medical_values

load_dotenv()

APP_ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = APP_ROOT / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True, parents=True)

logger = logging.getLogger(__name__)


def init_app() -> None:
    init_db()
    st.session_state.setdefault("chat_history", [])


st.set_page_config(
    page_title="MedAI - Medical Report Analyzer",
    page_icon="M",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_css() -> None:
    css_path = APP_ROOT / "static" / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def hero() -> None:
    st.markdown(
        """
        <div class="medai-hero">
            <h1>MedAI - AI Medical Report Analyzer</h1>
            <p>OCR, medical NLP, ML disease risk prediction, and Groq-powered explanations in one final-year project.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def disclaimer_box() -> None:
    st.markdown(f"<div class='disclaimer'><b>Safety:</b> {DISCLAIMER}</div>", unsafe_allow_html=True)


def save_uploaded_file(uploaded_file) -> Path:
    safe_name = "".join(char for char in uploaded_file.name if char.isalnum() or char in "._- ")
    safe_name = safe_name.strip().replace(" ", "_") or "uploaded_report"
    timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    unique_name = f"{timestamp}_{uuid.uuid4().hex[:8]}_{safe_name}"
    path = UPLOAD_DIR / unique_name
    path.write_bytes(uploaded_file.getbuffer())
    return path


def reset_session_state() -> None:
    for key in ["report_text", "explanation", "prediction_results", "chat_history"]:
        if key in st.session_state:
            del st.session_state[key]


def extract_from_upload(uploaded_file) -> Dict[str, object]:
    file_bytes = uploaded_file.getvalue()
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".pdf":
        try:
            content = extract_pdf_content(file_bytes)
        except PDFExtractionError as exc:
            return {"text": f"PDF extraction unavailable: {exc}", "tables": [], "error": str(exc)}
        text = content["text"]
        if len(text.strip()) < 30:
            text = "This PDF appears scanned. Convert pages to images or upload page images for OCR."
        return {"text": clean_text(text), "tables": content.get("tables", [])}
    if suffix in [".jpg", ".jpeg", ".png"]:
        try:
            image = Image.open(uploaded_file)
            text = extract_text_from_image(image)
        except (UnidentifiedImageError, OCRExtractionError) as exc:
            return {"text": f"Image OCR unavailable: {exc}", "tables": [], "error": str(exc)}
        return {"text": clean_text(text), "image": image, "tables": []}
    return {"text": "", "tables": [], "error": f"Unsupported file type: {suffix}. Please upload PDF, JPG, JPEG or PNG."}


def prediction_forms() -> Dict[str, Dict[str, float]]:
    payloads: Dict[str, Dict[str, float]] = {}
    st.subheader("ML Disease Prediction")
    tabs = st.tabs(["Diabetes", "Heart", "Liver", "Anemia"])

    with tabs[0]:
        c1, c2, c3, c4 = st.columns(4)
        payloads["diabetes"] = {
            "Pregnancies": c1.number_input("Pregnancies", 0, 20, 1),
            "Glucose": c2.number_input("Glucose", 0, 400, 120),
            "BloodPressure": c3.number_input("Blood Pressure", 0, 250, 80),
            "SkinThickness": c4.number_input("Skin Thickness", 0, 100, 20),
            "Insulin": c1.number_input("Insulin", 0, 900, 80),
            "BMI": c2.number_input("BMI", 0.0, 80.0, 24.5),
            "DiabetesPedigreeFunction": c3.number_input("Diabetes Pedigree", 0.0, 3.0, 0.5),
            "Age": c4.number_input("Age", 1, 120, 35, key="diabetes_age"),
        }

    with tabs[1]:
        c1, c2, c3, c4 = st.columns(4)
        payloads["heart"] = {
            "age": c1.number_input("Age", 1, 120, 45, key="heart_age"),
            "sex": c2.selectbox("Sex", [1, 0], format_func=lambda x: "Male" if x == 1 else "Female"),
            "cp": c3.slider("Chest Pain Type", 0, 3, 1),
            "trestbps": c4.number_input("Resting BP", 0, 250, 120),
            "chol": c1.number_input("Cholesterol", 0, 700, 200),
            "fbs": c2.selectbox("Fasting Sugar > 120", [0, 1], key="fbs"),
            "restecg": c3.slider("Rest ECG", 0, 2, 1),
            "thalach": c4.number_input("Max Heart Rate", 40, 250, 150),
            "exang": c1.selectbox("Exercise Angina", [0, 1]),
            "oldpeak": c2.number_input("Oldpeak", 0.0, 10.0, 1.0),
            "slope": c3.slider("Slope", 0, 2, 1),
            "ca": c4.slider("Major Vessels", 0, 4, 0),
            "thal": c1.slider("Thal", 0, 3, 2),
        }

    with tabs[2]:
        c1, c2, c3, c4 = st.columns(4)
        payloads["liver"] = {
            "Age": c1.number_input("Age", 1, 120, 40, key="liver_age"),
            "Gender": c2.selectbox("Gender", [1, 0], format_func=lambda x: "Male" if x == 1 else "Female", key="liver_gender"),
            "Total_Bilirubin": c3.number_input("Total Bilirubin", 0.0, 80.0, 1.0),
            "Direct_Bilirubin": c4.number_input("Direct Bilirubin", 0.0, 40.0, 0.3),
            "Alkaline_Phosphotase": c1.number_input("Alkaline Phosphotase", 0, 2500, 180),
            "Alamine_Aminotransferase": c2.number_input("ALT/SGPT", 0, 2500, 35),
            "Aspartate_Aminotransferase": c3.number_input("AST/SGOT", 0, 2500, 35),
            "Total_Protiens": c4.number_input("Total Proteins", 0.0, 15.0, 7.0),
            "Albumin": c1.number_input("Albumin", 0.0, 10.0, 4.0),
            "Albumin_and_Globulin_Ratio": c2.number_input("A/G Ratio", 0.0, 5.0, 1.2),
        }

    with tabs[3]:
        c1, c2, c3, c4 = st.columns(4)
        payloads["anemia"] = {
            "Hemoglobin": c1.number_input("Hemoglobin", 0.0, 25.0, 13.5),
            "MCH": c2.number_input("MCH", 0.0, 60.0, 28.0),
            "MCHC": c3.number_input("MCHC", 0.0, 60.0, 34.0),
            "MCV": c4.number_input("MCV", 0.0, 140.0, 86.0),
            "Gender": c1.selectbox("Gender", [1, 0], format_func=lambda x: "Male" if x == 1 else "Female", key="anemia_gender"),
        }
    return payloads


def render_prediction_results(results) -> None:
    if not results:
        st.warning("No prediction results are available.")
        return
    st.subheader("Prediction Results")
    cols = st.columns(4)
    rows = []
    for index, result in enumerate(results):
        risk_class = f"risk-{result.risk_label.lower()}"
        with cols[index % 4]:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="small-muted">{result.disease.title()} Risk</div>
                    <h3 class="{risk_class}">{result.risk_label}</h3>
                    <p>{result.probability * 100:.1f}% probability</p>
                    <p class="small-muted">{result.message}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        rows.append({"Disease": result.disease.title(), "Probability": result.probability, "Risk": result.risk_label})
    fig = px.bar(pd.DataFrame(rows), x="Disease", y="Probability", color="Risk", range_y=[0, 1])
    st.plotly_chart(fig, use_container_width=True)


def report_analyzer_page() -> None:
    st.subheader("Upload Medical Report")
    uploaded_file = st.file_uploader("Upload PDF, JPG, or PNG report", type=["pdf", "jpg", "jpeg", "png"])

    if uploaded_file:
        saved_path = save_uploaded_file(uploaded_file)
        st.success(f"Uploaded: {saved_path.name}")
        st.info(f"File size: {uploaded_file.size / 1024:.1f} KB | Type: {Path(saved_path).suffix.upper().lstrip('.')}")

        with st.spinner("Extracting report content..."):
            extracted = extract_from_upload(uploaded_file)
        report_text = extracted.get("text", "")
        st.session_state["report_text"] = report_text
        if extracted.get("error"):
            st.error(extracted["error"])

        with st.expander("Extraction and preview", expanded=True):
            left, right = st.columns([1.1, 1], gap="large")
            with left:
                st.subheader("Extracted Report Text")
                st.text_area("OCR/PDF Output", value=report_text, height=320)
                if extracted.get("image"):
                    st.image(extracted["image"], caption="Uploaded image preview")
                if extracted.get("tables"):
                    st.write("Extracted tables")
                    st.json(extracted["tables"][:2])

            with right:
                values = extract_medical_values(report_text)
                flags = abnormal_flags(values)
                st.subheader("Detected Medical Values")
                if values:
                    st.dataframe(pd.DataFrame([values]).T.rename(columns={0: "Value"}), width="stretch")
                else:
                    st.info("No common lab values were detected automatically. You can still use AI explanation and prediction forms.")
                if flags:
                    st.warning("\n".join(flags))
                else:
                    st.success("No automatic abnormality flags found in supported values.")

                if st.button("Generate AI Report Explanation", type="primary"):
                    with st.spinner("Generating safe medical explanation..."):
                        explanation = explain_medical_report(report_text, flags)
                        st.session_state["explanation"] = explanation
                if st.session_state.get("explanation"):
                    st.markdown(st.session_state["explanation"])

        payloads = prediction_forms()
        models = available_models()
        missing_models = [name for name, path in models.items() if not path.exists()]
        if missing_models:
            st.warning(
                "Some ML models are currently unavailable. The app will use fallback heuristics for: "
                + ", ".join(sorted(missing_models))
            )
        if st.button("Run ML Predictions"):
            results = predict_all(payloads)
            st.session_state["prediction_results"] = results_to_dict(results)
            render_prediction_results(results)
            save_analysis(uploaded_file.name, report_text, extract_medical_values(report_text), results_to_dict(results))
        elif st.session_state.get("prediction_results"):
            st.info("Previous prediction results are available in the current session.")

        if st.button("Reset analysis state"):
            reset_session_state()
            st.experimental_rerun()
    else:
        st.info("Upload a report to extract text, detect values, and generate an AI explanation.")


def prediction_page() -> None:
    with st.expander("Enter disease risk factors", expanded=True):
        payloads = prediction_forms()
    if st.button("Predict Disease Risks", type="primary"):
        results = predict_all(payloads)
        render_prediction_results(results)
        summary = summarize_healthcare({}, [result.message for result in results])
        st.subheader("AI Healthcare Summary")
        st.markdown(summary)


def chatbot_page() -> None:
    st.subheader("Medical Chatbot")
    st.caption("Ask report-related or general health education questions.")
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    for user_msg, bot_msg in st.session_state["chat_history"]:
        with st.chat_message("user"):
            st.write(user_msg)
        with st.chat_message("assistant"):
            st.write(bot_msg)

    if st.button("Clear chat history", type="secondary"):
        st.session_state["chat_history"] = []
        st.experimental_rerun()

    question = st.chat_input("Ask MedAI a question...")
    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = answer_medical_question(question, st.session_state.get("report_text", ""), st.session_state["chat_history"])
                st.write(answer)
        st.session_state["chat_history"].append((question, answer))


def history_page() -> None:
    st.subheader("Recent Analysis History")
    records = list_recent_analyses()
    if not records:
        st.info("No saved analyses yet.")
        return
    for record in records:
        with st.expander(f"{record['filename']} - {record['created_at']}"):
            st.write("Detected values")
            st.json(record["values"])
            st.write("Predictions")
            st.json(record["predictions"])


def about_page() -> None:
    st.subheader("Project Architecture")
    st.markdown(
        """
        **Pipeline:** Upload -> PDF/OCR extraction -> text cleaning -> medical value detection -> ML prediction -> Groq explanation -> chatbot.

        **ML models:** Random Forest classifiers saved with `joblib`. Train them using `python scripts/train_models.py`.

        **Generative AI:** Groq explains reports and powers the chatbot. If no API key is configured, MedAI uses safe educational fallback responses.

        **Security:** API keys are loaded from `.env` or Streamlit secrets, uploads are sanitized, and medical responses include safety disclaimers.
        """
    )
    disclaimer_box()


def main() -> None:
    init_app()
    load_css()
    hero()
    with st.sidebar:
        st.title("MedAI")
        st.caption("AI/ML + GenAI medical report analyzer")
        page = st.radio("Navigation", ["Report Analyzer", "Disease Prediction", "Medical Chatbot", "History", "About"])
        st.divider()
        st.write("Groq API:", "Configured" if has_groq_key() else "Offline fallback")
        st.write("Saved models:", sum((APP_ROOT / "models" / f"{name}_model.joblib").exists() for name in FEATURES), "/", len(FEATURES))
        disclaimer_box()

    if page == "Report Analyzer":
        report_analyzer_page()
    elif page == "Disease Prediction":
        prediction_page()
    elif page == "Medical Chatbot":
        chatbot_page()
    elif page == "History":
        history_page()
    else:
        about_page()


if __name__ == "__main__":
    main()
