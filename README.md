# MedAI - AI Medical Report Analyzer using AI/ML and Generative AI

MedAI is a complete final-year major project that analyzes medical reports using OCR, PDF parsing, machine learning, NLP-style medical value extraction, Groq AI-powered explanations, and a context-aware medical chatbot.

> This system is for educational purposes only and not professional medical advice.

## Features

- Upload PDF, JPG, PNG medical reports and X-ray images
- Extract text from digital PDFs with PyMuPDF and tables with pdfplumber
- Extract text from scanned reports using OpenCV + Tesseract OCR
- Detect common lab values and abnormal ranges
- Predict educational disease risk for diabetes, heart disease, liver disease, and anemia
- Generate simple-language explanations using Groq AI
- Chat with a medical assistant using report context
- Save recent analysis history with SQLite
- Works in offline demo mode if Groq API key or trained models are missing

## Folder Structure

```text
MedAI/
├── app.py
├── requirements.txt
├── .env
├── README.md
├── dataset/
│   └── README.md
├── models/
│   └── .gitkeep
├── scripts/
│   └── train_models.py
├── uploads/
│   └── .gitkeep
├── utils/
│   ├── __init__.py
│   ├── chatbot.py
│   ├── database.py
│   ├── groq_helper.py
│   ├── ocr_reader.py
│   ├── pdf_reader.py
│   ├── predictor.py
│   └── preprocessing.py
├── templates/
│   └── medical_prompt_template.md
├── static/
│   └── styles.css
└── .streamlit/
    └── config.toml
```

## Architecture

```text
User Upload
   |
PDF Reader / OCR Reader
   |
Text Cleaning + Medical Value Extraction
   |
ML Disease Prediction Models
   |
Groq Report Explanation + Healthcare Summary
   |
Streamlit Dashboard + Chatbot + SQLite History
```

## Installation

1. Create and activate a virtual environment.

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Install Tesseract OCR.

- Windows: https://github.com/UB-Mannheim/tesseract/wiki
- Linux: `sudo apt-get install tesseract-ocr`
- macOS: `brew install tesseract`

Create a copy of `.env.example` as `.env` and fill in your values.

```bash
copy .env.example .env
```

If needed, set the executable path in `.env`:

```env
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

4. Add your Groq API key.

```env
GROQ_API_KEY=your_real_groq_api_key_here
GROQ_MODEL=gemma2-9b-it
```

5. Train ML models.

```bash
python scripts/train_models.py
```

6. Run the app.

```bash
streamlit run app.py
```

## Dataset Guide

Place datasets inside `dataset/` using these names:

- `diabetes.csv`: PIMA Diabetes Dataset
- `heart.csv`: UCI Heart Disease Dataset
- `liver.csv`: Indian Liver Patient Dataset
- `anemia.csv`: anemia dataset with hemoglobin indicators

If datasets are missing, `scripts/train_models.py` creates synthetic educational data so the app still runs for demonstration. For best project marks, train using real datasets and mention dataset source, preprocessing, train-test split, accuracy, and limitations.

## ML Implementation

Each model uses:

- Median imputation
- Standard scaling
- Random Forest classifier
- Train-test split
- Accuracy and classification report
- `joblib` model persistence

Saved model format:

```python
{
    "model": trained_pipeline,
    "features": feature_names,
    "accuracy": accuracy
}
```

## Groq Integration

Groq AI is used for:

- Medical report explanation
- Healthcare summary
- Medical chatbot responses
- Simplifying medical terminology

Safety prompt rules:

- Explain in simple English
- Avoid diagnosis
- Avoid medicine prescription
- Recommend consulting doctors
- Include educational disclaimer

## Sample Outputs

Prediction card:

```text
Diabetes Risk: Medium
Probability: 58.2%
Message: Diabetes model shows medium educational risk. This is not a diagnosis.
```

AI explanation:

```text
The report shows high glucose and mildly elevated cholesterol. These values can be associated
with metabolic risk, but only a qualified doctor can interpret them with symptoms and history.
```

Chatbot:

```text
Question: What does high SGPT mean?
Answer: SGPT/ALT is a liver enzyme. A high value can happen due to liver inflammation,
fatty liver, alcohol use, some medicines, or infections. Please consult a doctor.
```

## Deployment

### Streamlit Cloud

1. Push the project to GitHub.
2. Add `requirements.txt`.
3. In Streamlit Cloud, select `app.py`.
4. Add `GROQ_API_KEY` in app secrets.
5. For OCR, use `packages.txt` with:

```text
tesseract-ocr
```

### Render

Create a Web Service with:

```bash
pip install -r requirements.txt
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

Add environment variable `GROQ_API_KEY`.

### Railway

1. Connect GitHub repository.
2. Add variables in Railway dashboard.
3. Start command:

```bash
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

## Viva Questions and Answers

**Q1. What problem does MedAI solve?**  
It helps users understand medical reports by extracting text, detecting important values, predicting educational disease risk, and generating simple explanations.

**Q2. Which ML algorithm is used?**  
Random Forest classification because it handles tabular medical data well, is robust, and is easy to explain.

**Q3. Why OCR is needed?**  
Many reports are scanned images. OCR converts report images into machine-readable text.

**Q4. What is the role of Groq AI?**  
Groq AI generates simple explanations, summaries, and chatbot answers from extracted report context.

**Q5. Is this a diagnostic system?**  
No. It is an educational assistant and must not replace medical professionals.

**Q6. How are models saved?**  
Using `joblib`, which stores the preprocessing pipeline and classifier together.

**Q7. How is API key security handled?**  
Keys are loaded from `.env` or deployment secrets and are not hardcoded in source code.

**Q8. What are limitations?**  
OCR can make mistakes, datasets may be limited, ML predictions are risk estimates, and medical interpretation requires a doctor.

## Resume Description

Built **MedAI**, a full-stack AI medical report analyzer using Streamlit, Python, OCR, scikit-learn, SQLite, and Groq AI. Implemented PDF/image report extraction, medical value detection, Random Forest disease risk prediction for diabetes, heart, liver, and anemia, AI report explanation, and a context-aware medical chatbot with safe prompt engineering.

## Future Scope

- CNN-based X-ray classification
- RAG chatbot with verified medical guidelines
- Multi-language report explanation
- Doctor portal and patient history
- FHIR/HL7 healthcare data integration
- Better named entity recognition for medical terms
- Report comparison across multiple visits

## Final Safety Disclaimer

This system is for educational purposes only and not professional medical advice. Always consult a qualified healthcare provider for diagnosis, treatment, and emergency care.
