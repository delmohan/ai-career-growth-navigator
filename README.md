[README.md](https://github.com/user-attachments/files/31254296/README.md)# 🧭 AI Career Growth Navigator

> **An AI-powered career copilot that turns a resume into a personalized skill-gap analysis, learning plan, project recommendations, career roadmap, mock interview, and final readiness report.**

**Repository:** https://github.com/delmohan/ai-career-growth-navigator

---

## 📌 Overview

**AI Career Growth Navigator** is a Streamlit-based career guidance platform designed for students and early-career candidates.

Instead of giving generic career advice, the application analyzes a candidate's resume and target role, identifies missing skills, recommends relevant learning resources and portfolio projects, generates an agentic career roadmap, supports mock interview practice, and summarizes the results in a final report.

The application combines:

- **LLM-powered candidate profiling**
- **Resume PDF parsing + OCR**
- **Rule-based skill-gap analysis**
- **Machine-learning job-readiness prediction**
- **RAG-based learning recommendations**
- **Agentic planning with LangGraph**
- **Personalized project recommendations**
- **AI mock interviews**
- **Final career report generation**

The current Streamlit app exposes these capabilities across nine tabs: Resume & Target Role, Candidate Profile, Skill Gap, Job Readiness Score, Learning Recommendations, Recommended Projects, Career Roadmap, Mock Interview, and Final Report. citeturn373699view1

---

## ✨ Key Features

### 1. 📄 Resume Analysis
Upload a PDF resume and extract its content automatically.

- Text-based PDF extraction with **PyMuPDF**
- OCR fallback for scanned/image PDFs using **Tesseract OCR**
- Structured candidate-profile generation using a Pydantic schema and the configured LLM

The parser first attempts normal PDF extraction and falls back to OCR when no text is available. citeturn250153view0

### 2. 👤 Candidate Profile Agent

Converts resume content into structured information such as:

- Candidate name
- Career summary
- Education
- Technical skills
- Soft skills
- Projects
- Certifications
- Experience
- Achievements
- Suggested target roles

### 3. 🎯 Skill Gap Analysis

Compares the candidate's extracted technical skills against the selected target role.

The application loads role requirements from `data/job_roles.json`, estimates current proficiency values, calculates gaps, assigns priorities, and identifies the top gaps. The current implementation explicitly treats these proficiency values as an MVP/demo heuristic rather than a real hiring assessment. citeturn250153view1

### 4. 📊 ML Job Readiness Score

Predicts an overall job-readiness score using the trained model in:

```text
ml/model/job_readiness_model.joblib
```

The model consumes features including Python, Machine Learning, Deep Learning, LLM, RAG, Agentic AI, Cloud, Docker, project count, certification count, and experience months. citeturn250153view2

> **Important:** This score is a portfolio/demo estimate, not a real hiring decision.

### 5. 📚 RAG Learning Recommendations

Uses a local vector-search pipeline to retrieve learning resources that match the candidate's target role and skill gaps.

- Sentence Transformers embeddings
- FAISS vector search
- Skill-gap-aware retrieval
- LLM-generated learning recommendations

The retriever constructs a query from the target role and important skill gaps and searches the vector store for relevant resources. citeturn250153view3

### 6. 🚀 Recommended Projects

Suggests portfolio projects designed around the candidate's missing skills.

Examples include:

- RAG-powered AI knowledge assistants
- Agentic AI applications
- Computer vision analytics systems
- ML prediction systems
- Cloud AI APIs
- Demand forecasting systems
- Blockchain analytics projects

### 7. 🧠 Agentic AI Career Planner

Uses **LangGraph** to combine candidate profile data, skill gaps, learning recommendations, and the selected target role into a personalized career plan.

The planner produces:

- Priority actions
- Top skill gaps
- Personalized roadmap
- Learning/project/interview/deployment priorities

### 8. 🎤 AI Mock Interview

Provides role-specific interview practice using the candidate's profile and target role.

The interview flow supports:

- AI-generated interview questions
- Candidate answers
- AI evaluation
- Feedback and improvement suggestions
- Interview history
- Follow-up questions

### 9. 📄 Final Career Report

Combines outputs from the previous stages into a single report containing:

- Candidate overview
- Target role
- Profile statistics
- Job readiness
- Skill-gap summary
- Projects
- Certifications
- Learning recommendations
- Agentic career plan
- Mock interview performance
- Final recommendations

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Resume PDF + Target Role] --> B[Resume Parser]
    B --> C{PDF contains text?}
    C -->|Yes| D[PyMuPDF Extraction]
    C -->|No| E[Tesseract OCR]
    D --> F[Candidate Profile Agent]
    E --> F

    F --> G[Candidate Profile]
    G --> H[Skill Gap Agent]
    H --> I[Target Role Requirements]
    H --> J[Skill Gap Results]

    J --> K[ML Job Readiness]
    J --> L[RAG Retrieval]
    L --> M[Learning Recommendations]

    G --> N[Recommended Projects]
    J --> N

    G --> O[LangGraph Career Planner]
    J --> O
    M --> O
    O --> P[Personalized Career Roadmap]

    G --> Q[AI Mock Interview]
    P --> R[Final Career Report]
    K --> R
    M --> R
    N --> R
    Q --> R
```

---

## 🧰 Tech Stack

| Area | Technologies |
|---|---|
| UI | Streamlit |
| Language | Python |
| LLM integration | LangChain, LangChain-Groq, LangChain-OpenAI |
| Current LLM provider | Groq |
| Current Groq model | `openai/gpt-oss-120b` |
| Agent orchestration | LangGraph |
| Resume parsing | PyMuPDF |
| OCR | Tesseract OCR, pytesseract, Pillow |
| Structured data | Pydantic |
| RAG embeddings | Sentence Transformers |
| Vector database | FAISS CPU |
| ML | scikit-learn, XGBoost |
| Model persistence | joblib |
| Data | pandas, NumPy |
| Configuration | python-dotenv |
| Testing | pytest |

The repository pins core versions for Streamlit, LangChain, LangGraph, Groq/OpenAI integrations, Sentence Transformers, FAISS, PyMuPDF, Pydantic, NumPy, XGBoost, and pytest in `requirements.txt`. citeturn373699view0

---

## 📂 Project Structure

```text
ai-career-growth-navigator/
│
├── agents/
│   ├── profile_agent.py
│   ├── skill_gap_agent.py
│   └── career_planner_agent.py
│
├── data/
│   └── job_roles.json
│
├── graph/
│   └── career_planner_graph.py
│
├── ml/
│   ├── model/
│   │   └── job_readiness_model.joblib
│   ├── predict.py
│   └── train.py
│
├── rag/
│   ├── knowledge_base/
│   │   └── learning_resources.json
│   ├── generator.py
│   ├── retriever.py
│   └── vector_store.py
│
├── resume/
│   └── parser.py
│
├── tests/
│
├── utils/
│   ├── config.py
│   └── llm_client.py
│
├── app.py
├── requirements.txt
├── .env.example
└── .gitignore
```

The repository currently contains the main application, agent modules, graph orchestration, ML model, RAG modules, resume parser, utilities, data, and tests. citeturn721716view0

---

## 🔄 Application Workflow

```text
1. Upload Resume
       ↓
2. Extract Resume Text
       ↓
3. Candidate Profile Agent
       ↓
4. Select Target Role
       ↓
5. Skill Gap Analysis
       ↓
6. ML Job Readiness Score
       ↓
7. RAG Learning Recommendations
       ↓
8. Recommended Projects
       ↓
9. Agentic Career Planner
       ↓
10. Mock Interview
       ↓
11. Final Career Report
```

---

## ⚙️ Local Setup

### Prerequisites

- Windows, macOS, or Linux
- Python 3.10+
- Git
- A Groq API key
- Tesseract OCR for scanned-PDF support

> The current repository parser configures the Windows Tesseract executable at `C:\Program Files\Tesseract-OCR\tesseract.exe`. For another operating system, update `resume/parser.py` to use the local Tesseract installation path or system PATH. citeturn250153view0

### 1. Clone the repository

```bash
git clone https://github.com/delmohan/ai-career-growth-navigator.git
cd ai-career-growth-navigator
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install Python dependencies

```powershell
pip install -r requirements.txt
```

For OCR support, make sure **Tesseract OCR**, **pytesseract**, and **Pillow** are installed and configured for your operating system. The resume parser imports these OCR dependencies directly. citeturn250153view0

### 4. Configure environment variables

Copy the example file:

```powershell
Copy-Item .env.example .env
```

Then edit `.env` and set your own API key:

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
EMBEDDINGS_PROVIDER=local
MAX_RESUME_SIZE_MB=5
```

**Never commit `.env` or any real API keys to GitHub.**

### 5. Run the application

```powershell
streamlit run app.py
```

Then open the local URL shown by Streamlit, usually:

```text
http://localhost:8501
```

---

## 🧪 Testing

Compile the application:

```powershell
python -m py_compile .\app.py
```

Run the test suite:

```powershell
pytest
```

---

## 🔐 Security Notes

- API credentials should be stored in `.env` locally.
- `.env` is excluded through `.gitignore`.
- Use `.env.example` only as a configuration template.
- Do not paste API keys into source code or public issues.
- The Job Readiness result is an experimental/demo score and should not be treated as an automated hiring decision.

---

## 📈 Current Project Status

| Module | Status |
|---|---|
| Streamlit + LLM | ✅ Complete |
| Resume Parsing | ✅ Complete |
| OCR Support | ✅ Complete |
| Candidate Profile Agent | ✅ Complete |
| Skill Gap Analysis | ✅ Complete |
| RAG Learning Recommendations | ✅ Complete |
| ML Job Readiness | ✅ Complete |
| Recommended Projects | ✅ Complete |
| Agentic Career Planner | ✅ Complete |
| Career Roadmap UI | ✅ Complete |
| Mock Interview | ✅ Complete |
| Final Report | ✅ Complete |
| GitHub Repository | ✅ Published |

---

## 🚀 Future Enhancements

Planned improvements can include:

- Persistent user profiles and history
- Better semantic skill normalization
- More robust skill-level estimation using evidence from projects and experience
- Richer interview scoring with structured evaluation metrics
- Additional target roles and industry-specific skill maps
- Cloud deployment
- Authentication and user accounts
- Resume-to-job-description matching
- Automated application tracking
- Dashboard analytics and progress tracking

---

## 🎓 Learning Outcomes

This project demonstrates practical experience with:

- Generative AI application development
- LLM integration and structured outputs
- Retrieval-Augmented Generation
- Vector search
- Agentic AI workflows
- LangGraph orchestration
- Machine learning model integration
- Natural-language resume processing
- OCR-based document processing
- Streamlit application development
- Python project structure and environment management
- Git and GitHub version control

---

## 👩‍💻 Author

**Delkowshiyasri NM**

B.Tech — Artificial Intelligence and Data Science

GitHub: https://github.com/delmohan

---

## ⭐ Support

If you find this project useful, consider giving the repository a ⭐ on GitHub.

---

## 📄 License

Add a license file before distributing the project publicly. An **MIT License** is a common choice for an open-source portfolio project.

