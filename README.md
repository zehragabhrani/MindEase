# MindEase — AI-Powered Emotional Support Chatbot

MindEase is a Cognitive Behavioral Therapy (CBT)–inspired emotional support chatbot built with **Python**, **Streamlit**, **Scikit-learn**, **TextBlob**, and **Groq (Llama 3.3 70B)**. It classifies the emotion behind a user's message, estimates emotional intensity, detects crisis phrases, generates supportive responses in English or Roman Urdu, tracks session emotional trends, plots analytics charts, and exports a downloadable PDF mental health summary report.

> **Disclaimer:** MindEase is an educational/supportive project and is **not** a substitute for professional mental health diagnosis or treatment. If you are in crisis, please contact a trusted person, a qualified professional, or a helpline (e.g., AASRA in India: `+91-9820466726`).

---

## Features

- **Emotion Classification (6 classes):** Detects `anger`, `fear`, `joy`, `love`, `sadness`, and `surprise` using a trained Logistic Regression model with TF-IDF features.
- **Emotional Intensity Estimation:** Combines TextBlob sentiment polarity with keyword and emotion-based rules to classify intensity as `Low`, `Medium`, or `High`.
- **Crisis Detection & Helpline Support:** Detects English and Roman Urdu crisis expressions (plus high-intensity sadness distress keywords) and returns a supportive helpline response.
- **Hybrid Response Generation:**
  - Primary: Groq-hosted `llama-3.3-70b-versatile` LLM generating CBT-style validation and practical suggestions in English or Roman Urdu.
  - Fallback: Built-in rule-based CBT template engine automatically used if `GROQ_API_KEY` is missing or the API is unavailable.
- **Session Trend Detection:** Tracks repeated emotions and intensifying patterns across the current session.
- **Analytics & PDF Report:** Sidebar buttons display an **Emotion Distribution** bar chart, an **Emotion Timeline** line chart, and a downloadable **PDF Mental Health Report** with a rule-based risk level (`LOW RISK`, `MODERATE RISK`, `HIGH RISK`).

---

## Technologies Used

- **UI / App Framework:** Streamlit
- **Machine Learning & NLP:** Scikit-learn (`TfidfVectorizer`, `LogisticRegression`), TextBlob, NLTK (notebook), Python `re`
- **LLM Integration:** Groq Python SDK (`llama-3.3-70b-versatile`, `temperature=0.7`)
- **Visualization & Reporting:** Matplotlib, ReportLab
- **Configuration:** `python-dotenv`, environment variables, Streamlit Secrets (`st.secrets`)

---

## Machine Learning Implementation

- **Dataset:** Kaggle `praveengovi/emotions-dataset-for-nlp` (`train.txt`: 16,000 rows, `test.txt`: 2,000 rows, plus `val.txt`; semicolon-separated).
- **Preprocessing (`clean_text`):** Lowercasing, removing non-alphabetic characters, and normalizing whitespace.
- **Feature Extraction:** `TfidfVectorizer(ngram_range=(1, 2), max_features=20000, stop_words='english')` fitted only on the training split (20,000 features).
- **Classifier:** `LogisticRegression(max_iter=300, class_weight='balanced')` (converged in 88 iterations).
- **Evaluation (from `notebooks/emotion_chatbot_model.ipynb`):**
  - Validation Accuracy: **90.15%**
  - Test Accuracy (2,000 samples): **89.35%**
  - Weighted Avg F1-Score: **0.90** | Macro Avg F1-Score: **0.86**
- **Saved Artifacts:** `models/emotion_model.pkl` and `models/vectorizer.pkl` (trained with `scikit-learn==1.6.1`).

---

## Project Structure

```text
MindEase/
├── app.py                              # Main Streamlit application
├── models/
│   ├── emotion_model.pkl               # Trained Logistic Regression model
│   └── vectorizer.pkl                  # Fitted TF-IDF vectorizer
├── notebooks/
│   ├── emotion_chatbot_model.ipynb     # Google Colab training & evaluation notebook
│   └── emotion_chatbot_model.py        # Script export of the training notebook
├── requirements.txt                    # Python dependencies
├── .env.example                        # Placeholder environment variable template
├── .gitignore                          # Git ignore rules (excludes secrets/caches)
└── README.md                           # Project documentation
```

---

## Local Setup & Running

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd MindEase
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure the Groq API key (optional — fallback works without it):**
   Copy `.env.example` to `.env` and add your Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```
   Or set it in your shell:
   ```powershell
   # Windows PowerShell
   $env:GROQ_API_KEY = "your_groq_api_key_here"
   ```
   ```bash
   # macOS / Linux
   export GROQ_API_KEY="your_groq_api_key_here"
   ```

5. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

---

## Deploying to Streamlit Community Cloud

1. Push this project to a **private** GitHub repository (`MindEase`).
2. Go to [https://share.streamlit.io/](https://share.streamlit.io/) and sign in with GitHub.
3. Click **Create app** → select your private `MindEase` repository, branch `main`, and main file path `app.py`.
4. Open **Advanced settings**:
   - Select **Python 3.12** (compatible with `scikit-learn==1.6.1` in `requirements.txt`).
   - Add your Groq API key under **Secrets** (TOML format):
     ```toml
     GROQ_API_KEY = "your_groq_api_key_here"
     ```
5. Click **Deploy!** (never commit API keys or `.streamlit/secrets.toml` to GitHub).
6. To keep the app private and share it with interviewers, configure sharing/viewer access inside the app's **Share** settings on Streamlit Community Cloud.
