# 🎓 AI Study Buddy (Notes to Quiz)

An interactive **Generative AI** web application built with **Python**, **Streamlit**, and **Google Gemini (`google-genai`)** that converts raw study notes, `.txt`, `.md`, `.pdf`, and `.docx` files into:

- **Interactive Practice Quizzes** (Multiple Choice & True/False with instant grading and explanations)
- **Active Recall Flashcards** (flip cards with mastery tracking)
- **Key Summaries & Cheat Sheets**
- **One-Click Exports** (Markdown `.md` & JSON `.json`)
- **Offline Demo Mode** (works automatically even without an API key so evaluators can test anytime)

---

## 📁 Project Structure

```text
ai-study-buddy/
├── .streamlit/
│   ├── config.toml               # Streamlit UI theme & server config
│   └── secrets.toml.example      # Template for Streamlit Cloud Secrets
├── src/
│   ├── __init__.py
│   ├── file_parser.py            # Extracts text from TXT, MD, PDF, DOCX
│   ├── quiz_generator.py         # Gemini structured JSON generator + Offline fallback
│   └── exporters.py              # Markdown & JSON export helpers
├── tests/
│   └── test_app.py               # Unit tests (unittest)
├── .env.example                  # Local environment variable template
├── .gitignore
├── app.py                        # Main Streamlit application
├── README.md
└── requirements.txt
```

---

## 💻 1. Run Locally in VS Code

### Prerequisites
- **Python 3.10 or newer** installed from [python.org](https://www.python.org/downloads/) (check **"Add python.exe to PATH"** during installation).
- **VS Code** with the **Python** extension.

### Step-by-step Setup
1. Open the `ai-study-buddy` folder in **VS Code** (`File -> Open Folder...`).
2. Open the VS Code integrated terminal (`Ctrl + ~` or `Terminal -> New Terminal`).
3. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use Command Prompt with `.venv\Scripts\activate.bat`.)*
4. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
5. *(Optional for live Gemini AI)* Create a `.env` file from `.env.example` and add your free Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey):
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key
   ```
   *(You can also paste the key directly in the app sidebar, or leave it blank to use **Offline Demo Mode**.)*
6. Start the Streamlit app locally:
   ```powershell
   streamlit run app.py
   ```
7. Your browser will open at `http://localhost:8501`.

### Run Unit Tests
```powershell
python -m unittest discover -s tests -v
```

---

## 🐙 2. Push to GitHub

1. Create a new empty repository on [GitHub](https://github.com/new) (for example, `ai-study-buddy`), **without** initializing a README (since this project already has one).
2. In the VS Code terminal inside `ai-study-buddy`:
   ```powershell
   git init
   git add .
   git commit -m "Initial commit: AI Study Buddy Notes to Quiz"
   git branch -M main
   git remote add origin https://github.com/<your-username>/ai-study-buddy.git
   git push -u origin main
   ```

> **Note:** `.gitignore` automatically excludes `.env`, `.streamlit/secrets.toml`, and `.venv/` so your API keys are never pushed to GitHub.

---

## ☁️ 3. Deploy on Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with your **GitHub** account.
2. Click **Create app** → **Deploy a public app from GitHub** (or **Yup, I have an app**).
3. Choose:
   - **Repository:** `<your-username>/ai-study-buddy`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Open **Advanced settings** → **Secrets**, and paste:
   ```toml
   GEMINI_API_KEY = "your_actual_gemini_api_key"
   ```
5. Click **Deploy!** Within a couple of minutes, your app will be live on a public `https://*.streamlit.app` URL.
