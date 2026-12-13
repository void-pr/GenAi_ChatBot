# AskBuddy 🤖 — Conversational AI Assistant

AskBuddy is a Streamlit conversational AI application built with Python and LangChain. It supports two interchangeable LLM providers: Google Gemini and Groq.

[Open AskBuddy](https://zaskbuddy.streamlit.app/)

## Features

- Switch between Groq and Google Gemini from the sidebar.
- Keep provider-specific credentials outside source code.
- Use one provider-neutral LangChain message flow.
- Stream general chat responses and retain recent turns in the current Streamlit session.
- Index searchable PDFs, Markdown, and text files and get answers with cited excerpts.
- Configure model IDs through environment variables.
- Clear the current conversation.
- Unit tests for provider construction and chat-history conversion.

## Ask questions about documents

1. Choose **Ask documents** and select Groq or Gemini.
2. Upload up to five searchable PDF, Markdown, or UTF-8 text files. Each file can be up to 5 MB and 250,000 extracted characters. PDFs can be up to 100 pages.
3. Click **Index documents** and ask a standalone question. Open **View cited excerpts** to inspect the cited text and its filename or PDF page.
4. Index a new selection to replace the collection. Use **Remove documents** to remove the index and its conversation.

The index stays in Streamlit session memory. For a question with matching passages, AskBuddy sends the question and up to four excerpts to the selected provider. Only upload documents you are allowed to share with that provider. Use **General chat** for multi-turn conversation.

## RAG architecture and rollout

1. **Ingest.** Extract text by PDF page or read UTF-8 text, split into overlapping passages, and retain filename and page metadata.
2. **Retrieve.** Build sparse TF-IDF vectors in session memory and rank passages by cosine similarity. This first release uses keyword matching and works with either existing provider key.
3. **Generate.** Send selected passages with source IDs. Ask the provider to answer from those excerpts or abstain, and verify that returned citation IDs map to the retrieved passages before displaying the answer. Citation ID validation checks references, so inspect the excerpts to verify claims.
4. **Release.** Run the tests, merge to the branch used by Streamlit Community Cloud, and verify a cited answer, an out-of-scope question, and general chat on the live app.
5. **Evaluate and improve.** Build a labeled set with answerable, unanswerable, and paraphrased questions. Track retrieval recall at four, citation correctness, and abstention. Use that baseline to decide whether to add dense embeddings and hybrid retrieval.

## Tech stack

- Python 3.10+
- Streamlit
- LangChain
- langchain-groq
- langchain-google-genai
- python-dotenv
- pytest (development)

## Setup and run locally

Use Python 3.10 or newer. GitHub's `main` branch contains the merged application. Create a new virtual environment on each operating system; do not copy a virtual environment between machines.

### Fedora Linux

1. Install the basic tools if they are not already installed:

   ```bash
   sudo dnf install git python3 python3-pip
   ```

2. Clone the repository. A fresh clone checks out the default `main` branch automatically:

   ```bash
   cd ~/Desktop
   git clone https://github.com/void-pr/GenAi_ChatBot.git
   cd GenAi_ChatBot
   ```

   If you already have a clone, update it instead:

   ```bash
   git switch main
   git pull origin main
   ```

3. Create and activate a fresh virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   Run the activation command again whenever you open a new terminal for this project.

4. Install the application dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. Create your local environment file:

   ```bash
   cp .env.example .env
   nano .env
   ```

   Add your own provider API keys and model IDs. Example:

   ```env
   GOOGLE_API_KEY=your_google_api_key
   GROQ_API_KEY=your_groq_api_key
   GEMINI_MODEL=gemini-3.5-flash-lite
   GROQ_MODEL=openai/gpt-oss-120b
   ```

   Replace the example values with real keys. Save in Nano with **Ctrl+O**, press **Enter**, then exit with **Ctrl+X**. You need a key only for a provider you intend to use; having both lets you test both options.

6. Start AskBuddy:

   ```bash
   streamlit run app.py
   ```

   Streamlit prints a local URL (usually `http://localhost:8501`). Open it in your browser.

7. Verify both providers:
   - Select **Groq** and send a test prompt.
   - Select **Gemini** and send a test prompt.
   - Ask a follow-up question to verify conversation context is passed.
   - Use **Clear conversation** to verify the session can be reset.

8. To stop the server, press **Ctrl+C** in the terminal. To leave the virtual environment, run `deactivate`.

### Windows PowerShell

Create a separate virtual environment on Windows:

```powershell
git clone https://github.com/void-pr/GenAi_ChatBot.git
cd GenAi_ChatBot
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
streamlit run app.py
```

If PowerShell blocks activation, use an approved shell or follow the Python documentation for your machine's execution policy.

## Run tests

Install development dependencies and run the unit tests:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

GitHub Actions runs tests on Python 3.10, 3.11, and 3.12 for pushes to feature branches and pull requests targeting main. Tests mock provider clients and credentials; they do not make live API calls.

## API keys and secret safety

- Keep real credentials in your local `.env` file.
- The `.gitignore` excludes `.env`, `.venv/`, and `.streamlit/secrets.toml`.
- Commit `.env.example` only; it must contain placeholders, never real credentials.
- Never paste API keys into source files, README content, screenshots, chat messages, or Git commits.
- If a key is accidentally committed or exposed, revoke/rotate it with the provider immediately.

## Model configuration

Default model IDs in `.env.example`:

- Gemini: `gemini-3.5-flash-lite`
- Groq: `openai/gpt-oss-120b`

Override them with `GEMINI_MODEL` and `GROQ_MODEL`. Model availability and provider naming can change; check the provider's current model catalogue if a model-not-found or access error occurs.

## Streamlit Community Cloud

Set the app's **Main file path** to `app.py`, then add the required keys in **App settings → Secrets**:

```toml
GOOGLE_API_KEY = "your-google-api-key"
GROQ_API_KEY = "your-groq-api-key"
```

The application reads Streamlit Secrets first and falls back to local environment variables.

## Troubleshooting

- **`python: command not found`:** on Fedora, use `python3` to create the environment, then use `python` after activating it.
- **`No module named ...`:** activate `.venv` and run `pip install -r requirements.txt` again.
- **The `streamlit` command is not found:** check that `.venv` is active, then reinstall requirements.
- **API key missing/invalid:** check spelling in `.env`, ensure there are no extra quotes or spaces around the assignment, and confirm the key is active for that provider.
- **Model not found or access denied:** verify the model ID and account access with the provider; update the matching model variable in `.env`.
- **Port 8501 is already in use:** stop the other Streamlit process or use `streamlit run app.py --server.port 8502`.

## Current limitations

- Scanned PDFs require OCR before uploading.
- The first release uses lexical retrieval, so paraphrases with little word overlap can miss relevant passages.
- Uploaded documents and conversations expire with the session. Document mode answers each question independently.

## Author

Prashant Chauhan — https://github.com/void-pr
