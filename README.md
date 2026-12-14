# AskBuddy

AskBuddy is a Streamlit app for general chat and document questions. It streams chat from Groq or Google Gemini and keeps recent turns in the browser session. Document parsing, indexing, and retrieval run locally. Generating a chat or document answer requires an internet connection and a provider key.

[Live demo](https://zaskbuddy.streamlit.app/)

## 1. Download the project and set up Python

Use Python 3.10–3.12, Git, and a modern browser on Windows, macOS, or Linux. Python 3.12 is a good starting point. In a terminal:

```bash
git clone https://github.com/void-pr/GenAi_ChatBot.git
cd GenAi_ChatBot
```

**Fedora, other Linux distributions, and macOS**

```bash
python3 --version
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

**Windows PowerShell**

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

All commands below run from the repository root. On Windows, use `.\.venv\Scripts\python.exe` in place of `.venv/bin/python`.

## 2. Configure and start

For generated answers, open `.env` in a text editor and set `GROQ_API_KEY`, `GOOGLE_API_KEY`, or both. Keep only the settings for providers you use. Start with the model IDs in `.env.example` and change `GROQ_MODEL` or `GEMINI_MODEL` if your account requires another model. Keep the keys in your local `.env` or Streamlit Secrets.

```bash
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open [AskBuddy](http://127.0.0.1:8501). Select a configured provider and send a short prompt. Ask a follow-up to check conversation history, then use **Clear conversation** to reset it. Press **Ctrl+C** to stop the app.

## 3. Try document mode

1. Create `demo.txt` with the line `The company has a 14-day return window.`
2. Select **Ask documents**, upload the file, and click **Index documents**.
3. While connected, ask **What is the return window?**. Check the response and expand **View cited excerpts** to compare it with the source.
4. Ask **Zebra migration?**. The sample document has no matching terms, so the app should show its local insufficient-evidence message. This check works offline and without a key.
5. Use **Remove documents** to clear the index and its conversation.

Document mode supports up to five searchable PDFs, Markdown files, or UTF-8 text files. The limit is 5 MB and 250,000 extracted characters per file, with a 100-page limit per PDF. Scanned PDFs need OCR first. Indexing and conversations are session-local. When the search finds evidence, the app sends your question and up to four passages to the selected provider.

## 4. Prepare an offline demo

On a connected machine with the target machine's OS, CPU architecture, and Python major/minor version, download wheels for the app and its tests:

```bash
.venv/bin/python -m pip download --only-binary=:all: -r requirements-dev.txt -d wheelhouse
```

Transfer the source folder and `wheelhouse/`. On the disconnected machine, install the matching Python version and create a fresh `.venv` as in step 1. Use the wheelhouse in place of the online installation:

```bash
.venv/bin/python -m pip install --no-index --find-links=wheelhouse -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

Start Streamlit as in step 2. The offline demo covers the local UI, document upload and indexing, the no-match flow, and the test suite. The provider tests use mocks. General chat and answers to questions that match document passages still require Groq or Gemini online.

To see an actual matching passage offline without calling a provider:

```bash
.venv/bin/python -c "from rag import DocumentIndex, read_document; index = DocumentIndex(read_document('demo.txt', b'The company has a 14-day return window.')); print(index.search('return window')[0].text)"
```

## How it works

`app.py` owns the Streamlit UI and session state. `chat_utils.py` converts recent turns to LangChain messages and streams output. `llm_provider.py` builds the selected provider client. `rag.py` parses and chunks the document, ranks passages by TF-IDF cosine similarity, and checks that returned citation IDs refer to retrieved passages. Expand citations to verify the answer against the source.

## Troubleshooting and deployment

- Missing module? Install requirements with the same virtual environment's Python used to start the app.
- Provider or model error? Check the key for the selected provider and model access. The defaults are in `.env.example`.
- Port 8501 busy? Append `--server.port 8502` and open `http://127.0.0.1:8502`.
- On Streamlit Community Cloud, set the main file to `app.py` and add `GROQ_API_KEY` or `GOOGLE_API_KEY` in **App settings → Secrets**. GitHub Actions runs `python -m pytest -q` on Python 3.10, 3.11, and 3.12.
