# Advanced Medical RAG Chatbot 🏥🤖

> **Educational project** — Not for real medical use. Always consult a qualified professional.

This project implements two apps in one Streamlit interface:
1) **Document-based RAG Chatbot** — Ingest medical PDFs, build a vector store (Chroma), and answer questions with citations.
2) **AI Doctor Assistant (Multi-Modal)** — Text, optional voice (Whisper/gTTS), and image analysis (BLIP captioning if available).

## Features
- PDF ingestion (pypdf) ➜ chunking (LangChain RecursiveCharacterTextSplitter)
- Embeddings via **Sentence Transformers** (default) or OpenAI (optional)
- Vector store with **ChromaDB** (persistent)
- RAG pipeline via **LangChain**
- Streamlit UI with tabs: Text chat, Voice (optional), Image analysis
- Source citations + (simple) confidence score
- Pluggable models with `.env` keys

## Quickstart

### 1) Create environment
```bash
conda create -n advanced-medical-ai python=3.11 -y
conda activate advanced-medical-ai
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

> On Windows for audio, you may need a PyAudio wheel. On Linux: `sudo apt-get install portaudio19-dev`. On macOS: `brew install portaudio`.

### 3) Configure
Copy `.env.example` to `.env` and add keys if you want to use OpenAI/other APIs (optional).

### 4) Add PDFs
Place medical PDFs into: `data/medical_documents/`. Two toy documents are already provided for demo.

### 5) Run
```bash
streamlit run app.py
```

## Project Structure
```
medical-rag-chatbot/
├── src/
│   ├── document_processor.py      # PDF loading & chunking
│   ├── knowledge_base.py          # Vector DB operations
│   ├── rag_pipeline.py            # LangChain RAG implementation
│   ├── prompts.py                 # Prompt templates
│   └── utils.py                   # Helper functions
├── data/
│   ├── medical_documents/         # PDF files
│   └── samples/                   # Sample images/audio
├── vectorstore/                   # Chroma persistent DB
├── app.py                         # Streamlit interface
├── requirements.txt
├── .env.example
├── README.md
└── technical_report.md
```

## Notes
- If GPU/large models aren't available, the app still runs with CPU-friendly defaults.
- Image analysis uses BLIP if the `transformers` pipeline is available; otherwise it falls back to a basic placeholder description.
- Voice input uses `whisper` (local) or `SpeechRecognition` (mic), and TTS uses `gTTS`. These are optional; the text mode works without them.

## License
MIT (for this scaffold). Verify licenses for any models you use.
# medical-rag-chatbot
