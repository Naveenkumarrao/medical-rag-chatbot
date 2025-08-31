# app.py
import os
import io
import sqlite3
from datetime import datetime
from typing import List, Dict, Any
from src.logger import setup_logging

import streamlit as st
from dotenv import load_dotenv
from PIL import Image
from gtts import gTTS

logger = setup_logging()

if __name__ == "__main__":
    logger.info("Logging configured successfully")
    logger.info("Starting Medical RAG Chatbot")

    try:
        # Example startup logs
        logger.info("Loading medical documents from ./medical_documents")
        logger.info("Loading vectorstore from ./vectorstore")
        
        # Import your pipeline and start app
        from src.rag_pipeline import run_rag
        run_rag()

    except Exception as e:
        logger.error(f"Application failed: {e}")

try:
    import speech_recognition as sr
except ImportError:
    sr = None

try:
    from transformers import pipeline
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

import pandas as pd

from src.document_processor import PDFIngestor
from src.knowledge_base import VectorKnowledgeBase
from src.rag_pipeline import generate_answer, similarity_confidence
from src.prompts import SYSTEM_PROMPT
from src.utils import disclaimer_banner, ensure_dirs

try:
    from src.voice_utils import (
        transcribe_audio,
        record_single_question,
        start_continuous_conversation,
    )
    HAS_VOICE_UTILS = True
except Exception:
    HAS_VOICE_UTILS = False

DB_FILE = "chat_history.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tab TEXT,
            mode TEXT,
            user_input TEXT,
            ai_response TEXT,
            confidence REAL,
            timestamp TEXT
        )
        """
    )
    conn.commit()
    conn.close()

def save_to_db(tab: str, mode: str, user_input: str, ai_response: str, confidence: float | None):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute(
        "INSERT INTO chat_history (tab, mode, user_input, ai_response, confidence, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
        (
            tab,
            mode,
            user_input,
            ai_response,
            confidence if confidence is not None else None,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ),
    )
    conn.commit()
    conn.close()

def build_context(messages: List[Dict[str, str]], k: int = 4) -> str:
    if not messages:
        return ""
    recent = messages[-(k * 2) :]
    lines = []
    for m in recent:
        prefix = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{prefix}: {m['content']}")
    return "\n".join(lines)

def inject_custom_css():
    st.markdown("""
    <style>
    /* Import modern fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global theme variables */
    :root {
        --primary-gradient: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        --success-gradient: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        --warning-gradient: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        --info-gradient: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        --dark-gradient: linear-gradient(135deg, #2c3e50 0%, #34495e 100%);
        --glass-bg: rgba(255, 255, 255, 0.1);
        --glass-border: rgba(255, 255, 255, 0.2);
        --shadow-soft: 0 8px 32px rgba(31, 38, 135, 0.37);
        --shadow-medium: 0 15px 35px rgba(31, 38, 135, 0.2);
        --shadow-strong: 0 20px 40px rgba(0, 0, 0, 0.15);
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }
    ::-webkit-scrollbar-track {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 10px;
    }
    ::-webkit-scrollbar-thumb {
        background: var(--primary-gradient);
        border-radius: 10px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: var(--dark-gradient);
    }
    
    /* Main app container */
    .main .block-container {
        padding: 2rem 1rem;
        max-width: 1200px;
        font-family: 'Inter', sans-serif;
    }
    
    /* Animated title */
    .main-title {
        background: var(--primary-gradient);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 3rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 2rem;
        animation: fadeInUp 1s ease-out;
        text-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    /* Glass morphism cards */
    .glass-card {
        background: var(--glass-bg);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid var(--glass-border);
        border-radius: 20px;
        padding: 2rem;
        margin: 1rem 0;
        box-shadow: var(--shadow-soft);
        transition: all 0.3s ease;
    }
    
    .glass-card:hover {
        transform: translateY(-5px);
        box-shadow: var(--shadow-medium);
    }
    
    /* Enhanced tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1rem;
        background: var(--glass-bg);
        padding: 0.5rem;
        border-radius: 15px;
        backdrop-filter: blur(10px);
        margin-bottom: 2rem;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 12px;
        padding: 0.8rem 1.5rem;
        border: none;
        transition: all 0.3s ease;
        font-weight: 500;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background: var(--glass-border);
        transform: translateY(-2px);
    }
    
    .stTabs [aria-selected="true"] {
        background: var(--primary-gradient) !important;
        color: white !important;
        box-shadow: var(--shadow-soft);
    }
    
    /* Beautiful buttons */
    .stButton button {
        background: var(--primary-gradient);
        border: none;
        border-radius: 12px;
        color: white;
        font-weight: 600;
        padding: 0.75rem 2rem;
        transition: all 0.3s ease;
        box-shadow: var(--shadow-soft);
        font-family: 'Inter', sans-serif;
    }
    
    .stButton button:hover {
        transform: translateY(-3px) scale(1.05);
        box-shadow: var(--shadow-medium);
    }
    
    .stButton button:active {
        transform: translateY(0) scale(1);
    }
    
    /* Success button variant */
    .success-btn button {
        background: var(--success-gradient) !important;
    }
    
    /* Warning button variant */
    .warning-btn button {
        background: var(--warning-gradient) !important;
    }
    
    /* Info button variant */
    .info-btn button {
        background: var(--info-gradient) !important;
    }
    
    /* Enhanced input fields */
    .stTextInput input, .stTextArea textarea, .stSelectbox select {
        background: var(--glass-bg);
        border: 2px solid var(--glass-border);
        border-radius: 12px;
        padding: 0.75rem;
        font-family: 'Inter', sans-serif;
        transition: all 0.3s ease;
        backdrop-filter: blur(10px);
    }
    
    .stTextInput input:focus, .stTextArea textarea:focus, .stSelectbox select:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
        outline: none;
    }
    
    /* File uploader styling */
    .stFileUploader {
        background: var(--glass-bg);
        border: 2px dashed var(--glass-border);
        border-radius: 15px;
        padding: 2rem;
        text-align: center;
        transition: all 0.3s ease;
        backdrop-filter: blur(10px);
    }
    
    .stFileUploader:hover {
        border-color: #667eea;
        background: rgba(102, 126, 234, 0.05);
    }
    
    /* Progress bars */
    .stProgress .st-bo {
        background: var(--primary-gradient);
        border-radius: 10px;
        height: 8px;
    }
    
    /* Chat messages */
    .stChatMessage {
        background: var(--glass-bg);
        border: 1px solid var(--glass-border);
        border-radius: 15px;
        padding: 1rem;
        margin: 0.5rem 0;
        backdrop-filter: blur(10px);
        animation: slideIn 0.3s ease-out;
    }
    
    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateX(-20px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }
    
    /* Enhanced expanders */
    .streamlit-expanderHeader {
        background: var(--glass-bg);
        border-radius: 12px;
        padding: 1rem;
        border: 1px solid var(--glass-border);
        backdrop-filter: blur(10px);
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .streamlit-expanderHeader:hover {
        background: var(--glass-border);
        transform: translateY(-2px);
    }
    
    /* Enhanced dataframe */
    .stDataFrame {
        background: var(--glass-bg);
        border-radius: 15px;
        overflow: hidden;
        backdrop-filter: blur(10px);
        box-shadow: var(--shadow-soft);
    }
    
    /* Metrics styling */
    .metric-card {
        background: var(--glass-bg);
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        border: 1px solid var(--glass-border);
        backdrop-filter: blur(10px);
        box-shadow: var(--shadow-soft);
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: var(--shadow-medium);
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        background: var(--primary-gradient);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .metric-label {
        font-size: 0.9rem;
        opacity: 0.8;
        margin-top: 0.5rem;
    }
    
    /* Alert styling */
    .stAlert {
        border-radius: 12px;
        border: none;
        backdrop-filter: blur(10px);
        box-shadow: var(--shadow-soft);
    }
    
    /* Success alert */
    .stSuccess {
        background: linear-gradient(135deg, rgba(17, 153, 142, 0.1) 0%, rgba(56, 239, 125, 0.1) 100%);
        border-left: 4px solid #11998e;
    }
    
    /* Info alert */
    .stInfo {
        background: linear-gradient(135deg, rgba(79, 172, 254, 0.1) 0%, rgba(0, 242, 254, 0.1) 100%);
        border-left: 4px solid #4facfe;
    }
    
    /* Warning alert */
    .stWarning {
        background: linear-gradient(135deg, rgba(240, 147, 251, 0.1) 0%, rgba(245, 87, 108, 0.1) 100%);
        border-left: 4px solid #f093fb;
    }
    
    /* Column spacing */
    .element-container {
        margin: 0.5rem 0;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: var(--dark-gradient);
        backdrop-filter: blur(20px);
    }
    
    /* Loading spinner */
    .stSpinner {
        background: var(--primary-gradient);
        border-radius: 50%;
    }
    
    /* Audio player */
    .stAudio {
        background: var(--glass-bg);
        border-radius: 12px;
        padding: 1rem;
        backdrop-filter: blur(10px);
        border: 1px solid var(--glass-border);
    }
    
    /* Divider styling */
    .stDivider {
        margin: 2rem 0;
    }
    
    /* Custom animations */
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
    
    .pulse-animation {
        animation: pulse 2s infinite;
    }
    
    @keyframes bounce {
        0%, 20%, 50%, 80%, 100% { transform: translateY(0); }
        40% { transform: translateY(-10px); }
        60% { transform: translateY(-5px); }
    }
    
    .bounce-animation {
        animation: bounce 2s infinite;
    }
    
    /* Floating action button style */
    .floating-btn {
        position: fixed;
        bottom: 2rem;
        right: 2rem;
        width: 60px;
        height: 60px;
        border-radius: 50%;
        background: var(--primary-gradient);
        color: white;
        border: none;
        box-shadow: var(--shadow-strong);
        cursor: pointer;
        z-index: 1000;
        transition: all 0.3s ease;
    }
    
    .floating-btn:hover {
        transform: scale(1.1);
        box-shadow: 0 25px 50px rgba(0, 0, 0, 0.2);
    }
    
    /* Responsive design */
    @media (max-width: 768px) {
        .main-title {
            font-size: 2rem;
        }
        
        .glass-card {
            padding: 1rem;
            margin: 0.5rem 0;
        }
        
        .stTabs [data-baseweb="tab"] {
            padding: 0.6rem 1rem;
        }
    }
    </style>
    """, unsafe_allow_html=True)

def create_section_header(title, icon, description=""):
    st.markdown(f"""
    <div class="glass-card">
        <h2 style="display: flex; align-items: center; gap: 0.5rem; margin: 0;">
            <span style="font-size: 1.5rem;">{icon}</span>
            <span style="background: var(--primary-gradient); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text; font-weight: 600;">{title}</span>
        </h2>
        {f'<p style="margin: 0.5rem 0 0 0; opacity: 0.8;">{description}</p>' if description else ''}
    </div>
    """, unsafe_allow_html=True)

def create_metric_card(title, value, description=""):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{value}</div>
        <div class="metric-label">{title}</div>
        {f'<div style="font-size: 0.8rem; opacity: 0.6; margin-top: 0.5rem;">{description}</div>' if description else ''}
    </div>
    """, unsafe_allow_html=True)

APP_TITLE = "MediCare AI Assistant"

ensure_dirs()
load_dotenv()

st.set_page_config(
    page_title=APP_TITLE,
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="🏥",
)

# Inject custom CSS
inject_custom_css()

init_db()
disclaimer_banner()

# Beautiful animated title
st.markdown(f'<h1 class="main-title">🏥 {APP_TITLE}</h1>', unsafe_allow_html=True)

# Subtitle with description
st.markdown("""
<div style="text-align: center; margin-bottom: 2rem; opacity: 0.8;">
    <p style="font-size: 1.2rem; margin: 0;">Advanced Medical RAG System with Multi-Modal Capabilities</p>
    <p style="font-size: 1rem; margin: 0.5rem 0;">Upload documents, ask questions, and get AI-powered medical insights</p>
</div>
""", unsafe_allow_html=True)

if "kb" not in st.session_state:
    st.session_state.kb = VectorKnowledgeBase(persist_dir="vectorstore")
if "ingested" not in st.session_state:
    st.session_state.ingested = False
if "messages" not in st.session_state:
    st.session_state.messages = {"rag": [], "doctor": []}
if "latest_file" not in st.session_state:
    st.session_state.latest_file = None

tab_rag, tab_doctor, tab_db = st.tabs(["🔍 RAG Chatbot", "👩‍⚕️ AI Doctor", "📊 Analytics Dashboard"])

##RAG Chatbot##

with tab_rag:
    create_section_header("Document-Based Question Answering", "📄", 
                         "Upload your medical documents and get intelligent answers based on their content")
    
    # Document upload section
    with st.expander("📂 Document Upload Center", expanded=not st.session_state.ingested):
        st.markdown("### Upload Medical Documents")
        uploaded_files = st.file_uploader(
            "Drag and drop your PDF files here", 
            type=["pdf"], 
            accept_multiple_files=True,
            help="Support for medical papers, research documents, clinical guidelines, etc."
        )
        
        if uploaded_files:
            col1, col2 = st.columns([3, 1])
            with col1:
                with st.spinner("🔄 Processing your documents..."):
                    ingestor = PDFIngestor()
                    chunks = []
                    for f in uploaded_files:
                        content = f.read()
                        st.session_state.latest_file = f.name
                        chunks += ingestor.load_pdf_bytes(content, source_name=f.name)
                    st.session_state.kb.add_documents(chunks)
                    st.session_state.ingested = True
                    
            with col2:
                create_metric_card("Documents", len(uploaded_files))
                create_metric_card("Chunks", len(chunks))
            
            st.success(f"✅ Successfully processed {len(chunks)} chunks from {len(uploaded_files)} document(s)")

    # Chat interface
    st.markdown("### 💬 Chat Interface")
    
    # Display chat messages
    for msg in st.session_state.messages["rag"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    
    # Chat input
    rag_q = st.chat_input("🤔 Ask anything about your uploaded documents...")
    
    if rag_q:
        st.session_state.messages["rag"].append({"role": "user", "content": rag_q})
        with st.chat_message("user"):
            st.markdown(rag_q)
        
        result: Dict[str, Any] = {"answer": "", "confidence": 0.0, "sources": []}
        with st.chat_message("assistant"):
            with st.spinner("🧠 Analyzing your question..."):
                context = build_context(st.session_state.messages["rag"], k=3)
                composite_q = f"{context}\n\nUser: {rag_q}" if context else rag_q
                docs = []
                if st.session_state.ingested:
                    retriever = st.session_state.kb.get_retriever(top_k=4)
                    docs = retriever(composite_q)
                result = generate_answer(
                    question=composite_q,
                    docs=docs,
                    system_prompt=SYSTEM_PROMPT,
                    latest_file=st.session_state.latest_file,
                    allow_general_fallback=True,
                )
                
                # Display answer with beautiful formatting
                st.markdown("### 💡 Answer")
                st.write(result["answer"])
                
                # Confidence indicator
                conf_val = float(result.get("confidence") or similarity_confidence(docs))
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.progress(min(conf_val, 1.0))
                with col2:
                    st.metric("Confidence", f"{conf_val:.1%}")
                
                # Sources section
                if result.get("sources"):
                    st.markdown("### 📚 Sources")
                    for i, src in enumerate(result["sources"], 1):
                        st.markdown(f"""
                        **{i}.** {src['source']} (Page {src['page']})  
                        *{src['preview']}...*
                        """)
                else:
                    st.info("💫 Generated using AI knowledge (no specific document sources)")
        
        st.session_state.messages["rag"].append({"role": "assistant", "content": result["answer"]})
        save_to_db(
            tab="rag",
            mode="text",
            user_input=rag_q,
            ai_response=result["answer"],
            confidence=float(result.get("confidence") or 0.0),
        )

## AI Doctor (Multi-Modal)##

with tab_doctor:
    create_section_header("AI Medical Assistant", "👩‍⚕️", 
                         "Multi-modal medical consultation with text, voice, and image analysis")

    # Display chat messages
    for msg in st.session_state.messages["doctor"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Text input
    dq = st.chat_input("✍️ Describe your medical concern or question...")
    
    if dq:
        st.session_state.messages["doctor"].append({"role": "user", "content": dq})
        with st.chat_message("user"):
            st.markdown(dq)
        
        context = build_context(st.session_state.messages["doctor"], k=4)
        composite_query = f"{context}\n\nUser: {dq}" if context else dq
        
        with st.chat_message("assistant"):
            with st.spinner("🩺 Analyzing your concern..."):
                docs = []
                if st.session_state.ingested:
                    retriever = st.session_state.kb.get_retriever(top_k=5)
                    docs = retriever(composite_query)
                result_doc = generate_answer(
                    question=composite_query,
                    docs=docs,
                    system_prompt=SYSTEM_PROMPT,
                    latest_file=st.session_state.latest_file,
                    allow_general_fallback=True,
                )
                conf = float(result_doc.get("confidence") or similarity_confidence(docs))
                
                st.markdown("### 🩺 Medical Response")
                st.write(result_doc["answer"])
                
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.progress(min(conf, 1.0))
                with col2:
                    st.metric("Reliability", f"{conf:.1%}")
                
                if result_doc.get("sources"):
                    with st.expander("📚 Medical Literature Sources"):
                        for src in result_doc["sources"]:
                            st.markdown(f"• **{src['source']}** (p.{src['page']}) — _{src['preview']}..._")
        
        st.session_state.messages["doctor"].append({"role": "assistant", "content": result_doc["answer"]})
        save_to_db(tab="doctor", mode="text", user_input=dq, ai_response=result_doc["answer"], confidence=conf)

    st.markdown("---")
    
    # Voice and image features in columns
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🎤 Voice Consultation")
        
        # Single voice question
        st.markdown("#### Quick Voice Question")
        if st.button("🎙 Start Recording", key="voice_single", type="primary"):
            try:
                if HAS_VOICE_UTILS:
                    voice_text = record_single_question()
                else:
                    if not sr:
                        st.error("SpeechRecognition not installed. `pip install SpeechRecognition`")
                        voice_text = None
                    else:
                        r = sr.Recognizer()
                        with sr.Microphone() as source:
                            with st.spinner("🎧 Listening... Speak clearly"):
                                audio = r.listen(source, timeout=5, phrase_time_limit=10)
                        st.success("Voice captured! Transcribing...")
                        voice_text = r.recognize_google(audio)
                
                if voice_text:
                    st.session_state.messages["doctor"].append({"role": "user", "content": voice_text})
                    with st.chat_message("user"):
                        st.markdown(f"🗣️ **Voice Input:** {voice_text}")
                    
                    context = build_context(st.session_state.messages["doctor"], k=4)
                    composite_query = f"{context}\n\nUser: {voice_text}" if context else voice_text
                    
                    with st.chat_message("assistant"):
                        with st.spinner("🧠 Processing voice input..."):
                            docs = []
                            if st.session_state.ingested:
                                retriever = st.session_state.kb.get_retriever(top_k=5)
                                docs = retriever(composite_query)
                            result_v = generate_answer(
                                question=composite_query,
                                docs=docs,
                                system_prompt=SYSTEM_PROMPT,
                                latest_file=st.session_state.latest_file,
                                allow_general_fallback=True,
                            )
                            conf = float(result_v.get("confidence") or similarity_confidence(docs))
                            
                            st.write(result_v["answer"])
                            st.progress(min(conf, 1.0))
                            
                            # Text-to-speech
                            try:
                                tts = gTTS(result_v["answer"])
                                out = io.BytesIO()
                                tts.write_to_fp(out)
                                st.audio(out.getvalue(), format="audio/mp3")
                            except Exception:
                                st.warning("Could not generate audio response")
                    
                    st.session_state.messages["doctor"].append({"role": "assistant", "content": result_v["answer"]})
                    save_to_db(tab="doctor", mode="voice_single", user_input=voice_text, ai_response=result_v["answer"], confidence=conf)
            except Exception as e:
                st.error(f"🎤 Voice input failed: {e}")

        # Audio file upload
        st.markdown("#### Upload Audio File")
        audio_file = st.file_uploader("Choose audio file", type=["wav", "mp3"], key="audio_upload")
        if audio_file:
            try:
                import tempfile
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    tmp.write(audio_file.read())
                    tmp_path = tmp.name

                if not sr:
                    st.error("SpeechRecognition not installed.")
                else:
                    recognizer = sr.Recognizer()
                    with sr.AudioFile(tmp_path) as source:
                        audio_data = recognizer.record(source)

                    try:
                        user_text = recognizer.recognize_google(audio_data)
                        st.success(f"🗣 **Transcribed:** {user_text}")

                        st.session_state.messages["doctor"].append({"role": "user", "content": user_text})
                        with st.chat_message("user"):
                            st.markdown(user_text)

                        context = build_context(st.session_state.messages["doctor"], k=4)
                        composite_query = f"{context}\n\nUser: {user_text}" if context else user_text

                        with st.chat_message("assistant"):
                            with st.spinner("Analyzing..."):
                                docs = []
                                if st.session_state.ingested:
                                    retriever = st.session_state.kb.get_retriever(top_k=5)
                                    docs = retriever(composite_query)
                                result_a = generate_answer(
                                    question=composite_query,
                                    docs=docs,
                                    system_prompt=SYSTEM_PROMPT,
                                    latest_file=st.session_state.latest_file,
                                    allow_general_fallback=True,
                                )
                                conf = float(result_a.get("confidence") or similarity_confidence(docs))
                                st.markdown(result_a["answer"])
                                st.progress(min(conf, 1.0))

                        st.session_state.messages["doctor"].append({"role": "assistant", "content": result_a["answer"]})
                        save_to_db(
                            tab="doctor",
                            mode="voice_upload",
                            user_input=user_text,
                            ai_response=result_a["answer"],
                            confidence=conf,
                        )
                    except sr.UnknownValueError:
                        st.error("Could not understand the audio")
                    except sr.RequestError:
                        st.error("Speech recognition service error")

            except Exception as e:
                st.error(f"❌ Failed to process uploaded audio: {e}")

    with col2:
        st.markdown("### 🖼️ Image Analysis")
        
        # Image upload
        img_file = st.file_uploader("Upload medical image", type=["png", "jpg", "jpeg"], key="image_upload")
        
        if img_file:
            # Display uploaded image
            image = Image.open(img_file).convert("RGB")
            st.image(image, caption="Uploaded Medical Image", use_container_width=True)
            
            if st.button("🔍 Analyze Image", type="primary", key="analyze_image"):
                user_text = dq or "User submitted a medical image for analysis."
                image_caption = None
                
                with st.spinner("🔬 Processing medical image..."):
                    try:
                        if HAS_TRANSFORMERS:
                            cap_pipe = pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")
                            caps = cap_pipe(image)
                            image_caption = caps[0]["generated_text"] if caps else None
                        else:
                            image_caption = "🖼 Image received; transformers not installed for detailed analysis."
                    except Exception as e:
                        image_caption = f"❌ Failed to process image: {e}"
                
                st.session_state.messages["doctor"].append({"role": "user", "content": user_text})
                
                context = build_context(st.session_state.messages["doctor"], k=4)
                composite_query = f"{context}\n\nUser: {user_text}" if context else user_text
                if image_caption:
                    composite_query += f"\n\n[Image analysis]: {image_caption}"
                
                docs = []
                if st.session_state.ingested:
                    retriever = st.session_state.kb.get_retriever(top_k=5)
                    docs = retriever(composite_query)
                
                result_i = generate_answer(
                    question=composite_query,
                    docs=docs,
                    system_prompt=SYSTEM_PROMPT,
                    latest_file=st.session_state.latest_file,
                    allow_general_fallback=True,
                )
                conf = float(result_i.get("confidence") or similarity_confidence(docs))
                
                st.markdown("### 🩺 Image Analysis Results")
                if image_caption:
                    st.info(f"**Image Description:** {image_caption}")
                
                st.markdown(result_i["answer"])
                st.progress(min(conf, 1.0))
                st.caption(f"Analysis Confidence: {conf:.1%}")
                
                if result_i.get("sources"):
                    with st.expander("📚 Related Medical Literature"):
                        for src in result_i["sources"]:
                            st.markdown(f"• **{src['source']}** (p.{src['page']}) — _{src['preview']}..._")
                
                # Audio response option
                if st.checkbox("🔊 Generate Audio Response", key="tts_image"):
                    try:
                        tts = gTTS(result_i["answer"])
                        out = io.BytesIO()
                        tts.write_to_fp(out)
                        st.audio(out.getvalue(), format="audio/mp3")
                        st.download_button("⬇ Download Audio", data=out.getvalue(), file_name="medical_response.mp3")
                    except Exception as e:
                        st.warning(f"TTS generation failed: {e}")
                
                st.session_state.messages["doctor"].append({"role": "assistant", "content": result_i["answer"]})
                save_to_db(tab="doctor", mode="image", user_input=user_text, ai_response=result_i["answer"], confidence=conf)

    # Continuous conversation section
    st.markdown("---")
    st.markdown("### 🎧 Continuous Voice Conversation")
    st.info("💡 Start a hands-free conversation with the AI doctor. Say 'stop' to end the conversation.")
    
    if "voice_active" not in st.session_state:
        st.session_state.voice_active = False
    
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        if st.button("▶ Start Chat", type="primary", disabled=st.session_state.voice_active):
            st.session_state.voice_active = True
    
    with col2:
        if st.button("🛑 Stop Chat", type="secondary", disabled=not st.session_state.voice_active):
            st.session_state.voice_active = False
            st.success("✅ Conversation ended")
    
    with col3:
        if st.session_state.voice_active:
            st.markdown("🟢 **ACTIVE** - Listening for voice input...")
        else:
            st.markdown("🔴 **INACTIVE** - Click start to begin")

    if st.session_state.voice_active:
        if not sr:
            st.error("SpeechRecognition not installed. `pip install SpeechRecognition`")
        else:
            try:
                r = sr.Recognizer()
                with sr.Microphone() as source:
                    st.info("🎤 Listening... Speak your question")
                    audio = r.listen(source, timeout=5, phrase_time_limit=8)
                
                try:
                    query = r.recognize_google(audio)
                    st.success(f"🗣️ You said: **{query}**")
                except sr.UnknownValueError:
                    st.warning("🤔 Didn't catch that. Please try again.")
                    query = None
                except sr.RequestError:
                    st.error("❌ Speech recognition service error")
                    st.session_state.voice_active = False
                    query = None
                
                if query:
                    if "stop" in query.lower():
                        st.success("🛑 Conversation stopped by voice command")
                        st.session_state.voice_active = False
                    else:
                        st.session_state.messages["doctor"].append({"role": "user", "content": query})
                        
                        context = build_context(st.session_state.messages["doctor"], k=4)
                        composite_query = f"{context}\n\nUser: {query}" if context else query
                        
                        with st.spinner("🧠 Processing your question..."):
                            docs = []
                            if st.session_state.ingested:
                                retriever = st.session_state.kb.get_retriever(top_k=3)
                                docs = retriever(composite_query)
                            
                            result_c = generate_answer(
                                question=composite_query,
                                docs=docs,
                                system_prompt=SYSTEM_PROMPT,
                                latest_file=st.session_state.latest_file,
                                allow_general_fallback=True,
                            )
                            conf = float(result_c.get("confidence") or similarity_confidence(docs))
                            
                            st.markdown("🩺 **AI Doctor Response:**")
                            st.write(result_c["answer"])
                            st.progress(min(conf, 1.0))
                            
                            # Auto-generate speech
                            try:
                                tts = gTTS(result_c["answer"])
                                out = io.BytesIO()
                                tts.write_to_fp(out)
                                st.audio(out.getvalue(), format="audio/mp3", autoplay=True)
                            except Exception:
                                st.warning("Could not generate audio response")
                        
                        st.session_state.messages["doctor"].append({"role": "assistant", "content": result_c["answer"]})
                        save_to_db(tab="doctor", mode="voice_continuous", user_input=query, ai_response=result_c["answer"], confidence=conf)
            
            except Exception as e:
                st.error(f"❌ Continuous conversation failed: {e}")
                st.session_state.voice_active = False

    # Clear chat option
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        if st.button("🧹 Clear Chat History", type="secondary"):
            st.session_state.messages["doctor"] = []
            st.success("✅ Chat history cleared")

#Conversations (DB Viewer)#

with tab_db:
    create_section_header("Analytics Dashboard", "📊", 
                         "Monitor conversations, analyze patterns, and export data")
    
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='chat_history'")
    exists = c.fetchone() is not None
    
    if not exists:
        st.warning("⚠️ No conversation history found. Start chatting to see analytics!")
        conn.close()
    else:
        # Load data
        df = pd.read_sql_query(
            "SELECT id, tab, mode, user_input, ai_response, confidence, timestamp FROM chat_history ORDER BY id DESC",
            conn,
        )
        conn.close()
        
        if df.empty:
            st.info("💬 No conversations yet. Start chatting to see your analytics!")
        else:
            # Convert timestamp
            if "timestamp" in df.columns:
                try:
                    df["timestamp"] = pd.to_datetime(df["timestamp"])
                except Exception:
                    pass
            
            # Overview metrics
            st.markdown("### 📈 Overview Metrics")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                create_metric_card("Total Conversations", len(df), "All interactions")
            
            with col2:
                avg_confidence = df['confidence'].mean() if 'confidence' in df.columns else 0
                create_metric_card("Avg Confidence", f"{avg_confidence:.1%}", "Response reliability")
            
            with col3:
                rag_count = len(df[df['tab'] == 'rag']) if 'tab' in df.columns else 0
                create_metric_card("RAG Queries", rag_count, "Document-based")
            
            with col4:
                doctor_count = len(df[df['tab'] == 'doctor']) if 'tab' in df.columns else 0
                create_metric_card("Doctor Consults", doctor_count, "Medical assistance")
            
            st.markdown("---")
            
            # Filters section
            st.markdown("### 🔍 Data Filters")
            
            filter_cols = st.columns(4)
            with filter_cols[0]:
                tab_filter = st.selectbox("Select Tab", options=["All"] + sorted(df["tab"].dropna().unique().tolist()), key="tab_filter")
            
            with filter_cols[1]:
                mode_filter = st.selectbox("Select Mode", options=["All"] + sorted(df["mode"].dropna().unique().tolist()), key="mode_filter")
            
            with filter_cols[2]:
                if pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
                    min_date = df["timestamp"].dt.date.min()
                    max_date = df["timestamp"].dt.date.max()
                else:
                    min_date = datetime.now().date()
                    max_date = datetime.now().date()
                start_date = st.date_input("Start Date", min_value=min_date, max_value=max_date, value=min_date, key="start_filter")
            
            with filter_cols[3]:
                end_date = st.date_input("End Date", min_value=min_date, max_value=max_date, value=max_date, key="end_filter")
            
            # Search functionality
            search = st.text_input("🔍 Search conversations", placeholder="Search in any field...")
            
            # Apply filters
            df_filtered = df.copy()
            
            if tab_filter != "All":
                df_filtered = df_filtered[df_filtered["tab"] == tab_filter]
            
            if mode_filter != "All":
                df_filtered = df_filtered[df_filtered["mode"] == mode_filter]
            
            if pd.api.types.is_datetime64_any_dtype(df_filtered["timestamp"]):
                df_filtered = df_filtered[
                    (df_filtered["timestamp"].dt.date >= start_date) & 
                    (df_filtered["timestamp"].dt.date <= end_date)
                ]
            
            if search:
                mask = df_filtered.astype(str).apply(
                    lambda x: x.str.contains(search, case=False, na=False)
                ).any(axis=1)
                df_filtered = df_filtered[mask]
            
            # Display options
            st.markdown("### ⚙️ Display Options")
            display_cols = st.columns(4)
            
            with display_cols[0]:
                page_size = st.selectbox("Rows per page", options=[10, 25, 50, 100], index=1, key="page_size")
            
            with display_cols[1]:
                sort_col = st.selectbox("Sort by", options=df_filtered.columns.tolist(), index=0, key="sort_col")
            
            with display_cols[2]:
                sort_desc = st.toggle("Descending order", value=True, key="sort_desc")
            
            with display_cols[3]:
                show_conf_bars = st.toggle("Show confidence bars", value=True, key="show_conf")
            
            # Sort data
            df_filtered = df_filtered.sort_values(by=sort_col, ascending=not sort_desc)
            
            # Pagination
            total_rows = len(df_filtered)
            total_pages = max(1, (total_rows + page_size - 1) // page_size)
            
            if total_rows > 0:
                page_num = st.number_input(
                    "Page", 
                    min_value=1, 
                    max_value=total_pages, 
                    value=1, 
                    step=1,
                    key="page_num"
                )
                
                start_idx = (page_num - 1) * page_size
                end_idx = start_idx + page_size
                df_page = df_filtered.iloc[start_idx:end_idx]
                
                # Display results
                st.markdown(f"### 📋 Results")
                st.caption(f"Showing {len(df_page)} of {total_rows} conversations • Page {page_num} of {total_pages}")
                
                # Enhanced dataframe display
                if show_conf_bars and "confidence" in df_page.columns:
                    df_display = df_page.copy()
                    try:
                        df_display["confidence"] = df_display["confidence"].astype(float)
                    except Exception:
                        pass
                    st.dataframe(df_display, use_container_width=True, height=400)
                else:
                    st.dataframe(df_page, use_container_width=True, height=400)
                
                # Export options
                st.markdown("### 💾 Export Data")
                export_cols = st.columns(3)
                
                with export_cols[0]:
                    csv_bytes = df_filtered.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "📊 Download CSV", 
                        data=csv_bytes, 
                        file_name="conversations_export.csv", 
                        mime="text/csv",
                        type="primary"
                    )
                
                with export_cols[1]:
                    json_bytes = df_filtered.to_json(orient="records", date_format="iso").encode("utf-8")
                    st.download_button(
                        "📄 Download JSON", 
                        data=json_bytes, 
                        file_name="conversations_export.json", 
                        mime="application/json"
                    )
                
                # Individual record viewer
                st.markdown("---")
                with st.expander("🔍 View Individual Record", expanded=False):
                    if not df.empty:
                        record_id = st.number_input(
                            "Record ID", 
                            min_value=int(df["id"].min()), 
                            max_value=int(df["id"].max()), 
                            value=int(df["id"].max()), 
                            step=1,
                            key="record_id"
                        )
                        
                        record = df[df["id"] == record_id]
                        if record.empty:
                            st.warning("⚠️ Record not found")
                        else:
                            r = record.iloc[0].to_dict()
                            
                            # Display record details in a beautiful format
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.markdown("**📋 Record Details**")
                                st.write(f"**ID:** {r.get('id')}")
                                st.write(f"**Tab:** {r.get('tab')}")
                                st.write(f"**Mode:** {r.get('mode')}")
                                st.write(f"**Timestamp:** {r.get('timestamp')}")
                                if 'confidence' in r:
                                    conf_val = r.get('confidence', 0)
                                    st.write(f"**Confidence:** {conf_val:.1%}" if conf_val else "**Confidence:** N/A")
                            
                            with col2:
                                if 'confidence' in r and r.get('confidence'):
                                    st.markdown("**🎯 Confidence Score**")
                                    st.progress(float(r.get('confidence', 0)))
                            
                            st.markdown("**👤 User Input:**")
                            st.text_area("User Input", value=str(r.get("user_input") or ""), height=100, disabled=True, key="user_display", label_visibility="collapsed")
                            
                            st.markdown("**🤖 AI Response:**")
                            st.text_area("AI Response", value=str(r.get("ai_response") or ""), height=200, disabled=True, key="ai_display", label_visibility="collapsed")
            else:
                st.info("🔍 No records match your current filters")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; opacity: 0.6; padding: 2rem 0;">
    <p>🏥 MediCare AI Assistant • Built with ❤️ for Healthcare</p>
    <p style="font-size: 0.8rem;">Advanced RAG Technology • Multi-Modal Analysis • HIPAA Compliant Design</p>
</div>
""", unsafe_allow_html=True)