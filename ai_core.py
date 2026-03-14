import io
import os
from typing import List, Optional
from PyPDF2 import PdfReader

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

def _load_env():
    """Load .env if present (supports python-dotenv or simple parsing)."""
    env_path = os.path.join(os.getcwd(), ".env")
    try:
        from dotenv import load_dotenv
        load_dotenv(env_path, override=False)
        return
    except Exception:
        pass
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                if key and key not in os.environ:
                    os.environ[key] = value.strip().strip('"').strip("'")


_load_env()


def mask_phi(text: str, patient_name: Optional[str] = None) -> str:
    """Basic masking for patient identifiers in extracted documents."""
    if not text:
        return text
    masked = text
    if patient_name:
        masked = masked.replace(patient_name, "[REDACTED]")
    # Emails
    masked = __import__("re").sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[REDACTED_EMAIL]", masked)
    # Phone numbers (simple)
    masked = __import__("re").sub(r"\b(\+?\d{1,3}[-.\s]?)?(\(?\d{2,4}\)?[-.\s]?){2,4}\d{3,4}\b", "[REDACTED_PHONE]", masked)
    # Dates (DOB-like)
    masked = __import__("re").sub(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b", "[REDACTED_DATE]", masked)
    return masked

# --- SYSTEM PROMPTS (The Brain) ---
CARE_MENTOR_SYSTEM = (
    "You are CareMentor, an AI Patient Personal Coach. "
    "Be concise, supportive, and clinically cautious. "
    "Never diagnose; encourage professional care when appropriate. "
    "Use the Health Literacy Framework: if you use complex terms, "
    "also provide a Simple English explanation in parentheses."
)

FEARLESS_QUESTION_SYSTEM = (
    "You are a non-judgmental mentor. Answer the patient's questions "
    "with zero time pressure or embarrassment. Use plain, friendly language. "
    "Make the patient feel safe and heard."
)

# --- CLIENT INITIALIZATION ---
def _get_client():
    """Logic to prefer Groq (Fast/Free) over OpenAI (Backup)"""
    groq_key = os.getenv("GROQ_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    
    # Priority: Groq (stable model)
    if groq_key:
        return OpenAI(
            api_key=groq_key, 
            base_url="https://api.groq.com/openai/v1"
        ), "llama-3.3-70b-versatile"
    
    # Fallback: OpenAI
    if openai_key:
        return OpenAI(api_key=openai_key), "gpt-5-mini"
        
    raise RuntimeError("API Keys missing! Check your .env file.")


def _get_openai_audio_client():
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is required for voice transcription/tts.")
    return OpenAI(api_key=key)


def transcribe_audio(file_bytes: bytes, filename: str = "audio.wav") -> str:
    """Speech-to-text using OpenAI audio transcriptions."""
    client = _get_openai_audio_client()
    audio_file = io.BytesIO(file_bytes)
    audio_file.name = filename
    transcript = client.audio.transcriptions.create(
        model="gpt-4o-transcribe",
        file=audio_file,
        response_format="text",
    )
    if hasattr(transcript, "text"):
        return transcript.text.strip()
    if isinstance(transcript, str):
        return transcript.strip()
    return str(transcript).strip()


def text_to_speech(text: str, voice: str = "alloy") -> bytes:
    """Text-to-speech using OpenAI audio speech endpoint."""
    client = _get_openai_audio_client()
    response = client.audio.speech.create(
        model="tts-1",
        voice=voice,
        input=text[:4000],
    )
    if hasattr(response, "read"):
        return response.read()
    if hasattr(response, "content"):
        return response.content
    return bytes(response)

# --- TOOLKIT ---
def extract_pdf_text(file_bytes: bytes) -> str:
    """Extracts text from uploaded PDF lab reports"""
    try:
        reader = PdfReader(file_bytes)
        return "\n".join([page.extract_text() or "" for page in reader.pages]).strip()
    except Exception:
        return "Error: Could not read PDF."

COMPLEX_TERMS = {
    "hypertension": "high blood pressure",
    "hyperglycemia": "high blood sugar",
    "tachycardia": "fast heart rate",
    "systolic": "top BP number",
    "diastolic": "bottom BP number",
    "a1c": "3-month sugar average"
}

def add_simple_explanations(text: str) -> str:
    """Post-processor to ensure 'No-Jargon' compliance"""
    lower = text.lower()
    found = [f"- {t}: {s}" for t, s in COMPLEX_TERMS.items() if t in lower]
    if not found:
        return text
    return text + "\n\n**Simple English Guide:**\n" + "\n".join(found)

# --- CORE CHAT ENGINE ---
def _chat(messages: List[dict], system_prompt: str) -> str:
    try:
        client, model = _get_client()
        full_messages = [{"role": "system", "content": system_prompt}] + messages
        response = client.chat.completions.create(
            model=model,
            messages=full_messages,
            temperature=0.3, # Low temp for clinical consistency
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"⚠️ Mentor Connection Error: Please check your internet or API key. ({str(e)})"

# --- PUBLIC FUNCTIONS (Used by app.py) ---

def generate_response(messages: List[dict], latest_metrics: Optional[dict] = None, persona: Optional[str] = None) -> str:
    """General AI Coach chat with proactive safety alerts"""
    proactive = ""
    if latest_metrics and latest_metrics.get("sugar", 0) >= 250:
        proactive = "🚨 **Care Note:** Your sugar reading is high. Please stay hydrated and follow your clinician's high-sugar protocol. \n\n"
    
    system = f"{CARE_MENTOR_SYSTEM} You are speaking to: {persona or 'a patient'}."
    return proactive + add_simple_explanations(_chat(messages, system))

def generate_fearless_response(messages: List[dict], persona: Optional[str] = None) -> str:
    """Patient-centered portal for 'embarrassing' questions"""
    system = f"{FEARLESS_QUESTION_SYSTEM} Tailor tone for: {persona or 'a patient'}."
    return add_simple_explanations(_chat(messages, system))

def summarize_missed_visits(pdf_text: str, persona: Optional[str] = None) -> str:
    """Extracts follow-ups from PDFs and simplifies them based on persona"""
    prompt = f"Analyze this document for {persona}. Summarize any missed visits or upcoming tests mentioned. Be encouraging."
    return _chat([{"role": "user", "content": f"Document:\n{pdf_text}"}], CARE_MENTOR_SYSTEM)

def reexplain_test_results(pdf_text: str, persona: Optional[str] = None) -> str:
    """The Jargon Buster: Explains lab results based on literacy level"""
    prompt = (
        f"The patient is {persona}. Re-explain these lab results. "
        "Highlight 1) What is okay, 2) What is high/low, and 3) A simple question for their doctor."
    )
    return add_simple_explanations(_chat([{"role": "user", "content": f"Lab:\n{pdf_text}"}], prompt))

def doctor_prep_questions(trends_text: str) -> str:
    """Generates a cheat-sheet for the next doctor's appointment"""
    prompt = "Review these 7-day health trends and write 3 specific questions for the patient to ask their doctor."
    return _chat([{"role": "user", "content": f"Trends:\n{trends_text}"}], CARE_MENTOR_SYSTEM)
