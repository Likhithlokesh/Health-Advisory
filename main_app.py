import hashlib
import io
import os
import time
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import numpy as np
import wave

try:
    from streamlit_webrtc import webrtc_streamer
except Exception:
    webrtc_streamer = None

from ai_core import (
    doctor_prep_questions,
    extract_pdf_text,
    generate_fearless_response,
    generate_response,
    mask_phi,
    reexplain_test_results,
    summarize_missed_visits,
    text_to_speech,
    transcribe_audio,
)
from database_manager import (
    add_log,
    create_user,
    get_latest_log,
    get_or_create_patient,
    get_recent_trends,
    initialize_db,
    seed_patient_data,
    seed_demo_data,
    verify_user,
)
from styles import inject_css


st.set_page_config(
    page_title="HealSphere",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)
initialize_db()

st.markdown(
    """
    <style>
    [data-testid="stSidebar"],
    section[data-testid="stSidebar"],
    div[data-testid="stSidebar"] {
        background-color: #0B132B !important;
        color: #F8FAFF !important;
    }
    [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        background-color: #0B132B !important;
        color: #F8FAFF !important;
    }
    [data-testid="stSidebar"] * {
        color: #F8FAFF !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "splash_seen" not in st.session_state:
    st.session_state["splash_seen"] = False

if not st.session_state["splash_seen"]:
    st.markdown(
        """
        <style>
        .cm-splash {
            height: 70vh;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-direction: column;
            gap: 16px;
        }
        .cm-splash-title {
            font-size: 72px;
            font-weight: 800;
            color: #EAF3FF;
            letter-spacing: 1px;
            animation: zoomIn 1.1s ease-out both;
        }
        .cm-splash-sub {
            font-size: 18px;
            color: #BFD3FF;
            animation: fadeUp 1.2s ease-out both;
            animation-delay: 0.2s;
        }
        .cm-spinner {
            width: 48px;
            height: 48px;
            border-radius: 50%;
            border: 5px solid rgba(255,255,255,0.2);
            border-top-color: #38BDF8;
            animation: spin 1s linear infinite;
        }
        @keyframes zoomIn {
            0% { transform: scale(0.8); opacity: 0; }
            100% { transform: scale(1); opacity: 1; }
        }
        @keyframes fadeUp {
            0% { transform: translateY(10px); opacity: 0; }
            100% { transform: translateY(0); opacity: 1; }
        }
        @keyframes spin {
            to { transform: rotate(360deg); }
        }
        </style>
        <div class="cm-splash">
            <div class="cm-splash-title">HealSphere</div>
            <div class="cm-splash-sub">Loading your personal care space...</div>
            <div class="cm-spinner"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    time.sleep(1.5)
    st.session_state["splash_seen"] = True
    st.rerun()

st.title("HealSphere")


def _init_state():
    st.session_state.setdefault("patient_name", "")
    st.session_state.setdefault("patient_id", None)
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("fearless_history", [])
    st.session_state.setdefault("uploaded_reports", [])
    st.session_state.setdefault("large_text", False)
    st.session_state.setdefault("persona_key", "Guest")
    st.session_state.setdefault("persona_prompt", "")
    st.session_state.setdefault("prefill_patient_id", None)
    st.session_state.setdefault("systolic_input", 120)
    st.session_state.setdefault("diastolic_input", 80)
    st.session_state.setdefault("sugar_input", 95)
    st.session_state.setdefault("weight_input", 70)
    st.session_state.setdefault("last_ai_response", "")
    st.session_state.setdefault("authenticated", False)
    st.session_state.setdefault("auth_user", "")


def risk_indicator(label: str, status: str):
    colors = {
        "low": "#2E7D32",
        "moderate": "#F9A825",
        "high": "#C62828",
    }
    color = colors.get(status, "#2E7D32")
    st.markdown(
        f"<span class='cm-pill' style='background:{color};'>{label}</span>",
        unsafe_allow_html=True,
    )


def plot_trend(df: pd.DataFrame, metric: str, safe_min: int, safe_max: int, title: str):
    if df.empty:
        st.info("No data yet.")
        return
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["timestamp"], y=df[metric], mode="lines+markers", name=metric))
    fig.add_shape(
        type="rect",
        xref="paper",
        yref="y",
        x0=0,
        x1=1,
        y0=safe_min,
        y1=safe_max,
        fillcolor="rgba(11,94,215,0.12)",
        line_width=0,
        layer="below",
    )
    fig.update_layout(title=title, height=280, margin=dict(l=20, r=20, t=45, b=20))
    st.plotly_chart(fig, use_container_width=True)


def ring_chart(value: int, safe_max: int, title: str, color: str):
    safe_value = min(value, safe_max)
    remaining = max(safe_max - safe_value, 0)
    fig = go.Figure(
        data=[
            go.Pie(
                values=[safe_value, remaining],
                hole=0.75,
                marker=dict(colors=[color, "#E6EDF8"]),
                textinfo="none",
                sort=False,
            )
        ]
    )
    fig.update_layout(
        annotations=[
            dict(text=title, x=0.5, y=0.52, font_size=12, showarrow=False),
            dict(text=f"{value}", x=0.5, y=0.36, font_size=20, showarrow=False),
        ],
        showlegend=False,
        height=200,
        margin=dict(l=10, r=10, t=10, b=10),
    )
    return fig


def _collect_audio_seconds(audio_receiver, seconds: int = 4, sample_rate: int = 16000):
    frames = []
    detected_rate = None
    start = time.time()
    while time.time() - start < seconds:
        try:
            if hasattr(audio_receiver, "get_frames"):
                new_frames = audio_receiver.get_frames(timeout=1)
                if new_frames:
                    for frame in new_frames:
                        if detected_rate is None and getattr(frame, "sample_rate", None):
                            detected_rate = frame.sample_rate
                        arr = frame.to_ndarray()
                        if arr.ndim == 2:
                            arr = arr[0]
                        frames.append(arr)
            else:
                frame = audio_receiver.get_frame(timeout=1)
                if frame is not None:
                    if detected_rate is None and getattr(frame, "sample_rate", None):
                        detected_rate = frame.sample_rate
                    arr = frame.to_ndarray()
                    if arr.ndim == 2:
                        arr = arr[0]
                    frames.append(arr)
        except Exception:
            pass
    if not frames:
        return None
    if detected_rate:
        sample_rate = detected_rate
    audio = np.concatenate(frames).astype(np.float32)
    audio = np.clip(audio, -1.0, 1.0)
    audio_i16 = (audio * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_i16.tobytes())
    return buf.getvalue()


def to_trends_df(rows):
    if not rows:
        return pd.DataFrame(columns=["timestamp", "systolic", "diastolic", "sugar", "weight"])
    df = pd.DataFrame(rows, columns=["timestamp", "systolic", "diastolic", "sugar", "weight"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", errors="coerce")
    return df


def build_simple_pdf(text: str, title: str = "Doctor Prep"):
    safe_text = text.replace("(", "\\(").replace(")", "\\)")
    lines = [line.strip() for line in safe_text.splitlines() if line.strip()]
    content_lines = [f"({title}) Tj", "T*"] + [f"({line}) Tj T*" for line in lines]
    content_stream = "BT /F1 12 Tf 50 770 Td " + " ".join(content_lines) + " ET"
    content_bytes = content_stream.encode("latin-1", errors="ignore")
    xref_positions = []
    pdf = bytearray()

    def _w(s: str):
        pdf.extend(s.encode("latin-1"))

    _w("%PDF-1.4\n")
    xref_positions.append(len(pdf))
    _w("1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    xref_positions.append(len(pdf))
    _w("2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")
    xref_positions.append(len(pdf))
    _w("3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] ")
    _w("/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n")
    xref_positions.append(len(pdf))
    _w("4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
    xref_positions.append(len(pdf))
    _w(f"5 0 obj\n<< /Length {len(content_bytes)} >>\nstream\n")
    pdf.extend(content_bytes)
    _w("\nendstream\nendobj\n")

    xref_start = len(pdf)
    _w(f"xref\n0 {len(xref_positions)+1}\n0000000000 65535 f \n")
    for pos in xref_positions:
        _w(f"{pos:010d} 00000 n \n")
    _w(
        f"trailer\n<< /Size {len(xref_positions)+1} /Root 1 0 R >>\nstartxref\n{xref_start}\n%%EOF"
    )
    return bytes(pdf)


_init_state()
inject_css(st.session_state["large_text"])

if "lang" not in st.session_state:
    st.session_state["lang"] = "English"

I18N = {
    "English": {
        "app_title": "HealSphere",
        "sidebar_title": "AI Patient Personal Coach Agent",
        "large_text": "Large Text Mode",
        "persona_switcher": "Patient Persona Switcher",
        "nav_prompt": "Where would you like to go?",
        "active_patient": "Active Patient Name",
        "reset_demo": "🔄 Reset Demo Data",
        "dashboard": "Dashboard (The Vitals Hub)",
        "mentor": "AI Care Mentor (The Chat)",
        "vault": "Medical Vault (Document Analysis)",
        "navigator": "Treatment Navigator (Planning)",
        "status_center": "Your Status Command Center",
        "live_pulse": "Live Health Pulse · Your vitals are updating in real time",
        "your_session": "Your Session",
        "update_log": "Update Your Health Log",
        "quick_tap": "Quick Tap: log in under 30 seconds",
        "save_log": "Update My Health Log",
        "today_glance": "Today at a Glance",
        "glance_sub": "Your key vitals in a single view.",
        "trends": "Your Vitals Trends (Last 30 Days)",
        "care_mentor": "Your Care Mentor",
        "fearless": "Fearless Question Portal",
        "fearless_btn": "Get a gentle answer",
        "vault_title": "Your Medical Vault",
        "upload_pdf": "Add a medical PDF report",
        "masked_preview": "View Masked Document Preview",
        "masked_area": "Masked Preview",
        "summarize_missed": "Summarize missed visits",
        "explain_results": "Explain my test results",
        "treat_nav": "Your Treatment Navigator",
        "plan_based": "Your Plan Based on Recent Trends",
        "draft_plan": "Draft my care plan",
        "doctor_prep": "Doctor Prep Generator",
        "doctor_q": "Create my doctor questions",
        "download_txt": "Download as TXT",
        "download_pdf": "Download as PDF",
    },
    "Hindi": {
        "app_title": "HealSphere",
        "sidebar_title": "AI Patient Personal Coach Agent",
        "large_text": "बड़ा टेक्स्ट मोड",
        "persona_switcher": "पेशेंट प्रोफ़ाइल स्विचर",
        "nav_prompt": "आप कहाँ जाना चाहेंगे?",
        "active_patient": "सक्रिय मरीज का नाम",
        "reset_demo": "🔄 डेमो डेटा रीसेट करें",
        "dashboard": "डैशबोर्ड (Vitals Hub)",
        "mentor": "AI केयर मेंटर (चैट)",
        "vault": "मेडिकल वॉल्ट (डॉक्यूमेंट विश्लेषण)",
        "navigator": "ट्रीटमेंट नेविगेटर (योजना)",
        "status_center": "आपका स्टेटस कमांड सेंटर",
        "live_pulse": "लाइव हेल्थ पल्स · आपके वाइटल्स अपडेट हो रहे हैं",
        "your_session": "आपका सत्र",
        "update_log": "अपना हेल्थ लॉग अपडेट करें",
        "quick_tap": "क्विक टैप: 30 सेकंड में लॉग करें",
        "save_log": "मेरा हेल्थ लॉग अपडेट करें",
        "today_glance": "आज एक नज़र में",
        "glance_sub": "मुख्य वाइटल्स एक ही जगह।",
        "trends": "आपके वाइटल ट्रेंड्स (पिछले 30 दिन)",
        "care_mentor": "आपका केयर मेंटर",
        "fearless": "निडर प्रश्न पोर्टल",
        "fearless_btn": "नरम जवाब पाएं",
        "vault_title": "आपका मेडिकल वॉल्ट",
        "upload_pdf": "मेडिकल PDF अपलोड करें",
        "masked_preview": "मास्क किया हुआ डॉक्यूमेंट देखें",
        "masked_area": "मास्क्ड प्रीव्यू",
        "summarize_missed": "मिस्ड विज़िट्स का सार",
        "explain_results": "टेस्ट परिणाम समझाएं",
        "treat_nav": "आपका ट्रीटमेंट नेविगेटर",
        "plan_based": "हाल के ट्रेंड्स पर आधारित योजना",
        "draft_plan": "मेरी केयर प्लान ड्राफ्ट करें",
        "doctor_prep": "डॉक्टर तैयारी जनरेटर",
        "doctor_q": "डॉक्टर से पूछने के सवाल बनाएं",
        "download_txt": "TXT डाउनलोड करें",
        "download_pdf": "PDF डाउनलोड करें",
    },
    "Kannada": {
        "app_title": "HealSphere",
        "sidebar_title": "AI Patient Personal Coach Agent",
        "large_text": "ದೊಡ್ಡ ಟೆಕ್ಸ್ಟ್ ಮೋಡ್",
        "persona_switcher": "ರೋಗಿ ಪ್ರೊಫೈಲ್ ಸ್ವಿಚರ್",
        "nav_prompt": "ನೀವು ಎಲ್ಲಿ ಹೋಗಲು ಬಯಸುತ್ತೀರಿ?",
        "active_patient": "ಸಕ್ರಿಯ ರೋಗಿಯ ಹೆಸರು",
        "reset_demo": "🔄 ಡೆಮೊ ಡೇಟಾ ರೀಸೆಟ್",
        "dashboard": "ಡ್ಯಾಶ್‌ಬೋರ್ಡ್ (Vitals Hub)",
        "mentor": "AI ಕೇರ್ ಮೆಂಟರ್ (ಚಾಟ್)",
        "vault": "ಮೆಡಿಕಲ್ ವಾಲ್ಟ್ (ಡಾಕ್ಯುಮೆಂಟ್ ವಿಶ್ಲೇಷಣೆ)",
        "navigator": "ಟ್ರೀಟ್ಮೆಂಟ್ ನ್ಯಾವಿಗೇಟರ್ (ಯೋಜನೆ)",
        "status_center": "ನಿಮ್ಮ ಸ್ಥಿತಿ ಕಮಾಂಡ್ ಸೆಂಟರ್",
        "live_pulse": "ಲೈವ್ ಹೆಲ್ತ್ ಪಲ್ಸ್ · ನಿಮ್ಮ ವೈಟಲ್ಸ್ ಅಪ್‌ಡೇಟ್ ಆಗುತ್ತಿವೆ",
        "your_session": "ನಿಮ್ಮ ಸೆಷನ್",
        "update_log": "ನಿಮ್ಮ ಹೆಲ್ತ್ ಲಾಗ್ ಅಪ್‌ಡೇಟ್ ಮಾಡಿ",
        "quick_tap": "ಕ್ವಿಕ್ ಟ್ಯಾಪ್: 30 ಸೆಕೆಂಡುಗಳಲ್ಲಿ ಲಾಗ್",
        "save_log": "ನನ್ನ ಹೆಲ್ತ್ ಲಾಗ್ ಅಪ್‌ಡೇಟ್ ಮಾಡಿ",
        "today_glance": "ಇಂದು ಒಂದೇ ನೋಟದಲ್ಲಿ",
        "glance_sub": "ಮುಖ್ಯ ವೈಟಲ್ಸ್ ಒಂದೇ ಸ್ಥಳದಲ್ಲಿ.",
        "trends": "ನಿಮ್ಮ ವೈಟಲ್ಸ್ ಟ್ರೆಂಡ್‌ಗಳು (ಕೊನೆಯ 30 ದಿನಗಳು)",
        "care_mentor": "ನಿಮ್ಮ ಕೇರ್ ಮೆಂಟರ್",
        "fearless": "ಭಯರಹಿತ ಪ್ರಶ್ನೆಗಳ ಪೋರ್ಟಲ್",
        "fearless_btn": "ಸೌಮ್ಯ ಉತ್ತರ ಪಡೆಯಿರಿ",
        "vault_title": "ನಿಮ್ಮ ಮೆಡಿಕಲ್ ವಾಲ್ಟ್",
        "upload_pdf": "ಮೆಡಿಕಲ್ PDF ಅಪ್‌ಲೋಡ್ ಮಾಡಿ",
        "masked_preview": "ಮಾಸ್ಕ್ ಮಾಡಿದ ಡಾಕ್ಯುಮೆಂಟ್ ನೋಡಿ",
        "masked_area": "ಮಾಸ್ಕ್ಡ್ ಪ್ರಿವ್ಯೂ",
        "summarize_missed": "ಮಿಸ್‌ಡ್ ವಿಸಿಟ್ಸ್ ಸಾರಾಂಶ",
        "explain_results": "ಟೆಸ್ಟ್ ಫಲಿತಾಂಶಗಳನ್ನು ವಿವರಿಸಿ",
        "treat_nav": "ನಿಮ್ಮ ಟ್ರೀಟ್ಮೆಂಟ್ ನ್ಯಾವಿಗೇಟರ್",
        "plan_based": "ಇತ್ತೀಚಿನ ಟ್ರೆಂಡ್‌ಗಳ ಆಧಾರದ ಮೇಲೆ ಯೋಜನೆ",
        "draft_plan": "ನನ್ನ ಕೇರ್ ಪ್ಲಾನ್ ಡ್ರಾಫ್ಟ್ ಮಾಡಿ",
        "doctor_prep": "ಡಾಕ್ಟರ್ ತಯಾರಿ ಜನರೇಟರ್",
        "doctor_q": "ಡಾಕ್ಟರ್‌ಗಾಗಿ ಪ್ರಶ್ನೆಗಳು ರಚಿಸಿ",
        "download_txt": "TXT ಡೌನ್‌ಲೋಡ್",
        "download_pdf": "PDF ಡೌನ್‌ಲೋಡ್",
    },
    "Telugu": {
        "app_title": "HealSphere",
        "sidebar_title": "AI Patient Personal Coach Agent",
        "large_text": "పెద్ద టెక్స్ట్ మోడ్",
        "persona_switcher": "రోగి ప్రొఫైల్ స్విచర్",
        "nav_prompt": "మీరు ఎక్కడికి వెళ్లాలనుకుంటున్నారు?",
        "active_patient": "సక్రియ రోగి పేరు",
        "reset_demo": "🔄 డెమో డేటా రీసెట్",
        "dashboard": "డాష్‌బోర్డ్ (Vitals Hub)",
        "mentor": "AI కేర్ మెంటర్ (చాట్)",
        "vault": "మెడికల్ వాల్ట్ (డాక్యుమెంట్ విశ్లేషణ)",
        "navigator": "ట్రీట్‌మెంట్ నావిగేటర్ (ప్లానింగ్)",
        "status_center": "మీ స్థితి కమాండ్ సెంటర్",
        "live_pulse": "లైవ్ హెల్త్ పల్స్ · మీ వైటల్స్ అప్‌డేట్ అవుతున్నాయి",
        "your_session": "మీ సెషన్",
        "update_log": "మీ హెల్త్ లాగ్‌ను అప్‌డేట్ చేయండి",
        "quick_tap": "త్వరిత ట్యాప్: 30 సెకన్లలో లాగ్",
        "save_log": "నా హెల్త్ లాగ్ అప్‌డేట్ చేయండి",
        "today_glance": "ఈ రోజు ఒక చూపులో",
        "glance_sub": "ముఖ్యమైన వైటల్స్ ఒక్క చోటు.",
        "trends": "మీ వైటల్స్ ట్రెండ్‌లు (గత 30 రోజులు)",
        "care_mentor": "మీ కేర్ మెంటర్",
        "fearless": "భయరహిత ప్రశ్నల పోర్టల్",
        "fearless_btn": "మృదువైన సమాధానం పొందండి",
        "vault_title": "మీ మెడికల్ వాల్ట్",
        "upload_pdf": "మెడికల్ PDF అప్లోడ్ చేయండి",
        "masked_preview": "మాస్క్ చేసిన డాక్యుమెంట్ చూడండి",
        "masked_area": "మాస్క్డ్ ప్రీవ్యూ",
        "summarize_missed": "మిస్ అయిన విజిట్ల సారాంశం",
        "explain_results": "టెస్ట్ ఫలితాలు వివరించండి",
        "treat_nav": "మీ ట్రీట్‌మెంట్ నావిగేటర్",
        "plan_based": "ఇటీవలి ట్రెండ్‌ల ఆధారంగా ప్లాన్",
        "draft_plan": "నా కేర్ ప్లాన్ డ్రాఫ్ట్ చేయండి",
        "doctor_prep": "డాక్టర్ ప్రిప్ జనరేటర్",
        "doctor_q": "డాక్టర్‌కు అడగాల్సిన ప్రశ్నలు సృష్టించండి",
        "download_txt": "TXT డౌన్‌లోడ్",
        "download_pdf": "PDF డౌన్‌లోడ్",
    },
}


def t(key: str) -> str:
    return I18N.get(st.session_state["lang"], I18N["English"]).get(key, key)


def _login_screen():
    st.markdown("<div class='cm-section'>", unsafe_allow_html=True)
    st.subheader("Welcome to HealSphere")
    st.caption("Create an account if you're new here, or login to continue.")

    login_tab, signup_tab = st.tabs(["Login", "Create Account"])

    with login_tab:
        username = st.text_input("Username", key="login_user")
        password = st.text_input("Password", type="password", key="login_pass")
        if st.button("Sign In", type="primary"):
            password_hash = hashlib.sha256(password.encode("utf-8")).hexdigest()
            if verify_user(username, password_hash):
                st.session_state["authenticated"] = True
                st.session_state["auth_user"] = username
                st.success("Login successful.")
                st.rerun()
            else:
                st.error("Invalid username or password.")

    with signup_tab:
        new_user = st.text_input("New username", key="signup_user")
        new_pass = st.text_input("New password", type="password", key="signup_pass")
        if st.button("Create Account"):
            if len(new_user) < 3 or len(new_pass) < 6:
                st.warning("Username must be 3+ chars and password 6+ chars.")
            else:
                password_hash = hashlib.sha256(new_pass.encode("utf-8")).hexdigest()
                created = create_user(new_user, password_hash)
                if created:
                    st.success("Account created. You can now login.")
                else:
                    st.error("Username already exists.")

    st.markdown("</div>", unsafe_allow_html=True)


if not st.session_state["authenticated"]:
    _login_screen()
    st.stop()

# Bind patient to logged-in user
if st.session_state.get("auth_user"):
    st.session_state["patient_name"] = st.session_state["auth_user"]
    st.session_state["patient_id"] = get_or_create_patient(st.session_state["patient_name"])

st.sidebar.title(t("sidebar_title"))
st.session_state["lang"] = st.sidebar.selectbox(
    "Language / ಭಾಷೆ / भाषा / భాష",
    ["English", "Kannada", "Telugu", "Hindi"],
    index=["English", "Kannada", "Telugu", "Hindi"].index(st.session_state["lang"]),
)

st.session_state["large_text"] = st.sidebar.toggle(t("large_text"), value=st.session_state["large_text"])
inject_css(st.session_state["large_text"])

if st.sidebar.button("Logout"):
    st.session_state["authenticated"] = False
    st.session_state["auth_user"] = ""
    st.rerun()

persona_map = {
    "Raj (Hypertension)": (
        "Raj",
        "Tailor advice for someone with a history of high blood pressure and low health literacy. "
        "Use very simple language, short sentences, and practical steps.",
    ),
    "Sarah (Diabetes)": (
        "Sarah",
        "Tailor advice for a tech-savvy patient focused on sugar trends. "
        "Be concise but data-aware, and include trend insights when possible.",
    ),
    "Guest": (
        "Guest",
        "Use neutral, balanced language suitable for a first-time patient.",
    ),
}

if not st.session_state.get("auth_user"):
    selected_persona = st.sidebar.selectbox(
        t("persona_switcher"),
        list(persona_map.keys()),
        index=list(persona_map.keys()).index(st.session_state["persona_key"]),
    )
    if not st.session_state["persona_prompt"]:
        st.session_state["persona_prompt"] = persona_map[st.session_state["persona_key"]][1]
        if not st.session_state["patient_name"]:
            st.session_state["patient_name"] = persona_map[st.session_state["persona_key"]][0]
            st.session_state["patient_id"] = get_or_create_patient(st.session_state["patient_name"])
    if selected_persona != st.session_state["persona_key"]:
        st.session_state["persona_key"] = selected_persona
        st.session_state["patient_name"] = persona_map[selected_persona][0]
        st.session_state["patient_id"] = get_or_create_patient(st.session_state["patient_name"])
        st.session_state["persona_prompt"] = persona_map[selected_persona][1]
        st.session_state["chat_history"] = []
        st.session_state["fearless_history"] = []
        st.session_state["uploaded_reports"] = []
        st.session_state["prefill_patient_id"] = None
else:
    st.sidebar.caption(f"Logged in as: {st.session_state['auth_user']}")
    st.session_state["persona_key"] = "Guest"
    st.session_state["persona_prompt"] = persona_map["Guest"][1]

page = st.sidebar.radio(
    t("nav_prompt"),
    [t("dashboard"), t("mentor"), t("vault"), t("navigator")],
)

patient_name = st.session_state["patient_name"]
if st.session_state.get("auth_user"):
    st.sidebar.text_input(t("active_patient"), value=st.session_state["patient_name"], disabled=True)
else:
    patient_name = st.sidebar.text_input(t("active_patient"), value=st.session_state["patient_name"])
    if patient_name and patient_name != st.session_state["patient_name"]:
        st.session_state["patient_name"] = patient_name
        st.session_state["patient_id"] = get_or_create_patient(patient_name)
        st.session_state["prefill_patient_id"] = None
        if not get_recent_trends(st.session_state["patient_id"], days=7):
            seed_patient_data(st.session_state["patient_id"], days=7)

if st.session_state["patient_id"]:
    recent_rows = get_recent_trends(st.session_state["patient_id"], days=60)
    recent_df = to_trends_df(recent_rows)
    if len(recent_df) >= 3:
        last3 = recent_df.tail(3)
        if (
            last3["systolic"].iloc[2] < last3["systolic"].iloc[1]
            and last3["systolic"].iloc[1] < last3["systolic"].iloc[0]
        ):
            st.sidebar.success(
                f"🌟 Great progress, {st.session_state['patient_name']}! "
                "Your consistency is paying off. Your BP is trending toward your target range."
            )

st.sidebar.markdown("---")
if st.sidebar.button(t("reset_demo")):
    seed_demo_data()
    if not st.session_state.get("auth_user"):
        st.session_state["persona_key"] = "Raj (Hypertension)"
        st.session_state["persona_prompt"] = persona_map["Raj (Hypertension)"][1]
        st.session_state["patient_name"] = persona_map["Raj (Hypertension)"][0]
        st.session_state["patient_id"] = get_or_create_patient(st.session_state["patient_name"])
    st.session_state["chat_history"] = []
    st.session_state["fearless_history"] = []
    st.session_state["uploaded_reports"] = []
    if st.session_state.get("auth_user"):
        st.sidebar.success("Demo data reset.")
    else:
        st.sidebar.success("Demo data reset. Raj is ready for the demo.")


if page.startswith("Dashboard") or page == t("dashboard"):
    st.markdown(f"<h2 class='cm-title'>{t('status_center')}</h2>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='cm-notification'>{t('live_pulse')}</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div class='cm-section'>", unsafe_allow_html=True)
    st.subheader(t("your_session"))
    if not st.session_state["patient_name"]:
        st.info("Enter a patient name in the sidebar to start a session.")
    else:
        st.success(f"Active patient: {st.session_state['patient_name']}")
        st.caption(f"Persona: {st.session_state['persona_key']}")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='cm-section'>", unsafe_allow_html=True)
    st.subheader(t("update_log"))
    st.markdown(
        f"<div class='cm-chip'>{t('quick_tap')}</div>",
        unsafe_allow_html=True,
    )
    if st.session_state["patient_id"] and st.session_state["prefill_patient_id"] != st.session_state["patient_id"]:
        latest_row = get_latest_log(st.session_state["patient_id"])
        if latest_row:
            _, sys_bp, dia_bp, sugar_val, weight_val = latest_row
            st.session_state["systolic_input"] = sys_bp or st.session_state["systolic_input"]
            st.session_state["diastolic_input"] = dia_bp or st.session_state["diastolic_input"]
            st.session_state["sugar_input"] = sugar_val or st.session_state["sugar_input"]
            st.session_state["weight_input"] = weight_val or st.session_state["weight_input"]
        st.session_state["prefill_patient_id"] = st.session_state["patient_id"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        systolic = st.number_input("Systolic BP", 40, 260, st.session_state["systolic_input"], key="systolic_input")
    with c2:
        diastolic = st.number_input("Diastolic BP", 30, 180, st.session_state["diastolic_input"], key="diastolic_input")
    with c3:
        sugar = st.number_input("Blood Sugar", 40, 500, st.session_state["sugar_input"], key="sugar_input")
    with c4:
        weight = st.number_input(
            "Weight (kg)",
            20.0,
            220.0,
            float(st.session_state["weight_input"]),
            key="weight_input",
        )

    notes = st.text_area("Notes (optional)", placeholder="e.g., skipped breakfast, took medication late")

    if st.button(t("save_log"), type="primary"):
        if not st.session_state["patient_name"]:
            st.warning("Please enter a patient name in the sidebar.")
        else:
            add_log(
                st.session_state["patient_id"],
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "systolic": systolic,
                    "diastolic": diastolic,
                    "sugar": sugar,
                    "weight": weight,
                    "notes": notes,
                },
            )
            st.success("Record saved to patient history.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.divider()
    st.markdown("<div class='cm-section'>", unsafe_allow_html=True)
    st.subheader(t("today_glance"))
    st.markdown(f"<div class='cm-muted'>{t('glance_sub')}</div>", unsafe_allow_html=True)
    ring_col, col_a, col_b, col_c = st.columns([1.1, 1, 1, 1])

    with ring_col:
        st.plotly_chart(
            ring_chart(systolic, 130, "Systolic", "#0EA5E9"),
            use_container_width=True,
        )
        st.plotly_chart(
            ring_chart(sugar, 150, "Sugar", "#22C55E"),
            use_container_width=True,
        )

    with col_a:
        st.markdown(
            f"""
            <div class="cm-metric-card">
                <div class="cm-metric-title">Blood Pressure</div>
                <div class="cm-metric-value">{systolic}/{diastolic}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if systolic > 140:
            risk_indicator("BP High", "high")
        elif systolic > 130:
            risk_indicator("BP Watch", "moderate")
        else:
            risk_indicator("BP In Range", "low")

    with col_b:
        st.markdown(
            f"""
            <div class="cm-metric-card">
                <div class="cm-metric-title">Blood Sugar</div>
                <div class="cm-metric-value">{sugar} mg/dL</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if sugar > 200:
            risk_indicator("Sugar High", "high")
        elif sugar > 150:
            risk_indicator("Sugar Watch", "moderate")
        else:
            risk_indicator("Sugar In Range", "low")

    with col_c:
        st.markdown(
            f"""
            <div class="cm-metric-card">
                <div class="cm-metric-title">Weight</div>
                <div class="cm-metric-value">{weight} kg</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if weight >= 95:
            risk_indicator("High Weight", "moderate")
        else:
            risk_indicator("In Range", "low")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='cm-section'>", unsafe_allow_html=True)
    st.subheader(t("trends"))
    if st.session_state["patient_id"]:
        rows = get_recent_trends(st.session_state["patient_id"], days=30)
        trend_df = to_trends_df(rows)
        plot_trend(trend_df, "systolic", 90, 130, "Systolic BP (Safe 90-130)")
        plot_trend(trend_df, "sugar", 70, 150, "Blood Sugar (Safe 70-150)")
        plot_trend(trend_df, "weight", 45, 85, "Weight Trend (Indicative Range)")
    st.markdown("</div>", unsafe_allow_html=True)


elif page.startswith("AI Care Mentor") or page == t("mentor"):
    st.markdown(f"<h2 class='cm-title'>{t('care_mentor')}</h2>", unsafe_allow_html=True)
    st.caption("Your conversation stays in this session and uses your recent trends for context.")

    if not st.session_state["patient_id"]:
        st.info("Set an active patient name in the sidebar to personalize the conversation.")

    latest = None
    if st.session_state["patient_id"]:
        latest_row = get_latest_log(st.session_state["patient_id"])
        if latest_row:
            ts, sys_bp, dia_bp, sugar, weight = latest_row
            latest = {"sugar": sugar, "systolic": sys_bp, "diastolic": dia_bp, "weight": weight}

    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])


    user_input = st.chat_input("Ask your Care Mentor anything...")
    if user_input:
        st.session_state["chat_history"].append({"role": "user", "content": user_input})
        with st.chat_message("assistant"):
            try:
                response = generate_response(
                    st.session_state["chat_history"],
                    latest_metrics=latest,
                    persona=st.session_state["persona_prompt"],
                )
                st.write(response)
                st.session_state["chat_history"].append({"role": "assistant", "content": response})
                st.session_state["last_ai_response"] = response
            except Exception as exc:
                st.error(f"AI service error: {exc}")

    st.divider()
    st.subheader(t("fearless"))
    fearless_input = st.text_input("Ask freely, no pressure at all")
    if st.button(t("fearless_btn")):
        if fearless_input:
            st.session_state["fearless_history"].append({"role": "user", "content": fearless_input})
            try:
                reply = generate_fearless_response(
                    st.session_state["fearless_history"],
                    persona=st.session_state["persona_prompt"],
                )
                st.session_state["fearless_history"].append({"role": "assistant", "content": reply})
                st.success(reply)
            except Exception as exc:
                st.error(f"AI service error: {exc}")

    st.subheader("Voice Output")
    if st.button("Speak Last Response"):
        if st.session_state["last_ai_response"]:
            try:
                audio_bytes = text_to_speech(st.session_state["last_ai_response"])
                st.audio(audio_bytes, format="audio/mp3")
            except Exception as exc:
                st.error(f"TTS error: {exc}")
        else:
            st.info("No response to speak yet.")


elif page.startswith("Medical Vault") or page == t("vault"):
    st.markdown(f"<h2 class='cm-title'>{t('vault_title')}</h2>", unsafe_allow_html=True)
    uploaded = st.file_uploader(t("upload_pdf"), type=["pdf"])
    if not uploaded and not st.session_state["uploaded_reports"]:
        st.info("Example: Upload a lab report or discharge summary to see a patient-friendly explanation.")
    if uploaded:
        st.session_state["uploaded_reports"].append(uploaded.name)
        st.markdown(f"**Uploaded Document:** `{uploaded.name}`")
        pdf_bytes = io.BytesIO(uploaded.read())
        try:
            text = extract_pdf_text(pdf_bytes)
            st.success("Document text extracted. What would you like to understand?")
        except Exception as exc:
            st.error(f"Could not read PDF: {exc}")
            text = ""

        if text:
            masked = mask_phi(text, patient_name=st.session_state.get("patient_name"))
            with st.expander(t("masked_preview")):
                st.text_area(t("masked_area"), value=masked[:4000], height=260)
            col1, col2 = st.columns(2)
            with col1:
                if st.button(t("summarize_missed")):
                    try:
                        summary = summarize_missed_visits(text, persona=st.session_state["persona_prompt"])
                        st.write(summary)
                    except Exception as exc:
                        st.error(f"AI service error: {exc}")
            with col2:
                if st.button(t("explain_results")):
                    try:
                        summary = reexplain_test_results(text, persona=st.session_state["persona_prompt"])
                        st.write(summary)
                    except Exception as exc:
                        st.error(f"AI service error: {exc}")

    if st.session_state["uploaded_reports"]:
        st.caption("Uploaded reports this session:")
        st.write(", ".join(st.session_state["uploaded_reports"]))


elif page.startswith("Treatment Navigator") or page == t("navigator"):
    st.markdown(f"<h2 class='cm-title'>{t('treat_nav')}</h2>", unsafe_allow_html=True)
    st.subheader(t("plan_based"))

    if not st.session_state["patient_id"]:
        st.info("Set an active patient name in the sidebar.")
    else:
        rows = get_recent_trends(st.session_state["patient_id"], days=7)
        trend_df = to_trends_df(rows)
        if trend_df.empty:
            st.info("Not enough data from the last 7 days yet.")
            if st.button("Generate Starter Data"):
                seed_patient_data(st.session_state["patient_id"], days=7)
                st.rerun()
        else:
            st.dataframe(trend_df, use_container_width=True)
            trends_text = trend_df.to_csv(index=False)
            if st.button(t("draft_plan")):
                try:
                    plan = generate_response(
                        [{"role": "user", "content": "Draft a simple care plan based on these trends:\n" + trends_text}],
                        persona=st.session_state["persona_prompt"],
                    )
                    st.write(plan)
                except Exception as exc:
                    st.error(f"AI service error: {exc}")

            st.divider()
            st.subheader(t("doctor_prep"))
            if st.button(t("doctor_q")):
                try:
                    questions = doctor_prep_questions(trends_text)
                    st.text_area("Your questions to ask the doctor", value=questions, height=220)
                    pdf_bytes = build_simple_pdf(questions, title="Questions to Ask My Doctor")
                    st.download_button(
                        t("download_txt"),
                        data=questions.encode("utf-8"),
                        file_name="doctor_prep_questions.txt",
                        mime="text/plain",
                    )
                    st.download_button(
                        t("download_pdf"),
                        data=pdf_bytes,
                        file_name="doctor_prep_questions.pdf",
                        mime="application/pdf",
                    )
                except Exception as exc:
                    st.error(f"AI service error: {exc}")
