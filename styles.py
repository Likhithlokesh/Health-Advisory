import streamlit as st


CLINICAL_BLUE = "#0B5ED7"


def inject_css(large_text: bool = False):
    font_size = "20px" if large_text else "16px"
    scale = "1.12" if large_text else "1.0"
    st.markdown(
        f"""
        <style>
        :root {{
            --clinical-blue: {CLINICAL_BLUE};
            --clinical-blue-dark: #0A4EC1;
            --bg-top: #0E1A2B;
            --bg-bottom: #0B1422;
            --card: #F8FAFF;
            --ink: #0B1B3A;
            --muted: #5B6B88;
            --shadow: 0 12px 30px rgba(5, 10, 20, 0.25);
            --radius: 18px;
        }}

        .stApp {{
            background:
                radial-gradient(900px 500px at 85% 0%, #1A2B4B 0%, transparent 60%),
                radial-gradient(900px 500px at 5% 85%, #152542 0%, transparent 60%),
                linear-gradient(180deg, var(--bg-top) 0%, var(--bg-bottom) 100%);
            color: #EAF3FF;
            font-size: {font_size};
        }}

        .stApp {{
            transform: scale({scale});
            transform-origin: top left;
        }}

        header {{
            visibility: visible;
        }}
        footer {{
            visibility: hidden;
        }}

        /* Sidebar: Dark, high-contrast (matched to main background) */
        [data-testid="stSidebar"],
        section[data-testid="stSidebar"],
        div[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0E1A2B 0%, #0B1422 100%) !important;
            border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
            color: #EAF3FF !important;
        }}
        [data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
            background: transparent !important;
            color: #EAF3FF !important;
        }}
        [data-testid="stSidebar"] * {{
            color: #EAF3FF !important;
        }}
        [data-testid="stSidebar"] .stButton button {{
            background: linear-gradient(135deg, #38BDF8 0%, #22D3EE 100%) !important;
            color: #0B1B3A !important;
            font-weight: 800 !important;
            border-radius: 999px !important;
            border: none !important;
            box-shadow: 0 12px 24px rgba(0,0,0,0.25) !important;
        }}

        /* Main cards */
        .cm-section {{
            background: var(--card);
            border-radius: var(--radius);
            padding: 18px 20px;
            border: 1px solid #E3EDFF;
            box-shadow: var(--shadow);
        }}
        .cm-title {{
            color: var(--clinical-blue-dark);
            font-weight: 800;
        }}
        .cm-muted {{
            color: var(--muted);
            font-size: 13px;
        }}

        .cm-pill {{
            display: inline-block;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 13px;
            font-weight: 700;
            color: white;
        }}

        .cm-notification {{
            background: linear-gradient(135deg, #1D4ED8 0%, #38BDF8 100%);
            color: #F8FAFF;
            border-radius: 16px;
            padding: 12px 16px;
            font-weight: 800;
            box-shadow: 0 12px 24px rgba(0, 0, 0, 0.25);
        }}

        .cm-chip {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 6px 10px;
            border-radius: 999px;
            background: #111C3A;
            color: #EAF3FF;
            font-size: 12px;
            font-weight: 700;
        }}

        .cm-metric-card {{
            background: #FFFFFF;
            border-radius: 16px;
            padding: 16px 18px;
            border: 1px solid #E3EDFF;
            box-shadow: 0 8px 18px rgba(15, 30, 70, 0.08);
        }}
        .cm-metric-title {{
            color: #5B6B88;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0.3px;
            text-transform: uppercase;
        }}
        .cm-metric-value {{
            color: #0B1B3A;
            font-size: 24px;
            font-weight: 800;
        }}

        .stTextInput input, .stNumberInput input, .stTextArea textarea {{
            color: var(--ink) !important;
            background: #FFFFFF;
            border-radius: 10px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
