"""
app.py - Streamlit frontend for MailMind AI.

Run with:  streamlit run app.py
Each page sends its request to the LangGraph workflow (graph.py).
"""

import json
import os

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

load_dotenv()

# On Streamlit Community Cloud the key lives in "Secrets" instead of .env
if not os.getenv("GEMINI_API_KEY"):
    try:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass  # no secrets configured - the error is shown later in the sidebar

from graph import run_graph  # imported after the key is available

# ---------------------------------------------------------------------------
# Page setup and styling
# ---------------------------------------------------------------------------
st.set_page_config(page_title="MailMind AI", page_icon="✉️", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Newsreader:wght@500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
    html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
    .block-container { padding-top: 2rem; max-width: 1000px; }
    .mm-title { font-family: 'Newsreader', serif; font-size: 2.6rem; font-weight: 600;
                color: #14213D; margin: 0; line-height: 1.1; }
    .mm-sub   { color: #5B6475; font-size: 1.05rem; margin: .3rem 0 1.5rem 0; }
    [data-testid="stSidebar"] { background: #14213D; }
    [data-testid="stSidebar"] * { color: #E8ECF4; }
    .mm-badge { display: inline-block; padding: .25rem .8rem; border-radius: 6px;
                font-weight: 600; color: #fff; }
    .mm-high { background: #C0392B; } .mm-medium { background: #B7791F; }
    .mm-low { background: #2F855A; }
    .mm-label { color: #5B6475; font-size: .85rem; margin-bottom: .2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def copy_button(text: str) -> None:
    """A button that copies `text` to the clipboard (runs in the browser)."""
    payload = json.dumps(text).replace("</", "<\\/")  # safe to embed in <script>
    components.html(
        f"""
        <button id="copy" style="padding:8px 16px;border:1px solid #14213D;border-radius:6px;
                background:#14213D;color:#fff;font-size:14px;cursor:pointer;">Copy email</button>
        <script>
          const text = {payload};
          const btn = document.getElementById('copy');
          btn.onclick = async () => {{
            try {{ await navigator.clipboard.writeText(text); }}
            catch (e) {{
              const t = document.createElement('textarea');
              t.value = text; document.body.appendChild(t); t.select();
              document.execCommand('copy'); t.remove();
            }}
            btn.innerText = 'Copied';
          }};
        </script>
        """,
        height=50,
    )


def show_bullets(title: str, items: list) -> None:
    """Show a heading and a bullet list (or a note if the list is empty)."""
    st.markdown(f"**{title}**")
    if items:
        for item in items:
            st.markdown(f"- {item}")
    else:
        st.caption("None found in this email.")


def call_workflow(task: str, text: str, tone: str = "Professional"):
    """Run the LangGraph workflow with a spinner. Returns the final state."""
    with st.spinner("Working on it..."):
        return run_graph(task, text, tone)


# ---------------------------------------------------------------------------
# Header and sidebar
# ---------------------------------------------------------------------------
st.markdown('<p class="mm-title">MailMind AI</p>', unsafe_allow_html=True)
st.markdown('<p class="mm-sub">Your Intelligent Email Assistant</p>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## MailMind AI")
    page = st.radio(
        "Navigate",
        ["Draft Email", "Summarize Email", "Classify Email"],
        label_visibility="collapsed",
    )
    st.divider()
    if os.getenv("GEMINI_API_KEY"):
        st.caption("Gemini API key found")
    else:
        st.error("GEMINI_API_KEY not found. Add it to your .env file.")

# Session state keeps results on screen when the page re-runs
for key in ("draft_state", "summary_state", "classify_state"):
    st.session_state.setdefault(key, None)

# ---------------------------------------------------------------------------
# Page 1: Draft Email
# ---------------------------------------------------------------------------
if page == "Draft Email":
    st.subheader("Draft an email")
    tone = st.selectbox("Tone", ["Professional", "Formal", "Friendly", "Casual"])
    instruction = st.text_area(
        "What should the email say?",
        height=150,
        placeholder="Write a leave request email to my college faculty because I am suffering from fever.",
    )
    if st.button("Generate email", type="primary"):
        st.session_state.draft_state = call_workflow("draft", instruction, tone)

    state = st.session_state.draft_state
    if state:
        if state.get("error"):
            st.error(state["error"])
        else:
            result = state["result"]
            st.markdown('<p class="mm-label">Subject</p>', unsafe_allow_html=True)
            st.markdown(f"**{result['subject']}**")
            st.markdown('<p class="mm-label">Body</p>', unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown(result["body"].replace("\n", "  \n"))
            copy_button(f"Subject: {result['subject']}\n\n{result['body']}")

# ---------------------------------------------------------------------------
# Page 2: Summarize Email
# ---------------------------------------------------------------------------
elif page == "Summarize Email":
    st.subheader("Summarize an email")
    email_text = st.text_area(
        "Paste the email here",
        height=220,
        placeholder="Dear Students, your final project submission is scheduled for December 25...",
    )
    if st.button("Summarize", type="primary"):
        st.session_state.summary_state = call_workflow("summarize", email_text)

    state = st.session_state.summary_state
    if state:
        if state.get("error"):
            st.error(state["error"])
        else:
            result = state["result"]
            with st.container(border=True):
                st.markdown("**Summary**")
                st.write(result["summary"])
            col1, col2 = st.columns(2)
            with col1:
                show_bullets("Important points", result["key_points"])
                show_bullets("Deadlines and dates", result["deadlines"])
            with col2:
                show_bullets("Action items", result["action_items"])

# ---------------------------------------------------------------------------
# Page 3: Classify Email
# ---------------------------------------------------------------------------
else:
    st.subheader("Classify an email")
    email_text = st.text_area(
        "Paste the email here",
        height=220,
        placeholder="Your internship interview is scheduled for tomorrow at 10 AM. Please confirm your availability.",
    )
    if st.button("Classify", type="primary"):
        st.session_state.classify_state = call_workflow("classify", email_text)

    state = st.session_state.classify_state
    if state:
        if state.get("error"):
            st.error(state["error"])
        else:
            result = state["result"]
            col1, col2 = st.columns(2)
            with col1:
                st.markdown('<p class="mm-label">Category</p>', unsafe_allow_html=True)
                st.markdown(f"### {result['category']} / {result['sub_category']}")
            with col2:
                st.markdown('<p class="mm-label">Urgency</p>', unsafe_allow_html=True)
                level = result["priority"]
                st.markdown(
                    f'<span class="mm-badge mm-{level.lower()}">{level}</span>',
                    unsafe_allow_html=True,
                )
            with st.container(border=True):
                st.markdown("**Why this classification**")
                st.write(result["explanation"])
