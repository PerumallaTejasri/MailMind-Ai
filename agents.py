"""
agents.py - The "brains" of MailMind AI.

This file contains:
  1. The Gemini model setup (reads the API key from .env)
  2. Pydantic schemas that force Gemini to return STRUCTURED data
  3. The three functions: draft_email(), summarize_email(), classify_email()
  4. decide_task(): used by the Supervisor to understand a free-form request

Every function makes a real call to Gemini - there are no fake responses.
"""

import os
from typing import List, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

# Load variables from the .env file into the environment
load_dotenv()

# You can change the model in .env with GEMINI_MODEL=... if this one is retired
DEFAULT_MODEL = "gemini-2.5-flash"


class MailMindError(Exception):
    """A friendly error we can show directly to the user."""


# ---------------------------------------------------------------------------
# 1. Model setup
# ---------------------------------------------------------------------------
def get_llm(temperature: float = 0.3) -> ChatGoogleGenerativeAI:
    """Create the Gemini chat model. The key is read from the environment."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        raise MailMindError(
            "GEMINI_API_KEY is missing. Add it to your .env file "
            "(GEMINI_API_KEY=your_real_key) and restart the app."
        )
    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
        google_api_key=api_key,
        temperature=temperature,
    )


# ---------------------------------------------------------------------------
# 2. Output schemas (what Gemini must return)
# ---------------------------------------------------------------------------
class DraftedEmail(BaseModel):
    subject: str = Field(description="A clear, concise email subject line")
    body: str = Field(
        description="Full email body including greeting, message and sign-off"
    )


class EmailSummary(BaseModel):
    summary: str = Field(description="A 1-2 sentence summary of the email")
    key_points: List[str] = Field(description="The most important points")
    deadlines: List[str] = Field(
        description="Deadlines and dates mentioned. Empty list if none."
    )
    action_items: List[str] = Field(
        description="Tasks the reader must do. Empty list if none."
    )


class EmailClassification(BaseModel):
    category: Literal[
        "Work", "Education", "Personal", "Important", "Promotions", "Spam"
    ] = Field(description="The best-fitting category")
    sub_category: str = Field(
        description="A short specific label, e.g. 'Internship', 'Exam', 'Newsletter'"
    )
    priority: Literal["High", "Medium", "Low"] = Field(
        description="How urgent the email is"
    )
    explanation: str = Field(description="One or two sentences explaining the choice")


class RouteDecision(BaseModel):
    task: Literal["draft", "summarize", "classify"] = Field(
        description="Which operation the user is asking for"
    )
    reason: str = Field(description="Why this operation was chosen")


# ---------------------------------------------------------------------------
# 3. Shared helper that calls Gemini and returns a validated object
# ---------------------------------------------------------------------------
def _ask_gemini(schema, system_prompt: str, user_prompt: str, temperature: float):
    """Send a prompt to Gemini and get back an object matching `schema`."""
    llm = get_llm(temperature)
    structured_llm = llm.with_structured_output(schema)
    try:
        result = structured_llm.invoke([("system", system_prompt), ("human", user_prompt)])
    except MailMindError:
        raise
    except Exception as exc:  # network issue, quota, invalid key, etc.
        raise MailMindError(f"The Gemini API request failed: {exc}") from exc

    if result is None:
        raise MailMindError("Gemini returned an empty response. Please try again.")
    return result


def _require_text(text: str, what: str) -> str:
    """Make sure the user actually typed something."""
    text = (text or "").strip()
    if not text:
        raise MailMindError(f"Please enter {what} first.")
    return text


# ---------------------------------------------------------------------------
# 4. The three core functions
# ---------------------------------------------------------------------------
def draft_email(instruction: str, tone: str = "Professional") -> dict:
    """Function 1: write a complete email (subject + body) from an instruction."""
    instruction = _require_text(instruction, "instructions for the email")

    system = (
        "You are an expert email writer. Write a complete, ready-to-send email "
        f"in a {tone} tone. Include a greeting, a clear body and a polite closing. "
        "End with a sign-off followed by the placeholder [Your Name]. "
        "Use other placeholders such as [Recipient Name] only when a detail is unknown. "
        "Keep it concise and natural."
    )
    result = _ask_gemini(DraftedEmail, system, instruction, temperature=0.7)
    return result.model_dump()


def summarize_email(email_text: str) -> dict:
    """Function 2: summary, key points, deadlines and action items."""
    email_text = _require_text(email_text, "the email content")

    system = (
        "You are an assistant that summarizes emails. Be accurate and concise. "
        "Only use information that is in the email. Do not invent dates or tasks. "
        "If there are no deadlines or action items, return empty lists."
    )
    result = _ask_gemini(EmailSummary, system, email_text, temperature=0.2)
    return result.model_dump()


def classify_email(email_text: str) -> dict:
    """Function 3: category, priority (urgency) and a short explanation."""
    email_text = _require_text(email_text, "the email content")

    system = (
        "You are an email triage assistant. Classify the email into exactly one "
        "category: Work, Education, Personal, Important, Promotions or Spam. "
        "Set the priority to High (time-sensitive or needs a quick reply), "
        "Medium (needs attention soon) or Low (no action needed). "
        "Explain your choice briefly."
    )
    result = _ask_gemini(EmailClassification, system, email_text, temperature=0.0)
    return result.model_dump()


# ---------------------------------------------------------------------------
# 5. Used by the Supervisor when the request type is not given explicitly
# ---------------------------------------------------------------------------
def decide_task(user_input: str) -> str:
    """Ask Gemini which operation the user wants: draft, summarize or classify."""
    system = (
        "You route requests for an email assistant. Choose one task:\n"
        "- draft: the user wants a NEW email written (e.g. 'write an email to...').\n"
        "- summarize: the user pasted an email and wants a summary.\n"
        "- classify: the user pasted an email and wants it categorized or prioritized.\n"
        "If the user pasted an email with no clear instruction, choose summarize."
    )
    decision = _ask_gemini(RouteDecision, system, user_input, temperature=0.0)
    return decision.task
