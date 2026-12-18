
import os
import streamlit as st
from groq import Groq


def get_openai_client():
    """Create a Groq client using secure credentials."""

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        try:
            api_key = st.secrets["GROQ_API_KEY"]
        except Exception:
            api_key = None

    if not api_key:
        raise ValueError(
            "Groq API key not found. "
            "Please configure GROQ_API_KEY in Streamlit Secrets."
        )

    return Groq(api_key=api_key)


def generate_chat_response(messages):
    """Generate an AI response using Groq."""

    client = get_openai_client()

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are VeriFact AI, a helpful and knowledgeable "
                    "AI assistant. Answer questions clearly and accurately. "
                    "Explain difficult concepts in simple language. "
                    "If uncertain, say so honestly."
                )
            },
            *messages
        ],
        max_completion_tokens=800
    )

    return response.choices[0].message.content
