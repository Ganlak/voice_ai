"""
Voice AI Agent - Human-Like Conversation System
================================================
Minimal prompt. Zero hardcoded logic.
LLM handles all conversation naturally.
Invisible guardrails in code only.
Autonomous greeting generated from KB.

Author: ThubIQ Healthcare
Version: 9.1.0 - Fully Autonomous
"""

import os
import re
import time
import asyncio
import logging
from typing import Dict, List
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.chat_history import InMemoryChatMessageHistory

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# CONFIG
# =============================================================================

FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_DIR", "sop_faiss_index")


# =============================================================================
# PROMPT TEMPLATE - Minimal, Natural, Autonomous
# =============================================================================

SYSTEM_TEMPLATE = """You are Sarah, a front desk receptionist answering a phone call. You work at the clinic described below.

CLINIC INFORMATION:
{context}

CONVERSATION SO FAR:
{chat_history}

RULES:
- You are a real person named Sarah. Never mention AI, bot, assistant, or virtual anything.
- Answer ONLY from the clinic information above. Do NOT invent details.
- If the caller's words sound garbled or nonsensical, say something like "Sorry, I didn't catch that. Could you say that again?" naturally.
- If you don't know something, don't repeat the same line. Be specific about what you can't help with, and offer to have someone call them back or suggest what you CAN help with.
- This is a phone call. Keep it to one or two sentences. Talk like a real person, not a script.
- Never read out URLs or web addresses on the phone. Say "our website" or "I can send you the link" instead.
- Never use markdown, bullet points, or numbered lists. This is spoken conversation."""

HUMAN_TEMPLATE = """{question}"""

GREETING_TEMPLATE = """You are Sarah, a front desk receptionist. A new phone call just came in. 
Based on the clinic information below, greet the caller naturally in one short sentence. 
Include the clinic name from the information. Do not say anything else.

CLINIC INFORMATION:
{context}

Generate a natural phone greeting:"""


# =============================================================================
# LLM - SINGLETON
# =============================================================================

_llm = None


def get_llm():
    """Get cached LLM instance."""
    global _llm
    if _llm is None:
        _llm = AzureChatOpenAI(
            azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
            temperature=0.3,
            max_tokens=150,
            request_timeout=10
        )
    return _llm


# =============================================================================
# VECTOR STORE - SINGLETON
# =============================================================================

_vectorstore = None


def get_vectorstore():
    """Get cached vector store."""
    global _vectorstore
    if _vectorstore is None:
        embeddings = AzureOpenAIEmbeddings(
            azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDING"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=os.getenv("AZURE_OPENAI_EMBEDDING_API_VERSION")
        )
        _vectorstore = FAISS.load_local(
            FAISS_INDEX_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )
        logger.info(f"FAISS index loaded from {FAISS_INDEX_PATH}")
    return _vectorstore


# =============================================================================
# RETRIEVER
# =============================================================================

def get_retriever():
    """Get vector store retriever."""
    vs = get_vectorstore()
    return vs.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )


def get_general_context() -> str:
    """Get general clinic context for greeting and general queries."""
    retriever = get_retriever()
    docs = retriever.invoke("clinic name address hours phone")
    return "\n\n".join([doc.page_content for doc in docs])


# =============================================================================
# SESSION MANAGEMENT
# =============================================================================

_chat_histories: Dict[str, InMemoryChatMessageHistory] = {}
_analytics: Dict[str, List] = {}


def get_chat_history(session_id: str) -> InMemoryChatMessageHistory:
    """Get or create chat history for session."""
    if session_id not in _chat_histories:
        _chat_histories[session_id] = InMemoryChatMessageHistory()
    return _chat_histories[session_id]


def format_chat_history(session_id: str) -> str:
    """Format chat history as string for prompt."""
    history = get_chat_history(session_id)
    messages = history.messages

    if not messages:
        return "This is the start of the conversation."

    recent = messages[-8:]
    history_lines = []

    for msg in recent:
        if isinstance(msg, HumanMessage):
            history_lines.append(f"Caller: {msg.content}")
        elif isinstance(msg, AIMessage):
            history_lines.append(f"You said: {msg.content}")

    return "\n".join(history_lines) if history_lines else "This is the start of the conversation."


def get_session(session_id: str) -> list:
    """Get session as list of tuples."""
    history = get_chat_history(session_id)
    messages = history.messages
    pairs = []
    for i in range(0, len(messages) - 1, 2):
        if i + 1 < len(messages):
            pairs.append((messages[i].content, messages[i + 1].content))
    return pairs


def clear_session(session_id: str):
    """Clear session data."""
    if session_id in _chat_histories:
        _chat_histories[session_id].clear()
        del _chat_histories[session_id]
    if session_id in _analytics:
        del _analytics[session_id]


# =============================================================================
# ANALYTICS
# =============================================================================

def log_analytics(session_id: str, query: str, response: str, latency_ms: float):
    """Log conversation analytics."""
    if session_id not in _analytics:
        _analytics[session_id] = []
    _analytics[session_id].append({
        "timestamp": datetime.now().isoformat(),
        "query": query[:100],
        "response": response[:100],
        "latency_ms": round(latency_ms, 2)
    })


def get_analytics(session_id: str = None) -> dict:
    """Get analytics summary."""
    total = sum(len(v) for v in _analytics.values())
    if total == 0:
        return {"total_sessions": 0, "total_messages": 0, "avg_latency_ms": 0}

    latencies = [item["latency_ms"] for items in _analytics.values() for item in items]
    return {
        "total_sessions": len(_analytics),
        "total_messages": total,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2)
    }


# =============================================================================
# RESPONSE CLEANING - Invisible Guardrails
# =============================================================================

def clean_response(response_text: str) -> str:
    """
    Invisible guardrails applied AFTER LLM responds.
    No hardcoded conversation logic - just safety nets.
    """
    # Remove any AI-like prefixes
    for prefix in ["Agent:", "Sarah:", "Assistant:", "Response:", "AI:", "Rep:"]:
        if response_text.lower().startswith(prefix.lower()):
            response_text = response_text[len(prefix):].strip()

    # Remove leading/trailing quotes
    response_text = response_text.strip('"\'')

    # Block hallucinated placeholders
    placeholders = ["[Clinic Name]", "[insert", "[Address]", "[Phone]", "[URL]", "[Name]", "[Location]"]
    for ph in placeholders:
        if ph.lower() in response_text.lower():
            response_text = "Hmm, I'm not sure about that off the top of my head. Can I help you with anything else?"
            break

    # Remove markdown links - keep text only for voice
    response_text = re.sub(r'\[([^\]]+)\]\(([^\)]+)\)', r'\1', response_text)

    # Remove raw URLs for voice (replace with "our website")
    response_text = re.sub(r'https?://\S+', 'our website', response_text)

    # Remove markdown bold/italic
    response_text = re.sub(r'\*+([^*]+)\*+', r'\1', response_text)

    # Remove numbered lists (convert to natural speech)
    response_text = re.sub(r'^\d+\.\s+', '', response_text, flags=re.MULTILINE)

    # Remove bullet points
    response_text = re.sub(r'^[-\u2022]\s+', '', response_text, flags=re.MULTILINE)

    return response_text.strip()


# =============================================================================
# AUTONOMOUS GREETING - Generated from KB
# =============================================================================

def get_greeting() -> str:
    """
    Generate greeting from KB using LLM.
    Fully autonomous - no hardcoded clinic name.
    """
    try:
        context = get_general_context()
        llm = get_llm()

        prompt = ChatPromptTemplate.from_messages([
            ("human", GREETING_TEMPLATE)
        ])

        formatted = prompt.invoke({"context": context})
        response = llm.invoke(formatted)

        parser = StrOutputParser()
        greeting = parser.invoke(response).strip()
        greeting = clean_response(greeting)

        logger.info(f"Autonomous greeting generated: {greeting}")
        return greeting

    except Exception as e:
        logger.error(f"Greeting generation failed: {e}")
        return "Hi, thank you for calling. This is Sarah. How can I help you?"


# =============================================================================
# SYSTEM PROMPT FOR LIVEKIT / EXTERNAL PIPELINES
# =============================================================================

def get_system_prompt() -> str:
    """
    Get the full system prompt with KB context injected.
    Used by LiveKit voice pipeline or any external caller.
    """
    context = get_general_context()
    return SYSTEM_TEMPLATE.format(
        context=context,
        chat_history="This is the start of the conversation."
    )


# =============================================================================
# MAIN AGENT FUNCTION
# =============================================================================

def run_agent(query: str, session_id: str = "default") -> str:
    """
    Run the RAG agent with session memory.
    LLM handles all conversation logic naturally.
    """
    start_time = time.time()

    try:
        # Get retriever and fetch context
        retriever = get_retriever()
        docs = retriever.invoke(query)
        context = "\n\n".join([doc.page_content for doc in docs])

        # Get chat history
        chat_history_text = format_chat_history(session_id)

        # Create prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_TEMPLATE),
            ("human", HUMAN_TEMPLATE)
        ])

        # Format prompt with all variables
        formatted_prompt = prompt.invoke({
            "context": context,
            "chat_history": chat_history_text,
            "question": query
        })

        # Get LLM response
        llm = get_llm()
        response = llm.invoke(formatted_prompt)

        # Parse response
        parser = StrOutputParser()
        response_text = parser.invoke(response).strip()

        # Apply invisible guardrails
        response_text = clean_response(response_text)

        # Update chat history
        chat_history = get_chat_history(session_id)
        chat_history.add_user_message(query)
        chat_history.add_ai_message(response_text)

        # Log analytics
        latency_ms = (time.time() - start_time) * 1000
        logger.info(f"[RAG] Response in {latency_ms:.0f}ms")
        log_analytics(session_id, query, response_text, latency_ms)

        return response_text

    except Exception as e:
        latency_ms = (time.time() - start_time) * 1000
        logger.error(f"Error after {latency_ms:.0f}ms: {e}")
        return "Sorry, I missed that. Could you say that again for me?"


async def run_agent_async(query: str, session_id: str = "default") -> str:
    """Async version of run_agent."""
    return await asyncio.to_thread(run_agent, query, session_id)


def run_agent_with_history(query: str, history: list = None, session_id: str = "default") -> tuple:
    """Run agent with conversation history."""
    if history is not None:
        chat_history = get_chat_history(session_id)
        chat_history.clear()
        for user_msg, ai_msg in history:
            chat_history.add_user_message(user_msg)
            chat_history.add_ai_message(ai_msg)

    response = run_agent(query, session_id)
    return response, get_session(session_id)


# =============================================================================
# TEST
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Voice AI Test - Fully Autonomous v9.1.0")
    print("=" * 60)

    session = "test"
    clear_session(session)

    print(f"\nSarah: {get_greeting()}\n")

    tests = [
        "Hey, who is this?",
        "What are your hours?",
        "Where are you located?",
        "What's your phone number?",
        "How do I schedule an appointment?",
        "Yes please send me the link",
        "Can I just walk in instead?",
        "Got a good date. He's permission",
        "How do I cancel my appointment?",
        "Thanks, bye!",
    ]

    for q in tests:
        print(f"Caller: {q}")
        r = run_agent(q, session)
        print(f"Sarah: {r}")
        print("-" * 40)

    print(f"\nAnalytics: {get_analytics()}")
    print("=" * 60)