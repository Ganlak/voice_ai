"""
LiveKit Voice Pipeline Agent - Sarah
=====================================
Replaces server.py completely.
Industry-standard LiveKit framework.
Zero custom WebSocket code.

Stack: Deepgram STT + Azure OpenAI LLM + ElevenLabs TTS
RAG:   FAISS vector database via agent.py v9.1
VAD:   Silero (ML-based voice activity detection)
Turn:  Multilingual turn detector

Author: ThubIQ Healthcare
Version: 1.1.0
"""

import os
import logging
from dotenv import load_dotenv

load_dotenv()

from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobRequest,
    RunContext,
    WorkerOptions,
    function_tool,
    cli,
)
from livekit.agents.voice import room_io
from livekit.plugins import deepgram, elevenlabs, openai, silero, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from livekit import rtc

# Import RAG functions from existing agent.py
from src.agent.agent import (
    get_system_prompt,
    get_greeting,
    get_retriever,
    clean_response,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# RAG TOOL - LLM calls this to search knowledge base
# =============================================================================

@function_tool
async def search_clinic_info(
    context: RunContext,
    query: str,
) -> str:
    """Search the clinic knowledge base for information about the clinic,
    appointments, hours, location, services, scheduling, cancellation,
    walk-ins, and any other clinic-related topics. Use this tool whenever
    the caller asks a question about the clinic."""
    try:
        retriever = get_retriever()
        docs = retriever.invoke(query)
        results = "\n\n".join([doc.page_content for doc in docs])
        logger.info(f"[RAG] Retrieved {len(docs)} docs for: {query[:50]}")
        return results if results else "No information found in the knowledge base."
    except Exception as e:
        logger.error(f"[RAG] Error: {e}")
        return "Unable to search the knowledge base right now."


# =============================================================================
# SARAH - Voice AI Agent
# =============================================================================

class Sarah(Agent):
    """
    Autonomous voice agent.
    Instructions come from KB via get_system_prompt().
    RAG via function tool - LLM decides when to search.
    """

    def __init__(self) -> None:
        super().__init__(
            instructions=get_system_prompt(),
            tools=[search_clinic_info],
        )


# =============================================================================
# REQUEST HANDLER - Auto-accept incoming calls
# =============================================================================

async def request_fnc(request: JobRequest) -> None:
    """
    Automatically accept all incoming job requests (SIP calls).
    """
    logger.info(f"Incoming call request: {request.room.name}")
    await request.accept()


# =============================================================================
# ENTRYPOINT - Called when a call is accepted
# =============================================================================

async def entrypoint(ctx: JobContext):
    """
    Called when a new call/session starts.
    Sets up the full voice pipeline.
    """
    logger.info(f"Call connected: {ctx.room.name}")

    # Wait for participant to connect
    await ctx.connect()

    # Build the voice pipeline session
    session = AgentSession(
        # Speech-to-Text: Deepgram Nova-2
        stt=deepgram.STT(
            model="nova-2",
            language="en-US",
            interim_results=True,
            punctuate=True,
            filler_words=True,
            endpointing_ms=25,
        ),

        # LLM: Azure OpenAI GPT-4o-mini
        llm=openai.LLM.with_azure(
            model=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
            temperature=0.3,
        ),

        # Text-to-Speech: ElevenLabs Jessica voice
        tts=elevenlabs.TTS(
            voice_id=os.getenv("ELEVENLABS_VOICE_ID", "bb2q8Tox15YHJ7ceE9tu"),
            model="eleven_turbo_v2_5",
        ),

        # Voice Activity Detection: Silero (ML-based)
        vad=silero.VAD.load(),

        # Turn Detection: Knows when caller stops talking
        turn_detection=MultilingualModel(),
    )

    # Generate autonomous greeting from KB
    greeting = get_greeting()
    logger.info(f"Autonomous greeting: {greeting}")

    # Start the session
    await session.start(
        room=ctx.room,
        agent=Sarah(),
    )

    # Speak the greeting
    await session.generate_reply(
        instructions=f"Say exactly this greeting to the caller: {greeting}"
    )


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            request_fnc=request_fnc,
        )
    )