"""
Speech-to-Text Service
Deepgram STT integration.
"""

import os
import logging
from dotenv import load_dotenv
from deepgram import DeepgramClient, PrerecordedOptions

load_dotenv()

logger = logging.getLogger(__name__)

DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")


class STTService:
    def __init__(self):
        self.client = DeepgramClient(DEEPGRAM_API_KEY)
        self.api_key = DEEPGRAM_API_KEY
        logger.info("Deepgram STT Service initialized")
    
    def get_client(self):
        """Return Deepgram client for Pipecat integration."""
        return self.client
    
    def get_api_key(self):
        """Return API key for Pipecat."""
        return self.api_key
    
    def transcribe(self, audio_data: bytes) -> str:
        """
        Transcribe audio data to text using Deepgram.
        
        Args:
            audio_data: Raw PCM audio bytes (16-bit, 8kHz, mono)
        
        Returns:
            Transcribed text string
        """
        try:
            # Configure transcription options
            options = PrerecordedOptions(
                model="nova-2",
                language="en-US",
                smart_format=True,
                punctuate=True,
                encoding="linear16",
                sample_rate=8000,
                channels=1
            )
            
            # Create payload
            payload = {"buffer": audio_data}
            
            # Transcribe
            response = self.client.listen.prerecorded.v("1").transcribe_file(
                payload,
                options
            )
            
            # Extract text
            transcript = response.results.channels[0].alternatives[0].transcript
            
            if transcript:
                logger.info(f"Transcribed: {transcript}")
                return transcript.strip()
            else:
                logger.info("No speech detected")
                return ""
                
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            return ""


stt_service = STTService()