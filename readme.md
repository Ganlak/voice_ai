# PSR Voice AI Assistant - Sarah

> AI-Powered Voice Agent for Piedmont Urgent Care | LiveKit + Deepgram + Azure OpenAI + ElevenLabs

A production-grade Voice AI Assistant that handles patient service calls using RAG-based retrieval, natural conversation, and human-like voice synthesis via the LiveKit Agents framework.

---

## Overview

The PSR Voice AI Assistant ("Sarah") is an intelligent voice agent designed to handle incoming patient calls for urgent care facilities. It provides consistent, empathetic, and accurate information while maintaining natural phone conversation quality.

### Key Capabilities

- Answer patient phone calls automatically via Twilio SIP
- Handle appointment scheduling inquiries
- Provide walk-in availability information
- Explain clinic hours, location, and contact details
- Natural, human-like conversation with sub-1 second response time
- Fully autonomous — swap clinic documents and Sarah adapts with zero code changes

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                    LiveKit Voice Pipeline                        │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  Caller ──► Twilio SIP Trunk ──► LiveKit Cloud ──► Agent        │
│                                                                  │
│  ┌─────────────┐    ┌─────────────┐    ┌──────────────────┐     │
│  │  Silero VAD │───►│  Deepgram   │───►│  Azure OpenAI    │     │
│  │  + Turn     │    │  Nova-2 STT │    │  GPT-4o-mini LLM │     │
│  │  Detector   │    │  (Streaming) │    │  + FAISS RAG     │     │
│  └─────────────┘    └─────────────┘    └───────┬──────────┘     │
│                                                 │                │
│                                                 ▼                │
│  ┌─────────────┐    ┌─────────────┐    ┌──────────────────┐     │
│  │   Twilio    │◄───│  LiveKit    │◄───│  ElevenLabs TTS  │     │
│  │   Caller    │    │  Cloud      │    │  (Streaming)     │     │
│  └─────────────┘    └─────────────┘    └──────────────────┘     │
│                                                                  │
│  Noise Cancellation: BVC (browser) / BVCTelephony (SIP calls)  │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

---

## Tech Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| Voice Pipeline | LiveKit Agents 1.3 | Real-time voice orchestration |
| LLM | Azure OpenAI GPT-4o-mini | Agent reasoning and response generation |
| Vector Database | FAISS | Clinic document retrieval (RAG) |
| Embeddings | Azure OpenAI text-embedding-ada-002 | Document and query embeddings |
| Speech-to-Text | Deepgram Nova-2 | Streaming voice transcription |
| Text-to-Speech | ElevenLabs (Jessica voice) | Human-like voice synthesis |
| VAD | Silero | ML-based voice activity detection |
| Turn Detection | LiveKit Multilingual Model | Knows when caller stops talking |
| Telephony | Twilio SIP Trunk | Phone call routing |
| Cloud | LiveKit Cloud | WebRTC infrastructure |

---

## Project Structure

```
voice-ai-poc/
├── livekit_agent.py              # LiveKit voice pipeline (MAIN ENTRY POINT)
├── .env                          # Environment variables (API keys)
├── requirements.txt              # Python dependencies
├── sip_trunk.json                # LiveKit SIP trunk config
├── sip_dispatch.json             # LiveKit SIP dispatch rule config
│
├── data/                         # Knowledge Base Documents
│   ├── CLINIC_BASICS.docx        # Clinic info (hours, address, phone)
│   └── Appointment Scheduling FAQ interactive.docx
│
├── sop_faiss_index/              # FAISS Vector Database Index
│   ├── index.faiss
│   └── index.pkl
│
├── scripts/
│   └── create_sop_index.py       # Rebuild FAISS index from documents
│
├── src/
│   └── agent/
│       └── agent.py              # RAG agent v9.1.0 (Sarah's brain)
│
└── README.md                     # This file
```

---

## Prerequisites

- Python 3.10+
- Conda (recommended)
- Windows 10/11 (tested) or Linux
- Accounts required:
  - Azure OpenAI (GPT-4o-mini + text-embedding-ada-002 deployed)
  - ElevenLabs (for TTS)
  - Deepgram (for STT)
  - Twilio (for phone number + SIP trunking)
  - LiveKit Cloud (free tier available)

---

## Step-by-Step Setup

### Step 1: Clone and Create Environment

```bash
git clone <repository-url>
cd voice-ai-poc

conda create -n voice-ai-poc python=3.10 -y
conda activate voice-ai-poc
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

Then install LiveKit packages:

```bash
pip install "livekit-agents[silero,turn-detector]~=1.3" livekit-plugins-deepgram livekit-plugins-elevenlabs livekit-plugins-openai livekit-plugins-noise-cancellation python-dotenv
```

### Step 3: Download LiveKit Model Files

```bash
python livekit_agent.py download-files
```

This downloads:
- Silero VAD model (~2MB)
- Multilingual turn detector model (~396MB)

Files are cached in `C:\Users\<USER>\.cache\huggingface\hub\`

### Step 4: Configure Environment Variables

Create `.env` file in project root:

```env
# =============================================
# Azure OpenAI
# =============================================
AZURE_OPENAI_API_KEY=your-azure-openai-key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT=gpt-4o-mini
AZURE_OPENAI_API_VERSION=2024-12-01-preview
AZURE_OPENAI_EMBEDDING=text-embedding-ada-002
AZURE_OPENAI_EMBEDDING_API_VERSION=2023-05-15

# =============================================
# Deepgram STT
# =============================================
DEEPGRAM_API_KEY=your-deepgram-key

# =============================================
# ElevenLabs TTS
# =============================================
ELEVEN_API_KEY=your-elevenlabs-key
ELEVENLABS_VOICE_ID=bb2q8Tox15YHJ7ceE9tu

# =============================================
# LiveKit Cloud
# =============================================
LIVEKIT_URL=wss://your-project.livekit.cloud
LIVEKIT_API_KEY=your-livekit-api-key
LIVEKIT_API_SECRET=your-livekit-api-secret

# =============================================
# Twilio (for SIP trunk)
# =============================================
TWILIO_ACCOUNT_SID=your-twilio-sid
TWILIO_AUTH_TOKEN=your-twilio-token
TWILIO_PHONE_NUMBER=+1234567890

# =============================================
# FAISS Index
# =============================================
FAISS_INDEX_DIR=sop_faiss_index
```

**Important:** The ElevenLabs key must be set as `ELEVEN_API_KEY` (not `ELEVENLABS_API_KEY`) — this is what the LiveKit plugin expects.

### Step 5: Build FAISS Vector Index

Place your clinic documents (`.docx` files) in the `data/` folder, then:

```bash
python scripts/create_sop_index.py
```

This creates/updates the `sop_faiss_index/` folder with your indexed knowledge base.

### Step 6: Set Up LiveKit Cloud Account

1. Go to https://cloud.livekit.io and create a free account
2. Create a new project (e.g., "Voice AI")
3. Note your credentials:
   - `LIVEKIT_URL` (e.g., `wss://voice-ai-xxxxx.livekit.cloud`)
   - `LIVEKIT_API_KEY`
   - `LIVEKIT_API_SECRET`

### Step 7: Install LiveKit CLI

1. Download `lk.exe` from https://github.com/livekit/livekit-cli/releases
2. Place it in a known location (e.g., `C:\Users\Admin\Documents\lk.exe`)
3. Authenticate:

```bash
lk.exe cloud auth
```

This opens a browser for device authentication. After login, config is saved to `C:\Users\<USER>\.livekit\cli-config.yaml`.

### Step 8: Create LiveKit SIP Trunk (Inbound)

Create `sip_trunk.json`:

```json
{
  "trunk": {
    "name": "Twilio Inbound",
    "numbers": ["+1XXXXXXXXXX"]
  }
}
```

Replace the phone number with your Twilio number. Then run:

```bash
lk.exe sip inbound create sip_trunk.json
```

Note the returned **SIPTrunkID** (e.g., `ST_xxxxxxxxxx`).

### Step 9: Create LiveKit Dispatch Rule

```bash
lk.exe sip dispatch create --name "Sarah Voice Agent" --trunks ST_xxxxxxxxxx --individual call-
```

Replace `ST_xxxxxxxxxx` with your actual Trunk ID from Step 8. Note the returned **Dispatch Rule ID**.

### Step 10: Configure Twilio SIP Trunk

1. Log in to **Twilio Console** → https://console.twilio.com
2. Go to **Elastic SIP Trunking** → **Trunks**
3. Create a new SIP Trunk (or edit existing):
   - Name: `LiveKit`
4. Go to the **Origination** tab:
   - Add Origination URI: `sip:<your-livekit-subdomain>.livekit.cloud`
   - Example: `sip:voice-ai-w51q1aso.livekit.cloud`
   - Priority: `10`, Weight: `10`
5. Go to the **Phone Numbers** tab:
   - Associate your Twilio phone number (e.g., `+14256752524`)

### Step 11: Test Locally (Console Mode)

Test Sarah through your mic/speaker without a phone call:

```bash
python livekit_agent.py console
```

You should see:
- FAISS index loaded
- Autonomous greeting generated from KB
- Deepgram STT WebSocket connected
- Microphone active with audio level bars

Speak into your microphone and Sarah responds through your speakers.

### Step 12: Run in Production (Dev Mode)

Connect to LiveKit Cloud and accept real phone calls:

```bash
python livekit_agent.py dev
```

Then call your Twilio phone number from any phone. Sarah answers.

---

## How It Works

### Agent v9.1.0 — Fully Autonomous

- **Zero hardcoded logic** — all conversation handled by LLM naturally
- **Autonomous greeting** — generated from knowledge base, not hardcoded
- **RAG retrieval** — FAISS vector search finds relevant clinic info for each query
- **Session memory** — remembers conversation context across turns
- **Invisible guardrails** — strips AI prefixes, blocks hallucinated placeholders, removes URLs for voice
- **Garbled speech handling** — LLM detects nonsensical transcriptions and asks caller to repeat

### Adding New Clinic Information

1. Create/edit `.docx` files in `data/` folder with new information
2. Rebuild the index:
   ```bash
   python scripts/create_sop_index.py
   ```
3. Restart the agent — Sarah automatically knows the new information. No code changes needed.

---

## Running Modes

| Command | Purpose |
|---------|---------|
| `python livekit_agent.py console` | Test locally with mic/speaker |
| `python livekit_agent.py dev` | Connect to LiveKit Cloud (accepts phone calls) |
| `python livekit_agent.py download-files` | Download/update ML model files |

---

## Useful LiveKit CLI Commands

```bash
# List inbound SIP trunks
lk.exe sip inbound list

# List dispatch rules
lk.exe sip dispatch list

# Delete a trunk
lk.exe sip inbound delete ST_xxxxxxxxxx

# Delete a dispatch rule
lk.exe sip dispatch delete SDR_xxxxxxxxxx
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `model_q8.onnx not found` | Run `python livekit_agent.py download-files` |
| `FAISS index not found` | Run `python scripts/create_sop_index.py` |
| No audio output in console mode | Change default audio device in Windows Sound Settings |
| `ELEVEN_API_KEY` error | Ensure `.env` uses `ELEVEN_API_KEY` (not `ELEVENLABS_API_KEY`) |
| Twilio calls not reaching agent | Verify Origination URI in Twilio SIP Trunk matches your LiveKit URL |
| PyTorch warning | Ignore — turn detector uses ONNX runtime, not PyTorch |

---

## Current Configuration

| Setting | Value |
|---------|-------|
| LiveKit Project | voice-ai-w51q1aso |
| SIP Trunk ID | ST_xEpFotb4KSxV |
| Dispatch Rule ID | SDR_N7p9cHYRiSrs |
| Twilio Number | +14256752524 |
| STT Model | Deepgram Nova-2 |
| LLM | Azure OpenAI GPT-4o-mini |
| TTS Voice | ElevenLabs Jessica (bb2q8Tox15YHJ7ceE9tu) |
| TTS Model | eleven_turbo_v2_5 |
| FAISS Index | sop_faiss_index/ |

---

## Performance

| Metric | Value |
|--------|-------|
| VAD | Silero ML-based (real-time) |
| Turn Detection | Transformer-based multilingual model |
| STT Latency | ~400ms (streaming) |
| LLM Response | ~500ms |
| TTS Latency | Streaming (starts immediately) |
| End-to-End | Sub-1 second perceived response |
| KB Chunks Indexed | 49 |

---

## Security Notes

- Keep `.env` file secure — never commit to version control
- Add `.env` to `.gitignore`
- LiveKit CLI config at `C:\Users\<USER>\.livekit\cli-config.yaml` contains API secrets
- Rotate API keys periodically
- All API keys should be environment variables, never hardcoded

---

## Team

- Voice AI Development Team — ThubIQ Healthcare

---