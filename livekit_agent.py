"""
Worker mínimo de LiveKit Agents: STT -> tu grafo de LangGraph -> TTS.

NOTA: es un esqueleto. La API de LiveKit Agents cambia entre versiones; si algo no
coincide, revisa https://docs.livekit.io/agents/ (apartado LangChain/LangGraph).

Prueba local por consola (micrófono y altavoces):
    python livekit_agent.py console
Modo desarrollo conectado a LiveKit Cloud:
    python livekit_agent.py dev

Necesita en .env: LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET, DEEPGRAM_API_KEY, OPENAI_API_KEY
"""
from dotenv import load_dotenv
from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions, cli
from livekit.plugins import deepgram, langchain, openai, silero

from agent import app_agente

load_dotenv()


async def entrypoint(ctx: JobContext):
    await ctx.connect()

    session = AgentSession(
        vad=silero.VAD.load(),
        stt=deepgram.STT(model="nova-3", language="es"),
        llm=langchain.LLMAdapter(app_agente),  # tu grafo de LangGraph como "LLM"
        tts=openai.TTS(voice="alloy"),  # cámbialo por ElevenLabs/Cartesia para comparar
    )
    # El system prompt ya vive dentro del grafo (agent.py)
    await session.start(room=ctx.room, agent=Agent(instructions=""))
    session.say("Clínica dental, le atiende Ana. ¿En qué puedo ayudarle?")


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
