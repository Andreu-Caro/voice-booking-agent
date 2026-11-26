"""Proveedores de TTS intercambiables. Todos escriben un .mp3 y devuelven la ruta."""
import asyncio


def tts_gtts(texto: str, archivo: str = "respuesta_gtts.mp3") -> str:
    from gtts import gTTS

    gTTS(text=texto, lang="es", tld="es").save(archivo)
    return archivo


def tts_edge(texto: str, archivo: str = "respuesta_edge.mp3") -> str:
    import edge_tts

    async def _run():
        await edge_tts.Communicate(texto, voice="es-ES-ElviraNeural").save(archivo)

    asyncio.run(_run())
    return archivo


PROVEEDORES = {
    "gtts": tts_gtts,
    "edge": tts_edge,
}
