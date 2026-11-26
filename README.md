# Voice Booking Agent

Agente de voz para reservas de una clínica dental. Python + LangGraph + Gemini, con evaluación,
comparación de TTS y un worker de LiveKit.

## Estructura

| Archivo | Qué hace |
|---|---|
| `agent.py` | Grafo LangGraph, tools, fallback entre modelos, salida estructurada para CRM |
| `eval_agent.py` | Evalúa tool calling (nombre + argumentos), estado final, latencia (media/p50/p95) y LLM-as-a-judge |
| `voice_demo.py` | Llamada por consola con desglose de latencia LLM / TTS |
| `tts_providers.py`, `tts_benchmark.py` | Comparación de proveedores TTS |
| `livekit_agent.py` | Worker LiveKit: STT + grafo + TTS |

## Puesta en marcha

```powershell
pip install -r requirements.txt
copy .env.example .env
python eval_agent.py --judge
python voice_demo.py --tts edge
python tts_benchmark.py
python livekit_agent.py console
```

## Decisiones de diseño

- **Fallback entre modelos**: ante un 503/429 de un modelo, se pasa al siguiente. Una llamada no puede caerse.
- **Tests reproducibles**: `reiniciar_estado()` restaura la agenda antes de cada caso.
- **Se evalúan los argumentos**, no solo el nombre de la tool, y el estado final (reservas creadas).
- **Casos adversos**: día sin hueco, hora inexistente, falta el nombre.
- **Trazabilidad**: LangSmith activado por variables de entorno.

## Resultados

_Rellena aquí tus números reales tras ejecutar los scripts:_

- Precisión tool calling: ?/6
- Latencia LLM: media ? ms, p95 ? ms
- TTS: gTTS ? ms vs Edge ? ms
- Enlace a una traza de LangSmith: ?