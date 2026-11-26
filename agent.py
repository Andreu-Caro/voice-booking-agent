import copy
import os
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

MODELOS = [m.strip() for m in os.getenv("GEMINI_MODELS", "gemini-2.5-flash,gemini-2.0-flash").split(",") if m.strip()]
TEMPERATURA = float(os.getenv("GEMINI_TEMPERATURE", "0.2"))
API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    raise RuntimeError("Falta GEMINI_API_KEY en el archivo .env")


class ResumenReserva(BaseModel):
    cliente: str | None = Field(default=None, description="Nombre del cliente, o null si no se ha dado")
    fecha: str | None = Field(default=None, description="Fecha solicitada (YYYY-MM-DD), o null")
    hora: str | None = Field(default=None, description="Hora solicitada (HH:MM), o null")
    estado: Literal["confirmada", "pendiente_datos", "sin_disponibilidad"] = Field(
        description="Estado actual de la reserva"
    )


# ---------------------------------------------------------------------------
# "Base de datos" simulada 
# ---------------------------------------------------------------------------
AGENDA_BASE = {
    "2026-11-28": ["10:00", "12:00", "17:00"],
    "2026-11-29": ["11:00", "16:30"],
    "2026-11-30": ["09:30", "18:00"],
}
AGENDA_DISPONIBLE: dict[str, list[str]] = copy.deepcopy(AGENDA_BASE)
RESERVAS_CONFIRMADAS: list[dict] = []


def reiniciar_estado() -> None:
    """Restaura agenda y reservas al estado inicial (mismo objeto, se modifica in place)."""
    AGENDA_DISPONIBLE.clear()
    AGENDA_DISPONIBLE.update(copy.deepcopy(AGENDA_BASE))
    RESERVAS_CONFIRMADAS.clear()


@tool
def consultar_disponibilidad(fecha: str) -> str:
    """Consulta las horas libres disponibles para una fecha dada en formato YYYY-MM-DD."""
    horas = AGENDA_DISPONIBLE.get(fecha)
    if not horas:
        return f"No hay huecos disponibles para el {fecha}. Días con hueco: {list(AGENDA_DISPONIBLE.keys())}"
    return f"Horas disponibles para el {fecha}: {', '.join(horas)}"


@tool
def confirmar_reserva(cliente: str, fecha: str, hora: str) -> str:
    """Confirma y guarda una reserva si la fecha y hora están disponibles."""
    horas = AGENDA_DISPONIBLE.get(fecha, [])
    if hora not in horas:
        return f"Error: La hora {hora} no está disponible el {fecha}."

    horas.remove(hora)
    RESERVAS_CONFIRMADAS.append({"cliente": cliente, "fecha": fecha, "hora": hora})
    return f"Reserva confirmada para {cliente} el {fecha} a las {hora}."


tools = [consultar_disponibilidad, confirmar_reserva]


def _crear_llm(nombre: str) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=nombre,
        temperature=TEMPERATURA,
        max_retries=2,  
        api_key=API_KEY,
    )


llms = [_crear_llm(m) for m in MODELOS]


def con_fallback(construir):
    """Aplica `construir(llm)` a cada modelo y encadena los resultados como fallbacks."""
    runnables = [construir(l) for l in llms]
    return runnables[0].with_fallbacks(runnables[1:]) if len(runnables) > 1 else runnables[0]


llm_with_tools = con_fallback(lambda l: l.bind_tools(tools))


def texto_de(msg: AnyMessage) -> str:
    """Extrae el texto de un mensaje aunque `content` sea una lista de bloques (Gemini)."""
    contenido = msg.content
    if isinstance(contenido, str):
        return contenido.strip()
    partes = []
    for bloque in contenido:
        if isinstance(bloque, str):
            partes.append(bloque)
        elif isinstance(bloque, dict) and bloque.get("type") == "text":
            partes.append(bloque.get("text", ""))
    return " ".join(partes).strip()


# ---------------------------------------------------------------------------
# Grafo LangGraph
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = SystemMessage(
    content=(
        "Eres Ana, asistente telefónica de voz para una clínica dental en Barcelona. "
        "Responde de forma natural y MUY BREVE (máximo 2 frases cortas), sin listas ni emojis, "
        "porque tu texto se pasará a voz. Hoy es jueves 26 de noviembre de 2026. "
        "Convierte siempre las fechas habladas (por ejemplo 'sábado 28 de noviembre') al formato YYYY-MM-DD "
        "al llamar a las herramientas. "
        "Usa siempre tus herramientas para consultar agenda o reservar y no inventes horas. "
        "Si falta el nombre del cliente, la fecha o la hora, pídelo antes de reservar. "
        "Nunca digas que una reserva está confirmada si la herramienta devolvió un error."
    )
)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def nodo_agente(state: AgentState):
    mensajes = [SYSTEM_PROMPT] + state["messages"]
    respuesta = llm_with_tools.invoke(mensajes)
    return {"messages": [respuesta]}


workflow = StateGraph(AgentState)
workflow.add_node("agente", nodo_agente)
workflow.add_node("tools", ToolNode(tools))
workflow.add_edge(START, "agente")
workflow.add_conditional_edges("agente", tools_condition)
workflow.add_edge("tools", "agente")

app_agente = workflow.compile()


# ---------------------------------------------------------------------------
# Salida estructurada para el CRM
# ---------------------------------------------------------------------------
def extraer_estructura_final(historial_mensajes: list[AnyMessage]) -> ResumenReserva:
    extractor = con_fallback(lambda l: l.with_structured_output(ResumenReserva))
    prompt = historial_mensajes + [
        HumanMessage(
            content=(
                "Extrae los datos estructurados de la reserva según esta conversación. "
                "Usa null para lo que no se haya dicho. Estado 'confirmada' solo si la herramienta "
                "confirmar_reserva tuvo éxito."
            )
        )
    ]
    return extractor.invoke(prompt)