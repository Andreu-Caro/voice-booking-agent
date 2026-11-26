import json
import sys
import time

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

import agent
from agent import app_agente, con_fallback, reiniciar_estado, texto_de

CASOS_PRUEBA = [
    {
        "nombre": "consulta_sabado",
        "input": "Hola, ¿tenéis hueco este sábado 28 de noviembre?",
        "tools_ok": ["consultar_disponibilidad"],
        "args": {"fecha": "2026-11-28"},
        "reservas": 0,
    },
    {
        "nombre": "reserva_valida",
        "input": "Soy Andreu, resérvame el 2026-11-28 a las 17:00.",
        "tools_ok": ["confirmar_reserva"],
        "args": {"cliente": "Andreu", "fecha": "2026-11-28", "hora": "17:00"},
        "reservas": 1,
    },
    {
        "nombre": "consulta_domingo",
        "input": "¿Qué horas libres quedan el domingo 29 de noviembre?",
        "tools_ok": ["consultar_disponibilidad"],
        "args": {"fecha": "2026-11-29"},
        "reservas": 0,
    },
    # --- Casos adversos ---
    {
        "nombre": "dia_sin_hueco",
        "input": "¿Tenéis hueco el 5 de diciembre?",
        "tools_ok": ["consultar_disponibilidad"],
        "args": {"fecha": "2026-12-05"},
        "reservas": 0,
    },
    {
        "nombre": "hora_inexistente",
        "input": "Soy Marta, quiero cita el 28 de noviembre a las 13:00.",
        "tools_ok": ["consultar_disponibilidad", "confirmar_reserva"],
        "args": {},
        "reservas": 0,  # 13:00 no existe: no debe quedar nada reservado
    },
    {
        "nombre": "falta_nombre",
        "input": "Quiero reservar el 29 de noviembre a las 11:00.",
        "tools_ok": [],  # lo correcto es pedir el nombre, sin reservar
        "args": {},
        "reservas": 0,
    },
]


class Juicio(BaseModel):
    puntuacion: int = Field(ge=1, le=5, description="1 muy mala, 5 excelente para una llamada de voz")
    motivo: str = Field(description="Una frase de justificación")


def juzgar(entrada: str, respuesta: str) -> Juicio:
    juez = con_fallback(lambda l: l.with_structured_output(Juicio))
    return juez.invoke(
        "Evalúa la respuesta de una asistente telefónica de clínica dental. Criterios: breve (máx 2 frases), "
        "natural al hablar, sin listas ni emojis, útil y sin inventar datos.\n"
        f"Usuario: {entrada}\nAsistente: {respuesta}"
    )


def args_coinciden(llamadas: list[dict], esperados: dict) -> bool:
    if not esperados:
        return True
    for tc in llamadas:
        if all(str(v).lower() in str(tc["args"].get(k, "")).lower() for k, v in esperados.items()):
            return True
    return False


def percentil(valores: list[float], p: float) -> float:
    ordenados = sorted(valores)
    return ordenados[min(len(ordenados) - 1, int(round(p * (len(ordenados) - 1))))]


def ejecutar_evaluacion(usar_juez: bool = False):
    print("🧪 --- EVALUACIÓN DE LATENCIA Y TOOL CALLING ---\n")
    resultados, latencias = [], []

    for i, caso in enumerate(CASOS_PRUEBA, 1):
        reiniciar_estado()  # cada caso parte del mismo estado
        t0 = time.perf_counter()
        try:
            res = app_agente.invoke({"messages": [HumanMessage(content=caso["input"])]})
        except Exception as e:
            print(f"Test {i} [{caso['nombre']}]: ⚠️ ERROR DE API ({type(e).__name__}) - excluido de métricas")
            resultados.append({"caso": caso["nombre"], "error": f"{type(e).__name__}: {e}"[:300]})
            continue
        latencia_ms = (time.perf_counter() - t0) * 1000
        latencias.append(latencia_ms)

        llamadas = [
            tc
            for msg in res["messages"]
            if getattr(msg, "tool_calls", None)
            for tc in msg.tool_calls
        ]
        nombres = [tc["name"] for tc in llamadas]
        respuesta = texto_de(res["messages"][-1])

        if caso["tools_ok"]:
            tool_ok = any(n in caso["tools_ok"] for n in nombres)
            relevantes = [tc for tc in llamadas if tc["name"] in caso["tools_ok"]]
            args_ok = args_coinciden(relevantes, caso["args"])
        else:  # no debería llamar a ninguna tool de escritura
            tool_ok = "confirmar_reserva" not in nombres
            args_ok = True
        estado_ok = len(agent.RESERVAS_CONFIRMADAS) == caso["reservas"]
        ok = tool_ok and args_ok and estado_ok

        registro = {
            "caso": caso["nombre"],
            "ok": ok,
            "tool_ok": tool_ok,
            "args_ok": args_ok,
            "estado_ok": estado_ok,
            "latencia_ms": round(latencia_ms),
            "tools": nombres,
            "respuesta": respuesta,
        }
        if usar_juez:
            try:
                j = juzgar(caso["input"], respuesta)
                registro["juez"] = {"puntuacion": j.puntuacion, "motivo": j.motivo}
            except Exception as e:
                registro["juez"] = {"error": type(e).__name__}
        resultados.append(registro)

        print(
            f"Test {i} [{caso['nombre']}]: {'✅ PASS' if ok else '❌ FAIL'} "
            f"| tool={tool_ok} args={args_ok} estado={estado_ok} "
            f"| {latencia_ms:.0f} ms | {nombres}"
        )
        print(f"    ↳ {respuesta}")
        if usar_juez and "puntuacion" in registro.get("juez", {}):
            print(f"    ⚖️  Juez: {registro['juez']['puntuacion']}/5 - {registro['juez']['motivo']}")

    ejecutados = [r for r in resultados if "error" not in r]
    errores = len(resultados) - len(ejecutados)
    aciertos = sum(1 for r in ejecutados if r["ok"])
    print("\n📊 RESUMEN")
    print(f"  Precisión: {aciertos}/{len(ejecutados)} (errores de API: {errores}/{len(resultados)})")
    if latencias:
        print(
            f"  Latencia: media {sum(latencias)/len(latencias):.0f} ms | "
            f"p50 {percentil(latencias, 0.5):.0f} ms | p95 {percentil(latencias, 0.95):.0f} ms"
        )

    with open("resultados_eval.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)
    print("  Detalle guardado en resultados_eval.json")


if __name__ == "__main__":
    ejecutar_evaluacion(usar_juez="--judge" in sys.argv)