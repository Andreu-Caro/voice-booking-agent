import os
import sys
import time

from langchain_core.messages import HumanMessage

from agent import app_agente, extraer_estructura_final, texto_de
from tts_providers import PROVEEDORES


def iniciar_llamada(proveedor: str = "gtts", reproducir: bool = False):
    sintetizar = PROVEEDORES[proveedor]
    print(f"--- LLAMADA INICIADA (TTS: {proveedor}) | Escribe 'salir' para colgar ---\n")
    historial = []

    while True:
        user_input = input("👤 Tú: ")
        if user_input.strip().lower() in ["salir", "colgar", "exit"]:
            break
        if not user_input.strip():
            continue

        historial.append(HumanMessage(content=user_input))

        try:
            t0 = time.perf_counter()
            resultado = app_agente.invoke({"messages": historial})
            t_llm = (time.perf_counter() - t0) * 1000
        except Exception as e:
            print(f"⚠️ Error del modelo ({type(e).__name__}). Inténtalo de nuevo.\n")
            historial.pop()  # no dejar el turno a medias
            continue

        historial = resultado["messages"]
        respuesta = texto_de(historial[-1])

        t1 = time.perf_counter()
        archivo = sintetizar(respuesta)
        t_tts = (time.perf_counter() - t1) * 1000

        print(f"Agente: {respuesta}")
        print(f"  ⏱️  LLM {t_llm:.0f} ms | TTS {t_tts:.0f} ms | Total {t_llm + t_tts:.0f} ms  [{archivo}]\n")
        if reproducir and hasattr(os, "startfile"):
            os.startfile(archivo)

    print("\n--- STRUCTURED OUTPUT PARA EL CRM ---")
    if historial:
        try:
            print(extraer_estructura_final(historial).model_dump_json(indent=2))
        except Exception as e:
            print(f"No se pudo extraer la estructura ({type(e).__name__}).")


if __name__ == "__main__":
    args = sys.argv[1:]
    prov = args[args.index("--tts") + 1] if "--tts" in args else "gtts"
    iniciar_llamada(prov, reproducir="--play" in args)