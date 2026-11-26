"""Compara proveedores de TTS en latencia de generación. La naturalidad se valora escuchando los .mp3."""
import os
import statistics
import time

from tts_providers import PROVEEDORES

FRASES = [
    "Hola, soy Ana de la clínica dental. ¿En qué puedo ayudarle?",
    "El sábado 28 tenemos libre a las diez, a las doce y a las cinco de la tarde.",
    "Perfecto Andreu, su cita queda confirmada para el sábado a las cinco.",
]
REPETICIONES = 3


def main():
    print(f"{'Proveedor':<10} {'Media ms':>10} {'Mín ms':>8} {'Máx ms':>8} {'KB':>6}")
    for nombre, fn in PROVEEDORES.items():
        tiempos, tam = [], 0
        for frase in FRASES:
            for _ in range(REPETICIONES):
                t0 = time.perf_counter()
                try:
                    ruta = fn(frase, f"bench_{nombre}.mp3")
                except Exception as e:
                    print(f"{nombre:<10} ERROR: {type(e).__name__}")
                    break
                tiempos.append((time.perf_counter() - t0) * 1000)
                tam = os.path.getsize(ruta) / 1024
        if tiempos:
            print(f"{nombre:<10} {statistics.mean(tiempos):>10.0f} {min(tiempos):>8.0f} {max(tiempos):>8.0f} {tam:>6.1f}")


if __name__ == "__main__":
    main()
