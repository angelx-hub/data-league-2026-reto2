"""Verifica que los envíos generados sean idénticos a los de referencia (los 7 CSV del cuaderno final).

Uso: python verificar.py <carpeta_con_los_csv> <referencia_sha256.txt>

Compara el SHA-256 de cada CSV después de normalizar el fin de línea (CRLF -> LF):
Windows escribe CRLF y Linux (Docker) escribe LF; el contenido es el mismo.
Sale con código 1 si falta un archivo o si alguno no coincide.
"""
import hashlib
import sys
from pathlib import Path


def huella(ruta: Path) -> str:
    contenido = ruta.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(contenido).hexdigest()


def main() -> int:
    carpeta, referencia = Path(sys.argv[1]), Path(sys.argv[2])
    filas = []
    for linea in referencia.read_text(encoding="utf-8").splitlines():
        if not linea.strip() or linea.startswith("#"):
            continue
        sha, nombre, usa_lightgbm = linea.split()
        filas.append((sha, nombre, usa_lightgbm))

    fallas = 0
    print(f"{'ARCHIVO':45} {'USA LIGHTGBM':13} RESULTADO")
    for sha, nombre, usa_lightgbm in filas:
        ruta = carpeta / nombre
        if not ruta.exists():
            resultado, fallas = "FALTA", fallas + 1
        elif huella(ruta) == sha:
            resultado = "IDENTICO"
        else:
            resultado, fallas = "DISTINTO", fallas + 1
        print(f"{nombre:45} {usa_lightgbm:13} {resultado}")

    print(f"\n{len(filas) - fallas} de {len(filas)} identicos a los envios de referencia.")
    return 1 if fallas else 0


if __name__ == "__main__":
    sys.exit(main())
