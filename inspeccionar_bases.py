"""Inspecciona las primeras y últimas 10 filas de tres bases SQLite.

Uso:
    python inspeccionar_bases.py
    python inspeccionar_bases.py --directorio /ruta/a/las/bases
    python inspeccionar_bases.py --filas 10

No modifica las bases de datos. Usa solo la biblioteca estándar de Python.
"""

import argparse
import sqlite3
from pathlib import Path

BASES = (
    "fintech_fraud.db",
    "smart_grid_energy.db",
    "ecommerce_churn_ltv.db",
)


def citar_identificador(nombre: str) -> str:
    """Escapa identificadores SQLite (nombres de tablas y columnas)."""
    return '"' + nombre.replace('"', '""') + '"'


def mostrar_registros(titulo: str, columnas: list[str], registros: list[sqlite3.Row]) -> None:
    print(f"\n{titulo} ({len(registros)} filas)")
    if not registros:
        print("  (sin registros)")
        return
    for fila in registros:
        print("  " + " | ".join(f"{col}={str(fila[col])[:110]!r}" for col in columnas))


def inspeccionar_base(ruta: Path, n: int) -> None:
    print("\n" + "=" * 110)
    print(f"BASE: {ruta.name}")
    print("=" * 110)
    if not ruta.is_file():
        print(f"[NO ENCONTRADA] {ruta}")
        return

    try:
        # URI de solo lectura: evita crear o modificar accidentalmente el archivo.
        with sqlite3.connect(ruta.resolve().as_uri() + "?mode=ro", uri=True) as con:
            con.row_factory = sqlite3.Row
            tablas = [r[0] for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )]
            if not tablas:
                print("No se encontraron tablas de usuario.")
                return

            for tabla in tablas:
                nombre = citar_identificador(tabla)
                print(f"\n{'-' * 110}\nTABLA: {tabla}")
                info = con.execute(f"PRAGMA table_info({nombre})").fetchall()
                columnas = [r['name'] for r in info]
                print("COLUMNAS Y TIPOS:")
                for r in info:
                    clave = " [PK]" if r['pk'] else ""
                    print(f"  - {r['name']}: {r['type'] or 'SIN TIPO'}{clave}")
                total = con.execute(f"SELECT COUNT(*) FROM {nombre}").fetchone()[0]
                print(f"TOTAL DE FILAS: {total:,}")

                # rowid es la referencia más natural para explorar tablas SQLite sin PK.
                # Para tablas WITHOUT ROWID, se usa el orden de la clave primaria.
                sql_tabla = con.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (tabla,)
                ).fetchone()[0] or ""
                pk = [r['name'] for r in sorted(info, key=lambda x: x['pk']) if r['pk']]
                if 'WITHOUT ROWID' in sql_tabla.upper() and pk:
                    orden = ", ".join(citar_identificador(c) for c in pk)
                else:
                    orden = "rowid"

                primeras = con.execute(
                    f"SELECT * FROM {nombre} ORDER BY {orden} ASC LIMIT ?", (n,)
                ).fetchall()
                ultimas = con.execute(
                    f"SELECT * FROM {nombre} ORDER BY {orden} DESC LIMIT ?", (n,)
                ).fetchall()
                mostrar_registros("PRIMERAS", columnas, primeras)
                # Volver a ordenar visualmente las últimas filas de antiguo a reciente.
                mostrar_registros("ÚLTIMAS (orden ascendente)", columnas, list(reversed(ultimas)))
    except sqlite3.Error as exc:
        print(f"[ERROR SQLite] {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directorio", type=Path, default=Path(__file__).resolve().parent / "data",
                        help="Carpeta que contiene los archivos .db (por defecto, la subcarpeta data)")
    parser.add_argument("--filas", type=int, default=10, help="Filas de inicio y fin (por defecto 10)")
    args = parser.parse_args()
    if args.filas < 1:
        parser.error("--filas debe ser mayor o igual a 1")
    for base in BASES:
        inspeccionar_base(args.directorio / base, args.filas)


if __name__ == "__main__":
    main()
