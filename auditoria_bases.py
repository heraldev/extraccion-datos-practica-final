from pathlib import Path
import sqlite3

BASES = {
    'fintech_fraud.db': {'clientes': 'client_id', 'comercios': 'merchant_id', 'transacciones': 'tx_id'},
    'ecommerce_churn_ltv.db': {'usuarios': 'user_id', 'sesiones_web': 'session_id', 'ordenes_compra': 'order_id'},
    'smart_grid_energy.db': {'subestaciones': 'substation_id', 'lecturas_medidores': 'lectura_id', 'telemetria_clima': 'clima_id'},
}
TARGETS = {'transacciones': 'is_fraud', 'usuarios': 'riesgo_abandono'}
GROUPS = {'usuarios': ['canal_adquisicion'], 'subestaciones': ['zona'], 'transacciones': ['moneda']}

def q(name):
    return '"' + name.replace('"', '""') + '"'

def audit(conn, table, key):
    t, k = q(table), q(key)
    columns = conn.execute(f'PRAGMA table_info({t})').fetchall()
    print(f'\n--- {table} ---', flush=True)
    total, nonnull, distinct = conn.execute(f'SELECT COUNT(*), COUNT({k}), COUNT(DISTINCT {k}) FROM {t}').fetchone()
    print(f'Filas: {total:,} | IDs distintos: {distinct:,} | IDs nulos: {total-nonnull:,} | Repeticiones adicionales: {nonnull-distinct:,}')
    expr = [f'SUM(CASE WHEN {q(c[1])} IS NULL OR TRIM(CAST({q(c[1])} AS TEXT)) = \'\' THEN 1 ELSE 0 END)' for c in columns]
    counts = conn.execute(f'SELECT {", ".join(expr)} FROM {t}').fetchone()
    print('Nulos o vacíos:')
    for c, count in zip(columns, counts):
        print(f'  {c[1]}: {count or 0:,} ({100*(count or 0)/max(total,1):.3f}%)')
    for col in ([TARGETS[table]] if table in TARGETS else []) + GROUPS.get(table, []):
        print(f'Distribución de {col}:')
        for value, count in conn.execute(f'SELECT {q(col)}, COUNT(*) FROM {t} GROUP BY {q(col)} ORDER BY COUNT(*) DESC'):
            print(f'  {value!r}: {count:,} ({100*count/max(total,1):.3f}%)')
    if table == 'telemetria_clima':
        print('Combinaciones únicas zona + hora normalizadas:', conn.execute(f'SELECT COUNT(*) FROM (SELECT LOWER(TRIM(zona)), hora_idx FROM {t} GROUP BY LOWER(TRIM(zona)), hora_idx)').fetchone()[0])
    if table == 'lecturas_medidores':
        print('Rango hora_idx:', conn.execute(f'SELECT MIN(hora_idx), MAX(hora_idx) FROM {t}').fetchone())
    if table == 'telemetria_clima':
        print('Rango temperatura:', conn.execute(f'SELECT MIN(temperatura_c), MAX(temperatura_c) FROM {t}').fetchone())

if __name__ == '__main__':
    for filename, tables in BASES.items():
        path = Path(__file__).resolve().parent / 'data' / filename
        print('\n' + '='*70 + '\n' + filename, flush=True)
        if not path.is_file():
            print('No se encontró:', path)
            continue
        conn = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
        try:
            for table, key in tables.items():
                try:
                    audit(conn, table, key)
                except sqlite3.Error as exc:
                    print(f'Error en {table}: {exc}')
        finally:
            conn.close()
