"""ETL E-commerce: una fila por usuario; SQLite de origen en solo lectura.
Uso: python ecommerce/01_etl.py [--chunk-size 100000]
Dependencias: pandas, numpy. No imputa, no escala, no aplica PCA ni añade ruido.
"""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile

import numpy as np
import pandas as pd

TABLES = {
    'usuarios': ('user_id', ['user_id', 'edad', 'canal_adquisicion', 'suscripcion_prime', 'riesgo_abandono']),
    'sesiones_web': ('session_id', ['session_id', 'user_id', 'duracion_seg', 'paginas_vistas', 'dispositivo_os', 'rebote']),
    'ordenes_compra': ('order_id', ['order_id', 'user_id', 'total_pagado', 'dias_envio', 'devuelto', 'calificacion_estrellas']),
}
MISSING = {'', 'none', 'null', 'nan', 'na', 'n/a', '?'}
CANALS = {s.casefold(): s for s in ['Social_Ads', 'Paid_Search', 'Organico', 'Email', 'Referido']}
OS = {s.casefold(): s for s in ['Windows', 'macOS', 'iOS', 'Android', 'Linux']}


def text(s):
    v = s.astype('string').str.strip().str.casefold()
    return v.mask(v.isin(MISSING))


def number(s, counter, name, low=None, high=None, integer=False):
    raw = text(s)
    v = pd.to_numeric(raw, errors='coerce').astype('float64')
    invalid = raw.notna() & ((~np.isfinite(v)) | v.isin([-999, 999999.9]))
    if low is not None:
        invalid |= v.notna() & (v < low)
    if high is not None:
        invalid |= v.notna() & (v > high)
    if integer:
        invalid |= v.notna() & (v % 1 != 0)
    counter[name] += int(invalid.sum())
    return v.mask(invalid)


def category(s, counter, name, mapping):
    raw = s.astype('string')
    v = text(s)
    # Conservar categorías no previstas, normalizadas, sin inventar equivalencias.
    v = v.map(mapping).fillna(v).astype('string')
    counter[name] += int((raw.notna() & v.notna() & raw.ne(v)).sum())
    return v


def stats(conn, table, key, cols):
    missing = [f'''SUM(CASE WHEN "{c}" IS NULL OR
        (typeof("{c}")='text' AND lower(trim("{c}")) IN ('','none','null','nan','na','n/a','?'))
        THEN 1 ELSE 0 END)''' for c in cols]
    row = conn.execute(f'SELECT COUNT(*), COUNT(DISTINCT "{key}"), {", ".join(missing)} FROM "{table}"').fetchone()
    nulls = dict(zip(cols, [int(x or 0) for x in row[2:]]))
    # COUNT(DISTINCT) no cuenta NULL SQL, pero sí textos vacíos.
    null_ids = conn.execute(f'SELECT COUNT(*) FROM "{table}" WHERE "{key}" IS NULL').fetchone()[0]
    return dict(filas_originales=row[0], ids_unicos=row[1], ids_nulos_sql=null_ids,
                repeticiones_adicionales=row[0]-row[1]-null_ids, nulos_originales=nulls)


def dedup_query(table, key, cols):
    # Si un ID tiene etiquetas o referencias a usuarios incompatibles, no se elige
    # arbitrariamente una de ellas. Los demás duplicados conservan el primer rowid.
    check = 'riesgo_abandono' if table == 'usuarios' else 'user_id'
    selected = ', '.join(f't."{c}"' for c in cols)
    return f'''SELECT {selected}, d.conflicto FROM "{table}" t JOIN (
        SELECT MIN(rowid) AS rid,
          CASE WHEN COUNT(DISTINCT "{check}") > 1 OR
          (COUNT("{check}") > 0 AND COUNT("{check}") < COUNT(*))
          THEN 1 ELSE 0 END AS conflicto
        FROM "{table}" WHERE "{key}" IS NOT NULL GROUP BY "{key}"
    ) d ON t.rowid=d.rid ORDER BY t.rowid'''


def clean_table(src, dst, table, chunk_size, out):
    key, cols = TABLES[table]
    report = stats(src, table, key, cols)
    pd.read_sql_query(f'SELECT * FROM "{table}" ORDER BY rowid LIMIT 10', src).to_csv(
        out / f'01_muestra_original_{table}.csv', index=False)
    invalid, changes, nulls = Counter(), Counter(), Counter()
    rows = conflicts = bad_id = bad_target = processed = 0
    # Esquema explícito: evita inferir TEXT si un primer bloque contiene solo nulos.
    types = {c: ('INTEGER' if c in {key, 'user_id', 'riesgo_abandono', 'suscripcion_prime', 'rebote', 'devuelto', 'dias_envio', 'paginas_vistas'}
                 else 'TEXT' if c in {'canal_adquisicion', 'dispositivo_os'} else 'REAL') for c in cols}
    schema = ', '.join(f'"{c}" {types[c]}' + (' PRIMARY KEY' if c == key else '') for c in cols)
    dst.execute(f'CREATE TABLE "{table}" ({schema})')
    for raw in pd.read_sql_query(dedup_query(table, key, cols), src, chunksize=chunk_size):
        processed += len(raw)
        conflict = raw.pop('conflicto').eq(1)
        conflicts += int(conflict.sum())
        df = raw.loc[~conflict].copy()
        ids = number(df[key], invalid, key, 1, integer=True)
        # Los IDs deben ser enteros positivos y representables sin pérdida en float64.
        good_id = ids.notna() & (ids <= 2**53-1)
        bad_id += int((~good_id).sum())
        df = df.loc[good_id].copy()
        df[key] = ids.loc[good_id].astype('int64')
        if table == 'usuarios':
            y = number(df.riesgo_abandono, invalid, 'riesgo_abandono', 0, 2, True)
            bad_target += int(y.isna().sum())
            df = df.loc[y.notna()].copy()
            df['riesgo_abandono'] = y.loc[df.index].astype('int64')
            df['edad'] = number(df.edad, invalid, 'edad', 1, 120, True)
            df['suscripcion_prime'] = number(df.suscripcion_prime, invalid, 'suscripcion_prime', 0, 1, True)
            df['canal_adquisicion'] = category(df.canal_adquisicion, changes, 'canal_adquisicion', CANALS)
        else:
            u = number(df.user_id, invalid, 'user_id', 1, integer=True)
            df['user_id'] = u.mask(u > 2**53-1).astype('Int64')
            if table == 'sesiones_web':
                df['duracion_seg'] = number(df.duracion_seg, invalid, 'duracion_seg', 0)
                df['paginas_vistas'] = number(df.paginas_vistas, invalid, 'paginas_vistas', 0, integer=True)
                df['rebote'] = number(df.rebote, invalid, 'rebote', 0, 1, True)
                df['dispositivo_os'] = category(df.dispositivo_os, changes, 'dispositivo_os', OS)
            else:
                # Sin tipo de movimiento no se puede confirmar si un negativo es reembolso.
                df['total_pagado'] = number(df.total_pagado, invalid, 'total_pagado', 0)
                df['dias_envio'] = number(df.dias_envio, invalid, 'dias_envio', 0, integer=True)
                df['devuelto'] = number(df.devuelto, invalid, 'devuelto', 0, 1, True)
                df['calificacion_estrellas'] = number(df.calificacion_estrellas, invalid, 'calificacion_estrellas', 1, 5)
        nulls.update({k: int(v) for k,v in df.isna().sum().items()})
        if not df.empty:
            df.to_sql(table, dst, if_exists='append', index=False, chunksize=2000)
            rows += len(df)
        print(f'{table}: {processed:,}/{report["ids_unicos"]:,} IDs revisados | {rows:,} filas limpias', flush=True)
    if processed != report['ids_unicos'] or rows+conflicts+bad_id+bad_target != processed:
        raise RuntimeError(f'Inconsistencia de conteos en {table}')
    report.update(filas_limpias=rows, ids_invalidos_excluidos=bad_id,
                  conflictos_excluidos=conflicts, etiquetas_invalidas_excluidas=bad_target,
                  valores_invalidos=dict(invalid), textos_normalizados=dict(changes),
                  nulos_limpios={c: nulls[c] for c in cols})
    pd.read_sql_query(f'SELECT * FROM "{table}" ORDER BY "{key}" LIMIT 10', dst).to_csv(
        out / f'02_muestra_limpia_{table}.csv', index=False)
    return report


def integrate(dst):
    # Primero GROUP BY por separado: evita el producto cartesiano de sesiones y órdenes.
    dst.execute('CREATE INDEX idx_sesiones_usuario ON sesiones_web(user_id)')
    dst.execute('CREATE INDEX idx_ordenes_usuario ON ordenes_compra(user_id)')
    audit = {}
    for table in ['sesiones_web', 'ordenes_compra']:
        audit[table+'_sin_usuario_valido'] = dst.execute(f'''SELECT COUNT(*) FROM {table} t
            WHERE NOT EXISTS (SELECT 1 FROM usuarios u WHERE u.user_id=t.user_id)''').fetchone()[0]
    print('Agregando sesiones por usuario...', flush=True)
    dst.executescript('''
    CREATE TEMP TABLE sesiones_agg AS
    SELECT s.user_id, COUNT(*) AS total_sesiones,
           AVG(duracion_seg) AS duracion_promedio_sesion,
           AVG(paginas_vistas) AS promedio_paginas_vistas,
           AVG(rebote) AS tasa_rebote,
           COUNT(duracion_seg) AS sesiones_duracion_valida,
           COUNT(paginas_vistas) AS sesiones_paginas_validas,
           COUNT(rebote) AS sesiones_rebote_valido,
           COUNT(dispositivo_os) AS sesiones_os_valido,
           COUNT(DISTINCT dispositivo_os) AS cantidad_os_distintos
    FROM sesiones_web s JOIN usuarios u ON s.user_id=u.user_id GROUP BY s.user_id;
    CREATE UNIQUE INDEX temp.idx_sesiones_agg ON sesiones_agg(user_id);
    CREATE TEMP TABLE os_agg AS
    SELECT user_id, dispositivo_os AS dispositivo_os_principal FROM (
      SELECT s.user_id, dispositivo_os, ROW_NUMBER() OVER (
        PARTITION BY s.user_id ORDER BY COUNT(*) DESC, dispositivo_os ASC) AS rn
      FROM sesiones_web s JOIN usuarios u ON s.user_id=u.user_id
      WHERE dispositivo_os IS NOT NULL GROUP BY s.user_id, dispositivo_os
    ) WHERE rn=1;
    CREATE UNIQUE INDEX temp.idx_os_agg ON os_agg(user_id);
    ''')
    print('Agregando órdenes por usuario...', flush=True)
    dst.executescript('''
    CREATE TEMP TABLE ordenes_agg AS
    SELECT o.user_id, COUNT(*) AS total_compras,
           SUM(total_pagado) AS gasto_total_observado,
           AVG(total_pagado) AS ticket_promedio,
           AVG(dias_envio) AS dias_envio_promedio,
           AVG(devuelto) AS tasa_devoluciones,
           AVG(calificacion_estrellas) AS calificacion_promedio,
           COUNT(total_pagado) AS compras_monto_valido,
           COUNT(dias_envio) AS compras_envio_valido,
           COUNT(devuelto) AS compras_devolucion_valida,
           COUNT(calificacion_estrellas) AS compras_calificacion_valida
    FROM ordenes_compra o JOIN usuarios u ON o.user_id=u.user_id GROUP BY o.user_id;
    CREATE UNIQUE INDEX temp.idx_ordenes_agg ON ordenes_agg(user_id);
    ''')
    print('Integrando una fila por usuario...', flush=True)
    dst.executescript('''
    CREATE TABLE usuarios_limpios AS SELECT
      u.user_id, u.edad, u.canal_adquisicion, u.suscripcion_prime, u.riesgo_abandono,
      COALESCE(s.total_sesiones,0) AS total_sesiones,
      s.duracion_promedio_sesion, s.promedio_paginas_vistas, s.tasa_rebote,
      d.dispositivo_os_principal,
      COALESCE(s.cantidad_os_distintos,0) AS cantidad_os_distintos,
      COALESCE(s.sesiones_duracion_valida,0) AS sesiones_duracion_valida,
      COALESCE(s.sesiones_paginas_validas,0) AS sesiones_paginas_validas,
      COALESCE(s.sesiones_rebote_valido,0) AS sesiones_rebote_valido,
      COALESCE(s.sesiones_os_valido,0) AS sesiones_os_valido,
      COALESCE(o.total_compras,0) AS total_compras,
      CASE WHEN o.user_id IS NULL THEN 0.0 ELSE o.gasto_total_observado END AS gasto_total_observado,
      o.ticket_promedio, o.dias_envio_promedio, o.tasa_devoluciones, o.calificacion_promedio,
      COALESCE(o.compras_monto_valido,0) AS compras_monto_valido,
      COALESCE(o.compras_envio_valido,0) AS compras_envio_valido,
      COALESCE(o.compras_devolucion_valida,0) AS compras_devolucion_valida,
      COALESCE(o.compras_calificacion_valida,0) AS compras_calificacion_valida,
      CASE WHEN s.user_id IS NULL THEN 1 ELSE 0 END AS sin_sesiones,
      CASE WHEN o.user_id IS NULL THEN 1 ELSE 0 END AS sin_compras
    FROM usuarios u LEFT JOIN sesiones_agg s ON u.user_id=s.user_id
      LEFT JOIN ordenes_agg o ON u.user_id=o.user_id
      LEFT JOIN os_agg d ON u.user_id=d.user_id;
    CREATE UNIQUE INDEX idx_usuarios_limpios_id ON usuarios_limpios(user_id);
    CREATE INDEX idx_usuarios_limpios_clase ON usuarios_limpios(riesgo_abandono);
    ''')
    n, unique, sessions, orders, no_s, no_o = dst.execute('''SELECT COUNT(*), COUNT(DISTINCT user_id),
      SUM(total_sesiones), SUM(total_compras), SUM(sin_sesiones), SUM(sin_compras) FROM usuarios_limpios''').fetchone()
    if not n or n != unique or n != dst.execute('SELECT COUNT(*) FROM usuarios').fetchone()[0]:
        raise RuntimeError('El dataset no tiene exactamente una fila por usuario válido.')
    for table, total in [('sesiones_web',sessions), ('ordenes_compra',orders)]:
        cleaned = dst.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
        if total + audit[table+'_sin_usuario_valido'] != cleaned:
            raise RuntimeError(f'No cuadran los registros agregados de {table}.')
    audit.update(filas_integradas=n, ids_unicos_integrados=unique, sesiones_integradas=sessions,
                 compras_integradas=orders, usuarios_sin_sesiones=no_s, usuarios_sin_compras=no_o)
    return audit


def classes(conn, table):
    return {str(k): int(v) for k,v in conn.execute(f'SELECT riesgo_abandono, COUNT(*) FROM {table} GROUP BY riesgo_abandono')}


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=root/'data'/'ecommerce_churn_ltv.db')
    p.add_argument('--output-dir', type=Path, default=root/'resultados'/'ecommerce'/'etl')
    p.add_argument('--chunk-size', type=int, default=100_000)
    a = p.parse_args()
    if a.chunk_size <= 0:
        p.error('--chunk-size debe ser positivo')
    source = a.input.resolve(strict=True)
    out = a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    final = out/'ecommerce_limpio.db'
    if source == final or (final.exists() and source.samefile(final)):
        raise ValueError('La base de origen no puede ser la salida.')
    print('========== FASE 1: ETL E-COMMERCE ==========', flush=True)
    report = {'origen':str(source),'tablas':{},'politicas':{
        'duplicados':'Primer rowid por ID; excluir IDs con etiquetas o referencias contradictorias.',
        'centinelas':'-999 y 999999.9 se convierten a NULL; no se eliminan outliers por IQR.',
        'montos_negativos':'Se convierten a NULL por falta de información sobre reembolsos.',
        'rangos':'Edad entera 1-120, estrellas 1-5, binarios 0/1; duración, páginas, días y pagos no negativos.',
        'agregacion':'Promedios y tasas sobre valores válidos; tasa = fracción 0-1. Cero para conteos sin actividad, NULL para medias y tasas indefinidas. Gasto observado parcial si faltan importes; cero solo si no hay órdenes. Moda de OS con desempate alfabético.',
        'huerfanos':'Se conservan en tablas limpias para auditoría, pero no se asignan a usuarios.',
        'preprocesamiento':'Sin imputación, escalado, PCA, balanceo ni ruido adicional. No hay fechas de actividad.'}}
    # Crear un archivo temporal independiente, reemplazar la salida solo tras validar.
    with tempfile.TemporaryDirectory(prefix='etl_', dir=out) as work:
        work = Path(work)
        tmp = work/'ecommerce_limpio.db'
        with closing(sqlite3.connect(source.as_uri()+'?mode=ro', uri=True)) as src, closing(sqlite3.connect(tmp)) as dst:
            for conn in (src,dst):
                conn.execute('PRAGMA temp_store=FILE')
                conn.execute('PRAGMA cache_size=-65536')
            report['clases_originales'] = classes(src,'usuarios')
            for table, (key,cols) in TABLES.items():
                existing = {r[1] for r in src.execute(f'PRAGMA table_info("{table}")')}
                if not set(cols).issubset(existing):
                    raise ValueError(f'Columnas faltantes en {table}: {set(cols)-existing}')
                report['tablas'][table] = clean_table(src,dst,table,a.chunk_size,work)
            report.update(integrate(dst))
            report['clases_limpias'] = classes(dst,'usuarios_limpios')
            if report['clases_limpias'] != classes(dst,'usuarios'):
                raise RuntimeError('La integración alteró la distribución de etiquetas.')
            cols = [r[1] for r in dst.execute('PRAGMA table_info(usuarios_limpios)')]
            n = report['filas_integradas']
            counts = dst.execute('SELECT '+', '.join(f'SUM("{c}" IS NULL)' for c in cols)+' FROM usuarios_limpios').fetchone()
            report['nulos_integrados'] = dict(zip(cols,map(int,counts)))
            pd.read_sql_query('SELECT * FROM usuarios_limpios ORDER BY user_id LIMIT 10',dst).to_csv(work/'02_muestra_limpia.csv',index=False)
            dst.commit()
        summary, missing = [], []
        for table, st in report['tablas'].items():
            summary.append(dict(tabla=table, originales=st['filas_originales'], ids_unicos=st['ids_unicos'],
                                repeticiones_adicionales=st['repeticiones_adicionales'], limpias=st['filas_limpias']))
            for col, n0 in st['nulos_originales'].items():
                n1 = st['nulos_limpios'][col]
                missing.append(dict(tabla=table,variable=col,nulos_originales=n0,pct_original=100*n0/max(1,st['filas_originales']),
                                    nulos_limpios=n1,pct_limpio=100*n1/max(1,st['filas_limpias'])))
        pd.DataFrame(summary).to_csv(work/'04_resumen_filas.csv',index=False)
        pd.DataFrame(missing).to_csv(work/'05_resumen_nulos.csv',index=False)
        pd.DataFrame([dict(variable=k,nulos=v,porcentaje=100*v/n) for k,v in report['nulos_integrados'].items()]).to_csv(work/'06_nulos_integrados.csv',index=False)
        (work/'03_auditoria_etl.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        tmp.replace(final)
        for f in work.iterdir():
            f.replace(out/f.name)
    print('\n========== RESULTADO FINAL ==========')
    print(pd.DataFrame(summary).to_string(index=False))
    for table, st in report['tablas'].items():
        print(f'{table}: conflictos excluidos={st["conflictos_excluidos"]:,}; IDs inválidos excluidos={st["ids_invalidos_excluidos"]:,}; etiquetas inválidas excluidas={st["etiquetas_invalidas_excluidas"]:,}')
        print('  Valores inválidos convertidos a nulos/detectados:',st['valores_invalidos'])
    for k in ['filas_integradas','ids_unicos_integrados','sesiones_integradas','compras_integradas',
              'usuarios_sin_sesiones','usuarios_sin_compras','sesiones_web_sin_usuario_valido','ordenes_compra_sin_usuario_valido']:
        print(f'{k}: {report[k]:,}')
    print('Clases originales:',report['clases_originales'])
    print('Clases limpias:',report['clases_limpias'])
    print('Base de datos procesada:',final)
    print('Evidencias:',out)
    print('Sin imputación, escalado, PCA, balanceo ni ruido adicional. El origen permanece intacto.')


if __name__ == '__main__':
    main()
