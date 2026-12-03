"""Fase 1 de Fintech: ETL reproducible, por bloques, sin modificar el origen.
Dependencias: pandas, numpy. Salida: SQLite + CSV + JSON.
"""
from pathlib import Path
import argparse
import json
import sqlite3
from collections import Counter
import numpy as np
import pandas as pd

TABLES = {'clientes': 'client_id', 'comercios': 'merchant_id', 'transacciones': 'tx_id'}
MISSING = {'', 'none', 'null', 'nan', 'na', 'n/a', '?'}


def text_col(s, upper=False):
    s = s.astype('string').str.strip().str.casefold()
    s = s.mask(s.isin(MISSING))
    return s.str.upper() if upper else s


def number(s, audit, name, low=None, high=None, integer=False):
    raw = text_col(s)
    v = pd.to_numeric(raw, errors='coerce').astype('float64')
    # Centinela positivo observado en la caracterización; no es un recorte por IQR.
    invalid = raw.notna() & ((~np.isfinite(v)) | (v == 999999.9))
    if low is not None:
        invalid |= v.notna() & (v < low)
    if high is not None:
        invalid |= v.notna() & (v > high)
    if integer:
        invalid |= v.notna() & ((v % 1) != 0)
    audit[name] += int(invalid.sum())
    return v.mask(invalid)


def normalize(s, audit, name, upper=False):
    v = text_col(s, upper=upper)
    original = s.astype('string')
    audit[name] += int((original.notna() & v.notna() & original.ne(v)).sum())
    return v


def raw_stats(conn, table, key):
    cols = [x[1] for x in conn.execute(f'PRAGMA table_info("{table}")')]
    expr = ', '.join(f'SUM(CASE WHEN "{c}" IS NULL OR (typeof("{c}")=\'text\' AND lower(trim("{c}")) IN (\'\',\'none\',\'null\',\'nan\',\'na\',\'n/a\',\'?\')) THEN 1 ELSE 0 END)' for c in cols)
    row = conn.execute(f'SELECT COUNT(*), COUNT(DISTINCT "{key}"), {expr} FROM "{table}"').fetchone()
    return {'filas_originales': row[0], 'ids_unicos': row[1], 'nulos_originales': dict(zip(cols, [int(x or 0) for x in row[2:]]))}


def unique_query(table, key, target=None):
    # rowid menor: política reproducible, no garantía de que sea el registro correcto.
    extra = f', MIN("{target}") AS y_min, MAX("{target}") AS y_max, COUNT("{target}") AS y_n, COUNT(*) AS n' if target else ''
    fields = ', d.y_min, d.y_max, d.y_n, d.n' if target else ''
    return f'''SELECT t.*{fields} FROM "{table}" t JOIN
        (SELECT MIN(rowid) AS rid{extra} FROM "{table}" WHERE "{key}" IS NOT NULL GROUP BY "{key}") d
        ON t.rowid = d.rid'''


def add_missing(counter, df):
    counter.update({k: int(v) for k, v in df.isna().sum().items()})


def clean_dimension(df, table, invalid, changes):
    df = df.copy()
    if table == 'clientes':
        df['edad'] = number(df['edad'], invalid, 'edad', 1, 120, integer=True)
        df['ingreso_anual'] = number(df['ingreso_anual'], invalid, 'ingreso_anual', 0)
        df['score_buro'] = number(df['score_buro'], invalid, 'score_buro', 0)
        df['antiguedad_meses'] = number(df['antiguedad_meses'], invalid, 'antiguedad_meses', 0, integer=True)
        df['segmento'] = normalize(df['segmento'], changes, 'segmento')
    else:
        df['riesgo_historico'] = number(df['riesgo_historico'], invalid, 'riesgo_historico', 0, 1)
        df['categoria_mcc'] = normalize(df['categoria_mcc'], changes, 'categoria_mcc')
        df['pais'] = normalize(df['pais'], changes, 'pais', upper=True)
    return df


def main():
    root = Path(__file__).resolve().parents[1]
    default = root / 'data' / 'fintech_fraud.db'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=default)
    parser.add_argument('--output-dir', type=Path, default=root / 'resultados' / 'fintech' / 'etl')
    parser.add_argument('--chunk-size', type=int, default=100_000)
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error('--chunk-size debe ser positivo')
    source = args.input.resolve(strict=True)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    final = out/'fintech_limpio.db'
    tmp = out/'fintech_limpio.tmp.db'
    if source in (final, tmp):
        raise ValueError('El origen no puede ser el archivo de salida.')
    if tmp.exists():
        tmp.unlink()
    report = {'origen': str(source), 'politica': 'Primer rowid por ID; transacciones con etiquetas duplicadas contradictorias excluidas; centinela numérico 999999.9 convertido a nulo; sin imputación estadística ni ruido adicional.', 'tablas': {}}
    invalid_tx, changes_tx, missing_tx, missing_join = Counter(), Counter(), Counter(), Counter()
    labels, labels_raw = Counter(), Counter()
    conflicts = bad_target = no_client = no_merchant = rows = scanned = invalid_date = 0
    try:
        with sqlite3.connect(source.as_uri()+'?mode=ro', uri=True) as conn, sqlite3.connect(tmp) as dst:
            conn.execute('PRAGMA temp_store=FILE')
            conn.execute('PRAGMA cache_size=-65536')
            print('\n========== FASE 1: EXTRACCIÓN Y AUDITORÍA ==========')
            for table, key in TABLES.items():
                stats = raw_stats(conn, table, key)
                report['tablas'][table] = stats
                print(f'{table}: {stats["filas_originales"]:,} filas, {stats["ids_unicos"]:,} IDs únicos', flush=True)
            labels_raw.update({str(k): int(v) for k,v in conn.execute('SELECT is_fraud, COUNT(*) FROM transacciones GROUP BY is_fraud')})
            print('\n========== FASE 1: LIMPIEZA DE DIMENSIONES ==========')
            dims = {}
            for table in ('clientes', 'comercios'):
                key = TABLES[table]
                raw = pd.read_sql_query(unique_query(table,key), conn)
                inv, chg = Counter(), Counter()
                df = clean_dimension(raw,table,inv,chg)
                stats = report['tablas'][table]
                stats.update(filas_limpias=len(df), valores_invalidos=dict(inv), textos_normalizados=dict(chg), nulos_limpios={k:int(v) for k,v in df.isna().sum().items()})
                dims[table] = df
                df.to_sql(table, dst, index=False, if_exists='fail')
                print(f'{table}: {len(df):,} filas después de deduplicar', flush=True)
                del raw
            print('\n========== FASE 1: TRANSACCIONES E INTEGRACIÓN ==========')
            first = True
            for raw in pd.read_sql_query(unique_query('transacciones','tx_id','is_fraud'), conn, chunksize=args.chunk_size):
                scanned += len(raw)
                conflict = (raw.y_min.ne(raw.y_max) & raw.y_min.notna() & raw.y_max.notna()) | ((raw.y_n > 0) & (raw.y_n < raw.n))
                conflicts += int(conflict.sum())
                target = pd.to_numeric(raw['is_fraud'], errors='coerce')
                invalid_y = ~target.isin([0,1]) & ~conflict
                bad_target += int(invalid_y.sum())
                df = raw.loc[~(conflict | invalid_y)].drop(columns=['y_min','y_max','y_n','n']).copy()
                if df.empty:
                    continue
                if first:
                    df.head(10).to_csv(out/'01_muestra_original.csv',index=False)
                df['is_fraud'] = target.loc[df.index].astype('int8')
                df['monto'] = number(df['monto'],invalid_tx,'monto',0)
                df['intentos_pin'] = number(df['intentos_pin'],invalid_tx,'intentos_pin',0,integer=True)
                df['moneda'] = normalize(df['moneda'],changes_tx,'moneda',upper=True)
                df['dispositivo'] = normalize(df['dispositivo'],changes_tx,'dispositivo')
                ts = pd.to_datetime(df['timestamp'],errors='coerce', format='ISO8601')
                invalid_date += int((df['timestamp'].notna() & ts.isna()).sum())
                df['timestamp'] = ts.dt.strftime('%Y-%m-%dT%H:%M:%S')
                add_missing(missing_tx,df)
                df['hora'] = ts.dt.hour.astype('float64')
                df['dia_semana'] = ts.dt.dayofweek.astype('float64')
                df['es_madrugada'] = np.where(ts.notna(),(ts.dt.hour<6).astype(float),np.nan)
                df['es_fin_semana'] = np.where(ts.notna(),(ts.dt.dayofweek>=5).astype(float),np.nan)
                df['monto_log'] = np.log1p(df['monto'])
                # No se aprende ningún estadístico de la base completa en esta fase.
                df = df.merge(dims['clientes'], on='client_id', how='left',validate='many_to_one',indicator='_cliente')
                df = df.merge(dims['comercios'], on='merchant_id', how='left',validate='many_to_one',indicator='_comercio')
                no_client += int(df['_cliente'].eq('left_only').sum())
                no_merchant += int(df['_comercio'].eq('left_only').sum())
                df['cliente_sin_match'] = df.pop('_cliente').eq('left_only').astype('int8')
                df['comercio_sin_match'] = df.pop('_comercio').eq('left_only').astype('int8')
                add_missing(missing_join,df)
                labels.update({str(k):int(v) for k,v in df.is_fraud.value_counts().items()})
                if first:
                    df.head(10).to_csv(out/'02_muestra_limpia.csv',index=False)
                    print(df.head(10).to_string(index=False),flush=True)
                    first = False
                df.to_sql('transacciones_limpias',dst,index=False,if_exists='append',chunksize=2000)
                rows += len(df)
                print(f'IDs revisados: {scanned:,} | filas integradas: {rows:,}',flush=True)
            if not rows:
                raise RuntimeError('No quedaron transacciones válidas.')
            dst.execute('CREATE UNIQUE INDEX idx_tx_id ON transacciones_limpias(tx_id)')
            dst.execute('CREATE INDEX idx_timestamp ON transacciones_limpias(timestamp)')
            dst.commit()
        # sqlite context manager no cierra conexiones por sí solo, pero ya se hizo commit.
        conn.close(); dst.close()
        tmp.replace(final)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    invalid_tx['timestamp'] = invalid_date
    report['tablas']['transacciones'].update(filas_limpias=rows, valores_invalidos=dict(invalid_tx),textos_normalizados=dict(changes_tx),nulos_limpios=dict(missing_tx))
    report.update(filas_integradas=rows,etiquetas_contradictorias=conflicts,etiquetas_invalidas=bad_target,transacciones_sin_cliente=no_client,transacciones_sin_comercio=no_merchant,clases_originales=dict(labels_raw),clases_limpias=dict(labels),nulos_integrados=dict(missing_join))
    with (out/'03_auditoria_etl.json').open('w',encoding='utf-8') as f:
        json.dump(report,f,ensure_ascii=False,indent=2)
    summary, missing_summary = [], []
    for table, s in report['tablas'].items():
        summary.append({'tabla':table,'originales':s['filas_originales'],'ids_unicos':s['ids_unicos'],'repeticiones_adicionales':s['filas_originales']-s['ids_unicos']-s['nulos_originales'][TABLES[table]],'limpias':s['filas_limpias']})
        for col, n in s['nulos_originales'].items():
            after = s['nulos_limpios'].get(col,0)
            missing_summary.append({'tabla':table,'variable':col,'nulos_originales':n,'pct_original':100*n/max(1,s['filas_originales']),'nulos_limpios':after,'pct_limpio':100*after/max(1,s['filas_limpias'])})
    pd.DataFrame(summary).to_csv(out/'04_resumen_filas.csv',index=False)
    pd.DataFrame(missing_summary).to_csv(out/'05_resumen_nulos.csv',index=False)
    pd.DataFrame([{'variable':k,'nulos':v,'porcentaje':100*v/rows} for k,v in missing_join.items()]).to_csv(out/'06_nulos_integrados.csv',index=False)
    print('\n========== RESULTADO FINAL ==========')
    print(pd.DataFrame(summary).to_string(index=False))
    print(f'Etiquetas contradictorias excluidas: {conflicts:,}\nEtiquetas inválidas excluidas: {bad_target:,}\nSin cliente: {no_client:,}\nSin comercio: {no_merchant:,}')
    print('Clases originales:',dict(labels_raw),'\nClases limpias:',dict(labels))
    print(f'Base de datos procesada: {final}\nEvidencias: {out}')
    print('Los nulos se conservan para imputar solo con entrenamiento. No se alteró el ruido de etiquetas.')

if __name__ == '__main__':
    main()
