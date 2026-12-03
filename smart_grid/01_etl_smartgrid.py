"""ETL Smart Grid. Conserva lecturas y agrega por subestación/hora.
Uso: python smart_grid/01_etl.py [--chunk-size 100000]
No inventa etiquetas ni presume que el consumo observado sea la carga total.
Dependencias: pandas, numpy; origen SQLite en solo lectura.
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
    'subestaciones': ('substation_id', ['substation_id','zona','capacidad_mw','anio_instalacion']),
    'lecturas_medidores': ('lectura_id', ['lectura_id','substation_id','zona','hora_idx','voltaje_v','corriente_a','factor_potencia','consumo_kwh']),
    'telemetria_clima': ('clima_id', ['clima_id','zona','hora_idx','temperatura_c','humedad_pct','velocidad_viento']),
}
MISSING = {'', 'none', 'null', 'nan', 'na', 'n/a', '?'}
ZONES = {s.casefold(): s for s in ['Centro_Urbano','Sur_Residencial','Norte_Industrial','Costa_Turistica','Bajio_Manufactura']}
INTS = {'substation_id','lectura_id','clima_id','hora_idx','anio_instalacion'}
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
    # Excluir identificadores con referencias estructurales incompatibles.
    checks = {'subestaciones':['zona','capacidad_mw','anio_instalacion'],
              'lecturas_medidores':['substation_id','hora_idx'],
              'telemetria_clima':['zona','hora_idx']}[table]
    exprs = [('NULLIF(LOWER(TRIM(zona)),\'\')' if c=='zona' else f'"{c}"') for c in checks]
    # Una referencia ausente no constituye por sí sola una contradicción;
    # cuando no hay conflicto conservamos el primer rowid, como en otras bases.
    conflict = ' OR '.join(f'COUNT(DISTINCT {e}) > 1' for e in exprs)
    return f'''SELECT {', '.join('t."'+c+'"' for c in cols)}, d.conflicto
        FROM "{table}" t JOIN (SELECT MIN(rowid) rid,
        CASE WHEN {conflict} THEN 1 ELSE 0 END conflicto
        FROM "{table}" WHERE "{key}" IS NOT NULL GROUP BY "{key}") d
        ON t.rowid=d.rid'''


def clean_table(src,dst,table,chunk_size,out):
    key, cols = TABLES[table]
    report = stats(src,table,key,cols)
    pd.read_sql_query(f'SELECT * FROM "{table}" ORDER BY rowid LIMIT 10',src).to_csv(out/f'01_muestra_original_{table}.csv',index=False)
    schema = ', '.join(f'"{c}" '+('INTEGER' if c in INTS else 'TEXT' if c=='zona' else 'REAL')+(' PRIMARY KEY' if c==key else '') for c in cols)
    dst.execute(f'CREATE TABLE "{table}" ({schema})')
    invalid, changes, nulls = Counter(),Counter(),Counter()
    rows=conflicts=bad_id=processed=0
    for raw in pd.read_sql_query(dedup_query(table,key,cols),src,chunksize=chunk_size):
        processed += len(raw)
        conflict=raw.pop('conflicto').eq(1)
        conflicts += int(conflict.sum())
        df=raw.loc[~conflict].copy()
        ids=number(df[key],invalid,key,1,2**53-1,True)
        good=ids.notna()
        bad_id += int((~good).sum())
        df=df.loc[good].copy()
        df[key]=ids.loc[good].astype('int64')
        df['zona']=category(df.zona,changes,'zona',ZONES)
        if table=='subestaciones':
            cap=number(df.capacidad_mw,invalid,'capacidad_mw',0)
            invalid['capacidad_mw'] += int(cap.eq(0).sum())
            df['capacidad_mw']=cap.mask(cap.eq(0))
            df['anio_instalacion']=number(df.anio_instalacion,invalid,'anio_instalacion',1800,2026,True).astype('Int64')
        else:
            df['hora_idx']=number(df.hora_idx,invalid,'hora_idx',0,2**53-1,True).astype('Int64')
            if table=='lecturas_medidores':
                df['substation_id']=number(df.substation_id,invalid,'substation_id',1,2**53-1,True).astype('Int64')
                volts=df.voltaje_v.astype('string')
                parsed=volts.str.replace(r'\s*[vV]\s*$','',regex=True).str.strip()
                changes['voltaje_v_unidad_o_espacios'] += int((volts.notna() & parsed.notna() & volts.ne(parsed)).sum())
                df['voltaje_v']=number(parsed,invalid,'voltaje_v',0)
                df['corriente_a']=number(df.corriente_a,invalid,'corriente_a',0)
                # Factor de potencia expresado como magnitud 0..1 en la muestra.
                df['factor_potencia']=number(df.factor_potencia,invalid,'factor_potencia',0,1)
                df['consumo_kwh']=number(df.consumo_kwh,invalid,'consumo_kwh',0)
            else:
                # Las temperaturas negativas pueden ser reales. Límite amplio terrestre.
                df['temperatura_c']=number(df.temperatura_c,invalid,'temperatura_c',-90,60)
                df['humedad_pct']=number(df.humedad_pct,invalid,'humedad_pct',0,100)
                df['velocidad_viento']=number(df.velocidad_viento,invalid,'velocidad_viento',0)
        nulls.update({k:int(v) for k,v in df.isna().sum().items()})
        if len(df):
            df.to_sql(table,dst,if_exists='append',index=False,chunksize=2000)
            rows+=len(df)
        print(f'{table}: {processed:,}/{report["ids_unicos"]:,} IDs | {rows:,} limpias',flush=True)
    if processed!=report['ids_unicos'] or rows+conflicts+bad_id!=processed:
        raise RuntimeError(f'Conteos inconsistentes: {table}')
    report.update(filas_limpias=rows,conflictos_excluidos=conflicts,ids_invalidos_excluidos=bad_id,
                  valores_invalidos=dict(invalid),textos_normalizados=dict(changes),nulos_limpios={c:nulls[c] for c in cols})
    pd.read_sql_query(f'SELECT * FROM "{table}" ORDER BY "{key}" LIMIT 10',dst).to_csv(out/f'02_muestra_limpia_{table}.csv',index=False)
    return report


def query_one(conn, sql):
    return conn.execute(sql).fetchone()[0]


def integrate(dst,out):
    audit={}
    print('Auditando relaciones y zonas...',flush=True)
    dst.executescript('''CREATE INDEX idx_lect_station_hour ON lecturas_medidores(substation_id,hora_idx);
      CREATE INDEX idx_clima_zone_hour ON telemetria_clima(zona,hora_idx);''')
    audit['lecturas_sin_subestacion']=query_one(dst,'''SELECT COUNT(*) FROM lecturas_medidores l
      LEFT JOIN subestaciones s USING(substation_id) WHERE s.substation_id IS NULL''')
    audit['lecturas_hora_invalida_con_subestacion']=query_one(dst,'''SELECT COUNT(*) FROM lecturas_medidores l
      JOIN subestaciones s USING(substation_id) WHERE l.hora_idx IS NULL''')
    audit['lecturas_zona_recuperable']=query_one(dst,'''SELECT COUNT(*) FROM lecturas_medidores l JOIN subestaciones s USING(substation_id)
      WHERE l.zona IS NULL AND s.zona IS NOT NULL''')
    audit['lecturas_zona_discrepante']=query_one(dst,'''SELECT COUNT(*) FROM lecturas_medidores l JOIN subestaciones s USING(substation_id)
      WHERE l.zona IS NOT NULL AND s.zona IS NOT NULL AND l.zona<>s.zona''')
    audit['clima_sin_clave_valida']=query_one(dst,'''SELECT COUNT(*) FROM telemetria_clima
      WHERE hora_idx IS NULL OR zona IS NULL OR zona NOT IN (SELECT zona FROM subestaciones WHERE zona IS NOT NULL)''')
    pd.read_sql_query('''SELECT l.zona zona_lectura,s.zona zona_subestacion,COUNT(*) n FROM lecturas_medidores l
      JOIN subestaciones s USING(substation_id) GROUP BY l.zona,s.zona ORDER BY n DESC''',dst).to_csv(out/'07_concordancia_zonas.csv',index=False)
    print('Agregando clima por zona y hora (sin multiplicar lecturas)...',flush=True)
    dst.executescript('''CREATE TABLE clima_horario AS SELECT zona,hora_idx,
      COUNT(*) n_clima, COUNT(temperatura_c) n_temperaturas_validas,
      AVG(temperatura_c) temperatura_c, MIN(temperatura_c) temperatura_min_c,
      MAX(temperatura_c) temperatura_max_c, AVG(humedad_pct) humedad_pct,
      AVG(velocidad_viento) velocidad_viento, COUNT(humedad_pct) n_humedades_validas,
      COUNT(velocidad_viento) n_vientos_validos
      FROM telemetria_clima WHERE zona IS NOT NULL AND hora_idx IS NOT NULL
        AND zona IN (SELECT zona FROM subestaciones WHERE zona IS NOT NULL) GROUP BY zona,hora_idx;
      CREATE UNIQUE INDEX idx_clima_horario ON clima_horario(zona,hora_idx);''')
    audit['grupos_clima']=query_one(dst,'SELECT COUNT(*) FROM clima_horario')
    audit['registros_clima_agrupados']=query_one(dst,'SELECT COALESCE(SUM(n_clima),0) FROM clima_horario')
    if audit['registros_clima_agrupados']+audit['clima_sin_clave_valida']!=query_one(dst,'SELECT COUNT(*) FROM telemetria_clima'):
        raise RuntimeError('No cuadran los registros climáticos.')
    print('Agregando mediciones por subestación y hora...',flush=True)
    dst.executescript('''CREATE TABLE lecturas_horarias AS SELECT l.substation_id,l.hora_idx,
      COUNT(*) n_lecturas, AVG(l.voltaje_v) voltaje_v, AVG(l.corriente_a) corriente_a,
      AVG(l.factor_potencia) factor_potencia, SUM(l.consumo_kwh) consumo_kwh_observado,
      AVG(l.consumo_kwh) consumo_kwh_medio, MAX(l.consumo_kwh) consumo_kwh_max,
      COUNT(l.voltaje_v) n_voltajes_validos, COUNT(l.corriente_a) n_corrientes_validas,
      COUNT(l.factor_potencia) n_factores_validos, COUNT(l.consumo_kwh) n_consumos_validos,
      SUM(CASE WHEN l.zona IS NULL THEN 1 ELSE 0 END) n_zonas_faltantes,
      SUM(CASE WHEN l.zona IS NOT NULL AND s.zona IS NOT NULL AND l.zona<>s.zona THEN 1 ELSE 0 END) n_zonas_discrepantes
      FROM lecturas_medidores l JOIN subestaciones s USING(substation_id)
      WHERE l.hora_idx IS NOT NULL GROUP BY l.substation_id,l.hora_idx;
      CREATE UNIQUE INDEX idx_lecturas_horarias ON lecturas_horarias(substation_id,hora_idx);''')
    print('Integrando subestaciones y clima...',flush=True)
    dst.executescript('''CREATE TABLE red_horaria_limpia AS SELECT l.*,s.zona,s.capacidad_mw,s.anio_instalacion,
      CASE WHEN s.anio_instalacion IS NOT NULL THEN CAST(s.anio_instalacion<2005 AS INTEGER) END infraestructura_antigua,
      CASE WHEN s.zona IN ('Norte_Industrial','Bajio_Manufactura') THEN 1
           WHEN s.zona IN ('Centro_Urbano','Sur_Residencial','Costa_Turistica') THEN 0 END es_zona_industrial,
      c.temperatura_c,c.temperatura_min_c,c.temperatura_max_c,c.humedad_pct,c.velocidad_viento,
      COALESCE(c.n_clima,0) n_clima, COALESCE(c.n_temperaturas_validas,0) n_temperaturas_validas,
      COALESCE(c.n_humedades_validas,0) n_humedades_validas, COALESCE(c.n_vientos_validos,0) n_vientos_validos,
      CAST(c.hora_idx IS NULL AS INTEGER) sin_clima,
      CASE WHEN c.temperatura_c IS NOT NULL THEN CAST(c.temperatura_c>30 AS INTEGER) END temperatura_alta
      FROM lecturas_horarias l JOIN subestaciones s USING(substation_id)
      LEFT JOIN clima_horario c ON c.zona=s.zona AND c.hora_idx=l.hora_idx;
      CREATE UNIQUE INDEX idx_red_horaria ON red_horaria_limpia(substation_id,hora_idx);
      CREATE INDEX idx_red_hora ON red_horaria_limpia(hora_idx);''')
    n,readings,missing_climate=dst.execute('SELECT COUNT(*),COALESCE(SUM(n_lecturas),0),COALESCE(SUM(sin_clima),0) FROM red_horaria_limpia').fetchone()
    if not n or n!=query_one(dst,'SELECT COUNT(*) FROM lecturas_horarias') or readings+audit['lecturas_sin_subestacion']+audit['lecturas_hora_invalida_con_subestacion']!=query_one(dst,'SELECT COUNT(*) FROM lecturas_medidores'):
        raise RuntimeError('Integración inconsistente: filas o lecturas perdidas/multiplicadas.')
    audit.update(filas_integradas=n,lecturas_integradas=readings,grupos_sin_clima=missing_climate)
    audit['grupos_industriales_temp_mayor_30']=query_one(dst,'SELECT COUNT(*) FROM red_horaria_limpia WHERE es_zona_industrial=1 AND temperatura_c>30')
    audit['grupos_industriales_temp_max_mayor_30']=query_one(dst,'SELECT COUNT(*) FROM red_horaria_limpia WHERE es_zona_industrial=1 AND temperatura_max_c>30')
    audit['grupos_industriales_temp_mayor_120F']=query_one(dst,'SELECT COUNT(*) FROM red_horaria_limpia WHERE es_zona_industrial=1 AND temperatura_c>(120.0-32)*5/9')
    audit['pares_horas_consecutivas']=query_one(dst,'''SELECT COUNT(*) FROM red_horaria_limpia a JOIN red_horaria_limpia b
      ON b.substation_id=a.substation_id AND b.hora_idx=a.hora_idx+1''')
    for t in ['lecturas_medidores','telemetria_clima','red_horaria_limpia']:
        audit[t+'_rango_hora']=list(dst.execute(f'SELECT MIN(hora_idx),MAX(hora_idx) FROM {t}').fetchone())
    pd.read_sql_query('''SELECT zona, COUNT(*) grupos, SUM(n_lecturas) lecturas, SUM(sin_clima) sin_clima,
      COUNT(temperatura_c) temperatura_valida, SUM(CASE WHEN temperatura_c>30 THEN 1 ELSE 0 END) temperatura_mayor_30,
      SUM(CASE WHEN temperatura_max_c>30 THEN 1 ELSE 0 END) temperatura_max_mayor_30,
      MIN(temperatura_c) temp_min_media, MAX(temperatura_c) temp_max_media
      FROM red_horaria_limpia GROUP BY zona''',dst).to_csv(out/'08_cobertura_clima.csv',index=False)
    pd.read_sql_query('''SELECT substation_id,zona,capacidad_mw,anio_instalacion,COUNT(*) horas_observadas,
      SUM(n_lecturas) lecturas, AVG(n_lecturas) lecturas_media_hora, MAX(n_lecturas) lecturas_max_hora,
      SUM(n_consumos_validos) consumos_validos, MIN(consumo_kwh_observado) consumo_min_observado,
      AVG(consumo_kwh_observado) consumo_medio_observado, MAX(consumo_kwh_observado) consumo_max_observado,
      MAX(consumo_kwh_observado)/(1000.0*capacidad_mw) ratio_max_hipotetico_si_1h_y_cobertura_total
      FROM red_horaria_limpia GROUP BY substation_id,zona,capacidad_mw,anio_instalacion''',dst).to_csv(out/'09_diagnostico_subestaciones.csv',index=False)
    # El ratio anterior NO es una etiqueta. Solo comprueba orden de magnitud bajo supuestos no confirmados.
    diagnostics=['n_lecturas','n_clima','voltaje_v','corriente_a','factor_potencia','consumo_kwh_observado','consumo_kwh_medio','capacidad_mw','temperatura_c','temperatura_max_c']
    result=[]
    for c in diagnostics:
        cnt,lo,avg,hi=dst.execute(f'SELECT COUNT("{c}"),MIN("{c}"),AVG("{c}"),MAX("{c}") FROM red_horaria_limpia').fetchone()
        result.append(dict(variable=c,n_validos=cnt,min=lo,media=avg,max=hi))
    pd.DataFrame(result).to_csv(out/'10_rangos_horarios.csv',index=False)
    audit['rangos_horarios']=result
    return audit


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=root/'data'/'smart_grid_energy.db')
    parser.add_argument('--output-dir',type=Path,default=root/'resultados'/'smart_grid'/'etl')
    parser.add_argument('--chunk-size',type=int,default=100_000)
    args=parser.parse_args()
    if args.chunk_size<1: parser.error('--chunk-size debe ser positivo')
    source=args.input.resolve(strict=True)
    out=args.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    final=out/'smart_grid_limpio.db'
    if source==final or (final.exists() and source.samefile(final)):
        raise ValueError('La base original no puede ser la salida.')
    report={'origen':str(source),'tablas':{},'politicas':{
        'duplicados':'Primer rowid por ID; excluir conflictos de claves estructurales no nulas.',
        'centinelas':'-999 y 999999.9 a NULL; sin eliminación por IQR.',
        'zonas':'Normalización de texto; metadatos de subestación como referencia provisional, discrepancias auditadas; zona original conservada en lecturas limpias.',
        'rangos':'Voltaje, corriente, consumo y viento no negativos; FP magnitud 0..1; humedad 0..100; temperatura -90..60 C; capacidad >0; año 1800..2026.',
        'clima':'Media, mínimo y máximo de temperatura por zona/hora; media de humedad y viento; conteos de cobertura. Sin imputación ni relleno de horas.',
        'unidad_analisis':'Una fila por subestación y hora observada; promedios de variables eléctricas, suma de consumo observado y conteos válidos. No equivale necesariamente a carga total de subestación.',
        'industrial':'Norte_Industrial y Bajio_Manufactura como clasificación provisional; reportar separadas si procede.',
        'objetivo':'No existe etiqueta explícita en las tres tablas conocidas. No se generan clases ni se confirma sobrecarga física.',
        'ratio':'Diagnóstico hipotético: suma de kWh observados / (1000 * capacidad MW), solamente comparable si el intervalo es una hora y la cobertura es completa, sin doble conteo de energía.',
        'preprocesamiento':'Sin imputación, escalado, PCA, balanceo ni ruido adicional.'}}
    print('========== FASE 1: ETL SMART GRID ==========',flush=True)
    with tempfile.TemporaryDirectory(prefix='etl_',dir=out) as work:
        work=Path(work); tmp=work/final.name
        with closing(sqlite3.connect(source.as_uri()+'?mode=ro',uri=True)) as src,closing(sqlite3.connect(tmp)) as dst:
            for conn in (src,dst):
                conn.execute('PRAGMA temp_store=FILE'); conn.execute('PRAGMA cache_size=-65536')
            for table,(key,cols) in TABLES.items():
                existing={r[1] for r in src.execute(f'PRAGMA table_info("{table}")')}
                if not set(cols)<=existing: raise ValueError(f'Columnas faltantes en {table}: {set(cols)-existing}')
                report['tablas'][table]=clean_table(src,dst,table,args.chunk_size,work)
            report.update(integrate(dst,work))
            cols=[r[1] for r in dst.execute('PRAGMA table_info(red_horaria_limpia)')]
            counts=dst.execute('SELECT '+', '.join(f'SUM("{c}" IS NULL)' for c in cols)+' FROM red_horaria_limpia').fetchone()
            report['nulos_integrados']=dict(zip(cols,map(int,counts)))
            pd.read_sql_query('SELECT * FROM red_horaria_limpia ORDER BY substation_id,hora_idx LIMIT 10',dst).to_csv(work/'02_muestra_limpia.csv',index=False)
            dst.commit()
        summary=[]; missing=[]
        for table,st in report['tablas'].items():
            summary.append(dict(tabla=table,originales=st['filas_originales'],ids_unicos=st['ids_unicos'],repeticiones_adicionales=st['repeticiones_adicionales'],limpias=st['filas_limpias']))
            for c,n0 in st['nulos_originales'].items():
                n1=st['nulos_limpios'][c]
                missing.append(dict(tabla=table,variable=c,nulos_originales=n0,pct_original=100*n0/max(1,st['filas_originales']),nulos_limpios=n1,pct_limpio=100*n1/max(1,st['filas_limpias'])))
        pd.DataFrame(summary).to_csv(work/'04_resumen_filas.csv',index=False)
        pd.DataFrame(missing).to_csv(work/'05_resumen_nulos.csv',index=False)
        pd.DataFrame([dict(variable=k,nulos=v,porcentaje=100*v/report['filas_integradas']) for k,v in report['nulos_integrados'].items()]).to_csv(work/'06_nulos_integrados.csv',index=False)
        (work/'03_auditoria_etl.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        tmp.replace(final)
        for f in work.iterdir(): f.replace(out/f.name)
    print('\n========== RESULTADO FINAL ==========')
    print(pd.DataFrame(summary).to_string(index=False))
    for table,st in report['tablas'].items():
        print(f'{table}: conflictos excluidos={st["conflictos_excluidos"]:,}; IDs inválidos excluidos={st["ids_invalidos_excluidos"]:,}')
        print('  Valores inválidos:',st['valores_invalidos'])
        print('  Normalizaciones:',st['textos_normalizados'])
    for k,v in report.items():
        if k not in {'origen','tablas','politicas','rangos_horarios','nulos_integrados'}: print(f'{k}: {v:,}' if isinstance(v,int) else f'{k}: {v}')
    print('\nRangos del dataset horario:')
    print(pd.DataFrame(report['rangos_horarios']).to_string(index=False))
    print('\nDiagnóstico por subestación (ratio hipotético, NO etiqueta):')
    ratios=pd.read_csv(out/'09_diagnostico_subestaciones.csv')['ratio_max_hipotetico_si_1h_y_cobertura_total']
    print(ratios.describe().to_string())
    print('\nCobertura climática por zona:')
    print(pd.read_csv(out/'08_cobertura_clima.csv').to_string(index=False))
    print('Base de datos procesada:',final)
    print('Evidencias:',out)
    print('No se generaron etiquetas. Sin imputación, escalado, PCA, balanceo ni ruido adicional. Origen intacto.')


if __name__=='__main__':
    main()
