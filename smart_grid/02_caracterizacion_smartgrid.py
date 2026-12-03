"""Smart Grid: Fase 2. Caracterización y objetivo relativo a una hora.
No modifica el ETL. No identifica sobrecargas físicas. No entrena modelos.
Uso: python smart_grid/02_caracterizacion.py [--show] [--sample-size 150000]
"""
import argparse
import json
import sqlite3
from pathlib import Path
from contextlib import closing
import tempfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CLASSES = ['Nominal (0)', 'Elevada (1)', 'Crítica relativa (2)']
SPLITS = ['train', 'val', 'test']
PHYSICAL = ['voltaje_v', 'corriente_a', 'factor_potencia', 'temperatura_c']
FEATURES = PHYSICAL + ['consumo_kwh_medio', 'consumo_kwh_observado', 'n_lecturas', 'humedad_pct', 'velocidad_viento', 'capacidad_mw', 'anio_instalacion']
TABLE = 'red_horaria_limpia'


def read(c, sql, params=()):
    return pd.read_sql_query(sql, c, params=params)


def scalar(c, sql, params=()):
    return c.execute(sql, params).fetchone()[0]


def figure(out, n, name, title, draw, show):
    fig = draw()
    fig.suptitle(f'Figura {n}. {title}', fontsize=14, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(out / f'figura_{n:02d}_{name}.png', dpi=160, bbox_inches='tight')
    print(f'Figura {n}: {name}', flush=True)
    if show:
        plt.show()
    plt.close(fig)


def bar_frame(df, cols, labels, ylabel, xlabel='', horizontal=False):
    fig, ax = plt.subplots(figsize=(11, 5))
    df[cols].plot(kind='barh' if horizontal else 'bar', ax=ax, rot=0)
    ax.legend(labels)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.grid(axis='x' if horizontal else 'y', alpha=.25)
    return fig


def profiles(sample):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, col in zip(axes.flat, PHYSICAL):
        arrays = [sample.loc[sample.clase.eq(k), col].dropna().to_numpy() for k in range(3)]
        ax.boxplot(arrays, showfliers=False)
        ax.set_xticks([1, 2, 3], CLASSES, rotation=10)
        ax.set_title(col); ax.grid(alpha=.2)
    return fig


def heatmap(df, xlabel, ylabel, vmin=None, vmax=None, cmap='viridis'):
    fig, ax = plt.subplots(figsize=(max(7, .74*len(df.columns)), max(5, .55*len(df))))
    vals = df.to_numpy(dtype=float)
    im = ax.imshow(vals, vmin=vmin, vmax=vmax, cmap=cmap, aspect='auto')
    ax.set_xticks(range(len(df.columns)), df.columns, rotation=45, ha='right')
    ax.set_yticks(range(len(df)), df.index)
    for i in range(len(df)):
        for j in range(len(df.columns)):
            if np.isfinite(vals[i,j]):
                ax.text(j,i,f'{vals[i,j]:.2f}',ha='center',va='center',fontsize=8,
                        bbox={'facecolor':'white','alpha':.62,'edgecolor':'none','pad':.8})
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); fig.colorbar(im,ax=ax)
    return fig


def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--etl-dir', type=Path, default=root/'resultados'/'smart_grid'/'etl')
    ap.add_argument('--output-dir', type=Path, default=root/'resultados'/'smart_grid'/'caracterizacion')
    ap.add_argument('--sample-size', type=int, default=150000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--show', action='store_true')
    a = ap.parse_args()
    if a.sample_size < 1: ap.error('--sample-size debe ser positivo')
    etl = a.etl_dir.resolve(); src = (etl/'smart_grid_limpio.db').resolve(strict=True)
    out = a.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    final = out/'smart_grid_objetivo.db'
    if src == final or (final.exists() and src.samefile(final)):
        raise ValueError('La base de salida no puede ser la base ETL.')
    print('========== FASE 2: CARACTERIZACIÓN SMART GRID ==========', flush=True)
    # URI de solo lectura: incluso con ATTACH no se modifica el ETL.
    with tempfile.TemporaryDirectory(prefix='objetivo_', dir=out) as tmpdir:
        temp = Path(tmpdir)/final.name
        with closing(sqlite3.connect(temp, uri=True)) as c:
            c.execute('ATTACH DATABASE ? AS etl', (src.as_uri()+'?mode=ro',))
            c.execute('PRAGMA temp_store=FILE'); c.execute('PRAGMA cache_size=-65536')
            cols = {r[1] for r in c.execute(f'PRAGMA etl.table_info({TABLE})')}
            required = set(FEATURES + ['substation_id','hora_idx','zona','infraestructura_antigua','es_zona_industrial','temperatura_max_c'])
            if not required <= cols: raise ValueError(f'Columnas faltantes: {required-cols}')
            lo, hi, n = c.execute(f'SELECT MIN(hora_idx),MAX(hora_idx),COUNT(*) FROM etl.{TABLE}').fetchone()
            if not n or hi-lo < 10: raise ValueError('Periodo insuficiente para partición temporal.')
            # Cortes por extensión temporal, no por cantidad de filas.
            span = hi-lo+1; cut1 = lo+int(.70*span); cut2 = lo+int(.85*span)
            hist = read(c, f'SELECT consumo_kwh_medio FROM etl.{TABLE} WHERE hora_idx<? AND consumo_kwh_medio IS NOT NULL', (cut1,))['consumo_kwh_medio'].to_numpy(dtype=float)
            if len(hist)<10 or not np.isfinite(hist).all(): raise ValueError('Consumo histórico insuficiente o inválido.')
            p75,p90 = map(float,np.quantile(hist,[.75,.90]))
            if p75>=p90: raise ValueError('Percentiles coincidentes: revisar criterio de clases.')
            del hist
            print(f'Cortes de hora: train < {cut1}, val < {cut2}; P75={p75:.6f}, P90={p90:.6f} kWh/lectura observada',flush=True)
            c.executescript('''CREATE TABLE pares_objetivo (
                substation_id INTEGER NOT NULL, hora_idx INTEGER NOT NULL, hora_objetivo INTEGER NOT NULL,
                split TEXT NOT NULL, consumo_objetivo REAL NOT NULL, clase INTEGER NOT NULL,
                clase_actual INTEGER, temperatura_objetivo REAL, temperatura_max_objetivo REAL,
                zona TEXT, infraestructura_antigua INTEGER, es_zona_industrial INTEGER,
                UNIQUE(substation_id,hora_idx), CHECK(hora_objetivo=hora_idx+1), CHECK(clase IN (0,1,2)) );''')
            sql = f'''INSERT INTO pares_objetivo SELECT a.substation_id,a.hora_idx,b.hora_idx,
              CASE WHEN b.hora_idx<? THEN 'train' WHEN b.hora_idx<? THEN 'val' ELSE 'test' END,
              b.consumo_kwh_medio,
              CASE WHEN b.consumo_kwh_medio<=? THEN 0 WHEN b.consumo_kwh_medio<=? THEN 1 ELSE 2 END,
              CASE WHEN a.consumo_kwh_medio IS NULL THEN NULL WHEN a.consumo_kwh_medio<=? THEN 0 WHEN a.consumo_kwh_medio<=? THEN 1 ELSE 2 END,
              b.temperatura_c,b.temperatura_max_c,a.zona,a.infraestructura_antigua,a.es_zona_industrial
              FROM etl.{TABLE} a JOIN etl.{TABLE} b ON b.substation_id=a.substation_id AND b.hora_idx=a.hora_idx+1
              WHERE b.consumo_kwh_medio IS NOT NULL AND b.hora_idx NOT IN (?,?)'''
            print('Construyendo pares observados t → t+1; sin inventar horas...',flush=True)
            c.execute(sql,(cut1,cut2,p75,p90,p75,p90,cut1,cut2)); c.commit()
            c.execute('CREATE INDEX idx_pares_split ON pares_objetivo(split)')
            pairs = scalar(c,'SELECT COUNT(*) FROM pares_objetivo')
            all_pairs = scalar(c,f'SELECT COUNT(*) FROM etl.{TABLE} a JOIN etl.{TABLE} b ON b.substation_id=a.substation_id AND b.hora_idx=a.hora_idx+1')
            boundary = scalar(c,f'SELECT COUNT(*) FROM etl.{TABLE} a JOIN etl.{TABLE} b ON b.substation_id=a.substation_id AND b.hora_idx=a.hora_idx+1 WHERE b.hora_idx IN (?,?)',(cut1,cut2))
            missing_target = all_pairs - pairs - boundary
            if missing_target < 0: raise RuntimeError('Conteo inconsistente de pares.')
            counts = read(c,'SELECT split,clase,COUNT(*) n,MIN(hora_idx) hora_min,MAX(hora_objetivo) hora_objetivo_max FROM pares_objetivo GROUP BY split,clase')
            if len(counts)!=9: raise ValueError('Alguna partición no contiene las tres clases.')
            counts['porcentaje'] = 100*counts.n/counts.groupby('split').n.transform('sum')
            counts.to_csv(out/'01_clases_por_particion.csv',index=False)
            # Diagnóstico descriptivo de cobertura y posibles centinelas; no altera datos.
            climate = read(c,f'''SELECT zona,COUNT(*) horas,COUNT(temperatura_c) temp_validas,
              SUM(CASE WHEN temperatura_c>30 THEN 1 ELSE 0 END) media_mayor_30,
              SUM(CASE WHEN temperatura_max_c>30 THEN 1 ELSE 0 END) max_mayor_30,
              SUM(CASE WHEN temperatura_c>? THEN 1 ELSE 0 END) media_mayor_120F,
              SUM(CASE WHEN temperatura_max_c>? THEN 1 ELSE 0 END) max_mayor_120F,
              SUM(CASE WHEN temperatura_c=-50 THEN 1 ELSE 0 END) media_igual_menos50,
              MIN(temperatura_c) minimo_media,MAX(temperatura_c) maximo_media
              FROM etl.{TABLE} GROUP BY zona''',((120-32)*5/9,)*2)
            climate.to_csv(out/'02_cobertura_temperatura.csv',index=False)
            raw_cold = read(c,'''SELECT temperatura_c,COUNT(*) n FROM etl.telemetria_clima WHERE temperatura_c<=-40 GROUP BY temperatura_c ORDER BY temperatura_c''')
            raw_cold.to_csv(out/'03_temperaturas_extremas.csv',index=False)
            heat = read(c,'''SELECT split,zona,clase,COUNT(*) n,
              SUM(CASE WHEN temperatura_objetivo>30 THEN 1 ELSE 0 END) objetivo_media_mayor30,
              SUM(CASE WHEN temperatura_max_objetivo>30 THEN 1 ELSE 0 END) objetivo_max_mayor30,
              SUM(CASE WHEN temperatura_objetivo>? THEN 1 ELSE 0 END) objetivo_media_mayor120F,
              SUM(CASE WHEN temperatura_max_objetivo>? THEN 1 ELSE 0 END) objetivo_max_mayor120F,
              SUM(CASE WHEN temperatura_objetivo IS NULL THEN 1 ELSE 0 END) objetivo_temp_faltante
              FROM pares_objetivo WHERE es_zona_industrial=1 GROUP BY split,zona,clase''',((120-32)*5/9,)*2)
            heat.to_csv(out/'04_objetivos_industriales_temperatura.csv',index=False)
            infra = read(c,'''SELECT split,infraestructura_antigua,COUNT(*) n,SUM(clase=2) criticas,
              100.0*AVG(clase=2) tasa_critica_pct,COUNT(DISTINCT substation_id) subestaciones
              FROM pares_objetivo WHERE infraestructura_antigua IS NOT NULL GROUP BY split,infraestructura_antigua''')
            infra.to_csv(out/'05_infraestructura.csv',index=False)
            transition = read(c,'''SELECT split,clase_actual,clase,COUNT(*) n FROM pares_objetivo
              WHERE clase_actual IS NOT NULL GROUP BY split,clase_actual,clase''')
            transition['porcentaje_fila']=100*transition.n/transition.groupby(['split','clase_actual']).n.transform('sum')
            transition.to_csv(out/'06_transiciones.csv',index=False)
            # Muestreo uniforme sin reemplazo y reproducible SOLO en entrenamiento.
            ids = read(c,"SELECT rowid rid FROM pares_objetivo WHERE split='train' ORDER BY rowid").rid.to_numpy()
            rng = np.random.default_rng(a.seed)
            chosen = rng.choice(ids, min(len(ids),a.sample_size),replace=False)
            c.execute('CREATE TEMP TABLE muestra_ids(rid INTEGER PRIMARY KEY)')
            c.executemany('INSERT INTO muestra_ids VALUES (?)',((int(x),) for x in chosen)); del ids,chosen
            fields = ','.join('a."'+v+'"' for v in FEATURES)
            sample = read(c,f'''SELECT p.substation_id,p.hora_idx,p.clase,p.clase_actual,p.consumo_objetivo,{fields}
              FROM muestra_ids m JOIN pares_objetivo p ON p.rowid=m.rid
              JOIN etl.{TABLE} a ON a.substation_id=p.substation_id AND a.hora_idx=p.hora_idx''')
            if sample.empty: raise RuntimeError('Muestra vacía.')
            stats = sample[FEATURES+['consumo_objetivo']].describe().T
            stats.to_csv(out/'07_estadisticas_train.csv')
            corr = sample[FEATURES+['clase']].corr(method='spearman')
            corr.to_csv(out/'08_correlacion_train.csv')
            prof = sample.groupby('clase')[PHYSICAL+['consumo_kwh_medio','consumo_objetivo']].agg(['mean','median','count'])
            prof.to_csv(out/'09_perfil_clases_train.csv')
            period = read(c,'''SELECT hora_idx%24 indice_mod24,AVG(consumo_objetivo) consumo_futuro_medio,COUNT(*) n
              FROM pares_objetivo WHERE split='train' GROUP BY hora_idx%24 ORDER BY indice_mod24''')
            period.to_csv(out/'10_perfil_indice_mod24_train.csv',index=False)
            # Mantener el origen temporal explícito; mod24 no implica hora local conocida.
            report = dict(unidad='subestación y hora observada; pronóstico de t+1',proxy='consumo_kwh_medio de lecturas observadas, no carga total ni sobrecarga física',
                          p75=p75,p90=p90,regla='0: <=p75; 1: >p75 y <=p90; 2: >p90',
                          referencia_percentiles='Todas las horas observadas con consumo válido del periodo train, sin usar val/test',
                          hora_min=int(lo),hora_max=int(hi),cut_train_exclusive=int(cut1),cut_val_exclusive=int(cut2),
                          filas_etl=int(n),pares_consecutivos=int(all_pairs),pares_utiles=int(pairs),pares_cruce_cortes_excluidos=int(boundary),
                          pares_sin_objetivo_fuera_de_cortes=int(missing_target),muestra_train=int(len(sample)),seed=a.seed,
                          origen_etl=str(src),tabla_objetivo='pares_objetivo',clave=['substation_id','hora_idx'],
                          columnas_no_predictoras=['hora_objetivo','consumo_objetivo','clase','temperatura_objetivo','temperatura_max_objetivo','split'],
                          limitaciones=['Umbrales relativos globales, no criterios físicos de seguridad.','No se conocen duración exacta ni cobertura de medidores.','La temperatura de t+1 es solo contexto de evaluación, nunca predictor.','Temperaturas de -50 C auditadas, conservadas sin evidencia suficiente de error.','No se imputó, escaló, aplicó PCA ni entrenó.'])
            c.execute('CREATE TABLE configuracion (json TEXT NOT NULL)')
            c.execute('INSERT INTO configuracion VALUES (?)',(json.dumps(report,ensure_ascii=False),)); c.commit()
        temp.replace(final)
    (out/'11_definicion_objetivo.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Generando figuras 43 a 52...',flush=True)
    etl_rows=pd.read_csv(etl/'04_resumen_filas.csv').set_index('tabla')
    etl_nulls=pd.read_csv(etl/'05_resumen_nulos.csv')
    etl_nulls=etl_nulls.loc[(etl_nulls.pct_original>0)|(etl_nulls.pct_limpio>0)].copy()
    etl_nulls['campo']=etl_nulls.tabla+' / '+etl_nulls.variable
    etl_nulls=etl_nulls.set_index('campo')
    figure(out,43,'registros_etl','Registros originales y limpios',lambda:bar_frame(etl_rows,['originales','limpias'],['Originales','Limpios'],'Registros'),a.show)
    figure(out,44,'nulos_etl','Valores faltantes antes y después del ETL',lambda:bar_frame(etl_nulls,['pct_original','pct_limpio'],['Original','Limpio'],'Variable','Porcentaje (%)',True),a.show)
    def consumption_plot():
        f,ax=plt.subplots(figsize=(10,5)); ax.hist(sample.consumo_objetivo,bins=65,alpha=.8)
        ax.axvline(p75,ls='--',label=f'P75 = {p75:.2f}'); ax.axvline(p90,ls=':',label=f'P90 = {p90:.2f}')
        ax.set(xlabel='Consumo medio observado en t+1 (kWh/lectura)',ylabel='Frecuencia'); ax.legend(); return f
    figure(out,45,'consumo_objetivo','Consumo objetivo y umbrales relativos (muestra train)',consumption_plot,a.show)
    count_plot=counts.pivot(index='split',columns='clase',values='porcentaje').reindex(SPLITS)
    def class_plot():
        f,ax=plt.subplots(figsize=(9,5)); count_plot.plot(kind='bar',stacked=True,ax=ax,rot=0); ax.legend(CLASSES); ax.set_ylabel('Pares horarios (%)'); ax.set_xlabel('Partición temporal'); return f
    figure(out,46,'clases','Distribución del objetivo relativo por partición',class_plot,a.show)
    figure(out,47,'variables_fisicas','Variables físicas actuales según clase futura (train; atípicos ocultos)',lambda:profiles(sample),a.show)
    figure(out,48,'correlacion','Correlación de Spearman (muestra train)',lambda:heatmap(corr,'','',-1,1,'coolwarm'),a.show)
    t=transition.loc[transition.split.eq('train')].pivot(index='clase_actual',columns='clase',values='porcentaje_fila').reindex(index=range(3),columns=range(3)).fillna(0)
    t.index=CLASSES;t.columns=CLASSES
    figure(out,49,'transiciones','Transiciones observadas de t a t+1 (train, % por fila)',lambda:heatmap(t,'Clase futura','Clase actual',0,100),a.show)
    hot=heat.groupby('split')[['objetivo_media_mayor30','objetivo_max_mayor30','objetivo_media_mayor120F','objetivo_max_mayor120F']].sum().reindex(SPLITS)
    figure(out,50,'temperatura_industrial','Pares industriales según temperatura del objetivo',lambda:bar_frame(hot,list(hot.columns),['Media >30°C','Máxima >30°C','Media >120°F','Máxima >120°F'],'Pares'),a.show)
    iv=infra.pivot(index='split',columns='infraestructura_antigua',values='tasa_critica_pct').reindex(SPLITS)
    def infra_plot():
        f,ax=plt.subplots(figsize=(9,5)); iv.rename(columns={0:'Moderna',1:'Anterior a 2005'}).plot(kind='bar',ax=ax,rot=0); ax.set_ylabel('Clase 2 relativa (%)'); ax.grid(axis='y',alpha=.25); return f
    figure(out,51,'infraestructura','Frecuencia de carga crítica relativa por infraestructura',infra_plot,a.show)
    def period_plot():
        f,ax=plt.subplots(figsize=(11,5)); ax.plot(period.indice_mod24,period.consumo_futuro_medio,marker='o'); ax.set(xlabel='Índice de hora módulo 24 (origen civil desconocido)',ylabel='Consumo medio futuro (kWh/lectura)'); ax.set_xticks(range(24)); ax.grid(alpha=.25); return f
    figure(out,52,'perfil_horario','Perfil de consumo por índice horario (train)',period_plot,a.show)
    print('\n========== RESULTADO FINAL: SMART GRID ==========',flush=True)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print('\nClases por partición:\n'+counts.to_string(index=False))
    print('\nCobertura climática completa:\n'+climate.to_string(index=False))
    print('\nTemperaturas crudas limpias <= -40 °C (auditoría):\n'+raw_cold.to_string(index=False))
    print('\nTemperatura industrial por clase futura:\n'+heat.to_string(index=False))
    print('\nInfraestructura por partición:\n'+infra.to_string(index=False))
    print('\nTransiciones train:\n'+transition.loc[transition.split.eq('train')].to_string(index=False))
    print('\nEstadísticas train:\n'+stats.to_string())
    print('\nCorrelaciones con clase futura (train):\n'+corr['clase'].to_string())
    print('Base de etiquetas derivadas:',final)
    print('No se modificó SQLite de ETL ni se entrenó ningún modelo.')


if __name__=='__main__':
    main()
