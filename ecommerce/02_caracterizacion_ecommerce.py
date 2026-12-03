"""EDA E-commerce. Figuras 21-30; sin imputar, escalar, aplicar PCA ni entrenar.
Uso: python ecommerce/02_caracterizacion.py [--show] [--sample-size 150000]
Dependencias: numpy, pandas, matplotlib, seaborn.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
TABLE = 'usuarios_limpios'
TARGET = 'riesgo_abandono'
LABELS = ['Bajo (0)', 'Medio (1)', 'Alto (2)']
COLORS = ['#39936c', '#d9a32f', '#d45645']
KEY = ['tasa_rebote', 'duracion_promedio_sesion', 'dias_envio_promedio', 'tasa_devoluciones']
NAMES = {'tasa_rebote':'Tasa de rebote', 'duracion_promedio_sesion':'Duración media (s)',
         'dias_envio_promedio':'Días de envío medios', 'tasa_devoluciones':'Tasa de devoluciones',
         'total_sesiones':'Sesiones', 'total_compras':'Compras', 'gasto_total_observado':'Gasto observado',
         'ticket_promedio':'Ticket medio', 'calificacion_promedio':'Calificación media',
         'promedio_paginas_vistas':'Páginas medias', 'edad':'Edad', 'suscripcion_prime':'Suscripción Prime'}
NUM = ['edad','suscripcion_prime','total_sesiones','duracion_promedio_sesion','promedio_paginas_vistas',
       'tasa_rebote','cantidad_os_distintos','total_compras','gasto_total_observado','ticket_promedio',
       'dias_envio_promedio','tasa_devoluciones','calificacion_promedio','sin_sesiones','sin_compras']
CATS = ['canal_adquisicion','dispositivo_os_principal','suscripcion_prime','sin_sesiones','sin_compras']


def save(fig, out, n, name, title, show):
    fig.suptitle(f'Figura {n}. {title}', fontsize=15, fontweight='bold')
    fig.tight_layout(rect=(0,0,1,.95))
    fig.savefig(out/f'figura_{n:02d}_{name}.png', dpi=180, bbox_inches='tight')
    print(f'Figura {n}: {name}', flush=True)
    if show:
        plt.show()
    plt.close(fig)


def category(conn, col):
    d = pd.read_sql_query(f'''SELECT COALESCE(CAST("{col}" AS TEXT),'Desconocido') AS grupo,
        {TARGET} AS clase, COUNT(*) AS n FROM {TABLE} GROUP BY 1,2''',conn)
    p = d.pivot(index='grupo',columns='clase',values='n').reindex(columns=[0,1,2]).fillna(0).astype(int)
    p.columns = ['clase_0','clase_1','clase_2']
    p['total'] = p.sum(axis=1)
    for c in range(3):
        p[f'pct_clase_{c}'] = 100*p[f'clase_{c}']/p.total
    return p.reset_index()


def stacked(ax, d):
    bottom = np.zeros(len(d))
    for c in range(3):
        vals = d[f'pct_clase_{c}'].to_numpy()
        ax.bar(d.grupo.astype(str),vals,bottom=bottom,color=COLORS[c],label=LABELS[c])
        bottom += vals
    ax.set_ylim(0,100); ax.set_ylabel('Usuarios del grupo (%)'); ax.tick_params(axis='x',rotation=25)
    ax.legend(fontsize=8)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--etl-dir',type=Path,default=ROOT/'resultados/ecommerce/etl')
    p.add_argument('--output-dir',type=Path,default=ROOT/'resultados/ecommerce/caracterizacion')
    p.add_argument('--sample-size',type=int,default=150000)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--show',action='store_true')
    a=p.parse_args()
    if a.sample_size<=0: p.error('--sample-size debe ser positivo')
    etl=a.etl_dir.resolve(); out=a.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    path=(etl/'ecommerce_limpio.db').resolve(strict=True)
    sns.set_theme(style='whitegrid',palette=COLORS)
    print('========== FASE 2: CARACTERIZACIÓN E-COMMERCE ==========',flush=True)
    rows=pd.read_csv(etl/'04_resumen_filas.csv')
    missing=pd.read_csv(etl/'05_resumen_nulos.csv')
    integrated=pd.read_csv(etl/'06_nulos_integrados.csv')
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as conn:
        cols={r[1] for r in conn.execute(f'PRAGMA table_info({TABLE})')}
        required=set(NUM+CATS+[TARGET,'user_id'])
        if not required<=cols: raise ValueError(f'Columnas faltantes: {required-cols}')
        total,unique=conn.execute(f'SELECT COUNT(*),COUNT(DISTINCT user_id) FROM {TABLE}').fetchone()
        if not total or total!=unique: raise ValueError('Se requiere una fila por usuario.')
        ids=pd.read_sql_query(f'SELECT user_id FROM {TABLE} ORDER BY user_id',conn).user_id.to_numpy()
        chosen=np.sort(np.random.default_rng(a.seed).choice(ids,size=min(a.sample_size,total),replace=False))
        # TEMP en conexión de solo lectura: no modifica el archivo SQLite.
        conn.execute('CREATE TEMP TABLE sample_ids (user_id INTEGER PRIMARY KEY)')
        conn.executemany('INSERT INTO sample_ids VALUES (?)',((int(x),) for x in chosen))
        sample=pd.read_sql_query(f'SELECT u.* FROM sample_ids s JOIN {TABLE} u USING(user_id) ORDER BY u.user_id',conn)
        classes=pd.read_sql_query(f'SELECT {TARGET} AS clase, COUNT(*) AS n FROM {TABLE} GROUP BY 1 ORDER BY 1',conn)
        if set(classes.clase)!={0,1,2}: raise ValueError('Se esperaban las tres clases 0, 1 y 2.')
        classes['porcentaje']=100*classes.n/total
        if int(classes.n.sum())!=total: raise ValueError('Conteos inconsistentes')
        if int(rows.loc[rows.tabla.eq('usuarios'),'limpias'].iloc[0])!=total: raise ValueError('Evidencias ETL de otra ejecución')
        cats={c:category(conn,c) for c in CATS}
        # Medias exactas, con denominadores válidos y faltantes por clase.
        sql=', '.join(f'COUNT("{c}") AS "{c}__n", AVG("{c}") AS "{c}__media"' for c in NUM)
        wide=pd.read_sql_query(f'SELECT {TARGET} AS clase, COUNT(*) AS n_clase, {sql} FROM {TABLE} GROUP BY 1 ORDER BY 1',conn)
        profiles=[]
        for _,r in wide.iterrows():
            for c in NUM:
                n=int(r[c+'__n']); size=int(r.n_clase)
                profiles.append(dict(clase=int(r.clase),variable=c,n_clase=size,n_validos=n,n_faltantes=size-n,pct_faltantes=100*(size-n)/size,media=r[c+'__media']))
        profile=pd.DataFrame(profiles)
        # Tabla exacta de actividad, incluyendo ausencia real de sesiones/compras.
        activity=pd.read_sql_query(f'''SELECT sin_sesiones, sin_compras, {TARGET} AS clase, COUNT(*) AS n
            FROM {TABLE} GROUP BY 1,2,3 ORDER BY 1,2,3''',conn)
    print(f'Total: {total:,} | Muestra: {len(sample):,}',flush=True)
    if len(sample)!=len(chosen): raise RuntimeError('Muestra incompleta')
    for c in NUM: sample[c]=pd.to_numeric(sample[c],errors='raise')
    # No modificar los datos: log1p solo para visualización de montos.
    stats=sample[NUM].describe().T
    iqr=stats['75%']-stats['25%']
    stats['atipicos_iqr_muestra']=((sample[NUM]<stats['25%']-1.5*iqr)|(sample[NUM]>stats['75%']+1.5*iqr)).sum()
    stats['nulos_muestra']=sample[NUM].isna().sum()
    corr=sample[NUM+[TARGET]].corr(method='spearman')
    sample_profile=sample.groupby(TARGET)[NUM].agg(['count','mean','median','std'])
    classes.to_csv(out/'distribucion_clases.csv',index=False)
    stats.to_csv(out/'estadisticas_numericas_muestra.csv',index_label='variable')
    corr.to_csv(out/'correlacion_spearman_muestra.csv')
    sample_profile.to_csv(out/'perfil_muestra_por_clase.csv')
    profile.to_csv(out/'perfil_exacto_por_clase.csv',index=False)
    activity.to_csv(out/'actividad_por_clase.csv',index=False)
    for c,d in cats.items(): d.to_csv(out/f'clases_por_{c}.csv',index=False)
    # Comparaciones descriptivas de clase 1 frente a 0 y 2, sin afirmar transición temporal.
    compare=[]
    for c in KEY:
        for ref in [0,2]:
            x=sample.loc[sample[TARGET].eq(1),c].dropna(); y=sample.loc[sample[TARGET].eq(ref),c].dropna()
            denom=np.sqrt(((len(x)-1)*x.var()+(len(y)-1)*y.var())/(len(x)+len(y)-2)) if len(x)>1 and len(y)>1 else np.nan
            compare.append(dict(variable=c,comparacion=f'1_vs_{ref}',n_clase_1=len(x),n_referencia=len(y),media_clase_1=x.mean(),media_referencia=y.mean(),d_cohen=(x.mean()-y.mean())/denom if denom>0 else np.nan))
    compare=pd.DataFrame(compare); compare.to_csv(out/'contrastes_riesgo_medio_muestra.csv',index=False)
    print('Generando figuras 21 a 30...',flush=True)
    fig,ax=plt.subplots(figsize=(9,5)); x=np.arange(len(rows)); w=.35
    ax.bar(x-w/2,rows.originales,w,label='Originales',color='#397db5'); ax.bar(x+w/2,rows.limpias,w,label='Limpias',color='#39936c')
    ax.set_xticks(x,rows.tabla); ax.set_ylabel('Registros'); ax.ticklabel_format(axis='y',style='plain'); ax.legend()
    save(fig,out,21,'registros_etl','Registros antes y después del ETL',a.show)
    d=missing.loc[(missing.pct_original>0)|(missing.pct_limpio>0)].copy(); d['nombre']=d.tabla+' / '+d.variable
    fig,ax=plt.subplots(figsize=(11,max(4,.45*len(d)+2))); x=np.arange(len(d)); ax.barh(x-.18,d.pct_original,.35,label='Original',color='#397db5'); ax.barh(x+.18,d.pct_limpio,.35,label='Limpio',color='#d97706'); ax.set_yticks(x,d.nombre); ax.set_xlabel('Nulos (%)'); ax.legend(); ax.invert_yaxis()
    save(fig,out,22,'nulos_etl','Valores faltantes antes y después del ETL',a.show)
    fig,ax=plt.subplots(figsize=(8,5)); bars=ax.bar(LABELS,classes.n,color=COLORS); ax.bar_label(bars,labels=[f'{n:,}\n({v:.2f}%)' for n,v in zip(classes.n,classes.porcentaje)],padding=4); ax.set_ylim(0,max(classes.n)*1.23); ax.set_ylabel('Usuarios')
    save(fig,out,23,'clases','Distribución de las clases de abandono (base completa)',a.show)
    fig,ax=plt.subplots(figsize=(10,7)); d=integrated.loc[integrated.nulos.gt(0)].sort_values('porcentaje'); ax.barh(d.variable,d.porcentaje,color='#397db5'); ax.set_xlabel('Nulos (%)'); ax.set_title('Incluye medias/tasas indefinidas por falta de actividad',fontsize=10)
    save(fig,out,24,'nulos_integrados','Valores faltantes del dataset integrado',a.show)
    fig,axes=plt.subplots(2,2,figsize=(12,8));
    for ax,c in zip(axes.flat,KEY):
        data=[sample.loc[sample[TARGET].eq(i),c].dropna().to_numpy() for i in range(3)]
        b=ax.boxplot(data,showfliers=False,patch_artist=True); ax.set_xticks([1,2,3],LABELS)
        for patch,color in zip(b['boxes'],COLORS): patch.set_facecolor(color); patch.set_alpha(.65)
        ax.set_title(NAMES[c]); ax.set_ylabel('Fracción 0–1' if c.startswith('tasa_') else 'Valor'); ax.set_xlabel('n válidos: '+', '.join(f'{len(v):,}' for v in data),fontsize=9)
    save(fig,out,25,'variables_riesgo','Navegación y logística por clase (muestra; atípicos ocultos)',a.show)
    fig,ax=plt.subplots(figsize=(13,11)); sns.heatmap(corr,ax=ax,cmap='RdBu_r',vmin=-1,vmax=1,center=0,annot=True,fmt='.2f',annot_kws={'size':8},square=True); ax.tick_params(axis='x',rotation=65); ax.tick_params(axis='y',rotation=0)
    save(fig,out,26,'correlacion','Correlación de Spearman (muestra)',a.show)
    fig,ax=plt.subplots(figsize=(10,5)); stacked(ax,cats['canal_adquisicion']); ax.set_xlabel('Canal de adquisición');
    save(fig,out,27,'canal_adquisicion','Distribución de riesgo por canal (base completa)',a.show)
    fig,axes=plt.subplots(1,3,figsize=(13,5));
    for ax,c,t in zip(axes,['sin_sesiones','sin_compras','suscripcion_prime'],['Sin sesiones','Sin compras','Suscripción Prime']):
        d=cats[c].copy(); d['grupo']=d.grupo.replace({'0':'No','1':'Sí'}); stacked(ax,d); ax.set_title(t)
    save(fig,out,28,'actividad_prime','Riesgo según actividad y suscripción (base completa)',a.show)
    fig,axes=plt.subplots(2,2,figsize=(12,8));
    for ax,c in zip(axes.flat,['total_sesiones','total_compras','gasto_total_observado','ticket_promedio']):
        data=[sample.loc[sample[TARGET].eq(i),c].dropna().to_numpy() for i in range(3)]; monetary=c in ['gasto_total_observado','ticket_promedio']; data=[np.log1p(v) for v in data] if monetary else data
        b=ax.boxplot(data,showfliers=False,patch_artist=True); ax.set_xticks([1,2,3],LABELS)
        for patch,color in zip(b['boxes'],COLORS): patch.set_facecolor(color); patch.set_alpha(.65)
        ax.set_title(NAMES[c]); ax.set_ylabel('log(1 + importe)' if monetary else 'Cantidad'); ax.set_xlabel('n válidos: '+', '.join(f'{len(v):,}' for v in data),fontsize=9)
    save(fig,out,29,'compras_actividad','Perfil de compras y sesiones (muestra; atípicos ocultos)',a.show)
    fig,ax=plt.subplots(figsize=(9,5)); d=compare.pivot(index='variable',columns='comparacion',values='d_cohen').reindex(KEY); d.index=[NAMES[c] for c in d.index]; d.plot.barh(ax=ax,color=['#397db5','#d97706']); ax.axvline(0,color='gray'); ax.set_xlabel('Diferencia estandarizada de medias (d de Cohen)'); ax.legend(title='Clase media vs. referencia'); ax.invert_yaxis()
    save(fig,out,30,'contrastes_riesgo_medio','Contrastes exploratorios de la clase 1 (muestra)',a.show)
    summary={'filas_totales':total,'muestra':len(sample),'semilla':a.seed,'clases':classes.to_dict('records'), 'figuras':list(range(21,31)), 'notas':['Muestra aleatoria sin reemplazo; conteos, perfiles medios y canales sobre toda la base.', 'Promedios y tasas excluyen nulos; ausencia de actividad no equivale a tasa cero.', 'Sin fechas no se demuestra transición de clase 1 a 2. Falsos negativos por canal requieren predicciones de prueba.', 'PCA y preprocesamiento ajustados únicamente en entrenamiento se reservan para fase 3.', 'EDA de toda la base: evaluación posterior no completamente ciega a decisiones exploratorias.']}
    (out/'resumen_caracterizacion.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n========== RESULTADO FINAL ==========')
    print(f'Usuarios: {total:,} | Muestra: {len(sample):,}')
    print('\nClases exactas:\n'+classes.to_string(index=False))
    print('\nNulos integrados:\n'+integrated.loc[integrated.nulos.gt(0)].to_string(index=False))
    print('\nEstadísticas de muestra:\n'+stats[['count','mean','std','min','50%','max','atipicos_iqr_muestra']].round(4).to_string())
    print('\nPerfil exacto de variables clave (media y n válido):\n'+profile.loc[profile.variable.isin(KEY)].round(4).to_string(index=False))
    print('\nRiesgo por canal (no son falsos negativos):\n'+cats['canal_adquisicion'].round(3).to_string(index=False))
    print('\nContrastes exploratorios clase 1:\n'+compare.round(4).to_string(index=False))
    print('\nActividad por clase:\n'+activity.to_string(index=False))
    print(f'Figuras 21 a 30 y CSV: {out}')
    print('Sin imputación, PCA, balanceo ni entrenamiento. La base SQLite permanece intacta.')


if __name__=='__main__':
    main()
