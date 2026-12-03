"""Fase 2: caracterización descriptiva de Fintech (sin entrenar ni imputar).
Ejecutar desde la raíz: python fintech/02_caracterizacion.py [--show]
Dependencias: pandas, numpy, matplotlib. Python 3.12 recomendado.
"""
from pathlib import Path
import argparse
import sqlite3
import json
from contextlib import closing
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
ETL = ROOT / 'resultados' / 'fintech' / 'etl'
OUT = ROOT / 'resultados' / 'fintech' / 'caracterizacion'
TABLE = 'transacciones_limpias'
NUM = ['edad','ingreso_anual','score_buro','antiguedad_meses','monto','monto_log',
       'intentos_pin','riesgo_historico','hora','dia_semana','es_madrugada','es_fin_semana']
CAT = ['moneda','dispositivo','segmento','categoria_mcc','pais']
COLS = ['tx_id','is_fraud'] + NUM + CAT
BLUE, RED = '#3078b8', '#d65a4a'


def sample_rows(conn, n, chunk, seed):
    total = conn.execute(f'SELECT COUNT(*) FROM {TABLE}').fetchone()[0]
    if not total:
        raise ValueError('La tabla procesada está vacía.')
    # Posiciones aleatorias sin reemplazo; no requiere cargar toda la tabla.
    pos = np.sort(np.random.default_rng(seed).choice(total, size=min(n,total), replace=False))
    pieces = []
    offset = 0
    query = f'SELECT {", ".join(COLS)} FROM {TABLE} ORDER BY tx_id'
    for frame in pd.read_sql_query(query, conn, chunksize=chunk):
        end = offset + len(frame)
        a, b = np.searchsorted(pos, [offset, end])
        if b > a:
            pieces.append(frame.iloc[pos[a:b]-offset].copy())
        offset = end
    sample = pd.concat(pieces, ignore_index=True)
    if len(sample) != len(pos):
        raise RuntimeError('El tamaño de la muestra no coincide con el solicitado.')
    for col in NUM + ['is_fraud']:
        sample[col] = pd.to_numeric(sample[col], errors='coerce').replace([np.inf,-np.inf],np.nan)
    return sample, total


def grouped(conn, expression, where='1=1'):
    # expression y where proceden exclusivamente de constantes internas.
    q = f'''SELECT {expression} AS grupo, COUNT(*) AS n,
            SUM(CASE WHEN is_fraud=1 THEN 1 ELSE 0 END) AS fraudes
            FROM {TABLE} WHERE {where} GROUP BY 1'''
    df = pd.read_sql_query(q, conn)
    df['tasa_pct'] = 100*df.fraudes/df.n
    return df


def describe(sample):
    stats = sample[NUM].describe(percentiles=[.01,.25,.5,.75,.95,.99]).T
    stats['nulos_muestra'] = sample[NUM].isna().sum()
    stats['iqr'] = stats['75%'] - stats['25%']
    stats['limite_iqr_inf'] = stats['25%'] - 1.5*stats['iqr']
    stats['limite_iqr_sup'] = stats['75%'] + 1.5*stats['iqr']
    stats['atipicos_iqr_muestra'] = [int(((sample[c]<stats.loc[c,'limite_iqr_inf']) | (sample[c]>stats.loc[c,'limite_iqr_sup'])).sum()) for c in NUM]
    return stats


def plot_rate(ax, df, label, baseline, vertical=False):
    df = df.copy()
    if df.empty:
        ax.text(.5,.5,'Sin observaciones válidas',ha='center',va='center',transform=ax.transAxes)
        return
    names = df.grupo.astype(str)
    if vertical:
        ax.bar(names,df.tasa_pct,color=BLUE)
        ax.axhline(baseline,ls='--',color=RED,label='Tasa global')
        ax.set_ylabel('Fraude observado (%)'); ax.set_xlabel(label)
        ax.tick_params(axis='x',rotation=35)
    else:
        y = np.arange(len(df))
        ax.barh(y,df.tasa_pct,color=BLUE)
        ax.set_yticks(y,labels=names); ax.invert_yaxis()
        ax.axvline(baseline,ls='--',color=RED,label='Tasa global')
        ax.set_xlabel('Fraude observado (%)'); ax.set_ylabel(label)
    ax.legend(loc='best',fontsize=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--etl-dir',type=Path,default=ETL)
    parser.add_argument('--output-dir',type=Path,default=OUT)
    parser.add_argument('--sample-size',type=int,default=150_000)
    parser.add_argument('--chunk-size',type=int,default=100_000)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--show',action='store_true',help='Abrir cada gráfica en una ventana además de guardarla.')
    args=parser.parse_args()
    if args.sample_size<1 or args.chunk_size<1:
        parser.error('Los tamaños deben ser positivos.')
    if not args.show:
        plt.switch_backend('Agg')
    out=args.output_dir; out.mkdir(parents=True,exist_ok=True)
    etl=args.etl_dir
    path=(etl/'fintech_limpio.db').resolve(strict=True)
    filas=pd.read_csv(etl/'04_resumen_filas.csv')
    nulos=pd.read_csv(etl/'05_resumen_nulos.csv')
    nulos_final=pd.read_csv(etl/'06_nulos_integrados.csv')
    with (etl/'03_auditoria_etl.json').open(encoding='utf-8') as f:
        audit=json.load(f)
    print('========== FASE 2: CARACTERIZACIÓN FINTECH ==========',flush=True)
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as conn:
        conn.execute('PRAGMA temp_store=FILE')
        print('Extrayendo muestra aleatoria sin reemplazo...',flush=True)
        sample,total=sample_rows(conn,args.sample_size,args.chunk_size,args.seed)
        print(f'Total: {total:,} | Muestra: {len(sample):,}',flush=True)
        classes=grouped(conn,'is_fraud')
        baseline=100*classes.loc[classes.grupo.eq(1),'n'].sum()/total
        print('Calculando tasas exactas sobre toda la base...',flush=True)
        hour=grouped(conn,'CAST(hora AS INTEGER)','hora IS NOT NULL').sort_values('grupo')
        mcc=grouped(conn,"COALESCE(categoria_mcc, 'Desconocido')").sort_values('tasa_pct',ascending=False)
        pins=grouped(conn,"CASE WHEN intentos_pin IS NULL THEN 'Desconocido' WHEN intentos_pin>=5 THEN '5+' ELSE CAST(CAST(intentos_pin AS INTEGER) AS TEXT) END")
        pin_order={str(i):i for i in range(5)}|{'5+':5,'Desconocido':6}
        pins=pins.sort_values('grupo',key=lambda x:x.map(pin_order))
        for c in CAT:
            grouped(conn,f"COALESCE({c}, 'Desconocido')").sort_values('n',ascending=False).to_csv(out/f'categorias_{c}.csv',index=False)
    stats=describe(sample)
    stats.to_csv(out/'estadisticas_numericas_muestra.csv',index_label='variable')
    for name,df in [('clases',classes),('fraude_por_hora',hour),('fraude_por_mcc',mcc),('fraude_por_pin',pins)]:
        df.to_csv(out/f'{name}.csv',index=False)
    corr_cols=['edad','ingreso_anual','score_buro','antiguedad_meses','monto_log','intentos_pin','riesgo_historico','hora','es_madrugada','es_fin_semana','is_fraud']
    corr=sample[corr_cols].corr(method='spearman',min_periods=3)
    corr.to_csv(out/'correlacion_spearman_muestra.csv')
    # Umbrales exploratorios: no se reutilizan como parámetros de entrenamiento.
    valid=sample.dropna(subset=['moneda','monto','riesgo_historico','es_madrugada']).copy()
    q90=valid.groupby('moneda')['monto'].quantile(.90)
    q90_risk=float(valid.riesgo_historico.quantile(.90))
    valid['monto_alto']=valid.monto.ge(valid.moneda.map(q90)).astype(int)
    valid['riesgo_alto']=valid.riesgo_historico.ge(q90_risk).astype(int)
    inter=valid.groupby(['monto_alto','es_madrugada','riesgo_alto'],as_index=False).agg(n=('is_fraud','size'),fraudes=('is_fraud','sum'))
    inter['tasa_pct']=100*inter.fraudes/inter.n
    inter.to_csv(out/'interacciones_muestra.csv',index=False)
    profile_cols=['edad','ingreso_anual','score_buro','antiguedad_meses','intentos_pin','riesgo_historico']
    profile=sample.groupby('is_fraud')[profile_cols].agg(['count','median','mean','std'])
    profile.to_csv(out/'perfil_por_clase_muestra.csv')
    # Evidencia de extremos frecuentes, sin asumir que son errores o eliminarlos.
    extremes=[]
    for c in ['monto','ingreso_anual','score_buro','intentos_pin','antiguedad_meses','edad','riesgo_historico']:
        for value,count in sample[c].nlargest(min(1000,len(sample))).value_counts().head(10).items():
            extremes.append({'variable':c,'valor':value,'frecuencia_en_muestra':int(sample[c].eq(value).sum())})
    pd.DataFrame(extremes).to_csv(out/'extremos_muestra.csv',index=False)
    metadata={'filas_base':total,'filas_muestra':len(sample),'semilla':args.seed,'clases_muestra':{str(k):int(v) for k,v in sample.is_fraud.value_counts().items()},'tasa_global_pct':baseline,'p90_monto_por_moneda_exploratorio':{str(k):float(v) for k,v in q90.items()},'p90_riesgo_exploratorio':q90_risk if np.isfinite(q90_risk) else None,'interacciones_n':len(valid),'nota':'EDA descriptiva de la base completa; no usar sus umbrales ni estadísticas para ajustar modelos. Las etiquetas disponibles pueden contener ruido.'}
    (out/'resumen_caracterizacion.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\nGenerando figuras numeradas...',flush=True)
    plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.2,'figure.dpi':110})
    def save(fig,n,slug,title):
        fig.suptitle(f'Figura {n}. {title}',fontsize=14,fontweight='bold')
        fig.tight_layout(rect=[0,0,1,.94]); fig.savefig(out/f'figura_{n:02d}_{slug}.png',dpi=180,bbox_inches='tight')
        if args.show: plt.show(block=True)
        plt.close(fig); print(f'Figura {n}: {slug}',flush=True)
    # 1: limpieza, separación entre escala de tablas.
    fig,axes=plt.subplots(1,len(filas),figsize=(12,4),squeeze=False)
    for ax,(_,r) in zip(axes.flat,filas.iterrows()):
        bars=ax.bar(['Original','ETL'],[r.originales,r.limpias],color=[BLUE,'#42a578'])
        ax.bar_label(bars,labels=[f'{int(r.originales):,}',f'{int(r.limpias):,}'],padding=3,fontsize=9)
        ax.set_ylim(0,max(r.originales,1)*1.18); ax.set_title(r.tabla); ax.set_ylabel('Registros')
    save(fig,1,'registros_etl','Registros antes y después del ETL')
    # 2: porcentajes de faltantes, no se pretende que hayan desaparecido.
    nn=nulos.loc[(nulos.pct_original>0)|(nulos.pct_limpio>0)].copy()
    nn['nombre']=nn.tabla+'.'+nn.variable
    fig,ax=plt.subplots(figsize=(11,max(4,.37*len(nn)+2)))
    yy=np.arange(len(nn)); ax.barh(yy-.18,nn.pct_original,height=.35,label='Original',color=BLUE); ax.barh(yy+.18,nn.pct_limpio,height=.35,label='ETL',color='#42a578')
    ax.set_yticks(yy,labels=nn.nombre); ax.invert_yaxis(); ax.set_xlabel('Valores faltantes (%)'); ax.legend()
    save(fig,2,'nulos_etl','Valores faltantes antes y después del ETL')
    # 3: clases exactas originales y limpias.
    fig,ax=plt.subplots(figsize=(8,5)); x=np.arange(2)
    before=np.array([audit['clases_originales'].get(str(i),0) for i in (0,1)])
    after=np.array([audit['clases_limpias'].get(str(i),0) for i in (0,1)])
    for dx,v,label,col in [(-.18,before,'Original',BLUE),(.18,after,'ETL',RED)]:
        pct=100*v/max(v.sum(),1); b=ax.bar(x+dx,pct,width=.35,label=label,color=col); ax.bar_label(b,labels=[f'{p:.2f}%\n({int(k):,})' for p,k in zip(pct,v)],padding=3,fontsize=9)
    ax.set_xticks(x,labels=['Legítima (0)','Fraude (1)']); ax.set_ylim(0,115); ax.set_ylabel('Porcentaje'); ax.legend()
    save(fig,3,'clases','Distribución de etiquetas observadas')
    # 4: separar monedas, usar log1p para visualizar extremos sin eliminarlos.
    currencies=sorted(sample.moneda.dropna().unique()); fig,axes=plt.subplots(1,max(1,len(currencies)),figsize=(max(6,4*len(currencies)),4),squeeze=False)
    for ax,c in zip(axes.flat,currencies):
        data=sample.loc[sample.moneda.eq(c)]
        edges=np.histogram_bin_edges(data.monto_log.dropna(),bins=35) if data.monto_log.notna().any() else np.linspace(0,1,36)
        for y,col,lab in [(0,BLUE,'Legítima'),(1,RED,'Fraude')]:
            vals=data.loc[data.is_fraud.eq(y),'monto_log'].dropna()
            if len(vals): ax.hist(vals,bins=edges,density=True,histtype='step',lw=1.8,color=col,label=f'{lab} (n={len(vals):,})')
        ax.set_title(str(c)); ax.set_xlabel('log(1 + monto)'); ax.set_ylabel('Densidad'); ax.legend(fontsize=8)
    save(fig,4,'montos_moneda','Distribución de montos por moneda y clase (muestra)')
    # 5: correlación de rangos, no causalidad.
    fig,ax=plt.subplots(figsize=(11,9)); im=ax.imshow(corr.to_numpy(),cmap='RdBu_r',vmin=-1,vmax=1)
    ax.set_xticks(range(len(corr)),labels=corr.columns,rotation=60,ha='right'); ax.set_yticks(range(len(corr)),labels=corr.index); ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v=corr.iloc[i,j]
            if pd.notna(v): ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=8,color='white' if abs(v)>.6 else 'black')
    fig.colorbar(im,ax=ax,label='Spearman')
    save(fig,5,'correlacion','Correlación de Spearman (muestra)')
    # 6-8: tasas exactas, con denominadores conservados en CSV.
    for n,df,slug,title,lab,vertical in [(6,hour,'fraude_hora','Tasa de fraude por hora','Hora',True),(7,mcc,'fraude_mcc','Tasa de fraude por categoría MCC','Categoría MCC',False),(8,pins,'fraude_pin','Tasa de fraude según intentos de PIN','Intentos de PIN',True)]:
        fig,ax=plt.subplots(figsize=(10,max(4,.38*len(df)+2) if not vertical else 5)); plot_rate(ax,df,lab,baseline,vertical)
        save(fig,n,slug,title)
    # 9: interacción exploratoria de tres condiciones; grupos pequeños visibles por n.
    fig,ax=plt.subplots(figsize=(11,5)); labels=[f'M{int(r.monto_alto)} H{int(r.es_madrugada)} R{int(r.riesgo_alto)}\nn={int(r.n):,}' for r in inter.itertuples()]
    bars=ax.bar(labels,inter.tasa_pct,color=[RED if (r.monto_alto and r.es_madrugada and r.riesgo_alto) else BLUE for r in inter.itertuples()]); ax.bar_label(bars,fmt='%.1f%%',padding=3,fontsize=8)
    ax.axhline(baseline,ls='--',color='gray',label='Tasa global (base)'); ax.set_ylabel('Fraude observado (%)'); ax.set_xlabel('M: monto alto (P90 por moneda); H: madrugada; R: riesgo alto (P90); 1=sí'); ax.legend(fontsize=8); ax.margins(y=.15)
    save(fig,9,'interacciones','Interacción monto, madrugada y riesgo histórico (muestra)')
    # 10: perfil numérico por clase, sin mezclar unidades.
    fig,axes=plt.subplots(2,3,figsize=(12,7));
    for ax,c in zip(axes.flat,profile_cols):
        groups=[sample.loc[sample.is_fraud.eq(y),c].dropna() for y in (0,1)]
        # log1p de ingresos e intentos para visualizar distribuciones asimétricas.
        use_log=c in ('ingreso_anual','intentos_pin')
        vals=[np.log1p(g[g>=0]) if use_log else g for g in groups]
        bp=ax.boxplot(vals,showfliers=False,patch_artist=True); ax.set_xticks([1,2],labels=['Legítima','Fraude']); ax.set_title(c+(' (log1p)' if use_log else ''))
        for patch,color in zip(bp['boxes'],[BLUE,RED]): patch.set_facecolor(color); patch.set_alpha(.65)
    save(fig,10,'perfil_clases','Perfil numérico por etiqueta (muestra; atípicos ocultos solo en la figura)')
    print('\n========== RESULTADO FINAL ==========',flush=True)
    print(f'Filas totales: {total:,} | Muestra: {len(sample):,} | Tasa global de fraude: {baseline:.4f}%')
    print('\nClases exactas:\n',classes.to_string(index=False))
    print('\nNulos integrados (base completa):\n',nulos_final.loc[nulos_final.nulos>0].to_string(index=False))
    print('\nEstadísticas de la muestra:\n',stats[['count','mean','std','min','50%','max','atipicos_iqr_muestra']].round(3).to_string())
    print('\nTasas por MCC:\n',mcc.to_string(index=False))
    print('\nTasas por PIN:\n',pins.to_string(index=False))
    print('\nTasas por hora:\n',hour.to_string(index=False))
    print('\nInteracciones (muestra):\n',inter.to_string(index=False))
    print(f'\nP90 monto por moneda: {q90.to_dict()} | P90 riesgo: {q90_risk:.6g}')
    print(f'Figuras 1 a 10 y CSV: {out.resolve()}')
    print('No se modificó la base, no se imputó, no se balanceó y no se entrenó.')

if __name__=='__main__':
    main()
