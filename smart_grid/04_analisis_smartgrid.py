"""Smart Grid: análisis final C1, C2, C3 sin reentrenar ni modificar SQLite.
Uso: OMP_NUM_THREADS=1 python 04_analisis_resultados.py [--show]
Lee exclusivamente los resultados exportados por 03_entrenamiento.py.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,
                             average_precision_score, log_loss, roc_auc_score)

BASE = ['Regresion_Logistica', 'XGBoost', 'Red_Neuronal']
ALT = 'Red_Neuronal_umbral'
MODELS = BASE + ['Siempre_nominal', 'Persistencia', ALT]
NETS = ['Red_Neuronal', ALT]
PC = ['PC1', 'PC2', 'PC3', 'PC4']
PHYS = ['voltaje_v', 'corriente_a', 'factor_potencia', 'temperatura_c']
LABEL = dict(zip(MODELS, ['Reg. Logística', 'XGBoost', 'Red neuronal', 'Siempre nominal', 'Persistencia', 'Red + umbral']))
CONDS = ['media_gt30', 'max_gt30', 'media_gt120F', 'max_gt120F']
COND_LABEL = ['Media >30 °C', 'Máxima >30 °C', 'Media >120 °F', 'Máxima >120 °F']


def read(path, **kw):
    return pd.read_csv(path, **kw)


def ensure(ok, msg):
    if not ok:
        raise ValueError(msg)


def close(a, b, name, tol=1e-8):
    ensure(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float),
                       atol=tol, rtol=0, equal_nan=True), f'Inconsistencia: {name}')


def ratio(a, b):
    return a / b if b else np.nan


def group(y, pred, mask):
    y, pred = y[mask], pred[mask]
    n = len(y)
    tp = int(((y == 2) & (pred == 2)).sum())
    fp = int(((y != 2) & (pred == 2)).sum())
    fn = int(((y == 2) & (pred != 2)).sum())
    tn = n - tp - fp - fn
    return dict(n=n, criticas=tp+fn, tp=tp, fp=fp, fn=fn, tn=tn,
                precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                fnr=ratio(fn, tp+fn), tasa_critica=ratio(tp+fn, n),
                error=ratio(int((y != pred).sum()), n), fpr=ratio(fp, fp+tn))


def load_and_verify(src, cfg):
    saved = read(src/'metricas.csv')
    matrices = read(src/'matrices_confusion.csv')
    classes = read(src/'metricas_por_clase.csv')
    frames, metrics, heat_rows, infra_rows = {}, [], [], []
    for split in ['val', 'test']:
        # Las probabilidades fueron exportadas con 17 cifras significativas.
        # Leer como texto y convertir con float de Python evita redondeo del parser CSV.
        cols = [f'{m}_p{k}' for m in BASE for k in range(3)]
        d = read(src/f'predicciones_{split}.csv.gz', dtype={c: str for c in cols+['consumo_objetivo','temperatura_objetivo','temperatura_max_objetivo']})
        for c in cols+['consumo_objetivo','temperatura_objetivo','temperatura_max_objetivo']:
            d[c] = d[c].map(lambda x: float(x) if pd.notna(x) else np.nan)
        ensure(len(d) == cfg['particiones'][split], f'Tamaño incorrecto en {split}')
        ensure(not d.duplicated(['substation_id','hora_idx']).any(), 'Claves duplicadas')
        ensure((d.hora_objetivo == d.hora_idx+1).all(), 'Horizonte incorrecto')
        ensure(d.consumo_objetivo.notna().all(), 'Consumo objetivo faltante')
        y = d.clase.to_numpy(int)
        expected = np.select([d.consumo_objetivo <= cfg['p75'], d.consumo_objetivo <= cfg['p90']], [0,1], default=2)
        ensure(np.array_equal(y, expected), 'Etiquetas incompatibles con percentiles')
        industrial = d.es_zona_industrial.eq(1).to_numpy()
        t = d.temperatura_objetivo
        tm = d.temperatura_max_objetivo
        h = (120-32)*5/9
        cond = dict(zip(CONDS, [t.gt(30),tm.gt(30),t.gt(h),tm.gt(h)]))
        probs = {}
        for m in BASE:
            p = d[[f'{m}_p{k}' for k in range(3)]].to_numpy(float)
            ensure(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(), f'Probabilidades inválidas {m}')
            close(p.sum(axis=1), 1, f'Suma probabilidades {m}', 2e-6)
            # Recuperar dtype original si todas las cifras son representables en float32.
            p32 = p.astype(np.float32)
            probs[m] = p32 if np.array_equal(p32.astype(float), p) else p
        for m in MODELS:
            pred = d[m+'_pred'].to_numpy(int)
            ensure(np.isin(pred,[0,1,2]).all(), f'Predicciones inválidas {m}')
            if m in BASE:
                p = probs[m]; recon = p.argmax(axis=1)
            elif m == ALT:
                p = probs['Red_Neuronal']; recon = np.where(p[:,2]>=cfg['umbral_red_clase2'],2,p[:,:2].argmax(axis=1))
            elif m == 'Persistencia':
                p = None; recon = d.clase_actual.fillna(0).to_numpy(int)
            else:
                p = None; recon = np.zeros(len(y), int)
            ensure(np.array_equal(pred, recon), f'No se reproducen predicciones {split}/{m}')
            mat = confusion_matrix(y,pred,labels=[0,1,2])
            orig = matrices[(matrices.split==split)&(matrices.modelo==m)].pivot(index='real',columns='predicho',values='n').reindex(index=[0,1,2],columns=[0,1,2])
            ensure(np.array_equal(mat,orig.to_numpy()), f'Matriz distinta {split}/{m}')
            pr, re, f, support = precision_recall_fscore_support(y,pred,labels=[0,1,2],zero_division=0)
            origc = classes[(classes.split==split)&(classes.modelo==m)].set_index('clase').reindex([0,1,2])
            close(origc[['precision','recall','f1','soporte']],np.column_stack([pr,re,f,support]),f'Métricas por clase {split}/{m}')
            row = dict(split=split,modelo=m,accuracy=(y==pred).mean(),macro_precision=pr.mean(),macro_recall=re.mean(),macro_f1=f.mean(),precision_2=pr[2],recall_2=re[2],f1_2=f[2],log_loss=np.nan,ap_2=np.nan)
            if p is not None:
                row['ap_2'] = average_precision_score(y==2,p[:,2])
                row['log_loss'] = log_loss(y,p,labels=[0,1,2])
            old = saved[(saved.split==split)&(saved.modelo==m)]
            ensure(len(old)==1, f'Métrica ausente o duplicada {split}/{m}')
            for k,v in row.items():
                if k not in ('split','modelo'):
                    close(v,old.iloc[0][k],f'{split}/{m}/{k}', 2e-6 if k=='log_loss' else 1e-8)
            metrics.append(row)
            for zone in ['Todas_industriales','Norte_Industrial','Bajio_Manufactura']:
                zm = industrial if zone=='Todas_industriales' else industrial & d.zona.eq(zone).to_numpy()
                for c,mask in cond.items():
                    heat_rows.append(dict(split=split,modelo=m,zona=zone,condicion=c,**group(y,pred,zm&mask.to_numpy())))
            for old in [0,1]:
                mask = d.infraestructura_antigua.eq(old).to_numpy()
                infra_rows.append(dict(split=split,modelo=m,infraestructura_antigua=old,subestaciones=d.loc[mask,'substation_id'].nunique(),**group(y,pred,mask)))
        frames[split] = d
        print(f'{split}: {len(d):,}; seis matrices y métricas reproducidas.',flush=True)
    ensure(frames['val'].hora_objetivo.max() < frames['test'].hora_idx.min(), 'Cruce temporal')
    metrics, heat, infra = map(pd.DataFrame,[metrics,heat_rows,infra_rows])
    for actual,filename,keys in [(heat,'temperatura_industrial.csv',['split','modelo','zona','condicion']),(infra,'infraestructura.csv',['split','modelo','infraestructura_antigua'])]:
        expected = read(src/filename).set_index(keys).sort_index()
        actual = actual.set_index(keys).sort_index()
        ensure(actual.index.equals(expected.index), f'Grupos diferentes en {filename}')
        close(actual[expected.columns],expected,filename)
    chosen = metrics[(metrics.split=='val')&metrics.modelo.isin(BASE)].sort_values('macro_f1',ascending=False).iloc[0].modelo
    ensure(chosen==cfg['modelo_elegido'],'Selección de modelo inconsistente')
    return frames, metrics, heat, infra


def pca_analysis(src,test):
    var=read(src/'pca_varianza.csv').sort_values('componente')
    co=read(src/'pca_coeficientes.csv',index_col=0).loc[PHYS,PC]
    loads=read(src/'pca_loadings.csv',index_col=0).loc[PHYS,PC]
    close(co.to_numpy().T@co.to_numpy(),np.eye(4),'Ortonormalidad PCA')
    close(var.varianza_explicada.sum(),1,'Varianza PCA')
    close(var.varianza_explicada.cumsum(),var.varianza_acumulada,'Varianza acumulada')
    ensure(np.isfinite(loads.to_numpy()).all(),'Cargas PCA inválidas')
    d=read(src/'pca_scores_test.csv.gz')
    keys=['substation_id','hora_idx']
    ensure(len(d)==len(test) and not d.duplicated(keys).any(),'Claves PCA inválidas')
    d=d.merge(test[keys+['clase']],on=keys,how='inner',validate='one_to_one',suffixes=('','_ref'))
    ensure(len(d)==len(test) and d.clase.eq(d.clase_ref).all(),'PCA no coincide con predicciones')
    d=d.drop(columns='clase_ref')
    ensure(np.isfinite(d[PC].to_numpy()).all(),'Scores PCA no finitos')
    rows=[]
    # Contraste descriptivo de clase futura nominal/elevada. El signo es arbitrario.
    for pc in PC:
        a=d.loc[d.clase==0,pc].to_numpy(); b=d.loc[d.clase==1,pc].to_numpy()
        pooled=np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2))
        auc=roc_auc_score(d.loc[d.clase.isin([0,1]),'clase'],d.loc[d.clase.isin([0,1]),pc])
        rows.append(dict(componente=pc,n_nominal=len(a),n_elevada=len(b),media_nominal=a.mean(),media_elevada=b.mean(),d_cohen=ratio(b.mean()-a.mean(),pooled),auc_direccion_original=auc,auc_orientada=max(auc,1-auc)))
    return var,co,loads,d,pd.DataFrame(rows)


def station_analysis(test,seed,rep):
    # Bootstrap por subestación dentro de cada grupo, no por filas correlacionadas.
    d=test[['substation_id','infraestructura_antigua','clase']].copy()
    d['n']=1; d['criticas']=d.clase.eq(2).astype(int)
    for m in MODELS:
        d[m]=(test[m+'_pred']!=test.clase).astype(int)
    ensure(d.groupby('substation_id').infraestructura_antigua.nunique().max()==1,'Antigüedad inconsistente')
    g=d.groupby(['substation_id','infraestructura_antigua'],as_index=False)[['n','criticas']+MODELS].sum()
    rng=np.random.default_rng(seed); rows=[]
    for field in ['criticas']+MODELS:
        rates=[]; boot=[]
        for old in [0,1]:
            x=g[g.infraestructura_antigua==old]
            if len(x)==0:
                rates.append(np.nan); boot.append(np.full(rep,np.nan)); continue
            n=x.n.to_numpy(); k=x[field].to_numpy()
            ids=rng.integers(0,len(x),size=(rep,len(x)))
            rates.append(k.sum()/n.sum()); boot.append(k[ids].sum(axis=1)/n[ids].sum(axis=1))
        delta=boot[1]-boot[0]
        rows.append(dict(indicador=field,moderna=rates[0],antigua=rates[1],delta_antigua_menos_moderna=rates[1]-rates[0],ic95_inf=np.quantile(delta,.025),ic95_sup=np.quantile(delta,.975)))
    return g,pd.DataFrame(rows)


def save(out,n,name,title,fig,show):
    fig.suptitle(f'Figura {n}. {title}',fontweight='bold')
    fig.tight_layout(rect=[0,0,1,.93]); fig.savefig(out/f'figura_{n}_{name}.png',dpi=170,bbox_inches='tight')
    if not show: plt.close(fig)


def figures(out,metrics,heat,infra,pcdata,sep,deltas,show):
    # 61: precisión/recall del modelo estándar y umbral, con ausencia explícita.
    h=heat[(heat.split=='test')&(heat.zona=='Todas_industriales')&heat.modelo.isin(NETS)]
    fig,axs=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,col in zip(axs,['precision','recall']):
        x=np.arange(4)
        for i,m in enumerate(NETS):
            vals=h[h.modelo==m].set_index('condicion').reindex(CONDS)[col].to_numpy()*100
            pos=x+(i-.5)*.35; ax.bar(pos,vals,.35,label=LABEL[m])
            for xx,v in zip(pos,vals):
                ax.text(xx, v+2 if np.isfinite(v) else 2, f'{v:.1f}' if np.isfinite(v) else 'N/D',ha='center',fontsize=8)
        ax.set(xticks=x,xticklabels=COND_LABEL,ylim=(0,110),ylabel=col+' (%)'); ax.tick_params(axis='x',rotation=20); ax.legend(fontsize=8)
    save(out,61,'calor_metricas','Detección crítica relativa en condiciones térmicas (prueba)',fig,show)
    fig,axs=plt.subplots(1,2,figsize=(9,4))
    for ax,m in zip(axs,NETS):
        r=h[(h.modelo==m)&(h.condicion=='media_gt30')].iloc[0]; mat=np.array([[r.tn,r.fp],[r.fn,r.tp]],int)
        ax.imshow(mat,cmap='Blues'); ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['No crítica','Crítica'],yticklabels=['No crítica','Crítica'],xlabel='Predicción',ylabel='Observado',title=LABEL[m])
        for i in range(2):
            for j in range(2): ax.text(j,i,f'{mat[i,j]:,}',ha='center',va='center',color='white' if mat[i,j]>mat.max()*.6 else 'black')
    save(out,62,'calor_confusion','Alertas binarias con temperatura media futura >30 °C (prueba)',fig,show)
    fig,ax=plt.subplots(figsize=(8,4)); ax.bar(sep.componente,sep.d_cohen); ax.axhline(0,color='gray'); ax.set(ylabel='d de Cohen (elevada menos nominal)'); save(out,63,'pca_separacion','Separación de clases futuras por componente (prueba)',fig,show)
    fig,axs=plt.subplots(2,2,figsize=(10,6));
    for ax,pc in zip(axs.ravel(),PC):
        ax.boxplot([pcdata.loc[pcdata.clase==k,pc].to_numpy() for k in [0,1,2]],showfliers=False); ax.set(xticks=[1,2,3],xticklabels=['Nominal','Elevada','Crítica relativa'],title=pc,ylabel='Score PCA')
    save(out,64,'pca_scores','Distribución de scores físicos por clase futura (prueba)',fig,show)
    fig,ax=plt.subplots(figsize=(11,5)); x=np.arange(len(deltas)); v=deltas.delta_antigua_menos_moderna.to_numpy()*100
    ax.vlines(x,deltas.ic95_inf*100,deltas.ic95_sup*100); ax.scatter(x,v); ax.axhline(0,ls='--',color='gray'); ax.set(xticks=x,xticklabels=['Frecuencia crítica']+[LABEL[m] for m in MODELS],ylabel='Antigua menos moderna (pp)'); ax.tick_params(axis='x',rotation=25)
    save(out,65,'infraestructura_diferencias','Diferencias por antigüedad e IC bootstrap por subestación (prueba)',fig,show)
    fig,ax=plt.subplots(figsize=(10,5)); m=metrics[metrics.split=='test'].set_index('modelo').loc[MODELS,['macro_f1','precision_2','recall_2']]; m.index=[LABEL[i] for i in m.index]; (m*100).plot.bar(ax=ax,rot=20); ax.set(ylabel='Porcentaje',ylim=(0,100)); ax.legend(['Macro F1','Precision crítica','Recall crítico']); save(out,66,'referencias_umbral','Comparación con referencias y ajuste de umbral (prueba)',fig,show)


def main():
    root=Path(__file__).resolve().parents[1]/'resultados'/'smart_grid'
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--entrenamiento-dir',type=Path,default=root/'entrenamiento'); ap.add_argument('--output-dir',type=Path,default=root/'analisis'); ap.add_argument('--bootstrap',type=int,default=2000); ap.add_argument('--show',action='store_true'); a=ap.parse_args()
    if a.bootstrap<100: ap.error('--bootstrap debe ser >=100')
    if not a.show: plt.switch_backend('Agg')
    src=a.entrenamiento_dir.resolve(); out=a.output_dir.resolve(); ensure(src!=out,'No sobrescribir entrenamiento'); out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((src/'resumen_entrenamiento.json').read_text(encoding='utf-8'))
    print('========== FASE 4: ANÁLISIS SMART GRID ==========',flush=True)
    frames,metrics,heat,infra=load_and_verify(src,cfg)
    print('12 matrices, métricas por clase, AP y grupos de fase 3 verificados.',flush=True)
    var,co,loads,pcdata,sep=pca_analysis(src,frames['test'])
    stations,deltas=station_analysis(frames['test'],cfg['seed'],a.bootstrap)
    for name,table in [('01_metricas_verificadas',metrics),('02_C1_temperatura',heat),('03_C2_pca_varianza',var),('04_C2_pca_separacion',sep),('05_C3_infraestructura',infra),('06_C3_por_subestacion',stations),('07_C3_diferencias_bootstrap',deltas)]: table.to_csv(out/(name+'.csv'),index=False)
    co.to_csv(out/'C2_coeficientes.csv'); loads.to_csv(out/'C2_loadings.csv')
    figures(out,metrics,heat,infra,pcdata,sep,deltas,a.show)
    lines=['========== RESULTADO FINAL: SMART GRID ==========','Objetivo: clase relativa de consumo medio observado en t+1, no sobrecarga física.','C1. ANTICIPACIÓN DE CARGA CRÍTICA RELATIVA','Umbral alternativo elegido en validación: '+str(cfg['umbral_red_clase2'])]
    for m in NETS:
        for c in CONDS:
            r=heat[(heat.split=='test')&(heat.modelo==m)&(heat.zona=='Todas_industriales')&(heat.condicion==c)].iloc[0]
            lines.append(f'{LABEL[m]} | {c}: n={r.n:,}, críticas={r.criticas:,}, TP={r.tp:,}, FP={r.fp:,}, FN={r.fn:,}, TN={r.tn:,}; Precision={r.precision*100:.4f}%, Recall={r.recall*100:.4f}%, FPR={r.fpr*100:.4f}%')
    lines+=['NaN significa métrica no definida (denominador cero). Temperatura futura usada solo para evaluación retrospectiva. Extremos con pocos casos: no generalizar.','\nC2. DOMINANCIA FÍSICA EN PCA',var.to_string(index=False),loads.to_string(),sep.to_string(index=False)]
    best=sep.loc[sep.d_cohen.abs().idxmax()]; pc=best.componente
    lines.append(f'Mayor separación descriptiva por |d|: {pc}, d={best.d_cohen:.6f}, AUC orientada={best.auc_orientada:.6f}; cargas: '+', '.join(f'{v}={loads.loc[v,pc]:+.6f}' for v in PHYS))
    lines+=['AUC orientada = max(AUC,1-AUC), descriptiva; no se selecciona un clasificador con prueba. PCA no usa etiquetas; signos arbitrarios y autovalores cercanos implican ejes potencialmente inestables. No demuestra causalidad ni separación suficiente.', '\nC3. VULNERABILIDAD POR INFRAESTRUCTURA',infra[infra.split=='test'].to_string(index=False),deltas.to_string(index=False),f'Diferencias antigua menos moderna; IC percentil bootstrap de {a.bootstrap} réplicas, agrupado por subestación y ponderado por registros. Exploratorio; no controla dependencia climática entre estaciones ni confusores.','\nCOMPARACIÓN GENERAL',metrics[metrics.split=='test'].to_string(index=False),'Las referencias no tienen probabilidades; AP/log-loss no definidos. Umbral alternativo es una regla de decisión de la misma red.','Limitaciones: etiquetas relativas, cobertura y duración de medidores desconocidas, -50 °C conservados, estaciones conocidas, sin prueba de nuevas instalaciones. No se predice demanda continua. Sin reentrenamiento ni modificación SQLite.']
    report='\n'.join(lines); (out/'08_respuestas_C1_C2_C3.txt').write_text(report+'\n',encoding='utf-8'); print(report); print('Archivos:',out)
    if a.show: plt.show()

if __name__=='__main__': main()
