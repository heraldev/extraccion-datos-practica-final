"""Fintech: fase 4. Reutiliza la fase 3, sin entrenar ni modificar SQLite.
python fintech/04_analisis_resultados.py [--show] [--shap-size 2000]
TreeSHAP nativo de XGBoost (no requiere importar torch ni instalar shap).
Las métricas se refieren a etiquetas observadas, posiblemente ruidosas.
"""
import os
# Antes de importar bibliotecas nativas: evita el conflicto de hilos en macOS.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse
import json
from pathlib import Path
from itertools import product, combinations
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (precision_recall_curve, auc, average_precision_score,
                             roc_curve, log_loss)
from xgboost import Booster, DMatrix

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['Regresion_Logistica', 'XGBoost', 'Red_Neuronal', 'Red_Neuronal_Ruido']
MAIN = MODELS[:3]
LABEL = dict(zip(MODELS, ['Regresión Logística', 'XGBoost', 'Red Neuronal', 'Red + ruido']))
NUM = ['edad','ingreso_anual','score_buro','antiguedad_meses','monto_log',
       'intentos_pin','riesgo_historico']
CAT = ['moneda','dispositivo','segmento','categoria_mcc','pais','hora','dia_semana']
FEATURES = NUM + CAT
COLORS = ['#337ab7', '#ed9234', '#318c58', '#9566b5']


def save(fig, out, name, show):
    fig.tight_layout()
    fig.savefig(out / name, dpi=180, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)


def probabilities(frame, name):
    # read_inputs recupera y valida el dtype original antes del análisis.
    p = frame['p_' + name].to_numpy()
    if not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
        raise ValueError(f'Probabilidades inválidas: {name}')
    return p


def labels(frame):
    return frame['is_fraud'].to_numpy(dtype='int64')


def classification(y, p, t):
    pred = p >= float(t)
    tp = int(np.sum(pred & (y == 1))); fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1))); tn = int(np.sum(~pred & (y == 0)))
    recall = tp / (tp + fn); fpr = fp / (fp + tn)
    return dict(threshold=float(t), tn=tn, fp=fp, fn=fn, tp=tp,
                accuracy=(tn+tp)/len(y), precision=tp/(tp+fp) if tp+fp else 0.,
                recall=recall, fpr=fpr, f1=2*tp/(2*tp+fp+fn),
                cumple_objetivos=bool(recall >= .80 and fpr < .015))


def pr_auc(y, p):
    precision, recall, _ = precision_recall_curve(y, p)
    return float(auc(recall, precision))


def csv_float(value):
    # float de Python recupera el decimal sin perder el punto del umbral.
    # Funciona también con pandas que ya no admite float_precision.
    return float(value) if value.strip() else np.nan


def restore_probability_dtypes(frames, saved, summary):
    """Restaurar precisión de exportaciones CSV y verificar TODAS las matrices.

    sklearn puede producir float32 o float64, según versión y entrada.
    XGBoost y PyTorch producen float32 en la fase 3. No ajustar umbrales,
    cambiar etiquetas ni tolerar diferencias de conteos.
    """
    keys=('tn','fp','fn','tp')
    for name in MODELS:
        op=float(summary['thresholds'][name]['threshold'])
        tests=[]
        for split,frame in frames.items():
            for criterion,t in [('0.50',.5),('0.65',.65),('0.82',.82),('operativo',op)]:
                r=saved[(saved.split==split)&(saved.modelo==name)&(saved.criterio==criterion)]
                if len(r)!=1:
                    raise ValueError(f'Métricas ausentes o duplicadas: {split}/{name}/{criterion}')
                if float(r.iloc[0].threshold)!=t:
                    raise ValueError(f'Umbral CSV/JSON distinto: {split}/{name}/{criterion}')
                tests.append((split,criterion,t,{k:int(r.iloc[0][k]) for k in keys}))
        col='p_'+name
        # En sklearn, el umbral ROC es un valor de probabilidad observado.
        # Si cabe exactamente en float32, probar esa precisión primero.
        if name==MAIN[0]:
            candidates=('float32','float64') if float(np.float32(op))==op else ('float64','float32')
        else:
            candidates=('float32',)
        failures=[]; valid=[]
        for dtype in candidates:
            arrays={split:frame[col].to_numpy(dtype=dtype) for split,frame in frames.items()}
            errors=[]
            for split,criterion,t,expected in tests:
                r=classification(labels(frames[split]),arrays[split],t)
                actual={k:r[k] for k in keys}
                if actual!=expected:
                    errors.append(f'{split}/{criterion}: esperado={expected}, calculado={actual}')
            # Además de matrices, validar métricas de ranking contra la fase 3.
            # Tolerancia numérica pequeña, nunca aplicada a los conteos.
            for split,frame in frames.items():
                ref=saved[(saved.split==split)&(saved.modelo==name)&(saved.criterio=='operativo')].iloc[0]
                y=labels(frame); prob=arrays[split]
                for metric,value in [('pr_auc',pr_auc(y,prob)),('average_precision',average_precision_score(y,prob))]:
                    if not np.isclose(value,float(ref[metric]),rtol=0,atol=1e-7):
                        errors.append(f'{split}/{metric}: esperado={ref[metric]}, calculado={value}')
            if not errors:
                valid.append(dtype)
            else:
                failures.append(f'{dtype}: '+ '; '.join(errors))
        if not valid:
            raise ValueError(f'No se recuperó precisión original de {name}. '+ ' | '.join(failures))
        dtype=valid[0]
        for frame in frames.values():
            frame[col]=frame[col].astype(dtype)
        print(f'{name}: {dtype}; 8 matrices y PR-AUC/AP verificados.',flush=True)
    return {name:str(frames['val']['p_'+name].dtype) for name in MODELS}


def read_inputs(path):
    required = ['resumen_entrenamiento.json', 'metricas.csv', 'predicciones_val.csv.gz',
                'predicciones_test.csv.gz', 'preprocesador.joblib', 'xgboost.json',
                'historial_red_base.csv', 'historial_red_ruido.csv', 'ruido_controlado.csv']
    absent = [f for f in required if not (path/f).is_file()]
    if absent:
        raise FileNotFoundError('Faltan archivos de la fase 3: ' + ', '.join(absent))
    summary = json.loads((path/'resumen_entrenamiento.json').read_text(encoding='utf-8'))
    frames = {}
    for split in ('val','test'):
        d = pd.read_csv(path/f'predicciones_{split}.csv.gz',
                        dtype={c: 'object' for c in CAT},
                        converters={c: csv_float for c in NUM + ['monto'] + ['p_'+m for m in MODELS]})
        needed = set(FEATURES + ['tx_id','is_fraud','timestamp','monto_alto','es_madrugada',
                                 'riesgo_alto'] + ['p_'+m for m in MODELS])
        if needed - set(d.columns):
            raise ValueError(f'{split}: faltan columnas {needed-set(d.columns)}')
        if d.tx_id.isna().any() or d.tx_id.duplicated().any() or set(d.is_fraud.unique()) != {0,1}:
            raise ValueError(f'{split}: IDs o etiquetas inválidas')
        info = summary['splits'][split]
        if len(d) != info['n'] or int(d.is_fraud.sum()) != info['fraudes']:
            raise ValueError(f'{split}: no coincide con resumen de entrenamiento')
        for m in MODELS:
            probabilities(d,m)
        frames[split] = d
    if set(frames['val'].tx_id) & set(frames['test'].tx_id):
        raise ValueError('Hay IDs compartidos entre validación y prueba')
    vdate = pd.to_datetime(frames['val'].timestamp, errors='raise')
    tdate = pd.to_datetime(frames['test'].timestamp, errors='raise')
    if vdate.max() >= tdate.min():
        raise ValueError('Cortes temporales solapados')
    saved = pd.read_csv(path/'metricas.csv', dtype={'criterio':str},
                        converters={'threshold': csv_float})
    summary['probability_dtypes_recovered']=restore_probability_dtypes(frames,saved,summary)
    return summary, frames, saved


def operational(summary, frames, saved, out):
    rows=[]; rocrows=[]; comparison=[]
    for name in MODELS:
        val=frames['val']; yv=labels(val); pv=probabilities(val,name)
        fpr, tpr, thresholds = roc_curve(yv,pv,drop_intermediate=False)
        valid = np.flatnonzero((tpr >= .80) & np.isfinite(thresholds))
        # Desempate: menor FPR, mayor recall, mayor umbral.
        i = min(valid, key=lambda j:(fpr[j],-tpr[j],-thresholds[j]))
        threshold80=float(thresholds[i])
        op=float(summary['thresholds'][name]['threshold'])
        feasible=bool(np.any((tpr >= .80) & (fpr < .015)))
        if feasible != summary['thresholds'][name]['feasible_on_validation']:
            raise ValueError(f'Factibilidad no coincide: {name}')
        comparison.append({'modelo':name,'factible_validacion':feasible,
                           'umbral_operativo':op,'umbral_recall80_val':threshold80})
        for split, frame in frames.items():
            y=labels(frame); p=probabilities(frame,name)
            for criterion,t in [('0.50',.5),('0.65',.65),('0.82',.82),('operativo',op),('recall80_val',threshold80)]:
                r={'split':split,'modelo':name,'criterio':criterion,**classification(y,p,t)}
                rows.append(r)
                if criterion != 'recall80_val':
                    s=saved[(saved.split==split)&(saved.modelo==name)&(saved.criterio==criterion)]
                    if len(s)!=1:
                        raise ValueError(f'Se esperaba una fila de métricas: {split}/{name}/{criterion}; hay {len(s)}.')
                    keys=('tn','fp','fn','tp')
                    expected={k:int(s.iloc[0][k]) for k in keys}
                    actual={k:r[k] for k in keys}
                    if expected!=actual:
                        near=int(np.sum(np.isclose(p.astype('float64'),float(t),rtol=0,atol=1e-14)))
                        raise ValueError(
                            f'Predicciones no reproducen la fase 3: {split}/{name}/{criterion}. '
                            f'Umbral JSON={float(t):.17g}, CSV={float(s.iloc[0].threshold):.17g}; '
                            f'esperado={expected}; calculado={actual}; '
                            f'probabilidades a 1e-14 del umbral={near}. '
                            'Comprobar los archivos originales; no se omite la validación.')
            rocrows.append({'split':split,'modelo':name,'pr_auc':pr_auc(y,p),
                            'average_precision':average_precision_score(y,p),
                            'log_loss':log_loss(y,p,labels=[0,1]),'prevalencia':y.mean()})
    table=pd.DataFrame(rows); scores=pd.DataFrame(rocrows)
    table.to_csv(out/'01_umbrales.csv',index=False)
    scores.to_csv(out/'02_metricas_probabilidades.csv',index=False)
    pd.DataFrame(comparison).to_csv(out/'03_factibilidad_validacion.csv',index=False)
    base=scores[scores.modelo==MAIN[0]].set_index('split').pr_auc
    scores['delta_pr_auc_vs_lr']=scores.pr_auc-scores.split.map(base)
    scores['mejora_relativa_pct']=100*scores.delta_pr_auc_vs_lr/scores.split.map(base)
    scores.to_csv(out/'04_comparacion_pr_auc.csv',index=False)
    return table,scores


def group_analysis(test,out):
    keys=['monto_alto','es_madrugada','riesgo_alto']
    good=test[keys].isin([0,1]).all(axis=1)
    d=test.loc[good].copy(); rows=[]
    for m,h,r in product([0,1],repeat=3):
        sub=d[(d[keys[0]]==m)&(d[keys[1]]==h)&(d[keys[2]]==r)]
        y=labels(sub); n=len(sub); fraud=int(y.sum())
        row=dict(grupo=f'M{m} H{h} R{r}',monto_alto=m,es_madrugada=h,riesgo_alto=r,
                 n=n,fraudes=fraud,tasa_observada=fraud/n if n else np.nan)
        # IC Wilson descriptivo; no corrige dependencia entre transacciones del mismo cliente.
        if n:
            rate=fraud/n; z=1.96; center=(rate+z*z/(2*n))/(1+z*z/n)
            half=z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/(1+z*z/n)
            row.update(ic95_inf=max(0.,center-half),ic95_sup=min(1.,center+half))
        for name in MAIN:
            row['media_p_'+name]=float(probabilities(sub,name).mean()) if n else np.nan
        rows.append(row)
    groups=pd.DataFrame(rows); groups.to_csv(out/'05_interacciones_prueba.csv',index=False)
    return groups, int((~good).sum())


def feature_matrix(frame,prep,summary):
    if summary['features']!=FEATURES:
        raise ValueError('El conjunto de características no coincide con la fase 3 esperada')
    df=frame[FEATURES].copy()
    for c in NUM:
        df[c]=pd.to_numeric(df[c],errors='coerce')
    for c in CAT:
        # La fase 3 usa strings (incluidas hora y día de semana), y np.nan para ausentes.
        if c in ('hora','dia_semana'):
            df[c]=df[c].map(lambda v: str(int(float(v))) if pd.notna(v) else np.nan).astype(object)
        else:
            df[c]=df[c].map(lambda v: str(v) if pd.notna(v) else np.nan).astype(object)
    names=prep.get_feature_names_out().tolist()
    if names!=summary['encoded_features']:
        raise ValueError('Preprocesador y resumen de entrenamiento no coinciden')
    x=np.ascontiguousarray(prep.transform(df),dtype='float32')
    return x,names


def original_feature(name):
    prefix,raw=name.split('__',1)
    if prefix=='num':
        return raw.removeprefix('missingindicator_')
    if prefix=='cat':
        for c in sorted(CAT,key=len,reverse=True):
            if raw.startswith(c+'_'):
                return c
    raise ValueError(f'Característica codificada desconocida: {name}')


def explain_xgb(path,summary,test,out,args):
    print('Calculando TreeSHAP de XGBoost (sin PyTorch)...',flush=True)
    # joblib solo debe cargar archivos propios/confiables.
    prep=joblib.load(path/'preprocesador.joblib')
    sample=test.sample(n=min(args.shap_size,len(test)),random_state=args.seed)
    x,names=feature_matrix(sample,prep,summary)
    groups=[original_feature(n) for n in names]
    if set(groups)-set(FEATURES):
        raise ValueError('No se pudo asociar una característica a su variable original')
    booster=Booster(); booster.load_model(path/'xgboost.json'); booster.set_param({'nthread':args.threads})
    best=int(summary['xgb_best_trees']); rng=(0,best)
    if best<1 or best>booster.num_boosted_rounds():
        raise ValueError('Cantidad de árboles incompatible con el modelo guardado')
    mat=DMatrix(x,nthread=args.threads)
    p=booster.predict(mat,iteration_range=rng)
    saved=probabilities(sample,'XGBoost')
    if not np.allclose(p,saved,rtol=1e-5,atol=1e-6):
        raise ValueError('XGBoost no reproduce las probabilidades guardadas: revisar versiones, categorías o archivos mezclados')
    phi=booster.predict(mat,pred_contribs=True,iteration_range=rng)
    margin=booster.predict(mat,output_margin=True,iteration_range=rng)
    if phi.shape!=(len(x),len(names)+1) or not np.allclose(phi.sum(axis=1),margin,rtol=2e-5,atol=1e-4):
        raise ValueError('TreeSHAP: contribuciones no reproducen el margen')
    # Sumar contribuciones firmadas por variable antes de calcular magnitud media.
    membership=np.array([[g==f for f in FEATURES] for g in groups],dtype='float32')
    grouped=phi[:,:-1] @ membership
    detail=pd.DataFrame({'caracteristica':names,'variable':groups,'mean_abs_shap':np.abs(phi[:,:-1]).mean(axis=0)})
    detail.sort_values('mean_abs_shap',ascending=False).to_csv(out/'06_shap_codificado.csv',index=False)
    importance=pd.DataFrame({'variable':FEATURES,'mean_abs_shap':np.abs(grouped).mean(axis=0),
                             'mean_shap':grouped.mean(axis=0)}).sort_values('mean_abs_shap',ascending=False)
    importance.to_csv(out/'07_shap_variables.csv',index=False)
    pd.DataFrame(grouped,columns=FEATURES).assign(tx_id=sample.tx_id.to_numpy()).to_csv(out/'08_shap_muestra.csv.gz',index=False,compression='gzip')
    # Interacciones exactas TreeSHAP por pares. Usar bloques evita matrices gigantes.
    size=min(args.interaction_size,len(x)); totals=np.zeros((len(FEATURES),len(FEATURES)),dtype='float64')
    for start in range(0,size,128):
        stop=min(start+128,size)
        block=DMatrix(x[start:stop],nthread=args.threads)
        vals=booster.predict(block,pred_interactions=True,iteration_range=rng)
        if vals.shape!=(stop-start,len(names)+1,len(names)+1):
            raise ValueError(f'Forma inesperada de interacciones: {vals.shape}')
        if not np.allclose(vals.sum(axis=2),phi[start:stop],rtol=2e-4,atol=2e-4):
            raise ValueError('Las interacciones TreeSHAP no reproducen las contribuciones')
        aggregated=(membership.T @ vals[:,:-1,:-1]) @ membership
        totals+=np.abs(aggregated).sum(axis=0,dtype='float64')
    rows=[]
    for i,j in combinations(range(len(FEATURES)),2):
        rows.append({'variable_a':FEATURES[i],'variable_b':FEATURES[j],
                     'mean_abs_interaccion_shap':float((totals[i,j]+totals[j,i])/size)})
    pairs=pd.DataFrame(rows).sort_values('mean_abs_interaccion_shap',ascending=False)
    pairs.to_csv(out/'09_shap_interacciones.csv',index=False)
    return importance,pairs,len(x),size,float(np.max(np.abs(p-saved)))


def noise_analysis(path,summary,scores,out):
    histories={key:pd.read_csv(path/file, converters={'train_loss': csv_float, 'val_loss': csv_float}) for key,file in [('red_base','historial_red_base.csv'),('red_ruido','historial_red_ruido.csv')]}
    flips=pd.read_csv(path/'ruido_controlado.csv')
    if len(flips)!=summary['red_ruido']['flipped'] or flips.tx_id.duplicated().any() or not (flips.etiqueta_original.isin([0,1]) & (flips.etiqueta_invertida==1-flips.etiqueta_original)).all():
        raise ValueError('Registro de inversiones incompatible con el resumen')
    rows=[]
    for key,name in [('red_base',MAIN[2]),('red_ruido',MODELS[3])]:
        h=histories[key]; s=summary[key]
        if len(h)!=s['epochs'] or h.epoch.tolist()!=list(range(1,len(h)+1)):
            raise ValueError('Historial de épocas incompatible con resumen')
        selected=h[h.epoch==s['best_epoch']].iloc[0]
        # Repetir exactamente la definición operacional de la fase 3.
        t=h.train_loss.to_numpy(); v=h.val_loss.to_numpy(); detected=None
        for i in range(1,len(h)-5+1):
            j=int(np.argmin(v[:i])); sl=slice(i,i+5)
            if np.all(v[sl]>v[j]+1e-4) and np.all(t[sl]<t[j]-1e-4):
                detected=int(h.epoch.iloc[i]); break
        if detected!=s['divergence_epoch']:
            raise ValueError('La divergencia del historial no coincide con la fase 3')
        rows.append({'modelo':name,'epocas':len(h),'mejor_epoca':s['best_epoch'],
                     'inicio_divergencia':detected,'confirmada_en':detected+4 if detected is not None else None,
                     'val_loss_mejor':float(selected.val_loss),'val_loss_final':float(h.val_loss.iloc[-1]),
                     'delta_val_loss_final':float(h.val_loss.iloc[-1]-selected.val_loss),
                     'pr_auc_test':float(scores[(scores.split=='test')&(scores.modelo==name)].pr_auc.iloc[0])})
    noise=pd.DataFrame(rows); noise.to_csv(out/'10_ruido_epocas.csv',index=False)
    directions=flips.groupby(['etiqueta_original','etiqueta_invertida']).size().rename('n').reset_index()
    directions.to_csv(out/'11_ruido_direcciones.csv',index=False)
    return noise,directions,len(flips)


def figures(table,scores,groups,importance,pairs,noise,out,show):
    # Figura 15: comparar los umbrales especificados por el docente y el operativo.
    criteria=['0.50','0.65','0.82','operativo']; x=np.arange(len(criteria)); width=.24
    fig,axs=plt.subplots(1,2,figsize=(12,4.8))
    for i,name in enumerate(MAIN):
        d=table[(table.split=='test')&(table.modelo==name)].set_index('criterio').loc[criteria]
        for ax,col in zip(axs,['recall','fpr']):
            ax.bar(x+(i-1)*width,d[col]*100,width,label=LABEL[name],color=COLORS[i])
    for ax,col,limit in zip(axs,['Recall (%)','FPR (%)'],[80,1.5]):
        ax.axhline(limit,color='gray',ls='--',label=f'Objetivo: {limit:g}%')
        ax.set(xticks=x,xticklabels=['0.50','0.65','0.82','Operativo'],ylabel=col,xlabel='Umbral',ylim=(0,None))
        ax.legend(fontsize=8); ax.grid(axis='y',alpha=.2)
    fig.suptitle('Figura 15. Comparación de umbrales en prueba'); save(fig,out,'figura_15_umbrales.png',show)
    # Figura 16: costo operativo de perseguir 80% recall. Umbral se elige solo en val.
    fig,axs=plt.subplots(1,2,figsize=(12,4.8)); x=np.arange(len(MAIN))
    for i,split in enumerate(['val','test']):
        d=table[(table.split==split)&(table.criterio=='recall80_val')].set_index('modelo').loc[MAIN]
        for ax,col in zip(axs,['recall','fpr']):
            bars=ax.bar(x+(i-.5)*.34,d[col]*100,.34,label={'val':'Validación','test':'Prueba'}[split],color=['#5485b5','#d38c4b'][i])
            ax.bar_label(bars,fmt='%.1f%%',fontsize=8,padding=2)
    for ax,col,limit in zip(axs,['Recall (%)','FPR (%)'],[80,1.5]):
        ax.axhline(limit,ls='--',color='gray',label=f'Objetivo: {limit:g}%'); ax.set(xticks=x,xticklabels=[LABEL[m] for m in MAIN],ylabel=col,ylim=(0,105)); ax.legend(fontsize=8); ax.grid(axis='y',alpha=.2)
    fig.suptitle('Figura 16. Costo del umbral que alcanza 80% de Recall en validación'); save(fig,out,'figura_16_recall80.png',show)
    fig,ax=plt.subplots(figsize=(9,6)); d=importance.sort_values('mean_abs_shap')
    ax.barh(d.variable,d.mean_abs_shap,color=COLORS[0]); ax.set(xlabel='Media de |SHAP agrupado| (log-odds)',title='Figura 17. Importancia de variables de XGBoost (TreeSHAP, prueba)'); ax.grid(axis='x',alpha=.2)
    save(fig,out,'figura_17_shap_variables.png',show)
    fig,ax=plt.subplots(figsize=(10,6)); d=pairs.head(10).iloc[::-1]
    ax.barh(d.variable_a+' × '+d.variable_b,d.mean_abs_interaccion_shap,color=COLORS[2]); ax.set(xlabel='Media de |interacción SHAP por par| (log-odds)',title='Figura 18. Principales interacciones de XGBoost (TreeSHAP, prueba)'); ax.grid(axis='x',alpha=.2)
    save(fig,out,'figura_18_shap_interacciones.png',show)
    fig,ax=plt.subplots(figsize=(12,5)); x=np.arange(len(groups)); width=.20
    # Barras observadas y probabilidades medias por estrato, no equivalen a Recall.
    ax.bar(x-1.5*width,groups.tasa_observada*100,width,color='#707070',label='Fraude observado')
    for i,name in enumerate(MAIN):
        ax.bar(x+(i-.5)*width,groups['media_p_'+name]*100,width,label=LABEL[name],color=COLORS[i])
    ax.set(xticks=x,xticklabels=[f'{g}\nn={n:,}' for g,n in zip(groups.grupo,groups.n)],ylabel='Tasa observada o probabilidad media (%)',xlabel='M: monto alto; H: madrugada; R: riesgo histórico alto',title='Figura 19. Interacciones: fraude observado y riesgo estimado (prueba)'); ax.legend(fontsize=8); ax.grid(axis='y',alpha=.2)
    save(fig,out,'figura_19_interacciones_prueba.png',show)
    fig,axs=plt.subplots(1,2,figsize=(10,4.5)); x=np.arange(len(noise)); cols=[COLORS[2],COLORS[3]]
    for ax,col,label in zip(axs,['mejor_epoca','inicio_divergencia'],['Mejor época (validación)','Inicio de divergencia']):
        vals=pd.to_numeric(noise[col],errors='coerce'); bars=ax.bar(x,vals,color=cols,width=.5)
        for j,val in enumerate(vals):
            if pd.isna(val): ax.text(j,.2,'No detectada',ha='center',fontsize=9)
            else: ax.text(j,val+.3,f'{int(val)}',ha='center')
        ax.set(xticks=x,xticklabels=['Red base','Red + ruido'],ylabel='Época',title=label,ylim=(0,max(5, float(vals.max())+3) if vals.notna().any() else 5)); ax.grid(axis='y',alpha=.2)
    fig.suptitle('Figura 20. Efecto del ruido adicional sobre la convergencia'); save(fig,out,'figura_20_ruido_epocas.png',show)


def report(summary,table,scores,groups,excluded,importance,pairs,noise,directions,flipped,shap_n,pair_n,err,out):
    def percent(x): return f'{x*100:.3f}%'
    def fmt_epoch(x): return 'no detectada' if pd.isna(x) else str(int(x))
    lines=['========== RESULTADO FINAL: FINTECH ==========',
           'A1. OPTIMIZACIÓN DEL UMBRAL OPERATIVO',
           'Umbrales seleccionados exclusivamente en validación; evaluación posterior en prueba.',
           'Métricas relativas a etiquetas observadas, no al fraude verdadero anterior al ruido. FPR por transacción (no por cliente único).']
    for name in MAIN:
        op=table[(table.modelo==name)&(table.criterio=='operativo')].set_index('split'); r80=table[(table.modelo==name)&(table.criterio=='recall80_val')].set_index('split')
        v=op.loc['val']; t=op.loc['test']; a=r80.loc['val']; b=r80.loc['test']
        lines += [f'\n{LABEL[name]}: umbral operativo={v.threshold:.6f}; factible en validación={summary["thresholds"][name]["feasible_on_validation"]}.',
                  f'  Validación: Recall={percent(v.recall)}, FPR={percent(v.fpr)}. Prueba: Recall={percent(t.recall)}, FPR={percent(t.fpr)}.',
                  f'  Para alcanzar >=80% Recall en validación: umbral={a.threshold:.6f}, Recall={percent(a.recall)}, FPR mínimo={percent(a.fpr)}.',
                  f'  Ese mismo umbral en prueba: Recall={percent(b.recall)}, FPR={percent(b.fpr)}.',
                  '  Umbrales fijos (validación / prueba):']
        for criterion in ['0.50','0.65','0.82']:
            d=table[(table.modelo==name)&(table.criterio==criterion)].set_index('split')
            lines += [f'    {criterion}: Recall {percent(d.loc["val","recall"])} / {percent(d.loc["test","recall"])}; FPR {percent(d.loc["val","fpr"])} / {percent(d.loc["test","fpr"])}.']
    feasible=[LABEL[m] for m in MAIN if summary['thresholds'][m]['feasible_on_validation']]
    lines += ['\nModelos que satisfacen ambas restricciones en validación: '+(', '.join(feasible) if feasible else 'ninguno')+'.',
              '\nA2. NO LINEALIDAD DEL RIESGO', 'PR-AUC trapezoidal en prueba (Average Precision se conserva por separado):']
    s=scores[scores.split=='test'].set_index('modelo')
    for name in MAIN:
        r=s.loc[name]
        lines += [f'  {LABEL[name]}: {r.pr_auc:.6f}; delta frente a LR={r.delta_pr_auc_vs_lr:+.6f}; mejora relativa={r.mejora_relativa_pct:+.2f}%.']
    lines += [f'Referencia aleatoria (prevalencia de prueba): {s.loc[MAIN[0],"prevalencia"]:.6f}.',
              'Mayor PR-AUC entre los tres: '+LABEL[s.loc[MAIN].pr_auc.idxmax()]+'. Diferencias descriptivas: no se realizó prueba de significancia.',
              f'TreeSHAP: {shap_n:,} transacciones de prueba, {summary["xgb_best_trees"]} árboles; interacciones por pares: {pair_n:,} transacciones.',
              f'Máxima diferencia de probabilidad al reconstruir el modelo: {err:.2e}.',
              'Variables con mayor contribución absoluta media en XGBoost:']
    for r in importance.head(5).itertuples(): lines += [f'  {r.variable}: {r.mean_abs_shap:.6f} log-odds.']
    lines += ['Interacciones por pares de mayor magnitud:']
    for r in pairs.head(5).itertuples(): lines += [f'  {r.variable_a} × {r.variable_b}: {r.mean_abs_interaccion_shap:.6f} log-odds.']
    lines += ['Pares específicos de la pregunta A2:']
    for a,b in [('monto_log','hora'),('monto_log','riesgo_historico'),('hora','riesgo_historico'),('monto_log','categoria_mcc'),('hora','categoria_mcc'),('categoria_mcc','riesgo_historico')]:
        r=pairs[((pairs.variable_a==a)&(pairs.variable_b==b))|((pairs.variable_a==b)&(pairs.variable_b==a))].iloc[0]
        lines += [f'  {a} × {b}: {r.mean_abs_interaccion_shap:.6f} log-odds.']
    lines += [f'Grupos de riesgo definidos con P90 de entrenamiento. Se excluyen {excluded:,} registros de prueba con algún factor faltante (solo de este análisis).',
              'MCC categórica y riesgo histórico individual son variables distintas. Madrugada conserva la definición original 00:00–05:59.',
              'Grupos extremos (observado y probabilidades medias):']
    for row in groups.iloc[[0,7]].itertuples():
        lines += [f'  {row.grupo}: n={row.n:,}, fraudes={row.fraudes:,}, tasa={percent(row.tasa_observada)}; LR={percent(row.media_p_Regresion_Logistica)}, XGB={percent(row.media_p_XGBoost)}, Red={percent(row.media_p_Red_Neuronal)}.']
    lines += ['TreeSHAP explica contribuciones e interacciones del XGBoost, no causalidad ni una atribución exacta de la brecha de PR-AUC entre modelos. No se calcula SHAP de la red neuronal ni una interacción de tercer orden.',
              '\nA3. RESISTENCIA AL RUIDO DE ETIQUETA',
              f'Inversiones adicionales: {flipped:,}/{summary["splits"]["train"]["n"]:,} ({100*flipped/summary["splits"]["train"]["n"]:.4f}%). Solo entrenamiento.']
    for r in directions.itertuples(): lines += [f'  {r.etiqueta_original} -> {r.etiqueta_invertida}: {r.n:,}.']
    for r in noise.itertuples():
        lines += [f'  {LABEL[r.modelo]}: {r.epocas} épocas; mejor época={r.mejor_epoca}; inicio de divergencia={fmt_epoch(r.inicio_divergencia)}; confirmación={fmt_epoch(r.confirmada_en)}; val_loss mejor={r.val_loss_mejor:.6f}, final={r.val_loss_final:.6f}; PR-AUC prueba={r.pr_auc_test:.6f}.']
    delta=float(s.loc[MODELS[3],'pr_auc']-s.loc[MAIN[2],'pr_auc'])
    lines += [f'Delta PR-AUC por ruido adicional: {delta:+.6f}.',
              'Criterio: cinco épocas consecutivas con val_loss superior y train_loss inferior al punto de mínima pérdida de validación previo (tolerancia 0.0001). Se informa el inicio de esa ventana y cuándo puede confirmarse.',
              'No se conocen las etiquetas originalmente invertidas ni se dispone de verdad limpia. La divergencia indica sobreajuste observado, no demuestra memorizar esas etiquetas concretas. Un solo experimento con una semilla no establece robustez general.',
              'Limitaciones: caracterización previa sobre toda la base; no se ha validado el origen temporal de riesgo_historico; las contribuciones corresponden al modelo entrenado, no a causas del fraude. Las probabilidades no se recalibraron.',
              '\nNo se reentrenó ningún modelo. No se modificó la base SQLite.']
    text='\n'.join(lines)+'\n'
    (out/'12_respuestas_A1_A2_A3.txt').write_text(text,encoding='utf-8')
    print(text,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,default=ROOT/'resultados/fintech/entrenamiento')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'resultados/fintech/analisis')
    parser.add_argument('--shap-size',type=int,default=2000)
    parser.add_argument('--interaction-size',type=int,default=500)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--show',action='store_true')
    args=parser.parse_args()
    if min(args.shap_size,args.interaction_size,args.threads)<1: parser.error('Los tamaños y número de hilos deben ser positivos')
    if args.input_dir.resolve()==args.output_dir.resolve(): parser.error('Usar una carpeta de análisis distinta a la de entrenamiento')
    if not args.show: plt.switch_backend('Agg')
    out=args.output_dir; out.mkdir(parents=True,exist_ok=True)
    print('========== FASE 4: ANÁLISIS DE RESULTADOS FINTECH ==========',flush=True)
    summary,frames,saved=read_inputs(args.input_dir)
    print(f'Validación: {len(frames["val"]):,} | Prueba: {len(frames["test"]):,}',flush=True)
    table,scores=operational(summary,frames,saved,out)
    print('Métricas y matrices de confusión de la fase 3 verificadas.',flush=True)
    groups,excluded=group_analysis(frames['test'],out)
    importance,pairs,shap_n,pair_n,err=explain_xgb(args.input_dir,summary,frames['test'],out,args)
    noise,directions,flipped=noise_analysis(args.input_dir,summary,scores,out)
    print('Generando figuras 15 a 20...',flush=True)
    figures(table,scores,groups,importance,pairs,noise,out,args.show)
    report(summary,table,scores,groups,excluded,importance,pairs,noise,directions,flipped,shap_n,pair_n,err,out)
    metadata={'precision_probabilidades_recuperada':summary['probability_dtypes_recovered'],'muestra_shap':shap_n,'muestra_interacciones_shap':pair_n,'seed_shap':args.seed,'arboles_explicados':summary['xgb_best_trees'],
              'max_diferencia_probabilidad_xgb':err,'n_excluidos_interacciones':excluded,'p90_monto_train':summary['p90_monto'],
              'p90_riesgo_train':summary['p90_riesgo'],'criterio_divergencia':'5 épocas consecutivas; tolerancia 1e-4',
              'notas':'TreeSHAP de XGBoost en log-odds, agrupado por variable original. Interacciones por pares (no triple). Sin reentrenamiento.'}
    (out/'13_resumen_analisis.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(f'Archivos generados en: {out}',flush=True)


if __name__=='__main__':
    main()
