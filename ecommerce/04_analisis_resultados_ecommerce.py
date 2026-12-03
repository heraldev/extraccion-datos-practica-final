"""Fase 4 E-commerce: responde B1, B2 y B3 sin reentrenar ni modificar SQLite.
Uso: OMP_NUM_THREADS=1 python ecommerce/04_analisis_resultados.py
Usa los artefactos exactos de 03_entrenamiento.py. Permuta variables observadas
sobre una muestra de prueba; no modifica faltantes ni ajusta modelos.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import argparse
import json
from pathlib import Path
import tempfile
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
    precision_recall_fscore_support, confusion_matrix, log_loss, roc_auc_score)
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
TARGET = 'riesgo_abandono'
CLASSES = [0,1,2]
FULL = ['Regresion_Logistica','XGBoost','Red_Neuronal']
MODELS = FULL + ['Regresion_Logistica_PCA5','XGBoost_PCA5']
DISPLAY = dict(zip(MODELS,['Reg. Logística','XGBoost','Red Neuronal','Reg. Logística PCA5','XGBoost PCA5']))
KEY = ['tasa_rebote','duracion_promedio_sesion','dias_envio_promedio','tasa_devoluciones']
SHORT = dict(zip(KEY,['Tasa de rebote','Duración media','Días de envío','Tasa de devoluciones']))
DIRECTION = dict(zip(KEY,[1,-1,1,1])) # Orientación descriptiva del riesgo creciente.
CAT = ['canal_adquisicion','dispositivo_os_principal']


def check(ok, msg):
    if not ok: raise ValueError(msg)


def close(a,b,msg,atol=1e-7):
    check(np.allclose(a,b,atol=atol,rtol=1e-7,equal_nan=True),msg)


def evaluate(y,p):
    pred=p.argmax(1)
    pr,rc,f,s=precision_recall_fscore_support(y,pred,labels=CLASSES,zero_division=0)
    return dict(accuracy=accuracy_score(y,pred),balanced_accuracy=balanced_accuracy_score(y,pred),macro_precision=pr.mean(),macro_recall=rc.mean(),macro_f1=f.mean(),weighted_f1=f1_score(y,pred,average='weighted'),log_loss=log_loss(y,p,labels=CLASSES)), (pr,rc,f,s),confusion_matrix(y,pred,labels=CLASSES)


def load_verify(src):
    summary=json.loads((src/'resumen_entrenamiento.json').read_text(encoding='utf-8'))
    met=pd.read_csv(src/'metricas.csv'); pc=pd.read_csv(src/'metricas_por_clase.csv'); cms=pd.read_csv(src/'matrices_confusion.csv')
    frames={}; rows=[]; ids=[]
    for split in ['val','test']:
        d=pd.read_csv(src/f'predicciones_{split}.csv.gz')
        raw=pd.read_csv(src/f'datos_{split}.csv.gz')
        check(len(d)==len(raw)==summary['splits'][split] and d.user_id.is_unique and raw.user_id.is_unique,f'{split}: tamaño/IDs incompatibles')
        raw=raw.set_index('user_id').loc[d.user_id].reset_index()
        check(np.array_equal(raw[TARGET],d[TARGET]),f'{split}: etiquetas incompatibles')
        check(np.array_equal(raw.canal_adquisicion.fillna('Desconocido'),d.canal_adquisicion.fillna('Desconocido')),f'{split}: canales incompatibles')
        y=d[TARGET].to_numpy(); check(set(y)==set(CLASSES),f'{split}: clases inválidas')
        ids.append(set(d.user_id)); frames[split]=(d,raw)
        for name in MODELS:
            p=d[[f'{name}_p{i}' for i in CLASSES]].to_numpy(dtype=np.float64)
            check(np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-6),f'{split}/{name}: probabilidades inválidas')
            check(np.array_equal(p.argmax(1),d[f'{name}_pred']),f'{split}/{name}: argmax no coincide')
            m, per, cm=evaluate(y,p)
            saved=met[(met.split==split)&(met.modelo==name)]
            check(len(saved)==1,f'{split}/{name}: métricas ausentes o duplicadas')
            for k,v in m.items(): close(v,saved.iloc[0][k],f'{split}/{name}: {k} no coincide')
            tab=pc[(pc.split==split)&(pc.modelo==name)].sort_values('clase')
            check(tab.clase.tolist()==CLASSES,f'{split}/{name}: clases faltantes')
            for k,v in zip(['precision','recall','f1','soporte'],per): close(v,tab[k].to_numpy(),f'{split}/{name}: {k} por clase no coincide')
            expected=cms[(cms.split==split)&(cms.modelo==name)].pivot(index='real',columns='predicho',values='n').reindex(index=CLASSES,columns=CLASSES).to_numpy()
            check(np.array_equal(expected,cm),f'{split}/{name}: matriz no coincide')
            rows.append(dict(split=split,modelo=name,**m))
    check(not ids[0]&ids[1],'Usuarios repetidos entre validación y prueba')
    winner=met[(met.split=='val')&met.modelo.isin(FULL)].sort_values(['macro_f1','modelo'],ascending=[False,True]).iloc[0].modelo
    check(winner==summary['mejor_modelo_completo_validacion'],'Modelo seleccionado no coincide con fase 3')
    print('Verificadas 10 matrices de confusión, métricas globales y por clase; modelo:',winner,flush=True)
    return summary,pd.DataFrame(rows),pc,frames,winner


def prediction_function(src,winner,pre,features,threads):
    if winner=='XGBoost':
        from xgboost import XGBClassifier
        model=XGBClassifier(n_jobs=threads);model.load_model(src/'xgboost.json');model.set_params(n_jobs=threads)
        pred=model.predict_proba # sklearn usa best_iteration automáticamente.
    elif winner=='Regresion_Logistica':
        model=joblib.load(src/'regresion_logistica.joblib');pred=model.predict_proba
    else:
        import torch
        from torch import nn
        torch.set_num_threads(threads)
        state=torch.load(src/'red_neuronal.pt',map_location='cpu',weights_only=True)
        model=nn.Sequential(nn.Linear(state['input_dim'],64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,3))
        model.load_state_dict(state['state_dict']);model.eval()
        def pred(x):
            with torch.no_grad():return torch.softmax(model(torch.from_numpy(x)),dim=1).numpy()
    def predict(raw):
        d=raw[features].copy()
        for c in CAT: d[c]=d[c].astype(object).where(d[c].notna(),np.nan)
        x=np.ascontiguousarray(pre.transform(d),dtype=np.float32)
        p=np.asarray(pred(x),dtype=np.float64)
        return p/p.sum(1,keepdims=True)
    return predict


def analyze_b1(src,out,frames,summary,winner,a):
    d,raw=frames['test'];rng=np.random.default_rng(a.seed)
    # Muestra aleatoria sin reemplazo de prueba, misma para todas las permutaciones.
    idx=np.sort(rng.choice(len(d),min(a.permutation_size,len(d)),replace=False));raw_s=raw.iloc[idx].reset_index(drop=True);d_s=d.iloc[idx].reset_index(drop=True)
    y=raw_s[TARGET].to_numpy();check(set(y)==set(CLASSES),'Muestra de permutación sin alguna clase')
    pre=joblib.load(src/'preprocesador.joblib'); features=summary['features_raw']
    check(pre.get_feature_names_out().tolist()==summary['features_encoded'],'Preprocesador no coincide')
    predict=prediction_function(src,winner,pre,features,a.threads)
    p=predict(raw_s); saved=d_s[[f'{winner}_p{i}' for i in CLASSES]].to_numpy()
    close(p,saved,'Modelo/preprocesador no reproduce probabilidades de prueba',atol=2e-6)
    check(np.array_equal(p.argmax(1),d_s[f'{winner}_pred']),'Modelo no reproduce clases de prueba')
    base1=f1_score(y==1,p.argmax(1)==1,zero_division=0);base_macro=f1_score(y,p.argmax(1),labels=CLASSES,average='macro',zero_division=0)
    rows=[]; reps=[]; pair=[]
    print(f'B1: permutación de {len(idx):,} usuarios de prueba ({a.repeats} repeticiones por variable)...',flush=True)
    for c in KEY:
        values=raw_s[c].to_numpy(copy=True); valid=np.flatnonzero(pd.notna(values));check(len(valid)>1,f'{c}: valores insuficientes')
        drops=[]; macros=[]
        for i in range(a.repeats):
            z=raw_s.copy(); vals=values.copy();vals[valid]=rng.permutation(vals[valid]);z[c]=vals
            pred=predict(z).argmax(1)
            drop=base1-f1_score(y==1,pred==1,zero_division=0);dm=base_macro-f1_score(y,pred,labels=CLASSES,average='macro',zero_division=0)
            drops.append(drop);macros.append(dm);reps.append(dict(variable=c,repeticion=i+1,caida_f1_clase1=drop,caida_macro_f1=dm))
        rows.append(dict(variable=c,n_muestra=len(idx),n_validos=len(valid),f1_clase1_base=base1,macro_f1_base=base_macro,caida_f1_clase1_media=np.mean(drops),caida_f1_clase1_std=np.std(drops,ddof=1),caida_macro_f1_media=np.mean(macros)))
        # AUC univariada en prueba completa, riesgo creciente (1 frente a 0; 2 frente a 1).
        for low,high in [(0,1),(1,2)]:
            g=raw.loc[raw[TARGET].isin([low,high]),[TARGET,c]].dropna();n0=int((g[TARGET]==low).sum());n1=int((g[TARGET]==high).sum())
            auc=roc_auc_score(g[TARGET]==high,DIRECTION[c]*g[c]) if n0 and n1 else np.nan
            pair.append(dict(variable=c,comparacion=f'{high}_vs_{low}',n_clase_baja=n0,n_clase_alta=n1,auc_univariada=auc))
    imp=pd.DataFrame(rows).sort_values('caida_f1_clase1_media',ascending=False);pairs=pd.DataFrame(pair)
    imp.to_csv(out/'01_importancia_clase1.csv',index=False);pd.DataFrame(reps).to_csv(out/'02_permutaciones.csv',index=False);pairs.to_csv(out/'03_auc_pares.csv',index=False)
    return imp,pairs


def analyze_b2(src,out,summary,metrics):
    variance=pd.read_csv(src/'pca_varianza.csv');pca=joblib.load(src/'pca5.joblib')
    check(variance.componente.tolist()==[1,2,3,4,5] and pca.n_components_==5,'PCA incompatible')
    close(variance.varianza_explicada,pca.explained_variance_ratio_,'Varianza PCA incompatible')
    close(variance.varianza_acumulada,np.cumsum(pca.explained_variance_ratio_.astype(float)),'Varianza acumulada incompatible')
    close(variance.varianza_explicada,summary['pca_variance_ratio'],'Resumen PCA incompatible')
    rows=[]
    for split in ['val','test']:
        scores=metrics[metrics.split==split].set_index('modelo').macro_f1
        for name in FULL[:2]:
            f0=scores[name];f5=scores[name+'_PCA5'];rows.append(dict(split=split,modelo=name,macro_f1_completo=f0,macro_f1_pca5=f5,degradacion_pp=100*(f0-f5),degradacion_relativa_pct=100*(f0-f5)/f0))
    comp=pd.DataFrame(rows); saved=pd.read_csv(src/'comparacion_pca.csv').set_index(['split','modelo']).loc[comp.set_index(['split','modelo']).index]
    for c in ['macro_f1_completo','macro_f1_pca5','degradacion_pp','degradacion_relativa_pct']:close(comp[c],saved[c],f'Comparación PCA incompatible: {c}')
    variance.to_csv(out/'04_varianza_pca.csv',index=False);comp.to_csv(out/'05_comparacion_pca.csv',index=False)
    # Coeficientes de los autovectores, no correlaciones variable-componente.
    coefs=pd.DataFrame(pca.components_.T,index=summary['features_encoded'],columns=[f'PC{i}' for i in range(1,6)]);coefs.to_csv(out/'06_coeficientes_pca.csv',index_label='caracteristica')
    return variance,comp,coefs


def wilson(k,n):
    if not n:return np.nan,np.nan
    z=1.95996398454;p=k/n;den=1+z*z/n;center=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0,center-half),min(1,center+half)


def analyze_b3(src,out,frames):
    rows=[]
    for split,(d,_) in frames.items():
        for name in MODELS:
            for channel,g in d.groupby(d.canal_adquisicion.fillna('Desconocido'),sort=True):
                actual=g[TARGET].eq(2);n=int(actual.sum());pred=g[f'{name}_pred'];fn=int((actual&pred.ne(2)).sum());lo,hi=wilson(fn,n)
                rows.append(dict(split=split,modelo=name,canal=channel,total=len(g),clase_2=n,prevalencia_clase2=n/len(g),falsos_negativos=fn,verdaderos_positivos=n-fn,fnr=fn/n if n else np.nan,recall_clase_2=1-fn/n if n else np.nan,fnr_ic95_inf=lo,fnr_ic95_sup=hi,fn_clasificado_bajo=int((actual&pred.eq(0)).sum()),fn_clasificado_medio=int((actual&pred.eq(1)).sum())))
    tab=pd.DataFrame(rows);keys=['split','modelo','canal'];saved=pd.read_csv(src/'falsos_negativos_canal.csv').set_index(keys).loc[tab.set_index(keys).index]
    for c in ['total','clase_2','falsos_negativos','verdaderos_positivos','fnr','recall_clase_2']:close(tab[c],saved[c],f'Falsos negativos incompatibles: {c}')
    tab.to_csv(out/'07_falsos_negativos_canal.csv',index=False)
    return tab


def save(fig,out,n,name,title,show):
    fig.suptitle(f'Figura {n}. {title}',fontsize=14,fontweight='bold');fig.tight_layout(rect=(0,0,1,.94));fig.savefig(out/f'figura_{n:02d}_{name}.png',dpi=180,bbox_inches='tight');print(f'Figura {n}: {name}',flush=True)
    if show:plt.show()
    plt.close(fig)


def figures(out,a,imp,pairs,comp,coefs,channels,winner):
    d=imp.iloc[::-1];fig,ax=plt.subplots(figsize=(9,4.5));ax.barh([SHORT[v] for v in d.variable],100*d.caida_f1_clase1_media,xerr=100*d.caida_f1_clase1_std,capsize=4);ax.axvline(0,color='gray',ls='--');ax.set_xlabel('Caída de F1 clase 1 (puntos porcentuales; media ± DE)');ax.set_title(f'{DISPLAY[winner]} | {int(d.n_muestra.iloc[0]):,} usuarios; {a.repeats} permutaciones');save(fig,out,37,'importancia_clase1','Importancia predictiva para riesgo medio (prueba)',a.show)
    fig,ax=plt.subplots(figsize=(9,5));p=pairs.pivot(index='variable',columns='comparacion',values='auc_univariada').reindex(KEY);x=np.arange(len(p));ax.bar(x-.18,p['1_vs_0'],.36,label='Medio vs. bajo');ax.bar(x+.18,p['2_vs_1'],.36,label='Alto vs. medio');ax.axhline(.5,ls='--',color='gray');ax.set(xticks=x,xticklabels=[SHORT[v] for v in p.index],ylabel='ROC-AUC univariada',ylim=(0,1));ax.legend();save(fig,out,38,'auc_variables','Separación de clases adyacentes por variable (prueba)',a.show)
    # Mostrar coeficientes principales por componente, con signo arbitrario del PCA.
    fig,axes=plt.subplots(1,5,figsize=(16,5));
    for ax,c in zip(axes,coefs.columns):
        z=coefs[c];top=z.loc[z.abs().nlargest(5).index].sort_values();ax.barh([s.replace('num__','').replace('cat__','').replace('missingindicator_','nulo: ') for s in top.index],top);ax.axvline(0,color='gray',lw=.8);ax.set_title(c);ax.tick_params(axis='y',labelsize=7);ax.set_xlim(-1,1)
    save(fig,out,39,'pca_coeficientes','Principales coeficientes de los cinco componentes',a.show)
    fig,ax=plt.subplots(figsize=(8,4));d=comp[comp.split=='test'];bars=ax.bar([DISPLAY[n] for n in d.modelo],d.degradacion_pp);ax.bar_label(bars,fmt='%.2f pp',padding=3);ax.axhline(0,color='gray');ax.set_ylabel('Macro F1 completo menos PCA5 (pp)');ax.margins(y=.22);save(fig,out,40,'degradacion_pca','Costo predictivo de reducir a cinco componentes (prueba)',a.show)
    d=channels[(channels.split=='test')&(channels.modelo==winner)].sort_values('fnr',ascending=False);fig,axes=plt.subplots(1,2,figsize=(12,5));x=np.arange(len(d));v=d.fnr.to_numpy();lo=d.fnr_ic95_inf.to_numpy();hi=d.fnr_ic95_sup.to_numpy();axes[0].bar(x,100*v,yerr=100*np.vstack([np.maximum(0,v-lo),np.maximum(0,hi-v)]),capsize=4);axes[0].set(ylabel='FNR clase 2 (%)',title='Tasa e IC 95% (Wilson)');bars=axes[1].bar(x,d.falsos_negativos);axes[1].bar_label(bars,padding=3,fontsize=8);axes[1].set(ylabel='Usuarios',title='Cantidad de falsos negativos');axes[1].margins(y=.15)
    for ax in axes:ax.set_xticks(x,d.canal,rotation=35,ha='right')
    save(fig,out,41,'fnr_tasa_cantidad',f'Falsos negativos por canal: tasa y volumen ({DISPLAY[winner]})',a.show)
    fig,ax=plt.subplots(figsize=(10,5));b=ax.bar(d.canal,d.fn_clasificado_medio,label='Predicho medio (1)');ax.bar(d.canal,d.fn_clasificado_bajo,bottom=d.fn_clasificado_medio,label='Predicho bajo (0)');ax.set_ylabel('Usuarios de riesgo alto no detectados');ax.tick_params(axis='x',rotation=25);ax.legend();save(fig,out,42,'destino_falsos_negativos','Clases asignadas a los falsos negativos de riesgo alto (prueba)',a.show)


def report(out,summary,metrics,pc,winner,imp,pairs,var,comp,channels):
    lines=['Ajuste y selección de modelos realizados en entrenamiento/validación en fase 3. Sin reentrenamiento.','', 'B1. DETECCIÓN TEMPRANA DE TRANSICIÓN',f'Modelo completo seleccionado por Macro F1 de validación: {DISPLAY[winner]}.']
    for _,r in pc[(pc.split=='test')&(pc.clase==1)&pc.modelo.isin(FULL)].iterrows():lines.append(f"{DISPLAY[r.modelo]}: Precision={r.precision:.4%}, Recall={r.recall:.4%}, F1={r.f1:.4%} para clase 1; n={int(r.soporte):,}.")
    lines.append('Importancia por permutación de valores observados (faltantes fijos); caída de F1 de clase 1:')
    for _,r in imp.iterrows():lines.append(f"  {r.variable}: {100*r.caida_f1_clase1_media:.4f} pp ± {100*r.caida_f1_clase1_std:.4f} pp; n válido={int(r.n_validos):,}.")
    lines.append('AUC univariada de las clases adyacentes, sobre valores observados:')
    for _,r in pairs.iterrows():lines.append(f"  {r.variable} {r.comparacion}: {r.auc_univariada:.5f} (n={int(r.n_clase_baja+r.n_clase_alta):,}).")
    lines.extend(['Sin fechas ni etiquetas longitudinales: se distingue riesgo medio observado, no se demuestra transición futura. Las importancias dependen del modelo y de variables correlacionadas; no son causales. La AUC por pares usa denominadores distintos según faltantes.', '', 'B2. IMPACTO DEL ESPACIO LATENTE (PCA)',f"Varianza acumulada: {var.varianza_acumulada.iloc[-1]:.4%}; varianza no representada: {1-var.varianza_acumulada.iloc[-1]:.4%}."])
    for _,r in var.iterrows():lines.append(f"  PC{int(r.componente)}: individual={r.varianza_explicada:.4%}; acumulada={r.varianza_acumulada:.4%}.")
    for _,r in comp.iterrows():lines.append(f"  {r.split} {DISPLAY[r.modelo]}: F1 completo={r.macro_f1_completo:.6f}, PCA5={r.macro_f1_pca5:.6f}; degradación={r.degradacion_pp:.4f} pp ({r.degradacion_relativa_pct:.4f}% relativa).")
    lines.extend(['Varianza de la representación preprocesada (numéricas escaladas, one-hot sin escalar), no porcentaje de información de la etiqueta. PCA ajustado solo con entrenamiento; coeficientes de autovectores de signo arbitrario. Diferencias descriptivas.', '', 'B3. SEGMENTACIÓN POR CANAL DE ADQUISICIÓN',f'Modelo: {DISPLAY[winner]}; FNR = FN/(FN+TP) para la clase 2.'])
    d=channels[(channels.split=='test')&(channels.modelo==winner)].sort_values('fnr',ascending=False)
    for _,r in d.iterrows():lines.append(f"  {r.canal}: FNR={r.fnr:.4%} (IC95% Wilson {r.fnr_ic95_inf:.2%}–{r.fnr_ic95_sup:.2%}); FN={int(r.falsos_negativos):,}/{int(r.clase_2):,}; predicho bajo={int(r.fn_clasificado_bajo)}, medio={int(r.fn_clasificado_medio)}.")
    focus=d[d.canal.isin(['Social_Ads','Paid_Search','Organico'])].dropna(subset=['fnr'])
    top=focus.iloc[0] if len(focus) else None;volume=d.sort_values('falsos_negativos',ascending=False).iloc[0]
    lines.extend([f"Mayor tasa entre los canales solicitados disponibles: {top.canal} ({top.fnr:.4%})." if top is not None else "No hay canales solicitados con casos de clase 2.",f"Mayor volumen absoluto entre todos los canales: {volume.canal} ({int(volume.falsos_negativos):,}).",'Propuesta: revisar alertas y contactar perfiles de riesgo medio en el canal con mayor FNR; priorizar capacidad de revisión en el canal con mayor volumen. Validar cualquier umbral por canal con validación y medir falsos positivos y costos antes de desplegar. IC descriptivos, no pruebas de diferencias entre canales.', '', 'Limitaciones: EDA previa sobre base completa; sin prueba temporal; no se verificó cómo se construyeron las etiquetas; resultados relativos a riesgo observado. No se modificó SQLite ni se reentrenó ningún modelo.'])
    text='\n'.join(lines);(out/'08_respuestas_B1_B2_B3.txt').write_text(text+'\n',encoding='utf-8');print('\n========== RESULTADO FINAL: E-COMMERCE ==========',flush=True);print(text,flush=True)
    info={'modelo_elegido':winner,'varianza_pca5':float(var.varianza_acumulada.iloc[-1]),'mayor_importancia_clase1':str(imp.iloc[0].variable),'mayor_fnr_canales_solicitados':str(top.canal) if top is not None else None,'mayor_volumen_fn':str(volume.canal),'n_permutacion':int(imp.iloc[0].n_muestra),'sin_reentrenamiento':True}
    (out/'09_resumen_analisis.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--training-dir',type=Path,default=ROOT/'resultados/ecommerce/entrenamiento');p.add_argument('--output-dir',type=Path,default=ROOT/'resultados/ecommerce/analisis');p.add_argument('--permutation-size',type=int,default=12000);p.add_argument('--repeats',type=int,default=5);p.add_argument('--seed',type=int,default=42);p.add_argument('--threads',type=int,default=1);p.add_argument('--show',action='store_true');p.add_argument('--overwrite',action='store_true');a=p.parse_args()
    if a.permutation_size<100 or a.repeats<2 or a.threads<1:p.error('Muestra >=100, repeticiones >=2, hilos >=1')
    if not a.show:plt.switch_backend('Agg')
    src=a.training_dir.resolve();target=a.output_dir.resolve();check(src!=target and src not in target.parents and target not in src.parents,'Directorios de entrenamiento y análisis deben ser independientes')
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() and (not target.is_dir() or (any(target.iterdir()) and not a.overwrite)):p.error(f'{target} contiene resultados; use --overwrite para reemplazar conservando respaldo')
    temp=Path(tempfile.mkdtemp(prefix='.analisis_',dir=target.parent))
    try:
        with threadpool_limits(limits=a.threads):
            print('========== FASE 4: ANÁLISIS E-COMMERCE ==========',flush=True)
            summary,metrics,pc,frames,winner=load_verify(src)
            imp,pairs=analyze_b1(src,temp,frames,summary,winner,a)
            var,comp,coefs=analyze_b2(src,temp,summary,metrics)
            channels=analyze_b3(src,temp,frames)
            figures(temp,a,imp,pairs,comp,coefs,channels,winner)
            report(temp,summary,metrics,pc,winner,imp,pairs,var,comp,channels)
        if target.exists():
            if any(target.iterdir()):
                backup=Path(tempfile.mkdtemp(prefix='analisis_anterior_',dir=target.parent));backup.rmdir();target.rename(backup);print('Respaldo:',backup)
            else:target.rmdir()
        temp.rename(target)
    finally:
        if temp.exists():shutil.rmtree(temp)
    print('Archivos generados en:',target,flush=True)

if __name__=='__main__':main()
