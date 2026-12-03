"""Fase 3 E-commerce: clasificación multiclase y comparación PCA (5 componentes).
Uso: OMP_NUM_THREADS=1 python ecommerce/03_entrenamiento.py
Requiere numpy, pandas, scikit-learn, xgboost, torch, matplotlib, joblib.
No modifica SQLite. No hay fechas: clasificación de riesgo observado, no pronóstico temporal.
"""
import os
# Antes de importar bibliotecas nativas. En macOS limitar OpenMP evita conflictos conocidos.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
import tempfile
import shutil
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, f1_score,
                             balanced_accuracy_score, confusion_matrix, log_loss, ConfusionMatrixDisplay)
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
TABLE = 'usuarios_limpios'
TARGET = 'riesgo_abandono'
CLASSES = [0, 1, 2]
LABELS = ['Bajo (0)', 'Medio (1)', 'Alto (2)']
NUM = ['edad','suscripcion_prime','total_sesiones','duracion_promedio_sesion',
       'promedio_paginas_vistas','tasa_rebote','cantidad_os_distintos','total_compras',
       'gasto_total_observado','ticket_promedio','dias_envio_promedio','tasa_devoluciones',
       'calificacion_promedio','sin_sesiones','sin_compras']
CAT = ['canal_adquisicion','dispositivo_os_principal']
FEATURES = NUM + CAT
KEY = ['tasa_rebote','duracion_promedio_sesion','dias_envio_promedio','tasa_devoluciones']
FULL = ['Regresion_Logistica','XGBoost','Red_Neuronal']
PCA_MODELS = ['Regresion_Logistica_PCA5','XGBoost_PCA5']
MODELS = FULL + PCA_MODELS
DISPLAY = dict(zip(MODELS,['Reg. Logística','XGBoost','Red Neuronal','Reg. Logística PCA5','XGBoost PCA5']))


def load_sample(path, size, seed):
    with closing(sqlite3.connect(path.resolve(strict=True).as_uri()+'?mode=ro',uri=True)) as conn:
        cols={r[1] for r in conn.execute(f'PRAGMA table_info({TABLE})')}
        required=set(['user_id',TARGET]+FEATURES)
        if not required<=cols: raise ValueError(f'Columnas faltantes: {required-cols}')
        total,unique=conn.execute(f'SELECT COUNT(*),COUNT(DISTINCT user_id) FROM {TABLE}').fetchone()
        if not total or total!=unique: raise ValueError('Se requiere una fila por usuario')
        ids=pd.read_sql_query(f'SELECT user_id FROM {TABLE} ORDER BY user_id',conn).user_id.to_numpy()
        chosen=np.sort(np.random.default_rng(seed).choice(ids,min(size,total),replace=False))
        conn.execute('CREATE TEMP TABLE sample_ids (user_id INTEGER PRIMARY KEY)')
        conn.executemany('INSERT INTO sample_ids VALUES (?)',((int(i),) for i in chosen))
        df=pd.read_sql_query(f'SELECT u.user_id, u.{TARGET}, '+', '.join('u."'+c+'"' for c in FEATURES)+f' FROM sample_ids s JOIN {TABLE} u USING(user_id) ORDER BY u.user_id',conn)
    if len(df)!=len(chosen) or df.user_id.duplicated().any(): raise ValueError('Muestra incompleta o duplicada')
    if not df[TARGET].isin(CLASSES).all() or set(df[TARGET])!=set(CLASSES): raise ValueError('Etiquetas inválidas o clases ausentes')
    for c in NUM:
        df[c]=pd.to_numeric(df[c],errors='raise').replace([np.inf,-np.inf],np.nan)
    for c in CAT:
        df[c]=df[c].astype(object).where(df[c].notna(),np.nan)
    return df,total


def split_data(df,seed):
    train,hold=train_test_split(df,test_size=.30,random_state=seed,stratify=df[TARGET])
    val,test=train_test_split(hold,test_size=.50,random_state=seed,stratify=hold[TARGET])
    splits={k:d.sort_values('user_id').reset_index(drop=True) for k,d in zip(['train','val','test'],[train,val,test])}
    ids=[set(d.user_id) for d in splits.values()]
    if any(ids[i]&ids[j] for i in range(3) for j in range(i+1,3)): raise ValueError('Fuga de usuarios entre particiones')
    return splits


def preprocessor():
    # Numéricas estandarizadas, categorías one-hot sin escalar; misma representación para todos.
    # Indicadores de faltantes permiten distinguir medianas imputadas de observaciones reales.
    return ColumnTransformer([
        ('num',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),('scale',StandardScaler())]),NUM),
        ('cat',Pipeline([('impute',SimpleImputer(strategy='constant',fill_value='__faltante__',keep_empty_features=True)),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),CAT)
    ],sparse_threshold=0)


def normalize_probs(p):
    p=np.asarray(p,dtype=np.float64)
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-5): raise ValueError('Probabilidades inválidas')
    # Corregir exclusivamente el redondeo de la suma float32, sin cambiar argmax.
    return p/p.sum(1,keepdims=True)


def evaluate(y,p):
    if p.shape!=(len(y),3): raise ValueError('Dimensiones de probabilidades inválidas')
    pred=p.argmax(1)
    precision,recall,f1,support=precision_recall_fscore_support(y,pred,labels=CLASSES,zero_division=0)
    metrics=dict(accuracy=accuracy_score(y,pred),balanced_accuracy=balanced_accuracy_score(y,pred),macro_precision=float(precision.mean()),macro_recall=float(recall.mean()),macro_f1=float(f1.mean()),weighted_f1=f1_score(y,pred,average='weighted'),log_loss=log_loss(y,p,labels=CLASSES))
    per=[dict(clase=c,precision=precision[c],recall=recall[c],f1=f1[c],soporte=int(support[c])) for c in CLASSES]
    return metrics,per,confusion_matrix(y,pred,labels=CLASSES),pred


def fit_neural(x,y,xv,yv,a,out):
    # Importación tardía: XGBoost termina antes de cargar PyTorch.
    import torch
    from torch import nn
    from torch.utils.data import DataLoader,TensorDataset
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    if a.device=='mps' and not torch.backends.mps.is_available(): raise RuntimeError('MPS no disponible; usar --device cpu')
    device=torch.device(a.device)
    model=nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,3)).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    lossfn=nn.CrossEntropyLoss()
    loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y.astype(np.int64))),batch_size=a.batch_size,shuffle=True,generator=torch.Generator().manual_seed(a.seed))
    def predict(z):
        model.eval(); chunks=[]
        with torch.no_grad():
            for i in range(0,len(z),8192):
                chunks.append(torch.softmax(model(torch.from_numpy(z[i:i+8192]).to(device)),dim=1).cpu().numpy())
        return np.concatenate(chunks)
    best=float('inf'); best_epoch=0; best_state=None; hist=[]
    for epoch in range(1,a.epochs+1):
        model.train(); batch_loss=0.
        for bx,by in loader:
            bx,by=bx.to(device),by.to(device)
            opt.zero_grad(set_to_none=True); loss=lossfn(model(bx),by); loss.backward(); opt.step(); batch_loss+=loss.item()*len(bx)
        pt,pv=predict(x),predict(xv)
        tl=log_loss(y,normalize_probs(pt),labels=CLASSES); vl=log_loss(yv,normalize_probs(pv),labels=CLASSES)
        hist.append(dict(epoch=epoch,train_loss=tl,val_loss=vl,train_batch_loss=batch_loss/len(y),val_macro_f1=f1_score(yv,pv.argmax(1),average='macro',labels=CLASSES,zero_division=0)))
        if vl<best:
            best=vl;best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch==1 or epoch%5==0: print(f'Red neuronal | época {epoch:3d} | train_loss={tl:.6f} | val_loss={vl:.6f} | mejor={best_epoch}',flush=True)
        if epoch>=50 and epoch-best_epoch>=a.patience: break
    model.load_state_dict(best_state)
    torch.save({'state_dict':best_state,'input_dim':x.shape[1],'hidden':[64,32],'classes':CLASSES},out/'red_neuronal.pt')
    history=pd.DataFrame(hist);history.to_csv(out/'historial_red_neuronal.csv',index=False)
    return predict,history,best_epoch


def save(fig,out,n,name,title,show):
    fig.suptitle(f'Figura {n}. {title}',fontsize=15,fontweight='bold');fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(out/f'figura_{n:02d}_{name}.png',dpi=180,bbox_inches='tight'); print(f'Figura {n}: {name}',flush=True)
    if show: plt.show()
    plt.close(fig)


def run(a,out):
    from xgboost import XGBClassifier
    print('========== FASE 3: ENTRENAMIENTO E-COMMERCE ==========',flush=True)
    df,total=load_sample(a.db,a.sample_size,a.seed)
    print(f'Base: {total:,} | Muestra: {len(df):,}',flush=True)
    splits=split_data(df,a.seed); del df
    ys={k:d[TARGET].to_numpy(dtype=np.int64) for k,d in splits.items()}
    stats=[]
    for k,d in splits.items():
        if set(ys[k])!=set(CLASSES): raise ValueError(f'{k}: faltan clases')
        counts=np.bincount(ys[k],minlength=3);print(f'{k}: {len(d):,} | clases: {counts.tolist()}',flush=True)
        for c,n in enumerate(counts): stats.append(dict(split=k,clase=c,n=int(n),porcentaje=100*n/len(d)))
        d.to_csv(out/f'datos_{k}.csv.gz',index=False,compression='gzip',float_format='%.17g')
    pd.DataFrame(stats).to_csv(out/'distribucion_splits.csv',index=False)
    pre=preprocessor();pre.fit(splits['train'][FEATURES]);joblib.dump(pre,out/'preprocesador.joblib')
    xs={k:np.ascontiguousarray(pre.transform(d[FEATURES]),dtype=np.float32) for k,d in splits.items()}
    names=pre.get_feature_names_out().tolist()
    print(f'Características codificadas: {len(names)}',flush=True)
    pd.DataFrame({'caracteristica':names}).to_csv(out/'caracteristicas_codificadas.csv',index=False)
    if not all(np.isfinite(x).all() for x in xs.values()): raise ValueError('Preprocesamiento produjo NaN/inf')
    # PCA ajustado solo en entrenamiento. No se agrega la etiqueta ni el identificador.
    pca=PCA(n_components=5,svd_solver='full',random_state=a.seed)
    pca.fit(xs['train']);joblib.dump(pca,out/'pca5.joblib')
    xp={k:np.ascontiguousarray(pca.transform(x),dtype=np.float32) for k,x in xs.items()}
    ratios=pca.explained_variance_ratio_.astype(float)
    variance=pd.DataFrame({'componente':np.arange(1,6),'varianza_explicada':ratios,'varianza_acumulada':np.cumsum(ratios)})
    variance.to_csv(out/'pca_varianza.csv',index=False)
    pd.DataFrame(pca.components_.T,index=names,columns=[f'PC{i}' for i in range(1,6)]).to_csv(out/'pca_coeficientes.csv',index_label='caracteristica')
    print(f'Varianza explicada por PCA5: {ratios.sum():.4%}',flush=True)
    metrics=[];perclass=[];cms=[];preds={k:pd.DataFrame({'user_id':splits[k].user_id,'riesgo_abandono':ys[k],'canal_adquisicion':splits[k].canal_adquisicion}) for k in ['val','test']}
    conf={}; info={}; histories={}
    def record(name,predict,arrays):
        for k in ['val','test']:
            probs=normalize_probs(predict(arrays[k]))
            m,per,cm,pred=evaluate(ys[k],probs)
            metrics.append(dict(split=k,modelo=name,representacion='PCA5' if name.endswith('PCA5') else 'Completa',**m))
            perclass.extend(dict(split=k,modelo=name,**r) for r in per)
            cms.extend(dict(split=k,modelo=name,real=i,predicho=j,n=int(cm[i,j])) for i in CLASSES for j in CLASSES)
            conf[k,name]=cm
            for c in CLASSES: preds[k][f'{name}_p{c}']=probs[:,c]
            preds[k][f'{name}_pred']=pred
        print(f'{name}: Macro F1 val={metrics[-2]["macro_f1"]:.6f} | test={metrics[-1]["macro_f1"]:.6f}',flush=True)
    # Ambos espacios reciben los mismos modelos LR/XGB y las mismas particiones.
    for suffix,arrays in [('',xs),('_PCA5',xp)]:
        name='Regresion_Logistica'+suffix;print(f'Entrenando {name}...',flush=True)
        lr=LogisticRegression(max_iter=300,solver='lbfgs',random_state=a.seed)
        lr.fit(arrays['train'],ys['train']);info[name]={'iteraciones':lr.n_iter_.tolist(),'max_iter':300}
        joblib.dump(lr,out/f'{name.lower()}.joblib');record(name,lr.predict_proba,arrays)
        name='XGBoost'+suffix;print(f'Entrenando {name}...',flush=True)
        xgb=XGBClassifier(objective='multi:softprob',num_class=3,eval_metric='mlogloss',n_estimators=a.trees,learning_rate=.05,max_depth=5,subsample=.85,colsample_bytree=.85,early_stopping_rounds=30,tree_method='hist',n_jobs=a.threads,random_state=a.seed)
        xgb.fit(arrays['train'],ys['train'],eval_set=[(arrays['val'],ys['val'])],verbose=50)
        info[name]={'mejor_arboles':int(xgb.best_iteration+1),'arboles_ejecutados':len(xgb.evals_result()['validation_0']['mlogloss']),'max_arboles':a.trees,'learning_rate':.05}
        hist=pd.DataFrame({'iteracion':np.arange(1,info[name]['arboles_ejecutados']+1),'val_loss':xgb.evals_result()['validation_0']['mlogloss']});hist.to_csv(out/f'historial_{name.lower()}.csv',index=False);histories[name]=hist
        xgb.save_model(out/f'{name.lower()}.json');record(name,xgb.predict_proba,arrays)
        del xgb,lr
    print('Entrenando Red Neuronal...',flush=True)
    predict,hist,best=fit_neural(xs['train'],ys['train'],xs['val'],ys['val'],a,out)
    info['Red_Neuronal']={'epocas':len(hist),'mejor_epoca':best,'min_epocas':50,'max_epocas':a.epochs}
    record('Red_Neuronal',predict,xs)
    met=pd.DataFrame(metrics);pc=pd.DataFrame(perclass)
    met.to_csv(out/'metricas.csv',index=False,float_format='%.17g');pc.to_csv(out/'metricas_por_clase.csv',index=False,float_format='%.17g');pd.DataFrame(cms).to_csv(out/'matrices_confusion.csv',index=False)
    for k,d in preds.items():d.to_csv(out/f'predicciones_{k}.csv.gz',index=False,compression='gzip',float_format='%.17g')
    # Selección del modelo completo SOLO en validación; prueba es evaluación posterior.
    winner=met.loc[(met.split=='val')&met.modelo.isin(FULL)].sort_values(['macro_f1','modelo'],ascending=[False,True]).iloc[0].modelo
    # B2: degradación emparejada, por modelo y sobre exactamente los mismos usuarios.
    comparisons=[]
    for k in ['val','test']:
        score=met[met.split==k].set_index('modelo').macro_f1
        for name in FULL[:2]:
            f0=float(score[name]);f5=float(score[name+'_PCA5']);comparisons.append(dict(split=k,modelo=name,macro_f1_completo=f0,macro_f1_pca5=f5,delta_pca_menos_completo=f5-f0,degradacion_pp=100*(f0-f5),degradacion_relativa_pct=100*(f0-f5)/f0 if f0 else np.nan))
    comp=pd.DataFrame(comparisons);comp.to_csv(out/'comparacion_pca.csv',index=False)
    # B3: FNR clase 2 por canal, denominador: usuarios observados clase 2.
    channels=[]
    for k,d in preds.items():
        for name in MODELS:
            for channel,g in d.groupby(d.canal_adquisicion.fillna('Desconocido'),sort=True):
                actual=g[TARGET].eq(2);n=int(actual.sum());fn=int((actual&g[f'{name}_pred'].ne(2)).sum())
                channels.append(dict(split=k,modelo=name,canal=channel,total=len(g),clase_2=n,falsos_negativos=fn,verdaderos_positivos=n-fn,fnr=fn/n if n else np.nan,recall_clase_2=1-fn/n if n else np.nan))
    channel_df=pd.DataFrame(channels);channel_df.to_csv(out/'falsos_negativos_canal.csv',index=False)
    # B1: importancia predictiva por permutación se hará en fase 4 con estos datos/modelos.
    print('Generando figuras 31 a 36...',flush=True)
    fig,ax=plt.subplots(figsize=(9,5)); x=np.arange(1,6);ax.bar(x,100*ratios,label='Individual');ax.plot(x,100*np.cumsum(ratios),'o-',label='Acumulada');ax.set(xticks=x,xlabel='Componente principal',ylabel='Varianza explicada (%)',ylim=(0,100));ax.legend();save(fig,out,31,'pca_varianza','Varianza explicada por cinco componentes (entrenamiento)',a.show)
    fig,ax=plt.subplots(figsize=(10,5));d=comp[comp.split=='test'];x=np.arange(len(d));ax.bar(x-.18,d.macro_f1_completo,.36,label='Completo');ax.bar(x+.18,d.macro_f1_pca5,.36,label='PCA5');ax.set(xticks=x,xticklabels=[DISPLAY[n] for n in d.modelo],ylabel='Macro F1',ylim=(0,1));ax.legend();save(fig,out,32,'comparacion_pca','Macro F1 con y sin PCA (prueba)',a.show)
    fig,axes=plt.subplots(1,3,figsize=(15,5));
    for ax,name in zip(axes,FULL): ConfusionMatrixDisplay(conf['test',name],display_labels=LABELS).plot(ax=ax,cmap='Blues',colorbar=False,values_format='d');ax.set_title(DISPLAY[name])
    save(fig,out,33,'confusion','Matrices de confusión de modelos completos (prueba)',a.show)
    fig,axes=plt.subplots(1,2,figsize=(13,5));axes[0].plot(hist.epoch,hist.train_loss,label='train_loss');axes[0].plot(hist.epoch,hist.val_loss,label='val_loss');axes[0].axvline(best,ls='--',color='gray',label=f'Mejor época: {best}');axes[0].set(xlabel='Época',ylabel='Log loss',title='Red neuronal');axes[0].legend()
    for name,h in histories.items():axes[1].plot(h.iteracion,h.val_loss,label=DISPLAY[name]);axes[1].axvline(info[name]['mejor_arboles'],ls=':',alpha=.5)
    axes[1].set(xlabel='Ronda de boosting',ylabel='Log loss de validación',title='XGBoost');axes[1].legend();save(fig,out,34,'convergencia','Curvas de aprendizaje y convergencia',a.show)
    fig,ax=plt.subplots(figsize=(11,5));x=np.arange(3);w=.24
    for i,name in enumerate(FULL):d=pc[(pc.split=='test')&(pc.modelo==name)].sort_values('clase');ax.bar(x+(i-1)*w,d.f1,w,label=DISPLAY[name])
    ax.set(xticks=x,xticklabels=LABELS,ylabel='F1 por clase',ylim=(0,1));ax.legend();save(fig,out,35,'f1_clases','Rendimiento por clase de los modelos completos (prueba)',a.show)
    fig,ax=plt.subplots(figsize=(11,5));d=channel_df[(channel_df.split=='test')&(channel_df.modelo==winner)].sort_values('fnr',ascending=False);bars=ax.bar(d.canal,100*d.fnr);ax.bar_label(bars,labels=[f'{v:.1%}\n(n={n:,})' for v,n in zip(d.fnr,d.clase_2)],padding=3,fontsize=8);ax.set(ylabel='Falsos negativos clase 2 (%)',ylim=(0,110));ax.tick_params(axis='x',rotation=20);ax.set_title(f'{DISPLAY[winner]} (selección por Macro F1 de validación)');save(fig,out,36,'fnr_canales','Tasa de falsos negativos de riesgo alto por canal (prueba)',a.show)
    summary={'total_base':total,'muestra':sum(map(len,splits.values())),'seed':a.seed,'splits':{k:len(d) for k,d in splits.items()},'features_raw':FEATURES,'features_encoded':names,'pca_components':5,'pca_variance_ratio':ratios.tolist(),'pca_variance_total':float(ratios.sum()),'modelos':info,'mejor_modelo_completo_validacion':winner,'probability_columns':'{modelo}_p0, _p1, _p2; float64 normalizado; argmax','preprocessing':'Mediana y escalado de numéricas con indicadores de nulos; one-hot sin escalar; PCA sobre representación completa; todo ajustado solo en train.','limitaciones':'Sin fechas: clasificación de riesgo observado, no predicción de transición temporal. EDA previa sobre base completa. Sin balanceo ni ruido añadido; origen de etiquetas no verificado.'}
    (out/'resumen_entrenamiento.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n========== RESULTADO FINAL ==========',flush=True)
    print(met[['split','modelo','accuracy','macro_precision','macro_recall','macro_f1','log_loss']].to_string(index=False))
    print('\nPCA:',variance.to_string(index=False));print('\nComparación PCA:',comp.to_string(index=False))
    print('\nF1 por clase (prueba):',pc[pc.split=='test'].to_string(index=False))
    print(f'\nModelo completo elegido en validación: {winner}');print(channel_df[(channel_df.split=='test')&(channel_df.modelo==winner)].to_string(index=False))
    print('\nConvergencia:',json.dumps(info,ensure_ascii=False,indent=2));print('Sin modificar SQLite; no se agregaron usuarios ni ruido.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',type=Path,default=ROOT/'resultados/ecommerce/etl/ecommerce_limpio.db')
    p.add_argument('--output-dir',type=Path,default=ROOT/'resultados/ecommerce/entrenamiento')
    p.add_argument('--sample-size',type=int,default=500000);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--epochs',type=int,default=100);p.add_argument('--trees',type=int,default=1000)
    p.add_argument('--batch-size',type=int,default=2048);p.add_argument('--patience',type=int,default=12)
    p.add_argument('--threads',type=int,default=1);p.add_argument('--device',choices=['cpu','mps'],default='cpu');p.add_argument('--show',action='store_true');p.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    if a.sample_size<100 or a.epochs<50 or not 800<=a.trees<=1000 or min(a.threads,a.batch_size,a.patience)<1:p.error('Muestra >=100, épocas >=50, árboles 800-1000 y demás parámetros positivos')
    if not a.show: plt.switch_backend('Agg')
    target=a.output_dir.resolve();target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() and (not target.is_dir() or (any(target.iterdir()) and not a.overwrite)):p.error(f'{target} ya contiene resultados; usar --overwrite para reemplazarlos tras ejecución exitosa')
    temp=Path(tempfile.mkdtemp(prefix='.entrenamiento_',dir=target.parent))
    try:
        with threadpool_limits(limits=a.threads):run(a,temp)
        if target.exists():
            # Conservar ejecución previa si se solicita reemplazo; nunca mezclar resultados.
            if any(target.iterdir()):
                backup=Path(tempfile.mkdtemp(prefix='entrenamiento_anterior_',dir=target.parent));backup.rmdir();target.rename(backup)
                print(f'Resultados anteriores conservados en: {backup}')
            else: target.rmdir()
        temp.rename(target)
    finally:
        if temp.exists():shutil.rmtree(temp)
    print(f'Resultados: {target}',flush=True)

if __name__=='__main__':main()
