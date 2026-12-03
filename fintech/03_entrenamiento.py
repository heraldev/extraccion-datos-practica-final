"""Fintech Fase 3: clasificación binaria, evaluación temporal y ruido controlado.
Ejecutar: python fintech/03_entrenamiento.py [--sample-size 500000] [--show]
Requiere numpy pandas scikit-learn xgboost torch matplotlib joblib.
No modifica SQLite. Las métricas usan etiquetas observadas, no verdad limpia.
"""
import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
import copy
import numpy as np
import pandas as pd
import joblib
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, average_precision_score, precision_recall_curve, auc,
    roc_curve, roc_auc_score, log_loss)
from xgboost import XGBClassifier
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
NUM = ['edad','ingreso_anual','score_buro','antiguedad_meses','monto_log',
       'intentos_pin','riesgo_historico']
CAT = ['moneda','dispositivo','segmento','categoria_mcc','pais','hora','dia_semana']
FEATURES = NUM + CAT
META = ['tx_id','timestamp','is_fraud','monto','es_madrugada']
COLS = META + FEATURES
SEED = 42


def load_sample(path, size, seed):
    with closing(sqlite3.connect(path.resolve(strict=True).as_uri()+'?mode=ro',uri=True)) as con:
        n = con.execute('SELECT COUNT(*) FROM transacciones_limpias').fetchone()[0]
        if n == 0: raise ValueError('Base sin datos')
        positions = np.sort(np.random.default_rng(seed).choice(n,min(size,n),replace=False))
        parts=[]; offset=0
        for chunk in pd.read_sql_query(f'SELECT {", ".join(COLS)} FROM transacciones_limpias ORDER BY tx_id',con,chunksize=100000):
            a,b=np.searchsorted(positions,[offset,offset+len(chunk)])
            if b>a: parts.append(chunk.iloc[positions[a:b]-offset].copy())
            offset += len(chunk)
        if offset != n: raise RuntimeError('La base cambió durante la lectura')
    df=pd.concat(parts,ignore_index=True)
    for c in NUM+['monto','hora','dia_semana']:
        df[c]=pd.to_numeric(df[c],errors='coerce').replace([np.inf,-np.inf,999999.9],np.nan)
    # Recalcular monto_log: también protege si se usa el ETL anterior.
    df['monto']=df['monto'].where(df['monto']>=0)
    df['monto_log']=np.log1p(df['monto'])
    for c in CAT:
        df[c]=df[c].map(lambda v: str(int(v)) if c in ('hora','dia_semana') and pd.notna(v) else str(v) if pd.notna(v) else np.nan)
    df['timestamp']=pd.to_datetime(df.timestamp,errors='coerce')
    before=len(df); df=df.dropna(subset=['timestamp']).copy()
    if not df.is_fraud.isin([0,1]).all(): raise ValueError('Etiquetas inválidas')
    print(f'Base: {n:,} | muestra: {before:,} | fechas inválidas excluidas: {before-len(df):,}',flush=True)
    return df.sort_values(['timestamp','tx_id']).reset_index(drop=True), n, before-len(df)


def split_temporal(df):
    # Cortes por día: ningún día se comparte entre conjuntos.
    days=df.timestamp.dt.normalize()
    if len(df)<100: raise ValueError('Muestra demasiado pequeña')
    d1=days.iloc[int(len(df)*.70)]; d2=days.iloc[int(len(df)*.85)]
    splits=[df[days<d1].copy(),df[(days>=d1)&(days<d2)].copy(),df[days>=d2].copy()]
    for name, d in zip(['train','val','test'],splits):
        if d.is_fraud.nunique()!=2: raise ValueError(f'{name}: se requieren ambas clases y suficientes fechas')
        print(f'{name}: {len(d):,} | {d.timestamp.min()} a {d.timestamp.max()} | fraude {d.is_fraud.mean():.4%}',flush=True)
    return splits


def preprocessor():
    return ColumnTransformer([
        ('num',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),('scale',StandardScaler())]),NUM),
        ('cat',Pipeline([('impute',SimpleImputer(strategy='constant',fill_value='__faltante__')),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),CAT)
    ],sparse_threshold=0)


def network(n):
    return nn.Sequential(nn.Linear(n,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))


def predict_nn(model,x,device,batch=8192):
    model.eval(); out=[]
    with torch.no_grad():
        for a in range(0,len(x),batch):
            out.append(torch.sigmoid(model(torch.from_numpy(x[a:a+batch]).to(device)).flatten()).cpu().numpy())
    return np.concatenate(out)


def fit_nn(x,y,xv,yv,args,device,name):
    torch.manual_seed(args.seed)
    model=network(x.shape[1]).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    lossfn=nn.BCEWithLogitsLoss()
    ds=TensorDataset(torch.from_numpy(x),torch.from_numpy(y.astype('float32')))
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=True,generator=torch.Generator().manual_seed(args.seed))
    best=float('inf'); best_epoch=0; best_state=None; history=[]
    for epoch in range(1,args.epochs+1):
        model.train(); total=0.
        for bx,by in loader:
            bx,by=bx.to(device),by.to(device)
            opt.zero_grad(set_to_none=True); loss=lossfn(model(bx).flatten(),by)
            loss.backward(); opt.step(); total+=loss.item()*len(bx)
        # Evaluación con los pesos al final de la época para ambos conjuntos.
        pt=predict_nn(model,x,device); pv=predict_nn(model,xv,device)
        tl=log_loss(y,pt,labels=[0,1]); vl=log_loss(yv,pv,labels=[0,1])
        history.append({'epoch':epoch,'train_loss':tl,'val_loss':vl,'train_batch_loss':total/len(y)})
        if vl < best-1e-5:
            best=vl; best_epoch=epoch; best_state=copy.deepcopy({k:v.detach().cpu() for k,v in model.state_dict().items()})
        if epoch==1 or epoch%5==0:
            print(f'{name} | época {epoch:3d} | train_loss={tl:.6f} | val_loss={vl:.6f} | mejor={best_epoch}',flush=True)
        if epoch>=50 and epoch-best_epoch>=args.patience: break
    model.load_state_dict(best_state)
    return model,pd.DataFrame(history),best_epoch


def divergence(h,window=5):
    # Primera época de cinco consecutivas con deterioro en val y mejora en train
    # respecto al mínimo de validación previo; criterio operativo, no prueba de ruido.
    t=h.train_loss.to_numpy(); v=h.val_loss.to_numpy()
    for i in range(1,len(h)-window+1):
        j=int(np.argmin(v[:i])); sl=slice(i,i+window)
        if np.all(v[sl]>v[j]+1e-4) and np.all(t[sl]<t[j]-1e-4): return int(h.epoch.iloc[i])
    return None


def choose_threshold(y,p):
    fpr,tpr,thr=roc_curve(y,p,drop_intermediate=False)
    feasible=np.flatnonzero((fpr<.015)&(tpr>=.80)&np.isfinite(thr))
    valid=feasible if len(feasible) else np.flatnonzero((fpr<.015)&np.isfinite(thr))
    if not len(valid): return float(np.nextafter(float(np.max(p)),np.inf)),False
    # Maximizar recall bajo restricción, desempatar por menor FPR y mayor umbral.
    i=sorted(valid,key=lambda j:(-tpr[j],fpr[j],-thr[j]))[0]
    return float(thr[i]),bool(len(feasible))


def metrics(y,p,t):
    pred=(p>=t).astype('int8'); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    pr,rc,_=precision_recall_curve(y,p)
    return dict(threshold=float(t),accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),
        recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),
        fpr=float(fp/(fp+tn)),pr_auc=auc(rc,pr),average_precision=average_precision_score(y,p),
        roc_auc=roc_auc_score(y,p),log_loss=log_loss(y,p,labels=[0,1]),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))


def plot_save(fig,out,name,show):
    fig.tight_layout(); fig.savefig(out/name,dpi=160,bbox_inches='tight')
    if show: plt.show()
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'resultados/fintech/etl/fintech_limpio.db')
    p.add_argument('--output-dir',type=Path,default=ROOT/'resultados/fintech/entrenamiento')
    p.add_argument('--sample-size',type=int,default=500000)
    p.add_argument('--epochs',type=int,default=100); p.add_argument('--patience',type=int,default=12)
    p.add_argument('--batch-size',type=int,default=2048); p.add_argument('--trees',type=int,default=1000)
    p.add_argument('--seed',type=int,default=SEED); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--device',choices=['cpu','mps'],default='cpu'); p.add_argument('--show',action='store_true')
    args=p.parse_args()
    if args.epochs<50 or not 800<=args.trees<=1000 or min(args.sample_size,args.patience,args.batch_size,args.threads)<1: p.error('Mínimo 50 épocas, 800–1000 árboles y tamaños positivos')
    if args.device=='mps' and not torch.backends.mps.is_available(): p.error('MPS no disponible; usar cpu')
    if not args.show: plt.switch_backend('Agg')
    torch.set_num_threads(args.threads); device=torch.device(args.device)
    out=args.output_dir; out.mkdir(parents=True,exist_ok=True)
    print('========== FASE 3: ENTRENAMIENTO FINTECH ==========',flush=True)
    df,n,excluded=load_sample(args.input,args.sample_size,args.seed)
    tr,va,te=split_temporal(df); del df
    prep=preprocessor()
    x=np.ascontiguousarray(prep.fit_transform(tr[FEATURES]),dtype='float32')
    xv=np.ascontiguousarray(prep.transform(va[FEATURES]),dtype='float32'); xt=np.ascontiguousarray(prep.transform(te[FEATURES]),dtype='float32')
    y,yv,yt=[d.is_fraud.to_numpy(dtype='int64') for d in [tr,va,te]]
    joblib.dump(prep,out/'preprocesador.joblib'); print(f'Características codificadas: {x.shape[1]}',flush=True)
    print('Entrenando Regresión Logística...',flush=True)
    lr=LogisticRegression(max_iter=300,solver='lbfgs',random_state=args.seed).fit(x,y)
    joblib.dump(lr,out/'regresion_logistica.joblib'); print('Iteraciones:',lr.n_iter_.tolist(),flush=True)
    print('Entrenando XGBoost...',flush=True)
    gb=XGBClassifier(n_estimators=args.trees,learning_rate=.05,max_depth=5,subsample=.85,colsample_bytree=.85,
        tree_method='hist',eval_metric='logloss',early_stopping_rounds=30,n_jobs=args.threads,random_state=args.seed)
    gb.fit(x,y,eval_set=[(xv,yv)],verbose=50); gb.save_model(out/'xgboost.json')
    pd.DataFrame(gb.evals_result()['validation_0']).rename_axis('iteracion_cero').to_csv(out/'historial_xgboost.csv')
    print('Mejor cantidad de árboles:',gb.best_iteration+1,flush=True)
    net,h,best=fit_nn(x,y,xv,yv,args,device,'Red neuronal base')
    h.to_csv(out/'historial_red_base.csv',index=False); torch.save({'state_dict':net.cpu().state_dict(),'n_features':x.shape[1],'best_epoch':best},out/'red_neuronal.pt'); net.to(device)
    # Ruido adicional: exactamente 1.5% de entrenamiento seleccionado al azar.
    rng=np.random.default_rng(args.seed+1); flip=rng.choice(len(y),size=round(.015*len(y)),replace=False)
    yn=y.copy(); yn[flip]=1-yn[flip]
    pd.DataFrame({'tx_id':tr.tx_id.to_numpy()[flip],'etiqueta_original':y[flip],'etiqueta_invertida':yn[flip]}).to_csv(out/'ruido_controlado.csv',index=False)
    noise,hn,bestn=fit_nn(x,yn,xv,yv,args,device,'Red neuronal + ruido')
    hn.to_csv(out/'historial_red_ruido.csv',index=False); torch.save({'state_dict':noise.cpu().state_dict(),'n_features':x.shape[1],'best_epoch':bestn},out/'red_ruido.pt'); noise.to(device)
    predictions={'Regresion_Logistica':(lr.predict_proba(xv)[:,1],lr.predict_proba(xt)[:,1]),'XGBoost':(gb.predict_proba(xv)[:,1],gb.predict_proba(xt)[:,1]),'Red_Neuronal':(predict_nn(net,xv,device),predict_nn(net,xt,device)),'Red_Neuronal_Ruido':(predict_nn(noise,xv,device),predict_nn(noise,xt,device))}
    # Guardar probabilidades y variables para la fase 4. P90 solo con train.
    limits=tr.groupby('moneda',dropna=True).monto.quantile(.9).dropna().to_dict(); risk=float(tr.riesgo_historico.quantile(.9))
    rows=[]; choices={}
    for split,frame,ys,k in [('val',va,yv,0),('test',te,yt,1)]:
        export=frame[COLS].copy()
        limit=frame.moneda.map(limits); export['monto_alto']=np.where(frame.monto.notna()&limit.notna(),(frame.monto>=limit).astype(float),np.nan)
        export['riesgo_alto']=np.where(frame.riesgo_historico.notna(),(frame.riesgo_historico>=risk).astype(float),np.nan)
        for name,pp in predictions.items():
            prob=pp[k]; export['p_'+name]=prob
            if split=='val': choices[name]=choose_threshold(ys,prob)
            chosen,feasible=choices[name]
            for label,t in [('0.50',.5),('0.65',.65),('0.82',.82),('operativo',chosen)]:
                m=metrics(ys,prob,t); rows.append({'split':split,'modelo':name,'criterio':label,'factible_en_validacion':feasible,**m,'cumple_objetivos':m['recall']>=.8 and m['fpr']<.015})
        export.to_csv(out/f'predicciones_{split}.csv.gz',index=False,compression='gzip')
    results=pd.DataFrame(rows); results.to_csv(out/'metricas.csv',index=False)
    # Figuras de entrenamiento. La numeración continúa de la caracterización.
    fig,ax=plt.subplots(figsize=(8,5))
    for name,(pv,pt) in predictions.items():
        if name.endswith('Ruido'): continue
        pr,rc,_=precision_recall_curve(yt,pt); ax.plot(rc,pr,label=f'{name} (AUC={auc(rc,pr):.4f})')
    ax.axhline(yt.mean(),ls='--',color='gray',label='Prevalencia test'); ax.set(xlabel='Recall',ylabel='Precision',title='Figura 11. Curvas Precision-Recall (prueba)'); ax.legend(); plot_save(fig,out,'figura_11_pr.png',args.show)
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
    for ax,hist,be,title in [(axs[0],h,best,'Etiquetas originales observadas'),(axs[1],hn,bestn,'+1.5% de inversiones en train')]:
        ax.plot(hist.epoch,hist.train_loss,label='train_loss'); ax.plot(hist.epoch,hist.val_loss,label='val_loss'); ax.axvline(be,ls='--',color='gray',label=f'Mejor época: {be}'); ax.set(xlabel='Época',ylabel='Log loss',title=title); ax.legend()
    fig.suptitle('Figura 12. Curvas de aprendizaje de las redes neuronales'); plot_save(fig,out,'figura_12_perdidas.png',args.show)
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    for ax,name in zip(axs,list(predictions)[:3]):
        t=choices[name][0]; mat=confusion_matrix(yt,predictions[name][1]>=t,labels=[0,1]); ax.imshow(mat,cmap='Blues'); ax.set(title=name,xlabel='Predicción',ylabel='Etiqueta observada',xticks=[0,1],yticks=[0,1]);
        for i in range(2):
            for j in range(2): ax.text(j,i,f'{mat[i,j]:,}',ha='center',va='center',color='white' if mat[i,j]>mat.max()/2 else 'black')
    fig.suptitle('Figura 13. Matrices de confusión (prueba, umbral de validación)'); plot_save(fig,out,'figura_13_confusion.png',args.show)
    fig,ax=plt.subplots(figsize=(8,5));
    for name,(pv,_) in list(predictions.items())[:3]:
        fpr,tpr,_=roc_curve(yv,pv); ax.plot(fpr*100,tpr*100,label=name)
    ax.axvline(1.5,ls='--',color='gray'); ax.axhline(80,ls=':',color='gray'); ax.set(xlim=(0,10),ylim=(0,100),xlabel='Falsos positivos (%)',ylabel='Recall (%)',title='Figura 14. Restricción operativa (validación)'); ax.legend(); plot_save(fig,out,'figura_14_operativo.png',args.show)
    summary={'base_total':n,'sample_requested':args.sample_size,'invalid_dates_excluded':excluded,'seed':args.seed,'split':'temporal por día, aproximadamente 70/15/15','splits':{name:{'n':len(d),'fraudes':int(d.is_fraud.sum()),'inicio':str(d.timestamp.min()),'fin':str(d.timestamp.max())} for name,d in zip(['train','val','test'],[tr,va,te])},'features':FEATURES,'encoded_features':prep.get_feature_names_out().tolist(),'lr_iterations':lr.n_iter_.tolist(),'xgb_best_trees':int(gb.best_iteration+1),'red_base':{'epochs':len(h),'best_epoch':best,'divergence_epoch':divergence(h)},'red_ruido':{'epochs':len(hn),'best_epoch':bestn,'divergence_epoch':divergence(hn),'flipped':len(flip)},'thresholds':{k:{'threshold':t,'feasible_on_validation':f} for k,(t,f) in choices.items()},'p90_monto':limits,'p90_riesgo':risk,'caveat':'Etiquetas observadas posiblemente ruidosas en los tres conjuntos. Experimento adicional solo en train. Divergencia no identifica por sí sola sobreajuste a etiquetas originales invertidas. EDA previo utilizó toda la base.'}
    (out/'resumen_entrenamiento.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print('\n========== RESULTADO FINAL ==========',flush=True)
    print(results.query("criterio == 'operativo'")[['split','modelo','threshold','pr_auc','average_precision','precision','recall','fpr','f1','cumple_objetivos']].to_string(index=False),flush=True)
    print(json.dumps({k:summary[k] for k in ['lr_iterations','xgb_best_trees','red_base','red_ruido','thresholds']},indent=2),flush=True)
    print(f'Resultados: {out}',flush=True)

if __name__=='__main__': main()
