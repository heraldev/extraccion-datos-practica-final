"""Smart Grid: clasificación del consumo relativo en t+1 y PCA físico.
Uso: OMP_NUM_THREADS=1 python -X faulthandler 03_entrenamiento.py --threads 1
No modifica las bases. No usa información futura como predictor.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse, json, sqlite3, tempfile
from pathlib import Path
from contextlib import closing
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix,
    log_loss, f1_score, average_precision_score, precision_recall_curve, ConfusionMatrixDisplay)
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier
import torch
from torch import nn

PHYSICAL = ['voltaje_v','corriente_a','factor_potencia','temperatura_c']
NUM = PHYSICAL + ['consumo_kwh_medio','consumo_kwh_observado','n_lecturas','humedad_pct',
    'velocidad_viento','capacidad_mw','anio_instalacion','temperatura_max_c','n_clima',
    'hora_sin','hora_cos']
CAT = ['zona','substation_id']
RAW = [v for v in NUM if v not in ('hora_sin','hora_cos')]
MODELS = ['Regresion_Logistica','XGBoost','Red_Neuronal']
LABELS = ['Nominal (0)','Elevada (1)','Crítica relativa (2)']
SPLITS = ['train','val','test']


def load_data(etl, obj, ntrain, seed):
    frames={}
    with closing(sqlite3.connect(obj.resolve(strict=True).as_uri()+'?mode=ro',uri=True)) as c:
        c.execute('ATTACH DATABASE ? AS etl',(etl.resolve(strict=True).as_uri()+'?mode=ro',))
        cfg=json.loads(c.execute('SELECT json FROM configuracion').fetchone()[0])
        fields=', '.join('a."'+v+'"' for v in RAW)
        for split in SPLITS:
            ids=np.fromiter((r[0] for r in c.execute('SELECT rowid FROM pares_objetivo WHERE split=? ORDER BY rowid',(split,))),dtype=np.int64)
            if not len(ids): raise ValueError(f'Partición vacía: {split}')
            if split=='train' and ntrain and len(ids)>ntrain:
                ids=np.sort(np.random.default_rng(seed).choice(ids,ntrain,replace=False))
            c.execute('CREATE TEMP TABLE selected (rid INTEGER PRIMARY KEY)')
            c.executemany('INSERT INTO selected VALUES (?)',((int(i),) for i in ids))
            frame=pd.read_sql_query(f'''SELECT p.substation_id,p.hora_idx,p.hora_objetivo,p.split,p.clase,p.clase_actual,
                p.consumo_objetivo,p.temperatura_objetivo,p.temperatura_max_objetivo,p.zona,
                p.infraestructura_antigua,p.es_zona_industrial,{fields}
                FROM selected s JOIN pares_objetivo p ON p.rowid=s.rid
                JOIN etl.red_horaria_limpia a ON a.substation_id=p.substation_id AND a.hora_idx=p.hora_idx
                ORDER BY p.hora_idx,p.substation_id''',c)
            c.execute('DROP TABLE selected')
            if len(frame)!=len(ids) or frame.duplicated(['substation_id','hora_idx']).any():
                raise ValueError('Integración incompleta o duplicada; revisar las bases.')
            if not (frame.hora_objetivo==frame.hora_idx+1).all(): raise ValueError('Horizonte inválido')
            expected=np.select([frame.consumo_objetivo<=cfg['p75'],frame.consumo_objetivo<=cfg['p90']],[0,1],default=2)
            if not np.array_equal(expected,frame.clase): raise ValueError('Etiquetas inconsistentes con percentiles')
            if set(frame.clase)!={0,1,2}: raise ValueError(f'Faltan clases en {split}')
            phase=2*np.pi*(frame.hora_idx.to_numpy()%24)/24
            frame['hora_sin']=np.sin(phase); frame['hora_cos']=np.cos(phase)
            frames[split]=frame
            print(f'{split}: {len(frame):,} | horas {frame.hora_idx.min()}–{frame.hora_objetivo.max()} | clases {frame.clase.value_counts().sort_index().to_dict()}',flush=True)
        for left,right in zip(SPLITS,SPLITS[1:]):
            if frames[left].hora_objetivo.max()>=frames[right].hora_idx.min(): raise ValueError('Cruce temporal de particiones')
    return frames,cfg


def inputs(frame):
    x=frame[NUM+CAT].copy()
    for col in NUM: x[col]=pd.to_numeric(x[col],errors='coerce').replace([np.inf,-np.inf],np.nan)
    for col in CAT: x[col]=x[col].astype('object').where(x[col].notna(),'Desconocido').astype(str)
    return x


def train_net(x,y,xv,yv,a):
    torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    model=nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,3))
    opt=torch.optim.Adam(model.parameters(),lr=.001); loss=nn.CrossEntropyLoss()
    tx=torch.from_numpy(x); ty=torch.from_numpy(y.astype('int64'))
    vx=torch.from_numpy(xv); vy=torch.from_numpy(yv.astype('int64'))
    rng=torch.Generator().manual_seed(a.seed)
    best=float('inf'); best_epoch=0; state=None; history=[]
    for ep in range(1,a.epochs+1):
        model.train(); total=0.
        for batch in torch.randperm(len(tx),generator=rng).split(a.batch_size):
            opt.zero_grad(); l=loss(model(tx[batch]),ty[batch]); l.backward(); opt.step(); total+=l.item()*len(batch)
        model.eval(); vt=0.
        with torch.no_grad():
            for bx,by in zip(vx.split(8192),vy.split(8192)): vt+=loss(model(bx),by).item()*len(bx)
        vl=vt/len(vx); history.append(dict(epoca=ep,train_loss=total/len(tx),val_loss=vl))
        if vl<best:
            best=vl; best_epoch=ep; state={k:v.detach().clone() for k,v in model.state_dict().items()}
        if ep==1 or ep%5==0: print(f'Red | época {ep} | train_loss={total/len(tx):.6f} | val_loss={vl:.6f} | mejor={best_epoch}',flush=True)
        if ep>=a.min_epochs and ep-best_epoch>=12: break
    model.load_state_dict(state); return model,pd.DataFrame(history),best_epoch


def net_probs(model,x):
    model.eval()
    with torch.no_grad(): return np.concatenate([torch.softmax(model(b),dim=1).numpy() for b in torch.from_numpy(x).split(8192)])


def scores(y,pred,prob=None):
    pr,re,f,su=precision_recall_fscore_support(y,pred,labels=[0,1,2],zero_division=0)
    return dict(accuracy=float(accuracy_score(y,pred)),macro_precision=float(pr.mean()),macro_recall=float(re.mean()),macro_f1=float(f.mean()),
                precision_2=float(pr[2]),recall_2=float(re[2]),f1_2=float(f[2]),
                log_loss=float(log_loss(y,prob,labels=[0,1,2])) if prob is not None else np.nan,
                ap_2=float(average_precision_score(y==2,prob[:,2])) if prob is not None else np.nan),pr,re,f,su


def subgroup(y,pred,mask):
    y=y[mask]; pred=pred[mask]; n=len(y); tp=int(((y==2)&(pred==2)).sum()); fp=int(((y!=2)&(pred==2)).sum()); fn=int(((y==2)&(pred!=2)).sum()); tn=n-tp-fp-fn
    return dict(n=n,criticas=tp+fn,tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else np.nan,
        recall=tp/(tp+fn) if tp+fn else np.nan,fnr=fn/(tp+fn) if tp+fn else np.nan,
        tasa_critica=(tp+fn)/n if n else np.nan,error=float((y!=pred).mean()) if n else np.nan)


def savefig(out,n,name,title,fig,show):
    fig.suptitle(f'Figura {n}. {title}',fontweight='bold'); fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(out/f'figura_{n}_{name}.png',dpi=160,bbox_inches='tight'); print(f'Figura {n}: {name}',flush=True)
    if show: plt.show()
    plt.close(fig)


def main():
    root=Path(__file__).resolve().parents[1]; base=root/'resultados'/'smart_grid'
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--etl-dir',type=Path,default=base/'etl'); ap.add_argument('--caracterizacion-dir',type=Path,default=base/'caracterizacion'); ap.add_argument('--output-dir',type=Path,default=base/'entrenamiento')
    ap.add_argument('--sample-size',type=int,default=350000,help='Máximo train; 0 usa todos. Val/test siempre completos.')
    ap.add_argument('--epochs',type=int,default=100); ap.add_argument('--min-epochs',type=int,default=50); ap.add_argument('--trees',type=int,default=1000); ap.add_argument('--threads',type=int,default=1); ap.add_argument('--batch-size',type=int,default=2048); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--show',action='store_true')
    a=ap.parse_args()
    if a.sample_size<0 or not 50<=a.min_epochs<=a.epochs or not 800<=a.trees<=1000 or min(a.threads,a.batch_size)<1: ap.error('Configuración inválida: épocas mínimas >=50, árboles 800–1000, muestra >=0.')
    out=a.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    print('========== FASE 3: ENTRENAMIENTO SMART GRID ==========',flush=True)
    with threadpool_limits(limits=a.threads):
        frames,cfg=load_data(a.etl_dir/'smart_grid_limpio.db',a.caracterizacion_dir/'smart_grid_objetivo.db',a.sample_size,a.seed)
        ys={s:frames[s].clase.to_numpy(dtype=int) for s in SPLITS}
        data={s:inputs(frames[s]) for s in SPLITS}
        pre=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),('scale',StandardScaler())]),NUM),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float32),CAT)])
        # Identidad de subestación: categorías conocidas, no extrapolación a nuevas instalaciones.
        xs={'train':np.ascontiguousarray(pre.fit_transform(data['train']),dtype=np.float32)}
        for s in SPLITS[1:]: xs[s]=np.ascontiguousarray(pre.transform(data[s]),dtype=np.float32)
        print('Características codificadas:',xs['train'].shape[1],flush=True)
        # PCA únicamente de cuatro magnitudes físicas, sin indicadores ni etiqueta.
        phy=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler()),('pca',PCA(n_components=4,svd_solver='full'))])
        phy.fit(data['train'][PHYSICAL]); pca=phy.named_steps['pca']; ratios=pca.explained_variance_ratio_
        variance=pd.DataFrame({'componente':np.arange(1,5),'varianza_explicada':ratios,'varianza_acumulada':ratios.cumsum()})
        coefs=pd.DataFrame(pca.components_.T,index=PHYSICAL,columns=['PC1','PC2','PC3','PC4']); coefs.index.name='variable'
        loads=coefs*np.sqrt(pca.explained_variance_)
        # PCA no alimenta modelos; examinar separación nominal/elevada por scores de test.
        pc=phy.transform(data['test'][PHYSICAL]); pcframe=pd.DataFrame(pc,columns=coefs.columns); pcframe['clase']=ys['test']; pcframe['substation_id']=frames['test'].substation_id.to_numpy(); pcframe['hora_idx']=frames['test'].hora_idx.to_numpy()
        print('Entrenando Regresión Logística...',flush=True)
        lr=LogisticRegression(max_iter=300,solver='lbfgs',random_state=a.seed).fit(xs['train'],ys['train'])
        print('Iteraciones:',lr.n_iter_,flush=True)
        print('Entrenando XGBoost...',flush=True)
        xgb=XGBClassifier(objective='multi:softprob',num_class=3,n_estimators=a.trees,learning_rate=.05,max_depth=5,subsample=.85,colsample_bytree=.85,tree_method='hist',eval_metric='mlogloss',early_stopping_rounds=30,n_jobs=a.threads,random_state=a.seed)
        xgb.fit(xs['train'],ys['train'],eval_set=[(xs['val'],ys['val'])],verbose=50)
        print('Mejores rondas:',xgb.best_iteration+1,flush=True)
        model,hist,best=train_net(xs['train'],ys['train'],xs['val'],ys['val'],a)
        probs={s:{'Regresion_Logistica':lr.predict_proba(xs[s]),'XGBoost':xgb.predict_proba(xs[s]),'Red_Neuronal':net_probs(model,xs[s])} for s in SPLITS[1:]}
        # Un punto de operación alternativo de red: maximizar F1 de clase crítica SOLO en val.
        pp,rr,tt=precision_recall_curve(ys['val']==2,probs['val']['Red_Neuronal'][:,2]); fs=2*pp[:-1]*rr[:-1]/np.maximum(pp[:-1]+rr[:-1],1e-15)
        threshold=float(tt[np.argmax(fs)])
        metrics=[]; classes=[]; matrices=[]; sub=[]; infra=[]; predframes={}
        for s in SPLITS[1:]:
            f=frames[s]; y=ys[s]; d=f[['substation_id','hora_idx','hora_objetivo','clase','clase_actual','zona','infraestructura_antigua','es_zona_industrial','temperatura_objetivo','temperatura_max_objetivo','consumo_objetivo']].copy()
            pred={name:p.argmax(axis=1) for name,p in probs[s].items()}
            pred['Siempre_nominal']=np.zeros(len(y),dtype=int); pred['Persistencia']=f.clase_actual.fillna(0).to_numpy(dtype=int)
            pn=probs[s]['Red_Neuronal']; pred['Red_Neuronal_umbral']=np.where(pn[:,2]>=threshold,2,pn[:,:2].argmax(axis=1))
            for name,p in probs[s].items():
                for k in range(3): d[f'{name}_p{k}']=p[:,k].astype('float64')
            industrial=f.es_zona_industrial.eq(1).to_numpy(); heat=(120-32)*5/9
            conditions={'media_gt30':f.temperatura_objetivo.gt(30).to_numpy(),'max_gt30':f.temperatura_max_objetivo.gt(30).to_numpy(),'media_gt120F':f.temperatura_objetivo.gt(heat).to_numpy(),'max_gt120F':f.temperatura_max_objetivo.gt(heat).to_numpy()}
            for name,prediction in pred.items():
                d[f'{name}_pred']=prediction
                prob=probs[s].get(name); prob=pn if name=='Red_Neuronal_umbral' else prob
                m,pr,re,ff,su=scores(y,prediction,prob); metrics.append(dict(split=s,modelo=name,**m))
                for k in range(3): classes.append(dict(split=s,modelo=name,clase=k,precision=pr[k],recall=re[k],f1=ff[k],soporte=int(su[k])))
                mat=confusion_matrix(y,prediction,labels=[0,1,2]); matrices.extend(dict(split=s,modelo=name,real=i,predicho=j,n=int(mat[i,j])) for i in range(3) for j in range(3))
                for zone in ['Todas_industriales','Norte_Industrial','Bajio_Manufactura']:
                    zmask=industrial if zone=='Todas_industriales' else (industrial & f.zona.eq(zone).to_numpy())
                    for cond,mask in conditions.items(): sub.append(dict(split=s,modelo=name,zona=zone,condicion=cond,**subgroup(y,prediction,zmask&mask)))
                for old in (0,1):
                    mask=f.infraestructura_antigua.eq(old).to_numpy(); infra.append(dict(split=s,modelo=name,infraestructura_antigua=old,subestaciones=int(f.loc[mask,'substation_id'].nunique()),**subgroup(y,prediction,mask)))
            d.to_csv(out/f'predicciones_{s}.csv.gz',index=False,float_format='%.17g'); predframes[s]=d
        metrics=pd.DataFrame(metrics); classes=pd.DataFrame(classes); matrices=pd.DataFrame(matrices); sub=pd.DataFrame(sub); infra=pd.DataFrame(infra)
        best_model=metrics.loc[(metrics.split=='val')&metrics.modelo.isin(MODELS)].sort_values('macro_f1',ascending=False).iloc[0].modelo
        xhist=pd.DataFrame(xgb.evals_result()['validation_0']); xhist.index+=1; xhist.index.name='ronda'
        summary=dict(seed=a.seed,particiones={s:len(frames[s]) for s in SPLITS},p75=cfg['p75'],p90=cfg['p90'],caracteristicas=pre.get_feature_names_out().tolist(),variables_numericas=NUM,variables_categoricas=CAT,
            lr_iterations=lr.n_iter_.tolist(),lr_max_iter=300,xgb_best_rounds=xgb.best_iteration+1,xgb_rounds=len(xhist),xgb_max_rounds=a.trees,xgb_learning_rate=.05,red=dict(epocas=len(hist),mejor_epoca=best,min_epocas=a.min_epochs,max_epocas=a.epochs),modelo_elegido=best_model,umbral_red_clase2=threshold,
            limitaciones=['Objetivo relativo; no sobrecarga física ni demanda total.','Pronóstico t+1 de clase; no regresión de kWh.','Temperatura objetivo solo evaluación retrospectiva.','Misma subestación puede aparecer en periodos distintos; no prueba instalaciones nuevas.','Sin ponderación, balanceo ni ruido adicional.','PCA físico ajustado solo train; no predictor.','-50 C se conserva conforme a fase 2.'])
        for filename,df in [('metricas.csv',metrics),('metricas_por_clase.csv',classes),('matrices_confusion.csv',matrices),('temperatura_industrial.csv',sub),('infraestructura.csv',infra),('pca_varianza.csv',variance),('pca_scores_test.csv.gz',pcframe),('historial_red.csv',hist)]: df.to_csv(out/filename,index=False)
        coefs.to_csv(out/'pca_coeficientes.csv'); loads.to_csv(out/'pca_loadings.csv'); xhist.to_csv(out/'historial_xgboost.csv')
        joblib.dump(pre,out/'preprocesador.joblib'); joblib.dump(phy,out/'pca_fisico.joblib'); joblib.dump(lr,out/'regresion_logistica.joblib'); xgb.save_model(out/'xgboost.json'); torch.save({'state_dict':model.state_dict(),'n_features':xs['train'].shape[1]},out/'red_neuronal.pt')
        (out/'resumen_entrenamiento.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
        # Figuras de evaluación; no seleccionar hiperparámetros con test.
        f,ax=plt.subplots(figsize=(10,5)); m=metrics[metrics.split.eq('test')].set_index('modelo'); m[['macro_f1','recall_2']].plot.bar(ax=ax,rot=20); ax.set_ylim(0,1); ax.set_ylabel('Métrica'); ax.grid(axis='y',alpha=.2); savefig(out,53,'metricas','Macro F1 y Recall crítico (prueba)',f,a.show)
        f,axes=plt.subplots(1,3,figsize=(14,5));
        for ax,name in zip(axes,MODELS): ConfusionMatrixDisplay(confusion_matrix(ys['test'],predframes['test'][name+'_pred'],labels=[0,1,2]),display_labels=['0','1','2']).plot(ax=ax,colorbar=False,values_format='d'); ax.set_title(name)
        savefig(out,54,'confusion','Matrices de confusión (prueba)',f,a.show)
        f,axes=plt.subplots(1,2,figsize=(12,5)); axes[0].plot(hist.epoca,hist.train_loss,label='train'); axes[0].plot(hist.epoca,hist.val_loss,label='val'); axes[0].axvline(best,ls='--',label=f'Mejor {best}'); axes[0].legend(); axes[0].set(xlabel='Época',ylabel='Log loss'); axes[1].plot(xhist.index,xhist.mlogloss); axes[1].axvline(xgb.best_iteration+1,ls='--'); axes[1].set(xlabel='Ronda',ylabel='Log loss val'); savefig(out,55,'convergencia','Curvas de aprendizaje',f,a.show)
        f,ax=plt.subplots(figsize=(9,5)); ax.bar(variance.componente,ratios*100,label='Individual'); ax.plot(variance.componente,ratios.cumsum()*100,marker='o',label='Acumulada'); ax.set(xticks=range(1,5),ylim=(0,105),ylabel='Varianza (%)',xlabel='Componente'); ax.legend(); savefig(out,56,'pca_varianza','Varianza de PCA físico (train)',f,a.show)
        f,ax=plt.subplots(figsize=(8,5)); im=ax.imshow(loads,cmap='coolwarm',vmin=-1,vmax=1); ax.set_xticks(range(4),loads.columns); ax.set_yticks(range(4),loads.index);
        for i in range(4):
            for j in range(4): ax.text(j,i,f'{loads.iloc[i,j]:.2f}',ha='center',va='center')
        f.colorbar(im,ax=ax); savefig(out,57,'pca_loadings','Cargas del PCA físico (train)',f,a.show)
        f,ax=plt.subplots(figsize=(10,5)); g=sub[(sub.split=='test')&(sub.zona=='Todas_industriales')&(sub.condicion=='media_gt30')&sub.modelo.isin(MODELS+['Red_Neuronal_umbral'])].set_index('modelo'); g[['precision','recall']].plot.bar(ax=ax,rot=15); ax.set_ylim(0,1); ax.set_ylabel('Métrica (sin denominador = ausente)'); savefig(out,58,'industria_calor','Clase crítica relativa con temperatura media futura >30°C (prueba)',f,a.show)
        f,ax=plt.subplots(figsize=(10,5)); g=infra[(infra.split=='test')&infra.modelo.isin(MODELS)]; g.pivot(index='modelo',columns='infraestructura_antigua',values='error').rename(columns={0:'Moderna',1:'Anterior a 2005'}).plot.bar(ax=ax,rot=15); ax.set(ylabel='Tasa de error',ylim=(0,1)); savefig(out,59,'infraestructura','Errores por antigüedad (prueba)',f,a.show)
        f,ax=plt.subplots(figsize=(9,5));
        for name,p in probs['test'].items():
            ppr,rec,_=precision_recall_curve(ys['test']==2,p[:,2]); ax.plot(rec,ppr,label=name)
        ax.axhline(np.mean(ys['test']==2),ls='--',label='Prevalencia'); ax.set(xlabel='Recall clase 2',ylabel='Precision clase 2'); ax.legend(); savefig(out,60,'pr_clase2','Precision-Recall de clase crítica relativa (prueba)',f,a.show)
        print('\n========== RESULTADO FINAL: SMART GRID =========='); print(metrics.to_string(index=False)); print('\nPCA físico:\n',variance.to_string(index=False)); print('\nCargas:\n',loads.to_string()); print('\nC1 (prueba):\n',sub[(sub.split=='test')&(sub.zona=='Todas_industriales')&sub.modelo.isin(['Red_Neuronal','Red_Neuronal_umbral'])].to_string(index=False)); print('\nC3 (prueba):\n',infra[(infra.split=='test')&infra.modelo.isin(MODELS)].to_string(index=False)); print(json.dumps({k:v for k,v in summary.items() if k!='caracteristicas'},ensure_ascii=False,indent=2)); print('Resultados:',out)

if __name__=='__main__': main()
