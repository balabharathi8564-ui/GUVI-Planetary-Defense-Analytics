import argparse, json, time, warnings
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, ConfusionMatrixDisplay,
    f1_score, precision_score, recall_score, roc_auc_score, mean_absolute_error, root_mean_squared_error,
    r2_score, PrecisionRecallDisplay)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from features import CLASS_FEATURES, REG_FEATURES, OrbitalFeatures

ROOT = Path(__file__).resolve().parent
OUT, RPT = ROOT/"artifacts", ROOT/"reports"
RANDOM=42
OUT.mkdir(exist_ok=True); RPT.mkdir(exist_ok=True)

def clean(path):
    header = pd.read_csv(path, nrows=0)
    cols = REG_FEATURES + ["pha", "diameter", "id", "moid", "neo"]
    df = pd.read_csv(path, usecols=cols, low_memory=False)
    meta={"raw_rows":len(df),"raw_columns":len(header.columns),"raw_duplicate_ids":int(df.id.duplicated().sum()),
          "missing_by_selected_column":{k:int(v) for k,v in df.isna().sum().items()}}
    df=df.drop_duplicates(subset="id").copy()
    for c in REG_FEATURES+["diameter","moid"]:
        df[c]=pd.to_numeric(df[c],errors="coerce").replace([np.inf,-np.inf],np.nan)
    df.loc[~df.a.gt(0),"a"]=np.nan
    df.loc[~df.e.between(0,1,inclusive="left"),"e"]=np.nan
    df.loc[~df.i.between(0,180),"i"]=np.nan
    for c in ["om","w","ma"]: df[c]=df[c]%360
    df.loc[~df.albedo.gt(0)|~df.albedo.le(1),"albedo"]=np.nan
    df.loc[~df.diameter.gt(0),"diameter"]=np.nan
    df["pha"]=df.pha.astype("string").str.strip().str.upper().map({"Y":1,"N":0})
    return df,meta

def preprocess(fields, scale):
    angular=[f"{f}_{g}" for f in ["om","w","ma"] for g in ["sin","cos"]]
    nums=[f"log_{f}" if f in {"a","albedo"} else f for f in fields if f not in {"om","w","ma"}]+angular
    pp=[("impute",SimpleImputer(strategy="median",add_indicator=False))]
    if scale: pp.append(("scale",RobustScaler()))
    return ColumnTransformer([("numeric",Pipeline(pp),nums)],remainder="drop")

def mdl(fields, est, *, classification=False, smote=False, scale=False):
    steps=[("features",OrbitalFeatures()),("prep",preprocess(fields,scale))]
    if smote:
        steps.append(("select",SelectPercentile(f_classif,percentile=80)))
        steps.append(("balance",SMOTE(sampling_strategy=0.08,random_state=RANDOM)))
    steps.append(("model",est))
    return (ImbPipeline if classification else Pipeline)(steps)

def class_scores(y,p,s):
    return dict(accuracy=accuracy_score(y,p),precision=precision_score(y,p,zero_division=0),
      recall=recall_score(y,p),f1=f1_score(y,p,zero_division=0),roc_auc=roc_auc_score(y,s),
      average_precision=average_precision_score(y,s))
def reg_scores(y,p):
    return dict(r2=r2_score(y,p),rmse=root_mean_squared_error(y,p),mae=mean_absolute_error(y,p))

def maybe_sample(x,y,cap,classification):
    if len(x)<=cap:return x,y
    xx,_,yy,_=train_test_split(x,y,train_size=cap,stratify=y if classification else None,random_state=RANDOM)
    return xx,yy

def evaluate(df,kind):
    is_cls=kind=="classification"
    fields,target=(CLASS_FEATURES,"pha") if is_cls else (REG_FEATURES,"diameter")
    d=df.dropna(subset=[target])
    x=d[fields]; y=d[target].astype(int if is_cls else float)
    xtr,xte,ytr,yte=train_test_split(x,y,test_size=.2,stratify=y if is_cls else None,random_state=RANDOM)
    # Same stratified training rows for each classifier. The holdout remains full and untouched.
    xt,yt=maybe_sample(xtr,ytr,120_000 if is_cls else 200_000,is_cls)
    if is_cls:
        model_defs=[
          ("Dummy baseline",DummyClassifier(strategy="prior"),{},False,False),
          ("Logistic unbalanced",LogisticRegression(max_iter=400,random_state=RANDOM),{"C":[.1,1]},False,True),
          ("Logistic class weight",LogisticRegression(max_iter=400,class_weight="balanced",random_state=RANDOM),{"C":[.1,1]},False,True),
          ("Random forest class weight",RandomForestClassifier(n_estimators=48,max_depth=14,n_jobs=3,random_state=RANDOM,class_weight="balanced_subsample"),{"min_samples_leaf":[4,12]},False,False),
          ("Histogram gradient boosting + SMOTE",HistGradientBoostingClassifier(max_iter=110,random_state=RANDOM),{"max_leaf_nodes":[19,31]},True,True)]
        cv=StratifiedKFold(3,shuffle=True,random_state=RANDOM); scorer="average_precision"
    else:
        model_defs=[
          ("Median baseline",DummyRegressor(strategy="median"),{},False,False),
          ("Linear regression (log target)",LinearRegression(),{},False,True),
          ("Random forest (log target)",RandomForestRegressor(n_estimators=48,max_depth=16,n_jobs=3,random_state=RANDOM),{"min_samples_leaf":[2,5]},False,False),
          ("Histogram gradient boosting (log target)",HistGradientBoostingRegressor(max_iter=135,random_state=RANDOM),{"max_leaf_nodes":[15,31]},False,False)]
        cv=KFold(3,shuffle=True,random_state=RANDOM); scorer="neg_mean_absolute_error"
    rows=[]; winner=None; win=-np.inf; chosen=""
    for j,(name,est,opts,sm,scale) in enumerate(model_defs):
        p=mdl(fields,est,classification=is_cls,smote=sm,scale=scale)
        wrap=not is_cls and j>0
        if wrap: p=TransformedTargetRegressor(regressor=p,func=np.log,inverse_func=np.exp)
        prefix="regressor__model__" if wrap else "model__"
        search=GridSearchCV(p,{prefix+k:v for k,v in opts.items()},cv=cv,scoring=scorer,error_score="raise",n_jobs=1)
        search.fit(xt,yt); fit=search.best_estimator_
        pred=fit.predict(xte)
        metrics=class_scores(yte,pred,fit.predict_proba(xte)[:,1]) if is_cls else reg_scores(yte,pred)
        rows.append(dict(model=name,cv_score=search.best_score_,**metrics,params=json.dumps(search.best_params_)))
        print(kind,name, {k:round(v,4) for k,v in metrics.items()},flush=True)
        if j>0 and search.best_score_>win:
            win=search.best_score_; winner=fit; chosen=name
    pd.DataFrame(rows).to_csv(RPT/f"{kind}_comparison.csv",index=False)
    pred=winner.predict(xte)
    fig,ax=plt.subplots(1,2 if is_cls else 1,figsize=(11,4.3) if is_cls else (6,5))
    if is_cls:
        ConfusionMatrixDisplay.from_predictions(yte,pred,ax=ax[0],display_labels=["Not PHA","PHA"],values_format=",d")
        PrecisionRecallDisplay.from_estimator(winner,xte,yte,ax=ax[1],name="Held-out test")
    else:
        ax.scatter(yte,pred,alpha=.23,s=10); ax.set(xscale="log",yscale="log",xlabel="Observed diameter (km)",ylabel="Predicted diameter (km)")
        lo,hi=min(yte.min(),pred.min()),max(yte.max(),pred.max()); ax.plot([lo,hi],[lo,hi],"--",color="orange")
    fig.tight_layout(); fig.savefig(RPT/f"{kind}_evaluation.png",dpi=145); plt.close(fig)
    ximp,yimp=maybe_sample(xte,yte,20_000,is_cls)
    imp=permutation_importance(winner,ximp,yimp,scoring=scorer,n_repeats=2,random_state=RANDOM)
    pd.DataFrame({"feature":fields,"importance_mean":imp.importances_mean,"importance_sd":imp.importances_std}).sort_values("importance_mean",ascending=False).to_csv(RPT/f"{kind}_importance.csv",index=False)
    path=OUT/f"{kind}.joblib"; joblib.dump(winner,path,compress=3)
    reloaded=joblib.load(path); assert np.allclose(reloaded.predict(xte.iloc[:6]),winner.predict(xte.iloc[:6]))
    summary=dict(selected_model=chosen,labeled_rows=len(d),train_rows_used=len(xt),test_rows=len(xte),comparison=rows)
    if is_cls: summary.update(test_phas=int(yte.sum()),confusion_matrix=confusion_matrix(yte,pred).tolist())
    return summary

def eda(df):
    # Diagnostic only: do not use any PHA definition variables for modeling.
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    h=df.pha.value_counts().sort_index().reindex([0,1],fill_value=0)
    axes[0,0].bar(["Not PHA","PHA"],h); axes[0,0].set(yscale="log",title="PHA prevalence (log count)")
    for pos,n in enumerate(h): axes[0,0].text(pos,n,f"{n:,}",ha="center",va="bottom")
    dia=df.diameter.dropna(); axes[0,1].hist(np.log10(dia),bins=45); axes[0,1].set(title="Distribution of measured diameter",xlabel="log10(diameter in km)")
    r=df.dropna(subset=["diameter","H"]); axes[1,0].scatter(r.H,r.diameter,s=3,alpha=.2); axes[1,0].set(yscale="log",xlabel="Absolute magnitude H",ylabel="Diameter (km)")
    c=df[["a","e","i","H","albedo","diameter"]].corr(method="spearman")
    im=axes[1,1].imshow(c,vmin=-1,vmax=1,cmap="coolwarm"); axes[1,1].set(xticks=range(len(c)),yticks=range(len(c)),xticklabels=c.columns,yticklabels=c.columns,title="Spearman feature correlation")
    fig.colorbar(im,ax=axes[1,1],shrink=.85);fig.tight_layout();fig.savefig(RPT/"eda.png",dpi=145); plt.close(fig)

def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",required=True); args=p.parse_args()
    t=time.time(); d,meta=clean(args.data); eda(d)
    res={"data":meta, "classification":evaluate(d,"classification"), "regression":evaluate(d,"regression")}
    (RPT/"results.json").write_text(json.dumps(res,indent=2),encoding="utf-8")
    print(f"Finished in {time.time()-t:.1f}s",flush=True)
if __name__=="__main__": main()
