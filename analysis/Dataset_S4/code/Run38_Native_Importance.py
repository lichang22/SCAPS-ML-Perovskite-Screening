#!/usr/bin/env python3
"""Extract native importance from existing Run33 models. No training or modification."""
import argparse, hashlib, json, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib, sklearn, catboost, lightgbm
from scipy.stats import spearmanr
DEFAULT=Path('/home/cxli/paper_revision/Run33_Paired_Training/Run33_outputs')

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def extract(m,algo,features):
    if algo=='CatBoost':
        names=list(m.feature_names_); v=m.get_feature_importance(type='PredictionValuesChange'); method='PredictionValuesChange'
    elif algo=='LightGBM':
        names=list(m.booster_.feature_name());v=m.booster_.feature_importance(importance_type='gain');method='Gain'
    elif algo=='RandomForest':
        names=list(m.feature_names_in_);v=m.feature_importances_;method='Mean decrease in impurity'
    else: raise ValueError(algo)
    if names!=features:raise ValueError(f'Feature order mismatch: {names}')
    v=np.asarray(v,float)
    if v.shape!=(len(features),) or not np.isfinite(v).all() or (v<0).any() or v.sum()<=0:raise ValueError('Invalid native importance')
    return v,method

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run33',type=Path,default=DEFAULT);ap.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'Run38_outputs');a=ap.parse_args();base=a.run33.resolve();out=a.output;meta=json.loads((base/'Run33_Metadata.json').read_text());assert meta['status']=='complete' and not meta['smoke'];features=meta['features'];assert len(features)==27 and len(set(features))==27
    mf=pd.read_csv(base/'Run33_Model_Manifest.csv');keys=['Protocol','Dataset','Target','Fold'];assert len(mf)==180 and not mf.duplicated(keys).any() and set(mf.Subset)=={'Matched'}
    import itertools
    expected=set(itertools.product(['random','absorber','transport_pair'],['Original','P0','P1'],['Voc','Jsc','FF','PCE'],range(1,6)));assert set(mf[keys].itertuples(index=False,name=None))==expected
    out.mkdir(parents=True,exist_ok=False); metadata={'status':'running','source_manifest_sha256':sha(base/'Run33_Model_Manifest.csv'),'features':features,'normalization':'100 * raw / sum(raw) for each fold model','aggregation':'equal fold weights; sample SD','versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'catboost':catboost.__version__,'lightgbm':lightgbm.__version__,'joblib':joblib.__version__}};(out/'Run38_Metadata.json').write_text(json.dumps(metadata,indent=2));rows=[];aud=[]
    for i,r in enumerate(mf.to_dict('records'),1):
        p=(base/r['Path']).resolve();assert p.is_relative_to(base) and p.is_file(); digest=sha(p)
        if digest!=r['SHA256']:raise ValueError(f'Hash mismatch: {p}')
        assert r['Algorithm']==meta['algorithms'][r['Target']]
        # Only deserialize your own trusted training outputs. Joblib can execute code.
        model=joblib.load(p);v,method=extract(model,r['Algorithm'],features); norm=100*v/v.sum();ident={k:r[k] for k in keys+['Algorithm']};rank=pd.Series(norm).rank(ascending=False,method='average').to_numpy();rows.extend(dict(**ident,Method=method,Feature=f,Raw_importance=float(q),Normalized_pct=float(n),Fold_rank=float(t)) for f,q,n,t in zip(features,v,norm,rank));aud.append(dict(**ident,Path=r['Path'],SHA256=digest,Hash_match=True,Feature_order_match=True,Normalized_sum=float(norm.sum())));del model
        print(f'{i}/180 {p.name}',flush=True)
    df=pd.DataFrame(rows);assert len(df)==4860;df.to_csv(out/'Run38_Native_Fold.csv',index=False);pd.DataFrame(aud).to_csv(out/'Run38_Model_Audit.csv',index=False)
    by=['Protocol','Dataset','Target','Algorithm','Method'];g=df.groupby(by+['Feature'],sort=False).agg(Mean_pct=('Normalized_pct','mean'),SD_pct=('Normalized_pct','std'),Mean_rank=('Fold_rank','mean'),N_folds=('Fold','nunique')).reset_index();assert (g.N_folds==5).all() and len(g)==972;g['Global_rank']=g.groupby(by).Mean_pct.rank(ascending=False,method='average');g.sort_values(by+['Global_rank']).to_csv(out/'Run38_Native_Global.csv',index=False)
    ix=['Protocol','Target','Algorithm','Method','Feature'];p=g.pivot(index=ix,columns='Dataset',values='Mean_pct').reset_index();p['P0_minus_Original_pp']=p.P0-p.Original;p['P1_minus_P0_pp']=p.P1-p.P0;p['P1_minus_Original_pp']=p.P1-p.Original;p.to_csv(out/'Run38_Native_Contrasts.csv',index=False)
    pairs=[]
    for k,h in p.groupby(['Protocol','Target','Algorithm','Method']):
        for x,y in [('Original','P0'),('P0','P1'),('Original','P1')]:
            pairs.append(dict(zip(['Protocol','Target','Algorithm','Method'],k))|{'Dataset_A':x,'Dataset_B':y,'Spearman':float(spearmanr(h[x],h[y]).statistic)})
    pd.DataFrame(pairs).to_csv(out/'Run38_Native_Rank_Agreement.csv',index=False);metadata.update(status='complete',models=len(aud),fold_rows=len(df),global_rows=len(g));(out/'Run38_Metadata.json').write_text(json.dumps(metadata,indent=2));print('COMPLETE',out)
if __name__=='__main__':main()
