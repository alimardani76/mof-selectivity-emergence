"""Refit the published ExtraTrees model with archived fold membership. No tuning."""
from pathlib import Path
import argparse
import pandas as pd,numpy as np
from sklearn.pipeline import make_pipeline,Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
R=Path(__file__).resolve().parent;p=argparse.ArgumentParser();p.add_argument('--design',choices=['random','grouped','all'],default='all');p.add_argument('--target',choices=['E','all'],default='E');p.add_argument('--out',type=Path,default=R.parent/'generated/ml');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
F=pd.read_csv(R/'features_targets.csv').set_index('alias');D=pd.read_csv(R/'03_DESCRIPTOR_DEFINITIONS.csv');geom=D.sort_values('ML14_order').column.tolist();charge=['charge_min_e','charge_max_e','charge_rms_e'];panels={'geometry':geom,'charge':charge,'combined':geom+charge};
O=pd.read_csv(R/'03_ML_OOF.csv').merge(F.reset_index()[['alias','mof_id']],on='mof_id',validate='many_to_one');O['grouping']='original238';O['split']='random';O.target=O.target.map({'lnS_wca':'WCA','delta_lnS_attr':'A','delta_lnS_elec':'E','lnS_full':'full'});O=O.rename(columns={'training_fold_median_prediction':'baseline'});G=pd.read_csv(R/'ml_oof.csv');Q=pd.concat([O,G],ignore_index=True);Q=Q[(Q.target=='E') if a.target=='E' else np.full(len(Q),True)];Q=Q[(Q.split==a.design) if a.design!='all' else np.full(len(Q),True)];results=[];scores=[]
for (group,split,target,panel),z in Q.groupby(['grouping','split','target','panel'],sort=False):
 cols=panels[panel];
 for fold,te in z.groupby('fold'):
  tr=z[z.fold!=fold];model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),ExtraTreesRegressor(n_estimators=500,min_samples_leaf=3,max_features=.7,random_state=20260918,n_jobs=1));
  if group=='original238':
   prep=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('sc',StandardScaler())]),cols),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore'))]),[])])
   model=Pipeline([('prep',prep),('model',ExtraTreesRegressor(n_estimators=500,min_samples_leaf=3,max_features=.7,random_state=20260918,n_jobs=1))])
  model.fit(F.loc[tr.alias,cols],tr.observed);pred=model.predict(F.loc[te.alias,cols]);q=te.copy();q['recomputed']=pred;q['difference']=pred-q.predicted;results.append(q);scores.append(dict(grouping=group,split=split,target=target,panel=panel,fold=fold,max_abs_difference=float(abs(q.difference).max())))
S=pd.DataFrame(scores);S.to_csv(a.out/'refit_differences.csv',index=False);pd.concat(results).to_csv(a.out/'refitted_predictions.csv',index=False);print(S.to_string(index=False));print('Maximum absolute difference:',S.max_abs_difference.max());assert S.loc[S.grouping!='original238','max_abs_difference'].max()<1e-9 if (S.grouping!='original238').any() else True, 'Grouped/matched model refit differs.'
if (S.grouping=='original238').any(): print('Historical 238-fold refit maximum absolute difference:',S.loc[S.grouping=='original238','max_abs_difference'].max(),'; saved OOF predictions remain authoritative.')
