#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UrbanCool AI / Stage 06 reproducible offline experiments.
Usage: python run_stage06.py --input /path/to/UrbanCool_2022_2025_Integrated_Audited.csv --out /path/to/UrbanCool_Stage06
No satellite API access required. Outputs replace prior artifacts in --out.
"""
import argparse
import json
import platform
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.inspection import permutation_importance
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib

try:
    import xgboost
    from xgboost import XGBRegressor, XGBClassifier
    HAS_XGB=True
except ImportError:
    HAS_XGB=False

RANDOM=42
MONTHS=(1,2,3,4)
TRAIN=(2022,2023)
VALID=2024
TEST=2025
QC_LST=0.80
QC_DW=0.80
LABEL_Q=0.75
MIN_MONTH_TARGET_CELLS=100
MIN_MONTHS_PERSIST=4
MIN_YEARS_PERSIST=2
HOT_PERSIST_CUTOFF=0.50
FEATURES=['month','tree_prob','built_prob','log_population']


def save_csv(df,path):
    df.to_csv(path,index=False, encoding='utf-8-sig', float_format='%.9g')


def assert_clean(df):
    required=['cell_id','year','month','area_m2','lst_c','lst_obs','frac_lst_valid',
      'frac_obs_ge3','tree_prob','built_prob','dw_obs','frac_dw_valid','population',
      'population_valid_pixels','qc_status','qc_pass']
    miss=set(required)-set(df.columns)
    if miss:raise ValueError('Missing columns: '+repr(miss))
    if df.duplicated(['cell_id','year','month']).any():
        raise ValueError('Duplicated (cell_id, year, month)')
    expected=set(range(2022,2026));
    if set(df.year.unique())!=expected:raise ValueError('Expected 2022-2025')
    if set(df.month.unique())!=set(MONTHS):raise ValueError('Expected months 1..4')
    if df.groupby(['cell_id']).size().nunique()!=1 or df.groupby('cell_id').size().iloc[0]!=16:
        raise ValueError('Grid cell does not have 16 monthly rows')
    if (df[['tree_prob','built_prob','frac_obs_ge3','frac_dw_valid']].lt(-1e-10) | df[['tree_prob','built_prob','frac_obs_ge3','frac_dw_valid']].gt(1+1e-10)).any().any():
        raise ValueError('Out-of-range probability or coverage')


def build_qc(df):
    d=df.copy()
    xy=d['cell_id'].str.extract(r'^(\d+)_(\d+)$')
    if xy.isna().any().any():raise ValueError('cell_id unparsable')
    d['gx']=xy[0].astype(int)
    d['gy']=xy[1].astype(int)
    d['log_population']=np.log1p(d['population'].clip(lower=0))
    d['qc_lst_ok']=(d['lst_c'].notna() & d['frac_obs_ge3'].ge(QC_LST))
    d['qc_dw_ok']=(d['tree_prob'].notna() & d['built_prob'].notna() &
                  d['frac_dw_valid'].ge(QC_DW))
    d['qc_joint_ok']=d.qc_lst_ok & d.qc_dw_ok
    d['qc_status_rebuilt']=np.select([d.lst_c.isna(),d.qc_lst_ok],['NO_LST','PASS_PILOT'],default='LOW_COVERAGE')
    if not (d.qc_status_rebuilt==d.qc_status).all():raise ValueError('QC status differs from source')
    if not (d.qc_joint_ok.astype(int)==d.qc_joint_pass_80).all():raise ValueError('QC joint flag differs from source')
    return d


def monthly_qc(d):
    t=d.groupby(['year','month']).agg(rows=('cell_id','size'),lst_available=('lst_c','count'),
      dw_available=('tree_prob','count'),qc_lst=('qc_lst_ok','sum'),qc_dw=('qc_dw_ok','sum'),
      qc_joint=('qc_joint_ok','sum'),mean_lst=('lst_c','mean'),median_lst=('lst_c','median'),
      mean_frac_lst=('frac_obs_ge3','mean'),mean_frac_dw=('frac_dw_valid','mean'),
      landsat_scenes=('landsat_scenes','first'),dw_scenes=('dw_scenes','first')).reset_index()
    return t


def make_targets(d):
    # Thresholds use ONLY high-quality LST and only sufficient contemporaneous coverage.
    elig=d[d['qc_lst_ok']].copy()
    t=elig.groupby(['year','month']).agg(n_reference=('lst_c','size'),
                     q75_lst=('lst_c',lambda x:float(x.quantile(LABEL_Q))),
                     q50_lst=('lst_c','median'),
                     q70_lst=('lst_c',lambda x:float(x.quantile(0.7))),
                     q80_lst=('lst_c',lambda x:float(x.quantile(0.8)))).reset_index()
    t['reference_eligible']=t.n_reference.ge(MIN_MONTH_TARGET_CELLS)
    all_months=pd.MultiIndex.from_product([range(2022,2026),MONTHS],names=['year','month']).to_frame(index=False)
    t=all_months.merge(t,on=['year','month'],how='left')
    t['n_reference']=t['n_reference'].fillna(0).astype(int)
    t['reference_eligible']=t['reference_eligible'].astype('boolean').fillna(False).astype(bool)
    o=d.merge(t[['year','month','n_reference','reference_eligible','q75_lst','q50_lst','q70_lst','q80_lst']],on=['year','month'],how='left')
    o['anomaly_c']=np.where(o.qc_lst_ok & o.reference_eligible, o.lst_c-o.q50_lst,np.nan)
    o['relative_hotspot']=np.where(o.qc_lst_ok & o.reference_eligible,(o.lst_c>=o.q75_lst).astype(int),np.nan)
    o['relative_hotspot_q70']=np.where(o.qc_lst_ok & o.reference_eligible,(o.lst_c>=o.q70_lst).astype(int),np.nan)
    o['relative_hotspot_q80']=np.where(o.qc_lst_ok & o.reference_eligible,(o.lst_c>=o.q80_lst).astype(int),np.nan)
    # Historical repeatability only; NO ML-based classification of persistent heat here.
    valid=o[o.relative_hotspot.notna()].copy()
    cell=valid.groupby('cell_id').agg(
       eligible_months=('relative_hotspot','size'), eligible_years=('year','nunique'),
       hotspot_months=('relative_hotspot','sum'), avg_anomaly_c=('anomaly_c','mean'),
       median_anomaly_c=('anomaly_c','median'), last_year=('year','max'),
       median_tree_prob=('tree_prob','median'),median_built_prob=('built_prob','median'),
       mean_population=('population','mean')).reset_index()
    cell['hotspot_frequency']=cell.hotspot_months/cell.eligible_months
    cell['evidence_sufficient']=(cell.eligible_months>=MIN_MONTHS_PERSIST)&(cell.eligible_years>=MIN_YEARS_PERSIST)
    cell['persistent_candidate']=cell.evidence_sufficient & cell.hotspot_frequency.ge(HOT_PERSIST_CUTOFF)
    cell['support_label']=np.select([~cell.evidence_sufficient,cell.eligible_months>=8],
       ['INSUFFICIENT_OBSERVATIONS','HIGHER_OBSERVATION_SUPPORT'],default='MODERATE_OBSERVATION_SUPPORT')
    # Attach grid coordinate identifiers to the observed priority table
    cell[['gx','gy']]=cell.cell_id.str.extract(r'^(\d+)_(\d+)$').astype(int)
    cell=cell.sort_values(['persistent_candidate','hotspot_frequency','eligible_months','avg_anomaly_c'],ascending=[False,False,False,False])
    # Evaluate observational sensitivity to q70/q80 (not used for training labels)
    sensitivity=[]
    for lab in ['relative_hotspot_q70','relative_hotspot','relative_hotspot_q80']:
        v=o[o[lab].notna()].groupby('cell_id').agg(freq=(lab,'mean'),n=(lab,'size'),ny=('year','nunique'))
        v['supported']=(v.n>=MIN_MONTHS_PERSIST)&(v.ny>=MIN_YEARS_PERSIST)
        sensitivity.append({'definition':lab,'n_supported_cells':int(v.supported.sum()),
                            'n_persistent_candidates':int((v.supported & v.freq.ge(HOT_PERSIST_CUTOFF)).sum())})
    return o,t,cell,pd.DataFrame(sensitivity)


def metrics_reg(y,p):
    y=np.asarray(y);p=np.asarray(p)
    return {'n':len(y),'mae':float(mean_absolute_error(y,p)),
       'rmse':float(np.sqrt(mean_squared_error(y,p))),
       'r2':float(r2_score(y,p)) if len(y)>1 and np.std(y)>0 else np.nan,
       'bias_mean_pred_minus_obs':float(np.mean(p-y))}


def metrics_class(y,p,probs=None):
    y=np.asarray(y).astype(int);p=np.asarray(p).astype(int)
    res={'n':len(y),'positive_rate':float(np.mean(y)),'accuracy':float(accuracy_score(y,p)),
     'balanced_accuracy':float(balanced_accuracy_score(y,p)),
     'macro_f1':float(f1_score(y,p,average='macro',zero_division=0)),
     'hot_precision':float(precision_score(y,p,zero_division=0)),
     'hot_recall':float(recall_score(y,p,zero_division=0)),
     'hot_f1':float(f1_score(y,p,zero_division=0))}
    if probs is not None and len(np.unique(y))==2:
        res['roc_auc']=float(roc_auc_score(y,probs));res['average_precision']=float(average_precision_score(y,probs))
    else:res.update(roc_auc=np.nan,average_precision=np.nan)
    return res


def make_reg_models():
    models={'RandomForest':RandomForestRegressor(n_estimators=250,min_samples_leaf=5,max_features=0.9,random_state=RANDOM,n_jobs=-1),
            'HistGradientBoosting':HistGradientBoostingRegressor(max_iter=200,max_leaf_nodes=15,min_samples_leaf=15,l2_regularization=1,learning_rate=.06,random_state=RANDOM)}
    if HAS_XGB:
        models['XGBoost']=xgboost.XGBRegressor(n_estimators=350,max_depth=3,learning_rate=.04,
            subsample=.85,colsample_bytree=.9,reg_lambda=5,min_child_weight=12,
            objective='reg:squarederror',n_jobs=3,random_state=RANDOM,tree_method='hist')
    return models


def make_cls_models():
    models={'LogisticRegression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight='balanced',random_state=RANDOM)),
           'RandomForest':RandomForestClassifier(n_estimators=260,min_samples_leaf=5,max_features=.9,class_weight='balanced_subsample',random_state=RANDOM,n_jobs=-1)}
    if HAS_XGB:
        models['XGBoost']=xgboost.XGBClassifier(n_estimators=350,max_depth=3,learning_rate=.04,
          subsample=.85,colsample_bytree=.9,reg_lambda=5,min_child_weight=12,
          objective='binary:logistic',eval_metric='logloss',n_jobs=3,random_state=RANDOM,tree_method='hist')
    return models


def b_reg_predictions(train, test, name):
    global_median=float(train.lst_c.median())
    months=train.groupby('month').lst_c.median().to_dict()
    if name=='GlobalMedian':return np.full(len(test),global_median)
    if name=='MonthMedian':return np.array([months.get(int(m),global_median) for m in test.month],float)
    # empirical prior within location / same seasonal month, fallback monthly median
    vals=train.groupby(['cell_id','month']).lst_c.median().to_dict()
    return np.array([vals.get((c,int(m)),months.get(int(m),global_median)) for c,m in zip(test.cell_id,test.month)],float)


def train_regressor_models(o,outdir):
    reg=o[o.qc_joint_ok].copy()
    tr=reg[reg.year.isin(TRAIN)]; va=reg[reg.year.eq(VALID)]; te=reg[reg.year.eq(TEST)];
    assert len(tr)>100 and len(va)>100 and len(te)>100,(len(tr),len(va),len(te))
    records=[]; val_preds=[]; train_models={}
    for name in ['GlobalMedian','MonthMedian','CellMonthClimatology']:
        p=b_reg_predictions(tr,va,name); records.append(dict(task='LST_regression',split='validation_2024',model=name,**metrics_reg(va.lst_c,p)))
        val_preds.append(pd.DataFrame({'cell_id':va.cell_id,'year':va.year,'month':va.month,'actual':va.lst_c,'predicted':p,'model':name,'split':'validation_2024'}))
    for name,m in make_reg_models().items():
        model=clone(m).fit(tr[FEATURES],tr.lst_c)
        p=model.predict(va[FEATURES]); train_models[name]=model
        records.append(dict(task='LST_regression',split='validation_2024',model=name,**metrics_reg(va.lst_c,p)))
        val_preds.append(pd.DataFrame({'cell_id':va.cell_id,'year':va.year,'month':va.month,'actual':va.lst_c,'predicted':p,'model':name,'split':'validation_2024'}))
    valid_metrics=pd.DataFrame(records)
    # Choose a ML algorithm using validation only; comparisons with baselines are still recorded.
    cand=valid_metrics[valid_metrics.model.isin(train_models.keys())].sort_values(['mae','rmse'])
    chosen=cand.iloc[0].model
    train_val=reg[reg.year.le(VALID)]
    final_model=clone(make_reg_models()[chosen]).fit(train_val[FEATURES],train_val.lst_c)
    joblib.dump(final_model,outdir/'models'/'lst_regression_model.joblib')
    test_records=[];preds=[]
    for name in ['GlobalMedian','MonthMedian','CellMonthClimatology']:
        p=b_reg_predictions(train_val,te,name)
        test_records.append(dict(task='LST_regression',split='test_2025',model=name,**metrics_reg(te.lst_c,p)))
        preds.append(pd.DataFrame({'cell_id':te.cell_id,'year':te.year,'month':te.month,'actual':te.lst_c,'predicted':p,'model':name,'split':'test_2025'}))
    p=final_model.predict(te[FEATURES]);
    test_records.append(dict(task='LST_regression',split='test_2025',model=chosen,**metrics_reg(te.lst_c,p)))
    preds.append(pd.DataFrame({'cell_id':te.cell_id,'year':te.year,'month':te.month,'actual':te.lst_c,'predicted':p,'model':chosen,'split':'test_2025'}))
    predictions=pd.concat(preds+val_preds,ignore_index=True)
    # monthly results using same final model with 2022-24 training
    bymonth=[]
    for m in sorted(te.month.unique()):
        ix=te.month.eq(m)
        bymonth.append(dict(month=int(m),model=chosen,**metrics_reg(te.loc[ix,'lst_c'],p[ix.to_numpy()])))
    # interpretability: permutation on validation fit (not test)
    perm=permutation_importance(train_models[chosen],va[FEATURES],va.lst_c,
                                scoring='neg_mean_absolute_error',n_repeats=10,random_state=RANDOM,n_jobs=2)
    importance=pd.DataFrame({'feature':FEATURES,'mae_increase_mean':perm.importances_mean,'mae_increase_std':perm.importances_std})
    importance=importance.sort_values('mae_increase_mean',ascending=False)
    # grouped-cell bootstrap for error uncertainty, single selected model (NOT selection)
    te2=te[['cell_id']].copy();te2['abs_error']=np.abs(p-te.lst_c.to_numpy())
    rng=np.random.default_rng(RANDOM);cell_errors=[g.abs_error.to_numpy() for _,g in te2.groupby('cell_id')]
    boots=[]
    for _ in range(400):
        idx=rng.integers(0,len(cell_errors),size=len(cell_errors))
        boots.append(float(np.concatenate([cell_errors[i] for i in idx]).mean()))
    ci=np.quantile(boots,[.025,.975])
    # Paired MAE gain vs same-cell month climatology (positive = ML improvement).
    baseline_pred=preds[2]['predicted'].to_numpy()
    gain=np.abs(baseline_pred-te.lst_c.to_numpy())-np.abs(p-te.lst_c.to_numpy())
    pair=pd.DataFrame({'cell_id':te.cell_id.to_numpy(),'mae_gain_c':gain})
    groups=[g.mae_gain_c.to_numpy() for _,g in pair.groupby('cell_id')]
    gain_boot=[]
    for _ in range(1200):
        idx=rng.integers(0,len(groups),size=len(groups))
        gain_boot.append(float(np.concatenate([groups[i] for i in idx]).mean()))
    gain_ci=np.quantile(gain_boot,[.025,.975])
    save_csv(pd.DataFrame([{'baseline':'CellMonthClimatology','ml_model':chosen,
       'mean_mae_gain_c':float(gain.mean()),'bootstrap_ci_low_c':float(gain_ci[0]),
       'bootstrap_ci_high_c':float(gain_ci[1]),
       'fraction_bootstrap_gain_le_zero':float(np.mean(np.array(gain_boot)<=0)),
       'n_test_records':len(gain),'n_bootstrap':len(gain_boot)}]),
       outdir/'tables'/'regression_gain_vs_climatology.csv')
    save_csv(pd.concat([valid_metrics,pd.DataFrame(test_records)],ignore_index=True),outdir/'tables'/'regression_metrics.csv')
    save_csv(predictions,outdir/'tables'/'regression_predictions.csv')
    save_csv(pd.DataFrame(bymonth),outdir/'tables'/'regression_test_by_month.csv')
    save_csv(importance,outdir/'tables'/'regression_permutation_importance.csv')
    return {'model':chosen,'train_n':len(tr),'validation_n':len(va),'trainval_n':len(train_val),'test_n':len(te),
      'validation_mae':float(cand.iloc[0].mae),'test_mae':float(test_records[-1]['mae']),
      'test_rmse':float(test_records[-1]['rmse']),'test_r2':float(test_records[-1]['r2']),
      'test_mae_cell_bootstrap_95ci':[float(ci[0]),float(ci[1])],
      'mae_gain_vs_climatology_c':float(gain.mean()),
      'mae_gain_vs_climatology_95ci':[float(gain_ci[0]),float(gain_ci[1])]},pd.concat([valid_metrics,pd.DataFrame(test_records)],ignore_index=True),importance,te,p,final_model


def train_classifier_models(o,outdir):
    # Only months with enough LST-qualified cells provide stable reference percentiles.
    d=o[o.qc_joint_ok & o.relative_hotspot.notna()].copy()
    d['relative_hotspot']=d.relative_hotspot.astype(int)
    tr=d[d.year.isin(TRAIN)];va=d[d.year.eq(VALID)];te=d[d.year.eq(TEST)]
    assert len(tr)>100 and len(va)>100 and len(te)>100,(len(tr),len(va),len(te))
    metrics=[]; models={}
    rate=float(tr.relative_hotspot.mean());yva=va.relative_hotspot.to_numpy()
    p=np.zeros(len(va),dtype=int)
    metrics.append(dict(task='relative_hotspot_classification',split='validation_2024',model='AlwaysNotHot',
             **metrics_class(yva,p,np.full(len(va),rate))))
    for name,m in make_cls_models().items():
        model=clone(m).fit(tr[FEATURES],tr.relative_hotspot)
        prob=model.predict_proba(va[FEATURES])[:,1]
        p=(prob>=.5).astype(int);models[name]=model
        metrics.append(dict(task='relative_hotspot_classification',split='validation_2024',model=name,
                      **metrics_class(yva,p,prob)))
    val=pd.DataFrame(metrics)
    # fixed decision threshold .5, compare macro-F1; avoid tuning threshold on 2025
    best=val[val.model.isin(models.keys())].sort_values(['macro_f1','balanced_accuracy'],ascending=False).iloc[0].model
    trainval=d[d.year.le(VALID)];final=clone(make_cls_models()[best]).fit(trainval[FEATURES],trainval.relative_hotspot)
    joblib.dump(final,outdir/'models'/'relative_hotspot_classifier.joblib')
    y=te.relative_hotspot.to_numpy();prob=final.predict_proba(te[FEATURES])[:,1];p=(prob>=.5).astype(int)
    test_rows=[]
    tpr=float(trainval.relative_hotspot.mean());pp=np.zeros(len(te),dtype=int)
    test_rows.append(dict(task='relative_hotspot_classification',split='test_2025',model='AlwaysNotHot',**metrics_class(y,pp,np.full(len(te),tpr))))
    test_rows.append(dict(task='relative_hotspot_classification',split='test_2025',model=best,**metrics_class(y,p,prob)))
    pred=te[['cell_id','year','month','lst_c','relative_hotspot','q75_lst','qc_status']].copy()
    pred['predicted_hotspot']=p;pred['probability_hotspot']=prob
    save_csv(pd.concat([val,pd.DataFrame(test_rows)],ignore_index=True),outdir/'tables'/'classification_metrics.csv')
    save_csv(pred,outdir/'tables'/'classification_test_predictions.csv')
    # Test classification report per class, including support; no invented training curves for tree ensembles.
    report=classification_report(y,p,labels=[0,1],target_names=['not_hot','relative_hot'],zero_division=0,output_dict=True)
    per_class=[{'label':key,**metrics} for key,metrics in report.items() if isinstance(metrics,dict)]
    save_csv(pd.DataFrame(per_class),outdir/'tables'/'classification_test_report.csv')
    class_month=[]
    for mm in sorted(te.month.unique()):
        chosen_idx=te.month.eq(mm).to_numpy()
        class_month.append({'year':TEST,'month':int(mm),**metrics_class(y[chosen_idx],p[chosen_idx],prob[chosen_idx])})
    save_csv(pd.DataFrame(class_month),outdir/'tables'/'classification_test_by_month.csv')
    cm=confusion_matrix(y,p,labels=[0,1]);save_csv(pd.DataFrame(cm,index=['real_not_hot','real_hot'],columns=['pred_not_hot','pred_hot']).reset_index(names='actual'),outdir/'tables'/'classification_confusion_matrix.csv')
    return {'model':best,'train_n':len(tr),'validation_n':len(va),'trainval_n':len(trainval),'test_n':len(te),
           'test_months':sorted([int(x) for x in te.month.unique()]),'test_macro_f1':float(test_rows[-1]['macro_f1']),
           'test_hot_f1':float(test_rows[-1]['hot_f1']),'test_balanced_accuracy':float(test_rows[-1]['balanced_accuracy']),
           'test_roc_auc':float(test_rows[-1]['roc_auc'])},pd.concat([val,pd.DataFrame(test_rows)],ignore_index=True),cm,te,p,prob


def spatial_temporal_test(o,outdir):
    # Hold out 25% of 2-km spatial blocks and remove 500 m adjacent training cells.
    cells=o[['cell_id','gx','gy']].drop_duplicates().sort_values('cell_id').copy()
    cells['spatial_block']=((cells.gx-cells.gx.min())//4).astype(str)+'_'+((cells.gy-cells.gy.min())//4).astype(str)
    train_index,held_index=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=RANDOM).split(cells,groups=cells.spatial_block))
    held=cells.iloc[held_index].copy();other=cells.iloc[train_index].copy()
    held_xy=held[['gx','gy']].to_numpy()
    # fine-resolution grid neighbor buffering at 500m to reduce adjacent leakage
    close=np.zeros(len(other),dtype=bool)
    for k,(x,y) in enumerate(other[['gx','gy']].to_numpy()):
        close[k]=bool(np.any((np.abs(held_xy[:,0]-x)<=1) & (np.abs(held_xy[:,1]-y)<=1)))
    buffered=other.loc[~close]
    hold_cells=set(held.cell_id);train_cells=set(buffered.cell_id)
    save_csv(cells.assign(role=np.where(cells.cell_id.isin(hold_cells),'SPATIAL_TEST',
                  np.where(cells.cell_id.isin(train_cells),'SPATIAL_TRAIN','BUFFER_EXCLUDED'))),
                  outdir/'tables'/'spatial_split_cell_roles.csv')
    d=o[o.qc_joint_ok].copy()
    train=d[d.cell_id.isin(train_cells)&d.year.isin(TRAIN)]
    va=d[d.cell_id.isin(train_cells)&d.year.eq(VALID)]
    test=d[d.cell_id.isin(hold_cells)&d.year.eq(TEST)]
    if min(len(train),len(va),len(test))<30:
        return {'error':'Not enough spatially split data','n':[len(train),len(va),len(test)]},pd.DataFrame()
    models=make_reg_models();vals=[]
    for name,m in models.items():
        fit=clone(m).fit(train[FEATURES],train.lst_c)
        p=fit.predict(va[FEATURES]);vals.append((mean_absolute_error(va.lst_c,p),name))
    vals.sort(); chosen=vals[0][1]
    trval=d[d.cell_id.isin(train_cells)&d.year.le(VALID)]
    fit=clone(models[chosen]).fit(trval[FEATURES],trval.lst_c)
    p=fit.predict(test[FEATURES])
    ref=b_reg_predictions(trval,test,'MonthMedian')
    ref_climat=b_reg_predictions(trval,test,'CellMonthClimatology')
    result=[]
    for name,pred in [('MonthMedian',ref),('CellMonthClimatology',ref_climat),(chosen,p)]:
        result.append(dict(task='spatial_temporal_LST',split='unseen_cells_2025',model=name,**metrics_reg(test.lst_c,pred)))
    save_csv(pd.DataFrame(result),outdir/'tables'/'spatial_temporal_metrics.csv')
    save_csv(pd.DataFrame({'cell_id':test.cell_id,'year':test.year,'month':test.month,'actual_lst_c':test.lst_c,'predicted_lst_c':p}),outdir/'tables'/'spatial_temporal_test_predictions.csv')
    return {'model':chosen,'train_cells':len(train_cells),'holdout_cells':len(hold_cells),'buffer_excluded_cells':int(close.sum()),
           'n_train':len(train),'n_validation':len(va),'n_test':len(test),'test_mae':float(result[-1]['mae']),
           'month_median_baseline_mae':float(result[0]['mae'])},pd.DataFrame(result)


def draw_figures(o,monthly,thresholds,cell,regmetrics,importance,te,p,clmetrics,cm,cls_te,cls_p,out):
    figdir=out/'figures'
    # QC by month
    fig,ax=plt.subplots(figsize=(11,4.3));x=np.arange(len(monthly))
    for key,title in [('qc_joint','Both QC pass'),('qc_lst','LST QC pass'),('lst_available','LST available')]:
        ax.plot(x,monthly[key].values,marker='o',label=title)
    ax.set_xticks(x, [f"{int(y)}-{int(m):02d}" for y,m in zip(monthly.year,monthly.month)],rotation=50,ha='right')
    ax.set_ylim(0,325);ax.set_ylabel('Number of 500m cells');ax.set_title('UrbanCool - Monthly data coverage (308 cells)');ax.grid(alpha=.2);ax.legend(ncol=3,fontsize=9);fig.tight_layout();fig.savefig(figdir/'01_monthly_quality.png',dpi=170);plt.close(fig)
    # LST median QC pass by time and reference eligibility
    q=monthly.merge(thresholds[['year','month','q50_lst','reference_eligible']],on=['year','month'],how='left');fig,ax=plt.subplots(figsize=(11,4.2))
    ax.plot(x,q.q50_lst,marker='o',label='QC-pass median LST (C)')
    bad=x[~q.reference_eligible.fillna(False)];ax.scatter(bad,q.q50_lst.iloc[bad],marker='x',s=90,label='Insufficient reference cohort')
    ax.set_xticks(x,[f'{y}-{m:02d}' for y,m in zip(q.year,q.month)],rotation=50,ha='right');ax.set_ylabel('LST (°C)');ax.set_title('Monthly QC-qualified LST: not a climate-trend estimate');ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(figdir/'02_monthly_lst.png',dpi=170);plt.close(fig)
    # observational spatial persistence map in grid coords
    fig,ax=plt.subplots(figsize=(7,6));s=cell[cell.evidence_sufficient].copy();z=ax.scatter(s.gx,s.gy,c=s.hotspot_frequency,vmin=0,vmax=1,cmap='inferno',s=65,marker='s',linewidths=0)
    ns=cell[~cell.evidence_sufficient];ax.scatter(ns.gx,ns.gy,c='lightgray',marker='s',s=65,label='insufficient support',linewidths=0)
    cbar=fig.colorbar(z,ax=ax,shrink=.80);cbar.set_label('Hot-month fraction, eligible periods');ax.set_aspect('equal');ax.set_xlabel('UTM grid x index');ax.set_ylabel('UTM grid y index');ax.set_title('Observed relative-hotspot persistence\nNOT a validated greening priority');ax.legend(loc='lower left',fontsize=8);fig.tight_layout();fig.savefig(figdir/'03_hotspot_persistence_grid.png',dpi=180);plt.close(fig)
    # Regression metrics
    m=regmetrics[regmetrics.split=='test_2025'].sort_values('mae');fig,ax=plt.subplots(figsize=(8,4));ax.barh(m.model,m.mae);ax.invert_yaxis();ax.set_xlabel('2025 test MAE (°C; smaller is better)');ax.set_title('Temporal holdout comparison');fig.tight_layout();fig.savefig(figdir/'04_regression_model_comparison.png',dpi=170);plt.close(fig)
    # scatter predictions
    fig,ax=plt.subplots(figsize=(5,5));ax.scatter(te.lst_c,p,s=15,alpha=.55);lo=min(te.lst_c.min(),min(p));hi=max(te.lst_c.max(),max(p));ax.plot([lo,hi],[lo,hi],linestyle='--',color='black');ax.set_xlabel('Observed LST (°C)');ax.set_ylabel('Predicted LST (°C)');ax.set_title('2025 temporal test: best ML model');ax.grid(alpha=.2);fig.tight_layout();fig.savefig(figdir/'05_lst_actual_vs_predicted.png',dpi=170);plt.close(fig)
    # importance
    imp=importance.sort_values('mae_increase_mean');fig,ax=plt.subplots(figsize=(6,3.5));ax.barh(imp.feature,imp.mae_increase_mean,xerr=imp.mae_increase_std);ax.set_xlabel('Increase in validation MAE after shuffling (°C)');ax.set_title('Permutation importance - 2024 validation');fig.tight_layout();fig.savefig(figdir/'06_permutation_importance.png',dpi=170);plt.close(fig)
    # Confusion matrix
    fig,ax=plt.subplots(figsize=(4.8,4.4));ConfusionMatrixDisplay(cm,display_labels=['not hot','relative hot']).plot(ax=ax,cmap='Blues',colorbar=False);ax.set_title('2025 relative hotspot classification');fig.tight_layout();fig.savefig(figdir/'07_hotspot_confusion_matrix.png',dpi=170);plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',default='/mnt/data/UrbanCool_2022_2025_Integrated_Audited.csv')
    parser.add_argument('--out',default='/mnt/data/UrbanCool_Stage06')
    a=parser.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    for d in ('tables','figures','models'): (out/d).mkdir(exist_ok=True)
    df=pd.read_csv(a.input)
    assert_clean(df); d=build_qc(df)
    monthly=monthly_qc(d);save_csv(monthly,out/'tables'/'monthly_qc.csv')
    o,thresholds,cell,sensitivity=make_targets(d)
    save_csv(thresholds,out/'tables'/'hotspot_monthly_reference_thresholds.csv')
    save_csv(cell,out/'tables'/'observed_hotspot_persistence_by_cell.csv')
    save_csv(sensitivity,out/'tables'/'hotspot_sensitivity.csv')
    save_csv(o,out/'tables'/'stage06_observation_records.csv')
    reg,regmetrics,importance,te,p,reg_model=train_regressor_models(o,out)
    cl,clmetrics,cm,cl_te,cl_p,cl_prob=train_classifier_models(o,out)
    spatial,spatialmetrics=spatial_temporal_test(o,out)
    draw_figures(o,monthly,thresholds,cell,regmetrics,importance,te,p,clmetrics,cm,cl_te,cl_p,out)
    meta={'project':'UrbanCool AI – HUIT Data Science Challenge 2026',
      'scope':'5-km pilot AOI; 308 grid cells; Jan-Apr 2022-2025',
      'input_file':Path(a.input).name,'input_records':int(len(d)),'distinct_cells':int(d.cell_id.nunique()),
      'qc':'LST>=3 observations over >=80% cell; DW valid>=80% cell',
      'qc_pass_lst':int(d.qc_lst_ok.sum()),'qc_pass_dw':int(d.qc_dw_ok.sum()),'qc_pass_joint':int(d.qc_joint_ok.sum()),
      'qc_no_lst':int(d.lst_c.isna().sum()),'qc_no_dw':int(d.tree_prob.isna().sum()),
      'label_definition':'within each (year,month) among LST QC-pass cells, top 25% LST; only months with >=100 LST QC-pass cells',
      'persistent_candidate_definition':'>=4 QC-qualified months, >=2 years, hotspot fraction >=50% (observational screening only)',
      'eligible_months_for_labels':int(thresholds.reference_eligible.sum()),
      'observed_persistence_supported_cells':int(cell.evidence_sufficient.sum()),
      'persistent_hotspot_candidates':int(cell.persistent_candidate.sum()),
      'target_rows_with_relative_hotspot_label':int(o.relative_hotspot.notna().sum()),
      'features':FEATURES,'feature_note':'contemporaneous Dynamic World + estimated WorldPop and month; NOT future forecast',
      'splits':'Train 2022-2023; validation 2024; final independent temporal test 2025. Refit on train+validation after model choice.',
      'regression':reg,'classification':cl,'spatial_temporal_experiment':spatial,
      'random_seed':RANDOM,'python':platform.python_version(),'scikit_learn':sklearn.__version__,
      'xgboost':xgboost.__version__ if HAS_XGB else None}
    (out/'experiment_manifest.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    report=f'''# UrbanCool AI — Báo cáo Stage 06 (thực nghiệm trên dữ liệu thật)

## Phạm vi và chất lượng dữ liệu
- Dữ liệu: {len(d):,} hàng; {d.cell_id.nunique()} ô lưới; tháng 1–4 của các năm 2022–2025, khu vực thử nghiệm bán kính 5 km.
- LST có giá trị: {d.lst_c.notna().sum():,}; thiếu LST: {d.lst_c.isna().sum()}; thiếu xác suất Dynamic World: {d.tree_prob.isna().sum()}.
- QC LST đạt: {d.qc_lst_ok.sum():,}; đồng thời QC LST + DW đạt: {d.qc_joint_ok.sum():,}.
- Không điền giả cho LST; bản ghi không đạt QC vẫn được lưu ở bảng quan sát đầy đủ.
- QC thử nghiệm (không phải chuẩn khoa học): >=80% diện tích ô có >=3 quan sát nhiệt và >=80% diện tích ô có quan sát Dynamic World.

## Nhãn hồi cứu, không phải thông tin dự báo sẵn có
- Nhãn *relative_hotspot* = LST từ phân vị 75% trở lên trong **cùng tháng/năm**, dựa trên các ô đạt QC LST.
- Chỉ xác định nhãn ở những tháng/năm có ít nhất {MIN_MONTH_TARGET_CELLS} ô đạt QC LST; tháng còn lại để trống, không ép bằng 0.
- Số kỳ có thể tạo nhãn: {thresholds.reference_eligible.sum()}/16; số bản ghi có nhãn: {o.relative_hotspot.notna().sum():,}.
- Điểm nóng kéo dài chỉ là **danh sách ứng viên quan sát**, không khẳng định nơi cần trồng cây hoặc nhân quả do cây xanh.
- Ứng viên quan sát: >= {MIN_MONTHS_PERSIST} kỳ đủ dữ liệu, >= {MIN_YEARS_PERSIST} năm và >= {HOT_PERSIST_CUTOFF:.0%} số kỳ là điểm nóng.
- Số ô đủ dữ liệu xem xét tính lặp lại: {cell.evidence_sufficient.sum()}; số ứng viên: {cell.persistent_candidate.sum()}.

## Hồi quy ước lượng LST (°C)
- Đầu vào: {', '.join(FEATURES)}. Không dùng LST, quan sát LST, trạng thái QC hoặc nhãn điểm nóng làm đặc trưng dự đoán.
- Train: 2022–2023; validation: 2024; giữ nguyên 2025 để kiểm thử sau lựa chọn.
- Mô hình học máy được chọn theo MAE trên validation: **{reg['model']}**.
- Số bản ghi train/validation/test: {reg['train_n']}/{reg['validation_n']}/{reg['test_n']}.
- Test 2025: MAE = **{reg['test_mae']:.3f}°C**, RMSE = **{reg['test_rmse']:.3f}°C**, R² = **{reg['test_r2']:.3f}**.
- Khoảng tin cậy bootstrap theo ô lưới (mô tả sai số, không thay thế nhiều vùng nghiên cứu): [{reg['test_mae_cell_bootstrap_95ci'][0]:.3f}, {reg['test_mae_cell_bootstrap_95ci'][1]:.3f}]°C.
- Tháng 04/2025 có MAE cao, cần phân tích sai lệch theo tháng và bất định trước khi ứng dụng.
- Có so sánh các đường cơ sở GlobalMedian, MonthMedian và CellMonthClimatology. Xem `tables/regression_metrics.csv`.
- So với CellMonthClimatology, lợi thế MAE = **{reg['mae_gain_vs_climatology_c']:.3f}°C**, khoảng bootstrap theo ô [{reg['mae_gain_vs_climatology_95ci'][0]:.3f}, {reg['mae_gain_vs_climatology_95ci'][1]:.3f}]. Bao gồm 0: chưa đủ chứng cứ khẳng định ML vượt baseline.

## Phân loại điểm nóng tương đối theo tháng
- Đầu ra nhị phân: trên/dưới phân vị 75% của những ô QC đủ trong tháng/năm tương ứng.
- Tránh dùng các tháng có quá ít ô QC làm chuẩn ngưỡng; năm 2025 chỉ đánh giá các tháng {cl['test_months']}.
- Chọn mô hình theo Macro-F1 của validation: **{cl['model']}**.
- Train/validation/test: {cl['train_n']}/{cl['validation_n']}/{cl['test_n']}.
- Test 2025: Macro-F1 **{cl['test_macro_f1']:.3f}**; F1 điểm nóng **{cl['test_hot_f1']:.3f}**; balanced accuracy **{cl['test_balanced_accuracy']:.3f}**; ROC-AUC **{cl['test_roc_auc']:.3f}**.
- Nhãn ở tháng test được tính hồi cứu từ phân bố LST của kỳ đó; không sử dụng để huấn luyện, nhưng việc biết ngưỡng đòi hỏi có quan sát tại các ô khác.

## Kiểm tra bổ sung tránh lạc quan do trùng địa điểm
- Không gian: tách nguyên các block 2 km, loại cả ô huấn luyện nằm sát block kiểm thử trong phạm vi một ô 500 m.
- Thời gian: chỉ dùng 2022–2024 (ô huấn luyện) để mô hình hóa, đánh giá trên 2025 tại các ô chưa từng thấy.
- Số ô huấn luyện/giữ lại/loại do sát biên: {spatial.get('train_cells','?')}/{spatial.get('holdout_cells','?')}/{spatial.get('buffer_excluded_cells','?')}.
- MAE spatial-temporal test: {spatial.get('test_mae','?')}°C. Đây mới là kiểm tra 1 lần tách không gian, chưa đủ khẳng định khả năng chuyển vùng rộng.

## Giới hạn khoa học
1. Tất cả kết quả nằm trong 5 km thí điểm; chưa thể ngoại suy toàn Thành phố Hồ Chí Minh.
2. LST là nhiệt độ **bề mặt**, không phải nhiệt độ không khí hoặc chỉ số phơi nhiễm con người.
3. Dữ liệu tháng 1/2023 không có LST đạt QC; các tháng có ít ô QC được bỏ khỏi việc tạo nhãn.
4. `tree_prob`/`built_prob` là xác suất Dynamic World, không phải trực tiếp phần trăm diện tích cây xanh.
5. Các đặc trưng lớp phủ cùng tháng biến đây thành bài toán **ước lượng**, không phải dự báo trước trong tương lai.
6. Chưa sử dụng địa giới TP.HCM chính thức, ảnh thermal gốc có độ phân giải thông tin độc lập thô hơn 30 m, và chưa kiểm tra tính chính xác lớp phủ so với dữ liệu mặt đất.
7. Số lượng ô QC ở các tháng không giống nhau; độ nóng tương đối cần được đọc cùng cờ chất lượng và độ nhạy ngưỡng.
8. Kết quả học máy phải so với baseline; không thể kết luận AI ưu việt nếu baseline tốt hơn.
9. Không khẳng định tác động nhân quả từ cây xanh hoặc giảm nhiệt độ cụ thể do trồng cây.

## Tệp kết quả
- `tables/stage06_observation_records.csv`: đầy đủ dữ liệu, QC và nhãn đã xác định/để thiếu đúng chỗ.
- `tables/monthly_qc.csv`, `tables/hotspot_monthly_reference_thresholds.csv`.
- `tables/observed_hotspot_persistence_by_cell.csv`: chỉ là ứng viên quan sát để khảo sát thêm.
- `tables/regression_metrics.csv`, `tables/classification_metrics.csv`, `tables/classification_test_report.csv`, `tables/classification_test_by_month.csv`, `tables/spatial_temporal_metrics.csv`.
- `figures/`: các biểu đồ QC, nhiệt, bản đồ ô lưới, metric, tầm quan trọng, confusion matrix.
- `models/`: model cuối sau huấn luyện lại với train+validation.
- `experiment_manifest.json`: cấu hình, phiên bản và số liệu tái lập.
'''
    (out/'Bao_cao_Stage06.md').write_text(report,encoding='utf-8')
    print(json.dumps(meta,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
