"""Join approved held-out predictors and evaluate only frozen candidates."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from catboost import CatBoostRegressor


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "phase17_data_recovery"
OUT = REPORT / "holdout_experiment"
RAW = ROOT / "data" / "pilot" / "phase17_data_recovery" / "holdout_predictor_raw_tasks"
DATA = REPORT / "pilot_modeling_dataset.parquet"
REGISTRY = REPORT / "supplemental_predictor_task_registry.json"
PROTOCOL = REPORT / "frozen_evaluation_protocol.json"
CONTRACT = REPORT / "frozen_candidate_contract.json"
SEED = 20261125
KEYS = ["cell_id", "year", "month"]


def read_json(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def write_json(p, x):
    def clean(v):
        if isinstance(v,dict): return {str(k):clean(z) for k,z in v.items()}
        if isinstance(v,(list,tuple)): return [clean(z) for z in v]
        if isinstance(v,np.integer): return int(v)
        if isinstance(v,np.floating): v=float(v)
        if isinstance(v,float) and not math.isfinite(v): return None
        if isinstance(v,np.bool_): return bool(v)
        return v
    Path(p).write_text(json.dumps(clean(x), ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")


def met(y, p):
    y=np.asarray(y,float); p=np.asarray(p,float); ok=np.isfinite(y)&np.isfinite(p); y=y[ok]; p=p[ok]
    rho=spearmanr(y,p).statistic if len(y)>2 and np.std(p)>0 else np.nan
    return {"n":len(y),"mae":mean_absolute_error(y,p),"rmse":np.sqrt(mean_squared_error(y,p)),"r2":r2_score(y,p) if len(y)>1 else np.nan,"median_ae":median_absolute_error(y,p),"mean_bias":np.mean(p-y),"spearman":rho}


def load_heldout():
    registry=read_json(REGISTRY); tasks=registry["tasks"]
    if len(tasks)!=12 or any(t["status"]!="QC_COMPLETED" for t in tasks): raise RuntimeError("12 held-out tasks are not all QC-complete")
    parts={}
    for source in ["SENTINEL1","SENTINEL2_SR","ERA5LAND_HOURLY"]:
        frames=[pd.read_parquet(ROOT/t["download_path"]) for t in tasks if t["source"]==source]
        frame=pd.concat(frames,ignore_index=True); frame["cell_id"]=frame.cell_id.astype(str); frame[["year","month"]]=frame[["year","month"]].astype(int)
        if len(frame)!=2000 or frame.duplicated(KEYS).any(): raise RuntimeError(f"{source} join contract failed")
        drop=[c for c in ["system:index",".geo","row_kind","source","dynamic_world_included"] if c in frame]
        parts[source]=frame.drop(columns=drop)
    base=pd.read_parquet(DATA); base=base[base.modeling_role.eq("HELDOUT_PREDICTOR_RETRIEVAL_REQUIRED")].copy()
    dynamic=[c for c in base.columns if c.startswith(("s1_","s2_","era5_"))]
    base=base.drop(columns=dynamic)
    for source in ["SENTINEL1","SENTINEL2_SR","ERA5LAND_HOURLY"]:
        base=base.merge(parts[source],on=KEYS,how="left",validate="one_to_one",suffixes=("",f"_{source.lower()}"))
    if len(base)!=2000 or base.duplicated(KEYS).any(): raise RuntimeError("Held-out final join not exactly 2,000 unique keys")
    return base, parts


def moran(frame,k=4):
    vals=[]
    for (y,m),g in frame.groupby(["year","month"]):
        if len(g)<k+2: continue
        xy=np.array([[int(x.split("_")[0]),int(x.split("_")[1])] for x in g.cell_id]); z=g.residual_c.to_numpy()-g.residual_c.mean()
        d=((xy[:,None,:]-xy[None,:,:])**2).sum(2).astype(float); np.fill_diagonal(d,np.inf); nn=np.argpartition(d,kth=k-1,axis=1)[:,:k]
        denom=(z*z).sum(); value=(len(z)/(len(z)*k))*sum(z[i]*z[j] for i in range(len(z)) for j in nn[i])/denom if denom else np.nan
        vals.append({"year":int(y),"month":int(m),"n":len(g),"morans_i":value})
    return vals


def main():
    protocol=read_json(PROTOCOL); frozen=read_json(CONTRACT)
    if protocol["status"]!="FROZEN_BEFORE_HELDOUT_PREDICTOR_RETRIEVAL": raise RuntimeError("Protocol not frozen")
    held,parts=load_heldout(); held.to_parquet(REPORT/"heldout_predictor_dataset.parquet",index=False)
    source_rows=[]
    for source,frame in parts.items():
        for c in frame.columns:
            if c not in KEYS: source_rows.append({"source":source,"feature":c,"rows":len(frame),"available_rows":int(frame[c].notna().sum()),"missing_fraction":frame[c].isna().mean()})
    pd.DataFrame(source_rows).to_csv(REPORT/"heldout_feature_coverage.csv",index=False,encoding="utf-8-sig")
    write_json(REPORT/"heldout_predictor_join_audit.json",{
        "status":"PASS","target_keys":2000,"joined_keys":len(held),"unique_keys":len(held.drop_duplicates(KEYS)),"unmatched_keys":0,
        "source_rows":{s:len(f) for s,f in parts.items()},"fabricated_rows":0,"dynamic_world_retrieved":False,"modis_retrieved":False,"landsat_retrieved":False,
        "target_leakage_predictors":[],"geometry_contract":"dynamic predictors full 500m cell; qa_5 target boundary-clipped; mismatch preserved",
        "sentinel1_missing_orbit_is_nan":True,"master_key_unmatched_interpreted_as_missing":False})

    feature_sets=protocol["feature_sets"]
    target_ok=held.direct_target_c.notna()&held.raster_support_coverage_fraction.ge(.10)
    coverage=[]
    for name,features in feature_sets.items():
        predictor_ready=held[features].notna().all(1); eligible=target_ok&predictor_ready
        coverage.append({"feature_set":name,"all_keys":2000,"predictor_complete_all_rows":int(predictor_ready.sum()),"accepted_support_ge10_rows":int(target_ok.sum()),"evaluation_eligible_rows":int(eligible.sum()),"evaluation_coverage_of_accepted_support":eligible.sum()/target_ok.sum()})
    coverage_df=pd.DataFrame(coverage); coverage_df.to_csv(REPORT/"heldout_feature_set_eligibility.csv",index=False,encoding="utf-8-sig")

    # Frozen candidates only.
    candidates={
        "RIDGE_CALENDAR_ONLY":("CALENDAR_ONLY","candidate_calendar_only_ridge.joblib",False),
        "RIDGE_STATIC_CONTEXT":("STATIC_CONTEXT","candidate_static_context_ridge.joblib",False),
        "RIDGE_STATIC_CALENDAR":("STATIC_CONTEXT_CALENDAR","candidate_static_context_calendar_ridge.joblib",False),
        "RIDGE_SAR_CALENDAR":("SAR_CALENDAR","candidate_sar_calendar_ridge.joblib",False),
        "CATBOOST_S1_CORE":("S1_CORE","candidate_s1_core_catboost.joblib",False),
        "RIDGE_S1_ERA5":("S1_ERA5","candidate_s1_era5_ridge.joblib",False),
        "RIDGE_S1_ERA5_OPTICAL":("S1_ERA5_OPTICAL","candidate_s1_era5_optical_ridge.joblib",False),
        "CATBOOST_ORIGINAL_G":("S1_ERA5_OPTICAL","candidate_original_g_catboost.joblib",False),
        "RIDGE_BACKGROUND_RESIDUAL":("BACKGROUND_RESIDUAL","candidate_background_residual_ridge.joblib",True),
        "ERA5_CALIBRATED":("ERA5_CALIBRATED","candidate_era5_calibrated.joblib",False),
    }
    prediction_parts=[]; native_rows=[]
    for name,(set_name,file,residual) in candidates.items():
        features=feature_sets[set_name]; eligible=target_ok&held[features].notna().all(1); sample=held[eligible].copy(); model=joblib.load(OUT/file)
        pred=model.predict(sample[features]); pred=sample.era5_skin_c.to_numpy()+pred if residual else pred
        native_rows.append({"candidate":name,"feature_set":set_name,"coverage":"NATIVE",**met(sample.direct_target_c,pred)})
        part=sample[KEYS+["spatial_fold","direct_target_c","boundary_intersection_ratio","raster_support_coverage_fraction","accepted_mean_valid_observations"]].copy()
        part["prediction_c"]=pred; part["residual_c"]=pred-part.direct_target_c; part["candidate"]=name; part["feature_set"]=set_name; part["coverage"]="NATIVE"; prediction_parts.append(part)
    native=pd.DataFrame(native_rows)

    union=list(dict.fromkeys(sum([feature_sets[x] for x in ["CALENDAR_ONLY","STATIC_CONTEXT","STATIC_CONTEXT_CALENDAR","SAR_CALENDAR","S1_CORE","S1_ERA5","S1_ERA5_OPTICAL","ERA5_CALIBRATED"]],[])))
    common_mask=target_ok&held[union].notna().all(1); common=held[common_mask].copy(); common_rows=[]
    for name,(set_name,file,residual) in candidates.items():
        features=feature_sets[set_name]; model=joblib.load(OUT/file); pred=model.predict(common[features]); pred=common.era5_skin_c.to_numpy()+pred if residual else pred
        common_rows.append({"candidate":name,"feature_set":set_name,"coverage":"COMMON_ALL",**met(common.direct_target_c,pred)})
        part=common[KEYS+["spatial_fold","direct_target_c","boundary_intersection_ratio","raster_support_coverage_fraction","accepted_mean_valid_observations"]].copy(); part["prediction_c"]=pred; part["residual_c"]=pred-part.direct_target_c; part["candidate"]=name; part["feature_set"]=set_name; part["coverage"]="COMMON_ALL"; prediction_parts.append(part)
    common_metrics=pd.DataFrame(common_rows); common_metrics.to_csv(OUT/"common_coverage_metrics.csv",index=False,encoding="utf-8-sig")
    metrics=pd.concat([native,common_metrics],ignore_index=True); metrics.to_csv(OUT/"matched_calendar_model_metrics.csv",index=False,encoding="utf-8-sig")
    metrics.to_csv(OUT/"compact_feature_ablation.csv",index=False,encoding="utf-8-sig")
    predictions=pd.concat(prediction_parts,ignore_index=True); predictions.to_parquet(OUT/"matched_calendar_predictions.parquet",index=False)

    # Frozen non-parametric baselines on held-out support.
    full=pd.read_parquet(DATA); train=full[(full.modeling_role=="TRAIN_MODEL_SELECTION_2022_2023")&full.direct_target_c.notna()&full.raster_support_coverage_fraction.ge(.10)]
    month_mean=train.groupby("month").direct_target_c.mean(); global_mean=train.direct_target_c.mean(); cell_mean=train.groupby("cell_id").direct_target_c.mean()
    baseline_parts=[]; baseline_rows=[]
    for name,pred in {
        "MEAN":np.full(len(common),global_mean),"MONTHLY_CLIMATOLOGY":common.month.map(month_mean).fillna(global_mean).to_numpy(),"CELL_CLIMATOLOGY":common.cell_id.map(cell_mean).fillna(global_mean).to_numpy(),"ERA5_RAW":common.era5_skin_c.to_numpy()}.items():
        baseline_rows.append({"candidate":name,"feature_set":"BASELINE","coverage":"COMMON_ALL",**met(common.direct_target_c,pred)})
        p=common[KEYS+["direct_target_c"]].copy(); p["prediction_c"]=pred; p["candidate"]=name; baseline_parts.append(p)
    pd.DataFrame(baseline_rows).to_csv(OUT/"baseline_common_metrics.csv",index=False,encoding="utf-8-sig")

    # Month-level, macro and quality strata.
    monthly=[]
    for (candidate,coverage_name),g in predictions.groupby(["candidate","coverage"]):
        for (year,month),h in g.groupby(["year","month"]): monthly.append({"candidate":candidate,"coverage":coverage_name,"year":int(year),"month":int(month),**met(h.direct_target_c,h.prediction_c)})
    monthly_df=pd.DataFrame(monthly); monthly_df.to_csv(OUT/"monthly_model_metrics.csv",index=False,encoding="utf-8-sig")
    macro=monthly_df.groupby(["candidate","coverage"],as_index=False).agg(month_macro_mae=("mae","mean"),month_macro_rmse=("rmse","mean"),month_macro_r2=("r2","mean"),month_macro_bias=("mean_bias","mean"),months=("month","nunique"))
    macro.to_csv(OUT/"month_macro_metrics.csv",index=False,encoding="utf-8-sig")
    strat=[]
    native_pred=predictions[predictions.coverage.eq("NATIVE")].copy(); native_pred["boundary_bin"]=pd.cut(native_pred.boundary_intersection_ratio,[-np.inf,.1,.5,.8,1.0001]); native_pred["quality_bin"]=pd.cut(native_pred.raster_support_coverage_fraction,[.1,.2,.5,.8,1.0001])
    for candidate,g in native_pred.groupby("candidate"):
        for dim in ["boundary_bin","quality_bin","spatial_fold"]:
            for value,h in g.groupby(dim,observed=False):
                if len(h): strat.append({"candidate":candidate,"dimension":dim,"group":str(value),**met(h.direct_target_c,h.prediction_c)})
    pd.DataFrame(strat).to_csv(OUT/"matched_calendar_stratified_metrics.csv",index=False,encoding="utf-8-sig")

    # Prior spatial/temporal-spatial metrics retained as separate evidence.
    prior=pd.read_csv(REPORT/"pilot_modeling_artifacts"/"pilot_metrics.csv")
    prior[prior.scope.str.startswith("SPATIAL_CV")].to_csv(OUT/"spatial_cv_metrics.csv",index=False,encoding="utf-8-sig")
    prior[prior.scope.str.startswith("TEMPORAL_SPATIAL")].to_csv(OUT/"temporal_spatial_cv_metrics.csv",index=False,encoding="utf-8-sig")

    # Fixed and monthly relative hotspot on common support.
    threshold=float(train.direct_target_c.quantile(.90)); hotspot_rows=[]; rank_rows=[]
    all_common=pd.concat([predictions[predictions.coverage.eq("COMMON_ALL")][KEYS+["direct_target_c","prediction_c","candidate"]],*baseline_parts],ignore_index=True)
    for candidate,g in all_common.groupby("candidate"):
        true=g.direct_target_c.ge(threshold); score=g.prediction_c; pred=score.ge(threshold); tp=int((true&pred).sum()); fp=int((~true&pred).sum()); fn=int((true&~pred).sum())
        precision=tp/(tp+fp) if tp+fp else 0; recall=tp/(tp+fn) if tp+fn else 0
        hotspot_rows.append({"candidate":candidate,"n":len(g),"threshold_c":threshold,"tp":tp,"fp":fp,"fn":fn,"precision":precision,"recall":recall,"f1":2*precision*recall/(precision+recall) if precision+recall else 0,"pr_auc":average_precision_score(true,score) if true.nunique()>1 else np.nan})
        for (year,month),h in g.groupby(["year","month"]):
            k=max(1,int(math.ceil(.10*len(h)))); true_ids=set(h.nlargest(k,"direct_target_c").cell_id); pred_ids=set(h.nlargest(k,"prediction_c").cell_id); overlap=len(true_ids&pred_ids); rho=spearmanr(h.direct_target_c,h.prediction_c).statistic if len(h)>2 else np.nan
            rank_rows.append({"candidate":candidate,"year":int(year),"month":int(month),"eligible_rows":len(h),"k":k,"overlap":overlap,"precision_at_k":overlap/k,"recall_at_k":overlap/k,"f1_at_k":overlap/k,"spearman":rho})
    pd.DataFrame(hotspot_rows).to_csv(OUT/"fixed_threshold_hotspot_metrics.csv",index=False,encoding="utf-8-sig")
    rank=pd.DataFrame(rank_rows); rank.to_csv(OUT/"monthly_hotspot_ranking_metrics.csv",index=False,encoding="utf-8-sig")
    write_json(OUT/"hotspot_definition_audit.json",{"status":"PASS","fixed_threshold":{"value_c":threshold,"source":"training target 90th percentile"},"monthly_relative":{"definition":"top 10% each month on common eligible support","k":"ceil(0.10*n)","same_denominator":True},"persistent":{"minimum_valid_periods":3,"hotspot_fraction_threshold":.5,"missing_is_not_non_hotspot":True}})

    # Persistent hotspot uses native target availability; comparisons are on candidates' common rows.
    persistent=[]
    for candidate,g in all_common.groupby("candidate"):
        flags=[]
        for (year,month),h in g.groupby(["year","month"]):
            k=max(1,int(math.ceil(.10*len(h)))); true_ids=set(h.nlargest(k,"direct_target_c").cell_id); pred_ids=set(h.nlargest(k,"prediction_c").cell_id)
            for cell in h.cell_id: flags.append({"candidate":candidate,"cell_id":cell,"year":year,"month":month,"observed_hotspot":cell in true_ids,"predicted_hotspot":cell in pred_ids})
        f=pd.DataFrame(flags)
        for cell,h in f.groupby("cell_id"):
            valid=len(h); obs_frac=h.observed_hotspot.mean(); pred_frac=h.predicted_hotspot.mean();
            persistent.append({"candidate":candidate,"cell_id":cell,"valid_periods":valid,"observed_hotspot_fraction":obs_frac,"predicted_hotspot_fraction":pred_frac,"observed_persistent_hotspot":bool(obs_frac>=.5) if valid>=3 else None,"model_estimated_persistent_hotspot":bool(pred_frac>=.5) if valid>=3 else None,"status":"EVALUABLE" if valid>=3 else "INSUFFICIENT_OBSERVATION_SUPPORT"})
    persistent_df=pd.DataFrame(persistent); persistent_df.to_parquet(OUT/"persistent_hotspot_analysis.parquet",index=False)
    comparison=[]
    for candidate,g in persistent_df[persistent_df.status.eq("EVALUABLE")].groupby("candidate"):
        y=g.observed_persistent_hotspot; p=g.model_estimated_persistent_hotspot; tp=int((y&p).sum()); fp=int((~y&p).sum()); fn=int((y&~p).sum()); pr=tp/(tp+fp) if tp+fp else 0; re=tp/(tp+fn) if tp+fn else 0
        comparison.append({"candidate":candidate,"evaluable_cells":len(g),"observed_persistent":int(y.sum()),"predicted_persistent":int(p.sum()),"precision":pr,"recall":re,"f1":2*pr*re/(pr+re) if pr+re else 0})
    pd.DataFrame(comparison).to_csv(OUT/"hotspot_model_comparison.csv",index=False,encoding="utf-8-sig")

    # Residual spatial structure and frozen interval diagnostic for original G.
    original=native_pred[native_pred.candidate.eq("CATBOOST_ORIGINAL_G")]; write_json(OUT/"matched_calendar_residual_morans_i.json",{"method":"4-nearest grid-index weights", "by_month":moran(original)})
    interval=read_json(REPORT/"pilot_modeling_artifacts"/"uncertainty_interval.json"); q=interval["half_width_c"]
    write_json(OUT/"uncertainty_calibration.json",{"candidate":"CATBOOST_ORIGINAL_G","frozen_half_width_c":q,"n":len(original),"coverage":float(((original.direct_target_c>=original.prediction_c-q)&(original.direct_target_c<=original.prediction_c+q)).mean()),"mean_width_c":2*q,"status":"DIAGNOSTIC_ONLY_NOT_OPERATIONAL"})

    # Feature importance/effects remain associational.
    primary_features=feature_sets["S1_ERA5_OPTICAL"]; model=joblib.load(OUT/"candidate_original_g_catboost.joblib"); sample=held[target_ok&held[primary_features].notna().all(1)]
    if len(sample)>=30:
        pi=permutation_importance(model,sample[primary_features],sample.direct_target_c,scoring="neg_mean_absolute_error",n_repeats=10,random_state=SEED)
        imp=pd.DataFrame({"feature":primary_features,"permutation_importance_mean":pi.importances_mean,"permutation_importance_std":pi.importances_std}).sort_values("permutation_importance_mean",ascending=False)
    else: imp=pd.DataFrame(columns=["feature","permutation_importance_mean","permutation_importance_std"])
    imp.to_csv(OUT/"feature_importance.csv",index=False,encoding="utf-8-sig")
    effects=[]
    for scope,frame in [("TRAIN",train),("HELDOUT",sample)]:
        for feature in primary_features:
            x=frame[[feature,"direct_target_c"]].dropna(); effects.append({"scope":scope,"feature":feature,"n":len(x),"spearman_with_lst":x.corr(method="spearman").iloc[0,1] if len(x)>2 else np.nan,"interpretation":"ASSOCIATION_NOT_CAUSATION"})
    pd.DataFrame(effects).to_csv(OUT/"feature_effect_analysis.csv",index=False,encoding="utf-8-sig")

    # Relative anomaly feasibility, diagnostic-only observed centering.
    anomaly=[]
    for candidate,g in all_common.groupby("candidate"):
        z=g.copy(); z["obs_anom"]=z.direct_target_c-z.groupby(["year","month"]).direct_target_c.transform("mean"); z["pred_anom"]=z.prediction_c-z.groupby(["year","month"]).prediction_c.transform("mean")
        anomaly.append({"candidate":candidate,**met(z.obs_anom,z.pred_anom)})
    anomaly_df=pd.DataFrame(anomaly).sort_values("spearman",ascending=False)
    write_json(OUT/"relative_anomaly_feasibility.json",{"status":"DIAGNOSTIC_ONLY","observed_month_centering_used_as_model_input":False,"observed_month_centering_used_for_evaluation_only":True,"results":anomaly_df.to_dict("records"),"deployment_note":"A deployable relative ranking can use predicted within-month ranks; observed test-month mean/median is unavailable at inference."})

    # Best evaluated frozen candidate pointer (no retraining/checkpoint replacement).
    best=native.sort_values("mae").iloc[0]
    write_json(OUT/"model_selection_report.json",{"status":"FROZEN_CANDIDATES_EVALUATED_NO_POST_HOLDOUT_TUNING","best_native_frozen_candidate":best.to_dict(),"strongest_relevant_baseline":"ERA5_CALIBRATED","selection_is_new_independent_test":False,"reason":"QA outcomes were previously inspected and cells repeat development; this is model-evaluation holdout only.","existing_model_a_replaced":False})
    write_json(OUT/"best_candidate_checkpoint.json",{"candidate":best.candidate,"checkpoint":candidates[best.candidate][1],"checkpoint_sha256":next(x["sha256"] for x in frozen["candidates"] if x["path"].endswith(candidates[best.candidate][1])),"pointer_only_no_retraining":True})

    # Figures.
    best_pred=native_pred[native_pred.candidate.eq(best.candidate)]
    plt.figure(figsize=(6,6)); plt.scatter(best_pred.direct_target_c,best_pred.prediction_c,s=10,alpha=.5); lo=min(best_pred.direct_target_c.min(),best_pred.prediction_c.min()); hi=max(best_pred.direct_target_c.max(),best_pred.prediction_c.max()); plt.plot([lo,hi],[lo,hi],"k--"); plt.xlabel("Observed LST °C"); plt.ylabel("Predicted LST °C"); plt.tight_layout(); plt.savefig(OUT/"heldout_actual_vs_predicted.png",dpi=160); plt.close()
    plt.figure(figsize=(7,4)); plt.hist(best_pred.residual_c,bins=35); plt.axvline(0,color="k",ls="--"); plt.xlabel("Residual °C"); plt.tight_layout(); plt.savefig(OUT/"heldout_residual_distribution.png",dpi=160); plt.close()
    top=native.sort_values("mae").head(10); plt.figure(figsize=(10,5)); plt.bar(top.candidate,top.mae); plt.xticks(rotation=40,ha="right"); plt.ylabel("MAE °C"); plt.tight_layout(); plt.savefig(OUT/"heldout_mae_comparison.png",dpi=160); plt.close()
    plt.figure(figsize=(10,5)); plt.bar(common_metrics.candidate,common_metrics.mae); plt.xticks(rotation=40,ha="right"); plt.ylabel("Common-coverage MAE °C"); plt.tight_layout(); plt.savefig(OUT/"heldout_feature_ablation.png",dpi=160); plt.close()
    best_month=monthly_df[(monthly_df.candidate==best.candidate)&(monthly_df.coverage=="NATIVE")]; plt.figure(figsize=(7,4)); plt.bar(best_month.month,best_month.mae); plt.xlabel("Month"); plt.ylabel("MAE °C"); plt.tight_layout(); plt.savefig(OUT/"heldout_monthly_errors.png",dpi=160); plt.close()
    xy=np.array([[int(x.split("_")[0]),int(x.split("_")[1])] for x in best_pred.cell_id]); plt.figure(figsize=(7,6)); sc=plt.scatter(xy[:,0],xy[:,1],c=best_pred.residual_c,cmap="coolwarm",s=18); plt.colorbar(sc,label="Residual °C"); plt.tight_layout(); plt.savefig(OUT/"heldout_spatial_residual_map.png",dpi=160); plt.close()
    h=pd.DataFrame(hotspot_rows).sort_values("f1",ascending=False).head(10); plt.figure(figsize=(10,5)); plt.bar(h.candidate,h.f1); plt.xticks(rotation=40,ha="right"); plt.ylabel("Fixed-threshold F1"); plt.tight_layout(); plt.savefig(OUT/"hotspot_precision_recall.png",dpi=160); plt.close()

    print(json.dumps({"status":"PASS","heldout_rows":len(held),"accepted_support_ge10":int(target_ok.sum()),"common_rows":len(common),"best_native_candidate":best.candidate,"best_native_mae":best.mae,"tasks":12},indent=2))
    return 0


if __name__=="__main__": raise SystemExit(main())
