"""Independent post-run checks for UrbanCool AI Stage06 artifacts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error, confusion_matrix, f1_score

BASE=Path(__file__).resolve().parent
source=pd.read_csv(BASE/'data'/'UrbanCool_2022_2025_Integrated_Audited.csv')
observed=pd.read_csv(BASE/'tables'/'stage06_observation_records.csv')
reg=pd.read_csv(BASE/'tables'/'regression_predictions.csv')
cls=pd.read_csv(BASE/'tables'/'classification_test_predictions.csv')
cm=pd.read_csv(BASE/'tables'/'classification_confusion_matrix.csv')
manifest=json.loads((BASE/'experiment_manifest.json').read_text(encoding='utf-8'))
checks={}
checks['input_rows_exact']=len(source)==4928
checks['all_308_cells_16_periods']=source.cell_id.nunique()==308 and source.groupby('cell_id').size().eq(16).all()
checks['no_duplicate_key']=~source.duplicated(['cell_id','year','month']).any()
checks['source_and_processed_keys_identical']=set(map(tuple,source[['cell_id','year','month']].to_numpy()))==set(map(tuple,observed[['cell_id','year','month']].to_numpy()))
checks['qc_joint_expected_2688']=int((source.qc_joint_pass_80==1).sum())==2688
checks['all_labels_missing_for_reference_ineligible']=observed.loc[~observed.reference_eligible,'relative_hotspot'].isna().all()
valid=observed[observed.relative_hotspot.notna()].copy()
checks['hotspot_labels_follow_q75']=np.array_equal(valid.relative_hotspot.astype(int).to_numpy(),(valid.lst_c>=valid.q75_lst).astype(int).to_numpy())
checks['no_target_or_qc_quality_as_predictors']=set(manifest['features']).isdisjoint({'lst_c','lst_obs','qc_status','relative_hotspot','frac_obs_ge3','frac_dw_valid'})
model=joblib.load(BASE/'models'/'lst_regression_model.joblib')
subset=reg[(reg.split=='test_2025')&(reg.model==manifest['regression']['model'])]
checks['regression_2025_n_matches']=len(subset)==manifest['regression']['test_n']==438
checks['test_mae_reproduced_from_predictions']=abs(mean_absolute_error(subset.actual,subset.predicted)-manifest['regression']['test_mae'])<1e-5
checks['classification_test_n_matches']=len(cls)==manifest['classification']['test_n']==403
checks['classification_macro_f1_reproduced']=abs(f1_score(cls.relative_hotspot,cls.predicted_hotspot,average='macro')-manifest['classification']['test_macro_f1'])<1e-5
matrix=confusion_matrix(cls.relative_hotspot,cls.predicted_hotspot,labels=[0,1])
checks['classification_confusion_matrix_matches_file']=np.array_equal(matrix,cm.iloc[:,1:].to_numpy())
checks['model_can_load']=model is not None
result={'passed':all(bool(x) for x in checks.values()),'checks':{k:bool(v) for k,v in checks.items()},'summary':{'observations':len(source),'labeled':len(valid),'model_test_regression':len(subset),'model_test_classification':len(cls)}}
(BASE/'qa_validation.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(result,indent=2,ensure_ascii=False))
if not result['passed']:raise SystemExit('Stage06 QA failed')
