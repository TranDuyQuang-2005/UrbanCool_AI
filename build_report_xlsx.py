"""Build an Excel research workbook with artifact_tool (not openpyxl)."""
from pathlib import Path
import json
import pandas as pd
from artifact_tool import Workbook, SpreadsheetFile

P=Path(__file__).resolve().parent
manifest=json.loads((P/'experiment_manifest.json').read_text(encoding='utf-8'))
wb=Workbook.create()


def records(path, columns):
    df=pd.read_csv(P/'tables'/path)
    return [[None if pd.isna(v) else (bool(v) if isinstance(v,(bool,)) else float(v) if isinstance(v,(float,)) else int(v) if isinstance(v,(int,)) else str(v)) for v in row] for row in df[columns].itertuples(index=False,name=None)]


def table_sheet(name,title,file,cols,headers=None,widths=None):
    s=wb.worksheets.add(name)
    n=len(cols);last=chr(ord('A')+n-1)
    s.merge_cells(f'A1:{last}1')
    s.get_range('A1').values=[[title]]
    s.get_range(f'A1:{last}1').format={'fill':'#17324D','font':{'bold':True,'color':'#FFFFFF','size':15},'row_height':30}
    s.get_range_by_indexes(2,0,1,n).values=[headers or cols]
    h=s.get_range_by_indexes(2,0,1,n)
    h.format={'fill':'#207878','font':{'bold':True,'color':'#FFFFFF'},'row_height':26,'wrap_text':True}
    data=records(file,cols)
    if data:
        s.get_range_by_indexes(3,0,len(data),n).values=data
        s.tables.add(f'A3:{last}{len(data)+3}',True,'Table'+name.replace(' ','').replace('-',''))
    s.freeze_panes.freeze_rows(3)
    for i,w in enumerate(widths or [19]*n):
        s.get_range_by_indexes(0,i,len(data)+4,1).format.column_width=w
    return s

s=wb.worksheets.add('Overview')
s.merge_cells('A1:F1');s.get_range('A1').values=[['URBANCOOL AI  |  STAGE 06: REAL EXPERIMENTS']]
s.get_range('A1:F1').format={'fill':'#17324D','font':{'bold':True,'color':'#FFFFFF','size':16},'row_height':36}
s.get_range('A3:C3').values=[['RESEARCH INPUT','VALUE','UNIT']]
s.get_range('A3:C3').format={'fill':'#207878','font':{'bold':True,'color':'#FFFFFF'},'row_height':24}
met=[['Spatial grid cells',manifest['distinct_cells'],'cells'],['Time-series observations',manifest['input_records'],'rows'],['QC LST passed',manifest['qc_pass_lst'],'rows'],['QC joint passed',manifest['qc_pass_joint'],'rows'],['Missing LST',manifest['qc_no_lst'],'rows'],['Missing Dynamic World',manifest['qc_no_dw'],'rows'],['Months with reliable hotspot threshold',manifest['eligible_months_for_labels'],'month-year periods'],['Observed persistence candidate cells',manifest['persistent_hotspot_candidates'],'cells'],['Validation-selected LST model',manifest['regression']['model'],'algorithm'],['2025 LST test MAE',manifest['regression']['test_mae'],'°C'],['2025 LST test R2',manifest['regression']['test_r2'],'R²'],['Gain vs same-cell climatology',manifest['regression']['mae_gain_vs_climatology_c'],'°C'],['Gain bootstrap CI lower',manifest['regression']['mae_gain_vs_climatology_95ci'][0],'°C'],['Gain bootstrap CI upper',manifest['regression']['mae_gain_vs_climatology_95ci'][1],'°C'],['2025 hotspot model',manifest['classification']['model'],'algorithm'],['2025 hotspot macro F1',manifest['classification']['test_macro_f1'],'score'],['2025 hotspot F1',manifest['classification']['test_hot_f1'],'score'],['2025 spatially held-out MAE',manifest['spatial_temporal_experiment']['test_mae'],'°C']]
s.get_range_by_indexes(3,0,len(met),3).values=met
s.get_range('A3:A22').format.column_width=39;s.get_range('B3:B22').format.column_width=24;s.get_range('C3:C22').format.column_width=22
s.get_range('A24:F24').merge();s.get_range('A24').values=[['SCOPE & SCIENTIFIC LIMITS']]
s.get_range('A24:F24').format={'fill':'#207878','font':{'bold':True,'color':'#FFFFFF'},'row_height':26}
notes=[
'5-km pilot near HCMC, not the administrative boundary of the whole city.',
'LST is surface temperature, not ambient air temperature or validated human heat exposure.',
'Hotspot labels are retrospective within-month percentile labels (minimum 100 QC-LST cells).',
'2023 Jan has no usable LST; sparse other months are excluded from reference label construction.',
'Land-cover probabilities do not equal greening coverage; same-month satellite inputs are NOT a future forecast.',
'2025 Apr LST regression underpredicts by about 3.05°C; investigate seasonal distribution shift.',
'Baseline gain CI includes zero; no evidence of a decisive model advantage.',
'Population is gridded modelled resident population, not directly measured persons at risk.'
]
for i,note in enumerate(notes,start=25):
    s.merge_cells(f'A{i}:F{i}');s.get_range(f'A{i}').values=[[note]]
s.get_range('A25:F33').format.row_height=23
for c,w in [('D',13),('E',13),('F',13)]:s.get_range(f'{c}1:{c}36').format.column_width=w

q=table_sheet('Monthly QC','QUALITY CONTROL BY MONTH','monthly_qc.csv',
 ['year','month','rows','lst_available','dw_available','qc_lst','qc_dw','qc_joint','mean_lst','median_lst','mean_frac_lst','mean_frac_dw','landsat_scenes','dw_scenes'],widths=[12,11,12,17,17,13,13,13,15,15,19,19,19,14])
thresholds=table_sheet('Hotspot Thresholds','RELATIVE HOTSPOT LABEL REFERENCE','hotspot_monthly_reference_thresholds.csv',
 ['year','month','n_reference','reference_eligible','q50_lst','q75_lst','q70_lst','q80_lst'],widths=[12,12,19,22,18,18,18,18])
p=table_sheet('Hotspot Candidates','OBSERVED HOTSPOT CANDIDATES - RESEARCH SCREENING','observed_hotspot_persistence_by_cell.csv',
 ['cell_id','eligible_months','eligible_years','hotspot_months','hotspot_frequency','avg_anomaly_c','persistent_candidate','support_label','median_tree_prob','median_built_prob','mean_population'],widths=[18,19,19,19,20,22,22,32,21,22,21])
r=table_sheet('Regression Metrics','LST REGRESSION: VALIDATION + TEST','regression_metrics.csv',
 ['split','model','n','mae','rmse','r2','bias_mean_pred_minus_obs'],widths=[23,26,12,16,16,16,26])
cl=table_sheet('Classification','RETROSPECTIVE RELATIVE HOTSPOT CLASSIFICATION','classification_metrics.csv',
 ['split','model','n','positive_rate','balanced_accuracy','macro_f1','hot_precision','hot_recall','hot_f1','roc_auc','average_precision'],widths=[25,24,11,17,21,14,18,16,14,14,19])
sp=table_sheet('Spatial Test','UNSEEN SPATIAL BLOCKS IN YEAR 2025','spatial_temporal_metrics.csv',
 ['split','model','n','mae','rmse','r2','bias_mean_pred_minus_obs'],widths=[24,28,11,18,18,18,27])
im=table_sheet('Importance','VALIDATION PERMUTATION IMPORTANCE','regression_permutation_importance.csv',
 ['feature','mae_increase_mean','mae_increase_std'],widths=[25,28,28])
sens=table_sheet('Sensitivity','PERSISTENCE SENSITIVITY TO PERCENTILE','hotspot_sensitivity.csv',
 ['definition','n_supported_cells','n_persistent_candidates'],widths=[31,25,30])
try:
    ch=r.charts.add('bar',r.get_range('B3:D7'))
    ch.title_text='Validation model error (MAE; reference table)'
    ch.set_position('I3','Q19')
except Exception as e:print('Chart skipped:',str(e)[:160])
out=P/'UrbanCool_Stage06_Report.xlsx'
SpreadsheetFile.export_xlsx(wb).save(str(out))
print('Created',out,out.stat().st_size)
try:
    print(wb.inspect({'kind':'table','range':'Overview!A3:C10','include':'values','table_max_rows':8,'table_max_cols':3}).ndjson[:1500])
except Exception as e:print('Inspect issue',str(e)[:200])
