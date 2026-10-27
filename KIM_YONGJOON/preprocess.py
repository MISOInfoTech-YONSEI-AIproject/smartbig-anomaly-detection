"""5개 샘플 파일의 보존 중심 EDA. 원본 파일은 수정하지 않는다.

실행: python preprocess.py --data-dir data/raw --output-dir results_private
게이트웨이 컬럼의 역할, 날짜 순서, 시간대는 분석 가정이다. docs를 먼저 읽는다.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd

FILES = {
    'gateway': 'raw_gateway_log_20260601_20260613.csv',
    'motion': 'raw_motion_20260613.csv',
    'equipment': 'raw_equipment_log_2026q2.csv',
    'registry': 'raw_patient_device_list_20260613.xlsx',
    'legacy': 'raw_legacy_risk_assessment.xlsx',
}
SHEETS = {'환자목록':'patients','장비목록':'devices','간호기록':'nursing',
          '위험평가':'risk','판정이력':'history','통합평가':'integrated'}
GW = [f'c{i:02d}' for i in range(1,12)]
NUM = {'gateway':['c05','c06','c08'], 'motion':['움직임지수','부동시간'],
       'patients':['나이'], 'risk':['점수'], 'integrated':['통합점수','우선순위']}
DATES = {'gateway':['c04','c11'],'motion':['측정일시'],'equipment':['일자'],
         'patients':['입원일'],'devices':['설치일'],'nursing':['일시'],
         'risk':['평가일시'],'history':['시작','종료'],'integrated':['평가일시']}
KEYS = {'gateway':['c02','c03','c04'],'motion':['환자번호','측정일시']}
TOKENS = {'','null','nan','n/a','#n/a','-','..','미상'}
DEFAULT = {'timezone':'Asia/Seoul','slash_date_order':'month_first',
           'interpolation_max_span_seconds':120,'join_tolerance_seconds':60,
           'equipment_context_max_age_hours':24,'iqr_multiplier':3.0,
           'min_group_observations':20}
TRUE = {'1','y','true','재실','o','양성'}
FALSE = {'0','n','false','부재','x','음성'}
POSTURE = {'앙와위':'SUPINE','좌측위':'LEFT_LATERAL','우측위':'RIGHT_LATERAL',
           '복와위':'PRONE','좌위':'SITTING','기립':'STANDING'}

def save_csv(df, path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(path,index=False,encoding='utf-8-sig',compression='infer')

def scalar_text(s):
    return s.astype('string').fillna('<NA>')

def read_sources(data_dir):
    """CSV 물리 행/Excel 행 번호를 보존하고 형식 오류와 안내문도 기록한다."""
    root=Path(data_dir); tables={}; layout=[]; manifest=[]
    for key,filename in FILES.items():
        path=root/filename
        if not path.is_file(): raise FileNotFoundError(f'필수 파일 없음: {filename}')
        manifest.append({'file':filename,'bytes':path.stat().st_size,
                         'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        if path.suffix=='.csv':
            sep={'gateway':';','motion':'\t','equipment':','}[key]
            rows=[]; positions=[]; header=GW if key=='gateway' else None
            with path.open(encoding='utf-8-sig',newline='') as f:
                reader=csv.reader(f,delimiter=sep)
                for row in reader:
                    line=reader.line_num
                    reason=None
                    if not row or all(not str(x).strip() for x in row): reason='blank_row'
                    elif row[0].lstrip().startswith('#'): reason='footer_comment'
                    elif header is None:
                        header=row; reason='column_header'
                    elif len(row)!=len(header): reason=f'quarantine_field_count_{len(row)}_expected_{len(header)}'
                    if reason:
                        layout.append({'table':key,'file':filename,'source_row':line,
                                       'reason':reason,'raw_record':json.dumps(row,ensure_ascii=False)})
                    else: rows.append(row);positions.append(line)
            d=pd.DataFrame(rows,columns=header,dtype='string')
            d.insert(0,'_source_row',positions); tables[key]=d
        else:
            sheets=pd.read_excel(path,sheet_name=None,header=None,dtype=str,keep_default_na=False)
            for sheet,grid in sheets.items():
                if grid.empty:
                    layout.append({'table':sheet,'file':filename,'source_row':0,'reason':'empty_sheet','raw_record':''});continue
                if sheet not in SHEETS: raise ValueError(f'검토하지 않은 시트: {sheet}')
                key2=SHEETS[sheet]
                candidates=[i for i,row in grid.iterrows() if '환자번호' in row.to_list()]
                if len(candidates)!=1: raise ValueError(f'{sheet}: 헤더를 유일하게 찾지 못함')
                hi=candidates[0]; header=grid.iloc[hi].to_list(); rows=[];positions=[]
                for i,row in grid.iterrows():
                    values=row.to_list(); nonempty=[str(x).strip() for x in values if str(x).strip()]
                    reason='title_or_header' if i<=hi else ('blank_row' if not nonempty else ('footer_note' if nonempty[0].startswith('※') else None))
                    if reason: layout.append({'table':key2,'file':filename,'source_row':i+1,'reason':reason,'raw_record':json.dumps(values,ensure_ascii=False)})
                    else: rows.append(values);positions.append(i+1)
                d=pd.DataFrame(rows,columns=header,dtype='string');d.insert(0,'_source_row',positions);tables[key2]=d
    for name,d in tables.items(): d.insert(0,'_row_id',name+':'+d['_source_row'].astype(str))
    return tables,pd.DataFrame(layout),pd.DataFrame(manifest)

def parse_dates(s, config):
    """명시적 형식만 허용. 12자리 숫자는 Unix 시간이 아닌 YYYYMMDDHHMM."""
    values=s.astype('string').str.strip().str.replace(r'\s+KST$','',regex=True)
    out=pd.Series(pd.NaT,index=s.index,dtype='datetime64[ns]')
    formats=['%Y-%m-%d %H:%M:%S','%Y/%m/%d %H:%M:%S','%Y.%m.%d %H:%M',
             '%Y%m%d%H%M','%Y-%m-%d','%Y/%m/%d','%Y.%m.%d']
    formats += (['%m/%d/%Y %H:%M','%m/%d/%y','%m/%d/%Y'] if config['slash_date_order']=='month_first'
                else ['%d/%m/%Y %H:%M','%d/%m/%y','%d/%m/%Y'])
    for fmt in formats:
        mask=out.isna() & values.notna()
        if mask.any(): out.loc[mask]=pd.to_datetime(values.loc[mask],format=fmt,errors='coerce',exact=True)
    return out.dt.tz_localize(config['timezone'],ambiguous='NaT',nonexistent='NaT')

def normalize(tables, config):
    clean={}; audits=[]; flags=[]
    def flag(name,d,col,mask,reason):
        ids=d.loc[mask.fillna(False),'_row_id']
        if len(ids): flags.append(pd.DataFrame({'table':name,'row_id':ids,'column':col,'reason':reason}))
    for name,raw in tables.items():
        d=raw.copy()
        for col in raw.columns:
            if col.startswith('_'): continue
            original=raw[col]; stripped=original.astype('string').str.strip()
            missing=stripped.str.lower().isin(TOKENS)
            norm=stripped.mask(missing,pd.NA)
            reason=pd.Series('trim_whitespace',index=d.index,dtype='string')
            reason.loc[missing]='missing_marker_to_NA'
            if col in NUM.get(name,[]):
                source=norm
                if name=='patients' and col=='나이': source=source.str.replace(r'^(?:만\s*)?(\d+)\s*세$',r'\1',regex=True)
                norm=pd.to_numeric(source,errors='coerce').astype('Float64')
                invalid=norm.isna() & source.notna()
                infinite=norm.notna() & ~np.isfinite(norm.astype(float))
                invalid=invalid | infinite;norm=norm.mask(infinite,pd.NA)
                reason.loc[~missing]='numeric_parse'
                reason.loc[invalid]='numeric_parse_failed_to_NA'
                flag(name,d,col,invalid,'numeric_parse_failed')
            elif col in DATES.get(name,[]):
                source=norm;norm=parse_dates(source,config)
                invalid=source.notna() & norm.isna()
                reason.loc[~missing]='datetime_parse_assumed_local_timezone'
                reason.loc[invalid]='datetime_parse_failed_to_NaT'
                flag(name,d,col,invalid,'datetime_parse_failed')
                parts=source.str.extract(r'^(\d{1,2})/(\d{1,2})/(\d{2,4})(?:\s|$)')
                ambiguous=pd.to_numeric(parts[0],errors='coerce').le(12)&pd.to_numeric(parts[1],errors='coerce').le(12)
                flag(name,d,col,ambiguous,'ambiguous_slash_date_assumed_'+config['slash_date_order'])
            elif (name=='motion' and col in ['재실','이탈']) or (name=='history' and col=='판정'):
                mapping={**{x:'1' for x in TRUE},**{x:'0' for x in FALSE}}
                # 임의의 미등록 토큰은 지우지 않고 보존한다.
                lower=norm.str.lower(); mapped=lower.map(mapping)
                flag(name,d,col,norm.notna()&mapped.isna(),'unmapped_binary_token_preserved')
                norm=mapped.where(mapped.notna(),norm).astype('string')
                reason.loc[~missing]='binary_alias_normalized_provisional'
            elif name=='motion' and col=='자세':
                norm=norm.replace(POSTURE)
                flag(name,d,col,norm.str.fullmatch(r'[1-6]',na=False),'posture_numeric_code_unconfirmed')
                reason.loc[~missing]='posture_text_alias_or_trim'
            elif name=='gateway' and col=='c09':
                norm=norm.str.upper();reason.loc[~missing]='quality_text_case_normalized_role_unconfirmed'
            elif name=='gateway' and col=='c07':
                norm=norm.str.lower();reason.loc[~missing]='unit_text_case_normalized_no_unit_conversion'
            d[col]=norm
            before=scalar_text(original);after=scalar_text(norm)
            changed=before.ne(after)
            if changed.any():
                audits.append(pd.DataFrame({'table':name,'row_id':d.loc[changed,'_row_id'],
                    'source_row':d.loc[changed,'_source_row'],'column':col,'before':before[changed],
                    'after':after[changed],'reason':reason[changed],'stage':'normalize'}))
        clean[name]=d
        content=[c for c in d if not c.startswith('_')]
        flag(name,d,'*',d.duplicated(content,keep=False),'normalized_exact_duplicate_candidate_preserved')
        if name in KEYS:
            good=d[KEYS[name]].notna().all(axis=1)
            flag(name,d,'*',good&d.duplicated(KEYS[name],keep=False),'duplicate_entity_time_candidate_preserved')
            serial='c01' if name=='gateway' else 'NO'
            payload=[c for c in content if c!=serial]
            flag(name,d,'*',d.duplicated(payload,keep=False),'duplicate_payload_ignoring_sequence_preserved')
        pid='c02' if name=='gateway' else '환자번호'
        flag(name,d,pid,~d[pid].str.fullmatch(r'P\d{5}',na=False),'patient_id_format_unconfirmed')
    audit=pd.concat(audits,ignore_index=True) if audits else pd.DataFrame(columns=['table','row_id','source_row','column','before','after','reason','stage'])
    fl=pd.concat(flags,ignore_index=True) if flags else pd.DataFrame(columns=['table','row_id','column','reason'])
    return clean,audit,fl

def outlier_flags(tables, config):
    """통계적 후보이며 오류/질병 판정이 아님. 원본값과 0을 그대로 보존."""
    result={}; thresholds=[]
    for name in ['gateway','motion']:
        d=tables[name];f=pd.DataFrame(False,index=d.index,columns=NUM[name])
        for col in NUM[name]:
            keys=['c02','c03'] if name=='gateway' else ['환자번호']
            if col=='c06': keys=keys+['c07']  # 서로 다른 단위 문자열을 섞지 않는다.
            for entity,g in d.groupby(keys,dropna=False,sort=False):
                valid=g[col].dropna()
                if len(valid)<config['min_group_observations']: continue
                q1,q3=valid.quantile([.25,.75]);iqr=q3-q1
                if iqr<=0: continue
                low=q1-config['iqr_multiplier']*iqr;high=q3+config['iqr_multiplier']*iqr
                mask=g[col].lt(low)|g[col].gt(high)
                f.loc[g.index,col]=mask.fillna(False)
                thresholds.append({'table':name,'column':col,'group':str(entity),'low':low,'high':high,'n':len(valid)})
        result[name]=f
    return result,pd.DataFrame(thresholds)

def interpolate_motion(d, flags, max_span_seconds, strict_context=True):
    """오프라인 비교 전용. 기존 NA 한 점만 양쪽 관측값 사이에서 보간.
    환자/재실/이탈/자세 동일, 양끝 간격 제한, 중복 시각·이상 후보 제외.
    새 시간 행 생성, 상태값/부동시간 보간, 외삽은 하지 않는다.
    """
    out=d.copy(); records=[];time='측정일시';col='움직임지수'
    valid=d['환자번호'].notna()&d[time].notna()
    duplicate=d.duplicated(['환자번호',time],keep=False)
    # 중복행을 미리 제거하지 않는다. 제거하면 양옆 행을 잘못 연결할 수 있다.
    for _,g in d.loc[valid].groupby('환자번호',sort=False):
        g=g.sort_values([time,'_source_row']);v=g[col];t=g[time]
        span=(t.shift(-1)-t.shift(1)).dt.total_seconds()
        ok=v.isna()&v.shift(1).notna()&v.shift(-1).notna()&span.gt(0)&span.le(max_span_seconds)
        ok &= (t-t.shift(1)).dt.total_seconds().gt(0)&(t.shift(-1)-t).dt.total_seconds().gt(0)
        ok &= ~duplicate.loc[g.index]&~duplicate.loc[g.index].shift(1,fill_value=True)&~duplicate.loc[g.index].shift(-1,fill_value=True)
        ok &= ~flags.loc[g.index,col].shift(1,fill_value=True)&~flags.loc[g.index,col].shift(-1,fill_value=True)
        for state in ['재실','이탈','자세']:
            s=g[state];ok &= s.notna()&s.eq(s.shift(1))&s.eq(s.shift(-1))
        if strict_context:
            # 부재/이탈/미확인 자세 코드의 같은 값 반복만으로 보간하지 않는다.
            ok &= g['재실'].eq('1') & g['이탈'].eq('0') & g['자세'].isin(POSTURE.values())
        fraction=(t-t.shift(1)).dt.total_seconds()/span
        candidates=v.shift(1)+(v.shift(-1)-v.shift(1))*fraction
        ids=g.index[ok.fillna(False)]
        out.loc[ids,col]=candidates.loc[ids]
        for i in ids:
            records.append({'table':'motion','row_id':d.at[i,'_row_id'],'source_row':d.at[i,'_source_row'],
                'column':col,'before':'<NA>','after':str(out.at[i,col]),
                'reason':f'offline_single_gap_{"present_no_exit_known_posture" if strict_context else "same_state_legacy"}_span_le_{max_span_seconds}s','stage':'interpolate'})
    return out,pd.DataFrame(records,columns=['table','row_id','source_row','column','before','after','reason','stage'])

def profiles(raw,clean):
    columns=[];stats=[];categories=[];times=[]
    for name,d in clean.items():
        for c in d:
            if c.startswith('_'): continue
            s=d[c];r=raw[name][c]
            columns.append({'table':name,'column':c,'rows':len(d),'raw_dtype':'string',
                'parsed_dtype':str(s.dtype),'raw_blank_count':int(r.str.strip().eq('').sum()),
                'missing_count':int(s.isna().sum()),'missing_rate':float(s.isna().mean()),
                'distinct_nonmissing':int(s.nunique(dropna=True))})
            if c in NUM.get(name,[]):
                x=s.dropna().astype(float)
                v=x.describe(percentiles=[.01,.25,.5,.75,.99]).to_dict()
                stats.append({'table':name,'column':c,**v,'zeros':int(x.eq(0).sum())})
            elif c not in DATES.get(name,[]) and s.nunique()<=60 and c not in ['담당','작성자']:
                for value,count in s.fillna('<NA>').value_counts().items():
                    categories.append({'table':name,'column':c,'value':value,'count':count})
        for c in DATES.get(name,[]):
            times.append({'table':name,'column':c,'min':str(d[c].min()),'max':str(d[c].max()),'missing':int(d[c].isna().sum())})
    return pd.DataFrame(columns),pd.DataFrame(stats),pd.DataFrame(categories),pd.DataFrame(times)

def temporal_profile(clean):
    intervals=[];events=[]
    for name in ['gateway','motion']:
        d=clean[name];keys=KEYS[name][:-1];t=KEYS[name][-1]
        for _,g in d.dropna(subset=KEYS[name]).groupby(keys,sort=False):
            rawdiff=g[t].diff().dt.total_seconds();g=g.sort_values([t,'_source_row'])
            diff=g[t].diff().dt.total_seconds()
            intervals.extend({'table':name,'seconds':float(v)} for v in diff.dropna())
            for i in g.index[diff.gt(120)]: events.append({'table':name,'row_id':g.at[i,'_row_id'],'reason':'time_gap_gt_120s_review_only','seconds':diff.at[i]})
            for i in rawdiff.index[rawdiff.lt(0)]: events.append({'table':name,'row_id':d.at[i,'_row_id'],'reason':'source_order_time_reversal','seconds':rawdiff.at[i]})
    return pd.DataFrame(intervals),pd.DataFrame(events,columns=['table','row_id','reason','seconds'])

def compare_methods(clean,flags,config):
    variants={};compare=[];dist=[];decisions=[]
    filled,ia=interpolate_motion(clean['motion'],flags['motion'],config['interpolation_max_span_seconds'])
    for name in ['gateway','motion']:
        d=clean[name];cols=NUM[name]
        allcols=[c for c in d if not c.startswith('_')]
        methods={'preserve_flags':d.copy(),
                 'dropna_all_columns':d.dropna(subset=allcols).copy(),
                 'complete_required_only':d.dropna(subset=KEYS[name]+cols).copy(),
                 'offline_short_gap':filled.copy() if name=='motion' else d.copy()}
        extreme=flags[name].any(axis=1)
        for method,v in methods.items():
            variants[(name,method)]=v
            removed=d.index.difference(v.index)
            for i in removed:
                subset=allcols if method=='dropna_all_columns' else KEYS[name]+cols
                absent=[c for c in subset if pd.isna(d.at[i,c])]
                decisions.append({'table':name,'method':method,'row_id':d.at[i,'_row_id'],'action':'excluded_in_comparison_only','reason':'missing:'+','.join(absent)})
            changed=(scalar_text(v['움직임지수']).ne(scalar_text(d.loc[v.index,'움직임지수']))) if name=='motion' else pd.Series(False,index=v.index)
            compare.append({'table':name,'method':method,'input_rows':len(d),'output_rows':len(v),
                'excluded_rows':len(removed),'changed_measurement_rows':int(changed.sum()),
                'retention_rate':len(v)/len(d),'numeric_missing_rate':float(v[cols].isna().to_numpy().mean()) if len(v) else np.nan,
                'all_column_missing_rate':float(v[allcols].isna().to_numpy().mean()) if len(v) else np.nan,
                'outlier_candidate_rows_before':int(extreme.sum()),'outlier_candidate_rows_retained':int(extreme.loc[v.index].sum()),
                'applicability':'motion_only_experiment' if method=='offline_short_gap' else 'comparison',
                'note':'no_interpolation_unconfirmed_gateway_schema' if name=='gateway' and method=='offline_short_gap' else ''})
            for c in cols:
                x=v[c].dropna().astype(float);ref=d[c].dropna().astype(float)
                dist.append({'table':name,'method':method,'column':c,'n':len(x),
                    'missing_count':int(v[c].isna().sum()),'missing_rate':float(v[c].isna().mean()) if len(v) else np.nan,
                    'mean':x.mean(),'std':x.std(),'p01':x.quantile(.01),'p50':x.median(),'p99':x.quantile(.99),
                    'min':x.min(),'max':x.max(),'mean_delta_from_preserve':x.mean()-ref.mean(),
                    'zero_count':int(x.eq(0).sum())})
    return variants,pd.DataFrame(compare),pd.DataFrame(dist),pd.DataFrame(decisions),ia

def guarded_asof(left,right,by,left_time,right_time,tolerance):
    """오른쪽 중복 시각은 값 없는 장벽으로 남긴다. 과거 행으로 우회하지 않는다."""
    r=right.dropna(subset=by+[right_time]).copy()
    key=by+[right_time]
    r['_right_key_ambiguous']=r.duplicated(key,keep=False)
    for c in r.columns:
        if c not in key+['_right_key_ambiguous']:
            r[c]=r[c].mask(r['_right_key_ambiguous'])
    r=r.drop_duplicates(key,keep='first')
    l=left.dropna(subset=by+[left_time]).copy()
    return pd.merge_asof(l.sort_values(left_time),r.sort_values(right_time),
        left_on=left_time,right_on=right_time,by=by,direction='backward',tolerance=pd.Timedelta(tolerance))

def linking(clean,config):
    """접합 가능성 조사만 수행. 스냅샷 매핑을 과거의 사실로 확정하지 않는다."""
    g=clean['gateway'].rename(columns={'c02':'patient_id','c03':'device_id','c04':'time','_row_id':'gateway_row_id'})
    m=clean['motion'].rename(columns={'환자번호':'patient_id','측정일시':'motion_time','_row_id':'motion_row_id'})
    registry=clean['devices'].rename(columns={'환자번호':'patient_id','장비번호':'device_id'})
    registry_keys=registry.dropna(subset=['patient_id','device_id'])[['patient_id','device_id']].drop_duplicates()
    left=g[['gateway_row_id','patient_id','device_id','time','c05','c06','c07','c08','c09']].copy()
    left=left.merge(registry_keys.assign(snapshot_pair_found=True),on=['patient_id','device_id'],how='left',validate='many_to_one')
    left['snapshot_pair_found']=left['snapshot_pair_found'].eq(True)
    matched=guarded_asof(left,m[['patient_id','motion_time','motion_row_id','움직임지수','자세','재실','이탈']],
        ['patient_id'],'time','motion_time',f"{config['join_tolerance_seconds']}s")
    matched['motion_age_seconds']=(matched['time']-matched['motion_time']).dt.total_seconds()
    matched=matched.rename(columns={'_right_key_ambiguous':'motion_key_ambiguous'})
    matched['join_basis']='patient+time_only_motion_has_no_device_id'
    eq=clean['equipment'].rename(columns={'환자번호':'patient_id','설비':'device_id','일자':'equipment_time','_row_id':'equipment_row_id','상태':'equipment_state'})
    eqcols=['patient_id','device_id','equipment_time','equipment_row_id','equipment_state','구분']
    joined=guarded_asof(matched,eq[eqcols],['patient_id','device_id'],'time','equipment_time',f"{config['equipment_context_max_age_hours']}h")
    joined=joined.rename(columns={'_right_key_ambiguous':'equipment_key_ambiguous'})
    joined['equipment_age_seconds']=(joined['time']-joined['equipment_time']).dt.total_seconds()
    stats=[{'metric':'gateway_total','value':len(g)},
           {'metric':'gateway_valid_join_keys','value':len(joined)},
           {'metric':'snapshot_pair_found','value':int(joined['snapshot_pair_found'].sum())},
           {'metric':f"motion_matches_backward_{config['join_tolerance_seconds']}s",'value':int(joined['motion_row_id'].notna().sum())},
           {'metric':'motion_matches_exact','value':int((joined['motion_age_seconds'].eq(0)&joined['motion_row_id'].notna()).sum())},
           {'metric':'motion_ambiguous_latest_key_blocked','value':int(joined['motion_key_ambiguous'].eq(True).sum())},
           {'metric':f"equipment_context_matches_{config['equipment_context_max_age_hours']}h",'value':int(joined['equipment_row_id'].notna().sum())},
           {'metric':'motion_duplicate_patient_time_rows_excluded_as_right','value':int(m.duplicated(['patient_id','motion_time'],keep=False).sum())},
           {'metric':'registry_device_ids_with_multiple_patients','value':int(registry.groupby('device_id')['patient_id'].nunique().gt(1).sum())},
           {'metric':'registry_duplicate_patient_device_rows','value':int(registry.duplicated(['patient_id','device_id'],keep=False).sum())}]
    return joined,pd.DataFrame(stats)

def label_review(clean):
    h=clean['history'].copy();m=clean['motion']
    spans=m.groupby('환자번호')['측정일시'].agg(['min','max'])
    h=h.merge(spans,left_on='환자번호',right_index=True,how='left',validate='many_to_one')
    h['start_in_motion_span']=h['시작'].ge(h['min'])&h['시작'].le(h['max'])
    h['zero_duration']=h['시작'].eq(h['종료'])
    h['end_before_start']=h['종료'].lt(h['시작'])
    h['label_candidate_only']=h['검토상태'].eq('확정')&h['판정출처'].eq('관리자판정')&h['판정'].isin(['0','1'])
    summary=h.groupby(['판정출처','검토상태','판정'],dropna=False).agg(rows=('_row_id','size'),
        start_in_motion_span=('start_in_motion_span','sum'),zero_duration=('zero_duration','sum')).reset_index()
    return h,summary

def relational_review(clean):
    g=clean['gateway'];m=clean['motion'];p=clean['patients'];h=clean['history']
    paired=m[['_row_id','환자번호','측정일시']].merge(p[['환자번호','입원일']],on='환자번호',how='left',validate='many_to_one')
    before=paired['측정일시'].lt(paired['입원일'])
    summary=[{'metric':'motion_rows_before_snapshot_admission','value':int(before.sum())},
        {'metric':'patients_with_motion_before_snapshot_admission','value':int(paired.loc[before,'환자번호'].nunique())},
        {'metric':'gateway_c04_equals_c11','value':int(g.c04.eq(g.c11).sum())},
        {'metric':'history_zero_duration_rows','value':int(h['시작'].eq(h['종료']).sum())}]
    for name in ['gateway','motion']:
        d=clean[name];serial='c01' if name=='gateway' else 'NO'
        payload=[x for x in d if not x.startswith('_') and x!=serial]
        summary += [{'metric':name+'_duplicate_key_rows','value':int(d.duplicated(KEYS[name],keep=False).sum())},
                    {'metric':name+'_payload_duplicate_extra_rows','value':int(d.duplicated(payload).sum())}]
    return pd.DataFrame(summary),paired.loc[before]

def run(data_dir,output_dir,config=None):
    cfg=DEFAULT| (config or {});root=Path(output_dir);root.mkdir(parents=True,exist_ok=True)
    raw,layout,manifest=read_sources(data_dir)
    clean,audit,flags=normalize(raw,cfg)
    outliers,thresholds=outlier_flags(clean,cfg)
    for name,f in outliers.items():
        for col in f:
            ids=clean[name].loc[f[col],'_row_id']
            if len(ids): flags=pd.concat([flags,pd.DataFrame({'table':name,'row_id':ids,'column':col,'reason':'within_group_3IQR_candidate_preserved'})],ignore_index=True)
    columns,stats,categories,times=profiles(raw,clean)
    intervals,time_events=temporal_profile(clean)
    variants,comparison,distribution,excluded,ia=compare_methods(clean,outliers,cfg)
    joined,join_summary=linking(clean,cfg);labels,label_summary=label_review(clean)
    relational,admission_cases=relational_review(clean)
    for col in outliers['gateway']:
        lookup=pd.Series(outliers['gateway'][col].to_numpy(),index=clean['gateway']['_row_id'])
        joined[col+'_iqr_candidate']=joined.gateway_row_id.map(lookup).eq(True)
    c06groups=[]
    for unit,group in clean['gateway'].groupby('c07',dropna=False):
        x=group.c06.dropna().astype(float)
        c06groups.append({'unit_text':str(unit),'rows':len(group),'numeric_n':len(x),'mean':x.mean(),'p50':x.median(),'p99':x.quantile(.99),'min':x.min(),'max':x.max()})
    audit=pd.concat([audit,ia],ignore_index=True)
    change_summary=audit.groupby(['table','stage','reason']).agg(changed_cells=('row_id','size'),changed_rows=('row_id','nunique')).reset_index()
    counts=pd.DataFrame([{'table':k,'rows':len(d),'columns':len(d.columns)-2,
        'normalization_changed_rows':audit.loc[(audit.table==k)&(audit.stage=='normalize'),'row_id'].nunique(),
        'flagged_rows':flags.loc[flags.table==k,'row_id'].nunique()} for k,d in clean.items()])
    summary={'inventory':counts,'column_profile':columns,'numeric_summary':stats,'categories':categories,
        'time_coverage':times,'method_comparison':comparison,'distribution_comparison':distribution,
        'change_summary':change_summary,'join_summary':join_summary,'label_summary':label_summary,
        'relational_checks':relational,'gateway_c06_by_unit':pd.DataFrame(c06groups),
        'layout_summary':layout.groupby(['table','reason']).size().reset_index(name='rows'),
        'time_interval_counts':intervals.groupby(['table','seconds']).size().reset_index(name='count')}
    for name,df in summary.items():save_csv(df,root/'summary'/f'{name}.csv')
    save_csv(manifest,root/'input_manifest.csv')
    save_csv(layout,root/'audit'/'layout_records.csv')
    save_csv(audit,root/'audit'/'cell_changes.csv.gz')
    save_csv(flags,root/'audit'/'quality_flags.csv.gz')
    save_csv(excluded,root/'audit'/'method_excluded_rows.csv.gz')
    save_csv(time_events,root/'audit'/'time_events.csv.gz')
    save_csv(thresholds,root/'audit'/'outlier_thresholds.csv.gz')
    for name,d in clean.items():save_csv(d,root/'cleaned'/f'{name}.csv.gz')
    save_csv(variants[('motion','offline_short_gap')],root/'experiments'/'motion_interpolated.csv.gz')
    save_csv(joined,root/'experiments'/'context_join.csv.gz')
    candidate=joined[[c+'_iqr_candidate' for c in NUM['gateway']]].any(axis=1)
    save_csv(joined.loc[candidate],root/'experiments'/'anomaly_context_candidates.csv.gz')
    save_csv(admission_cases,root/'audit'/'before_admission_rows.csv.gz')
    save_csv(labels,root/'experiments'/'label_review.csv.gz')
    (root/'run_config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    (root/'environment.json').write_text(json.dumps({'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__},indent=2))
    assert len(joined)<=len(clean['gateway']), '접합으로 행이 증식함'
    for name in ['gateway','motion']:
        assert len(variants[(name,'preserve_flags')])==len(raw[name])
    return {'raw':raw,'clean':clean,'audit':audit,'flags':flags,'outliers':outliers,
            'variants':variants,'summary':summary,'joined':joined,'labels':labels,'config':cfg,'output_dir':root}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data-dir',required=True);p.add_argument('--output-dir',default='results_private');p.add_argument('--config')
    a=p.parse_args();cfg=json.loads(Path(a.config).read_text()) if a.config else None
    result=run(a.data_dir,a.output_dir,cfg)
    print(result['summary']['inventory'].to_string(index=False))
    print(result['summary']['method_comparison'].to_string(index=False))
