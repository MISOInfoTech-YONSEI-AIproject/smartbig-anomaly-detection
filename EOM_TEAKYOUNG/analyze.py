# %% 원본과 분석 결과 위치
from pathlib import Path
import os,json,csv,hashlib,re,html,base64,sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from IPython.display import display,Image
SOURCE_DIR=Path(os.environ.get('SENSOR_RAW_DIR','data/raw'))
if 'google.colab' in sys.modules:SOURCE_DIR=Path('/content')
OUT_DIR=Path(os.environ.get('SENSOR_OUTPUT_DIR',str(Path.cwd()/'results_private')))
for f in ['cleaned','audit','summary','figures','docs','database']: (OUT_DIR/f).mkdir(parents=True,exist_ok=True)
font=Path('C:/Windows/Fonts/malgun.ttf')
if font.is_file():
 font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']='Malgun Gothic'
plt.rcParams['axes.unicode_minus']=False
plt.rcParams['figure.dpi']=130
FILES={'gateway':'raw_gateway_log_20260601_20260613.csv','motion':'raw_motion_20260613.csv','equipment':'raw_equipment_log_2026q2.csv','master':'raw_patient_device_list_20260613.xlsx','risk':'raw_legacy_risk_assessment.xlsx'}
assert all((SOURCE_DIR/f).is_file() for f in FILES.values()),'원본 5개를 SOURCE_DIR에 준비하세요.'
manifest=[{'file':f,'bytes':(SOURCE_DIR/f).stat().st_size,'sha256':hashlib.sha256((SOURCE_DIR/f).read_bytes()).hexdigest()} for f in FILES.values()]
sha_by_file={x['file']:x['sha256'] for x in manifest}
(OUT_DIR/'audit/source_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
TOKENS={''}
UNCONFIRMED_MARKERS={'null','none','nan','n/a','#n/a','..','-','미상'}
ASSUMPTION_VERSION='clarity-v1'
def normalized(s):
 s=s.astype('string').str.normalize('NFKC').str.strip()
 return s.mask(s.str.lower().isin(TOKENS))
def patient_id_candidate(s):
 s=normalized(s).str.upper();digits=s.str.extract(r'^P\s*0*(\d+)$',expand=False)
 return ('P'+digits.str.zfill(5)).where(digits.notna(),s)
def timestamp(s):
 s=normalized(s).str.replace(r'\s+KST$','',regex=True)
 result=pd.Series(pd.NaT,index=s.index,dtype='datetime64[ns]')
 for fmt in ['%Y%m%d%H%M','%Y-%m-%d %H:%M:%S','%Y/%m/%d %H:%M:%S','%Y.%m.%d %H:%M','%m/%d/%Y %H:%M','%Y-%m-%d','%Y/%m/%d','%Y.%m.%d','%Y%m%d','%m/%d/%y']:
  use=result.isna()&s.notna();result.loc[use]=pd.to_datetime(s.loc[use],format=fmt,errors='coerce')
 return result  # 시간대 없는 벽시계 후보. 무표기 시각을 KST로 자동 간주하지 않습니다.
# 해석 열을 추가하되 원문 raw_cXX는 덮어쓰지 않습니다.
TABLES={};DICTIONARY=[];NONDATA=[];PROFILES=[];SUMMARY=[]
NUMERIC={'gateway':{'c05':'c05_numeric','c06':'c06_numeric','c08':'c08_numeric'},'motion':{'c04':'motion_index','c07':'immobility_duration'},'risk_assessments':{'c04':'risk_score'},'integrated_assessments':{'c03':'integrated_score','c04':'priority'}}
PATIENT={'gateway':'c02','motion':'c02','equipment_events':'c08','patients':'c02','devices':'c03','nursing_events':'c02','risk_assessments':'c01','judgment_history':'c01','integrated_assessments':'c01'}
TIME={'gateway':'c04','motion':'c03','equipment_events':'c01','patients':'c07','devices':'c06','nursing_events':'c03','risk_assessments':'c02','judgment_history':'c02','integrated_assessments':'c02'}
# %% 파일 구조 복원과 원본 항목 보존
specs=[]
gateway_headers=[f'c{i:02}: 원본 header 없음' for i in range(1,12)]
rows=[];lines=[]
with (SOURCE_DIR/FILES['gateway']).open(encoding='utf-8-sig',newline='') as f:
 reader=csv.reader(f,delimiter=';')
 for row in reader:
  line=reader.line_num
  if len(row)==11 and row[0].strip().isdigit():rows.append(row);lines.append(line)
  else:NONDATA.append({'file':FILES['gateway'],'sheet':'','source_row':line,'reason':'incomplete_data' if len(row)>1 else 'blank_or_note','raw':json.dumps(row,ensure_ascii=False)})
specs.append(('gateway',FILES['gateway'],'',gateway_headers,pd.DataFrame(rows),lines,'세미콜론; header 없음; 위치 기반 잠정 명세'))
for name,key,sep in [('motion','motion','\t'),('equipment_events','equipment',',')]:
 d=pd.read_csv(SOURCE_DIR/FILES[key],sep=sep,dtype=str,keep_default_na=False)
 ids=pd.Series(np.arange(2,len(d)+2),index=d.index)
 valid=d.iloc[:,0].str.fullmatch(r'\d+',na=False) if name=='motion' else pd.Series(True,index=d.index)
 for i in d.index[~valid]:NONDATA.append({'file':FILES[key],'sheet':'','source_row':int(ids[i]),'reason':'footer','raw':json.dumps(d.loc[i].tolist(),ensure_ascii=False)})
 specs.append((name,FILES[key],'',list(d.columns),d.loc[valid].reset_index(drop=True),ids[valid].tolist(),'탭' if sep=='\t' else '쉼표'))
for key,header,sheets in [('master',3,{'환자목록':'patients','장비목록':'devices','간호기록':'nursing_events'}),('risk',1,{'위험평가':'risk_assessments','판정이력':'judgment_history','통합평가':'integrated_assessments'})]:
 for sheet,name in sheets.items():
  d=pd.read_excel(SOURCE_DIR/FILES[key],sheet_name=sheet,header=header,dtype=str,keep_default_na=False)
  ids=pd.Series(np.arange(header+2,header+2+len(d)),index=d.index)
  valid=d.iloc[:,0].str.fullmatch(r'\d+',na=False) if key=='master' else pd.Series(True,index=d.index)
  for i in d.index[~valid]:NONDATA.append({'file':FILES[key],'sheet':sheet,'source_row':int(ids[i]),'reason':'blank_or_footer','raw':json.dumps(d.loc[i].tolist(),ensure_ascii=False)})
  # 제목과 안내문도 감사 기록에 보관합니다.
  top=pd.read_excel(SOURCE_DIR/FILES[key],sheet_name=sheet,header=None,nrows=header,dtype=str,keep_default_na=False)
  for i in top.index:NONDATA.append({'file':FILES[key],'sheet':sheet,'source_row':int(i+1),'reason':'title_or_notice','raw':json.dumps(top.loc[i].tolist(),ensure_ascii=False)})
  specs.append((name,FILES[key],sheet,list(d.columns),d.loc[valid].reset_index(drop=True),ids[valid].tolist(),f'Excel {header+1}행 header'))
for name,file,sheet,headers,raw,source_rows,layout in specs:
 raw=raw.fillna('').astype(str);raw.columns=[f'raw_c{i:02}' for i in range(1,len(headers)+1)]
 d=raw.copy();d.insert(0,'source_row',source_rows);d.insert(0,'source_sheet',sheet);d.insert(0,'source_file',file)
 d['source_sha256']=sha_by_file[file]
 d['row_key']=[hashlib.sha256(f'{sha_by_file[file]}|{sheet}|{row}'.encode()).hexdigest() for row in source_rows]
 d['patient_id_candidate']=patient_id_candidate(raw['raw_'+PATIENT[name]])
 d['time_local_candidate']=timestamp(raw['raw_'+TIME[name]])
 d['assumptions_version']=ASSUMPTION_VERSION
 d['record_confirmation_status']='pending_enterprise_definition'
 role={'gateway':'c04 역할 미확인','motion':'측정일시','equipment_events':'일자','patients':'입원일','devices':'설치일','nursing_events':'일시','risk_assessments':'평가일시','judgment_history':'시작','integrated_assessments':'평가일시'}[name]
 d['source_time_role']=role
 time_text=raw['raw_'+TIME[name]].astype('string').str.strip()
 d['time_zone_evidence']=np.where(time_text.str.contains(r'\sKST$',regex=True,na=False),'KST_explicit_in_source','not_stated')
 slash=time_text.str.extract(r'^(\d{1,2})/(\d{1,2})/(\d{2,4})(?:\s|$)')
 ambiguous=(pd.to_numeric(slash[0],errors='coerce').le(12)&pd.to_numeric(slash[1],errors='coerce').le(12)).fillna(False).astype(bool)
 d['time_date_order_status']=np.where(ambiguous,'ambiguous_candidate_MDY','syntax_unambiguous_or_unparsed')
 d['time_two_digit_year_assumption']=slash[2].str.len().eq(2).fillna(False)
 d['time_parse_status']=np.where(d.time_local_candidate.isna(),'unparsed_or_blank',np.where(ambiguous,'parsed_under_MDY_assumption','syntax_parsed_not_semantically_confirmed'))
 explicit=d.time_zone_evidence.eq('KST_explicit_in_source') & ~ambiguous & ~d.time_two_digit_year_assumption
 d['utc_from_explicit_time_token']=d.time_local_candidate.where(explicit).dt.tz_localize('Asia/Seoul').dt.tz_convert('UTC')
 d['time_role_confirmation_status']='source_header_or_position_only_not_enterprise_verified'
 d['patient_id_rule_status']='format_normalization_candidate_not_verified'
 d['patient_id_candidate_format_mismatch']=~d.patient_id_candidate.str.fullmatch(r'P\d{5}',na=False)
 d['time_syntax_parse_failed']=normalized(raw['raw_'+TIME[name]]).notna()&d.time_local_candidate.isna()
 if name=='gateway':d['device_id_candidate']=normalized(raw.raw_c03).str.upper();d['c09_quality_token_candidate']=normalized(raw.raw_c09).str.lower();d['c07_unit_token_unmapped']=normalized(raw.raw_c07).str.lower()
 if name=='devices':d['device_id_candidate']=normalized(raw.raw_c02).str.upper()
 if name=='equipment_events':d['device_id_candidate']=normalized(raw.raw_c02).str.upper();d['equipment_status']=normalized(raw.raw_c04)
 for pos,label in NUMERIC.get(name,{}).items():
  token=normalized(raw['raw_'+pos]);d[label]=pd.to_numeric(token.str.replace(',','',regex=False),errors='coerce')
  d[label+'_blank_source']=token.isna();d[label+'_numeric_unavailable']=d[label].isna();d[label+'_token_marker_unconfirmed']=token.str.lower().isin(UNCONFIRMED_MARKERS);d[label+'_parse_status']=np.select([token.isna(),token.str.lower().isin(UNCONFIRMED_MARKERS),d[label].notna()],['blank','marker_meaning_unconfirmed','numeric_syntax_parsed'],default='non_numeric_text');d[label+'_numeric_conversion_failed']=token.notna()&d[label].isna();d[label+'_negative']=d[label].lt(0)
 if name=='motion':
  d['posture_token']=normalized(raw.raw_c05);d['state_mapping_status']='candidate_mapping_not_enterprise_verified'
  for pos,label,extra in [('c06','occupied_candidate',{'재실':True,'부재':False}),('c08','departure_candidate',{})]:
   m={'y':True,'n':False,'true':True,'false':False,'1':True,'0':False,'o':True,'x':False,**extra}
   token=normalized(raw['raw_'+pos]).str.lower();d[label]=token.map(m).astype('boolean');d[label+'_unknown']=token.notna()&d[label].isna()
 if name=='judgment_history':
  token=normalized(raw.raw_c05).str.lower();d['judgment_candidate']=token.map({'y':True,'n':False,'1':True,'0':False,'양성':True,'음성':False}).astype('boolean')
  d['ended_at_local_candidate']=timestamp(raw.raw_c03);d['judgment_mapping_status']='candidate_mapping_not_enterprise_verified';d['judgment_source']=normalized(raw.raw_c06);d['review_status']=normalized(raw.raw_c07)
 # 완전 중복과 키 충돌을 삭제하지 않고 행·그룹 수를 구분합니다.
 d['raw_exact_duplicate']=raw.duplicated(keep=False)
 d['same_key_duplicate']=False;d['candidate_value_disagreement']=False;duplicate_groups=0;conflict_groups=0
 if name in ['gateway','motion']:
  keys=['patient_id_candidate','time_local_candidate']+(['device_id_candidate'] if name=='gateway' else [])
  valid=d[keys].notna().all(axis=1);g=d.loc[valid].groupby(keys,dropna=False)
  sizes=g.size();duplicate_groups=int(sizes.gt(1).sum())
  d.loc[valid,'same_key_duplicate']=d.loc[valid].duplicated(keys,keep=False)
  fields=list(NUMERIC[name].values())+(['occupied_candidate','departure_candidate','posture_token'] if name=='motion' else [])
  conflict_keys=g[fields].nunique(dropna=True).gt(1).any(axis=1)
  conflict_groups=int(conflict_keys.sum())
  if conflict_groups:
   mapping=conflict_keys.rename('conflict').reset_index();merged=d[keys].merge(mapping,on=keys,how='left',validate='many_to_one')
   d['candidate_value_disagreement']=merged.conflict.fillna(False).astype(bool).to_numpy()
 summary={'table':name,'file':file,'sheet':sheet,'rows':len(d),'raw_columns':len(headers),'format':layout,'raw_exact_duplicate_rows':int(d.raw_exact_duplicate.sum()),'duplicate_key_groups':duplicate_groups,'candidate_difference_groups':conflict_groups,'candidate_difference_rows':int(d.candidate_value_disagreement.sum()),'raw_blank_free_rows':int(pd.DataFrame({c:normalized(raw[c]) for c in raw}).notna().all(axis=1).sum()),'candidate_key_parseable_rows':int((~d.patient_id_candidate_format_mismatch&d.time_local_candidate.notna()).sum())}
 SUMMARY.append(summary);TABLES[name]=d
 for i,header in enumerate(headers,1):
  pos=f'c{i:02}';sqltype='LONGTEXT';meaning=str(header);unit='미확인 또는 해당 없음';status='원본 header 확인'
  if name=='gateway':status='header 없음: 위치로 부여한 잠정 항목';unit='기업 명세 확인 필요'
  if pos in NUMERIC.get(name,{}):unit='측정 단위 미확인' if name in ['gateway','motion'] else '점수/순위: 정의 확인 필요'
  if pos==TIME[name]:unit='원문 KST 표기 관측; 정규화는 Asia/Seoul 가정'
  if name=='gateway' and pos in ['c05','c08']:meaning+='; 사용자: 심박·호흡 관련 데이터임을 확인, 개별 열 매핑은 미확정'
  s=raw[f'raw_{pos}'];cleaned=normalized(s)
  item={'table':name,'file':file,'sheet':sheet,'position':pos,'raw_header':str(header),'stored_raw_column':f'raw_{pos}','meaning':meaning,'raw_type':'문자열 원문','derived_column':NUMERIC.get(name,{}).get(pos,'patient_id_candidate' if pos==PATIENT[name] else 'time_local_candidate' if pos==TIME[name] else ''),'unit':unit,'confirmation':status,'rows':len(s),'blank_or_token_missing':int(cleaned.isna().sum()),'zero_literal_count':int(cleaned.isin(['0','0.0','0.0000']).sum())}
  item['observed_header']=str(header) if name!='gateway' else ''
  item['observed_fact']='원본에 header 존재' if name!='gateway' else f'{len(headers)}개 위치 필드; header 없음'
  item['candidate_meaning']={('gateway','c05'):'심박수 가능성; 사용자 설명은 데이터 전체 주제만 확인',('gateway','c06'):'측정량 미확정',('gateway','c07'):'단위처럼 보이는 표기; 대응 수치 미확정',('gateway','c08'):'호흡수 가능성; 개별 열 매핑 미확정'}.get((name,pos),'원본 항목명 또는 위치에 근거한 해석')
  item['official_meaning_status']='pending_enterprise_confirmation'
  item['official_unit_status']='pending_or_not_applicable'
  item['assumptions_applied']='기계적 문자열 정규화; 숫자 해석은 구문 수준' if pos in NUMERIC.get(name,{}) else '원문 유지; 코드/시각 해석은 후보'
  item['confirmation_evidence']='공식 데이터 사전·기업 답변 미제공'
  item['blank_count']=int(s.astype('string').str.strip().eq('').sum())
  item['unconfirmed_marker_count']=int(normalized(s).str.lower().isin(UNCONFIRMED_MARKERS).sum())
  if name=='gateway':item['raw_header']='';item['meaning']=item['candidate_meaning']
  item['confirmation']='원본 구조 확인 / 물리량·코드 의미 미확정'
  item['blank_or_token_missing']=item['blank_count']
  if name=='judgment_history' and pos=='c03':item['derived_column']='ended_at_local_candidate; audit/time_interpretation_by_field';item['unit']='종료 시각 후보; 시간대 미확정; 시각별 원장 참조'
  if name=='gateway' and pos=='c11':item['derived_column']='audit/time_interpretation_by_field: secondary_audit_only'
  DICTIONARY.append(item)
 d.to_parquet(OUT_DIR/'cleaned'/f'{name}.parquet',index=False)
 d.to_csv(OUT_DIR/'cleaned'/f'{name}.csv.gz',index=False,encoding='utf-8-sig',compression={'method':'gzip','compresslevel':1})
 for col in NUMERIC.get(name,{}).values():
  x=d[col];q1,q3=x.quantile([.25,.75]);iqr=q3-q1;lower=q1-1.5*iqr;upper=q3+1.5*iqr
  candidate=x.notna()&((x<lower)|(x>upper)) if iqr>0 else pd.Series(False,index=x.index)
  PROFILES.append({'table':name,'column':col,'rows':len(d),'numeric_unavailable':int(x.isna().sum()),'zero':int(x.eq(0).sum()),'negative':int(x.lt(0).sum()),'mean':x.mean(),'median':x.median(),'min':x.min(),'max':x.max(),'iqr_lower_eda_only':lower,'iqr_upper_eda_only':upper,'statistical_candidate_rows':int(candidate.sum())})
pd.DataFrame(SUMMARY).to_csv(OUT_DIR/'summary/table_inventory.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(DICTIONARY).to_csv(OUT_DIR/'docs/01_data_dictionary.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(PROFILES).to_csv(OUT_DIR/'summary/numeric_profile.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(NONDATA).to_csv(OUT_DIR/'audit/nondata_or_incomplete_rows.csv',index=False,encoding='utf-8-sig')
print('열 구조를 갖춰 읽은 데이터 행을 보존하고, 제목·안내문·불완전 행은 별도 기록했습니다. 원본 열:',len(DICTIONARY),'개')
display(pd.DataFrame(SUMMARY)[['table','rows','raw_columns','duplicate_key_groups','candidate_difference_groups']])
# %% 그래프와 쉬운 해설
G=TABLES['gateway'];M=TABLES['motion'];profiles=pd.DataFrame(PROFILES)
CHARTS=[]
def savefig(name,title,observed,meaning,decision):
 path=OUT_DIR/'figures'/f'{name}.png'
 plt.gcf().tight_layout(rect=(0,.10,1,1) if name=='02_sensor_missingness' else (0,0,1,1))
 plt.savefig(path,dpi=140,bbox_inches='tight');plt.close()
 CHARTS.append({'file':name+'.png','title':title,'observed':observed,'meaning':meaning,'decision':decision})
inv=pd.DataFrame(SUMMARY)
fig,axs=plt.subplots(1,2,figsize=(12,4))
for ax,names in [(axs[0],['gateway','motion']),(axs[1],[x for x in inv.table if x not in ['gateway','motion']])]:
 p=inv.set_index('table').loc[names];ax.barh(p.index,p.rows,color='#3974a8');ax.set_xlabel('데이터 행 수')
 for i,n in enumerate(p.rows):ax.text(n,i,f' {n:,}',va='center',fontsize=8)
 ax.set_xlim(0,p.rows.max()*1.25)
axs[0].set_title('sensor 관측');axs[1].set_title('목록·사건·기존 평가')
savefig('01_table_sizes','파일 안에는 얼마나 많은 기록이 있나요?',f'gateway {len(G):,}행, motion {len(M):,}행 등 9개 표를 확인했습니다.','한 행은 환자 한 명이 아니라 한 번의 기록입니다. sensor 관측과 환자 목록의 행 수가 다른 것은 자연스럽습니다.','같은 행 수로 억지로 맞추지 않고 표의 역할과 연결 키를 따로 정의합니다.')
p=profiles.loc[profiles.table.isin(['gateway','motion'])].copy();p['rate']=p.numeric_unavailable/p.rows*100
sensor_labels={'c05_numeric':'gateway c05','c06_numeric':'gateway c06','c08_numeric':'gateway c08','motion_index':'움직임지수','immobility_duration':'부동시간'}
plt.figure(figsize=(11,5));plt.bar([sensor_labels.get(c,c) for c in p.column],p.rate,color='#e4a03c')
plt.title('항목별로 값이 없거나 수치로 변환되지 않은 비율')
plt.ylabel('값이 없거나 수치로\n변환되지 않은 비율 (%)');plt.ylim(0,max(12,p.rate.max()*1.2))
for i,v in enumerate(p.rate):plt.text(i,v,f'{v:.2f}%',ha='center',va='bottom')
plt.figtext(.5,.015,'빈칸과 NULL·미상 등 숫자로 바꿀 수 없는 표기를 포함합니다. gateway 항목의 뜻과 부동시간 단위는 확인이 필요합니다.',ha='center',fontsize=9)
plt.subplots_adjust(bottom=.18)
savefig('02_sensor_missingness','값이 없거나 수치로 변환되지 않은 기록은 얼마나 되나요?','; '.join(f'{sensor_labels.get(r.column,r.column)} {r.rate:.2f}%' for r in p.itertuples()),'빈칸과 숫자로 바꿀 수 없는 표기를 합한 비율입니다. NULL·미상 등의 원래 의미는 확인이 필요하며 이 비율 전체를 sensor 오류로 판단하지 않습니다.','값이 없는 구간과 sensor의 수집 상태를 함께 확인합니다. 원본 보존 표에는 값을 임의로 채우지 않습니다.')
fig,ax=plt.subplots(figsize=(9,4));x=np.arange(2);width=.25
for j,(col,label) in enumerate([('rows','원본 보존'),('raw_blank_free_rows','원문에 빈칸이 없는 행'),('candidate_key_parseable_rows','환자·시각 해석 가능')]):
 vals=inv.set_index('table').loc[['gateway','motion'],col];ax.bar(x+(j-1)*width,vals,width,label=label)
 for pos,n in zip(x+(j-1)*width,vals):ax.text(pos,n,f'{n:,}',rotation=90,va='bottom',ha='center',fontsize=8)
ax.set_xticks(x,['gateway','motion']);ax.set_ylim(0,max(len(G),len(M))*1.3);ax.legend(fontsize=8);ax.set_ylabel('남는 데이터 행 수')
a=inv.set_index('table')
savefig('03_complete_case_loss','빈칸이 있는 행을 모두 지우면 어떻게 되나요?',f"전체 원본 항목에 빈칸이 없는 행은 gateway {int(a.loc['gateway','raw_blank_free_rows']):,}행, motion {int(a.loc['motion','raw_blank_free_rows']):,}행입니다.",'메모 같은 선택 항목이 비어 있다는 이유로 유효한 sensor 기록까지 없어질 수 있습니다.','공통 결측 토큰을 임의 확정하거나 표 전체 dropna()를 적용하지 않습니다. 실제 분석에 필요한 항목을 정한 뒤 사용 가능 여부를 별도 표시합니다.')
fig,axs=plt.subplots(1,2,figsize=(11,4))
for ax,col,title in [(axs[0],'duplicate_key_groups','같은 환자·시각 등의 키가 반복된 그룹 수'),(axs[1],'candidate_difference_groups','후보 해석값이 서로 다른 그룹 수')]:
 vals=inv.set_index('table').loc[['gateway','motion'],col];ax.bar(['gateway','motion'],vals,color=['#3974a8','#e4a03c']);ax.set_title(title,fontsize=10);ax.set_ylabel('그룹 수')
 for i,n in enumerate(vals):ax.text(i,n,str(n),ha='center',va='bottom')
savefig('04_duplicate_conflicts','가정된 키가 같은 기록은 측정값도 같나요?',f"gateway 키 중복 {int(a.loc['gateway','duplicate_key_groups'])}그룹 / 후보값 차이 {int(a.loc['gateway','candidate_difference_groups'])}그룹. motion 키 중복 {int(a.loc['motion','duplicate_key_groups'])}그룹 / 후보값 차이 {int(a.loc['motion','candidate_difference_groups'])}그룹.",'중복 그룹 수와 중복에 속하는 행 수는 다릅니다. 같은 시각에 다른 값이 있으면 마지막 행이 정답이라고 단정할 수 없습니다.','원본 행을 모두 유지하고 충돌 표시를 추가합니다. 기업의 재전송·수정 기록 규칙을 확인한 뒤 병합 기준을 결정합니다.')
SAMPLING=[];COVERAGE=[]
for name,d in [('gateway',G),('motion',M)]:
 unique=d[['patient_id_candidate','time_local_candidate']].dropna().drop_duplicates().sort_values(['patient_id_candidate','time_local_candidate'])
 delta=unique.groupby('patient_id_candidate').time_local_candidate.diff().dt.total_seconds().dropna()
 for patient,part in unique.groupby('patient_id_candidate'):
  span=(part.time_local_candidate.max()-part.time_local_candidate.min()).total_seconds()/60
  COVERAGE.append({'table':name,'patient_id_candidate':patient,'unique_minutes':len(part),'observed_span_minutes':span,'within_observed_span_coverage':len(part)/(int(span)+1)})
 for sec,n in delta.value_counts().sort_index().items():SAMPLING.append({'table':name,'interval_seconds':float(sec),'count':int(n)})
sampling=pd.DataFrame(SAMPLING);coverage=pd.DataFrame(COVERAGE)
sampling.to_csv(OUT_DIR/'summary/sampling_intervals.csv',index=False,encoding='utf-8-sig');coverage.to_csv(OUT_DIR/'summary/observed_spans.csv',index=False,encoding='utf-8-sig')
fig,axs=plt.subplots(1,2,figsize=(11,4))
for ax,name in zip(axs,['gateway','motion']):
 p=sampling.loc[sampling.table.eq(name)];ax.bar(p.interval_seconds.astype(int).astype(str),p['count'],color='#3974a8');ax.set(xlabel='연속한 고유 관측 사이 간격 (초)',ylabel='간격 개수',title=name)
 for i,n in enumerate(p['count']):ax.text(i,n,f'{n:,}',ha='center',va='bottom',fontsize=8)
savefig('05_collection_intervals','sensor는 몇 초마다 기록되나요?','고유한 환자·시각으로 간격을 계산하면 대부분 60초입니다. 같은 시각 중복은 간격 계산에서만 한 번으로 셌습니다.','관측된 간격이 60초라는 사실은 공식 장비 설정이 60초라는 확인과는 다릅니다. 중간에 건너뛴 간격도 별도로 기록합니다.','시각 해석은 날짜 순서 가정이 포함된 벽시계 후보입니다. 간격 분석은 탐색용이며 공식 주기·시각 역할·타임존 확인이 필요합니다.')
gkeys=G[['patient_id_candidate','time_local_candidate']].dropna().drop_duplicates();mkeys=M[['patient_id_candidate','time_local_candidate']].dropna().drop_duplicates()
allkeys=mkeys.merge(gkeys.assign(gateway_present=1),on=['patient_id_candidate','time_local_candidate'],how='left',validate='one_to_one')
coverage_by_patient=allkeys.groupby('patient_id_candidate').gateway_present.count()/allkeys.groupby('patient_id_candidate').size()
plt.figure(figsize=(9,4));plt.hist(coverage_by_patient*100,bins=np.linspace(0,100,21),color='#3974a8');plt.xlabel('motion 관측 시각 중 gateway도 있는 비율 (%)');plt.ylabel('환자 수')
low_count=int(coverage_by_patient.lt(.5).sum());matched=int(allkeys.gateway_present.notna().sum())
savefig('06_sensor_alignment','두 sensor가 같은 시간에 기록했나요?',f'고유 환자·시각 연결 {matched:,}개. motion 시각 대비 gateway 연결률이 50% 미만인 환자 {low_count}명.','연결은 정규화 후보 환자번호와 시간대 미확정 벽시계 후보가 같은지를 본 것입니다. 공식적으로 같은 순간이라고 확인한 결과가 아닙니다. motion 파일에는 장비번호가 없어 같은 물리 장비의 관측이라고 확정할 수 없습니다.','연결 결과는 잠정 비교용입니다. 측정시각·수신시각 정의와 장비 배정 이력을 확인하기 전 모델 입력으로 확정하지 않습니다.')
fig,axs=plt.subplots(2,3,figsize=(12,7));sensor_profile=profiles.loc[profiles.table.isin(['gateway','motion'])]
for ax,row in zip(axs.flat,sensor_profile.itertuples()):
 x=TABLES[row.table][row.column].dropna();ax.hist(x,bins=60,color='#3974a8');ax.set(title=row.column,xlabel='문자열에서 읽은 수치 (물리량·단위 미확정)',ylabel='기록 수');ax.axvline(0,color='#d75b43',linestyle='--',linewidth=1)
axs.flat[-1].axis('off')
savefig('07_sensor_distributions','sensor 수치는 어떤 범위에 몰려 있나요?','다섯 수치 열의 분포를 원본 범위 그대로 그렸습니다. 0과 큰 값, 음수를 삭제하지 않았습니다.','큰 값은 실제 변화일 수도 있고 장비·단위·전송 문제일 수도 있습니다. c06에는 여러 단위 표기가 섞여 있어 분포의 임상적 해석을 보류합니다.','sensor 측정 범위와 오류 코드를 확인한 뒤 오류 판정 기준을 세웁니다. 그림만으로 심박·호흡의 정상 범위를 정하지 않습니다.')
quality=G.assign(any_missing=G[['c05_numeric','c06_numeric','c08_numeric']].isna().any(axis=1)).groupby(G.c09_quality_token_candidate.fillna('미표기')).agg(rows=('row_key','size'),numeric_unavailable_rate=('any_missing','mean')).reset_index()
quality.to_csv(OUT_DIR/'summary/c09_quality_token_candidate_missingness.csv',index=False,encoding='utf-8-sig')
plt.figure(figsize=(9,4));plt.bar(quality.c09_quality_token_candidate,quality.numeric_unavailable_rate*100,color='#e4a03c');plt.ylabel('세 수치 중 하나 이상 숫자 해석 불가인 비율 (%)');plt.xlabel('c09 원문 표기 후보')
savefig('08_quality_and_missingness','c09 표기 후보와 숫자 해석 불가는 관련이 있나요?','c09 표기 후보별로 숫자 해석이 하나 이상 불가능한 비율을 계산했습니다. 빈칸·미확인 표기·기타 변환 실패를 포함합니다.','품질 이름이 좋다는 뜻이어도 실제 수치가 비어 있을 수 있습니다. 이 그래프는 관련성을 보여줄 뿐 원인이나 품질 코드의 공식 의미를 증명하지 않습니다.','품질 표기와 값의 유무를 함께 표시합니다. 품질 코드만 보고 일괄 삭제하지 않습니다.')
fig,axs=plt.subplots(1,2,figsize=(11,4))
axs[0].bar(sensor_profile.column,sensor_profile.zero,color='#3974a8');axs[0].set_title('실제 숫자 0인 기록');axs[0].tick_params(axis='x',rotation=30)
axs[1].bar(sensor_profile.column,sensor_profile.statistical_candidate_rows,color='#e4a03c');axs[1].set_title('IQR 범위 밖의 통계적 후보');axs[1].tick_params(axis='x',rotation=30)
savefig('09_zero_and_statistical_candidates','0과 통계적으로 튀는 값을 어떻게 구분하나요?','0의 개수와 IQR 경계 밖 후보 개수를 따로 셌습니다. IQR 경계는 이번 EDA 전체 관측에서 계산한 탐색용 값입니다.','0은 결측 표기가 아니며, IQR 밖이라는 이유만으로 sensor 오류나 환자 위험이라고 할 수 없습니다.','기본 결과는 0과 후보 값을 그대로 유지합니다. 향후 모델 실험의 경계·대체값은 데이터 분할 후 학습 집합에서 다시 계산합니다.')
# 같은 환자·시각에 충돌하는 값은 시계열 그림에서 점으로 따로 보여주고 선을 이어 의미를 만들지 않습니다.
patient_counts=G.groupby('patient_id_candidate').c05_numeric.count();example=patient_counts.idxmax();low_patient=coverage_by_patient.idxmin()
fig,axs=plt.subplots(2,2,figsize=(13,7),sharex='col')
for j,(patient,label) in enumerate([(example,'관측이 비교적 충분한 예'),(low_patient,'gateway 누락이 큰 예')]):
 for i,(name,col) in enumerate([('gateway','c05_numeric'),('motion','motion_index')]):
  d=TABLES[name];p=d.loc[d.patient_id_candidate.eq(patient)].sort_values('time_local_candidate')
  axs[i,j].scatter(p.time_local_candidate,p[col],s=6,alpha=.6)
  axs[i,j].set_title(label+' / '+col,fontsize=10);axs[i,j].set_ylabel('수치 (단위 확인 필요)');axs[i,j].grid(alpha=.2)
fig.autofmt_xdate()
savefig('10_patient_timelines','분포가 비슷해도 시간 흐름은 다를 수 있나요?','수집이 충분한 사례와 gateway 연결이 부족한 사례를 골라 두 sensor의 시간 흐름을 점으로 표시했습니다.','그래프의 빈 구간은 정상값이 계속됐다는 뜻이 아닙니다. 환자당 대부분 약 3시간으로 일주기·주간 변화는 검증할 수 없습니다.','시계열 공백과 갑작스러운 변화 구간을 분리해 검토합니다. 장기 공백을 직선으로 보간하거나 환자 사이를 연결하지 않습니다.')
(OUT_DIR/'summary/chart_explanations.json').write_text(json.dumps(CHARTS,ensure_ascii=False,indent=2),encoding='utf-8')
for chart in CHARTS:
 print(chart['title']);print('관측:',chart['observed']);print('해석:',chart['meaning']);print('처리:',chart['decision'])
 display(Image(filename=str(OUT_DIR/'figures'/chart['file'])))
# %% 데이터 명세서·탐색 보고서·전처리 계획과 검증
inventory=pd.DataFrame(SUMMARY);dictionary=pd.DataFrame(DICTIONARY)
checks=[]
def check(name,ok,detail=''):
 assert bool(ok),name
 checks.append({'check':name,'passed':True,'detail':detail})
expected={'gateway':181631,'motion':182000,'equipment_events':2559,'patients':1000,'devices':1000,'nursing_events':359,'risk_assessments':5000,'judgment_history':5000,'integrated_assessments':1000}
check('nine_tables',len(TABLES)==9)
check('sixty_nine_source_fields',len(DICTIONARY)==69)
for name,d in TABLES.items():
 check(name+'_all_data_rows_preserved',len(d)==expected[name])
 check(name+'_unique_source_row_keys',d.row_key.is_unique)
 restored=pd.read_parquet(OUT_DIR/'cleaned'/f'{name}.parquet')
 rawcols=[c for c in d if c.startswith('raw_c')]
 check(name+'_raw_strings_roundtrip',d[rawcols].equals(restored[rawcols]))
 for pos,label in NUMERIC.get(name,{}).items():
  original_numeric=pd.to_numeric(normalized(d['raw_'+pos]).str.replace(',','',regex=False),errors='coerce')
  check(name+'_'+label+'_values_and_zero_preserved',np.allclose(original_numeric.to_numpy(dtype=float,na_value=np.nan),d[label].to_numpy(dtype=float,na_value=np.nan),equal_nan=True))
check('source_hashes_unchanged',all(hashlib.sha256((SOURCE_DIR/x['file']).read_bytes()).hexdigest()==x['sha256'] for x in manifest))
pd.DataFrame(checks).to_csv(OUT_DIR/'summary/analysis_validation.csv',index=False,encoding='utf-8-sig')
# label은 존재 여부·시각·출처만 점검하며 실제 사건 정답으로 승격하지 않습니다.
J=TABLES['judgment_history'];R=TABLES['risk_assessments']
label_summary={'risk_assessment_rows':len(R),'judgment_rows':len(J),'judgment_candidate_available':int(J.judgment_candidate.notna().sum()),'judgment_source_counts':J.judgment_source.value_counts(dropna=False).to_dict(),'review_status_counts':J.review_status.value_counts(dropna=False).to_dict(),'time_interval_reversed':int((J.ended_at_local_candidate<J.time_local_candidate).sum()),'clinical_ground_truth_confirmed':False}
(OUT_DIR/'summary/label_review.json').write_text(json.dumps(label_summary,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
unit_counts=G.c07_unit_token_unmapped.value_counts(dropna=False).rename_axis('unit_token').reset_index(name='rows')
unit_counts.to_csv(OUT_DIR/'summary/c07_unit_token_unmapped_tokens.csv',index=False,encoding='utf-8-sig')
# DB 생성에 사용할 형식 계약. 원본 69개 항목은 raw_payload에 문자열 그대로 저장합니다.
db_manifest=[]
for name,d in TABLES.items():
 db_manifest.append({'table':name,'file':name+'.parquet','rows':len(d),'numeric_columns':list(NUMERIC.get(name,{}).values()),'raw_columns':[c for c in d if c.startswith('raw_c')],'flag_columns':[c for c in d if pd.api.types.is_bool_dtype(d[c])], 'context_columns':[c for c in d if c.endswith(('_status','_evidence','_version')) or c in ['source_time_role']], 'utc_column':'utc_from_explicit_time_token'})
(OUT_DIR/'database/import_manifest.json').write_text(json.dumps(db_manifest,ensure_ascii=False,indent=2),encoding='utf-8')
# %% 해석·가정·확인 상태 명세와 설명서
import mistune
REGISTRY=[
 {'rule_id':'ID01','type':'assumption','subject':'환자·장비 식별자','observed':'P 형태 환자번호와 장비 문자열이 존재','candidate':'공백·대소문자·P 숫자 자릿수 정규화 후보','applied':'원문 유지 + candidate 열만 생성','official_status':'pending','evidence':'파일 형식 관측만 있음; 공식 식별자 규칙 미제공','impact':'연결·그룹 수는 잠정','next_action':'기업 식별자 형식과 재사용 규칙 확인'},
 {'rule_id':'TIME01','type':'assumption','subject':'슬래시 날짜 순서','observed':'월/일 순서가 모호할 수 있는 문자열 존재','candidate':'MDY로 읽은 날짜 후보','applied':'모호한 행에 ambiguous_candidate_MDY 표시','official_status':'pending','evidence':'공식 날짜 서식 미제공','impact':'시간 연결·날짜별 집계에 영향','next_action':'일/월 순서 확인 후 재해석'},
 {'rule_id':'TIME02','type':'assumption','subject':'두 자리 연도','observed':'26 같은 두 자리 연도 존재','candidate':'파서의 세기 해석','applied':'time_two_digit_year_assumption 표시','official_status':'pending','evidence':'파일명·관측 맥락은 단서일 뿐 공식 정의 아님','impact':'연도 해석에 영향','next_action':'공식 날짜 서식 확인'},
 {'rule_id':'TIME03','type':'policy','subject':'시간대','observed':'KST 명시와 시간대 무표기 문자열이 혼재','candidate':'무표기는 시간대 미확정','applied':'무표기 행은 UTC 변환 금지; 명시 KST + 날짜 비모호 행만 별도 UTC 계산','official_status':'pending','evidence':'원문의 KST 토큰 여부를 행별 보존','impact':'time_local_candidate는 확정된 절대시각이 아님','next_action':'표별 시간대·측정/수신/평가 시각 의미 확인'},
 {'rule_id':'MISS01','type':'policy','subject':'빈칸과 미확인 토큰','observed':'빈칸·NULL·미상·- 등 존재','candidate':'기호의 업무상 의미는 항목별 미확정','applied':'범주에서는 문자열 유지; 숫자 변환 불가는 blank/marker/non_numeric로 분리','official_status':'pending','evidence':'토큰 원문과 항목별 빈도','impact':'숫자 해석 불가율은 확정 결측률과 다름','next_action':'항목별 결측·오류·미상 코드 확인'},
 {'rule_id':'BOOL01','type':'assumption','subject':'재실·이탈·판정 코드','observed':'Y/N, 1/0, 문자 코드 혼재','candidate':'기존 사전에 따른 이진 후보','applied':'occupied/departure/judgment_candidate; mapping_status 명시','official_status':'pending','evidence':'원본 표기 관측만 있음','impact':'공식 상태나 임상 정답으로 사용 금지','next_action':'표별 코드북 확인'},
 {'rule_id':'JOIN01','type':'assumption','subject':'sensor 시간 연결','observed':'환자 문자열과 벽시계 후보가 일치하는 기록 존재','candidate':'같은 환자·동일 시각 관측일 가능성','applied':'EDA용 잠정 연결만 수행','official_status':'pending','evidence':'타임존·시각 역할·과거 장비 배정 미확정','impact':'연결 수는 공식 동시 관측 수가 아님','next_action':'시간 의미·배정 기간 확인'},
 {'rule_id':'ROW01','type':'policy','subject':'분석 행 범위','observed':'제목·안내·빈 행·잘린 행 존재','candidate':'열 수·순번 구조를 갖춘 행을 분석 행으로 분리','applied':'379,549행 표 보존; 분리한 줄은 감사 기록 보관','official_status':'structural_check_only','evidence':'원본 줄·시트·분리 이유 기록','impact':'원본 파일의 모든 줄을 분석 표로 간주하지 않음','next_action':'불완전 행은 원본 추출 측에 확인'}]
registry=pd.DataFrame(REGISTRY)
registry.to_csv(OUT_DIR/'docs/assumption_register.csv',index=False,encoding='utf-8-sig')
(OUT_DIR/'docs/assumption_register.json').write_text(json.dumps(REGISTRY,ensure_ascii=False,indent=2),encoding='utf-8')
# 명세서에서 항목명 관측과 의미 확인을 다른 열로 둡니다.
for item in DICTIONARY:
 item.pop('blank_or_token_missing',None)
 if item['position']==TIME[item['table']]:item['unit']='시간대 무표기는 미확정; KST 명시·날짜 비모호 행만 별도 UTC'
 if item['table']=='gateway' and item['position']=='c07':item['unit']='단위처럼 보이는 원문 토큰; 대응 열 미확정'
 item['assumption_register']='ID01/TIME01~03/MISS01/BOOL01/JOIN01 중 관련 규칙 참조'
dictionary=pd.DataFrame(DICTIONARY)
dictionary.to_csv(OUT_DIR/'docs/01_data_dictionary.csv',index=False,encoding='utf-8-sig')
# 파생 열이 어디서 왔는지 기록합니다.
lineage=[]
for name,d in TABLES.items():
 for col in d:
  source='원본 파일·시트·행 메타데이터';rule='ROW01';level='observed_or_mechanical'
  if col.startswith('raw_c'):source=col;rule='원문 보존';level='observed_raw_value'
  elif col in NUMERIC.get(name,{}).values() or any(col.startswith(x+'_') for x in NUMERIC.get(name,{}).values()):
   source=next('raw_'+p for p,x in NUMERIC[name].items() if col==x or col.startswith(x+'_'));rule='MISS01: 숫자 구문 해석, 물리량 확인 아님';level='candidate_numeric_parse'
  elif col in ['patient_id_candidate','device_id_candidate','patient_id_candidate_format_mismatch','patient_id_rule_status']:source=('raw_'+PATIENT[name]) if col.startswith('patient') else ('raw_c03' if name=='gateway' else 'raw_c02');rule='ID01';level='candidate_identifier'
  elif col.startswith('ended_at'):source='raw_c03';rule='TIME01/TIME02/TIME03';level='candidate_time_with_status'
  elif col=='c09_quality_token_candidate':source='raw_c09';rule='의미 미확정 품질 표기';level='observed_token_candidate'
  elif col=='posture_token':source='raw_c05';rule='숫자 자세 코드 대응 보류';level='observed_token_unmapped'
  elif 'time' in col or 'utc' in col:source='raw_'+TIME[name];rule='TIME01/TIME02/TIME03';level='candidate_time_with_status'
  elif col in ['occupied_candidate','departure_candidate','judgment_candidate','state_mapping_status','judgment_mapping_status']:source='raw_c06,raw_c08' if name=='motion' else 'raw_c05';rule='BOOL01';level='candidate_code_mapping'
  elif col=='c07_unit_token_unmapped':source='raw_c07';rule='공백·대소문자 표기 정리만; 대응 열 미확정';level='observed_token_unmapped'
  elif col in ['same_key_duplicate','candidate_value_disagreement']:source='후보 식별자·벽시계·비교 열';rule='ID01/TIME01~03/BOOL01/JOIN01';level='candidate_comparison'
  lineage.append({'table':name,'derived_column':col,'source':source,'rule':rule,'interpretation_level':level,'official_semantic_confirmation':False,'registry_version':ASSUMPTION_VERSION})
pd.DataFrame(lineage).to_csv(OUT_DIR/'docs/column_lineage.csv',index=False,encoding='utf-8-sig')
counts=[]
for name,d in TABLES.items():
 counts.append({'table':name,'rows':len(d),'timezone_unstated':int(d.time_zone_evidence.eq('not_stated').sum()),'explicit_kst':int(d.time_zone_evidence.eq('KST_explicit_in_source').sum()),'ambiguous_MDY_candidates':int(d.time_date_order_status.eq('ambiguous_candidate_MDY').sum()),'UTC_from_explicit_token':int(d.utc_from_explicit_time_token.notna().sum()),'official_definitions_confirmed':False})
pd.DataFrame(counts).to_csv(OUT_DIR/'summary/interpretation_status_counts.csv',index=False,encoding='utf-8-sig')
extra_checks=[]
def clarify_check(name,value):
 assert bool(value),name
 extra_checks.append({'check':name,'passed':True})
clarify_check('unconfirmed_tokens_retained',normalized(pd.Series(['미상','-','NULL','0'])).tolist()==['미상','-','NULL','0'])
clarify_check('blank_only_common_null',pd.isna(normalized(pd.Series([' '])).iloc[0]))
clarify_check('gateway_no_fabricated_source_headers',dictionary.loc[dictionary.table.eq('gateway'),'observed_header'].eq('').all())
for name,d in TABLES.items():
 clarify_check(name+'_no_default_timezone_conversion',d.loc[d.time_zone_evidence.eq('not_stated'),'utc_from_explicit_time_token'].isna().all())
 clarify_check(name+'_local_time_has_no_timezone',getattr(d.time_local_candidate.dt,'tz',None) is None)
 clarify_check(name+'_official_status_not_promoted',d.record_confirmation_status.eq('pending_enterprise_definition').all())
 clarify_check(name+'_raw_values_unchanged',all(d[c].equals(pd.read_parquet(OUT_DIR/'cleaned'/f'{name}.parquet',columns=[c])[c]) for c in d if c.startswith('raw_c')))
pd.DataFrame(extra_checks).to_csv(OUT_DIR/'summary/clarity_validation.csv',index=False,encoding='utf-8-sig')
# 항목별 출처·후보·공식 상태를 한눈에 보여줍니다.
intro='''# 해석 가정 확인 상태를 구분한 데이터 명세서

원본에서 관측했다는 사실과 기업이 의미를 확인했다는 사실을 분리했습니다. 원문은 raw_cXX, 숫자 구문 해석은 c05_numeric 같은 열, 상태·연결 해석은 candidate 열에 저장합니다. 공식 항목 정의와 단위는 아직 미확정입니다.

## 구분 기준
- 관측 사실: 파일에 실제로 있는 문자열·header·열 위치·숫자 구문.
- 잠정 해석: 해당 열이 무엇을 뜻할지에 대한 후보. 채택 사실과 정답 여부는 다릅니다.
- 적용 가정: 날짜 순서·식별자·코드 대응 등 코드에 사용한 규칙.
- 공식 확인 상태: 기업 정의·코드북으로 확인했는지. 이번에는 공식 정의 미제공으로 pending입니다.

## 항목별 명세
'''
columns=['table','position','observed_header','observed_fact','candidate_meaning','derived_column','official_meaning_status','unit','blank_count','unconfirmed_marker_count']
head='| '+' | '.join(columns)+' |\n|'+'---|'*len(columns)+'\n'
rows='\n'.join('| '+' | '.join(str(item.get(c,'')) for c in columns)+' |' for item in DICTIONARY)
(OUT_DIR/'docs/01_data_dictionary.md').write_text(intro+head+rows,encoding='utf-8')
guide='''# 어떻게 구분되게 수정했나요

## 1. c07 예시
- 관측: gateway 7번째 위치에 ml, %, rpm과 기타 문자열이 있습니다.
- 잠정 해석: 단위처럼 보이는 표기입니다. c06의 단위인지는 확인되지 않았습니다.
- 코드: signal_b_unit 대신 c07_unit_token_unmapped로 저장합니다. 특정 수치에 붙이거나 단위 변환하지 않습니다.
- 확인 상태: pending_enterprise_confirmation. 기업의 공식 header·단위 대응표가 필요합니다.

## 2. 숫자 열 예시
signal_a/b/c 대신 c05_numeric/c06_numeric/c08_numeric을 사용합니다. 이 이름은 숫자로 읽었다는 뜻일 뿐 심박·호흡·용량으로 확정한 이름이 아닙니다. 심박·호흡 가능성은 명세서 candidate_meaning에서만 설명합니다.

숫자 해석 상태는 blank(원문 빈칸), marker_meaning_unconfirmed(NULL·미상 등 뜻 미확정 표기), numeric_syntax_parsed(숫자로 읽힘), non_numeric_text(그 외 숫자 해석 불가)로 나눕니다. 숫자 NaN 하나로 원인을 뭉개지 않습니다. 미상·- 같은 범주 토큰은 공통 정규화에서 지우지 않습니다.

## 3. 시각 예시
공통 event_at이라는 이름 대신 time_local_candidate와 source_time_role을 함께 둡니다. 입원일·설치일·평가일시·시작·측정일시를 같은 사건으로 취급하지 않습니다. gateway c04는 역할 미확인이라고 표시합니다.

시간대가 없는 행을 KST라고 자동 지정하지 않습니다. time_zone_evidence가 not_stated면 UTC 열은 비워 둡니다. 원문에 KST가 있고 날짜 순서·세기 가정이 없는 행만 utc_from_explicit_time_token을 계산합니다. 이 계산도 원문 토큰에 따른 기계적 해석이지 시각의 업무 의미가 공식 확인됐다는 뜻은 아닙니다.

06/03/2026처럼 모호한 문자열은 MDY로 해석한 후보를 남기되 time_date_order_status=ambiguous_candidate_MDY로 표시합니다. 6/3/26처럼 두 자리 연도가 있으면 세기 가정도 별도 표시합니다. 원문은 그대로 남습니다.

## 4. 이진 코드 예시
occupied_candidate, departure_candidate, judgment_candidate는 사전에 따른 후보입니다. state_mapping_status 또는 judgment_mapping_status에 기업 미확인을 표시합니다. 후보 True를 실제 재실·이탈·임상 양성의 확정 사실이나 학습 정답으로 사용하지 않습니다.

## 5. 결과의 집계도 잠정 여부를 표시
sensor 연결과 중복 키는 후보 환자번호와 시간대 미확정 벽시계로 비교한 탐색 결과입니다. 이 값이 같다고 절대시각·물리 장비·환자 배정까지 일치한다고 보장하지 않습니다. 연결 결과를 공식 학습 쌍으로 확정하지 않습니다.

## 어디에서 확인하나요
- assumption_register.csv/json: 적용 규칙, 상태, 근거, 영향, 다음 질문.
- 01_data_dictionary.csv/html: 69개 원본 항목의 관측·후보·가정·공식 상태.
- column_lineage.csv: 처리 열이 어떤 원본과 규칙에서 왔는지.
- interpretation_status_counts.csv: 표별 시간대 무표기·모호 날짜·UTC 계산 가능 행 수.
- cleaned/*.parquet: 원문과 행별 해석 상태.

pending은 분석을 안 했다는 뜻이 아니라 공식 의미를 확인할 자료가 아직 없다는 뜻입니다. 공식 확인을 받으면 근거 문서·확인일·적용 규칙 버전을 기록하고 재실행해야 합니다. 단순히 표의 status만 confirmed로 바꾸면 안 됩니다.
'''
(OUT_DIR/'docs/00_구분방법_설명.md').write_text(guide,encoding='utf-8')
plan='# 2주차 전처리 설계\n\n## 범위\n학습 목표는 기업데이터 이해 및 전처리 설계입니다. 이번 주는 데이터의 문제와 처리 근거를 설명하고, 다음 주 구현에 사용할 기준·미확정 질문을 정리합니다. 모델 학습용 데이터셋을 완성했다고 주장하지 않습니다.\n\n## 이번에 수행한 최소 정리\n- 파일 구분자·header를 읽고 제목·안내문·불완전 행을 감사 기록으로 분리했습니다.\n- 원문과 구조를 갖춰 읽은 데이터 행 379,549개를 보존했습니다.\n- EDA를 위해 숫자·식별자·날짜의 해석 후보를 별도 열로 추가했습니다.\n- 관측 사실·해석 후보·가정·공식 확인 상태를 분리했습니다.\n- MariaDB 입력·조회 코드를 준비하고 동일 원본·규칙·코드에 대한 실제 실습 증거를 대조했습니다. 이번 분석 실행에서 DB 재입력을 한 것은 아닙니다.\n\n## 문제별 처리 기준\n| 문제 | 2주차에서 정한 기준 | 근거 | 확정 상태 |\n|---|---|---|---|\n| header 없는 gateway | c01~c11 위치로 명세, 물리량을 임의 확정하지 않음 | 숫자 크기만으로 sensor 의미·단위를 증명할 수 없음 | 항목 대응 기업 확인 대기 |\n| c07 단위 표기 | 특정 수치와 대응시키거나 변환하지 않음 | 여러 표기가 혼재하며 대응 정의 없음 | 단위표 확인 대기 |\n| 날짜·시간대 | 날짜 해석은 후보, 무표기 시간대 자동 UTC 변환 금지 | 시각 역할과 시간대가 미확정 | 원문·행별 상태 보존 |\n| 결측·기호·0 | 빈칸과 미상·NULL 등 토큰을 구분, 실제 0 보존 | 뜻이 다른 값을 한 결측 규칙으로 합치지 않기 위해 | 항목별 코드 확인 대기 |\n| 중복·후보값 차이 | 삭제·마지막 값 선택 없이 표시 | 재전송·수정 우선순위 미확정 | 기업 규칙 확인 대기 |\n| 음수·극단값 | 분포와 후보 통계만 제시, 절삭·대체하지 않음 | 통계적 드묾이 sensor 오류·환자 위험은 아님 | 장비 규격 확인 대기 |\n| 위험 평가·판정 | 정답 후보의 유무·출처·시각만 점검 | 시나리오·규칙 점수·관리자판정은 실제 사건과 다를 수 있음 | 위험 대상·label 타당성 미확정 |\n\n## 이번 주 하지 않은 작업\n결측 대체·조건부 보간·보간 복원 실험, 중복 제거, 노이즈 제거, 이상치 절삭·제한, scaling, 모델용 feature 생성, 학습·검증 데이터셋 구축, 모델 학습·위험도 추론은 수행하지 않습니다. 해당 구현은 커리큘럼 3주차 이후 범위입니다.\n\n## 기업 확인 질문\n1. gateway 공식 header·측정량·단위·오류 코드가 무엇인가?\n2. 각 시각은 측정·수신·평가 중 무엇이며 시간대와 날짜 형식은 무엇인가?\n3. 자세·재실·이탈·판정의 코드북과 정의가 있는가?\n4. 같은 시각의 여러 기록은 어떻게 우선순위를 정하는가?\n5. 환자·장비 배정의 유효기간과 변경 이력을 받을 수 있는가?\n6. 이번에 판단할 위험 사건과 정답 근거·시작/종료·작성 시각은 무엇인가?\n\n## 2주차 완료 판단\n명세서·탐색 결과·입력 코드·전처리 계획을 제시하고 관측 사실, 가정, 기업 확인 대기 사항을 구분합니다. 미확정 항목을 확정했다고 쓰지 않습니다. sensor 오류 의심값을 찾은 것과 오류를 확인한 것도 구분합니다.\n'
(OUT_DIR/'docs/04_preprocessing_plan.md').write_text(plan,encoding='utf-8')
style='body{font:16px/1.8 "Malgun Gothic",sans-serif;color:#20384d;max-width:1180px;margin:32px auto;padding:0 22px;background:#f4f7fb}section{background:white;border:1px solid #d6e1eb;border-radius:12px;padding:22px;margin:18px 0}h1,h2{color:#153f60}img{max-width:100%}table{border-collapse:collapse;width:100%;font-size:13px}td,th{border:1px solid #d6e1eb;padding:8px;overflow-wrap:anywhere}th{background:#e9f1f8}code,pre{background:#e9f1f8;padding:4px}a{color:#145d91}.notice{background:#fff4da;padding:18px;border-left:5px solid #d8a22c}'
render=mistune.create_markdown(plugins=['table'])
def doc_html(title,body):return '<!doctype html><html lang="ko"><meta charset="utf-8"><title>'+html.escape(title)+'</title><style>'+style+'</style>'+body+'</html>'
for stem in ['00_구분방법_설명','01_data_dictionary','04_preprocessing_plan']:
 p=OUT_DIR/'docs'/f'{stem}.md';p.with_suffix('.html').write_text(doc_html(stem,render(p.read_text(encoding='utf-8'))),encoding='utf-8')
(OUT_DIR/'docs/assumption_register.html').write_text(doc_html('해석·가정·확인 상태', '<h1>해석 규칙과 확인 상태</h1>'+registry.to_html(index=False,escape=True)),encoding='utf-8')
body=['<h1>확인 수준을 구분한 EDA 보고서</h1><p class="notice">원문과 구조는 관측 사실입니다. 수치의 물리량·단위·코드 의미는 공식 미확정입니다. 시각·식별자 연결은 표시된 가정에 따른 탐색용 결과입니다. 숫자 해석 불가는 확정 결측·오류와 다릅니다.</p>']
for c in CHARTS:
 encoded=base64.b64encode((OUT_DIR/'figures'/c['file']).read_bytes()).decode()
 body.append('<section><h2>'+html.escape(c['title'])+'</h2><img src="data:image/png;base64,'+encoded+'"><p><strong>관측 수치</strong> '+html.escape(c['observed'])+'</p><p><strong>가정하에서의 해석</strong> '+html.escape(c['meaning'])+'</p><p><strong>처리 방침</strong> '+html.escape(c['decision'])+'</p><p><strong>확인 상태</strong> 구조·문자열 관측 완료 / 물리량·코드·시각 의미는 기업 확인 대기</p></section>')
(OUT_DIR/'docs/02_eda_report.html').write_text(doc_html('해석 상태를 명시한 EDA',''.join(body)),encoding='utf-8')
(OUT_DIR/'summary/run_summary.json').write_text(json.dumps({'tables':len(TABLES),'raw_fields':len(DICTIONARY),'preserved_parseable_data_rows':sum(len(d) for d in TABLES.values()),'figures':len(CHARTS),'raw_preservation_checks':len(checks),'clarity_checks':len(extra_checks),'assumption_version':ASSUMPTION_VERSION,'semantic_definitions_officially_confirmed':False,'unmarked_timezones_auto_converted':False,'c07_mapped_to_c06':False,'model_training_performed':False},indent=2),encoding='utf-8')
print('구분 방법 설명서·가정 등록부·항목 명세·열 추적표 생성 및 검증 완료')


registry_hash=hashlib.sha256((OUT_DIR/'docs/assumption_register.json').read_bytes()).hexdigest()
for item in db_manifest:
 item['interpretation_version']=ASSUMPTION_VERSION
 item['assumption_register_sha256']=registry_hash
(OUT_DIR/'database/import_manifest.json').write_text(json.dumps(db_manifest,ensure_ascii=False,indent=2),encoding='utf-8')

# %% 시각 열별 해석 상태 원장
# 행의 주 시각과 별도 시각을 구분해 각 원본 시각 항목의 상태를 따로 기록합니다.
TIME_FIELDS={
 'gateway':[('c04','역할 미확인 주 시각','primary'),('c11','역할 미확인 별도 시각','secondary_audit_only')],
 'motion':[('c03','측정일시','primary')], 'equipment_events':[('c01','일자','primary')],
 'patients':[('c07','입원일','primary')], 'devices':[('c06','설치일','primary')],
 'nursing_events':[('c03','일시','primary')], 'risk_assessments':[('c02','평가일시','primary')],
 'judgment_history':[('c02','시작','primary'),('c03','종료','secondary_audit_only')],
 'integrated_assessments':[('c02','평가일시','primary')]}
parts=[]
for name,fields in TIME_FIELDS.items():
 d=TABLES[name]
 for pos,role,scope in fields:
  text=d['raw_'+pos].astype('string').str.strip();parsed=timestamp(text)
  slash=text.str.extract(r'^(\d{1,2})/(\d{1,2})/(\d{2,4})(?:\s|$)')
  ambiguous=(pd.to_numeric(slash[0],errors='coerce').le(12)&pd.to_numeric(slash[1],errors='coerce').le(12)).fillna(False)
  two_digit=slash[2].str.len().eq(2).fillna(False)
  explicit=text.str.contains(r'\sKST$',regex=True,na=False)
  utc=parsed.where(explicit&~ambiguous&~two_digit).dt.tz_localize('Asia/Seoul').dt.tz_convert('UTC')
  part=d[['row_key','source_file','source_sheet','source_row']].copy()
  part['table']=name;part['source_column']='raw_'+pos;part['time_role_observed']=role;part['interpretation_scope']=scope
  part['raw_time_text']=d['raw_'+pos];part['local_candidate']=parsed
  part['timezone_evidence']=np.where(explicit,'KST_explicit_in_source','not_stated')
  part['date_order_status']=np.where(ambiguous,'ambiguous_candidate_MDY','syntax_unambiguous_or_unparsed')
  part['two_digit_year_assumption']=two_digit
  part['utc_from_explicit_token']=utc;part['official_time_definition_status']='pending_enterprise_confirmation'
  parts.append(part)
time_audit=pd.concat(parts,ignore_index=True)
assert time_audit.loc[time_audit.timezone_evidence.eq('not_stated'),'utc_from_explicit_token'].isna().all()
assert time_audit.official_time_definition_status.eq('pending_enterprise_confirmation').all()
assert len(time_audit.groupby(['table','source_column']))==11
time_audit.to_parquet(OUT_DIR/'audit/time_interpretation_by_field.parquet',index=False)
time_audit.groupby(['table','source_column','time_role_observed','interpretation_scope','timezone_evidence','date_order_status']).size().rename('rows').to_csv(OUT_DIR/'summary/time_field_status_summary.csv',encoding='utf-8-sig')
print('주 시각·별도 시각 11개 원본 항목의 해석 상태를 개별 기록했습니다.')

from pathlib import Path
import os,json,html
import pandas as pd
OUT_DIR=Path(os.environ.get('SENSOR_OUTPUT_DIR',str(Path.cwd()/'results_private')))
R=pd.read_parquet(OUT_DIR/'cleaned/risk_assessments.parquet')
J=pd.read_parquet(OUT_DIR/'cleaned/judgment_history.parquet')
category=R.raw_c03.astype('string').str.strip().value_counts(dropna=False).rename_axis('source_risk_item').reset_index(name='rows')
category['official_target_definition']='pending_enterprise_confirmation'
category.to_csv(OUT_DIR/'summary/week2_risk_target_candidates.csv',index=False,encoding='utf-8-sig')
admin_confirmed=J.judgment_source.eq('관리자판정')&J.review_status.eq('확정')
review={'existing_risk_items':category.to_dict('records'),'judgment_records':len(J),'admin_confirmed_candidate_records':int(admin_confirmed.sum()),'scenario_candidate_records':int(J.judgment_source.eq('시나리오').sum()),'start_equals_end_in_candidate_parse':int(J.time_local_candidate.eq(J.ended_at_local_candidate).sum()),'final_detection_target_selected':False,'clinical_ground_truth_confirmed':False,'labels_used_for_training':False,'week2_result':'정답 후보 존재, 실제 위험 정답으로서의 타당성과 시간 연결은 미확정'}
(OUT_DIR/'summary/week2_target_label_review.json').write_text(json.dumps(review,ensure_ascii=False,indent=2),encoding='utf-8')
text='''# 2주차 위험도 판단 대상과 label 확인

## 이번에 확인할 질문
“이 자료에서 어떤 위험을 판단할 수 있으며, 그 판단이 맞았는지 확인할 정답이 있는가?”를 점검합니다. 이번에는 모델을 학습하거나 실제 위험도를 계산하지 않습니다.

## 관측한 사실
원본 위험평가에 아래 항목명이 있습니다. 이것은 기록된 평가 항목이며 최종 탐지 대상을 선택했다는 뜻은 아닙니다.

'''
text+='| 원본 항목명 | 기록 수 | 공식 사건 정의 |\n|---|---:|---|\n'
for r in category.itertuples():text+=f'| {r.source_risk_item} | {r.rows:,} | 기업 확인 대기 |\n'
text+=f'''\n판정이력은 {len(J):,}건이며, 출처가 관리자판정이고 검토상태가 확정인 기록은 {int(admin_confirmed.sum()):,}건입니다. 시나리오 출처는 {int(J.judgment_source.eq('시나리오').sum()):,}건입니다. 관리자판정+확정은 우선 검토 후보일 뿐 실제 임상 사건 정답을 보증하지 않습니다.

현재 후보 날짜 해석에서 시작과 종료가 같은 기록은 {int(J.time_local_candidate.eq(J.ended_at_local_candidate).sum()):,}건입니다. 평가 날짜인지 사건 발생 시각인지 구분해야 하며, 자정 판정을 하루 전체 sensor 기록에 정답처럼 복사하지 않습니다.

## 이번 주 결론
- 정답으로 검토할 수 있는 점수·판정 기록은 존재합니다.
- 최종 위험 판단 대상, 사건 시작·종료 기준, 판정 작성 시점과 신뢰성은 미확정입니다.
- 이번 작업은 입력-정답 연결, 지도학습, 성능 평가를 수행하지 않습니다.

## 기업에 확인할 질문
1. 이번 프로젝트가 감지할 사건은 무엇인가? sensor 수집 문제와 환자 위험을 구분하는가?
2. 기존 항목과 점수는 어떤 규칙 또는 관찰로 작성했는가?
3. 판정의 날짜·시작·종료는 사건 시각인가 평가 작성 시각인가?
4. 관리자판정·확정·시나리오의 정확한 정의는 무엇인가?
5. 실제 사건 정답과 해당 사건을 확인한 근거를 추가로 받을 수 있는가?
'''
(OUT_DIR/'docs/05_위험대상_label확인.md').write_text(text,encoding='utf-8')
import mistune
style='body{font:16px/1.8 "Malgun Gothic",sans-serif;max-width:1080px;margin:32px auto;padding:0 22px;color:#213a50}table{border-collapse:collapse;width:100%}th,td{border:1px solid #d7e1eb;padding:8px}th{background:#eaf1f8}'
(OUT_DIR/'docs/05_위험대상_label확인.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>2주차 위험 대상과 label</title><style>'+style+'</style>'+mistune.create_markdown(plugins=['table'])(text)+'</html>',encoding='utf-8')
print('위험 대상·label 확인 완료: 후보 기록은 있으나 실제 위험 정답은 미확정입니다.')
print('원본 평가 항목:',', '.join(category.source_risk_item.astype(str)))
