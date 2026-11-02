"""Read-only label suitability audit; never creates clinical training labels."""
import pandas as pd

def audit(labels,ranges):
 x=labels.copy()
 for c in ['label_start','label_end']:x[c]=pd.to_datetime(x[c],utc=True,errors='coerce')
 x=x.merge(ranges,on='patient_id',how='left',validate='many_to_one')
 x['manager_confirmed']=x.label_source.eq('관리자판정')&x.review_status.eq('확정')
 x['timing_valid']=x.label_start.notna()&x.label_end.notna()&x.label_start.le(x.label_end)
 x['after_observation']=x.label_start.gt(x.observation_end)
 x['before_observation']=x.label_end.lt(x.observation_start)
 x['overlaps_observation']=x.label_start.le(x.observation_end)&x.label_end.ge(x.observation_start)
 x['candidate_for_review']=x.manager_confirmed&x.timing_valid&x.overlaps_observation&x.label.isin([0,1])
 x['approved_for_training']=False
 x['reason']= 'label_meaning_and_prediction_horizon_unconfirmed'
 return x

def run(input_dir,timeline,root):
 path=input_dir/'clean/label_history.csv'
 if not path.exists():return {'status':'label_source_unavailable','approved_for_training':0}
 labels=pd.read_csv(path)
 t=timeline[['patient_id','event_time']].copy();t.event_time=pd.to_datetime(t.event_time,utc=True)
 ranges=t.groupby('patient_id').event_time.agg(observation_start='min',observation_end='max').reset_index()
 x=audit(labels,ranges);x.to_csv(root/'quality/label_audit.csv',index=False,encoding='utf-8-sig')
 return {'status':'review_only','rows':len(x),'manager_confirmed':int(x.manager_confirmed.sum()),
  'pending':int(x.review_status.eq('대기').sum()),'scenario':int(x.label_source.eq('시나리오').sum()),
  'after_observation':int(x.after_observation.sum()),'before_observation':int(x.before_observation.sum()),
  'candidate_for_review':int(x.candidate_for_review.sum()),'approved_for_training':0}
