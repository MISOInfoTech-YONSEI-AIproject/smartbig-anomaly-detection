"""Local research inference. Forecast error is not a clinical risk probability."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import torch
from hf_models import load,forward
from paths import OUT,ROOT,SOURCE

class MotionForecaster:
    def __init__(self,artifact_dir=OUT):
        self.root=Path(artifact_dir)
        self.choice=json.loads((self.root/'model_selection.json').read_text())
        self.name=self.choice['selected_hf_model']
        self.model=load(self.name,self.root/self.choice['checkpoint']).eval()
        config=json.loads((self.root/'normalization_config.json').read_text())
        self.features=config['feature_columns']
        params={x['feature']:x for x in config['parameters']}
        self.centers=np.array([params[f]['center'] for f in self.features])
        self.scales=np.array([params[f]['scale'] for f in self.features])

    def predict(self,values,feature_mask,feature_names,timestamps,*,standardized=False,
                next_motion=None,next_motion_observed=False,next_timestamp=None):
        """One already grouped patient/sequence window. Never concatenate patients.

        `standardized=True` accepts teammate X without standardizing it again.
        `standardized=False` accepts raw feature values using saved training statistics.
        `next_motion` must be the subsequent observation, not a clinical label.
        """
        if list(feature_names)!=self.features:raise ValueError('Feature order does not match saved schema')
        x=np.asarray(values,dtype=np.float64);original_mask=np.asarray(feature_mask)
        if x.shape!=(30,13) or original_mask.shape!=x.shape:raise ValueError('Expected [30,13] values and mask')
        if not np.isin(original_mask,[0,1]).all():raise ValueError('Mask must contain only 0/1 or bool')
        mask=original_mask.astype(bool)
        if not np.isfinite(x[mask]).all():raise ValueError('Observed values must be finite')
        times=pd.to_datetime(np.asarray(timestamps),utc=True)
        if len(times)!=30 or times.isna().any() or not np.all(np.diff(times.asi8)==60_000_000_000):
            raise ValueError('Expected 30 consecutive one-minute timestamps')
        target_time=times[-1]+pd.Timedelta(minutes=1)
        m=mask[:,0];run=longest=0
        for valid in m:
            run=0 if valid else run+1;longest=max(longest,run)
        result={'status':'insufficient_data','target_timestamp':target_time.isoformat(),
                'observed_motion_points':int(m.sum()),'max_missing_motion_run':longest,
                'forecast_motion':None,'baseline_motion':None,'anomaly_candidate_score':None,
                'baseline_anomaly_candidate_score':None,
                'score_status':'not_available','clinical_risk_label':None,
                'model':self.name,'threshold':None}
        if m.sum()<24 or longest>2:return result
        z=x if standardized else (x-self.centers)/self.scales
        z=np.where(mask,z,0).astype(np.float32)
        with torch.no_grad():
            p=float(forward(self.model,self.name,torch.from_numpy(z[None]),torch.from_numpy(mask[None]))[0])
        prediction=p*self.scales[0]+self.centers[0]
        if not np.isfinite(prediction):raise RuntimeError('Model returned nonfinite prediction')
        raw_motion=x[:,0]*self.scales[0]+self.centers[0] if standardized else x[:,0]
        baseline=float(raw_motion[m].mean())
        result.update(status='forecast_available',forecast_motion=float(prediction),baseline_motion=baseline,score_status='awaiting_next_observation')
        if next_motion_observed:
            if next_motion is None or not np.isfinite(next_motion):raise ValueError('Observed next motion must be finite')
            if next_timestamp is None or pd.to_datetime(next_timestamp,utc=True)!=target_time:
                raise ValueError('Next observation must be exactly one minute after context')
            result.update(anomaly_candidate_score=float(abs(float(next_motion)-prediction)),
                          baseline_anomaly_candidate_score=float(abs(float(next_motion)-baseline)),score_status='available')
        return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True,help='Teammate train/validation/test_arrays.npz')
    parser.add_argument('--window-index',type=int,default=0)
    args=parser.parse_args();torch.set_num_threads(2)
    a=np.load(args.input,allow_pickle=False);i=args.window_index
    result=MotionForecaster().predict(a['X'][i],a['feature_mask'][i],a['feature_names'],a['timestamps'][i],standardized=True)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
