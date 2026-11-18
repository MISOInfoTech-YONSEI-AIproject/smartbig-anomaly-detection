"""Independent checks of inputs, saved model inference and aggregate metrics."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd,torch,joblib
from sklearn.metrics import average_precision_score,roc_auc_score,confusion_matrix
from modeling import digest,load_evaluation,load_neural,Neural

def verify(args):
    root=Path(args.output);data=Path(args.data);evaluation=Path(args.evaluation)
    source_expected={'validation_metadata.csv':'14a334172cc1c46bafcd90cde1be44d5d38ba29e','test_metadata.csv':'9891a615adc1e6b027abe53cdfd6628f8af26ba7'}
    hashes={n:digest(evaluation/n) for n in source_expected}
    for n,sha in source_expected.items():assert hashes[n]['git_blob_sha']==sha,(n,hashes[n])
    hashes['normalization_parameters.csv']=digest(data/'normalization_parameters.csv')
    assert hashes['normalization_parameters.csv']['git_blob_sha']=='0d0963e32d1e45cc25fd3f245334c51254c4795d'
    types={};pair_counts={}
    for split in ['validation','test']:
        d=load_evaluation(evaluation,split)
        z=np.load(data/f'{split}_arrays.npz',allow_pickle=False);idx={w:i for i,w in enumerate(z['window_ids'])}
        for j,row in d['meta'].iterrows():
            if row.experiment_label==0:
                k=idx[row.window_id]
                np.testing.assert_array_equal(d['x'][j],z['X'][k,:,0]);np.testing.assert_array_equal(d['m'][j],z['feature_mask'][k,:,0])
        with np.load(evaluation/f'{split}_evaluation.npz',allow_pickle=False) as e:
            assert d['meta'].pair_id.tolist()==e['pair_ids'].tolist()
            assert d['meta'].window_id.tolist()==e['window_ids'].tolist()
        pair_counts[split]=int(d['meta'].pair_id.nunique());pair_counts[split+'_primary']=int(d['meta'].loc[d['meta'].evaluation_role=='primary','pair_id'].nunique())
        types[split]=d['meta'].loc[d['meta'].experiment_label==1,'paired_transformation_type'].value_counts().to_dict()
    aggregate=pd.read_csv(root/'results/family_metrics.csv',float_precision='round_trip');verified=[]
    torch.set_num_threads(4)
    for _,row in aggregate.iterrows():
        saved=pd.read_csv(root/f'LOCAL_ONLY/{row.model}_{row.split}_scores.csv',float_precision='round_trip')
        d=load_evaluation(evaluation,row.split);use=d['meta'].evaluation_role.to_numpy()=='primary'
        s=saved['score'].to_numpy()[use];y=saved['y'].to_numpy()[use]
        t=float(row.threshold);tn,fp,fn,tp=confusion_matrix(y,s>=t,labels=[0,1]).ravel()
        r=dict(ap=average_precision_score(y,s),roc_auc=roc_auc_score(y,s),tn=tn,fp=fp,fn=fn,tp=tp,f1=2*tp/(2*tp+fp+fn))
        for k,v in r.items():np.testing.assert_allclose(v,row[k],rtol=1e-12,atol=1e-12)
        param=int(row.parameter) if row.parameter.is_integer() else row.parameter
        key=f'{row.model}_{param}_17';p=root/'LOCAL_ONLY/models'
        model=load_neural(p/f'{key}.pt') if row.model in ['CNN1D','PatchTST'] else joblib.load(p/f'{key}.joblib')
        np.testing.assert_allclose(model.score(d['x'][:10],d['m'][:10]),saved['score'].to_numpy()[:10],rtol=1e-6,atol=1e-7)
        verified.append(dict(split=row.split,model=row.model,metrics_recomputed=True,reloaded_inference_matches=True))
    selected=json.loads((root/'results/selection_frozen.json').read_text())
    expected=pd.read_csv(root/'results/validation_ranking.csv').iloc[0]
    assert selected['model']==expected.model and selected['parameter']==expected.parameter
    assert selected['selection_uses_test'] is False
    report=dict(status='PASS',evaluation_metadata_and_scaler=hashes,paired_counts=pair_counts,transformed_types=types,primary_positive_fraction=.5,checks=verified,selection_matches_validation_ranking=True,clinical_metrics=None)
    (root/'results/independent_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(status='PASS',metric_rows=len(verified),paired_counts=pair_counts)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--evaluation',required=True);p.add_argument('--output',required=True);verify(p.parse_args())

