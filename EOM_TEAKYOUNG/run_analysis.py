"""원본 분석, 움직임 중심 정제·한국 시간·시간순 분리와 처리 방법 비교를 실행한다."""
from pathlib import Path
import argparse,os,runpy
from compare_methods import run_comparison
from prepare_learning import prepare_learning

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,default=Path('results_private'))
    p.add_argument('--eda-only',action='store_true')
    p.add_argument('--train-fraction',type=float,default=.6)
    p.add_argument('--validation-fraction',type=float,default=.2)
    p.add_argument('--embargo-seconds',type=int,default=180)
    args=p.parse_args()
    os.environ['SENSOR_RAW_DIR']=str(args.data_dir.resolve())
    os.environ['SENSOR_OUTPUT_DIR']=str(args.output_dir.resolve())
    runpy.run_path(str(Path(__file__).with_name('analyze.py')),run_name='__main__')
    if not args.eda_only:
        counts,_=prepare_learning(args.output_dir/'cleaned',args.output_dir,
            args.train_fraction,args.validation_fraction,args.embargo_seconds)
        print(counts.to_string(index=False))
        run_comparison(args.output_dir/'cleaned',args.output_dir/'comparison')
