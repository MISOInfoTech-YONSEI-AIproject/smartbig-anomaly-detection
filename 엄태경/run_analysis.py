"""개인 환경의 원본으로 EDA와 비교 실험을 재실행한다."""
from pathlib import Path
import argparse,os,runpy
from compare_methods import run_comparison

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,default=Path('results_private'))
    p.add_argument('--eda-only',action='store_true')
    args=p.parse_args()
    os.environ['SENSOR_RAW_DIR']=str(args.data_dir.resolve())
    os.environ['SENSOR_OUTPUT_DIR']=str(args.output_dir.resolve())
    runpy.run_path(str(Path(__file__).with_name('analyze.py')),run_name='__main__')
    if not args.eda_only:run_comparison(args.output_dir/'cleaned',args.output_dir/'comparison')
