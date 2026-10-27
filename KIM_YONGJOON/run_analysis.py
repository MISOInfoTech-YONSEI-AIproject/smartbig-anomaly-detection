"""전처리, 비교 검증, 그래프를 한 번에 생성하는 실행 진입점."""
import argparse
import json
from pathlib import Path
from preprocess import run
from quality_review import run_review
from plots import make_plots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--output-dir', default='results_private')
    parser.add_argument('--config')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding='utf-8')) if args.config else None
    result = run(args.data_dir, args.output_dir, config)
    review = run_review(result)
    figures = make_plots(result)
    print(result['summary']['method_comparison'].to_string(index=False))
    print(review['mask_validation_metrics'].to_string(index=False))
    print(f"완료: 검사 {int(review['invariant_checks'].passed.sum())}/{len(review['invariant_checks'])}, 그림 {len(figures)}개")
    print(f"결과: {Path(args.output_dir).resolve()}")


if __name__ == '__main__':
    main()
