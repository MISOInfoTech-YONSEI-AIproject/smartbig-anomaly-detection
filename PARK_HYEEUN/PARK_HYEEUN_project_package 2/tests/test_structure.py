from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def test_required_files():
    for name in ['README.md', 'preprocess.py', 'quality_review.py', '01_EDA_preprocessing.ipynb', 'docs/preprocessing_report.md']:
        assert (ROOT/name).is_file()
