import argparse
import subprocess
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repository",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--legacy",type=Path)
    p.add_argument("--integrated",type=Path)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError("use a new output directory to preserve previous runs")
    if bool(a.legacy) != bool(a.integrated):
        raise ValueError("provide both --legacy and --integrated for label auditing")
    a.output.mkdir(parents=True)
    src=Path(__file__).resolve().parent
    def call(name,*args):
        subprocess.run([sys.executable,str(src/name),*map(str,args)],check=True)
    common=["--repository",a.repository]
    bench=a.output/"benchmark_v2"
    call("audit.py",*common,"--output",a.output)
    call("benchmark.py",*common,"--output",bench,"--stage","validation")
    call("benchmark.py",*common,"--output",bench,"--stage","test")
    call("robustness.py",*common,"--output",bench)
    call("export_model.py","--benchmark",bench,"--destination",a.output/"deployment")
    call("validate_inference.py",*common,"--model-dir",a.output/"deployment","--output",bench)
    if a.legacy:
        call("labels.py","--legacy",a.legacy,"--integrated",a.integrated,"--output",a.output)
        call("figures.py","--analysis",a.output,"--output",a.output/"figures")
    print("Completed:",a.output)


if __name__ == "__main__":
    main()
