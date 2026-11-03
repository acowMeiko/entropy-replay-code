"""只读语法和help轻量化验收；不复制到项目。"""
import ast
import json
from pathlib import Path
import subprocess
import sys

root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).parent
files=[*root.joinpath('entropy_replay').glob('*.py'),*root.joinpath('scripts').glob('*.py')]
for file in files:ast.parse(file.read_text('utf-8'),filename=str(file))
scripts=('diagnose_entropy_replay.py','prepare_entropy_edcr_probes.py','run_entropy_edcr_suite.py',
         'evaluate_entropy_edcr.py','evaluate_stage2_checkpoint_sweep.py',
         'smoke_stage2_checkpoint_workers.py','review_entropy_edcr_pilot.py')
for file in scripts:
    result=subprocess.run([sys.executable,str(root/'scripts'/file),'--help'],capture_output=True,text=True)
    if result.returncode!=0:raise RuntimeError(result.stderr)
code='''import sys\nsys.path.insert(0,sys.argv[1])\nfrom entropy_replay.train import parser\ntry: parser().parse_args(["--help"])\nexcept SystemExit as e: assert e.code==0\nassert not ({"torch","ray","vllm","transformers","wandb"}&set(sys.modules))\n'''
subprocess.run([sys.executable,'-c',code,str(root)],check=True,capture_output=True)
print(json.dumps({'python_syntax_files':len(files),'help_entries':len(scripts)+1,'training_help_gpu_imports':False}))
