#!/usr/bin/env python3
"""Run reproducibility tasks in isolated copies of the delivered snapshot."""
from pathlib import Path
import argparse, ast, hashlib, json, os, shutil, subprocess, sys, time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
def steps(folder, commands):
    return [(folder, command.split()) for command in commands]

TASKS = {
 'components': steps('components', ['validate_components.py']),
 'original': steps('input/sixth_order_selection', ['experiment.py predict','experiment.py validate','verify_precision.py','report.py']),
 'robustness': steps('output/shock_robustness', ['constrained_probe.py','phase_probe.py','generate_bases.py','spectra.py','precision_audit.py','check_mp_bases.py','analyze.py','make_report.py']),
 'value': steps('output/sixth_order_value', ['benchmark.py validate','reference.py','benchmark.py time','crossover.py','analyze.py','make_report.py']),
 'guard': steps('output/prediction_guard', ['experiment.py','build_report.py']),
 'base_precision': steps('output/base_precision', ['validate_solvers.py','run_suite.py --force','analyze.py','build_report.py']),
 'paper_formula': steps('.', ['paper/section3/audit.py']),
 'paper_linear': steps('.', ['paper/section4/audit_linear.py']),
 'paper_stencils': steps('.', ['paper/section5/paired_stencils.py']),
 'paper_figures': steps('.', ['paper/section5/make_figures.py','paper/section6/make_figures.py']),
 'audit': steps('output/sixth_order_value',['analyze.py']) + steps('output/shock_robustness',['analyze.py']) + steps('output/base_precision',['analyze.py']),
 'smoke': steps('components',['validate_components.py']) + steps('output/base_precision',['validate_solvers.py']) + steps('output/sixth_order_value',['benchmark.py validate','analyze.py']) + steps('output/prediction_guard',['guarded_select.py --case M10_reference --budget 5e-7','guarded_select.py --mode preview --case M6_reference --divisor 32'])
}
TASKS['all'] = sum((TASKS[k] for k in ['components','original','robustness','value','guard','base_precision','paper_formula','paper_linear','paper_stencils','paper_figures']),[])

def check():
    manifest=json.loads((ROOT/'MANIFEST.json').read_text(encoding='utf-8'))
    errors=[]
    for row in manifest['files']:
        p=ROOT/row['path']
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:
            errors.append(row['path'])
        elif p.suffix=='.py':
            try: ast.parse(p.read_text(encoding='utf-8'),filename=str(p))
            except (SyntaxError,UnicodeDecodeError) as exc: errors.append(str(exc))
    print(json.dumps({'checked_files':len(manifest['files']),'errors':errors},ensure_ascii=False,indent=2))
    return 1 if errors else 0

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--list',action='store_true');g.add_argument('--check',action='store_true')
    g.add_argument('--task',choices=TASKS)
    ap.add_argument('--run-dir',type=Path,help='New output directory; must not already exist')
    a=ap.parse_args()
    if a.list:
        for name,commands in TASKS.items():
            print(name)
            for folder,argv in commands: print('  ['+folder+'] python '+' '.join(argv))
        return 0
    if a.check:return check()
    run=(a.run_dir or ROOT/'runs'/(a.task+'-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))).resolve()
    if run.exists():ap.error('Run directory already exists; choose a new directory.')
    # Never place output inside the archived inputs or numerical modules.
    for directory in ['input','output','components','paper']:
        protected=ROOT/directory
        if run==protected or protected in run.parents:ap.error('Run directory overlaps the source snapshot.')
    run.mkdir(parents=True)
    for directory in ['input','output','components','paper']:
        shutil.copytree(ROOT/directory,run/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    logs=run/'logs';logs.mkdir()
    env=os.environ.copy()
    env.update({k:'1' for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']})
    env.update(PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg')
    records=[]
    print('Run directory:',run,flush=True)
    for index,(folder,argv) in enumerate(TASKS[a.task],1):
        log=logs/f'{index:02d}_{Path(argv[0]).stem}.log'
        print(f'[{index}/{len(TASKS[a.task])}] {folder}: '+ ' '.join(argv),flush=True)
        start=time.perf_counter()
        with log.open('w',encoding='utf-8') as f:
            result=subprocess.run([sys.executable,*argv],cwd=run/folder,env=env,stdout=f,stderr=subprocess.STDOUT)
        records.append({'cwd':folder,'argv':argv,'returncode':result.returncode,'elapsed_s':time.perf_counter()-start,'log':str(log.relative_to(run))})
        (run/'run_record.json').write_text(json.dumps({'task':a.task,'steps':records,'complete':index==len(TASKS[a.task]) and result.returncode==0},indent=2),encoding='utf-8')
        if result.returncode:
            print('FAILED; inspect',log,file=sys.stderr);return result.returncode
    print('Completed:',run,flush=True)
    return 0

if __name__=='__main__':raise SystemExit(main())
