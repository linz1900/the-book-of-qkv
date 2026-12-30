"""Run the book's examples from isolated working directories.

python verify.py E14 E82 T16 F02
python verify.py --all
The full run with --all can take a long time. See README.md.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent / 'examples'


def commands(folder, include_large):
    key = folder.name
    if key.startswith('F'):
        if (folder / 'checks.py').is_file():
            return [['checks.py']]
        return [[p.relative_to(folder).as_posix()] for p in sorted((folder/'examples').glob('*.py'))]
    if key == 'T34':
        return [['check.py']]
    if key == 'model':
        return [['tiny_transformer.py','--load'],['interventions.py'],['compare_paths.py']]
    args = ['-m','pytest','-p','no:cacheprovider','-q','-rs']
    if key == 'E32' and not include_large:
        args += ['-k','not test_very_long_sequence']
    return [args]


def run(directory, full):
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', MKL_NUM_THREADS='1',
               TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1',
               PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', MPLBACKEND='Agg',
               PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONOPTIMIZE', None)
    env.pop('PYTEST_ADDOPTS', None)
    if directory.name in {'E11','E31','E32'}:
        env['RUN_LARGE']='1'
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)/directory.name
        shutil.copytree(directory, work)
        for args in commands(work, full):
            print(f'[{directory.name}] python',*args,flush=True)
            code = subprocess.run([sys.executable,'-B',*args],cwd=work,env=env).returncode
            if code:
                return False
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ids', nargs='*', help='e.g. E14 E82 F02 T12 T16')
    parser.add_argument('--all', action='store_true', help='run every directory sequentially')
    parser.add_argument('--include-8192',action='store_true',
                        help='E32 dense bias uses 8 GiB before intermediates')
    args=parser.parse_args()
    valid = {p.name:p for p in ROOT.iterdir() if p.is_dir()}
    keys = sorted(valid) if args.all else [('model' if k.upper()=='T12' or k.lower()=='model' else k.upper()) for k in args.ids]
    if not keys or not set(keys)<=set(valid):
        parser.error('Select example IDs, or use --all. For chapters without their own program, select the F numbers listed in the chapter.')
    failures = [k for k in keys if not run(valid[k],args.include_8192)]
    print('Failed directories', failures)
    raise SystemExit(bool(failures))
