"""Validate the training course and execute lessons in separate Jupyter kernels."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
import importlib.metadata
import nbformat

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--static', action='store_true', help='Only validate notebook structure and Python syntax.')
    parser.add_argument('--all', action='store_true', help='Include optional-dependency and input-dependent lessons.')
    parser.add_argument('--only', nargs='+', help='Lesson numbers, e.g. 01 02 03.')
    parser.add_argument('--kernel', default='python3', help='Jupyter kernel name in your environment.')
    parser.add_argument('--timeout', type=int, default=300, help='Timeout in seconds for each cell.')
    args = parser.parse_args()
    catalog = json.loads((ROOT/'catalog.json').read_text(encoding='utf-8'))
    ids = {str(int(i)).zfill(2) for i in args.only} if args.only else None
    if ids and not ids <= {l['id'] for l in catalog}:
        parser.error('Unknown lesson number.')
    if not args.static:
        from nbclient import NotebookClient
        from jupyter_client.kernelspec import KernelSpecManager
        KernelSpecManager().get_kernel_spec(args.kernel)
    versions = {}
    for package in ['topologicpy','nbformat','nbclient','numpy','scipy','openstudio','torch','torch-geometric','rdflib']:
        try: versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: versions[package] = None
    records = []
    for lesson in catalog:
        if ids and lesson['id'] not in ids: continue
        source = ROOT/lesson['path']
        record = {'id':lesson['id'],'path':lesson['path'],'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'status':'pending'}
        started = time.perf_counter()
        try:
            notebook = nbformat.read(source, as_version=4)
            nbformat.validate(notebook)
            for i, cell in enumerate(notebook.cells, 1):
                if cell.cell_type == 'code': compile(cell.source, f'{source.name}:cell {i}', 'exec')
            if args.static:
                record['status'] = 'static_pass'
            elif not (args.all or ids) and lesson['deps'] != 'Core':
                record.update(status='skipped', reason='Optional dependency or external input; use --all or --only.')
            elif lesson['id'] == '30' and not (ROOT/'data/building.ifc').is_file():
                record.update(status='skipped', reason='Missing data/building.ifc.')
            else:
                with tempfile.TemporaryDirectory(prefix='tpy-training-') as temp:
                    working = Path(temp)
                    shutil.copytree(ROOT/'data', working/'data')
                    client = NotebookClient(notebook, timeout=args.timeout, kernel_name=args.kernel, resources={'metadata':{'path':str(working)}}, allow_errors=False)
                    client.execute()
                if lesson['id'] == '36':
                    record.update(status='partial_pass', reason='Offline configuration executed; live API request intentionally disabled.')
                else:
                    record['status'] = 'pass'
        except Exception as exc:
            record.update(status='fail', error=str(exc))
        record['seconds'] = round(time.perf_counter()-started, 3)
        records.append(record)
        print(f"{lesson['id']} {record['status']}: {lesson['title']}", flush=True)
    report={'mode':'static' if args.static else 'execution','python':sys.version,'packages':versions,'kernel':args.kernel,'records':records}
    path = ROOT/'verification.json'
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    counts = {status: sum(r['status']==status for r in records) for status in sorted({r['status'] for r in records})}
    print(counts, '\nReport:',path)
    return int(any(r['status']=='fail' for r in records))

if __name__ == '__main__':
    raise SystemExit(main())
