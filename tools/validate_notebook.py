"""Execute the pipeline notebooks in order in their local kernel.

Runs cleaning/01, 02, 03 and the evaluation notebooks (or only the paths given),
each from its own folder, as a person opening it in Jupyter would. Executed
copies go to artifacts/validation/, which Git ignores.
"""
from pathlib import Path
import os
import sys
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
artifacts = root / 'artifacts/validation'
artifacts.mkdir(parents=True, exist_ok=True)
os.environ['JUPYTER_PATH'] = str(root / '.venv/share/jupyter')
os.environ['IPYTHONDIR'] = str(artifacts / 'ipython')
os.environ['JUPYTER_RUNTIME_DIR'] = str(artifacts / 'runtime')

sources = ([Path(a).resolve() for a in sys.argv[1:]] if len(sys.argv) > 1 else
           sorted(p for folder in ['cleaning', 'evaluation'] for p in (root / folder).glob('[0-9][0-9]_*.ipynb')))
for source in sources:
    notebook = nbformat.read(source, as_version=4)
    client = NotebookClient(notebook, timeout=1800, kernel_name='steam-bundles',
                            resources={'metadata': {'path': str(source.parent)}})
    print(f'Executing {source.relative_to(root)} ...', flush=True)
    try:
        client.execute()
    finally:
        nbformat.write(notebook, artifacts / f'{source.parent.name}__{source.stem}.executed.ipynb')
print('All notebook cells executed successfully.')
