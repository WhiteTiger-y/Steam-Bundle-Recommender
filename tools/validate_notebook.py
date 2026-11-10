"""Execute the notebook in its local kernel; keep execution artifacts out of Git."""
from pathlib import Path
import os
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
artifacts = root / 'artifacts/validation'
artifacts.mkdir(parents=True, exist_ok=True)
os.environ['JUPYTER_PATH'] = str(root / '.venv/share/jupyter')
os.environ['IPYTHONDIR'] = str(artifacts / 'ipython')
os.environ['JUPYTER_RUNTIME_DIR'] = str(artifacts / 'runtime')
source = root / 'notebooks/01_v1_data_cleaning.ipynb'
notebook = nbformat.read(source, as_version=4)
client = NotebookClient(notebook, timeout=600, kernel_name='steam-bundles',
                        resources={'metadata': {'path': str(root)}})
try:
    client.execute()
finally:
    nbformat.write(notebook, artifacts / '01_v1_data_cleaning.executed.ipynb')
print('All notebook cells executed successfully.')
