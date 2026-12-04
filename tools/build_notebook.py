"""Rebuild every notebook from its readable Python percent-format source.

Sources are the numbered files in cleaning/ and evaluation/ (for example
cleaning/02_game_cleaning.py -> cleaning/02_game_cleaning.ipynb). Pass paths to
build only some of them.
"""
from pathlib import Path
import re
import sys
import textwrap
import nbformat

root = Path(__file__).resolve().parents[1]


def notebook_sources(args=()):
    if args:
        return [Path(a).resolve() for a in args]
    return sorted(p for folder in ['cleaning', 'evaluation'] for p in (root / folder).glob('[0-9][0-9]_*.py'))


def build(source):
    parts = re.split(r'^# %%([^\n]*)\n', source.read_text(), flags=re.MULTILINE)
    cells = []
    for marker, body in zip(parts[1::2], parts[2::2]):
        if '[markdown]' in marker:
            text = '\n'.join(line[2:] if line.startswith('# ') else line[1:] if line.startswith('#') else line
                             for line in body.strip().splitlines())
            cells.append(nbformat.v4.new_markdown_cell(text))
        else:
            code = body.strip()
            if code.startswith('if __name__ == "__main__":\n'):
                code = textwrap.dedent(code.split('\n', 1)[1])
            cells.append(nbformat.v4.new_code_cell(code))
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Steam Bundles (.venv)', 'language': 'python', 'name': 'steam-bundles'},
        'language_info': {'name': 'python', 'version': '3.12'},
    })
    nbformat.validate(notebook)
    target = source.with_suffix('.ipynb')
    nbformat.write(notebook, target)
    print(f'Built {target.relative_to(root)}: {len(cells)} cells')


if __name__ == '__main__':
    for path in notebook_sources(sys.argv[1:]):
        build(path)
