"""Shared helpers for the exploratory notebooks in this folder.

Each notebook visualizes one raw ``data/*.json.gz`` file. The raw files are
read in place and never modified. Slow full-file scans are cached as pickles
under ``data/cache/`` (ignored by Git); delete a cache file to rebuild it.
"""
import ast
import gzip
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def project_root(start=None):
    start = Path(start or Path.cwd()).resolve()
    for path in [start, *start.parents]:
        if (path / 'eda/raw_files/steam_eda.py').exists():
            return path
    raise FileNotFoundError('Open this notebook from inside the Steam-Bundle-Recommender project.')


ROOT = project_root(Path(__file__).parent)
DATA_DIR = ROOT / 'data'
CACHE_DIR = DATA_DIR / 'cache'

# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def iter_records(name, limit=None, progress_every=None):
    """Yield one dict per line of ``data/<name>``.

    The files hold Python dict literals rather than strict JSON, so each line
    is tried as JSON first and then parsed with ``ast.literal_eval`` (never
    ``eval``). Lines that fail to parse are counted in ``iter_records.skipped``.
    """
    iter_records.skipped = 0
    started = time.time()
    with gzip.open(DATA_DIR / name, 'rt', encoding='utf-8', errors='replace') as handle:
        for number, line in enumerate(handle):
            if limit is not None and number >= limit:
                break
            if progress_every and number and number % progress_every == 0:
                print(f'  {number:,} records ({time.time() - started:.0f}s)', flush=True)
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                try:
                    record = ast.literal_eval(line)
                except (ValueError, SyntaxError, MemoryError, RecursionError):
                    iter_records.skipped += 1
                    continue
            if isinstance(record, dict):
                yield record
            else:
                iter_records.skipped += 1


iter_records.skipped = 0


def cached(key, build, refresh=False):
    """Return ``build()``, stored as a pickle in ``data/cache/<key>.pkl``."""
    path = CACHE_DIR / f'{key}.pkl'
    if path.exists() and not refresh:
        print(f'Loaded cache {path.relative_to(ROOT)}')
        return pd.read_pickle(path)
    started = time.time()
    result = build()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(result, path)
    print(f'Built in {time.time() - started:.0f}s and cached to {path.relative_to(ROOT)}')
    return result


def completeness(df):
    """Share of rows where each column has a usable (non-null, non-empty) value."""
    def filled(column):
        return column.map(lambda v: v is not None and v == v and v != '' and v != []).mean()
    return df.apply(filled).sort_values()

# ---------------------------------------------------------------------------
# Plot style
# ---------------------------------------------------------------------------

SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK_2 = '#52514e'
MUTED = '#898781'
GRID = '#e1e0d9'
AXIS = '#c3c2b7'

BLUE = '#2a78d6'      # default series colour
ORANGE = '#eb6834'    # second series
AQUA = '#1baf7a'      # third series
SERIES = [BLUE, ORANGE, AQUA]
BLUE_RAMP = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']


def apply_style():
    plt.rcParams.update({
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
        'figure.dpi': 110, 'figure.figsize': (9, 4.5),
        'font.family': 'sans-serif', 'font.sans-serif': ['Segoe UI', 'DejaVu Sans', 'Arial'],
        'font.size': 10, 'text.color': INK,
        'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.titlepad': 12,
        'axes.labelsize': 10, 'axes.labelcolor': INK_2, 'axes.edgecolor': AXIS, 'axes.linewidth': 0.8,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
        'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.labelcolor': INK_2, 'ytick.labelcolor': INK_2,
        'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'lines.linewidth': 2, 'legend.frameon': False,
        'axes.prop_cycle': plt.cycler(color=SERIES),
    })
    pd.options.display.float_format = '{:,.2f}'.format


def compact(value, _position=None):
    """1500 -> 1.5K, 2000000 -> 2M."""
    for size, suffix in [(1e9, 'B'), (1e6, 'M'), (1e3, 'K')]:
        if abs(value) >= size:
            return f'{value / size:.1f}'.rstrip('0').rstrip('.') + suffix
    return f'{value:,.0f}' if float(value).is_integer() else f'{value:,.2f}'.rstrip('0').rstrip('.')


COMPACT = FuncFormatter(compact)
PERCENT = FuncFormatter(lambda value, _position=None: f'{value:.0%}')


def short(text, width=38):
    text = str(text)
    return text if len(text) <= width else text[:width - 1] + '…'


def barh(series, title, xlabel, ax=None, color=BLUE, fmt=compact, width=38):
    """Horizontal bars for a ranked Series (index = label); largest on top, values labelled."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, max(2.2, 0.32 * len(series) + 1.2)))
    series = series.iloc[::-1]
    bars = ax.barh([short(label, width) for label in series.index], series.to_numpy(), color=color, height=0.72)
    ax.bar_label(bars, labels=[fmt(v) for v in series.to_numpy()], padding=4, color=INK_2, fontsize=9)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(axis='y', visible=False)
    ax.margins(x=0.12, y=0.02)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _position=None: fmt(value)))
    return ax


def hist(values, title, xlabel, ax=None, bins=40, log_x=False, color=BLUE, ylabel='Count', clip=None):
    """Histogram. ``log_x`` uses log-spaced bins (positive values only); ``clip`` caps the x range."""
    if ax is None:
        _, ax = plt.subplots()
    values = np.asarray(values, dtype='float64')
    values = values[np.isfinite(values)]
    if log_x:
        values = values[values > 0]
        if len(values):
            bins = np.logspace(np.log10(values.min()), np.log10(values.max()), bins + 1)
            ax.set_xscale('log')
    elif clip is not None:
        values = values[values <= clip]
    ax.hist(values, bins=bins, color=color, edgecolor=SURFACE, linewidth=0.6)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis='x', visible=False)
    ax.xaxis.set_major_formatter(COMPACT)
    ax.yaxis.set_major_formatter(COMPACT)
    return ax


def median_line(ax, values, unit='', fmt=compact):
    """Mark the median of ``values`` on a histogram."""
    values = np.asarray(values, dtype='float64')
    values = values[np.isfinite(values)]
    if not len(values):
        return
    median = float(np.median(values))
    ax.axvline(median, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate(f'median {fmt(median)}{unit}', xy=(median, 1), xycoords=('data', 'axes fraction'),
                xytext=(5, -4), textcoords='offset points', va='top', color=INK_2, fontsize=9)


def rank_plot(counts, title, xlabel, ylabel, ax=None):
    """Long-tail view: sorted counts against rank on log-log axes."""
    if ax is None:
        _, ax = plt.subplots()
    ordered = np.sort(np.asarray(counts, dtype='float64'))[::-1]
    ordered = ordered[ordered > 0]
    ax.plot(np.arange(1, len(ordered) + 1), ordered, color=BLUE)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.xaxis.set_major_formatter(COMPACT)
    ax.yaxis.set_major_formatter(COMPACT)
    return ax


def game_names():
    """app id -> name from steam_games.json.gz, for labelling ids in the review files."""
    def build():
        names = {}
        for record in iter_records('steam_games.json.gz'):
            name = record.get('app_name') or record.get('title')
            if record.get('id') and name:
                names[str(record['id'])] = name
        return names
    return cached('game_names', build)
