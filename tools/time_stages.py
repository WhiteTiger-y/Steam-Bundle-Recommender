"""Run pipeline stages one after another and record how long each one takes.

    python tools/time_stages.py                        # every stage below, in a new run folder
    python tools/time_stages.py models/07_bundles ...  # only these, in the run named by STEAM_RUN_ID

Each stage runs as its own Python process, so a time includes starting Spark and
writing the outputs: what a person waits for. Times go to
`<run>/reports/stage_runtimes.json`, which `python -m app.export` reads for the
app's Insights page. Timing a stage again replaces its entry.

Step 1 starts a new run folder; cleaning steps clear later outputs, so never
point STEAM_RUN_ID at the frozen run when timing cleaning. `models/06_final_test`
is left out on purpose: the test games are scored once, not once per timing.
"""
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FILE = 'stage_runtimes.json'
STAGES = ('cleaning/01_load_sources', 'cleaning/02_game_cleaning', 'cleaning/03_user_cleaning',
          'evaluation/01_popularity_baselines', 'models/01_als', 'models/02_als_cold_start', 'models/03_gem_boost',
          'models/04_blend', 'models/05_recommendations', 'models/07_bundles', 'models/08_bundle_rules',
          'models/09_player_segments', 'models/10_beyond_accuracy')


def record(run_dir, stage, seconds, settings):
    """Add or replace one stage in the run's runtime file; stages stay in pipeline order."""
    path = Path(run_dir) / 'reports' / FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {'stages': []}
    entry = {'stage': stage, 'seconds': round(seconds, 1), **settings}
    rows = [r for r in saved['stages'] if r['stage'] != stage] + [entry]
    rows.sort(key=lambda r: STAGES.index(r['stage']) if r['stage'] in STAGES else len(STAGES))
    path.write_text(json.dumps({'stages': rows}, indent=2), encoding='utf-8')
    return path


def main(argv=None):
    from cleaning.common import load_config
    stages = [s.removesuffix('.py') for s in (sys.argv[1:] if argv is None else argv)]
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        sys.exit(f'Unknown stages {unknown}; choose from: {", ".join(STAGES)}')
    if not stages:
        stages = [s for s in STAGES if (ROOT / f'{s}.py').is_file()]
    config = load_config(ROOT)
    output = Path(config['output_dir'])
    settings = {'mode': config['mode'], 'spark_master': config['spark_master'],
                'driver_memory': config['driver_memory'],
                'machine': f'{platform.system()} {platform.machine()}, {os.cpu_count()} cores'}
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONUNBUFFERED='1')
    run_id = config.get('run_id')
    for stage in stages:
        if stage == STAGES[0]:
            env.pop('STEAM_RUN_ID', None)
            before = {p.name for p in output.glob('*')} if output.is_dir() else set()
        elif not run_id:
            sys.exit('Set STEAM_RUN_ID to the run to time, or start from cleaning/01_load_sources')
        else:
            env['STEAM_RUN_ID'] = run_id
        note = None
        if stage == 'models/07_bundles' and any((output / run_id / 'models' / 'bundle_rules').glob('*.parquet')):
            note = 'Reused the saved co-play rules: FP-Growth mining is not in the time'
        print(f'== {stage}', flush=True)
        started = time.perf_counter()
        subprocess.run([sys.executable, f'{stage}.py'], cwd=ROOT, env=env, check=True)
        seconds = time.perf_counter() - started
        if stage == STAGES[0]:
            new = sorted({p.name for p in output.glob('*')} - before)
            if len(new) != 1:
                sys.exit(f'Expected one new run folder in {output}, found {new}')
            run_id = new[0]
        finished = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        path = record(output / run_id, stage, seconds, {**settings, 'run_id': run_id, 'finished_at': finished, 'note': note})
        print(f'== {stage}: {seconds:.0f}s -> {path}', flush=True)


if __name__ == '__main__':
    main()
