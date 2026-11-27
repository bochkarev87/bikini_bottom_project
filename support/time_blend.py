"""Time the June ensemble fit, preparation and ranking and verify each exported row."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / 'FAR_Trans'
sys.path.insert(0, str(PROJECT / 'session3_plus'))


def main():
    from advanced import MarketSnapshot, train_advanced
    from course import starter
    from ranker import PurchaseRanker
    data = PROJECT / 'data/raw/FAR-Trans'
    if not (data / 'transactions.csv').exists():
        subprocess.run([sys.executable, str(PROJECT / 'scripts/prepare_data.py')], check=True)
    day = '2021-06-01'
    start = perf_counter()
    fitted, info = train_advanced(data, day, ('shallow','deep'))
    fit_seconds = perf_counter() - start
    start = perf_counter()
    assets, profiles, history, _, _, _ = starter.load_data(data, day, 0)
    users = starter.select_users(profiles,history,'warm',100,None)
    events = starter.scan_recent_events(data,day,assets)
    snap = MarketSnapshot(assets,events,day,PurchaseRanker(events,day),data)
    setup_seconds = perf_counter() - start
    rows = []
    start = perf_counter()
    for user in users:
        x = snap.features(user)
        scores = (fitted['shallow'].predict_proba(x)[:,1]+fitted['deep'].predict_proba(x)[:,1])/2
        ranking = starter.order(dict(zip(snap.ids,scores)))[:10]
        rows.extend((user,str(j),isin) for j,isin in enumerate(ranking,1))
    generate_seconds = perf_counter() - start
    with (PROJECT/'session3_plus/evidence_v2/june_blend_predictions.csv').open(encoding='utf8') as f:
        expected = [(r['user_id'],r['rank'],r['ISIN']) for r in csv.DictReader(f)]
    if rows != expected:
        raise ValueError('Rankings differ from the saved ensemble export')
    print(json.dumps(dict(model='blend', matched_rows=len(rows),fit_with_training_data_seconds=fit_seconds,
                          evaluation_preparation_seconds=setup_seconds, ranking_seconds=generate_seconds,**info),indent=2))


if __name__ == '__main__':
    overrides = dict(PYTHONHASHSEED='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    if any(os.environ.get(k)!=v for k,v in overrides.items()):
        sys.exit(subprocess.call([sys.executable,__file__],env=dict(os.environ,**overrides)))
    main()
