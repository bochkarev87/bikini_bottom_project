"""Write ten ISINs per selected user for a chosen as-of date."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from course import starter
from ranker import PurchaseRanker

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cutoff', required=True)
    p.add_argument('--data-dir', type=Path, default=ROOT/'data/raw/FAR-Trans')
    p.add_argument('--users-file', type=Path, help='One as-of-known customer ID per line')
    p.add_argument('--users', type=int, default=100, help='0 for all warm users')
    p.add_argument('--method', choices=['hybrid','boosted','shallow','deep','blend','refresh','selected'], default='selected')
    p.add_argument('--pool', choices=['full','cbf50'], default='full')
    p.add_argument('--output', type=Path, default=ROOT/'outputs/submission.csv')
    args = p.parse_args()
    if args.users < 0:
        p.error('--users must be nonnegative')
    if not (args.data_dir/'transactions.csv').exists() and args.data_dir == ROOT/'data/raw/FAR-Trans':
        subprocess.run([sys.executable, str(ROOT/'scripts/prepare_data.py')], check=True)
    # A zero-length label window makes the evaluation truth empty.
    assets, profiles, history, _, _, _ = starter.load_data(args.data_dir, args.cutoff, 0)
    users = starter.select_users(profiles, history, 'warm', args.users, args.users_file)
    if not users or len(assets) < 10:
        p.error('No selected users or fewer than ten eligible assets')
    events = starter.scan_recent_events(args.data_dir, args.cutoff, assets)
    hybrid = PurchaseRanker(events, args.cutoff)
    method = args.method
    if method == 'selected':
        evidence = Path(__file__).parent/'evidence_v2'/'summary.json'
        chosen = json.loads(evidence.read_text(encoding='utf8'))['selection']['selected']
        method = 'boosted' if chosen == 'previous' else chosen
    if method == 'boosted':
        from learned import Snapshot, train
        previous, _ = train(args.data_dir, args.cutoff)
        estimators = [previous]
        snapshot = Snapshot(assets, events, args.cutoff, hybrid)
    elif method == 'refresh':
        from refresh import CycleSnapshot, fit_refresh
        fitted, _ = fit_refresh(args.data_dir, args.cutoff)
        estimators = [fitted]
        snapshot = CycleSnapshot(assets, events, args.cutoff, hybrid)
    elif method != 'hybrid':
        from advanced import MarketSnapshot, train_advanced
        names = ('shallow','deep') if method == 'blend' else (method,)
        fitted, _ = train_advanced(args.data_dir, args.cutoff, names)
        estimators = list(fitted.values())
        snapshot = MarketSnapshot(assets, events, args.cutoff, hybrid, args.data_dir)
    features = {i: starter.tokens(v) for i,v in assets.items()}
    pop = starter.popularity_scores(history, assets)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='', delete=False,
                                     dir=args.output.parent) as tmp:
        temp = Path(tmp.name)
    try:
        with temp.open('w', encoding='utf-8', newline='') as f:
            w = csv.writer(f)
            w.writerow(['user_id','rank','ISIN'])
            for uid in users:
                pool = assets
                if args.pool == 'cbf50':
                    cbf = starter.content_scores(history.get(uid, {}), features)
                    pool = starter.order(cbf if any(cbf.values()) else pop)[:50]
                if method != 'hybrid':
                    x = snapshot.features(uid)
                    probabilities = sum(m.predict_proba(x)[:,1] for m in estimators) / len(estimators)
                    scores = dict(zip(snapshot.ids, probabilities))
                else:
                    scores = hybrid.scores(uid)
                ranking = sorted(pool, key=lambda i: (-scores[i], i))[:10]
                starter.validate_ranking(ranking, pool)
                w.writerows((uid, rank, item) for rank,item in enumerate(ranking,1))
        temp.replace(args.output)
    finally:
        temp.unlink(missing_ok=True)
    print(f'{len(users)} users, {len(users)*10} rows written to {args.output}')


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    if os.environ.get('PYTHONHASHSEED') != '0':
        sys.exit(subprocess.call([sys.executable, '-X', 'utf8', __file__, *sys.argv[1:]],
                                 env=dict(os.environ, PYTHONHASHSEED='0')))
    main()
