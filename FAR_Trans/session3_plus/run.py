"""Score the full eligible universe and an otherwise identical CBF-50 arm."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from course import starter
from ranker import PurchaseRanker

ROOT = Path(__file__).resolve().parents[1]


def evaluate(data, cutoff, count, horizon, out, fitted=None):
    start = perf_counter()
    assets, profiles, history, truth, end, excluded = starter.load_data(data, cutoff, horizon)
    users = starter.select_users(profiles, history, 'warm', count, None)
    if not users or len(assets) < 10:
        raise ValueError("Evaluation requires users and at least ten eligible assets")
    events = starter.scan_recent_events(data, cutoff, assets)
    features = {i: starter.tokens(v) for i, v in assets.items()}
    pop = starter.popularity_scores(history, assets)
    pop10 = starter.order(pop)[:10]
    model = PurchaseRanker(events, cutoff)
    if fitted:
        from learned import Snapshot
        snapshot = Snapshot(assets, events, cutoff, model)
    preparation = perf_counter() - start
    out.mkdir(parents=True, exist_ok=True)
    values = {}
    coverage = dict(cbf50=0, hybrid50=0, positives=0)
    generation_learned = 0.0
    generation = 0.0
    with (out / 'predictions.csv').open('w', newline='', encoding='utf-8') as pf, (out / 'per_user.csv').open('w', newline='', encoding='utf-8') as uf:
        pred, per = csv.writer(pf), csv.writer(uf)
        pred.writerow(['method', 'user_id', 'rank', 'ISIN'])
        per.writerow(['method', 'user_id', 'relevant_count', 'ndcg_at_10'])
        for user in users:
            cbf = starter.content_scores(history[user], features)
            cbf_order = starter.order(cbf if any(cbf.values()) else pop)
            recency = starter.recency_rankings({user: {'eligible_asset_ids': assets}}, pop, events)[user]
            tick = perf_counter()
            scores = model.scores(user)
            order = sorted(assets, key=lambda i: (-scores[i], i))
            generation += perf_counter() - tick
            fixed = sorted(cbf_order[:50], key=lambda i: (-scores[i], i))
            ranks = dict(popularity=pop10, cbf=cbf_order[:10], **recency,
                         recent_demand=sorted(assets, key=lambda i: (-model.demand.get(i, 0), i))[:10],
                         hybrid_cbf50=fixed[:10], hybrid=order[:10])
            if fitted:
                tick = perf_counter()
                probabilities = fitted.predict_proba(snapshot.features(user))[:, 1]
                learned_scores = dict(zip(snapshot.ids, probabilities))
                learned_order = starter.order(learned_scores)
                generation_learned += perf_counter() - tick
                ranks['boosted'] = learned_order[:10]
                ranks['boosted_cbf50'] = sorted(cbf_order[:50], key=lambda i: (-learned_scores[i], i))[:10]
            labels = truth.get(user, set())
            coverage['positives'] += len(labels)
            coverage['cbf50'] += len(labels.intersection(cbf_order[:50]))
            coverage['hybrid50'] += len(labels.intersection(order[:50]))
            for name, ranking in ranks.items():
                starter.validate_ranking(ranking, assets)
                gain = starter.ndcg10(ranking, labels)
                values.setdefault(name, []).append({'relevant_count': len(labels), 'ndcg_at_10': gain})
                per.writerow([name, user, len(labels), gain])
                pred.writerows((name, user, j, item) for j, item in enumerate(ranking, 1))
    metrics = {name: starter.aggregate(v) for name, v in values.items()}
    protocol = dict(cutoff=cutoff, end_exclusive=end, users=users, eligible_assets=sorted(assets),
                    duplicate_policy='exact rows', exclude_negative_transaction_ids=True,
                    repeats_allowed=True, empty_truth='zero', excluded_rows=excluded,
                    source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                   (data / f for f in ('transactions.csv','customer_information.csv','close_prices.csv','asset_information.csv'))})
    serialized = json.dumps(protocol, sort_keys=True).encode()
    starter.json_file(out / 'protocol.json', protocol)
    result = dict(protocol_sha256=hashlib.sha256(serialized).hexdigest(), metrics=metrics,
                  coverage=coverage, preparation_seconds=preparation, hybrid_generation_seconds=generation,
                  boosted_generation_seconds=generation_learned, wall_seconds=perf_counter()-start, python=sys.version)
    starter.json_file(out / 'results.json', result)
    print(cutoff, [(k, round(v['ndcg_at_10'], 4)) for k,v in metrics.items()], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data/raw/FAR-Trans')
    parser.add_argument('--cutoff', default='2021-06-01')
    parser.add_argument('--users', type=int, default=100, help='0 for all warm users')
    parser.add_argument('--horizon-days', type=int, default=30)
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/hybrid')
    parser.add_argument('--suite', action='store_true')
    parser.add_argument('--boosted', action='store_true', help='Train the historical gradient boosting model')
    args = parser.parse_args()
    if args.users < 0 or args.horizon_days < 1:
        parser.error('Invalid cohort or horizon')
    if not (args.data_dir/'transactions.csv').exists() and args.data_dir == ROOT/'data/raw/FAR-Trans':
        subprocess.run([sys.executable, str(ROOT/'scripts/prepare_data.py')], check=True)
    jobs = [('2021-06-01',100), ('2021-01-01',1000), ('2021-04-01',1000),
            ('2021-08-01',1000), ('2021-11-01',1000)] if args.suite else [(args.cutoff,args.users)]
    if args.suite:
        jobs.extend([('2022-02-01',2000), ('2022-05-01',2000), ('2022-08-01',2000)])
    fitted = None
    if args.boosted:
        from learned import train
        tick = perf_counter()
        fitted, info = train(args.data_dir, min(c for c, _ in jobs))
        args.output.mkdir(parents=True, exist_ok=True)
        info['training_seconds'] = perf_counter() - tick
        starter.json_file(args.output/'training.json', info)
    for cutoff, n in jobs:
        evaluate(args.data_dir, cutoff, n, args.horizon_days, args.output/f'{cutoff}_{n}', fitted)


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    if os.environ.get('PYTHONHASHSEED') != '0':
        sys.exit(subprocess.call([sys.executable, '-X', 'utf8', __file__, *sys.argv[1:]],
                                 env=dict(os.environ, PYTHONHASHSEED='0')))
    main()
