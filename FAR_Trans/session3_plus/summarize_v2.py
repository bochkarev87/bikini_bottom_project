"""Collect fold metrics and paired customer-cluster bootstrap uncertainty."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from math import log2
from pathlib import Path
from statistics import mean

import numpy as np

from compare import DEVELOPMENT, HOLDOUT, ROOT, TEACHING
from course import starter


def compare_users(root, windows, winner, rival, draws=4000):
    # Every holdout month has the same sample size. Sample customer IDs jointly
    # across months so repeated appearances receive the same replicate weight.
    totals = defaultdict(lambda: np.zeros(2))
    for day, n in windows:
        scores = defaultdict(dict)
        for name in ('per_user.csv', 'refresh_per_user.csv'):
            with (root / f'{day}_{n}' / name).open(encoding='utf8') as f:
                for row in csv.DictReader(f):
                    if row['method'] in (winner, rival):
                        scores[row['user_id']][row['method']] = float(row['ndcg_at_10'])
        if len(scores) != n:
            raise ValueError(f'Incomplete paired records for {day}')
        for uid, pair in scores.items():
            totals[uid] += (pair[winner] - pair[rival], 1)
    records = np.array([totals[u] for u in sorted(totals)])
    rng = np.random.default_rng(104)
    samples = []
    for _ in range(draws):
        delta, count = records[rng.integers(len(records), size=len(records))].sum(axis=0)
        samples.append(delta / count)
    delta, count = records.sum(axis=0)
    return dict(mean_difference=delta/count, interval95=np.quantile(samples,[.025,.975]).tolist(),
                distinct_customers=len(totals), customer_windows=int(count), resamples=draws, seed=104)


def teaching_check(root, data, winner):
    day,n = TEACHING[0]
    assets,profiles,hist,truth,end,_ = starter.load_data(data,day,30)
    users = starter.select_users(profiles,hist,'warm',n,None)
    predictions = defaultdict(list)
    filename = 'refresh_predictions.csv' if winner=='refresh' else 'predictions.csv'
    with (root / f'{day}_{n}' / filename).open(encoding='utf8') as f:
        for row in csv.DictReader(f):
            if row['method'] == winner:
                predictions[row['user_id']].append(row['ISIN'])
    if set(predictions)!=set(users):
        raise ValueError('Teaching cohort mismatch')
    cases,empty,missed = {},0,0
    cbf_hits, total_labels, pool_oracle = 0,0,0.0
    features = {i: starter.tokens(asset) for i,asset in assets.items()}
    popularity = starter.popularity_scores(hist,assets)
    for user in users:
        ids = predictions[user]
        starter.validate_ranking(ids, assets)
        positives = truth.get(user,set())
        if not positives:
            empty += 1
            continue
        content = starter.content_scores(hist[user],features)
        pool = starter.order(content if any(content.values()) else popularity)[:50]
        reachable = len(positives.intersection(pool))
        cbf_hits += reachable
        total_labels += len(positives)
        pool_oracle += starter.ndcg10([i for i in pool if i in positives][:10],positives)
        hits = [rank for rank,i in enumerate(ids,1) if i in positives]
        dcg = sum(1/log2(r+1) for r in hits)
        ideal = sum(1/log2(r+1) for r in range(1,min(10,len(positives))+1))
        kind = 'hit' if hits else 'miss'
        missed += int(not hits)
        cases.setdefault(kind,dict(user_id=user, top10=ids, truth=sorted(positives),
                                   hit_ranks=hits, positives_in_cbf50=reachable, dcg=dcg, idcg=ideal, ndcg=dcg/ideal))
    return dict(eligible_items=len(assets), all_users=len(users), empty=empty,
                buyers_missed=missed,buyers_hit=n-empty-missed, examples=cases,
                future_pairs=total_labels, cbf50_reachable_pairs=cbf_hits,
                full_oracle=(n-empty)/n, cbf50_oracle=pool_oracle/n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data/raw/FAR-Trans')
    parser.add_argument('--runs',type=Path,default=ROOT/'outputs/comparison_v2')
    parser.add_argument('--output',type=Path,default=ROOT/'session3_plus/evidence_v2')
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    selection=json.loads((args.runs/'final_selection.json').read_text())
    chosen=selection['selected']
    folds={}
    for phase,windows in [('development',DEVELOPMENT),('teaching',TEACHING),('holdout',HOLDOUT)]:
        folds[phase]={}
        for d,n in windows:
            folder=args.runs/f'{d}_{n}'
            fold=json.loads((folder/'results.json').read_text())
            fold.update(json.loads((folder/'refresh_results.json').read_text()))
            if 'selected_cbf50' in fold:
                fold['fixed_history_selected_cbf50']=fold['selected_cbf50']
            if chosen=='refresh':
                fold['selected_cbf50']=fold['refresh_cbf50']
            folds[phase][d]=fold
    for day,n in DEVELOPMENT+TEACHING+HOLDOUT:
        folder=args.runs/f'{day}_{n}'
        with (folder/'per_user.csv').open(encoding='utf8') as f:
            previous=[(r['user_id'],r['positives']) for r in csv.DictReader(f) if r['method']=='previous']
        with (folder/'refresh_per_user.csv').open(encoding='utf8') as f:
            updated=[(r['user_id'],r['positives']) for r in csv.DictReader(f) if r['method']=='refresh']
        if previous != updated or len(previous)!=n or len(set(i for i,_ in updated))!=n:
            raise ValueError(f'Unmatched evaluation cohort at {day}')
    holdout_means={k:mean(m[k]['ndcg_at_10'] for m in folds['holdout'].values())
                   for k in next(iter(folds['holdout'].values()))}
    controls=['popularity','cbf','latest_buy','latest_buy_or_sell']
    reference=max(controls,key=holdout_means.get)
    summary=dict(selection=selection,folds=folds,holdout_means=holdout_means,
                 paired_vs_previous=compare_users(args.runs,HOLDOUT,chosen,'previous'),
                 strongest_course_control=reference,
                 paired_vs_best_control=compare_users(args.runs,HOLDOUT,chosen,reference),
                 teaching_check=teaching_check(args.runs,args.data_dir,chosen))
    fixed_choice=selection['fixed_history']['selected']
    summary['paired_fixed_history_vs_previous']=compare_users(args.runs,HOLDOUT,fixed_choice,'previous')
    summary['paired_fixed_history_vs_selected']=compare_users(args.runs,HOLDOUT,fixed_choice,chosen)
    summary['refresh_timings']={d:json.loads((args.runs/f'{d}_{n}'/'refresh_timings.json').read_text())
                                for d,n in DEVELOPMENT+TEACHING+HOLDOUT}
    starter.json_file(args.output/'summary.json',summary)
    settings={'horizon_days':30,'repeat_allowed':True,'empty_truth':'zero','seed_hash':'42:',
              'metric':'binary macro nDCG@10','training':'Fixed candidates: 2020. Refresh: six pre-anchor quarters as listed in summary.','development':DEVELOPMENT,
              'holdout':HOLDOUT,'teaching':TEACHING,
              'input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                              [args.data_dir/name for name in ('transactions.csv','asset_information.csv',
                                                               'customer_information.csv','close_prices.csv')]},
              'starter_sha256':hashlib.sha256(Path(starter.__file__).read_bytes()).hexdigest()}
    settings['cohorts']={}
    for d,n in DEVELOPMENT+TEACHING+HOLDOUT:
        path=args.runs/f'{d}_{n}'/'per_user.csv'
        with path.open(encoding='utf8') as f:
            uids=[r['user_id'] for r in csv.DictReader(f) if r['method']=='previous']
        settings['cohorts'][d]=dict(count=len(uids),ordered_users_sha256=hashlib.sha256(
            '\n'.join(uids).encode()).hexdigest())
    settings['protocol_sha256']=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
    starter.json_file(args.output/'protocol.json',settings)


if __name__=='__main__':
    main()
