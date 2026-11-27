"""Paired model selection and evaluation. All dates are development data."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import subprocess
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT = [('2021-01-01',1000),('2021-04-01',1000),('2021-08-01',1000),('2021-11-01',1000),
               ('2022-02-01',2000),('2022-05-01',2000),('2022-08-01',2000)]
TEACHING = [('2021-06-01',100)]
HOLDOUT = [(d,2000) for d in ('2022-09-01','2022-10-01','2022-11-01')]


def measure(data, day, n, old, models, out, chosen=None):
    from course import starter
    from ranker import PurchaseRanker
    from learned import Snapshot
    from advanced import MarketSnapshot
    assets, profiles, hist, truth, end, _ = starter.load_data(data, day, 30)
    events = starter.scan_recent_events(data, day, assets)
    h = PurchaseRanker(events, day)
    snap = MarketSnapshot(assets, events, day, h, data)
    base = Snapshot(assets, events, day, h)
    users = starter.select_users(profiles,hist,'warm',n,None)
    pop = starter.popularity_scores(hist,assets)
    features = {i:starter.tokens(a) for i,a in assets.items()}
    values = {}
    folder = out/f'{day}_{n}'
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'per_user.csv').open('w',newline='',encoding='utf8') as uf, (folder/'predictions.csv').open('w',newline='',encoding='utf8') as pf:
        per,pred = csv.writer(uf),csv.writer(pf)
        per.writerow(['user_id','method','positives','ndcg_at_10'])
        pred.writerow(['user_id','method','rank','ISIN'])
        for uid in users:
            recent = starter.recency_rankings({uid:{'eligible_asset_ids':assets}},pop,events)[uid]
            content = starter.content_scores(hist[uid],features)
            pool = starter.order(content if any(content.values()) else pop)[:50]
            x = snap.features(uid)
            scores = {k:m.predict_proba(x)[:,1] for k,m in models.items()}
            if 'shallow' in scores and 'deep' in scores:
                scores['blend'] = (scores['shallow']+scores['deep'])/2
            scores['previous'] = old.predict_proba(base.features(uid))[:,1]
            ranks = dict(**recent,cbf=pool[:10],popularity=starter.order(pop)[:10])
            for name,s in scores.items():
                if chosen and name not in (chosen,'previous'):
                    continue
                mapping = dict(zip(snap.ids,s))
                ranks[name] = starter.order(mapping)[:10]
                if chosen and name==chosen:
                    ranks['selected_cbf50'] = sorted(pool,key=lambda i:(-mapping[i],i))[:10]
            labels = truth.get(uid,set())
            for name,ranking in ranks.items():
                starter.validate_ranking(ranking,assets)
                gain = starter.ndcg10(ranking,labels)
                values.setdefault(name,[]).append({'relevant_count':len(labels),'ndcg_at_10':gain})
                per.writerow([uid,name,len(labels),gain])
                pred.writerows((uid,name,j,i) for j,i in enumerate(ranking,1))
    metrics={k:starter.aggregate(v) for k,v in values.items()}
    starter.json_file(folder/'results.json',metrics)
    print(day, {k:round(v['ndcg_at_10'],5) for k,v in metrics.items()},flush=True)
    return metrics


def main():
    from advanced import train_advanced
    from learned import train
    from statistics import mean
    from course import starter
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',type=Path,default=ROOT/'data/raw/FAR-Trans')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/comparison_v2')
    a=p.parse_args()
    if not (a.data_dir/'transactions.csv').exists() and a.data_dir==ROOT/'data/raw/FAR-Trans':
        subprocess.run([sys.executable,str(ROOT/'scripts/prepare_data.py')],check=True)
    tick=perf_counter()
    old,_=train(a.data_dir,DEVELOPMENT[0][0])
    models,info=train_advanced(a.data_dir,DEVELOPMENT[0][0],('shallow','deep'))
    info['combined_fit_seconds']=perf_counter()-tick
    results=[measure(a.data_dir,d,n,old,models,a.output) for d,n in DEVELOPMENT]
    means={k:mean(r[k]['ndcg_at_10'] for r in results) for k in ('shallow','deep','blend','previous')}
    chosen=max(means,key=means.get)
    info.update(selected=chosen,selection_means=means)
    starter.json_file(a.output/'selection.json',info)
    print(info,flush=True)
    for d,n in TEACHING + HOLDOUT:
        measure(a.data_dir,d,n,old,models,a.output,chosen)


if __name__=='__main__':
    os.environ['OMP_NUM_THREADS']='1'
    os.environ['OPENBLAS_NUM_THREADS']='1'
    if os.environ.get('PYTHONHASHSEED')!='0':
        sys.exit(subprocess.call([sys.executable,'-X','utf8',__file__,*sys.argv[1:]],env=dict(os.environ,PYTHONHASHSEED='0')))
    main()
