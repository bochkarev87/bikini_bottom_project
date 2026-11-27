"""Compare a half-yearly fit against the already selected fixed-history fit."""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import perf_counter

from compare import DEVELOPMENT, TEACHING, HOLDOUT, ROOT
from course import starter


def measure(data, day, n, model, out):
    from ranker import PurchaseRanker
    from refresh import CycleSnapshot
    tick=perf_counter()
    assets,profiles,history,truth,end,_=starter.load_data(data,day,30)
    events=starter.scan_recent_events(data,day,assets)
    snap=CycleSnapshot(assets,events,day,PurchaseRanker(events,day))
    users=starter.select_users(profiles,history,'warm',n,None)
    features={i:starter.tokens(a) for i,a in assets.items()}
    pop=starter.popularity_scores(history,assets)
    prep_seconds=perf_counter()-tick
    values={'refresh':[],'refresh_cbf50':[]}
    scoring_seconds=0.
    folder=out/f'{day}_{n}'
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/'refresh_per_user.csv').open('w',newline='',encoding='utf8') as uf, (folder/'refresh_predictions.csv').open('w',newline='',encoding='utf8') as pf:
        per,pred=csv.writer(uf),csv.writer(pf)
        per.writerow(['user_id','method','positives','ndcg_at_10'])
        pred.writerow(['user_id','method','rank','ISIN'])
        for uid in users:
            cbf=starter.content_scores(history[uid],features)
            pool=starter.order(cbf if any(cbf.values()) else pop)[:50]
            begin=perf_counter()
            probs=model.predict_proba(snap.features(uid))[:,1]
            scores=dict(zip(snap.ids,probs))
            order=starter.order(scores)
            scoring_seconds+=perf_counter()-begin
            labels=truth.get(uid,set())
            for key,ranking in [('refresh',order[:10]),('refresh_cbf50',sorted(pool,key=lambda i:(-scores[i],i))[:10])]:
                starter.validate_ranking(ranking,assets)
                gain=starter.ndcg10(ranking,labels)
                values[key].append({'relevant_count':len(labels),'ndcg_at_10':gain})
                per.writerow([uid,key,len(labels),gain])
                pred.writerows((uid,key,j,i) for j,i in enumerate(ranking,1))
    m={k:starter.aggregate(v) for k,v in values.items()}
    starter.json_file(folder/'refresh_results.json',m)
    starter.json_file(folder/'refresh_timings.json',dict(preparation_seconds=prep_seconds,
                                                        full_generation_seconds=scoring_seconds))
    print(day,round(m['refresh']['ndcg_at_10'],6),flush=True)
    return m['refresh']['ndcg_at_10']


def main():
    from refresh import fit_refresh,refresh_dates
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',type=Path,default=ROOT/'data/raw/FAR-Trans')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/comparison_v2')
    a=p.parse_args()
    cache,models,info={}, {}, {}
    def score(day,n):
        key=tuple(refresh_dates(day))
        if key not in models:
            start=perf_counter()
            models[key],v=fit_refresh(a.data_dir,day,cache)
            v['fit_and_uncached_preparation_seconds']=perf_counter()-start
            info[key[-1]]=v
        return measure(a.data_dir,day,n,models[key],a.output)
    dev=mean(score(d,n) for d,n in DEVELOPMENT)
    base=json.loads((a.output/'selection.json').read_text())
    means=dict(**base['selection_means'],refresh=dev)
    selected=max(means,key=means.get)
    starter.json_file(a.output/'final_selection.json',dict(selected=selected,selection_means=means,
                     fixed_history=base,refresh_fits=info))
    print('Development selection',selected,means,flush=True)
    for d,n in TEACHING+HOLDOUT:
        score(d,n)


if __name__=='__main__':
    os.environ['OMP_NUM_THREADS']='1'
    os.environ['OPENBLAS_NUM_THREADS']='1'
    if os.environ.get('PYTHONHASHSEED')!='0':
        sys.exit(subprocess.call([sys.executable,'-X','utf8',__file__,*sys.argv[1:]],env=dict(os.environ,PYTHONHASHSEED='0')))
    main()
