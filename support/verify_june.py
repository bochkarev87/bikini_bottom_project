"""Verify the archived June ensemble export against the bundled raw purchase labels."""
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROJECT = ROOT / 'FAR_Trans'
sys.path.insert(0, str(PROJECT / 'session3_plus'))
from course import starter


def main():
    data = PROJECT / 'data' / 'raw' / 'FAR-Trans'
    if not (data / 'transactions.csv').is_file():
        subprocess.run([sys.executable, str(PROJECT / 'scripts' / 'prepare_data.py')], check=True)
    assets, profiles, history, truth, _, _ = starter.load_data(data, '2021-06-01', 30)
    users = starter.select_users(profiles, history, 'warm', 100, None)
    source = PROJECT / 'session3_plus' / 'evidence_v2' / 'june_blend_predictions.csv'
    rankings = {u: [] for u in users}
    with source.open(encoding='utf8', newline='') as f:
        for r in csv.DictReader(f):
            ranking = rankings[r['user_id']]
            if int(r['rank']) != len(ranking) + 1:
                raise ValueError('Unexpected rank order')
            ranking.append(r['ISIN'])
    gains = []
    cases = {}
    buyers = 0
    for user, ranking in rankings.items():
        starter.validate_ranking(ranking, assets)
        positives = sorted(truth.get(user, set()))
        buyers += bool(positives)
        hits = [j for j,i in enumerate(ranking, 1) if i in positives]
        dcg = sum(1 / math.log2(j+1) for j in hits)
        ideal = sum(1 / math.log2(j+1) for j in range(1, min(10,len(positives))+1))
        gain = dcg / ideal if ideal else 0
        if abs(gain-starter.ndcg10(ranking,set(positives))) > 1e-12:
            raise ValueError('Scorer disagreement')
        gains.append(gain)
        if positives:
            key = 'hit' if hits else 'miss'
            if key not in cases or (key=='hit' and len(hits)>len(cases[key]['hit_ranks'])):
                cases[key] = dict(user_id=user, truth=positives, hit_ranks=hits, ranking=ranking,
                                  dcg=dcg, ideal_dcg=ideal, ndcg=gain)
    result = dict(users=len(users), buyers=buyers, buyers_with_hit=sum(x>0 for x in gains),
                  all_users_ndcg_at_10=sum(gains)/len(users), buyers_ndcg_at_10=sum(gains)/buyers,
                  csv_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), cases=cases)
    saved = ROOT / 'runs/comparison_v2/2021-06-01_100/results.json'
    expected = json.loads(saved.read_text())['blend']['ndcg_at_10']
    if abs(result['all_users_ndcg_at_10'] - expected) > 1e-12:
        raise ValueError('Saved metrics do not match the predictions')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
