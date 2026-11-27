"""Cross-sectional item affinities and transaction cadence for FAR-Trans."""
from datetime import date, timedelta
from math import log2
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from course import starter
from learned import Snapshot
from ranker import PurchaseRanker

TRAIN_DATES = tuple(f'2020-{m:02d}-01' for m in (2, 3, 4, 5, 6, 8, 9, 10, 11, 12))


def ease_weights(matrix, penalty):
    """Fit the closed-form EASE item regression with diagonal fixed to zero."""
    gram = (matrix.T @ matrix).toarray()
    gram.flat[::len(gram)+1] += penalty
    precision = cho_solve(cho_factor(gram), np.eye(len(gram)))
    weights = -precision / precision.diagonal()
    np.fill_diagonal(weights, 0)
    return weights


class MarketSnapshot(Snapshot):
    def __init__(self, assets, events, cutoff, hybrid, data):
        super().__init__(assets, events, cutoff, hybrid)
        rows, cols, decays, binary = [], [], [], []
        activity = np.zeros((len(assets), 6))
        for idx, person in enumerate(self.users.values()):
            for item, (buys, sells) in person.items():
                for k, days in enumerate((buys, sells)):
                    if days:
                        activity[item, 3*k:3*k+3] += np.array([
                            sum(age <= 7 for age in days), sum(age <= 30 for age in days),
                            sum(age <= 90 for age in days)])
                if buys:
                    rows.append(idx)
                    cols.append(item)
                    decays.append(np.log1p(sum(2**(-v/180) for v in buys)))
                    binary.append(1.)
        shape = (len(self.users), len(assets))
        def matrix(values):
            return sparse.csr_matrix((values,(rows,cols)),shape=shape)
        with threadpool_limits(limits=1):
            self.long_weights = ease_weights(matrix(binary), 50)
            self.recent_weights = ease_weights(matrix(decays), 10)
        self.activity = np.log1p(activity)
        self.market = self._price_features(Path(data), cutoff)
        self.classes = np.array([[assets[i].get('assetCategory') == category
                                  for category in ('Stock', 'Bond', 'MTF')]
                                 for i in self.ids], dtype=np.float32)

    def _price_features(self, data, cutoff):
        """Traded-price levels and movement measured strictly before cutoff."""
        end = date.fromisoformat(cutoff)
        prices = [[] for _ in self.ids]
        for row in starter.rows(data/'close_prices.csv'):
            day = row['timestamp'][:10]
            if day >= cutoff or row['ISIN'] not in self.index:
                continue
            price = float(row['closePrice'])
            if price > 0:
                prices[self.index[row['ISIN']]].append((day,price))
        result = np.zeros((len(self.ids), 5))
        for i, records in enumerate(prices):
            records.sort()
            if not records:
                continue
            days = np.array([(end-date.fromisoformat(d)).days for d,_ in records])
            values = np.log([p for _,p in records])
            result[i,:2] = values[-1], days[-1]
            for j, horizon in enumerate((7,30,90),2):
                valid = np.flatnonzero(days >= horizon)
                if valid.size:
                    result[i,j] = np.clip(values[-1]-values[valid[-1]],-3,3)
        return result

    def features(self, uid):
        basic = super().features(uid)
        n = len(self.ids)
        person = self.users.get(uid,{})
        extra = np.zeros((n, 8))
        idx, freq, weight = [], [], []
        for i,(buys,sells) in person.items():
            days = sorted(set(buys))
            if days:
                idx.append(i)
                freq.append(np.log1p(len(buys)))
                weight.append(sum(2**(-d/90) for d in buys))
                gaps = np.diff(days)
                if len(gaps):
                    gap = np.median(gaps)
                    extra[i,:4] = gap, np.median(abs(gaps-gap)), gaps[0], gap-days[0]
                extra[i,4:7] = len(days), sum(d <= 30 for d in buys), sum(d <= 90 for d in buys)
            extra[i,7] = sum(d<=60 for d in sells)
        affinity1 = np.zeros(n)
        affinity2 = np.zeros(n)
        if idx:
            affinity1 = (self.long_weights[idx] * np.array(freq)[:,None]).sum(axis=0)
            affinity2 = (self.recent_weights[idx] * np.array(weight)[:,None]).sum(axis=0)
        return np.column_stack((basic, self.activity, self.market, self.classes, extra,
                                affinity1, affinity2)).astype(np.float32)


def train_advanced(data, cutoff, variants=('deep',)):
    xs, ys, ws = [], [], []
    rng = np.random.default_rng(102)
    for day in TRAIN_DATES:
        if date.fromisoformat(day)+timedelta(days=30) > date.fromisoformat(cutoff):
            continue
        assets, profiles, history, truth, _, _ = starter.load_data(data, day, 30)
        events = starter.scan_recent_events(data, day, assets)
        snap = MarketSnapshot(assets, events, day, PurchaseRanker(events, day), data)
        for uid in starter.select_users(profiles, history, 'warm', 10000, None):
            labels = truth.get(uid)
            if not labels:
                continue
            x = snap.features(uid)
            y = np.zeros(len(assets), dtype=np.uint8)
            y[[snap.index[i] for i in labels]] = 1
            # Retain historic purchases and popular items. Sample the remaining
            # negatives with inverse-probability weights for the pointwise loss.
            hard = (x[:,7] > 0) | (snap.global_rank < 45) | (y > 0)
            keep = hard | (rng.random(len(y)) < .06)
            ideal = sum(1/log2(r+2) for r in range(min(len(labels),10)))
            xs.append(x[keep])
            ys.append(y[keep])
            ws.append(np.where(hard[keep],1.,1/.06)/ideal)
    if not xs:
        raise ValueError('Evaluation date precedes completed training windows.')
    x,y,w = np.vstack(xs),np.concatenate(ys),np.concatenate(ws)
    models = {}
    for name in variants:
        leaves, iters = {'shallow':(15,130),'deep':(31,180)}[name]
        est = HistGradientBoostingClassifier(max_iter=iters,max_leaf_nodes=leaves,
                                             min_samples_leaf=70,l2_regularization=10,
                                             learning_rate=.075,random_state=102,early_stopping=False)
        est.fit(x,y,sample_weight=w)
        models[name] = est
    return models, dict(pairs=len(y), positives=int(y.sum()))
