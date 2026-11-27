"""Temporal pointwise gradient boosting. Training snapshots strictly precede evaluation."""
from collections import defaultdict
from datetime import date, timedelta

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from course import starter
from ranker import PurchaseRanker

TRAIN_DATES = ('2020-03-01','2020-06-01','2020-09-01','2020-12-01')


class Snapshot:
    def __init__(self, assets, events, cutoff, hybrid):
        self.ids = sorted(assets)
        self.index = {i: j for j, i in enumerate(self.ids)}
        self.hybrid = hybrid
        self.users = {}
        self.groups = []
        for column in ('assetCategory', 'assetSubCategory', 'marketID'):
            labels = [assets[i].get(column, '') for i in self.ids]
            self.groups.append(np.unique(labels, return_inverse=True)[1])
        cut = date.fromisoformat(cutoff)
        ages = {}
        demand = np.zeros((len(assets), 6))
        for uid, rows in events.items():
            person = defaultdict(lambda: [[], []])
            for day, isin, side in rows:
                if day not in ages:
                    ages[day] = (cut - date.fromisoformat(day)).days
                age = ages[day]
                if age <= 0:
                    raise ValueError('Post-cutoff event')
                person[self.index[isin]][int(side != 'Buy')].append(age)
            self.users[uid] = person
            for item, (buy, sell) in person.items():
                if buy:
                    age = min(buy)
                    demand[item, :5] += [1, 2**(-age/7), 2**(-age/30), 2**(-age/120), len(buy)]
                if sell:
                    demand[item, 5] += 2**(-min(sell)/30)
        self.global_features = demand / np.maximum(demand.sum(axis=0), 1)
        self.global_rank = np.argsort(np.argsort(-demand[:,2], kind='stable'), kind='stable')

    def features(self, uid):
        n = len(self.ids)
        personal = np.zeros((n, 8))
        personal[:, 2:5] = 3000
        person = self.users.get(uid, {})
        for i, (buys, sells) in person.items():
            personal[i, 0:2] = len(buys), len(sells)
            if buys:
                personal[i, 2] = min(buys)
                personal[i, 5] = sum(2**(-v/90) for v in buys)
                if len(buys) > 1:
                    gap = (max(buys)-min(buys))/(len(buys)-1)
                    personal[i, 6:8] = gap, min(buys)/max(1,gap)
            if sells:
                personal[i, 3] = min(sells)
            personal[i, 4] = min(buys+sells)
        scores = self.hybrid.scores(uid)
        hybrid = np.array([scores[i] for i in self.ids])
        cols = [self.global_features, self.global_rank, personal, hybrid,
                np.full(n, len(person)), np.full(n, personal[:,0].sum()),
                np.full(n, personal[:,4].min())]
        for group in self.groups:
            counts = np.bincount(group, weights=personal[:,5], minlength=group.max()+1)
            cols.append(counts[group] / max(counts.sum(), 1e-8))
        return np.column_stack(cols).astype(np.float32)


def train(data, earliest_test):
    training_x, training_y = [], []
    rng = np.random.default_rng(42)
    for cutoff in TRAIN_DATES:
        if date.fromisoformat(cutoff) + timedelta(days=30) > date.fromisoformat(earliest_test):
            continue
        assets, profiles, history, truth, _, _ = starter.load_data(data, cutoff, 30)
        events = starter.scan_recent_events(data, cutoff, assets)
        snap = Snapshot(assets, events, cutoff, PurchaseRanker(events, cutoff))
        for uid in starter.select_users(profiles, history, 'warm', 10000, None):
            if not truth.get(uid):
                continue
            y = np.zeros(len(assets), dtype=np.uint8)
            y[[snap.index[i] for i in truth[uid]]] = 1
            keep = (y != 0) | (rng.random(len(y)) < 0.08)
            training_x.append(snap.features(uid)[keep])
            training_y.append(y[keep])
    if not training_x:
        raise ValueError('Need a completed training window before the requested cutoff')
    y = np.concatenate(training_y)
    model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=60,
                                           l2_regularization=3, random_state=42, early_stopping=False)
    model.fit(np.vstack(training_x), y)
    return model, {'sampled_training_pairs': len(y), 'positive_pairs': int(y.sum())}
