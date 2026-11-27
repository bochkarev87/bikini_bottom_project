"""Historical repeat purchases, recent demand and item-to-item co-purchases."""
from collections import Counter, defaultdict
from datetime import date
from math import log1p, sqrt


def distribution(weights):
    total = sum(weights.values())
    return {item: value / total for item, value in weights.items()} if total else {}


class PurchaseRanker:
    def __init__(self, events, cutoff):
        cutoff_day = date.fromisoformat(cutoff)
        ages = {}
        self.personal = {}
        buyers = Counter()
        pairs = defaultdict(Counter)
        demand = Counter()
        for user, rows in events.items():
            interest = Counter()
            recent_buy = {}
            for day, item, kind in rows:
                if day >= cutoff:
                    raise ValueError("Ranker received an event outside the history window")
                if day not in ages:
                    ages[day] = (cutoff_day - date.fromisoformat(day)).days
                age = ages[day]
                if kind == 'Buy':
                    recent_buy[item] = min(age, recent_buy.get(item, age))
                weight = 1.0 if kind == 'Buy' else 0.18
                interest[item] += weight * (0.12 + 2 ** (-age / 120))
            self.personal[user] = {i: log1p(v) for i, v in interest.items()}
            buyers.update(recent_buy.keys())
            for item, age in recent_buy.items():
                demand[item] += 2 ** (-age / 21)
            # Discount customers with very broad portfolios.
            contribution = 1 / sqrt(max(1, len(recent_buy) - 1))
            for item in recent_buy:
                for other in recent_buy:
                    if other != item:
                        pairs[item][other] += contribution
        self.demand = distribution(demand)
        self.neighbors = {}
        for item, counts in pairs.items():
            similarities = {other: value / sqrt((buyers[item] + 5) * (buyers[other] + 5))
                            for other, value in counts.items()}
            top = sorted(similarities, key=lambda i: (-similarities[i], i))[:40]
            self.neighbors[item] = distribution({i: similarities[i] for i in top})

    def scores(self, user):
        interest = self.personal.get(user, {})
        repeats = distribution(interest)
        related = Counter()
        for item, weight in repeats.items():
            for other, similarity in self.neighbors.get(item, {}).items():
                related[other] += weight * similarity
        scores = Counter({i: 0.52 * p for i, p in self.demand.items()})
        for i, p in repeats.items():
            scores[i] += 0.28 * p
        for i, p in related.items():
            scores[i] += 0.20 * p
        return scores
