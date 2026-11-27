"""A half-yearly ranker trained on six prior quarter-start snapshots."""
from collections import defaultdict
from datetime import date

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from course import starter
from learned import Snapshot
from ranker import PurchaseRanker


class CycleSnapshot(Snapshot):
    def __init__(self, assets, events, day, heuristic):
        super().__init__(assets, events, day, heuristic)
        n = len(assets)
        # Aggregate prior transitions to estimate the next asset after a buy
        # or a sale. Every source day has unit weight across its basket.
        self.transition = np.zeros((2,n,n),dtype=np.float32)
        activity = np.zeros((n,7))
        last = date.fromisoformat(day)
        for history in events.values():
            days = defaultdict(set)
            for timestamp,item,side in history:
                days[timestamp].add((self.index[item],int(side != 'Buy')))
            dates = sorted(days)
            for before,after in zip(dates,dates[1:]):
                gap = (date.fromisoformat(after)-date.fromisoformat(before)).days
                targets = {i for i,k in days[after] if k==0}
                if not targets or gap>90:
                    continue
                age = (last-date.fromisoformat(after)).days
                mass = 2**(-age/300-gap/35)/(len(days[before])*len(targets))
                for i,k in days[before]:
                    for j in targets:
                        self.transition[k,i,j] += mass
        # Smoothed item-level repeat share and short-versus-long demand.
        for person in self.users.values():
            for i,(buy,sell) in person.items():
                if buy:
                    recent=min(buy)
                    activity[i] += [1,len(set(buy))>1,recent<=7,recent<=30,recent<=90,
                                    sum(d<=14 for d in buy),sum(d<=60 for d in sell)]
        self.transition /= (self.transition.sum(axis=2,keepdims=True)+3)
        self.activity=np.column_stack((np.log1p(activity), (activity[:,1]+1)/(activity[:,0]+8),
                                       (activity[:,2]+1)/(activity[:,4]+6)))

    def features(self, user):
        basic=super().features(user)
        n=len(self.ids)
        personal=np.zeros((n,10))
        data=self.users.get(user,{})
        context=[]
        for i,(buy,sell) in data.items():
            for k,ages in enumerate((buy,sell)):
                if ages:
                    context.append((min(ages),i,k))
            if not buy:
                continue
            ages=np.sort(np.unique(buy))
            gaps=np.diff(ages)
            monthly=gaps[(gaps>=24)&(gaps<=36)]
            personal[i,:5]=len(ages),len(monthly),sum(ages<=35),sum(ages<=95),len(monthly)/max(1,len(gaps))
            if len(gaps):
                period=np.median(gaps)
                personal[i,5:8]=gaps[0],period,np.exp(-abs(ages[0]-period)/max(period,1))
        next_item=np.zeros((n,2))
        for j,(age,i,k) in enumerate(sorted(context)):
            if k==0:
                personal[i,8:]=1/(1+j),int(j==0)
            if j<10:
                next_item[:,k]+=self.transition[k,i] * (2**(-age/120)/(1+j))
        return np.column_stack((basic,self.activity,personal,next_item)).astype(np.float32)


def refresh_dates(cutoff):
    requested=date.fromisoformat(cutoff)
    anchor=date(requested.year,1 if requested.month<=6 else 7,1)
    quarter=anchor.year*4+(anchor.month-1)//3
    return [date(q//4, 1+3*(q%4), 1).isoformat() for q in range(quarter-6,quarter)]


def training_rows(data,day):
    assets,profiles,history,truth,_,_=starter.load_data(data,day,30)
    if len(assets)<10:
        return None
    events=starter.scan_recent_events(data,day,assets)
    snapshot=CycleSnapshot(assets,events,day,PurchaseRanker(events,day))
    xs,ys=[],[]
    rng=np.random.default_rng(int(day.replace('-','')))
    for user in starter.select_users(profiles,history,'warm',10000,None):
        positives=truth.get(user)
        if not positives:
            continue
        y=np.zeros(len(assets),dtype=np.uint8)
        y[[snapshot.index[i] for i in positives]]=1
        # Uniform negative sampling keeps score ordering comparable across items.
        keep=(y>0)|(rng.random(len(y))<.09)
        xs.append(snapshot.features(user)[keep])
        ys.append(y[keep])
    if xs:
        return np.vstack(xs),np.concatenate(ys)
    return None


def fit_refresh(data, cutoff, cache=None):
    cache={} if cache is None else cache
    dates=refresh_dates(cutoff)
    for day in dates:
        if day not in cache:
            cache[day]=training_rows(data,day)
    blocks=[cache[d] for d in dates if cache[d] is not None]
    if not blocks:
        raise ValueError('No completed training windows before cutoff')
    x=np.vstack([x for x,_ in blocks])
    y=np.concatenate([y for _,y in blocks])
    weights=np.concatenate([np.full(len(y),.82**age) for age,(_,y) in enumerate(reversed(blocks))][::-1])
    model=HistGradientBoostingClassifier(max_iter=125,max_leaf_nodes=15,min_samples_leaf=65,
                                         learning_rate=.08,l2_regularization=5,
                                         random_state=116,early_stopping=False)
    model.fit(x,y,sample_weight=weights)
    return model, dict(dates=dates,pairs=len(y),positives=int(y.sum()))
