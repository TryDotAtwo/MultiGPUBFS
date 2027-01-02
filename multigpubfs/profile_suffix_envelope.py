"""Certified dominance in the remaining-factor contraction.

At a partial tuple, a shared-word profile can never improve the minimum
if another feasible word has a no-larger total on every possible suffix.
Use an inexpensive common-support interval certificate. The test never
requires enumerating a suffix Cartesian state.
"""
from collections import Counter
from math import inf
from sys import getsizeof

from .structural_storage import ProofStorageExceeded


class SuffixEnvelope:
    def __init__(self,profiles,types,storage):
        self.storage=storage
        self.remaining=Counter(types.factor_types)
        self.width=len(profiles)
        self.disabled=False
        self.tested=self.removed=0
        self.groups=()
        # A local support is the set of finite cost coordinates, not a
        # probability or a claimed set of jointly reachable states.
        self.supports=[];self.maxima=[]
        self.upper=[0]*self.width
        try:
            for f,n in enumerate(types.multiplicities):
                storage.check()
                masks=[];maxima=[]
                for p in profiles:
                    storage.check()
                    row=p[f]
                    mask=bytes(v!=inf for v in row)
                    maximum=max(v for v in row if v!=inf)
                    storage.retain(getsizeof(mask)+getsizeof(maximum)+2*storage.pointer)
                    masks.append(mask);maxima.append(maximum)
                self.supports.append(tuple(masks));self.maxima.append(tuple(maxima))
                for i,v in enumerate(maxima):self.upper[i]+=n*v
            self._groups()
        except (ProofStorageExceeded,MemoryError):
            self._disable()

    def _disable(self):
        self.disabled=True
        self.supports=[];self.maxima=[];self.groups=();self.upper=[]
        self.storage.refresh()

    def _groups(self):
        storage=self.storage;groups={}
        active=tuple(f for f,k in self.remaining.items() if k)
        # Same finite support for every remaining factor is an exact
        # relation. Universal support belongs to at most one such group.
        self.universal=None
        for i in range(self.width):
            storage.check()
            key=tuple(self.supports[f][i] for f in active)
            groups.setdefault(key,[]).append(i)
        total=getsizeof(groups)+sum(getsizeof(k)+getsizeof(v) for k,v in groups.items())
        storage.fits(total)
        self.groups=tuple(tuple(v) for v in groups.values())
        for key,v in groups.items():
            if all(all(m) for m in key):
                self.universal=tuple(v);break

    def advance(self,f):
        if self.disabled:return
        self.remaining[f]-=1
        for i,v in enumerate(self.maxima[f]):self.upper[i]-=v
        if self.remaining[f]==0:
            try:self._groups()
            except (ProofStorageExceeded,MemoryError):self._disable()

    def prune(self,values):
        if self.disabled:return values
        self.tested+=1
        # For every feasible suffix, private costs are nonnegative.
        # A candidate in the same finite-support group with worst-case
        # cost <= another candidate's present cost dominates it.
        out=list(values)
        univ=min((values[i]+self.upper[i],i) for i in self.universal) if self.universal else (inf,-1)
        for group in self.groups:
            self.storage.check()
            witness=min((values[i]+self.upper[i],i) for i in group)
            bound,owner=min(witness,univ)
            if bound==inf:continue
            # The witness cannot be removed by this very comparison. If a
            # universal witness itself is pruned, the other witness has
            # universal support too and a no-greater bound. With ties we
            # keep the smallest index to exclude circular deletion.
            for i in group:
                if values[i]==inf:continue
                if (values[i],i)>(bound,owner):
                    out[i]=inf;self.removed+=1
                    continue
        return tuple(out)
