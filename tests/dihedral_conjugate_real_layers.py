from collections import defaultdict
from math import factorial
from time import perf_counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"/"preset-capacity"))
from rapaport_auto import graph
from multigpubfs.orbit_actions import discover_dihedral_orbit,_is_dihedral_move

def canonical(x):
 n=len(x);a=x.index(0)
 if len(set(x))==n:
  reverse=x[(a+1)%n]>x[(a-1)%n]
 else:
  d=(x.index(1)-a)%n
  reverse=2*d>n if 2*d!=n else 2*((x.index(2)-a)%n)>n
 return tuple(x[(a+(-i if reverse else i))%n] for i in range(n)),a+n*reverse

def run(n,k):
 t=perf_counter();g=graph(n,k);d=discover_dihedral_orbit(g)
 assert d and d.full_domain
 labels=d.labels or tuple(g.start[i] for i in d.coordinates)
 to_token={x:i for i,x in enumerate(labels)}
 off=[row for row in d.moves if not _is_dihedral_move(row)]
 groups={};phase_groups=[set() for _ in range(2*n)]
 for p in range(2*n):
  a=p%n;e=-1 if p>=n else 1
  for row in off:
   u=tuple(e*(row[(a+e*s)%n]-a)%n for s in range(n))
   phase_groups[p].add(groups.setdefault(u,len(groups)))
 layers=g.exact_layers(factorial(n)//factorial(k));before=after=0;peak=None
 for i,layer in enumerate(layers):
  masks=defaultdict(set)
  for state in layer:
   x=tuple(to_token[state[j]] for j in d.coordinates)
   w,p=canonical(x);masks[w].update(phase_groups[p])
  old=len(layer)*len(off);new=sum(map(len,masks.values()))
  before+=old;after+=new
  if peak is None or old>peak[1]:peak=(i,old,new)
 print("M2",n,k,"states",sum(map(len,layers)),"layers",len(layers),"rank work",before,after,"saved",1-after/before,"peak",peak,"CPU seconds",perf_counter()-t,flush=True)

for n,k in ((7,1),(7,2),(8,1),(9,2)):run(n,k)
