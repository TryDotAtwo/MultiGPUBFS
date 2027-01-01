"""Exact partial-projection constraints for coordinate normalizers.

The iterator is complete if exhausted; any returned permutation has a
full certificate even if a resource/time lease interrupts the search.
No polynomial worst-case bound is asserted.
"""
from collections import Counter
from dataclasses import dataclass
from math import factorial, prod
from sys import getsizeof
from .structural_storage import ProofStorage, ProofUnavailable
from time import perf_counter, get_clock_info


@dataclass(frozen=True)
class ProjectionStep:
    root_palette: dict
    operator_palette: dict
    root_counts: Counter
    operator_counts: Counter


def _palette(keys):
    palette={}
    colors=tuple(palette.setdefault(key,len(palette)) for key in keys)
    return palette,colors,Counter(colors)


def _match(keys, palette, counts):
    result=[]
    observed=Counter()
    for key in keys:
        color=palette.get(key)
        if color is None:
            return None
        observed[color]+=1
        if observed[color]>counts[color]:
            return None
        result.append(color)
    return tuple(result) if observed==counts else None


class CoordinateNormalizerSearch:
    """Exact joint color refinement of operator tuples and root columns.

    At an ordered vertex prefix, operator colors encode the complete
    restricted matrix and its modulus, and column colors encode the
    restricted root column. A new vertex appends its diagonal and both
    directions of every edge to previous vertices. Palette identifiers
    are local, shared between reference and candidate; no hash-only match.
    """
    def __init__(self, root, rows, columns, moves, check=None, *, blocks=None):
        self.root,self.rows,self.columns=root,rows,columns
        self.moves=tuple(dict.fromkeys(moves))
        self.check=check
        self.tick=check if check is not None else lambda:None
        self.storage=ProofStorage(check)
        self.tested=0
        self.completed=False
        self.last_operator_map=None
        self.exhaustive=True
        self.prices={}
        self.remaining=getattr(check,"remaining_seconds",None)
        self.continuation=getattr(check,"continuation",None)
        vertices=tuple(range(rows))
        # Cheap necessary one-coordinate colors make ordering independent
        # of graph names, dimensions and hardware-specific policy.
        self.anchor_depth=None
        if blocks is None:
            blocks=tuple((i,) for i in vertices)
        else:
            blocks=tuple(tuple(sorted(part)) for part in blocks)
            if sorted(i for part in blocks for i in part)!=list(vertices) or any(not p for p in blocks):
                raise ValueError("NORMALIZER_BLOCK_PARTITION")
        # For a certified transposition-generated normal subgroup, any
        # block bijection has a unique order-preserving coset representative.
        # Restrict the search to these representatives, not all permutations
        # of coordinates within every block.
        groups={}
        self.owner={}
        for part in blocks:
            self.tick()
            key=self.vertex_key(part[0])
            if any(self.vertex_key(i)!=key for i in part[1:]):
                raise ValueError("NORMALIZER_BLOCK_INVARIANTS")
            groups.setdefault((len(part),key),[]).append(part)
            for i in part:
                self.owner[i]=part[0]
        candidate_lists=[None]*rows
        ordered=[]
        anchor_depth=[]
        choices=sorted(groups.values(),key=len)
        for group in choices:
            by_rank=tuple(tuple(part[r] for part in group) for r in range(len(group[0])))
            for part in group:
                anchor=len(ordered)
                for i,valid in zip(part,by_rank):
                    candidate_lists[i]=valid
                    ordered.append(i)
                    anchor_depth.append(anchor)
        self.candidates=tuple(candidate_lists)
        self.order=tuple(ordered)
        self.anchor_depth=tuple(anchor_depth)
        self.storage.retain(sum(getsizeof(x) for x in set(self.candidates))+getsizeof(self.candidates)
                            +getsizeof(self.order)+getsizeof(self.anchor_depth)+getsizeof(self.owner))
        # A safe upper bound counts block assignments only.
        self.permutation_upper=prod(factorial(len(group)) for group in groups.values())
        self.steps=None

    def _prepare(self):
        if self.steps is not None:
            return
        columns=self.columns
        self.root_colors=(0,)*columns
        _,self.operator_colors,_=_palette(mod for mod,_ in self.moves)
        self.storage.refresh()
        steps=[]
        rc,oc=self.root_colors,self.operator_colors
        for i,vertex in enumerate(self.order):
            self.tick()
            prefix=self.order[:i]
            self.storage.fits(len(self.moves)*self.storage.tuple_bytes(2+2*i)
                              +columns*self.storage.tuple_bytes(2))
            rp,rc,rn=_palette(self.root_keys(rc,vertex))
            ap,oc,an=_palette(self.operator_keys(oc,prefix,vertex))
            step=ProjectionStep(rp,ap,rn,an)
            self.storage.retain(sum(getsizeof(x)+sum(map(getsizeof,x)) for x in (rp,ap,rn,an))
                                +getsizeof(step))
            steps.append(step)
        if steps and len(steps[-1].operator_counts)!=len(self.moves):
            raise RuntimeError("NORMALIZER_OPERATOR_COLORS_NOT_DISTINCT")
        self.steps=steps

    def _price(self,depth,seconds,pending):
        # A complete enumeration must inspect these remaining siblings
        # of the current feasible prefix. Probe price is observed at
        # this depth only, excluding work in descendant subtrees.
        if not self.exhaustive or not pending:
            return
        if self.remaining is None and self.continuation is None:
            return
        if seconds<=get_clock_info("perf_counter").resolution:
            return
        count,total,fast=self.prices.get(depth,(0,0.0,float("inf")))
        count,total,fast=count+1,total+seconds,min(fast,seconds)
        self.prices[depth]=count,total,fast
        mean=total/count
        if self.continuation is not None and pending*mean>=self.continuation["mean_seconds"]:
            self.continuation["deferred"].append(dict(
                stage="matrix_normalizer_search",depth=depth,pending=pending,
                samples=count,expected_seconds=pending*mean,fastest_seconds=pending*fast))
            raise ProofUnavailable("MATRIX_NORMALIZER_SEARCH_PRICE")
        if self.remaining is not None and pending*fast>=self.remaining():
            raise ProofUnavailable("MATRIX_NORMALIZER_SEARCH_TIME")

    def __iter__(self):
        n=self.rows
        if not n:
            self.completed=True
            return
        if self.permutation_upper==1:
            self.completed=True
            self.last_operator_map=tuple(range(len(self.moves)))
            yield tuple(range(n))
            return
        self._prepare()
        prefix=[]
        used=set()
        stack=[[self.candidates[self.order[0]],0]]
        colors=[(self.root_colors,self.operator_colors)]
        self.completed=False
        self.tested=0
        # At most n color arrays and candidate iterators live at once.
        self.storage.fits(n*(self.storage.tuple_bytes(self.columns)
                             +self.storage.tuple_bytes(len(self.moves))))
        while stack:
            self.tick()
            frame=stack[-1]
            choices,cursor=frame
            if cursor==len(choices):
                stack.pop()
                if prefix:
                    used.remove(prefix.pop())
                    colors.pop()
                continue
            j=choices[cursor]
            frame[1]+=1
            d=len(prefix)
            anchor=self.anchor_depth[d]
            if j in used or (anchor!=d and self.owner[j]!=prefix[anchor]):
                continue
            self.tested+=1
            step=self.steps[d]
            oldr,olda=colors[-1]
            began=perf_counter()
            rc=_match(self.root_keys(oldr,j),step.root_palette,step.root_counts)
            oc=None if rc is None else _match(
                self.operator_keys(olda,prefix,j),step.operator_palette,step.operator_counts)
            if self.exhaustive and (self.remaining is not None or self.continuation is not None):
                pending=sum(v not in used and (anchor==d or self.owner[v]==prefix[anchor])
                            for v in choices[frame[1]:])
                self._price(d,perf_counter()-began,pending)
            if oc is None:
                continue
            if d+1==n:
                p=[0]*n
                for i,v in zip(self.order,(*prefix,j)):
                    p[i]=v
                # The complete source palette assigns colors in original
                # operator order, now one distinct color per operator.
                # Candidate colors are its exact induced label map.
                self.last_operator_map=oc
                yield tuple(p)
            else:
                prefix.append(j)
                used.add(j)
                colors.append((rc,oc))
                stack.append([self.candidates[self.order[d+1]],0])
        self.completed=True



class MatrixNormalizerSearch(CoordinateNormalizerSearch):
    def vertex_key(self,i):
        return (frozenset(Counter(self.root[i*self.columns+j] for j in range(self.columns)).items()),
                frozenset(Counter((mod,a[i*self.rows+i]) for mod,a in self.moves).items()))

    def root_keys(self, colors, v):
        for j,color in enumerate(colors):
            yield color,self.root[v*self.columns+j]

    def operator_keys(self,colors,prefix,v):
        n=self.rows
        for color,(_,a) in zip(colors,self.moves):
            self.tick()
            yield (color,a[v*n+v])+tuple(a[v*n+i] for i in prefix)+tuple(a[i*n+v] for i in prefix)



class PermutationNormalizerSearch(CoordinateNormalizerSearch):
    """The same relation refinement without materializing dense matrices.

    Operators are represented by their one-hot directed incidence.
    Root columns are one-hot symbol membership; column permutations
    correspond to consistent symbol relabeling.
    """
    def __init__(self,root,moves,check=None,*,blocks=None):
        symbols={}
        normalized=tuple(symbols.setdefault(x,len(symbols)) for x in root)
        self.multiplicity=Counter(normalized)
        super().__init__(normalized,len(root),len(symbols),
                         tuple((None,tuple(move)) for move in moves),check,blocks=blocks)

    def vertex_key(self,i):
        return (self.multiplicity[self.root[i]],
                sum(move[i]==i for _,move in self.moves))

    def root_keys(self,colors,v):
        symbol=self.root[v]
        for j,color in enumerate(colors):
            yield color,int(symbol==j)

    def operator_keys(self,colors,prefix,v):
        for color,(_,move) in zip(colors,self.moves):
            self.tick()
            yield ((color,int(move[v]==v))+
                   tuple(int(move[v]==i) for i in prefix)+
                   tuple(int(move[i]==v) for i in prefix))

def matrix_normalizers(root, rows, columns, moves, check=None):
    yield from MatrixNormalizerSearch(root,rows,columns,moves,check)
