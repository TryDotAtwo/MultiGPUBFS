"""Exact ternary-pull candidate for arbitrary inverse-closed permutations."""
from collections import Counter
from dataclasses import dataclass
from math import factorial, prod
from .graded_permutation import full_symmetric_from_transpositions, estimate_word_arena

@dataclass(frozen=True)
class TernaryPermutation:
    coordinates: tuple
    moves: tuple
    labels: tuple
    start_tokens: tuple
    domain: int
    full_domain: bool

    @classmethod
    def compile(cls,graph):
        if graph.action["kind"]!="permutation":
            return None
        rows=graph.action["generators"];active=[]
        for i in range(graph.state_elements):
            if any(row[i]!=i for row in rows):
                active.append(i)
                if len(active)>20:return None
        if len(active)<2:return None
        active=tuple(active);n=len(active)
        indices={p:i for i,p in enumerate(active)}
        identity=tuple(range(n))
        moves=tuple(dict.fromkeys(tuple(indices[row[p]] for p in active) for row in rows))
        moves=tuple(row for row in moves if row!=identity)
        support=set(moves)
        for row in moves:
            inverse=[0]*n
            for i,j in enumerate(row):inverse[j]=i
            if tuple(inverse) not in support:return None
        labels=tuple(sorted({graph.start[i] for i in active}))
        lookup={label:i for i,label in enumerate(labels)}
        tokens=tuple(lookup[graph.start[i]] for i in active)
        domain=factorial(n)//prod(factorial(amount) for amount in Counter(tokens).values())
        return cls(active,moves,labels,tokens,domain,full_symmetric_from_transpositions(moves,n))

    @property
    def words(self):
        return (self.domain+19)//20

    def estimate(self,inventory,atomic_peer_access,*,terminal_capacity,context_guard,deadline=None):
        """Only actual native peer atomic capability certifies a multi-rank plan."""
        return estimate_word_arena(self.words,4,len(self.coordinates)*len(self.moves),
                                  self.domain,1.6,inventory,atomic_peer_access,
                                  terminal_capacity,context_guard,deadline=deadline)
