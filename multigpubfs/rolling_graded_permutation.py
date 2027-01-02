"""Exact directed parity-grade rolling history, independent of graph family."""
from dataclasses import dataclass,replace
from math import factorial,lcm
from .graded_permutation import full_symmetric_from_transpositions,estimate_word_arena


def inverse_order(row):
    n=len(row);inverse=[0]*n;seen=set();order=1
    for i,j in enumerate(row):inverse[j]=i
    for i in range(n):
        if i in seen:continue
        v=i;count=0
        while v not in seen:seen.add(v);v=row[v];count+=1
        order=lcm(order,count)
    return tuple(inverse),order


def radix_geometry(colors):
    if not 2<=colors<2**32:return None
    power=1;digits=0
    while power*colors<=2**32:power*=colors;digits+=1
    return digits or None


@dataclass(frozen=True)
class RollingGradedPermutation:
    coordinates:tuple
    moves:tuple
    inverses:tuple
    bounds:tuple
    domain:int
    full_domain:bool
    period:int=2
    positive_words:tuple=()

    @property
    def radius(self):return max(self.bounds)
    @property
    def history(self):return (self.radius+1)//self.period
    @property
    def colors(self):return self.history+1
    @property
    def slots(self):return radix_geometry(self.colors)
    @property
    def class_size(self):return self.domain//self.period
    @property
    def words(self):return (self.domain//self.period+self.slots-1)//self.slots
    @property
    def arena_bytes(self):return 4*self.period*self.words

    def estimate(self,inventory,peers,*,terminal_capacity,context_guard,deadline=None):
        return estimate_word_arena(self.words,8,len(self.coordinates)*len(self.moves),
            self.domain,32/self.slots,inventory,peers,terminal_capacity,context_guard,deadline=deadline)

    def shorten_to_capacity(self,history_limit,check,*,receipt=None):
        """Optional exact positive relations, never a graph-name rule."""
        from .positive_map_words import positive_inverse_words
        from .structural_storage import ProofUnavailable
        if type(history_limit) is not int or not 2<=history_limit<self.history:return None
        # Composition is apply b then a for rows acting on source indices.
        def compose(a,b):
            check();return tuple(b[i] for i in a)
        try:
            words=positive_inverse_words(tuple(range(len(self.coordinates))),self.moves,self.inverses,
                self.period,history_limit*self.period-1,compose,lambda a:a,check,receipt=receipt)
        except (ProofUnavailable,MemoryError):return None
        if words is None:return None
        result=replace(self,bounds=tuple(map(len,words)),positive_words=words)
        return result if result.history<=history_limit and result.slots>self.slots else None

    @classmethod
    def compile(cls,graph):
        if graph.action_kind!="permutation":return None
        rows=graph.action["generators"];active=[]
        for i in range(graph.state_elements):
            if any(row[i]!=i for row in rows):
                active.append(i)
                if len(active)>20:return None
        coords=tuple(active)
        n=len(coords)
        if not 2<=n<=20 or len({graph.start[i] for i in coords})!=n:return None
        index={p:i for i,p in enumerate(coords)};identity=tuple(range(n))
        moves=tuple(dict.fromkeys(tuple(index[row[p]] for p in coords) for row in rows))
        moves=tuple(row for row in moves if row!=identity)
        if not moves or any(sum(x>y for i,x in enumerate(row) for y in row[i+1:])%2!=1 for row in moves):return None
        values=tuple(inverse_order(row) for row in moves);support=set(moves)
        bounds=tuple(1 if inverse in support else order-1 for inverse,order in values)
        plan=cls(coords,moves,tuple(inverse for inverse,_ in values),bounds,factorial(n),
                 full_symmetric_from_transpositions(moves,n))
        return plan if plan.history>1 and plan.slots else None


def rolling_reference(neighbors,grades,root,period,radius):
    """General cyclic-grade J retained target layers, independent oracle."""
    j=(radius+1)//period
    if period<2 or j<1 or grades[root]!=0:return None
    colors=[0]*len(neighbors);colors[root]=1
    incoming=[[] for _ in neighbors]
    for u,adj in enumerate(neighbors):
        for v in adj:
            if grades[v]!=(grades[u]+1)%period:raise ValueError("grade")
            incoming[v].append(u)
    out=[{root}];seen={root};t=0
    while True:
        source=t%period;target=(t+1)%period
        current_slot=1+(t//period)%j;target_slot=1+((t+1)//period)%j
        following=set()
        for v in range(len(neighbors)):
            if grades[v]!=target:continue
            if colors[v]:
                if colors[v]==target_slot:colors[v]=0
                continue
            if any(grades[u]==source and colors[u]==current_slot for u in incoming[v]):
                colors[v]=target_slot;following.add(v)
        if not following:return out
        assert not seen&following;seen|=following;out.append(following);t+=1
