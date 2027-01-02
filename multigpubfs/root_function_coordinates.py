"""Exact rooted-functional tuple coordinates without faithful group closure."""
from dataclasses import dataclass
from sys import getsizeof
from .structural_storage import ProofUnavailable


@dataclass(frozen=True)
class RootFunctionCodec:
    representative: int
    table: tuple

    @property
    def radix(self):return (len(self.table),)

    @property
    def domain(self):return len(self.table)

    def encode(self,codes,check=lambda:None):
        check()
        if len(codes)!=len(self.table[0]):return None
        x=codes[self.representative]
        if not 0<=x<len(self.table) or tuple(codes)!=self.table[x]:return None
        return (x,)

    def decode(self,digits,check=lambda:None):
        check()
        if len(digits)!=1 or not 0<=digits[0]<len(self.table):raise ValueError("ROOT_FUNCTION_DIGIT")
        return self.table[digits[0]]


def compile_root_function(rows,moves,storage,*,lease,receipt=None):
    """Certify a single rooted local factor determining the full tuple.

    A transitive local action has a surjective projection from the
    rooted tuple orbit. A successful functional representative must
    have maximal local domain size. If any maximum-size factor works,
    every maximum-size factor does (its induced map from the successful
    representative is a bijection). Hence no family-dependent choice
    or repeated representative search is needed.

    Record actual synchronized tuples by traversing the representative
    and check every distinct original action. Two reached tuples with
    the same representative but different dependent values refute this
    particular one-source representation, not other product charts.
    """
    sizes=tuple(map(len,rows));moves=tuple(moves)
    if not sizes or not moves or any(n<=0 for n in sizes):return None
    rep=max(range(len(sizes)),key=lambda k:sizes[k]);n=sizes[rep];work=0;status="DEFERRED"
    def charge(k):
        nonlocal work
        storage.check()
        if work+k>lease:raise ProofUnavailable("ROOT_FUNCTION_LEASE")
        work+=k
    try:
        # Geometric label collisions are a necessary condition for
        # a surjective homomorphism out of the representative.
        distinct=tuple(dict.fromkeys(moves));by={}
        for move in distinct:
            charge(1)
            if len(move)!=len(sizes):status="INVALID";return None
            prior=by.get(move[rep])
            if prior is not None and prior!=move:status="LABEL_COLLISION";return None
            by[move[rep]]=move
        # Validate actual representative permutations (native gather
        # must be bijective), and total dependent maps. The closure
        # evidence then proves all induced dependent maps are exact.
        validated=set()
        for move in distinct:
            for m,q in zip(move,sizes):
                if len(m)!=q:status="INVALID";return None
                if (m,q) in validated:continue
                charge(q);storage.fits(q*storage.pointer*2)
                if any(not 0<=x<q for x in m) or len(set(m))!=q:status="NONREVERSIBLE";return None
                validated.add((m,q))
        storage.fits(n*(storage.tuple_bytes(len(sizes))+4*storage.pointer))
        root=(0,)*len(sizes);table=[None]*n;table[0]=root;todo=[0]
        for x in todo:
            state=table[x]
            for move in distinct:
                charge(len(sizes))
                child=tuple(m[v] for m,v in zip(move,state));y=child[rep]
                if table[y] is None:
                    storage.retain(getsizeof(child)+4*storage.pointer);table[y]=child;todo.append(y)
                elif table[y]!=child:
                    status="STATE_COLLISION";return None
        if len(todo)!=n:status="NONTRANSITIVE";return None
        # Surjectivity for every local catalogue follows from all
        # reached labelled words and its extraction; ensure supplied
        # catalogues satisfy that contract even for standalone calls.
        for i,q in enumerate(sizes):
            charge(n);storage.fits(n*storage.pointer*2)
            if len({state[i] for state in table})!=q:status="NONTRANSITIVE";return None
        charge(n);storage.retain(n*(storage.tuple_bytes(1)+storage.pointer))
        from .schreier_digits import DigitBlocks
        codec=RootFunctionCodec(rep,tuple(table))
        status="CERTIFIED"
        return DigitBlocks(codec,((0,1),),(tuple((j,) for j in range(n)),),
                           tuple((m[rep],) for m in moves),work,0)
    except (ProofUnavailable,MemoryError):return None
    finally:
        if receipt is not None:receipt.update(work=work,status=status,representative=rep,domain=n)
