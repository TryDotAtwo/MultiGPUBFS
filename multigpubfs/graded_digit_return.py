"""Symbolic checks of positive return witnesses on layered digit machines.

Composition is exact on every digit word, not tested on sampled states.
The finite proof may decline under the caller's resource lease.
"""
from sys import getsizeof
from .structural_storage import ProofUnavailable,optional_proof


@optional_proof
def verify_machine_returns(machine,storage,*,lease,receipt=None):
    """Verify positive inverse returns on the actual compiled transducer.

    A same-label order certificate is proved by repeated squaring of
    canonical residual transducers. A direct inverse is proved by the
    composition of the corresponding actual labels.
    """
    if lease is not None and (type(lease) is not int or lease<0):raise ValueError("GRADED_RETURN_LEASE")
    g=machine.grade;radices=g.radices;n=len(radices);work=0;status="DEFERRED"
    def add(k):
        nonlocal work
        storage.check()
        if lease is not None and work+k>lease:raise ProofUnavailable("GRADED_RETURN_WORK_LEASE")
        work+=k
    # Node 0 is the unique terminal. Each level interns a complete row of
    # (output, successor canonical node), so equality of IDs is exact
    # semantic equality of the induced residual map.
    levels=[n];rows=[()];tables=[{} for _ in radices]
    def intern(i,row):
        add(len(row));old=tables[i].get(row)
        if old is not None:return old
        state=len(rows)
        storage.retain(getsizeof(row)+sum(map(getsizeof,row))+getsizeof(state)+storage.pointer)
        rows.append(row);levels.append(i);tables[i][row]=state
        return state
    try:
        identity=[0]*(n+1)
        for i in range(n-1,-1,-1):
            identity[i]=intern(i,tuple((d,identity[i+1]) for d in range(radices[i])))
        canonical={0:0}
        for s in sorted(range(1,len(machine.levels)),key=lambda q:-machine.levels[q]):
            i=machine.levels[s]
            row=tuple((y,canonical[q]) for y,q in machine.edges[machine.offsets[s]:machine.offsets[s]+radices[i]])
            canonical[s]=intern(i,row)
        starts=tuple(canonical[x] for x in machine.starts)
        cache={}
        def compose(a,b):
            # Apply b, then a.
            add(1);i=levels[a]
            if i!=levels[b]:raise RuntimeError("GRADED_RETURN_LEVEL")
            if a==identity[i]:return b
            if b==identity[i]:return a
            key=(a,b)
            old=cache.get(key)
            if old is not None:return old
            result=intern(i,tuple((z,compose(p,q)) for y,q in rows[b] for z,p in (rows[a][y],)))
            storage.retain(getsizeof(key)+getsizeof(result)+storage.pointer)
            cache[key]=result;return result
        def power(a,k):
            result=identity[0]
            while k:
                add(1)
                if k&1:result=compose(a,result)
                k//=2
                if k:a=compose(a,a)
            return result
        actual={row:i for i,row in enumerate(g.moves)}
        for i,(a,bound) in enumerate(zip(starts,g.return_bounds)):
            if bound==1 and g.inverse_moves[i] in actual:
                j=actual[g.inverse_moves[i]]
                if compose(starts[j],a)!=identity[0] or compose(a,starts[j])!=identity[0]:
                    raise RuntimeError("GRADED_RETURN_DIRECT_WITNESS")
            elif power(a,bound+1)!=identity[0]:
                raise RuntimeError("GRADED_RETURN_POWER_WITNESS")
        status="CERTIFIED";return True
    finally:
        if receipt is not None:receipt.update(status=status,work=work,nodes=len(rows))
