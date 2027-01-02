"""Compact exact rooted modular box, without dense basis or transition maps."""
from struct import pack, unpack_from
from time import monotonic
from collections import deque
from sys import getsizeof
from .graph_definition import I64_MAX
from .affine_coordinates import AffineBudgetExceeded
from .structural_storage import ProofStorage


def compile_rooted_sparse_certificate(graph,deadline=None,*,synchronize=False):
    from .affine_packed import program_digest
    if graph.action_kind!="matrix" or not 1<=graph.state_elements<=256:return None
    def check():
        if deadline is not None and monotonic()>=deadline:raise AffineBudgetExceeded("AFFINE_COMPILE_DEADLINE")
    storage=ProofStorage(check)
    a=graph._data["action"];n,c=a["rows"],a["cols"];moves=a["generators"]
    q=moves[0]["modulo"];root=tuple(graph.start);width=len(root)
    if not 2<=q<1<<31 or any(not 0<=x<q for x in root):return None
    storage.fits(n*n*storage.pointer+width*storage.pointer*4)
    dependents=[set() for _ in range(n)];variable=set()
    def delta(matrix,i):
        row,col=divmod(i,c)
        return (sum(matrix[row*n+k]*root[k*c+col] for k in range(n))-root[i])%q
    for g in moves:
        check()
        if g["modulo"]!=q:return None
        m=g["matrix"]
        for i in range(n):
            row=m[i*n:(i+1)*n]
            if q&(q-1) and sum(map(abs,row))*(q-1)>I64_MAX:return None
            for j,v in enumerate(row):
                if v%q:dependents[j].add(i)
        for i in range(width):
            if delta(m,i):variable.add(i)
    queue=deque(variable)
    while queue:
        check();src,col=divmod(queue.popleft(),c)
        for dst in dependents[src]:
            pos=dst*c+col
            if pos not in variable:variable.add(pos);queue.append(pos)
    pivots=tuple(sorted(variable));rank=len(pivots)
    classes=None
    if synchronize:
        if rank==0:return None
        classes=[0]*width;count=0
        # Root-relative equality partition with a distinguished zero
        # coordinate. Starting from all zero, each exact label signature
        # can only split a prior class. Store hashes/indexes rather than
        # all dense row signatures; equality is always rechecked.
        storage.fits(width*(getsizeof((0,0))+getsizeof(0)*8+storage.pointer*12))
        while True:
            check();before=count
            for g in moves:
                check();m=g["matrix"]
                def signature(i):
                    row,col=divmod(i,c);sums=[0]*(count+1)
                    for j in range(n):
                        block=classes[j*c+col]
                        if block:sums[block]=(sums[block]+m[row*n+j])%q
                    return classes[i],delta(m,i),tuple(sums[1:])
                hashes=[];representative=[width]*width
                for i in range(width):
                    check();sig=signature(i)
                    if sig[0]==0 and sig[1]==0 and not any(sig[2]):continue
                    hashes.append((hash(sig),i))
                hashes.sort();at=0
                while at<len(hashes):
                    end=at+1
                    while end<len(hashes) and hashes[end][0]==hashes[at][0]:end+=1
                    reps=[]
                    for _,i in hashes[at:end]:
                        check();sig=signature(i)
                        rep=next((j for j in reps if signature(j)==sig),None)
                        if rep is None:rep=i;reps.append(i)
                        representative[i]=rep
                    at=end
                ids={};new=[]
                for rep in representative:
                    new.append(0 if rep==width else ids.setdefault(rep,len(ids)+1))
                classes=new;count=len(ids)
                # Refinement only splits; support-fixed coordinates
                # remain zero. Reaching the support rank proves no gain.
                if count>=rank:return None
            if count==before:break
        if count>=rank:return None
        rank=count;seen=set();reps=[]
        for i,b in enumerate(classes):
            if b and b not in seen:seen.add(b);reps.append(i)
        pivots=tuple(reps)
        if len(pivots)!=rank:raise ValueError("ROOTED_SYNCHRONY_SHAPE")
    # Encode one deterministic little-endian finite sparse program:
    # origin, pivots, then every original label's sorted changed rows.
    wire=bytearray()
    def write(*values):
        storage.retain(4*len(values));wire.extend(pack("<"+"I"*len(values),*values))
    write(*root);write(*(tuple(b-1 if b else rank for b in classes) if synchronize else pivots))
    for g in moves:
        check();m=g["matrix"]
        at=len(wire);write(0);changed=0
        for i,dst in enumerate(pivots):
            check();row,col=divmod(dst,c);bias=delta(m,dst);terms=[]
            if synchronize:
                sums=[0]*rank
                for j in range(n):
                    block=classes[j*c+col]
                    if block:sums[block-1]=(sums[block-1]+m[row*n+j])%q
                sums[i]=(sums[i]-1)%q
                terms=[(j,v) for j,v in enumerate(sums) if v]
            else:
                for j,src in enumerate(pivots):
                    v=m[row*n+src//c]%q if src%c==col else 0
                    v=(v-int(i==j))%q
                    if v:terms.append((j,v))
            if bias or terms:
                changed+=1;write(i,bias,len(terms))
                for j,v in terms:write(j,v)
        wire[at:at+4]=pack("<I",changed)
    storage.fits(3*len(wire))
    bits=(q-1).bit_length()
    proof=dict(schema=3 if synchronize else 2,prime=q,rank_digits=rank,digit_bits=bits,
               key_bytes=max(1,(rank*bits+7)//8),original_elements=width,
               adapter="matrix-rooted-synchrony" if synchronize else "matrix-rooted-sparse",original_generators=graph.generator_names,
               packing="le-bitstring-bytes-v1",full_reachable_orbit_certified=False,
               domain_kind="closed-modular-box",source_graph_digest=graph.digest(),
               rooted_program=wire.hex())
    proof["program_digest"]=program_digest(proof)
    return proof


def compact_shape(proof,reduced=False,*,label_rows=False,decode_nnz=False):
    """Validate bounded binary layout; count actual rows/nnz and aliases."""
    q,r,w=proof["prime"],proof["rank_digits"],proof["original_elements"]
    schema=proof.get("schema")
    if ((schema,proof.get("adapter")) not in ((2,"matrix-rooted-sparse"),(3,"matrix-rooted-synchrony"))
            or not 2<=q<1<<31 or not 0<=r<=w<=256
            or proof.get("digit_bits")!=(q-1).bit_length()
            or proof.get("key_bytes")!=max(1,(r*(q-1).bit_length()+7)//8)
            or proof.get("full_reachable_orbit_certified") is not False):
        raise ValueError("ROOTED_SPARSE_SHAPE")
    raw=bytes.fromhex(proof["rooted_program"]);at=0
    def read():
        nonlocal at
        if at+4>len(raw):raise ValueError("ROOTED_SPARSE_SHAPE")
        v=unpack_from("<I",raw,at)[0];at+=4;return v
    origin=[read() for _ in range(w)]
    if any(x>=q for x in origin):raise ValueError("ROOTED_SPARSE_SHAPE")
    if schema==2:
        pivots=[read() for _ in range(r)]
        if pivots!=sorted(set(pivots)) or any(x>=w for x in pivots):raise ValueError("ROOTED_SPARSE_SHAPE")
        decoder=r
    else:
        mapping=[read() for _ in range(w)];seen=set()
        for b in mapping:
            if b>r:raise ValueError("ROOTED_SPARSE_SHAPE")
            if b<r and b not in seen:
                if b!=len(seen):raise ValueError("ROOTED_SPARSE_SHAPE")
                seen.add(b)
        if len(seen)!=r:raise ValueError("ROOTED_SPARSE_SHAPE")
        decoder=sum(b<r for b in mapping)
    labels=[];seen=set();nnz=changed=0;row_counts=[]
    for label in range(len(proof["original_generators"])):
        begin=at;rows=read();count=0;previous=-1
        if rows>r:raise ValueError("ROOTED_SPARSE_SHAPE")
        for _ in range(rows):
            row,bias,terms=read(),read(),read()
            if not previous<row<r or bias>=q or terms>r or not (bias or terms):
                raise ValueError("ROOTED_SPARSE_SHAPE")
            previous=row;col=-1
            for _ in range(terms):
                j,v=read(),read()
                if not col<j<r or not 0<v<q:raise ValueError("ROOTED_SPARSE_SHAPE")
                col=j
            count+=terms
        key=raw[begin:at]
        if reduced and (rows==0 or key in seen):continue
        seen.add(key);labels.append(label);nnz+=count;changed+=rows
        if label_rows:row_counts.append(rows)
    if at!=len(raw):raise ValueError("ROOTED_SPARSE_SHAPE")
    if not labels:
        if not proof["original_generators"]:raise ValueError("ROOTED_SPARSE_SHAPE")
        labels=[0]
        if label_rows:row_counts=[0]
    shape=(labels,nnz,changed,len(raw))
    return (*shape,*([row_counts] if label_rows else []),*([decoder] if decode_nnz else []))
