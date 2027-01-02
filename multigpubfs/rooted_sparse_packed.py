"""Compact exact rooted modular box, without dense basis or transition maps."""
from struct import pack, unpack_from
from time import monotonic
from collections import deque
from sys import getsizeof
from .graph_definition import I64_MAX
from .affine_coordinates import AffineBudgetExceeded
from .structural_storage import ProofStorage,ProofStorageExceeded,optional_proof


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
    if synchronize:
        storage.fits(width*(getsizeof((0,0))+getsizeof(0)*8+storage.pointer*12))
    bias_classes=[0]*width if synchronize else None;bias_count=0
    sparse_bytes=0
    def sparse_matrix(matrix,*,discover=False):
        nonlocal sparse_bytes
        # A label's physical rows are shared by all columns. The row
        # cache is optional: under a tight host lease we still enumerate
        # the original row directly, with exactly the same output.
        result=[];bytes_=0
        cell=getsizeof((0,0))+2*getsizeof(q)+2*storage.pointer
        row_cap=storage.tuple_bytes(n)+n*cell
        for i in range(n):
            row=matrix[i*n:(i+1)*n]
            if discover and q&(q-1) and sum(map(abs,row))*(q-1)>I64_MAX:return None
            try:storage.fits(bytes_+row_cap+getsizeof(row))
            except ProofStorageExceeded:cache=None
            else:cache=[]
            for j,v in enumerate(row):
                x=v%q
                if x:
                    if discover:dependents[j].add(i)
                    if cache is not None:cache.append((j,x))
            # A full row does not eliminate any coefficient visits.
            if cache is not None and len(cache)<n:
                terms=tuple(cache);bytes_+=getsizeof(terms)+len(terms)*cell+storage.pointer
            else:terms=None
            result.append(terms)
        sparse_bytes=bytes_
        return result
    def terms_for(rows,matrix,row):
        terms=rows[row]
        return terms if terms is not None else enumerate(matrix[row*n:(row+1)*n])
    def delta(rows,matrix,i):
        row,col=divmod(i,c)
        return (sum(v*root[j*c+col] for j,v in terms_for(rows,matrix,row))-root[i])%q
    for g in moves:
        check()
        if g["modulo"]!=q:return None
        rows=None;matrix=g["matrix"];rows=sparse_matrix(matrix,discover=True)
        if rows is None:return None
        # The exact root bias partition is obtained on the same pass.
        ids={};new=[]
        for i in range(width):
            d=delta(rows,matrix,i)
            if d:variable.add(i)
            if synchronize:
                old=bias_classes[i]
                new.append(0 if old==0 and d==0 else ids.setdefault((old,d),len(ids)+1))
        if synchronize:bias_classes=new;bias_count=len(ids)
    queue=deque(variable)
    while queue:
        check();src,col=divmod(queue.popleft(),c)
        for dst in dependents[src]:
            pos=dst*c+col
            if pos not in variable:variable.add(pos);queue.append(pos)
    pivots=tuple(sorted(variable));rank=len(pivots)
    classes=None
    if synchronize:
        if rank==0 or bias_count>=rank:return None
        classes=bias_classes;count=bias_count
        # Root-relative equality partition with a distinguished zero
        # coordinate. Starting from the bias partition, each exact label signature
        # can only split a prior class. Store hashes/indexes rather than
        # all dense row signatures; equality is always rechecked.
        while True:
            check();before=count
            for g in moves:
                check();rows=None;matrix=g["matrix"];rows=sparse_matrix(matrix)
                def signature(i):
                    row,col=divmod(i,c);sums=[0]*(count+1)
                    for j,v in terms_for(rows,matrix,row):
                        block=classes[j*c+col]
                        if block:sums[block]=(sums[block]+v)%q
                    return classes[i],delta(rows,matrix,i),tuple(sums[1:])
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
    wire=bytearray();rows=None;sparse_bytes=0
    def write(*values):
        nonlocal rows,sparse_bytes
        # The retained wire and the optional cache must fit together.
        # Discard the cache, not the proof, if those lifetimes overlap
        # a tight lease. Every subsequent row uses its raw coefficients.
        needed=4*len(values)
        try:storage.fits(sparse_bytes+needed)
        except ProofStorageExceeded:
            rows=[None]*n;sparse_bytes=0
        storage.retain(needed);wire.extend(pack("<"+"I"*len(values),*values))
    write(*root);write(*(tuple(b-1 if b else rank for b in classes) if synchronize else pivots))
    pivot_index={x:i for i,x in enumerate(pivots)}
    by_column=[[] for _ in range(c)]
    for i,p in enumerate(pivots):
        row,col=divmod(p,c);by_column[col].append((i,row))
    for g in moves:
        check();rows=None;matrix=g["matrix"];rows=sparse_matrix(matrix)
        at=len(wire);write(0);changed=0
        for i,dst in enumerate(pivots):
            check();row,col=divmod(dst,c);bias=delta(rows,matrix,dst);terms=[]
            if synchronize:
                sums=[0]*rank
                for j,v in terms_for(rows,matrix,row):
                    block=classes[j*c+col]
                    if block:sums[block-1]=(sums[block-1]+v)%q
                sums[i]=(sums[i]-1)%q
                terms=[(j,v) for j,v in enumerate(sums) if v]
            else:
                # Either visit the actual nonzeros or the admitted
                # coordinates of this physical column. Both enumerate
                # the same coefficients in increasing coordinate order.
                # Select by exact number of visits, not a density cutoff.
                if rows[row] is not None and len(rows[row])<len(by_column[col]):
                    diagonal=False
                    for j,v in rows[row]:
                        k=pivot_index.get(j*c+col)
                        if k is None:continue
                        if not diagonal and k>=i:
                            if k!=i:terms.append((i,q-1))
                            diagonal=True
                        if k==i:v=(v-1)%q
                        if v:terms.append((k,v))
                    if not diagonal:terms.append((i,q-1))
                else:
                    for k,j in by_column[col]:
                        v=(matrix[row*n+j]-int(i==k))%q
                        if v:terms.append((k,v))
            if bias or terms:
                changed+=1
                # The entire checked row is one binary write. It is
                # bounded by rank and preserves the canonical byte order.
                write(i,bias,len(terms),*(v for term in terms for v in term))
        wire[at:at+4]=pack("<I",changed)
    rows=None;sparse_bytes=0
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
    ideal=schema in (4,5)
    if ((schema,proof.get("adapter")) not in ((2,"matrix-rooted-sparse"),(3,"matrix-rooted-synchrony"),
            (4,"matrix-rooted-ideal"),(5,"matrix-rooted-synchrony-ideal"))
            or not 2<=q<1<<31 or not 0<=r<=w<=256
            or proof.get("digit_bits")!=(q-1).bit_length()
            or proof.get("full_reachable_orbit_certified") is not False):
        raise ValueError("ROOTED_SPARSE_SHAPE")
    uniform=max(1,(r*(q-1).bit_length()+7)//8)
    if ideal:
        div=proof.get("digit_divisors")
        if (not isinstance(div,list) or len(div)!=r or any(type(d)!=int or d<1 or q%d for d in div)
                or proof.get("packing")!="le-variable-ideal-bits-v1" or proof.get("domain_kind")!="closed-ideal-box"):
            raise ValueError("ROOTED_IDEAL_SHAPE")
        key=max(1,(sum((q//d-1).bit_length() for d in div)+7)//8)
        if key>=uniform or proof.get("key_bytes")!=key:raise ValueError("ROOTED_IDEAL_SHAPE")
    elif proof.get("key_bytes")!=uniform:raise ValueError("ROOTED_SPARSE_SHAPE")
    raw=bytes.fromhex(proof["rooted_program"]);at=0
    def read():
        nonlocal at
        if at+4>len(raw):raise ValueError("ROOTED_SPARSE_SHAPE")
        v=unpack_from("<I",raw,at)[0];at+=4;return v
    origin=[read() for _ in range(w)]
    if any(x>=q for x in origin):raise ValueError("ROOTED_SPARSE_SHAPE")
    if schema in (2,4):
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
            if ideal and bias%div[row]:raise ValueError("ROOTED_IDEAL_CLOSURE")
            previous=row;col=-1
            for _ in range(terms):
                j,v=read(),read()
                if not col<j<r or not 0<v<q:raise ValueError("ROOTED_SPARSE_SHAPE")
                if ideal and v*div[j]%div[row]:raise ValueError("ROOTED_IDEAL_CLOSURE")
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


def synchronize_rooted_sparse_certificate(proof,deadline=None):
    """Refine the exact support chart without rescanning physical matrices.

    The caller supplies the freshly compiled, graph-bound schema-2
    certificate from the same request. Its omitted rows are identities.
    Fixed physical coordinates are already proved zero in rooted digits.
    Returns the same canonical schema-3 certificate as direct compilation.
    """
    from .affine_packed import program_digest
    def check():
        if deadline is not None and monotonic()>=deadline:
            raise AffineBudgetExceeded("AFFINE_COMPILE_DEADLINE")
    storage=ProofStorage(check)
    if proof.get("schema")!=2 or proof.get("adapter")!="matrix-rooted-sparse":
        raise ValueError("ROOTED_SPARSE_SHAPE")
    q,r,w=proof["prime"],proof["rank_digits"],proof["original_elements"]
    if not r:return None
    storage.retain(getsizeof(b"")+len(proof["rooted_program"])//2)
    raw=bytes.fromhex(proof["rooted_program"])
    # One label's sparse delta rows and exact partition signatures at a
    # time. Each term can contribute at most one class coefficient.
    storage.fits(len(raw)//4*(getsizeof((0,0))+3*getsizeof(0)+8*storage.pointer)
                 +r*(getsizeof((0,0,()))+getsizeof({})+16*storage.pointer))
    origin=unpack_from("<"+"I"*w,raw);pivots=unpack_from("<"+"I"*r,raw,4*w)
    def labels():
        at=4*(w+r)
        for _ in proof["original_generators"]:
            check()
            changed=unpack_from("<I",raw,at)[0];at+=4
            rows={}
            for _ in range(changed):
                i,b,k=unpack_from("<III",raw,at);at+=12
                terms=tuple(unpack_from("<II",raw,at+8*j) for j in range(k));at+=8*k
                rows[i]=(b,terms)
            yield rows
        if at!=len(raw):raise ValueError("ROOTED_SPARSE_SHAPE")
    classes=[0]*r;count=0
    # Reuse the bias-only refinement to rule out independent coordinates
    # before processing any coefficient sums.
    for rows in labels():
        ids={};new=[]
        for i,z in enumerate(classes):
            b=rows.get(i,(0,()))[0]
            new.append(0 if z==0 and b==0 else ids.setdefault((z,b),len(ids)+1))
        classes=new;count=len(ids)
        if count>=r:return None
    def coefficient_signature(i,rows):
        b,terms=rows.get(i,(0,()))
        sums={}
        if classes[i]:sums[classes[i]]=1
        for j,a in terms:
            z=classes[j]
            if z:sums[z]=(sums.get(z,0)+a)%q
        return b,tuple(sorted((z,a) for z,a in sums.items() if a))
    while True:
        before=count
        for rows in labels():
            ids={};new=[]
            for i,z in enumerate(classes):
                check();b,terms=coefficient_signature(i,rows)
                new.append(0 if z==0 and b==0 and not terms else ids.setdefault((z,b,terms),len(ids)+1))
            classes=new;count=len(ids)
            if count>=r:return None
        if count==before:break
    reps={}
    for i,z in enumerate(classes):
        if z:reps.setdefault(z,i)
    mapping=[count]*w
    for i,z in zip(pivots,classes):
        if z:mapping[i]=z-1
    wire=bytearray();rows=None;sparse_bytes=0
    def write(*values):
        nonlocal rows,sparse_bytes
        # The retained wire and the optional cache must fit together.
        # Discard the cache, not the proof, if those lifetimes overlap
        # a tight lease. Every subsequent row uses its raw coefficients.
        needed=4*len(values)
        try:storage.fits(sparse_bytes+needed)
        except ProofStorageExceeded:
            rows=[None]*n;sparse_bytes=0
        storage.retain(needed);wire.extend(pack("<"+"I"*len(values),*values))
    write(*origin);write(*mapping)
    for rows in labels():
        at=len(wire);write(0);changed=0
        for z,i in reps.items():
            check();b,terms=coefficient_signature(i,rows)
            sums=dict(terms);sums[z]=(sums.get(z,0)-1)%q
            terms=sorted((j-1,a) for j,a in sums.items() if a)
            if b or terms:
                changed+=1;write(z-1,b,len(terms))
                for j,a in terms:write(j,a)
        wire[at:at+4]=pack("<I",changed)
    storage.fits(3*len(wire))
    out=dict(proof,schema=3,adapter="matrix-rooted-synchrony",rank_digits=count,
             key_bytes=max(1,(count*proof["digit_bits"]+7)//8),rooted_program=wire.hex())
    out.pop("program_digest")
    out["program_digest"]=program_digest(out)
    return out


@optional_proof
def residue_support_wire(proof,deadline=None):
    """Canonical sparse wire for the same independently verified unit box.

    Only the residue identity-basis adapter has exactly the schema-2
    rooted-support semantics; no comparison across other coordinate bases.
    Equality of full bytes, not just hashes or reported sizes, is required.
    """
    if proof.get("schema")!=1 or proof.get("adapter")!="matrix-residue":return None
    def check():
        if deadline is not None and monotonic()>=deadline:
            from .structural_storage import ProofUnavailable
            raise ProofUnavailable("RESIDUE_ALIAS_DEADLINE")
    storage=ProofStorage(check)
    q,r,w=proof["prime"],proof["rank_digits"],proof["original_elements"]
    pivots=proof["pivot_columns"];basis=proof["basis"];origin=proof["origin"]
    if (len(origin)!=w or len(pivots)!=r or pivots!=sorted(set(pivots))
            or any(not 0<=i<w for i in pivots)
            or len(basis)!=r or any(len(row)!=w or any(x!=int(j==i) for j,x in enumerate(row))
                                    for i,row in zip(pivots,basis))
            or proof["source_metadata"][3]!=0):
        return None
    storage.retain(4*(w+r))
    raw=bytearray(pack("<"+"I"*(w+r),*origin,*pivots))
    for matrix,bias in zip(proof["move_linear"],proof["move_deltas"],strict=True):
        check()
        if len(matrix)!=r or len(bias)!=r:return None
        storage.retain(4);at=len(raw);raw.extend(pack("<I",0));changed=0
        for i,(row,b) in enumerate(zip(matrix,bias)):
            if len(row)!=r:return None
            terms=[(j,(x-int(i==j))%q) for j,x in enumerate(row) if (x-int(i==j))%q]
            if b or terms:
                storage.retain(12+8*len(terms));changed+=1;raw.extend(pack("<III",i,b,len(terms)))
                for j,x in terms:raw.extend(pack("<II",j,x))
        raw[at:at+4]=pack("<I",changed)
    storage.fits(len(raw));return bytes(raw)
