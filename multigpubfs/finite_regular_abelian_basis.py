"""A finite rooted regular abelian action gives checked mixed cyclic digits."""
from math import gcd,lcm,prod
from sys import getsizeof
from .incoming_credit import _modular_reduce
from .structural_storage import optional_proof


@optional_proof
def acquire_abelian_index(maps,n,lease):
    """Find a commuting transitive subset; derive its exact relation quotient.

    Each admitted generator strictly enlarges the actual rooted subgroup,
    hence at most log2(n) are selected. Its cosets give one triangular
    relative-order relation, not one relation per state and original label.
    """
    if n<2:return None
    lease.storage.fits(n*(8*lease.storage.pointer))
    selected=[];representatives={0:()};relations=[]
    for m in maps:
        lease.charge()
        if len(m)!=n or not m or not 0<=m[0]<n:continue
        if m[0] in representatives:continue
        lease.charge(n)
        lease.storage.fits(n*(5*lease.storage.pointer+getsizeof(n)))
        if len(set(m))!=n or any(not 0<=x<n for x in m):continue
        compatible=True
        for g in selected:
            lease.charge(n)
            if any(m[g[x]]!=g[m[x]] for x in range(n)):
                compatible=False;break
        if not compatible:continue
        lease.storage.fits(n*(lease.storage.tuple_bytes(len(selected)+1)+
                              10*lease.storage.pointer+getsizeof(n)))
        lease.storage.retain(getsizeof(m)+lease.storage.pointer)
        prior=representatives;old=tuple(prior.items());x=m[0];d=1
        representatives={v:e+(0,) for v,e in old}
        coset=tuple(m[v] for v,_ in old);lease.charge(len(old))
        while x not in prior:
            for v,(_,e) in zip(coset,old,strict=True):
                lease.charge()
                if v in representatives:return None
                lease.storage.fits((len(representatives)+1)*
                    (lease.storage.tuple_bytes(len(selected)+1)+5*lease.storage.pointer))
                representatives[v]=e+(d,)
            x=m[x];d+=1;lease.charge(len(coset));coset=tuple(m[v] for v in coset)
        if len(representatives)!=d*len(prior):return None
        relations=[r+(0,) for r in relations]
        relations.append(tuple(-v for v in prior[x])+(d,))
        selected.append(m)
        if len(representatives)==n:break
    if len(representatives)!=n:return None
    q=1
    for m in selected:
        x=m[0];order=1
        while x!=0:
            lease.charge();x=m[x];order+=1
        q=lcm(q,order)
    k=len(selected)
    if q<2:return None
    matrix=tuple(r[i]%q for i in range(k) for r in relations)
    def tick():lease.charge(k)
    _,diag,U,_=_modular_reduce(matrix,k,q,tick,transform=True)
    orders=tuple(gcd(q,d) for d in diag)
    active=tuple(i for i,d in enumerate(orders) if d>1)
    if prod(orders)!=n:raise RuntimeError("ABELIAN_RELATION_QUOTIENT")
    codes=[]
    for v in range(n):
        lease.charge(k*k)
        z=representatives[v]
        codes.append(tuple(sum(a*b for a,b in zip(U[i],z))%orders[i] for i in active))
    if len(set(codes))!=n or any(codes[0]):raise RuntimeError("ABELIAN_INDEX_INJECTION")
    # Disjoint prime parts can occupy one cyclic digit. This reduces
    # native row count without increasing the sum of actual bit widths.
    orders=[orders[i] for i in active]
    while True:
        offer=None
        for i,a in enumerate(orders):
            for j in range(i+1,len(orders)):
                lease.charge();b=orders[j]
                if gcd(a,b)!=1:continue
                gain=(a-1).bit_length()+(b-1).bit_length()-(a*b-1).bit_length()
                key=(gain,-i,-j)
                if offer is None or key>offer[0]:offer=key,i,j
        if offer is None:break
        _,i,j=offer;a,b=orders[i],orders[j];inv=pow(a,-1,b)
        transformed=[]
        for v in codes:
            lease.charge(len(orders))
            x=v[i]+a*((v[j]-v[i])*inv%b)
            transformed.append(tuple(x if k==i else z for k,z in enumerate(v) if k!=j))
        codes=transformed;orders[i]*=b;orders.pop(j)
    if prod(orders)!=n or len(set(codes))!=n:raise RuntimeError("ABELIAN_CRT_INJECTION")
    return tuple(orders),tuple(codes)


def verify_index_codes(domains,orders,codes,lease):
    """Validate a complete root-based product injection, not a claimed action."""
    if len(orders)!=len(codes) or len(orders)!=len(domains):return False
    for domain,ds,rows in zip(domains,orders,codes,strict=True):
        lease.charge()
        if any(type(d) is not int or d<2 for d in ds) or prod(ds)!=len(domain):return False
        if len(rows)!=len(domain) or len(rows[0])!=len(ds) or any(rows[0]):return False
        for row in rows:
            lease.charge(1+len(ds))
            if len(row)!=len(ds) or any(type(x) is not int or not 0<=x<d
                                       for x,d in zip(row,ds)):return False
        lease.storage.fits(len(rows)*(5*lease.storage.pointer+getsizeof(0)))
        if len(set(rows))!=len(rows):return False
    return True


def acquire_box_index(domains,rules,tables,by_target,lease):
    """Use actual local root slices as candidates for abelian regular bases."""
    orders=[];codes=[];noncyclic=False
    for i,domain in enumerate(domains):
        lease.charge();n=len(domain)
        if n==1:
            orders.append(());codes.append(((),));continue
        def slices():
            seen=set()
            for key in by_target[i]:
                lease.charge();sources=rules[key][2]
                if i not in sources:continue
                signature=id(tables[key]),sources
                if signature in seen:continue
                seen.add(signature)
                pos=sources.index(i);point=[0]*len(sources);m=[]
                lease.storage.fits(lease.storage.tuple_bytes(n))
                for v in range(n):
                    lease.charge(1+len(sources));point[pos]=v
                    m.append(tables[key][tuple(point)])
                yield tuple(m)
        result=acquire_abelian_index(slices(),n,lease)
        if result is None:
            result=(n,),tuple((j,) for j in range(n))
        ds,index=result
        orders.append(ds);codes.append(index);noncyclic=noncyclic or len(ds)>1
        lease.storage.retain(getsizeof(ds)+getsizeof(index)+sum(map(getsizeof,index)))
    # This proposal adds an actual split alphabet, not another copy of
    # the cyclic-index lane. All other proposals remain in the portfolio.
    return (tuple(orders),tuple(codes)) if noncyclic else None


def abelian_index_program(domains,rules,tables,by_target,lease,*,supplied=None):
    """Affine pullbacks on heterogeneous product-index digits."""
    from .graph_definition import I64_MAX,I64_MIN
    if supplied is None:
        index=acquire_box_index(domains,rules,tables,by_target,lease)
        if index is None:return None
    else:
        index=supplied
    orders,codes=index
    if not verify_index_codes(domains,orders,codes,lease):return None
    q=1
    for ds in orders:
        for d in ds:
            lease.charge();q=lcm(q,d)
            if q>1<<31:return None
    if q<2:return None
    features=tuple((1,)*len(ds) for ds in orders);output=[{} for _ in features]
    # One lookup per actual unit digit. The complete product injection
    # guarantees that each unit vector is an existing physical symbol.
    units=[]
    for ds,rows in zip(orders,codes):
        lease.charge(len(rows)*max(1,len(ds)))
        lease.storage.fits(len(rows)*(5*lease.storage.pointer+getsizeof(0)))
        lookup={row:i for i,row in enumerate(rows)}
        units.append(tuple(lookup[tuple(int(k==j) for k in range(len(ds)))]
                           for j in range(len(ds))))
    verified={}
    for row,table in zip(rules,tables,strict=True):
        label,target,sources,_,_=row
        if not orders[target]:continue
        key=id(table),target,sources
        if key in verified:
            for k,value in enumerate(verified[key]):output[target][label,k]=value
            continue
        base=(0,)*len(sources);bias=codes[target][table[base]]
        source_digits=[]
        for j,source in enumerate(sources):
            for digit,m in enumerate(orders[source]):
                point=list(base);point[j]=units[source][digit]
                source_digits.append((j,source,digit,m,codes[target][table[tuple(point)]]))
        coeffs=[]
        for k,mi in enumerate(orders[target]):
            coeff=[]
            for j,source,digit,mj,image in source_digits:
                lease.charge();a=(image[k]-bias[k])%mi
                if a*mj%mi:return None
                c=(a*mj//mi)%mj
                if 2*c>mj:c-=mj
                if a:coeff.append((j,source,digit,a,c))
            physical_bias=(q//mi)*bias[k]
            if q&(q-1):
                low=high=physical_bias
                for _,source,digit,_,c in coeff:
                    extent=q-q//orders[source][digit]
                    low+=min(0,c*extent);high+=max(0,c*extent)
                if low<I64_MIN or high>I64_MAX:return None
            coeffs.append(coeff)
            output[target][label,k]=(physical_bias,tuple((s,d,c) for _,s,d,_,c in coeff if c))
        for point,value in table.items():
            for k,mi in enumerate(orders[target]):
                coeff=coeffs[k];lease.charge(1+len(coeff))
                predicted=bias[k]+sum(a*codes[s][point[j]][d] for j,s,d,a,_ in coeff)
                if predicted%mi!=codes[target][value][k]:return None
        lease.storage.retain(getsizeof(key)+lease.storage.tuple_bytes(len(orders[target]))+4*lease.storage.pointer)
        verified[key]=tuple(output[target][label,k] for k in range(len(orders[target])))
    return (q,features,output,"abelian-index"),index
