"""Closed global binary functions on a finite categorical product.

The rooted categorical indicators are idempotent and mutually exclusive.
Use the canonical anchored polynomial basis, not a Boolean truth table
over every full physical tuple.
"""
from collections import deque
from sys import getsizeof

CONSTANT=()


def evaluate(poly,indices):
    out=0
    for term in poly:
        if all(indices[i]==a for i,a in term):out^=1
    return out


def _retain(poly,lease):
    lease.retain(getsizeof(poly))
    for monomial in poly:
        lease.retain(getsizeof(monomial)+len(monomial)*lease.storage.pointer)


def _merge(a,b):
    # Both terms are sorted and contain at most one value per coordinate.
    i=j=0;out=[]
    while i<len(a) and j<len(b):
        if a[i][0]<b[j][0]:out.append(a[i]);i+=1
        elif b[j][0]<a[i][0]:out.append(b[j]);j+=1
        else:
            if a[i][1]!=b[j][1]:return None
            out.append(a[i]);i+=1;j+=1
    out.extend(a[i:]);out.extend(b[j:]);return tuple(out)


def multiply(a,b,lease):
    if not a or not b:return frozenset()
    out=set()
    for x in a:
        for y in b:
            lease.charge(1+len(x)+len(y))
            v=_merge(x,y)
            if v is None:continue
            if v in out:out.remove(v)
            else:
                lease.storage.fits(getsizeof(out)+getsizeof(v)+len(v)*lease.storage.pointer)
                out.add(v)
    return frozenset(out)


def indicator_bank(row,table,lease):
    """All nonbase output indicators on one exact local Cartesian grid.

    Pack simultaneous Boolean truth values into a Python bit integer.
    The anchored Möbius transform XORs each nonbase entry with its
    zero-coordinate counterpart, once per source coordinate. No 2^k
    independent subset enumeration for each tuple is needed.
    """
    sources=row[2]
    lease.storage.fits(len(table)*(4*lease.storage.pointer+getsizeof(0)))
    coeff={}
    for point,value in table.items():
        lease.charge(1+value//64)
        coeff[point]=1<<value
    for j in range(len(sources)):
        for point in coeff:
            if point[j]:
                base=point[:j]+(0,)+point[j+1:]
                lease.charge(1+max(coeff[point].bit_length(),coeff[base].bit_length())//64)
                coeff[point]^=coeff[base]
    output={}
    for point,mask in coeff.items():
        lease.charge(1+len(sources))
        term=tuple((i,a) for i,a in zip(sources,point,strict=True) if a)
        mask&=~1 # the base output indicator is not a polynomial generator
        while mask:
            value=(mask&-mask).bit_length()-1;mask&=mask-1
            lease.charge()
            bucket=output.setdefault(value,set())
            lease.storage.fits(getsizeof(output)+getsizeof(bucket)+getsizeof(term))
            bucket.add(term)
    result={value:frozenset(poly) for value,poly in output.items()}
    for poly in result.values():_retain(poly,lease)
    return result


class _Basis:
    def __init__(self):self.features=[];self.pivots={}

    def add(self,poly,lease):
        if CONSTANT in poly:raise RuntimeError("FINITE_POLYNOMIAL_NONNORMALIZED")
        value=set(poly);coeff=0
        while value:
            lease.charge(len(value))
            pivot=max(value)
            known=self.pivots.get(pivot)
            if known is None:
                i=len(self.features);self.features.append(poly)
                reduced=frozenset(value)
                _retain(poly,lease);_retain(reduced,lease)
                self.pivots[pivot]=(reduced,coeff^(1<<i))
                return 1<<i,i
            reduced,mask=known
            lease.charge(len(reduced))
            value.symmetric_difference_update(reduced);coeff^=mask
        return coeff,None


def compile_polynomial_program(domains,rules,tables,by_target,lease,generators):
    """Minimal invariant linear span containing the chosen injection bits.

    The canonical polynomial basis is independent on the complete box.
    Every pullback is exact substitution in the categorical algebra.
    New independent functions are necessary for closure of this span.
    """
    basis=_Basis();queue=deque();output=[];banks={}
    def add(poly):
        coeff,new=basis.add(poly,lease)
        if new is not None:
            output.append({});queue.append(new)
        return coeff
    seed_features=[]
    for i,d in enumerate(domains):
        bits=[]
        for bit in range((len(d)-1).bit_length()):
            lease.charge(len(d))
            code=sum(((a>>bit)&1)<<a for a in range(len(d)))
            poly=frozenset(((i,a),) for a in range(1,len(d)) if a>>bit&1)
            before=len(basis.features)
            if add(poly)!=(1<<before) or len(basis.features)!=before+1:
                raise RuntimeError("FINITE_POLYNOMIAL_SEED_BASIS")
            bits.append(code)
        seed_features.append(tuple(bits))
    def bank(label,target):
        key=by_target[target][label]
        if key not in banks:
            banks[key]=indicator_bank(rules[key],tables[key],lease)
        return banks[key]
    def pullback(poly,label):
        result=set()
        for monomial in sorted(poly):
            part=frozenset((CONSTANT,))
            for target,value in monomial:
                part=multiply(part,bank(label,target).get(value,frozenset()),lease)
                if not part:break
            lease.charge(len(part))
            lease.storage.fits(getsizeof(result)+getsizeof(part))
            result.symmetric_difference_update(part)
        bias=int(CONSTANT in result)
        result.discard(CONSTANT)
        return bias,frozenset(result)
    while queue:
        feature=queue.popleft();poly=basis.features[feature]
        for label in range(generators):
            lease.charge()
            bias,component=pullback(poly,label)
            output[feature][label]=(bias,add(component))
    return tuple(seed_features),tuple(basis.features),output


# The same categorical algebra over a prime field. A larger characteristic
# can require fewer invariant features; binary is not a mathematical limit.
def field_evaluate(poly,indices,prime):
    return sum(coef for term,coef in poly if all(indices[i]==a for i,a in term))%prime


def _add_scaled(target,source,scale,prime,lease):
    for term,coef in source.items():
        lease.charge()
        value=(target.get(term,0)+scale*coef)%prime
        if value:
            if term not in target:lease.storage.fits(getsizeof(target)+getsizeof(term)+getsizeof(value))
            target[term]=value
        else:target.pop(term,None)


def _field_retain(poly,lease):
    lease.retain(getsizeof(poly))
    for term in poly:lease.retain(getsizeof(term)+len(term)*lease.storage.pointer)


def _field_multiply(a,b,prime,lease):
    out={}
    for x,c in a.items():
        for y,d in b.items():
            lease.charge(2+len(x)+len(y))
            term=_merge(x,y)
            if term is None:continue
            value=(out.get(term,0)+c*d)%prime
            if value:
                lease.storage.fits(getsizeof(out)+getsizeof(term)+getsizeof(value))
                out[term]=value
            else:out.pop(term,None)
    return out


def _field_indicator_bank(row,table,prime,lease):
    sources=row[2];lease.storage.fits(len(table)*(getsizeof({})+4*lease.storage.pointer))
    coeff={point:{value:1} for point,value in table.items()}
    for j in range(len(sources)):
        for point in coeff:
            if point[j]:
                base=point[:j]+(0,)+point[j+1:]
                _add_scaled(coeff[point],coeff[base],-1,prime,lease)
    output={}
    for point,values in coeff.items():
        lease.charge(1+len(sources));term=tuple((i,a) for i,a in zip(sources,point,strict=True) if a)
        for value,c in values.items():
            lease.charge()
            if value:output.setdefault(value,{})[term]=c
    for poly in output.values():_field_retain(poly,lease)
    return output


class _FieldBasis:
    def __init__(self,prime):self.prime=prime;self.features=[];self.pivots={}

    def add(self,poly,lease):
        p=self.prime
        if CONSTANT in poly:raise RuntimeError("FINITE_POLYNOMIAL_NONNORMALIZED")
        value=dict(poly);coeff={}
        while value:
            lease.charge(len(value));pivot=max(value);scale=value[pivot]
            known=self.pivots.get(pivot)
            if known is None:
                i=len(self.features);self.features.append(tuple(sorted(poly.items())))
                inv=pow(scale,-1,p)
                reduced={m:c*inv%p for m,c in value.items()}
                representation={j:-c*inv%p for j,c in coeff.items()};representation[i]=inv
                _field_retain(poly,lease);_field_retain(reduced,lease)
                lease.retain(getsizeof(representation)+len(representation)*3*lease.storage.pointer)
                self.pivots[pivot]=(reduced,representation)
                return ((i,1),),i
            reduced,representation=known
            _add_scaled(value,reduced,-scale,p,lease)
            _add_scaled(coeff,representation,scale,p,lease)
        return tuple(sorted(coeff.items())),None


def compile_field_polynomial_program(domains,rules,tables,by_target,lease,generators,prime):
    if prime<=2:return None
    basis=_FieldBasis(prime);queue=deque();output=[];banks={}
    def add(poly):
        coeff,new=basis.add(poly,lease)
        if new is not None:output.append({});queue.append(new)
        return coeff
    seed_features=[]
    for i,d in enumerate(domains):
        if len(d)==1:seed_features.append(());continue
        before=len(basis.features)
        poly={((i,a),):a for a in range(1,len(d))}
        if add(poly)!=((before,1),) or len(basis.features)!=before+1:
            raise RuntimeError("FINITE_FIELD_POLYNOMIAL_SEED_BASIS")
        seed_features.append((1,))
    def bank(label,target):
        key=by_target[target][label]
        if key not in banks:banks[key]=_field_indicator_bank(rules[key],tables[key],prime,lease)
        return banks[key]
    while queue:
        feature=queue.popleft();poly=basis.features[feature]
        for label in range(generators):
            lease.charge();result={}
            for monomial,c in poly:
                part={CONSTANT:1}
                for target,value in monomial:
                    part=_field_multiply(part,bank(label,target).get(value,{}),prime,lease)
                    if not part:break
                _add_scaled(result,part,c,prime,lease)
            bias=result.pop(CONSTANT,0)
            output[feature][label]=(bias,add(result))
    return tuple(seed_features),tuple(basis.features),output
