//! Positive return certificates directly on the admitted delta-CSR program.
//! No dense coordinates, inverse matrices, graph walks, or guessed orders.
use super::gcd;
use crate::permutation_bitmap::PackedAffine;
use std::mem::size_of;
use std::hash::Hasher;
use std::collections::hash_map::DefaultHasher;

struct Delta<'a>{bias:u32,columns:&'a [u32],values:&'a [u32]}
fn row(c:&PackedAffine,g:usize,i:usize)->Delta<'_>{
    let (bias,columns,values)=c.delta_row(g,i);Delta{bias,columns,values}
}
// A raw nonzero coefficient can be identically zero on the
// independently verified resident ideal. All identities here use
// the admissible product, including its homogeneous constant 1.
fn effective_term(c:&PackedAffine,j:usize,a:u32)->bool{
    if c.key_layout.is_none(){return a!=0;}
    u64::from(a)*u64::from(c.digit_geometry(j).2)%u64::from(c.prime)!=0
}
fn effective(c:&PackedAffine,d:&Delta<'_>)->bool{
    if c.key_layout.is_none(){return d.bias!=0||!d.columns.is_empty();}
    d.bias!=0||d.columns.iter().zip(d.values).any(|(&j,&a)|effective_term(c,j as usize,a))
}
fn zero_on_box(c:&PackedAffine,v:&[u64])->bool{
    if c.key_layout.is_none(){return v.iter().all(|&x|x==0);}
    v[c.rank_digits]==0&&(0..c.rank_digits).all(|j|
        v[j]*u64::from(c.digit_geometry(j).2)%u64::from(c.prime)==0)
}
fn add(v:&mut u64,a:u64,b:u64,q:u64){*v=(*v+a*b)%q;}
fn add_row(dst:&mut [u64],d:Delta<'_>,scale:u64,q:u64){
    for (&j,&a) in d.columns.iter().zip(d.values){add(&mut dst[j as usize],scale,u64::from(a),q);}
    let r=dst.len()-1;add(&mut dst[r],scale,u64::from(d.bias),q);
}
// E_b E_a and E_a+E_b+E_b E_a, where F=I+E in homogeneous coordinates.
// The fixed final homogeneous row has zero delta. Exact algebra over Z/q.
fn square(c:&PackedAffine,g:usize,tmp:&mut [u64],proceed:&impl Fn()->bool)->Option<(bool,bool,u64)>{
    let q=u64::from(c.prime);let mut nil=true;let mut involution=true;let mut divisor=q;
    for i in 0..c.rank_digits{
        if !proceed(){return None;}
        let d=row(c,g,i);if !effective(c,&d){continue;}divisor=gcd(divisor,u64::from(d.bias));
        for (&j,&a) in d.columns.iter().zip(d.values){divisor=gcd(divisor,if c.key_layout.is_none(){u64::from(a)}else{u64::from(a)*u64::from(c.digit_geometry(j as usize).2)});}
        tmp.fill(0);
        for (&j,&v) in d.columns.iter().zip(d.values){add_row(tmp,row(c,g,j as usize),u64::from(v),q);}
        nil &= zero_on_box(c,tmp);
        add_row(tmp,d,2,q);involution &= zero_on_box(c,tmp);
    }
    Some((nil,involution,q/divisor))
}
fn inverse_pair(c:&PackedAffine,a:usize,b:usize,tmp:&mut [u64],proceed:&impl Fn()->bool)->Option<bool>{
    let q=u64::from(c.prime);
    // If both maps are permutations, a fixed coordinate of one is fixed by
    // its inverse. Distinct changed-row supports strictly exclude a pair.
    if c.sparse_rows&&c.key_layout.is_none(){
        let support=|g:usize|&c.transition_columns[c.transition_offsets[g] as usize..c.transition_offsets[g+1] as usize];
        if support(a)!=support(b){return Some(false);}
    }else{for i in 0..c.rank_digits{if !proceed(){return None;}if effective(c,&row(c,a,i))!=effective(c,&row(c,b,i)){return Some(false);}}}
    for i in 0..c.rank_digits{
        if !proceed(){return None;}
        let d=row(c,b,i);if !effective(c,&d){continue;}
        tmp.fill(0);
        for (&j,&v) in d.columns.iter().zip(d.values){add_row(tmp,row(c,a,j as usize),u64::from(v),q);}
        add_row(tmp,row(c,a,i),1,q);add_row(tmp,d,1,q);
        if !zero_on_box(c,tmp){return Some(false);}
    }
    // One sided inverse on a finite, invariant box is a two-sided inverse.
    Some(true)
}
fn dag_order(c:&PackedAffine,g:usize,indegree:&mut [usize],distance:&mut [usize],queue:&mut Vec<usize>,proceed:&impl Fn()->bool)->Option<Option<u64>>{
    let r=c.rank_digits;let q=u64::from(c.prime);indegree.fill(0);distance.fill(0);queue.clear();
    for i in 0..r{if !proceed(){return None;}let d=row(c,g,i);for (&j,&a) in d.columns.iter().zip(d.values){if effective_term(c,j as usize,a){indegree[j as usize]+=1;}}if d.bias!=0{indegree[r]+=1;}}
    queue.extend((0..=r).filter(|&i|indegree[i]==0));let mut at=0;
    while at<queue.len(){if !proceed(){return None;}let i=queue[at];at+=1;if i==r{continue;}
        let d=row(c,g,i);for j in d.columns.iter().zip(d.values).filter_map(|(&j,&a)|effective_term(c,j as usize,a).then_some(j as usize)).chain((d.bias!=0).then_some(r)){
            distance[j]=distance[j].max(distance[i]+1);indegree[j]-=1;if indegree[j]==0{queue.push(j);}
        }
    }
    if at!=r+1{return Some(None);}
    let longest=*distance.iter().max()?;
    if longest==0{return Some(Some(1));}
    // E^(longest+1)=0. For p|q and 1<=k<=longest, choose N
    // with v_p(N)>=v_p(q)+v_p(k). Then q divides binomial(N,k)
    // (or it is zero). Only the q-smooth part of lcm(1..longest)
    // is needed. This is an upper order certificate, not an exact order.
    let mut lcm=1u64;
    for k in 1..=longest{let mut rest=k as u64;let mut support=1u64;
        loop{let d=gcd(rest,q);if d==1{break;}rest/=d;support*=d;}
        let Some(v)=(lcm/gcd(lcm,support)).checked_mul(support) else{return Some(None);};lcm=v;
    }
    Some(q.checked_mul(lcm))
}
pub(super) fn bytes(c:&PackedAffine)->Option<usize>{
    let g=c.route_generators() as usize;let w=c.rank_digits.checked_add(1)?;
    // Persistent per-label bounds, optional support index and shared row/graph scratch.
    g.checked_mul(size_of::<Option<u64>>()+size_of::<(u64,usize)>())?.checked_add(w.checked_mul(size_of::<u64>()+3*size_of::<usize>())?)
}
pub(super) fn prepare(c:&PackedAffine,budget:usize,proceed:&impl Fn()->bool)->Option<Vec<Option<u64>>>{
    if bytes(c)?>budget||!proceed(){return None;}
    let n=c.rank_digits+1;let g=c.route_generators() as usize;
    fn allocated<T:Clone>(len:usize,v:T)->Option<Vec<T>>{let mut x=Vec::new();x.try_reserve_exact(len).ok()?;x.resize(len,v);Some(x)}
    let mut tmp=allocated(n,0u64)?;let mut indegree=allocated(n,0usize)?;let mut distance=allocated(n,0usize)?;
    let mut queue=Vec::new();queue.try_reserve_exact(n).ok()?;let mut bounds=allocated(g,None)?;
    for i in 0..g{
        let (nil,inv,order)=square(c,i,&mut tmp,proceed)?;
        bounds[i]=if nil{Some(order-1)}else if inv{Some(1)}else{dag_order(c,i,&mut indegree,&mut distance,&mut queue,proceed)?.map(|n|n-1)};
    }
    // An actually offered inverse is a better witness than a power.
    // No search if every action already has a <=1 return word.
    if bounds.iter().any(|b|!b.is_some_and(|v|v<=1)){
        let mut index=Vec::new();index.try_reserve_exact(g).ok()?;
        for a in 0..g{
            if !proceed(){return None;}
            let mut hash=DefaultHasher::new();
            if c.sparse_rows&&c.key_layout.is_none(){
                for &i in &c.transition_columns[c.transition_offsets[a] as usize..c.transition_offsets[a+1] as usize]{hash.write_usize(i as usize);}
            }else{for i in 0..c.rank_digits{if effective(c,&row(c,a,i)){hash.write_usize(i);}}}
            index.push((hash.finish(),a));
        }
        index.sort_unstable();let mut lo=0;
        while lo<index.len(){let hi=lo+index[lo..].partition_point(|v|v.0==index[lo].0);
            for &(_,a) in &index[lo..hi]{if bounds[a].is_some_and(|v|v<=1){continue;}
                for &(_,b) in &index[lo..hi]{if a==b||bounds[b]==Some(0){continue;}
                    if inverse_pair(c,a,b,&mut tmp,proceed)?{bounds[a]=Some(1);bounds[b]=Some(1);break;}
                }
            }
            lo=hi;
        }
    }
    Some(bounds)
}
