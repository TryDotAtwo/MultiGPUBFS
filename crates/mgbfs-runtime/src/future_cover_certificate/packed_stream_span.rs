//! Stream the exact common homogeneous image span over the actual packed CSR.
//! No clone of the label operators; general Z/q diagonal module verification.
use super::{BasisForm,Image,CheckedCover,exact_reconstruct,plus_prod,valid_divisor,canonical};
use crate::permutation_bitmap::PackedAffine;

pub(crate) struct PackedStreamSpan{rank:usize,q:u64,digest:String,level:u64,basis:Vec<Vec<u64>>,fixed:bool}
fn apply(c:&PackedAffine,g:usize,x:&[u64])->Option<Vec<u64>>{
    let r=c.rank_digits;let q=u64::from(c.prime);if x.len()!=r+1{return None;}
    let mut y=Vec::new();y.try_reserve_exact(r+1).ok()?;
    for i in 0..r{let(b,cols,vals)=c.delta_row(g,i);let mut v=plus_prod(x[i],u64::from(b),x[r],q);
        for(&j,&a)in cols.iter().zip(vals){v=plus_prod(v,u64::from(a),x[j as usize],q);}y.push(v);}
    y.push(x[r]);Some(y)
}
// A checked diagonal form characterizes its module exactly by the
// nontrivial divisibility rows; unit divisor rows convey no constraint.
// Reading only the emitted sparse congruences avoids reconstructing an
// entire dense coordinate vector for every source column/label.
fn image_member(im:&Image,x:&[u64])->bool{
    im.constraints.iter().all(|(d,form)|form.iter().fold(0,|s,&(i,a)|plus_prod(s,a,x[i],*d))==0)
}
impl PackedStreamSpan{
    pub(crate) fn from_product(c:&PackedAffine,product:&super::packed_product::PackedProduct)->Option<Self>{
        let (level,basis)=product.stream_seed(c)?;let r=c.rank_digits;let n=r.checked_add(1)?;
        if basis.is_empty()||basis.len()>n||basis.iter().any(|x|x.len()!=n){return None;}
        let mut digest=String::new();digest.try_reserve_exact(c.digest.len()).ok()?;digest.push_str(&c.digest);
        Some(Self{rank:r,q:u64::from(c.prime),digest,level,basis,fixed:false})
    }
    pub(crate) fn payload_extra(c:&PackedAffine)->Option<usize>{
        // The existing exact verifier geometry prices the basis and all
        // solve/receipt arrays with zero stored operators. Add the source
        // BasisForm used independently for reverse containment, and the
        // small stream object/digest itself, since both coexist with dst.
        use std::mem::size_of;
        let n=c.rank_digits.checked_add(1)?;
        let matrix=n.checked_mul(size_of::<Vec<u64>>().checked_add(n.checked_mul(size_of::<u64>())?)?)?;
        let constraints=n.checked_mul(size_of::<(u64,Vec<(usize,u64)>)>().checked_add(n.checked_mul(size_of::<(usize,u64)>())?)?)?;
        matrix.checked_mul(4)?.checked_add(constraints.checked_mul(2)?)?
            .checked_add(n.checked_mul(size_of::<u128>())?)?.checked_add(size_of::<Self>())?.checked_add(c.digest.len())
    }
    pub(crate) fn next_earliest_depth(&self)->Option<u64>{if self.fixed{None}else{self.level.checked_add(1)}}
    pub(crate) fn advance(&mut self,c:&PackedAffine,proceed:&impl Fn()->bool)->Option<CheckedCover>{
        let level=self.next_earliest_depth()?;let n=self.rank+1;let q=self.q;
        if c.rank_digits!=self.rank||u64::from(c.prime)!=q||c.digest!=self.digest||!proceed(){return None;}
        let mut dst=BasisForm::compile_checked(&[],n,q,proceed)?;
        for g in 0..c.route_generators() as usize{
            let mut union=dst.image.columns.clone();union.try_reserve_exact(self.basis.len()).ok()?;let mut changed=false;
            for x in &self.basis{if !proceed(){return None;}let y=apply(c,g,x)?;
                if !image_member(&dst.image,&y){union.push(y);changed=true;}}
            if changed{dst=BasisForm::compile_checked(&union,n,q,proceed)?;}
        }
        // Independently validate the actual emitted congruences and
        // stream every actual source image through them. The diagonal
        // integral transformations prove that these constraints describe
        // exactly dst's module; no dense coordinate reconstruction per
        // label is needed for the detector's necessary-condition proof.
        for(d,form)in &dst.image.constraints{
            if !valid_divisor(q,*d)||form.iter().any(|&(i,a)|i>=n||a==0||!canonical(a,*d)){return None;}
            if !dst.image.columns.iter().all(|x|form.iter().fold(0,|s,&(i,a)|plus_prod(s,a,x[i],*d))==0){return None;}
        }
        for g in 0..c.route_generators() as usize{for x in &self.basis{if !proceed(){return None;}
            if !image_member(&dst.image,&apply(c,g,x)?){return None;}}}
        // The exact span chain is nested. Reverse membership certifies
        // the fixed point, never merely an equal dimension.
        let src=BasisForm::compile_checked(&self.basis,n,q,proceed)?;
        if !dst.image.columns.iter().all(|x|exact_reconstruct(&src,x,q)){return None;}
        let fixed=self.basis.iter().all(|x|exact_reconstruct(&dst,x,q));
        if !proceed(){return None;}
        self.basis=dst.image.columns.clone();self.level=level;self.fixed=fixed;
        Some(CheckedCover{rows:n,cols:1,q,physical_bound:q,range_exclusion:false,earliest_depth:level,
            fixed_span:fixed,images:vec![dst.image],branch_bounds:None})
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    use super::super::packed_product::PackedProduct;
    use mgbfs_core::graph_definition::{GraphAction,GraphDefinitionV2,MatrixGeneratorV2};
    use std::collections::{BTreeMap,BTreeSet};
    fn graph(q:u32,n:usize,root:Vec<i64>,moves:Vec<Vec<i64>>)->GraphDefinitionV2{
        GraphDefinitionV2{schema:2,name:"stream correlation control".into(),generator_names:(0..moves.len()).map(|j|j.to_string()).collect(),
            action:GraphAction::Matrix{rows:n as u32,cols:1,generators:moves.into_iter().map(|matrix|MatrixGeneratorV2{matrix,modulo:q}).collect()},
            start:root,expected_max_unique_states:None}
    }
    fn physical(c:&PackedAffine,z:&[u64])->Vec<i64>{(0..c.output_elements as usize).map(|i|{
        let a=c.decode_offsets[i] as usize;let b=c.decode_offsets[i+1] as usize;
        (a..b).fold(u64::from(c.decode_bias[i]),|sum,k|(sum+u64::from(c.decode_coefficients[k])*z[c.decode_columns[k] as usize])%u64::from(c.prime)) as i64
    }).collect()}
    fn member(c:&CheckedCover,x:&[u64])->bool{
        c.images.iter().any(|im|im.constraints.iter().all(|(d,form)|form.iter().fold(0,|v,&(j,a)|plus_prod(v,a,x[j],*d))==0))
    }
    fn enumerate(q:u64,n:usize)->Vec<Vec<u64>>{(0..q.pow(n as u32)).map(|mut k|(0..n).map(|_|{let x=k%q;k/=q;x}).collect()).collect()}
    fn independent_span(generators:&[Vec<u64>],n:usize,q:u64)->BTreeSet<Vec<u64>>{
        let mut result=BTreeSet::from([vec![0;n]]);
        for x in generators{let prior=result.iter().cloned().collect::<Vec<_>>();
            for y in prior{for a in 1..q{result.insert(y.iter().zip(x).map(|(&s,&v)|(s+a*v)%q).collect());}}
        }
        result
    }
    // Independently evaluate the *physical* affine action on t=1 and
    // its homogeneous extension via the difference of two physical maps.
    fn physical_apply(g:&GraphDefinitionV2,c:&PackedAffine,label:usize,x:&[u64],positions:&[usize])->Vec<u64>{
        let r=c.rank_digits;let q=u64::from(c.prime);let t=x[r];
        let zero=vec![0;r];let base=physical(c,&zero);let lifted=physical(c,&x[..r]);
        let a=g.successor(&base,label).unwrap();let b=g.successor(&lifted,label).unwrap();
        let mut out=positions.iter().map(|&i|{
            let diff=(b[i]-a[i]).rem_euclid(q as i64) as u64;
            let bias=(a[i]-base[i]).rem_euclid(q as i64) as u64;
            (diff+bias*t)%q
        }).collect::<Vec<_>>();out.push(t);out
    }
    fn exact_oracle(g:&GraphDefinitionV2,c:&PackedAffine,mut product:PackedProduct)->(usize,usize){
        while product.next_earliest_depth().is_some(){product.advance(c,&||true).unwrap();}
        let mut v=PackedStreamSpan::from_product(c,&product).unwrap();let n=c.rank_digits+1;let q=u64::from(c.prime);
        let mut positions=vec![0usize;c.rank_digits];
        for (i,&offset) in c.decode_offsets.iter().take(c.output_elements as usize).enumerate(){
            if c.decode_offsets[i+1]>offset {positions[c.decode_columns[offset as usize] as usize]=i;}}
        let all=enumerate(q,n);let active=c.route_labels.clone().unwrap_or_else(||(0..g.generator_count()).collect());
        let (_,seed)=product.stream_seed(c).unwrap();let mut exact=independent_span(&seed,n,q);let mut steps=0;let mut removed=0;
        while let Some(d)=v.next_earliest_depth(){
            assert!(v.advance(c,&||false).is_none());assert_eq!(v.next_earliest_depth(),Some(d));
            let images=exact.iter().flat_map(|x|active.iter().map(|&label|physical_apply(g,c,label,x,&positions))).collect::<Vec<_>>();
            let next=independent_span(&images,n,q);
            let cover=v.advance(c,&||true).unwrap();
            assert_eq!(cover.earliest_depth(),d);assert_eq!(cover.fixed_span(),next==exact);
            for x in &all{assert_eq!(member(&cover,x),next.contains(x));}
            removed+=exact.len()-next.len();steps+=1;exact=next;
        }
        (steps,removed)
    }
    #[test]
    fn stream_span_exact_correlations_and_multi_step_contractions(){
        let mut controls=0;let mut removed=0;
        for q in 2..=7{
            // Every coordinate image is surjective, but this rank-one
            // nilpotent map has a nontrivial correlation and square zero.
            let g=graph(q,2,vec![1,0],vec![vec![1,-1,1,-1]]);
            let c=PackedAffine::compile_layout_for_test(&g,"matrix-rooted-sparse",false,false).unwrap();
            let mut p=PackedProduct::new(&c,usize::MAX).unwrap();let common=p.advance(&c,&||true).unwrap();
            assert!(common.fixed_span()&&!common.informative());assert!(p.advance_union(&c,usize::MAX,&||true).is_none());
            let (steps,n)=exact_oracle(&g,&c,p);assert_eq!(steps,3);assert!(n>0);removed+=n;controls+=1;
            // Distinct labels with a shared congruence modulo a nonunit
            // divisor of q (prime case is an actual coordinate equality).
            let d=(2..=q).find(|p|q%p==0).unwrap() as i64;
            let g=graph(q,3,vec![0,1,1],vec![vec![1,0,0,1,d,0,0,0,1],vec![1,0,1,1,d,1,0,0,1]]);
            let c=PackedAffine::compile_layout_for_test(&g,"matrix-rooted-sparse",false,false).unwrap();
            let mut p=PackedProduct::new(&c,usize::MAX).unwrap();let common=p.advance(&c,&||true).unwrap();assert!(common.fixed_span()&&!common.informative());
            let (steps,n)=exact_oracle(&g,&c,p);assert!(steps>=2&&n>0);removed+=n;controls+=1;
        }
        eprintln!("stream exact full-module controls={controls}, independently excluded module entries={removed}");
    }
    #[test]
    fn stream_span_retired_layers_match_original_labels(){
        let mut total=0;let mut controls=0;
        for q in 2..=7{
            let d=(2..=q).find(|p|q%p==0).unwrap() as i64;
            let g=graph(q,3,vec![0,1,1],vec![vec![1,0,0,1,d,0,0,0,1],vec![1,0,1,1,d,1,0,0,1]]);
            let c=PackedAffine::compile_layout_for_test(&g,"matrix-rooted-sparse",false,false).unwrap();
            let mut product=PackedProduct::new(&c,usize::MAX).unwrap();while product.next_earliest_depth().is_some(){product.advance(&c,&||true).unwrap();}
            let mut v=PackedStreamSpan::from_product(&c,&product).unwrap();let n=c.rank_digits;
            let states=enumerate(u64::from(q),n).into_iter().map(|mut z|{let x=physical(&c,&z);z.push(1);(x,z)}).collect::<BTreeMap<_,_>>();
            let mut current=BTreeSet::from([g.start.clone()]);let mut prior=BTreeSet::new();let mut seen=current.clone();let mut cover=None;
            for (depth,exact) in g.exact_layers(10000).unwrap().into_iter().enumerate(){
                assert_eq!(current,exact.into_iter().collect());
                if v.next_earliest_depth().is_some_and(|d|d<=depth as u64){cover=v.advance(&c,&||true);}
                if let Some(p)=cover.as_ref(){let before=seen.len();seen.retain(|x|current.contains(x)||prior.contains(x)||member(p,&states[x]));total+=before-seen.len();}
                let mut next=BTreeSet::new();for x in &current{for a in 0..g.generator_count(){let y=g.successor(x,a).unwrap();if seen.insert(y.clone()){next.insert(y);}}}
                prior=current;current=next;
            }
            assert!(current.is_empty());controls+=1;
        }
        eprintln!("stream physical retained-history BFS controls={controls}, retired={total}");assert!(total>0);
    }
    #[test]
    fn stream_span_wide_compact_common_correlation(){
        let n=81;let mut m=Vec::new();
        for j in 1..n-1{let mut a=vec![0i64;n*n];for i in 0..n{a[i*n+i]=1;}
            a[0]=0;a[1]=1;a[j*n+n-1]=1;if j==1{a[n-1]=1;}m.push(a);}
        let mut root=vec![0;n];root[1]=1;root[n-1]=1;let g=graph(2,n,root,m);
        let c=PackedAffine::compile_layout_for_test(&g,"matrix-rooted-sparse",false,true).unwrap();
        let mut p=PackedProduct::new(&c,usize::MAX).unwrap();assert!(!p.advance(&c,&||true).unwrap().informative());
        let mut s=PackedStreamSpan::from_product(&c,&p).unwrap();let start=std::time::Instant::now();let cover=s.advance(&c,&||true).unwrap();
        assert!(!cover.fixed_span()&&cover.informative());assert_eq!(cover.images[0].constraints.len(),1);
        let mut x=vec![0u64;81];x[80]=1;assert!(!member(&cover,&x));x[0]=1;assert!(member(&cover,&x));
        let wire=cover.wire_v3(2,usize::MAX).unwrap();assert_eq!(wire.constraints.len(),1);
        eprintln!("wide stream correlation {} labels, {} basis columns, {} proof-extra bytes, first host step {:?}",c.route_generators(),s.basis.len(),PackedStreamSpan::payload_extra(&c).unwrap(),start.elapsed());
    }
}
