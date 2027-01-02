//! Stream the exact common homogeneous image span over the actual packed CSR.
//! No clone of the label operators; general Z/q diagonal module verification.
use super::{BasisForm,Image,CheckedCover,exact_reconstruct,plus_prod,valid_divisor,canonical};
use crate::permutation_bitmap::PackedAffine;

pub(crate) struct PackedStreamSpan{rank:usize,q:u64,digest:String,level:u64,basis:Vec<Vec<u64>>,fixed:bool,union_done:bool,union_local_labels:usize,union_dense_labels:usize}
pub(super) fn apply(c:&PackedAffine,g:usize,x:&[u64])->Option<Vec<u64>>{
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
pub(super) fn image_member(im:&Image,x:&[u64])->bool{
    im.constraints.iter().all(|(d,form)|form.iter().fold(0,|s,&(i,a)|plus_prod(s,a,x[i],*d))==0)
}
// When the source is the complete homogeneous module, rows outside
// the actual delta support are unchanged. Eliminate only the affected
// block A_SS; recovering x_R=y_R makes the lifted constraints exact.
pub(super) fn changed_rows(c:&PackedAffine,g:usize)->Option<Vec<usize>>{
    let mut s=Vec::new();s.try_reserve_exact(c.rank_digits).ok()?;
    for i in 0..c.rank_digits{let(b,_,v)=c.delta_row(g,i);if b!=0||!v.is_empty(){s.push(i);}}Some(s)
}
pub(super) fn local_full_image(c:&PackedAffine,g:usize,changed:&[usize],proceed:&impl Fn()->bool)->Option<Image>{
    let q=u64::from(c.prime);let m=changed.len();let n=c.rank_digits+1;
    if m==0{return Some(Image{columns:Vec::new(),constraints:Vec::new()});}
    let mut columns=Vec::new();columns.try_reserve_exact(m).ok()?;
    for (j,&physical_col) in changed.iter().enumerate(){
        if !proceed(){return None;}
        let mut x=Vec::new();x.try_reserve_exact(m).ok()?;
        for(i,&physical_row)in changed.iter().enumerate(){let(_,cols,vals)=c.delta_row(g,physical_row);
            let d=cols.binary_search(&(physical_col as u32)).ok().map_or(0,|k|u64::from(vals[k]));
            x.push((u64::from(i==j)+d)%q);}
        columns.push(x);
    }
    let local=BasisForm::compile_checked(&columns,m,q,proceed)?;
    let mut constraints=Vec::new();constraints.try_reserve_exact(local.image.constraints.len()).ok()?;
    let mut acc=Vec::new();acc.try_reserve_exact(n).ok()?;acc.resize(n,0u64);
    for(d,form)in &local.image.constraints{
        if !proceed()||!valid_divisor(q,*d){return None;}
        acc.fill(0);
        // a*(y_S - A_SR y_R)=0 modulo d. The last homogeneous
        // coordinate is in R and never changes. All lifted residues
        // are canonical modulo the constraint divisor, not modulo q.
        for &(i,a) in form{
            let row=*changed.get(i)?;acc[row]=plus_prod(acc[row],a,1,*d);
            let(b,cols,vals)=c.delta_row(g,row);
            for(&j,&v)in cols.iter().zip(vals){if changed.binary_search(&(j as usize)).is_ok(){continue;}
                let v=u64::from(v)%*d;if v!=0{acc[j as usize]=plus_prod(acc[j as usize],a,*d-v,*d);}}
            let v=u64::from(b)%*d;if v!=0{acc[n-1]=plus_prod(acc[n-1],a,*d-v,*d);}
        }
        let mut terms=Vec::new();terms.try_reserve_exact(acc.iter().filter(|&&a|a!=0).count()).ok()?;
        terms.extend(acc.iter().enumerate().filter_map(|(i,&a)|(a!=0).then_some((i,a))));
        constraints.push((*d,terms));
    }
    Some(Image{columns:Vec::new(),constraints})
}
// Independent check of each lifted congruence against the actual
// complete homogeneous action, equivalent to checking all basis unit
// images but streamed directly through changed-row CSR.
pub(super) fn check_full_annihilator(c:&PackedAffine,g:usize,im:&Image,proceed:&impl Fn()->bool)->Option<()> {
    let n=c.rank_digits+1;let q=u64::from(c.prime);
    let mut acc=Vec::new();acc.try_reserve_exact(n).ok()?;acc.resize(n,0u64);
    for(d,form)in &im.constraints{
        if !proceed()||!valid_divisor(q,*d){return None;}acc.fill(0);
        for &(i,a)in form{if i>=n||a==0||!canonical(a,*d){return None;}
            acc[i]=plus_prod(acc[i],a,1,*d);
            if i==n-1{continue;}let(b,cols,vals)=c.delta_row(g,i);
            for(&j,&v)in cols.iter().zip(vals){acc[j as usize]=plus_prod(acc[j as usize],a,u64::from(v),*d);}
            acc[n-1]=plus_prod(acc[n-1],a,u64::from(b),*d);
        }
        if acc.iter().any(|&x|x!=0){return None;}
    }
    Some(())
}
pub(crate) enum RootStreamBuild{Ready(PackedStreamSpan,u64,usize),Full,Deferred}
impl PackedStreamSpan{
    pub(crate) fn from_root(c:&PackedAffine,proceed:&impl Fn()->bool)->RootStreamBuild{
        use super::packed_root_span::{self,RootModule};
        match packed_root_span::build(c,proceed){
            RootModule::Full=>RootStreamBuild::Full,
            RootModule::Deferred=>RootStreamBuild::Deferred,
            RootModule::Ready(basis,growth)=>{
                let columns=basis.len();let mut digest=String::new();
                if digest.try_reserve_exact(c.digest.len()).is_err(){return RootStreamBuild::Deferred;}digest.push_str(&c.digest);
                RootStreamBuild::Ready(Self{rank:c.rank_digits,q:u64::from(c.prime),digest,level:0,basis,fixed:false,
                    union_done:false,union_local_labels:0,union_dense_labels:0},growth,columns)
            }
        }
    }
    pub(crate) fn from_product(c:&PackedAffine,product:&super::packed_product::PackedProduct)->Option<Self>{
        let (level,basis)=product.stream_seed(c)?;let r=c.rank_digits;let n=r.checked_add(1)?;
        if basis.is_empty()||basis.len()>n||basis.iter().any(|x|x.len()!=n){return None;}
        let mut digest=String::new();digest.try_reserve_exact(c.digest.len()).ok()?;digest.push_str(&c.digest);
        Some(Self{rank:r,q:u64::from(c.prime),digest,level,basis,fixed:false,union_done:false,union_local_labels:0,union_dense_labels:0})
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
    pub(crate) fn union_geometry(&self)->(usize,usize){(self.union_local_labels,self.union_dense_labels)}
    pub(crate) fn next_union_earliest_depth(&self)->Option<u64>{
        // This fixed span equals its immediately preceding source. The
        // union of the individual image modules therefore already covers
        // every suffix at this exact certified level, not one level later.
        if self.fixed&&!self.union_done{Some(self.level)}else{None}
    }
    pub(crate) fn advance_union(&mut self,c:&PackedAffine,budget:usize,proceed:&impl Fn()->bool)->Option<(CheckedCover,usize)>{
        use std::mem::size_of;
        let level=self.next_union_earliest_depth()?;let n=self.rank+1;let q=self.q;
        if c.rank_digits!=self.rank||u64::from(c.prime)!=q||c.digest!=self.digest||!proceed(){return None;}
        let count=c.route_generators() as usize;if count==0{return None;}
        let mut charge=count.checked_mul(size_of::<Image>())?.checked_add(size_of::<CheckedCover>())?;
        if charge>budget{return None;}
        let mut images=Vec::new();images.try_reserve_exact(count).ok()?;
        let src=BasisForm::compile_checked(&self.basis,n,q,proceed)?;
        let mut local_count=0;let mut dense_count=0;
        for g in 0..count{
            if !proceed(){return None;}
            let changed=if src.image.constraints.is_empty(){Some(changed_rows(c,g)?)}else{None};
            let receipt=if let Some(s)=changed.filter(|s|s.len()<self.rank){
                // Actual unchanged physical rows exist and the entire
                // source module is available. Use the exact smaller block.
                let image=local_full_image(c,g,&s,proceed)?;
                check_full_annihilator(c,g,&image,proceed)?;local_count+=1;
                if image.constraints.is_empty(){self.union_done=true;return None;}
                image
            }else{
                dense_count+=1;
                let mut columns=Vec::new();columns.try_reserve_exact(self.basis.len()).ok()?;
                for x in &self.basis{if !proceed(){return None;}columns.push(apply(c,g,x)?);}
                let form=BasisForm::compile_checked(&columns,n,q,proceed)?;
                for(d,terms)in &form.image.constraints{
                    if !valid_divisor(q,*d)||terms.iter().any(|&(i,a)|i>=n||a==0||!canonical(a,*d)){return None;}
                }
                if !columns.iter().all(|x|image_member(&form.image,x))||
                    !form.image.columns.iter().all(|x|image_member(&form.image,x)&&image_member(&src.image,x)){return None;}
                if self.basis.iter().all(|x|image_member(&form.image,x)){
                    self.union_done=true;return None;
                }
                Image{columns:Vec::new(),constraints:form.image.constraints}
            };
            let bytes=super::image_payload(&receipt)?;charge=charge.checked_add(bytes)?;
            if charge>budget{return None;}images.push(receipt);
        }
        images.sort_unstable_by(|a,b|a.constraints.cmp(&b.constraints));images.dedup_by(|a,b|a.constraints==b.constraints);
        let charge=images.iter().try_fold(images.capacity().checked_mul(size_of::<Image>())?.checked_add(size_of::<CheckedCover>())?,|s,im|s.checked_add(super::image_payload(im)?))?;
        if charge>budget||!proceed(){return None;}
        self.union_done=true;self.union_local_labels=local_count;self.union_dense_labels=dense_count;
        Some((CheckedCover{rows:n,cols:1,q,physical_bound:q,range_exclusion:false,earliest_depth:level,
            fixed_span:true,images,branch_bounds:None},charge))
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
    #[test]
    fn stream_label_union_recovers_distinct_correlated_images(){
        let q=2;let g=graph(q,4,vec![0,1,0,1],vec![
            vec![1,0,0,1,1,0,0,1,0,0,1,0,0,0,0,1],
            vec![1,0,0,0,0,1,0,1,0,1,0,1,0,0,0,1]]);
        let c=PackedAffine::compile_layout_for_test(&g,"matrix-rooted-sparse",false,false).unwrap();assert_eq!(c.rank_digits,3);
        let mut product=PackedProduct::new(&c,usize::MAX).unwrap();assert!(!product.advance(&c,&||true).unwrap().informative());
        assert!(product.advance_union(&c,usize::MAX,&||true).is_none());
        let mut span=PackedStreamSpan::from_product(&c,&product).unwrap();let common=span.advance(&c,&||true).unwrap();
        assert!(common.fixed_span()&&!common.informative());assert_eq!(span.next_union_earliest_depth(),Some(2));
        assert!(span.advance_union(&c,0,&||true).is_none());assert_eq!(span.next_union_earliest_depth(),Some(2));
        assert!(span.advance_union(&c,usize::MAX,&||false).is_none());
        let (u,charge)=span.advance_union(&c,usize::MAX,&||true).unwrap();assert!(u.informative()&&u.fixed_span());assert_eq!(u.images.len(),2);assert!(charge>0);
        let all=enumerate(2,4);let positions=vec![0,1,2];let actual=all.iter().flat_map(|x|(0..g.generator_count()).map(|label|physical_apply(&g,&c,label,x,&positions))).collect::<BTreeSet<_>>();
        for x in &all{assert_eq!(member(&u,x),actual.contains(x));}
        assert!(!member(&u,&[0,0,0,1]));assert!(span.next_union_earliest_depth().is_none());
        eprintln!("stream labelled correlation union: exact {} of {} homogeneous vectors, {} receipt bytes",actual.len(),all.len(),charge);
    }
    #[test]
    fn stream_union_wide_sparse_label_correlations(){
        let n=80;let mut moves=Vec::new();
        for i in 0..n{let mut a=vec![0i64;n*n];for j in 0..n{a[j*n+j]=1;}
            a[i*n+i]=0;a[i*n+(i+1)%n]=1;moves.push(a);}
        let root=(0..n).map(|i|(i%2) as i64).collect();let g=graph(2,n,root,moves);
        let c=PackedAffine::compile_layout_for_test(&g,"matrix-rooted-sparse",false,true).unwrap();assert_eq!(c.rank_digits,n);
        let mut p=PackedProduct::new(&c,usize::MAX).unwrap();assert!(!p.advance(&c,&||true).unwrap().informative());
        use super::super::packed_direct_local::{self,LocalUnion};
        let started=std::time::Instant::now();let LocalUnion::Ready(direct,direct_charge,geometry)=packed_direct_local::prepare(&c,&p,usize::MAX,&||true)else{panic!("direct local union refused");};
        let dt=started.elapsed();assert_eq!(geometry.max_changed,1);assert_eq!(direct.earliest_depth(),1);
        let budget=geometry.scratch+direct_charge;
        assert!(matches!(packed_direct_local::prepare(&c,&p,budget-1,&||true),LocalUnion::Deferred));
        assert!(matches!(packed_direct_local::prepare(&c,&p,budget,&||true),LocalUnion::Ready(..)));
        assert!(matches!(packed_direct_local::prepare(&c,&p,usize::MAX,&||false),LocalUnion::Deferred));
        let mut span=PackedStreamSpan::from_product(&c,&p).unwrap();assert!(span.advance(&c,&||true).unwrap().fixed_span());
        let start=std::time::Instant::now();let (u,charge)=span.advance_union(&c,usize::MAX,&||true).unwrap();
        assert_eq!(direct.images.iter().map(|x|&x.constraints).collect::<Vec<_>>(),u.images.iter().map(|x|&x.constraints).collect::<Vec<_>>());
        eprintln!("direct local wide: scratch {}, receipt {}, matched exact cover construction {:?}",geometry.scratch,direct_charge,dt);
        assert_eq!(u.images.len(),n);assert!(u.informative()&&u.fixed_span());assert_eq!(span.union_geometry(),(n,0));
        let mut z=vec![0u64;n+1];z[n]=1;assert!(!member(&u,&z));z[0]=1;assert!(member(&u,&z));
        for i in 0..n{let mut z=vec![0u64;n+1];z[n]=1;z[i]=1;for label in 0..n{assert!(member(&u,&apply(&c,label,&z).unwrap()));}}
        eprintln!("wide stream label union: {} labels, {} extra receipt bytes, host proof {:?}",n,charge,start.elapsed());
    }
    #[test]
    fn local_label_image_matches_exact_homogeneous_oracle_over_rings(){
        let mut seed=183u64;let mut rand=|q:u32|{seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);((seed>>32)%u64::from(q)) as i64};
        let mut checked=0;let mut restricted=0;
        for q in 2..=7{for case in 0..12{
            let n=3;let mut moves=Vec::new();let root=(0..n).map(|_|rand(q)).collect();
            for a in 0..3{let mut m=vec![0i64;n*n];for i in 0..n{m[i*n+i]=1;if (i+case+a)%3!=0{for j in 0..n{m[i*n+j]=rand(q);}}}moves.push(m);}
            let g=graph(q,n,root,moves);let c=PackedAffine::compile_layout_for_test(&g,"matrix-rooted-sparse",false,false).unwrap();
            let mut positions=vec![0usize;c.rank_digits];for(i,&off)in c.decode_offsets.iter().take(c.output_elements as usize).enumerate(){if c.decode_offsets[i+1]>off{positions[c.decode_columns[off as usize] as usize]=i;}}
            let all=enumerate(u64::from(q),c.rank_digits+1);
            for label in 0..g.generator_count(){let changed=changed_rows(&c,label).unwrap();let im=local_full_image(&c,label,&changed,&||true).unwrap();
                check_full_annihilator(&c,label,&im,&||true).unwrap();
                let actual=all.iter().map(|x|physical_apply(&g,&c,label,x,&positions)).collect::<BTreeSet<_>>();
                for x in &all{assert_eq!(image_member(&im,x),actual.contains(x));}
                if !im.constraints.is_empty(){restricted+=1;}checked+=1;
            }
        }}
        eprintln!("local changed-block images: {checked} exact controls, {restricted} proper restrictions");assert!(restricted>0);
    }
    #[test]
    fn stream_label_union_retired_history_and_full_branch_stop(){
        let mut retired=0;
        for q in 2..=7{
            let g=graph(q,4,vec![0,1,0,1],vec![vec![1,0,0,1,1,0,0,1,0,0,1,0,0,0,0,1],vec![1,0,0,0,0,1,0,1,0,1,0,1,0,0,0,1]]);
            let c=PackedAffine::compile_layout_for_test(&g,"matrix-rooted-sparse",false,false).unwrap();
            let mut p=PackedProduct::new(&c,usize::MAX).unwrap();assert!(p.advance(&c,&||true).unwrap().fixed_span());
            let mut v=PackedStreamSpan::from_product(&c,&p).unwrap();assert!(v.advance(&c,&||true).unwrap().fixed_span());let (u,_)=v.advance_union(&c,usize::MAX,&||true).unwrap();
            let states=enumerate(u64::from(q),c.rank_digits).into_iter().map(|mut z|{let x=physical(&c,&z);z.push(1);(x,z)}).collect::<BTreeMap<_,_>>();
            let mut current=BTreeSet::from([g.start.clone()]);let mut prior=BTreeSet::new();let mut seen=current.clone();
            for(depth,exact)in g.exact_layers(10000).unwrap().into_iter().enumerate(){assert_eq!(current,exact.into_iter().collect());
                if depth as u64>=u.earliest_depth(){let before=seen.len();seen.retain(|x|current.contains(x)||prior.contains(x)||member(&u,&states[x]));retired+=before-seen.len();}
                let mut next=BTreeSet::new();for x in &current{for label in 0..g.generator_count(){let y=g.successor(x,label).unwrap();if seen.insert(y.clone()){next.insert(y);}}}prior=current;current=next;}
            assert!(current.is_empty());
        }
        let g=graph(2,2,vec![0,1],vec![vec![0,1,0,1],vec![1,0,0,1]]);
        let c=PackedAffine::compile_layout_for_test(&g,"matrix-rooted-sparse",false,false).unwrap();let mut p=PackedProduct::new(&c,usize::MAX).unwrap();
        while p.next_earliest_depth().is_some(){p.advance(&c,&||true).unwrap();}let mut v=PackedStreamSpan::from_product(&c,&p).unwrap();
        while v.next_earliest_depth().is_some(){v.advance(&c,&||true).unwrap();}assert!(v.advance_union(&c,usize::MAX,&||true).is_none());assert!(v.next_union_earliest_depth().is_none());
        eprintln!("stream correlated union retired exact CPU history records {retired}");assert!(retired>0);
    }
    #[test]
    fn direct_local_union_exact_all_rings_and_full_branch(){
        use super::super::packed_direct_local::{self,LocalUnion};
        for q in 2..=7{
            let g=graph(q,4,vec![0,1,0,1],vec![vec![1,0,0,1,1,0,0,1,0,0,1,0,0,0,0,1],vec![1,0,0,0,0,1,0,1,0,1,0,1,0,0,0,1]]);
            let c=PackedAffine::compile_layout_for_test(&g,"matrix-rooted-sparse",false,false).unwrap();let mut p=PackedProduct::new(&c,usize::MAX).unwrap();assert!(p.advance(&c,&||true).unwrap().fixed_span());
            let LocalUnion::Ready(u,_,_)=packed_direct_local::prepare(&c,&p,usize::MAX,&||true)else{panic!("full source refused")};
            let all=enumerate(u64::from(q),4);let pos=[0,1,2];let actual=all.iter().flat_map(|x|(0..g.generator_count()).map(|label|physical_apply(&g,&c,label,x,&pos))).collect::<BTreeSet<_>>();
            for x in &all{assert_eq!(member(&u,x),actual.contains(x));}
        }
        let g=graph(2,2,vec![0,1],vec![vec![0,1,0,1],vec![1,0,0,1]]);let c=PackedAffine::compile_layout_for_test(&g,"matrix-rooted-sparse",false,false).unwrap();
        let mut p=PackedProduct::new(&c,usize::MAX).unwrap();while p.next_earliest_depth().is_some(){p.advance(&c,&||true).unwrap();}
        assert!(matches!(packed_direct_local::prepare(&c,&p,usize::MAX,&||true),LocalUnion::FullBranch));
    }
}
