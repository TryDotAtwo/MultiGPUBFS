//! Exact inductive product-of-cosets overapproximation for sparse affine maps.
//! Coordinates are residues in a *closed* box, homogeneous last coordinate 1.
use super::{CheckedCover,Image};
use crate::permutation_bitmap::PackedAffine;
use std::mem::size_of;

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
struct Coset{base:u64,step:u64}
fn gcd(mut a:u64,mut b:u64)->u64{while b!=0{let r=a%b;a=b;b=r;}a}
pub(crate) struct PackedProduct{q:u64,rank:usize,level:u64,values:Vec<Coset>,fixed:bool,union_done:bool,digest:String}
impl PackedProduct{
    /// Current cosets, one next vector, two coexisting constraint receipts
    /// (each has at most one two-term row per digit), their vector headers.
    pub(crate) fn payload_bound(c:&PackedAffine)->Option<usize>{
        let rank=c.rank_digits;
        let forms=size_of::<(u64,Vec<(usize,u64)>)>()+2*size_of::<(usize,u64)>();
        rank.checked_mul(2*size_of::<Coset>()+2*forms)?.checked_add(2*(size_of::<Image>()+size_of::<CheckedCover>()))?.checked_add(size_of::<Self>())?.checked_add(c.digest.len())
    }
    pub(crate) fn new(c:&PackedAffine,budget:usize)->Option<Self>{
        if Self::payload_bound(c)?>budget{return None;}
        let mut values=Vec::new();values.try_reserve_exact(c.rank_digits).ok()?;
        // Every resident key already lies in its certified coordinate
        // ideal. Start with that product rather than the larger q-box.
        for i in 0..c.rank_digits{values.push(Coset{base:0,step:u64::from(c.digit_geometry(i).2)});}
        let mut digest=String::new();digest.try_reserve_exact(c.digest.len()).ok()?;digest.push_str(&c.digest);
        Some(Self{q:u64::from(c.prime),rank:c.rank_digits,level:0,values,fixed:false,union_done:false,digest})
    }
    pub(crate) fn next_earliest_depth(&self)->Option<u64>{if self.fixed{None}else{self.level.checked_add(1)}}
    fn image(&self,c:&PackedAffine,g:usize,i:usize)->Coset{
        let q=self.q;let (bias,cols,coeffs)=c.delta_row(g,i);
        let mut base=(self.values[i].base+u64::from(bias))%q;
        let mut d=q;let mut diagonal=1;
        for (&j,&a) in cols.iter().zip(coeffs){let j=j as usize;let a=u64::from(a);let v=self.values[j];
            base=(base+a*v.base)%q;
            if j==i{diagonal=(a+1)%q;}else{d=gcd(d,a*v.step);}}
        d=gcd(d,diagonal*self.values[i].step);
        Coset{base:base%d,step:d}
    }
    pub(crate) fn advance(&mut self,c:&PackedAffine,proceed:&impl Fn()->bool)->Option<CheckedCover>{
        if c.rank_digits!=self.rank||u64::from(c.prime)!=self.q||c.digest!=self.digest||self.fixed||!proceed(){return None;}
        let level=self.level.checked_add(1)?;let routes=c.route_generators() as usize;if routes==0{return None;}
        let mut next=Vec::new();next.try_reserve_exact(self.rank).ok()?;
        for i in 0..self.rank{
            if !proceed(){return None;}
            let mut v=self.image(c,0,i);
            for g in 1..routes{if !proceed(){return None;}let w=self.image(c,g,i);
                let d=gcd(gcd(v.step,w.step),v.base.abs_diff(w.base));v=Coset{base:v.base%d,step:d};}
            let old=self.values[i];
            // Independently guard monotonic inclusion of the inductive hull.
            if v.step%old.step!=0||v.base%old.step!=old.base{return None;}
            next.push(v);
        }
        let fixed=next==self.values;
        let mut constraints=Vec::new();constraints.try_reserve_exact(self.rank).ok()?;
        for(i,v)in next.iter().enumerate(){if v.base==0&&v.step==u64::from(c.digit_geometry(i).2){continue;}
            let mut form=Vec::new();form.try_reserve_exact(if v.base==0{1}else{2}).ok()?;
            form.push((i,1));if v.base!=0{form.push((self.rank,v.step-v.base));}
            constraints.push((v.step,form));
        }
        let mut images=Vec::new();images.try_reserve_exact(1).ok()?;
        // Detection-only receipt: no basis columns consumed by a different
        // verifier. Packed scan supplies the last homogeneous coordinate 1.
        images.push(Image{columns:Vec::new(),constraints});
        let cover=CheckedCover{rows:self.rank+1,cols:1,q:self.q,physical_bound:self.q,
            range_exclusion:false,earliest_depth:level,fixed_span:fixed,images,branch_bounds:None};
        self.values=next;self.level=level;self.fixed=fixed;Some(cover)
    }
    /// Reuse the exact fixed product as a homogeneous module seed.
    /// The slice t=1 of this module is exactly the certified coset box.
    /// The fixed product is exactly the whole residue box, not just
    /// an arbitrary closed submodule. This permits local row elimination
    /// without constructing an ambient dense source basis at all.
    pub(crate) fn fixed_full_level(&self,c:&PackedAffine)->Option<u64>{
        (self.fixed&&c.digest==self.digest&&c.rank_digits==self.rank&&u64::from(c.prime)==self.q
            &&self.values.iter().all(|v|v.step==1)).then_some(self.level)
    }
    pub(crate) fn stream_earliest_depth(&self)->Option<u64>{if self.fixed{self.level.checked_add(1)}else{None}}
    pub(crate) fn stream_seed(&self,c:&PackedAffine)->Option<(u64,Vec<Vec<u64>>)> {
        if !self.fixed||c.digest!=self.digest||c.rank_digits!=self.rank||u64::from(c.prime)!=self.q{return None;}
        let n=self.rank+1;let mut basis=Vec::new();basis.try_reserve_exact(n).ok()?;
        let mut affine=Vec::new();affine.try_reserve_exact(n).ok()?;
        affine.extend(self.values.iter().map(|v|v.base));affine.push(1);basis.push(affine);
        for(i,v)in self.values.iter().enumerate(){if v.step==self.q{continue;}
            let mut x=Vec::new();x.try_reserve_exact(n).ok()?;x.resize(n,0);x[i]=v.step;basis.push(x);}
        Some((self.level,basis))
    }
    pub(crate) fn next_union_earliest_depth(&self)->Option<u64>{
        if self.fixed&&!self.union_done{self.level.checked_add(1)}else{None}
    }
    /// Refine a fixed common box C to U=union_g product_hull(F_g(C)).
    /// Every branch is contained in C. Since F_g(U) subset F_g(C)
    /// subset U, this is a fixed forward cover at one extra suffix step.
    /// A branch equal to C proves this alternative adds no information.
    pub(crate) fn advance_union(&mut self,c:&PackedAffine,budget:usize,proceed:&impl Fn()->bool)->Option<(CheckedCover,usize)>{
        let level=self.next_union_earliest_depth()?;
        if c.rank_digits!=self.rank||u64::from(c.prime)!=self.q||c.digest!=self.digest||!proceed(){return None;}
        let routes=c.route_generators() as usize;if routes==0{return None;}
        let counts_bytes=routes.checked_mul(size_of::<usize>())?;
        let mut charge=routes.checked_mul(size_of::<Image>())?.checked_add(size_of::<CheckedCover>())?;
        if charge.checked_add(counts_bytes)?>budget{return None;}
        let mut counts=Vec::new();counts.try_reserve_exact(routes).ok()?;
        for g in 0..routes{
            let mut count=0usize;let mut proper=false;
            for i in 0..self.rank{
                if !proceed(){return None;}
                let v=self.image(c,g,i);let old=self.values[i];
                if v.step%old.step!=0||v.base%old.step!=old.base{return None;}
                proper|=v!=old;
                if v.base!=0||v.step!=u64::from(c.digit_geometry(i).2){
                    count+=1;charge=charge.checked_add(size_of::<(u64,Vec<(usize,u64)>)>())?
                        .checked_add((1+usize::from(v.base!=0))*size_of::<(usize,u64)>())?;
                    if charge.checked_add(counts_bytes)?>budget{return None;}
                }
            }
            if !proper{self.union_done=true;return None;}
            counts.push(count);
        }
        let mut images=Vec::new();images.try_reserve_exact(routes).ok()?;
        for(g,&count)in counts.iter().enumerate(){
            let mut constraints=Vec::new();constraints.try_reserve_exact(count).ok()?;
            for i in 0..self.rank{
                if !proceed(){return None;}
                let v=self.image(c,g,i);if v.base==0&&v.step==u64::from(c.digit_geometry(i).2){continue;}
                let mut form=Vec::new();form.try_reserve_exact(if v.base==0{1}else{2}).ok()?;
                form.push((i,1));if v.base!=0{form.push((self.rank,v.step-v.base));}
                constraints.push((v.step,form));
            }
            images.push(Image{columns:Vec::new(),constraints});
        }
        // Exact duplicate branches cannot affect membership. No hash-based
        // exclusion and no claim that proper branches cannot cover C jointly.
        images.sort_unstable_by(|a,b|a.constraints.cmp(&b.constraints));images.dedup_by(|a,b|a.constraints==b.constraints);
        let charge=images.iter().try_fold(images.capacity()*size_of::<Image>()+size_of::<CheckedCover>(),|n,im|{
            let n=n.checked_add(im.constraints.capacity()*size_of::<(u64,Vec<(usize,u64)>)>())?;
            im.constraints.iter().try_fold(n,|s,(_,f)|s.checked_add(f.capacity()*size_of::<(usize,u64)>()))
        })?;
        if charge.checked_add(counts_bytes)?>budget{return None;}
        let cover=CheckedCover{rows:self.rank+1,cols:1,q:self.q,physical_bound:self.q,
            range_exclusion:false,earliest_depth:level,fixed_span:true,images,branch_bounds:None};
        self.union_done=true;Some((cover,charge))
    }

}

#[cfg(test)]
mod tests{
    use super::*;
    use mgbfs_core::graph_definition::{GraphAction,GraphDefinitionV2,MatrixGeneratorV2};
    use std::collections::BTreeSet;
    fn graph(q:u32,n:usize,root:Vec<i64>,m:Vec<Vec<i64>>)->GraphDefinitionV2{
        GraphDefinitionV2{schema:2,name:"product coset control".into(),generator_names:(0..m.len()).map(|j|j.to_string()).collect(),
            action:GraphAction::Matrix{rows:n as u32,cols:1,generators:m.into_iter().map(|matrix|MatrixGeneratorV2{matrix,modulo:q}).collect()},
            start:root,expected_max_unique_states:None}
    }
    // Decode the actual native compact chart independently of the proof.
    fn physical(c:&PackedAffine,z:&[u64])->Vec<i64>{(0..c.output_elements as usize).map(|i|{
        let a=c.decode_offsets[i] as usize;let b=c.decode_offsets[i+1] as usize;
        (a..b).fold(u64::from(c.decode_bias[i]),|sum,k|(sum+u64::from(c.decode_coefficients[k])*z[c.decode_columns[k] as usize])%u64::from(c.prime)) as i64
    }).collect()}
    fn member(p:&CheckedCover,z:&[u64])->bool{p.images.iter().any(|im|im.constraints.iter().all(|(d,f)|{
        f.iter().fold(0u64,|sum,&(i,a)|(sum+a*if i==z.len(){1}else{z[i]})%p.q)%d==0
    }))}
    fn brute(g:&GraphDefinitionV2,c:&PackedAffine,limit:usize)->(usize,usize){
        let q=u64::from(c.prime);let r=c.rank_digits;
        let states=(0..q.pow(r as u32)).map(|mut k|{let z=(0..r).map(|_|{let v=k%q;k/=q;v}).collect::<Vec<_>>();(physical(c,&z),z)}).collect::<std::collections::BTreeMap<_,_>>();
        let mut live=states.keys().cloned().collect::<BTreeSet<_>>();let cost=PackedProduct::payload_bound(c).unwrap();
        assert!(PackedProduct::new(c,cost-1).is_none());let mut verifier=PackedProduct::new(c,cost).unwrap();let mut steps=0;let mut removed=0;
        for _ in 0..limit{
            let Some(level)=verifier.next_earliest_depth()else{break;};
            assert!(verifier.advance(c,&||false).is_none());assert_eq!(verifier.next_earliest_depth(),Some(level));
            let active=c.route_labels.clone().unwrap_or_else(||(0..g.generator_count()).collect());
            let next=live.iter().flat_map(|x|active.iter().map(|&i|g.successor(x,i).unwrap())).collect::<BTreeSet<_>>();
            let receipt=verifier.advance(c,&||true).unwrap();assert_eq!(receipt.earliest_depth(),level);
            assert!(next.iter().all(|x|member(&receipt,&states[x])));
            let admitted=states.values().filter(|z|member(&receipt,z)).count();removed+=states.len()-admitted;
            let wire=receipt.wire_v3(level,usize::MAX).unwrap();assert_eq!(wire.rows,r as u32+1);assert_eq!(wire.cols,1);
            for constraint in &wire.constraints{for term in &wire.terms[constraint.begin as usize..(constraint.begin+constraint.count) as usize]{assert!(0<term.coefficient&&term.coefficient<constraint.divisor);}}
            // A fixed coordinate hull still contains every future exact
            // state; respect any residual discrepancy in the product hull.
            live=next;steps+=1;
        }
        (steps,removed)
    }
    fn retired_layers(g:&GraphDefinitionV2,c:&PackedAffine)->usize{
        let q=u64::from(c.prime);let r=c.rank_digits;
        let states=(0..q.pow(r as u32)).map(|mut k|{let z=(0..r).map(|_|{let v=k%q;k/=q;v}).collect::<Vec<_>>();(physical(c,&z),z)}).collect::<std::collections::BTreeMap<_,_>>();
        let active=c.route_labels.clone().unwrap_or_else(||(0..g.generator_count()).collect());
        let mut verifier=PackedProduct::new(c,usize::MAX).unwrap();let mut cover=None;
        let mut current=BTreeSet::from([g.start.clone()]);let mut prior=BTreeSet::new();let mut seen=current.clone();let mut retired=0;
        for (depth,exact) in g.exact_layers(10000).unwrap().into_iter().enumerate(){
            assert_eq!(current,exact.into_iter().collect());
            let d=depth as u64;
            if verifier.next_earliest_depth().is_some_and(|next|next<=d){cover=verifier.advance(c,&||true);}
            if let Some(p)=cover.as_ref(){
                let count=seen.len();seen.retain(|x|current.contains(x)||prior.contains(x)||member(p,&states[x]));retired+=count-seen.len();
            }
            let mut next=BTreeSet::new();for x in &current{for &i in &active{let y=g.successor(x,i).unwrap();if seen.insert(y.clone()){next.insert(y);}}}
            prior=current;current=next;
        }
        assert!(current.is_empty());retired
    }
    #[test]
    fn product_coset_noninvertible_and_affine_constant(){
        let g=graph(4,2,vec![1,1],vec![vec![2,0,0,1]]);
        let c=PackedAffine::compile_layout_for_test(&g,"matrix-rooted-sparse",false,false).unwrap();
        let mut p=PackedProduct::new(&c,usize::MAX).unwrap();let a=p.advance(&c,&||true).unwrap();
        assert_eq!(p.values,[Coset{base:1,step:2}]);assert!(member(&a,&[1])&&!member(&a,&[2]));
        let b=p.advance(&c,&||true).unwrap();assert_eq!(p.values,[Coset{base:3,step:4}]);assert!(member(&b,&[3])&&!member(&b,&[1]));
        assert!(p.advance(&c,&||true).unwrap().fixed_span());assert_eq!(brute(&g,&c,5),(3,8));
        let other=graph(4,2,vec![1,1],vec![vec![0,0,0,1]]);
        let d=PackedAffine::compile_layout_for_test(&other,"matrix-rooted-sparse",false,false).unwrap();
        let mut p=PackedProduct::new(&c,usize::MAX).unwrap();assert!(p.advance(&d,&||true).is_none());assert_eq!(p.next_earliest_depth(),Some(1));
    }
    #[test]
    fn product_coset_all_suffixes_mixed_ring_control(){
        let mut cases=0;let mut removed=0;let mut seed=113u64;
        let mut rand=|q:u32|{seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);((seed>>32)%u64::from(q)) as i64};
        for q in 2..=7{for _ in 0..24{let n=3;let root=(0..n).map(|_|rand(q)).collect();let m=(0..3).map(|_|(0..n*n).map(|_|rand(q)).collect()).collect();
            let g=graph(q,n,root,m);let c=PackedAffine::compile_layout_for_test(&g,"matrix-rooted-sparse",true,false).unwrap();
            let (_,r)=brute(&g,&c,8);removed+=r;cases+=1;}}
        eprintln!("product exact suffix controls: {cases}, excluded box entries across depths {removed}");
    }
    #[test]
    fn product_coset_contracting_multilabel_and_retired_layers(){
        let mut cases=0;let mut excluded=0;let mut retired=0;let mut seed=912u64;
        let mut rand=|q:u32|{seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);((seed>>32)%u64::from(q)) as i64};
        for q in 2..=7{
            let divisor=(2..=q).find(|p|q%p==0).unwrap() as i64;
            for trial in 0..24{
                let root=vec![0,rand(q),1];let mut m=Vec::new();
                for label in 0..3{
                    let mut a=vec![0i64;9];a[0]=rand(q)*divisor%i64::from(q);a[1]=rand(q)*divisor%i64::from(q);
                    a[2]=(1+rand(q)*divisor)%i64::from(q);
                    if label==0{a[4]=1;a[5]=1;}else{a[3]=rand(q);a[4]=rand(q);a[5]=rand(q);}
                    a[8]=1;m.push(a);
                }
                let g=graph(q,3,root,m);
                let c=PackedAffine::compile_layout_for_test(&g,"matrix-rooted-sparse",trial%2==0,false).unwrap();
                let (_,e)=brute(&g,&c,8);assert!(e>0);excluded+=e;retired+=retired_layers(&g,&c);cases+=1;
            }
        }
        eprintln!("product contracting controls: {cases}, excluded box entries {excluded}, actually retained-BFS removed {retired}");
        assert!(retired>0);
    }
    #[test]
    fn product_coset_wide_common_contraction_without_dense_hull(){
        let n=81;let mut m=Vec::new();
        for i in 1..n-1{let mut a=vec![0i64;n*n];for j in 0..n{a[j*n+j]=1;}
            a[0]=0;a[n-1]=1;a[i*n+n-1]=1;m.push(a);}
        let mut root=vec![0;n];root[n-1]=1;let g=graph(2,n,root,m);
        let c=PackedAffine::compile_layout_for_test(&g,"matrix-rooted-sparse",false,true).unwrap();
        assert!(c.coordinates.is_none()&&c.rank_digits==80);
        let budget=PackedProduct::payload_bound(&c).unwrap();let mut p=PackedProduct::new(&c,budget).unwrap();
        let a=p.advance(&c,&||true).unwrap();assert!(a.informative());assert_eq!(a.images[0].constraints.len(),1);
        assert_eq!(a.images[0].constraints[0],(2,vec![(0,1),(80,1)]));
        let mut z=vec![0;80];assert!(!member(&a,&z));z[0]=1;assert!(member(&a,&z));
        assert!(p.advance(&c,&||true).unwrap().fixed_span());
        eprintln!("wide product cover proof payload bound: {budget} bytes, one constraint on 80 coordinates");
    }
    #[test]
    fn ideal_product_reuses_key_constraints_and_refines_actual_label_union(){
        let g=graph(60,3,vec![0,0,1],vec![vec![0,0,30,0,0,0,0,0,1],
            vec![0,0,0,0,0,20,0,0,1]]);
        let c=PackedAffine::compile_layout_with_headroom_for_test(&g,"matrix-rooted-ideal",false,false,u64::MAX).unwrap();
        assert_eq!(c.rank_digits,2);assert_eq!(c.key_bytes,1);
        let mut p=PackedProduct::new(&c,usize::MAX).unwrap();
        assert_eq!(p.values,vec![Coset{base:0,step:30},Coset{base:0,step:20}]);
        let common=p.advance(&c,&||true).unwrap();
        assert!(common.fixed_span()&&!common.informative(),"key ideal alone cannot exclude any valid key");
        let (cover,_)=p.advance_union(&c,usize::MAX,&||true).unwrap();
        assert!(cover.informative());
        let mut excluded=0;
        for a in [0u64,30]{for b in [0u64,20,40]{
            let z=[a,b];assert!(c.pack(&[a as u32,b as u32]).is_ok());
            let m=member(&cover,&z);assert_eq!(m,z==[30,0]||z==[0,20]);
            excluded+=usize::from(!m);
            for label in 0..g.generator_count(){
                let y=g.successor(&physical(&c,&z),label).unwrap();
                assert!(member(&cover,&[y[0]as u64,y[1]as u64]));
            }
        }}
        assert_eq!(excluded,4);
    }
    #[test]
    fn product_coset_union_recovers_blind_common_and_fixed_suffixes(){
        let n=5;let mut matrices=Vec::new();
        for i in 0..n-1{let mut a=vec![0i64;n*n];for k in 0..n{a[k*n+k]=1;}
            a[i*n+i]=0;a[i*n+n-1]=1;matrices.push(a);}
        let mut root=vec![0;n];root[n-1]=1;let g=graph(2,n,root,matrices);
        let c=PackedAffine::compile_layout_for_test(&g,"matrix-rooted-sparse",false,false).unwrap();
        let mut p=PackedProduct::new(&c,usize::MAX).unwrap();let common=p.advance(&c,&||true).unwrap();
        assert!(common.fixed_span()&&!common.informative());assert_eq!(p.next_union_earliest_depth(),Some(2));
        assert!(p.advance_union(&c,0,&||true).is_none());assert_eq!(p.next_union_earliest_depth(),Some(2));
        assert!(p.advance_union(&c,usize::MAX,&||false).is_none());assert_eq!(p.next_union_earliest_depth(),Some(2));
        let (u,charge)=p.advance_union(&c,usize::MAX,&||true).unwrap();
        assert!(charge>0&&u.informative()&&u.fixed_span());assert_eq!(u.images.len(),4);assert!(p.next_union_earliest_depth().is_none());
        for key in 0u64..16{let z=(0..4).map(|i|(key>>i)&1).collect::<Vec<_>>();
            assert_eq!(member(&u,&z),key!=0);
            let x=physical(&c,&z);
            for i in 0..g.generator_count(){let y=g.successor(&x,i).unwrap();
                let yz=y[..4].iter().map(|&v|v as u64).collect::<Vec<_>>();assert!(member(&u,&yz));}
        }
        eprintln!("blind common recovered by {} sparse branches and {charge} bytes",u.images.len());
    }
}
