//! Certified positive return words for finite permutation and uniform-ring linear actions.
//! The radius is an upper bound, never an estimate of the actual diameter.

use std::collections::{HashSet, VecDeque};
use std::mem::size_of;
use std::hash::Hash;
use mgbfs_core::graph_definition::{GraphAction, GraphDefinitionV2};
use crate::future_cover_certificate::{RootModuleEvidence,ReturnRootOutcome};

fn gcd(mut a:u64,mut b:u64)->u64{
    while b!=0{let r=a%b;a=b;b=r;}a
}
fn inverse_and_order(g:&[u32])->Option<(Vec<u32>,Option<u64>)>{
    if g.is_empty() || g.len()>u32::MAX as usize{return None;}
    let mut inverse=vec![u32::MAX;g.len()];
    for (i,&v) in g.iter().enumerate(){
        let x=inverse.get_mut(v as usize)?;
        if *x!=u32::MAX{return None;}
        *x=i as u32;
    }
    let mut seen=vec![false;g.len()];
    let mut order=Some(1u64);
    for i in 0..g.len(){
        if seen[i]{continue;}
        let mut j=i;let mut n=0u64;
        while !seen[j]{seen[j]=true;n+=1;j=g[j] as usize;}
        order=order.and_then(|o|(o/gcd(o,n)).checked_mul(n));
    }
    Some((inverse,order))
}

struct Search<T> {
    seen:HashSet<Vec<T>>,
    frontier:VecDeque<(Vec<T>,u64)>,
    next_label:usize,
}
pub(crate) struct ReturnRadius {
    generators:Vec<Vec<u32>>,
    inverses:Vec<Vec<u32>>,
    bounds:Vec<Option<u64>>,
    search:Option<Search<u32>>,
    compositions:u64,
}
impl ReturnRadius {
    pub(crate) fn new(moves:&[Vec<u32>],budget:usize)->Option<Self>{
        let n=moves.first()?.len();
        // Operators and inverses, vector headers, order scratch, and
        // references used by the temporary direct-inverse index.
        let required=moves.len().checked_mul(n.checked_mul(8)?
            .checked_add(3*size_of::<Vec<u32>>()+size_of::<Option<u64>>()+2*size_of::<&[u32]>())?)?
            .checked_add(n.checked_mul(5)?)?;
        if required>budget{return None;}
        if moves.iter().any(|g|g.len()!=n){return None;}
        let available:HashSet<&[u32]>=moves.iter().map(Vec::as_slice).collect();
        let mut generators=Vec::new();
        let mut inverses=Vec::new();
        let mut bounds=Vec::new();
        let mut unique=HashSet::new();
        for g in moves{
            if !unique.insert(g.as_slice()){continue;}
            let (inv,order)=inverse_and_order(g)?;
            let mut bound=order.map(|o|o-1);
            if available.contains(inv.as_slice()){
                bound=Some(bound.unwrap_or(u64::MAX).min(1));
            }
            generators.push(g.clone());inverses.push(inv);bounds.push(bound);
        }
        Some(Self{generators,inverses,bounds,search:None,compositions:0})
    }
    pub(crate) fn bound(&self)->Option<u64>{
        self.bounds.iter().try_fold(0u64,|a,&b|Some(a.max(b?)))
    }
    pub(crate) fn compositions(&self)->u64{self.compositions}
    pub(crate) fn certificate_bounds(&self)->&[Option<u64>]{&self.bounds}

    /// Only bought at actual minimum-extent failure, when stopping the
    /// graph traversal is the alternative. The useful horizon is derived
    /// from the oldest retireable page, not a magic word length.
    /// Resume the same exact operator BFS on later pressured boundaries.
    pub(crate) fn refine(&mut self,target:u64,budget:usize,proceed:impl Fn()->bool){
        refine_products(&self.generators,&self.inverses,&mut self.bounds,
            &mut self.search,&mut self.compositions,target,budget,proceed,
            |n| (0..n as u32).collect(),
            |generator,current,child| child.extend(generator.iter().map(|&x|current[x as usize])));
    }
}

fn radius(bounds:&[Option<u64>])->Option<u64>{
    bounds.iter().try_fold(0u64,|a,&b|Some(a.max(b?)))
}

fn refine_products<T: Copy+Eq+Hash>(
    generators:&[Vec<T>],inverses:&[Vec<T>],bounds:&mut [Option<u64>],
    search:&mut Option<Search<T>>,compositions:&mut u64,target:u64,budget:usize,
    proceed:impl Fn()->bool,root:impl FnOnce(usize)->Vec<T>,
    compose:impl Fn(&[T],&[T],&mut Vec<T>),
){
    if radius(bounds).is_some_and(|r|r<=target) || target==0{return;}
    let n=generators[0].len();
    // Two state vectors and public hash/queue metadata; use actual element width.
    let Some(entry)=n.checked_mul(2*size_of::<T>()).and_then(|x|x.checked_add(
        size_of::<Vec<T>>()+size_of::<(Vec<T>,u64)>()+size_of::<u8>())) else{return};
    let mut remaining=budget;
    if search.is_none(){
        if entry>remaining || !proceed(){return;}
        let root=root(n);
        let mut seen=HashSet::new();let mut frontier=VecDeque::new();
        if seen.try_reserve(1).is_err()||frontier.try_reserve(1).is_err(){return;}
        seen.insert(root.clone());frontier.push_back((root,0));
        *search=Some(Search{seen,frontier,next_label:0});
        remaining-=entry;
    }
    while proceed() && !radius(bounds).is_some_and(|r|r<=target){
        let q=search.as_mut().unwrap();
        let Some((current,depth))=q.frontier.front() else{break};
        let Some(next_depth)=depth.checked_add(1) else{break};
        if next_depth>target||remaining<entry{break;}
        let generator=&generators[q.next_label];
        let mut child=Vec::new();
        if child.try_reserve_exact(n).is_err(){break;}
        compose(generator,current,&mut child);
        *compositions=compositions.saturating_add(1);
        for (inv,bound) in inverses.iter().zip(bounds.iter_mut()){
            if *inv==child && bound.map_or(true,|b|next_depth<b){*bound=Some(next_depth);}
        }
        if !q.seen.contains(&child){
            if q.seen.try_reserve(1).is_err()||q.frontier.try_reserve(1).is_err(){break;}
            q.seen.insert(child.clone());q.frontier.push_back((child,next_depth));
            remaining-=entry;
        }
        q.next_label+=1;
        if q.next_label==generators.len(){q.frontier.pop_front();q.next_label=0;}
    }
}

// Exact ring composition of normalized coefficient arrays. These are proof
// operators, not submitted CUDA generators. Only admitted original maps
// need the signed-dot-product contract of GraphDefinitionV2.
fn matrix_product(a:&[u64],b:&[u64],out:&mut Vec<u64>,n:usize,q:u64){
    out.resize(a.len(),0);
    for i in 0..n{
        for k in 0..n{
            let x=a[i*n+k];if x==0{continue;}
            for j in 0..n{
                let v=&mut out[i*n+j];
                if q==0{*v=v.wrapping_add(x.wrapping_mul(b[k*n+j]));}
                else{*v=(*v+x*b[k*n+j])%q;}
            }
        }
    }
}

pub(crate) struct MatrixReturnRadius{
    n:usize,q:u64,
    generators:Vec<Vec<u64>>,inverses:Vec<Vec<u64>>,
    bounds:Vec<Option<u64>>,search:Option<Search<u64>>,compositions:u64,
}
impl MatrixReturnRadius{
    // Budget counts simultaneously live matrix payloads, not allocator-private
    // bookkeeping. The inverse routine uses augmented 2n^2 rows, identity,
    // current inverse, canonical operand and product; also returns cloned
    // metadata and action, then normalized matrices coexist during conversion.
    fn preparation_bytes(g:&GraphDefinitionV2)->Option<usize>{
        let GraphAction::Matrix{rows,generators,..}=&g.action else{return None};
        let square=(*rows as usize).checked_mul(*rows as usize)?;
        let array=square.checked_mul(size_of::<u64>())?;
        let metadata=g.start.len().checked_mul(size_of::<i64>())?
            .checked_add(g.name.len())?.checked_add(g.generator_names.iter().try_fold(0usize,
                |a,s|a.checked_add(s.len().checked_add(size_of::<String>())?))?)?;
        let group=generators.len().checked_mul(array.checked_add(
            size_of::<mgbfs_core::graph_definition::MatrixGeneratorV2>())?)?;
        let normalized=generators.len().checked_mul(array.checked_mul(2)?
            .checked_add(2*size_of::<Vec<u64>>()+size_of::<Option<u64>>()
                +2*size_of::<&[u64]>())?)?;
        // Inverse list + temporary clone of original action + normalized
        // lists; seven explicit square arrays (inverse solve and verification).
        group.checked_mul(2)?.checked_add(normalized)?
            .checked_add(array.checked_mul(7)?)?.checked_add(metadata.checked_mul(2)?)
    }
    pub(crate) fn new(g:&GraphDefinitionV2,budget:usize)->Option<Self>{
        if Self::preparation_bytes(g)?>budget{return None;}
        let GraphAction::Matrix{rows,generators,..}=&g.action else{return None};
        let n=*rows as usize;
        let q=u64::from(generators.first()?.modulo);
        let reverse=g.reversed_for_paths(&[g.start.clone()]).ok()?;
        let GraphAction::Matrix{generators:reversed,..}=reverse.action else{return None};
        let norm=|a:&[i64]| a.iter().map(|&x|if q==0{x as u64}else{x.rem_euclid(q as i64) as u64}).collect::<Vec<_>>();
        let eye=(0..n*n).map(|i|u64::from(i/n==i%n)).collect::<Vec<_>>();
        let all=generators.iter().map(|g|norm(&g.matrix)).collect::<Vec<_>>();
        let available:HashSet<&[u64]>=all.iter().map(Vec::as_slice).collect();
        let mut seen=HashSet::new();let mut gs=Vec::new();let mut inverses=Vec::new();let mut bounds=Vec::new();
        for (g,inv) in all.iter().zip(reversed){
            if !seen.insert(g.as_slice()){continue;}
            let inverse=norm(&inv.matrix);
            bounds.push(if inverse==eye{Some(0)}else if available.contains(inverse.as_slice()){Some(1)}else{None});
            gs.push(g.clone());inverses.push(inverse);
        }
        Some(Self{n,q,generators:gs,inverses,bounds,search:None,compositions:0})
    }
    fn bound(&self)->Option<u64>{radius(&self.bounds)}
    fn refine(&mut self,target:u64,budget:usize,proceed:impl Fn()->bool){
        let n=self.n;let q=self.q;
        refine_products(&self.generators,&self.inverses,&mut self.bounds,
            &mut self.search,&mut self.compositions,target,budget,proceed,
            |len|(0..len).map(|i|u64::from(i/n==i%n)).collect(),
            |g,current,child|matrix_product(g,current,child,n,q));
    }
}

enum ModulePreparation{Ready(ModuleReturnRadius),NonSurjective(RootModuleEvidence),Declined,Deferred}
pub(crate) struct ModuleReturnRadius{
    n:usize,q:u64,root:Vec<u64>,generators:Vec<Vec<u64>>,
    bounds:Vec<Option<u64>>,search:Option<Search<u64>>,compositions:u64,
}
fn apply_module(a:&[u64],x:&[u64],out:&mut Vec<u64>,n:usize,q:u64){
    // Column-major images of a spanning set: no ambient n*n product.
    out.resize(x.len(),0);
    for (v,y) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)){
        for (row,z) in a.chunks_exact(n).zip(y){
            *z=row.iter().zip(v).fold(0u64,|acc,(&a,&b)|{
                if q==0{acc.wrapping_add(a.wrapping_mul(b))}
                else{(acc+a*b)%q}
            });
        }
    }
}
impl ModuleReturnRadius{
    fn preparation_bytes(g:&GraphDefinitionV2)->Option<usize>{
        let GraphAction::Matrix{rows,generators,..}=&g.action else{return None};
        let n=*rows as usize;
        let form=n.checked_mul(size_of::<Vec<u64>>())?.checked_add(
            n.checked_mul(n)?.checked_mul(size_of::<u64>())?)?;
        let constraint=n.checked_mul(size_of::<(u64,Vec<(usize,u64)>)>())?
            .checked_add(n.checked_mul(n)?.checked_mul(size_of::<(usize,u64)>())?)?;
        let basis=form.checked_mul(2)?.checked_add(constraint)?
            .checked_add(n.checked_mul(size_of::<u128>())?)?;
        // Two live basis forms, union up to 2n columns, elimination
        // matrix up to 2n columns, U/W and image/verification scratch.
        let scratch=basis.checked_mul(2)?.checked_add(form.checked_mul(8)?)?;
        let moves=generators.len().checked_mul(
            form.checked_add(size_of::<Vec<u64>>()+size_of::<Option<u64>>()+size_of::<&[u64]>())?)?;
        scratch.checked_add(moves)?.checked_add(form.checked_mul(2)?)
    }
    fn new(g:&GraphDefinitionV2,budget:usize,proceed:&impl Fn()->bool)->ModulePreparation{
        use ModulePreparation::*;
        if Self::preparation_bytes(g).map_or(true,|b|b>budget)||!proceed(){return Deferred;}
        let GraphAction::Matrix{rows,cols,generators}=&g.action else{return Declined};
        let n=*rows as usize;
        let ops=generators.iter().map(|g|(g.modulo,g.matrix.as_slice())).collect::<Vec<_>>();
        let (mut moves,basis,q)=match crate::future_cover_certificate::return_root_module(n,*cols as usize,&g.start,&ops,proceed){
            ReturnRootOutcome::Bijective(m,b,q)=>(m,b,q),
            ReturnRootOutcome::NonSurjective(e)=>return NonSurjective(e),
            ReturnRootOutcome::Declined=>return Declined,
            ReturnRootOutcome::Deferred=>return Deferred,
        };
        // Deduplicate exact normalized maps, preserve first-occurrence order.
        let mut seen=HashSet::new();
        let keep=moves.iter().map(|g|seen.insert(g.as_slice())).collect::<Vec<_>>();
        drop(seen);let mut i=0;moves.retain(|_|{let k=keep[i];i+=1;k});
        let root=basis.into_iter().flatten().collect::<Vec<_>>();
        let mut child=Vec::new();
        let bounds=moves.iter().map(|g|{
            child.clear();apply_module(g,&root,&mut child,n,q);
            (child==root).then_some(0)
        }).collect();
        Ready(Self{n,q,root,generators:moves,bounds,search:None,compositions:0})
    }
    fn refine(&mut self,target:u64,budget:usize,proceed:impl Fn()->bool){
        if radius(&self.bounds).is_some_and(|r|r<=target)||target==0{return;}
        let n=self.root.len();
        let Some(entry)=n.checked_mul(2*size_of::<u64>()).and_then(|x|x.checked_add(
            size_of::<Vec<u64>>()+size_of::<(Vec<u64>,u64)>()+size_of::<u8>())) else{return};
        let mut remaining=budget;
        if self.search.is_none(){
            if entry>remaining||!proceed(){return;}
            let mut seen=HashSet::new();let mut frontier=VecDeque::new();
            if seen.try_reserve(1).is_err()||frontier.try_reserve(1).is_err(){return;}
            seen.insert(self.root.clone());frontier.push_back((self.root.clone(),0));
            self.search=Some(Search{seen,frontier,next_label:0});remaining-=entry;
        }
        while proceed()&&!radius(&self.bounds).is_some_and(|r|r<=target){
            let search=self.search.as_mut().unwrap();
            let Some((current,depth))=search.frontier.front() else{break};
            if *depth>target||remaining<entry{break;}
            let Some(next)=depth.checked_add(1) else{break};
            let label=search.next_label;
            let mut child=Vec::new();if child.try_reserve_exact(n).is_err(){break;}
            apply_module(&self.generators[label],current,&mut child,self.n,self.q);
            self.compositions=self.compositions.saturating_add(1);
            // For a finite invariant module G*W=I implies W*G=I.
            // W is the frontier word of length depth, not depth+1.
            if child==self.root && self.bounds[label].map_or(true,|b|*depth<b){
                self.bounds[label]=Some(*depth);
            }
            // Retain even the next level when at the horizon: a later
            // larger pressure horizon can resume without losing any word.
            if !search.seen.contains(&child){
                if search.seen.try_reserve(1).is_err()||search.frontier.try_reserve(1).is_err(){break;}
                search.seen.insert(child.clone());search.frontier.push_back((child,next));
                remaining-=entry;
            }
            search.next_label+=1;
            if search.next_label==self.generators.len(){search.frontier.pop_front();search.next_label=0;}
        }
    }
}

// Optional matrix inverse certification is deferred until minimum-extent
// pressure. Never buy a cubic inversion just to traverse an ample graph.
pub(crate) enum ReturnVerifier{
    Permutation(ReturnRadius),
    MatrixPending(GraphDefinitionV2),
    Matrix(MatrixReturnRadius),
    MatrixModulePending(GraphDefinitionV2),
    MatrixModule(ModuleReturnRadius),
    MatrixDeclined,
    MatrixDeclinedWithRoot(RootModuleEvidence),
}
impl ReturnVerifier{
    pub(crate) fn new(g:&GraphDefinitionV2,budget:usize)->Option<Self>{
        match &g.action{
            GraphAction::Permutation{generators,..}=>Some(Self::Permutation(ReturnRadius::new(generators,budget)?)),
            GraphAction::Matrix{generators,..}=>{
                let q=generators.first()?.modulo;
                if generators.iter().any(|g|g.modulo!=q)||
                    (q!=0&&g.start.iter().any(|&x|x<0||x>=i64::from(q))){
                    return None;
                }
                // The pending clone is smaller than the complete preparation bound.
                if MatrixReturnRadius::preparation_bytes(g)?>budget{return None;}
                Some(Self::MatrixPending(g.clone()))
            }
        }
    }
    pub(crate) fn model(&self)->&'static str{
        match self{Self::Permutation(_)=>"positive-return-word-v1",Self::MatrixModule(_)=>"positive-return-matrix-module-v1",_=>"positive-return-matrix-ring-v1"}
    }
    pub(crate) fn bound(&self)->Option<u64>{
        match self{Self::Permutation(r)=>r.bound(),Self::Matrix(r)=>r.bound(),Self::MatrixModule(r)=>radius(&r.bounds),_=>None}
    }
    pub(crate) fn certificate_bounds(&self)->&[Option<u64>]{
        match self{Self::Permutation(r)=>r.certificate_bounds(),Self::Matrix(r)=>&r.bounds,Self::MatrixModule(r)=>&r.bounds,_=>&[]}
    }
    pub(crate) fn compositions(&self)->u64{
        match self{Self::Permutation(r)=>r.compositions(),Self::Matrix(r)=>r.compositions,Self::MatrixModule(r)=>r.compositions,_=>0}
    }
    pub(crate) fn root_evidence(&self)->Option<&RootModuleEvidence>{
        if let Self::MatrixDeclinedWithRoot(e)=self{Some(e)}else{None}
    }
    pub(crate) fn release_root_evidence(&mut self){
        if matches!(self,Self::MatrixDeclinedWithRoot(_)){*self=Self::MatrixDeclined;}
    }
    pub(crate) fn matrix_surjective(&self)->bool{
        matches!(self,Self::Matrix(_)|Self::MatrixModule(_))
    }
    pub(crate) fn may_refine(&self)->bool{
        !matches!(self,Self::MatrixDeclined|Self::MatrixDeclinedWithRoot(_))
    }
    #[cfg(test)]
    pub(crate) fn refine(&mut self,target:u64,budget:usize,proceed:impl Fn()->bool){
        self.refine_shared(target,budget,false,proceed)
    }
    pub(crate) fn refine_shared(&mut self,target:u64,budget:usize,keep_root:bool,proceed:impl Fn()->bool){
        let mut remaining=budget;
        if let Self::MatrixPending(g)=self{
            if target==0||!proceed(){return;}
            let Some(required)=MatrixReturnRadius::preparation_bytes(g) else{return};
            if required>remaining{return;}
            let prepared=MatrixReturnRadius::new(g,required);
            if let Some(r)=prepared{*self=Self::Matrix(r);}
            else if let Self::MatrixPending(g)=std::mem::replace(self,Self::MatrixDeclined){
                *self=Self::MatrixModulePending(g);
            }
            remaining-=required;
        }
        if let Self::MatrixModulePending(g)=self{
            let Some(required)=ModuleReturnRadius::preparation_bytes(g) else{return};
            if required>remaining||!proceed(){return;}
            match ModuleReturnRadius::new(g,required,&proceed){
                ModulePreparation::Ready(r)=>{*self=Self::MatrixModule(r);remaining-=required;}
                ModulePreparation::Deferred=>return,
                ModulePreparation::Declined=>{*self=Self::MatrixDeclined;return;}
                ModulePreparation::NonSurjective(e)=>{
                    *self=if keep_root{Self::MatrixDeclinedWithRoot(e)}else{Self::MatrixDeclined};
                    return;
                }
            }
        }
        match self{
            Self::Permutation(r)=>r.refine(target,remaining,proceed),
            Self::Matrix(r)=>r.refine(target,remaining,proceed),
            Self::MatrixModule(r)=>r.refine(target,remaining,proceed),
            _=>{}
        }
    }

}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn return_radius_uses_power_and_explicit_inverse(){
        let g=vec![1,2,3,0];let h=vec![2,0,1,3];
        let r=ReturnRadius::new(&[g,h],usize::MAX).unwrap();
        assert_eq!(r.bound(),Some(3));
        let r=ReturnRadius::new(&[vec![1,2,3,0],vec![3,0,1,2]],usize::MAX).unwrap();
        assert_eq!(r.bound(),Some(1));
    }
    #[test]
    fn return_radius_operator_search_can_resume_with_real_word(){
        let g=vec![1,2,3,4,0];let h=vec![2,3,4,0,1];
        let mut r=ReturnRadius::new(&[g,h],usize::MAX).unwrap();
        assert_eq!(r.bound(),Some(4));
        r.refine(2,0,||true);assert_eq!(r.bound(),Some(4));
        r.refine(2,usize::MAX,||true);assert_eq!(r.bound(),Some(2));
        assert!(r.compositions()>0);
    }
    fn matrix_graph(q:u32,n:u32,matrices:Vec<Vec<i64>>,start:Vec<i64>)->GraphDefinitionV2{
        use mgbfs_core::graph_definition::MatrixGeneratorV2;
        GraphDefinitionV2{schema:2,name:"return matrix proof".into(),
            generator_names:(0..matrices.len()).map(|i|i.to_string()).collect(),
            action:GraphAction::Matrix{rows:n,cols:1,generators:matrices.into_iter()
                .map(|matrix|MatrixGeneratorV2{matrix,modulo:q}).collect()},
            start,expected_max_unique_states:None}
    }
    fn assert_edges(g:&GraphDefinitionV2,radius:u64){
        let layers=g.exact_layers(10000).unwrap();
        let d:std::collections::HashMap<_,_>=layers.into_iter().enumerate()
            .flat_map(|(i,l)|l.into_iter().map(move |x|(x,i as u64))).collect();
        for (x,&depth) in &d{
            for j in 0..g.generator_count(){
                assert!(depth<=d[&g.successor(x,j).unwrap()]+radius);
            }
        }
    }
    #[test]
    fn return_radius_matrix_pressure_and_actual_edges(){
        let g=matrix_graph(7,2,vec![vec![2,0,0,1],vec![1,0,0,2]],vec![1,1]);
        let required=MatrixReturnRadius::preparation_bytes(&g).unwrap();
        assert!(ReturnVerifier::new(&g,required-1).is_none());
        let mut r=ReturnVerifier::new(&g,required).unwrap();
        assert_eq!(r.model(),"positive-return-matrix-ring-v1");
        assert_eq!(r.bound(),None);
        r.refine(2,required-1,||true);assert!(matches!(r,ReturnVerifier::MatrixPending(_)));
        r.refine(2,usize::MAX,||false);assert!(matches!(r,ReturnVerifier::MatrixPending(_)));
        r.refine(1,usize::MAX,||true);assert_eq!(r.bound(),None);
        let before=r.compositions();
        r.refine(2,0,||true);assert_eq!(r.compositions(),before);
        r.refine(2,usize::MAX,||true);
        assert_eq!(r.bound(),Some(2));assert!(r.compositions()>before);
        assert_edges(&g,2);
    }
    #[test]
    fn return_radius_matrix_composite_and_word_rings(){
        for (q,matrices,start,expected) in [
            (3,vec![vec![1,1,0,1]],vec![0,1],2),
            (6,vec![vec![2,3,3,2]],vec![1,0],1),
            (8,vec![vec![3]],vec![1],1),
            (0,vec![vec![-1]],vec![1],1),
            (0,vec![vec![i64::MIN+1]],vec![1],1),
            (7,vec![vec![2],vec![4],vec![8]],vec![1],1),
        ]{
            let g=matrix_graph(q,start.len() as u32,matrices,start);
            let mut r=ReturnVerifier::new(&g,usize::MAX).unwrap();
            r.refine(2,usize::MAX,||true);
            assert_eq!(r.bound(),Some(expected));
            assert_edges(&g,expected);
        }
    }
    #[test]
    fn return_radius_matrix_refuses_unsupported_not_global_impossibility(){
        for g in [
            matrix_graph(6,1,vec![vec![2]],vec![1]),
            matrix_graph(7,1,vec![vec![i64::MAX]],vec![1]),
        ]{
            let mut r=ReturnVerifier::new(&g,usize::MAX).unwrap();
            r.refine(8,usize::MAX,||true);assert!(matches!(r,ReturnVerifier::MatrixDeclined));
            assert_eq!(r.bound(),None);
        }
        let mut g=matrix_graph(7,1,vec![vec![2],vec![4]],vec![1]);
        if let GraphAction::Matrix{generators,..}=&mut g.action{generators[1].modulo=5;}
        assert!(ReturnVerifier::new(&g,usize::MAX).is_none());
        assert!(ReturnVerifier::new(&matrix_graph(7,1,vec![vec![2]],vec![-1]),usize::MAX).is_none());
    }
    #[test]
    fn return_radius_matrix_singular_ambient_invariant_module(){
        for (q,matrices,start,expected) in [
            (7,vec![vec![2,0,0,0]],vec![1,0],2),
            (8,vec![vec![3,0,0,2]],vec![2,0],1),
            (6,vec![vec![2,0,0,0]],vec![2,0],1),
            (0,vec![vec![-1,0,0,0]],vec![1,0],1),
            (7,vec![vec![2,0,0,0],vec![4,0,0,0]],vec![1,0],1),
        ]{
            let g=matrix_graph(q,2,matrices,start);
            let mut r=ReturnVerifier::new(&g,usize::MAX).unwrap();
            r.refine(2,usize::MAX,||true);
            assert_eq!(r.model(),"positive-return-matrix-module-v1");
            assert_eq!(r.bound(),Some(expected));
            assert_edges(&g,expected);
        }
    }
    #[test]
    fn return_radius_matrix_restricted_random_and_resumable(){
        let mut seed=17u64;
        let mut rng=||{seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);seed>>32};
        let mut certified=0;
        for q in [2,3,4,5,6,7,8]{
            for _ in 0..10{
                let matrices=(0..3).map(|_|{
                    let a=(rng()%q as u64) as i64;
                    let b=(rng()%q as u64) as i64;
                    let c=(rng()%q as u64) as i64;
                    vec![1+a*b,a,c,b,1,c,0,0,0]
                }).collect();
                let g=matrix_graph(q,3,matrices,vec![0,1,0]);
                let mut r=ReturnVerifier::new(&g,usize::MAX).unwrap();
                // Only the ambient inverse budget was admitted here; retain
                // pending module work, then resume without repeating inversion.
                let budget=MatrixReturnRadius::preparation_bytes(&g).unwrap();
                r.refine(3,budget,||true);
                assert!(matches!(r,ReturnVerifier::MatrixModulePending(_)));
                r.refine(3,usize::MAX,||true);
                assert!(matches!(r,ReturnVerifier::MatrixModule(_)));
                r.refine(12,usize::MAX,||true);
                if let Some(radius)=r.bound(){assert_edges(&g,radius);certified+=1;}
            }
        }
        println!("restricted matrix random certified: {certified}/70");
        assert_eq!(certified,70);
    }
    #[test]
    fn return_radius_shares_checked_failed_surjectivity_root(){
        use crate::future_cover_certificate::{CoverVerifier,RootRebaseOutcome};
        let a=vec![0,0,0,1,0,0,0,0,1];
        let b=vec![0,0,1,1,0,0,0,0,0];
        let g=matrix_graph(7,3,vec![a.clone(),b.clone()],vec![1,0,0]);
        let mut r=ReturnVerifier::new(&g,usize::MAX).unwrap();
        r.refine_shared(4,usize::MAX,true,||true);
        assert_eq!(r.bound(),None);assert!(!r.may_refine());assert!(!r.matrix_surjective());
        let evidence=r.root_evidence().unwrap();
        let ops=[(7,a.as_slice()),(7,b.as_slice())];
        let mut v=CoverVerifier::new(3,1,&g.start,&ops).unwrap();
        assert!(v.advance_span_with(&||true).unwrap().fixed_span());
        assert!(v.compatible_root_evidence(evidence));
        let RootRebaseOutcome::Ready(c)=v.root_rebase_with(&g.start,true,Some(evidence),&||true)
            else{panic!("shared root refused")};
        assert!(c.informative());
        let mut mismatch=CoverVerifier::new(3,1,&g.start,&[(5,a.as_slice()),(5,b.as_slice())]).unwrap();
        assert!(!mismatch.compatible_root_evidence(evidence));
        assert!(matches!(mismatch.root_rebase_with(&g.start,false,Some(evidence),&||true),RootRebaseOutcome::Ready(_)));
        r.release_root_evidence();assert!(r.root_evidence().is_none());
        for g in [matrix_graph(7,1,vec![vec![2]],vec![1]),matrix_graph(7,2,vec![vec![2,0,0,0]],vec![1,0])]{
            let mut r=ReturnVerifier::new(&g,usize::MAX).unwrap();
            r.refine_shared(1,usize::MAX,true,||true);
            assert!(r.matrix_surjective());assert!(r.root_evidence().is_none());
            assert_eq!(r.bound(),None); // Surjectivity precedes short-word discovery.
        }
    }
    #[test]
    fn return_radius_matrix_random_actual_edges(){
        let mut seed=13u64;
        let mut rng=||{seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);seed>>32};
        let mut certified=0;
        for q in [2,3,4,5,6,7,8]{
            for _ in 0..15{
                // Products of elementary shears are invertible over every tested ring.
                let matrices=(0..3).map(|_|{
                    let a=(rng()%q as u64) as i64;
                    let b=(rng()%q as u64) as i64;
                    vec![1+a*b,a,b,1]
                }).collect();
                let g=matrix_graph(q,2,matrices,vec![0,1]);
                let mut r=ReturnVerifier::new(&g,usize::MAX).unwrap();
                r.refine(12,usize::MAX,||true);
                if let Some(radius)=r.bound(){assert_edges(&g,radius);certified+=1;}
            }
        }
        println!("matrix random certified: {certified}/105");
        assert_eq!(certified,105);
    }
    #[test]
    fn return_radius_bound_holds_for_random_directed_orbits(){
        let mut seed=11u64;
        let mut rng=||{seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);seed>>32};
        for n in 2..=7{
            for _ in 0..25{
                let mut moves=Vec::new();
                for _ in 0..3{
                    let mut g:Vec<u32>=(0..n).collect();
                    for j in (1..n as usize).rev(){g.swap(j,(rng() as usize)%(j+1));}
                    moves.push(g);
                }
                let mut r=ReturnRadius::new(&moves,usize::MAX).unwrap();
                r.refine(3,usize::MAX,||true);
                let bound=r.bound().unwrap();
                let root:Vec<u32>=(0..n).collect();
                let mut d=std::collections::HashMap::from([(root.clone(),0u64)]);
                let mut q=VecDeque::from([root]);
                while let Some(x)=q.pop_front(){
                    let depth=d[&x];
                    for g in &moves{
                        let y:Vec<_>=g.iter().map(|&i|x[i as usize]).collect();
                        if !d.contains_key(&y){d.insert(y.clone(),depth+1);q.push_back(y);}
                    }
                }
                for (x,&depth) in &d{
                    for g in &moves{
                        let y:Vec<_>=g.iter().map(|&i|x[i as usize]).collect();
                        assert!(depth<=d[&y]+bound);
                    }
                }
            }
        }
    }
}
