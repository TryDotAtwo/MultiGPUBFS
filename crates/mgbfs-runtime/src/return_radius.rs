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

// Positive return words on the already-certified packed affine hull.
// No submitted physical generator clone or signed-word arithmetic: the
// proof operators are homogeneous coordinate matrices over the exact ring.
mod sparse;
enum PackedPreparation{Ready(MatrixReturnRadius),Translation(ReturnRadius,u32),Sparse(Vec<Option<u64>>),Declined,Deferred}

fn packed_translation_only(codec:&crate::permutation_bitmap::PackedAffine)->bool{
    let Some(c)=codec.coordinates.as_ref() else{return false;};
    let r=c.basis.len();
    c.move_linear.iter().all(|m|m.len()==r&&m.iter().enumerate().all(|(i,row)|
        row.len()==r&&row.iter().enumerate().all(|(j,&v)|v==u32::from(i==j))))
}

fn packed_translation_prepare(deltas:&[Vec<u32>],q:u32,r:usize,proceed:&impl Fn()->bool)->PackedPreparation{
    use PackedPreparation::*;
    let mut idx=Vec::new();if idx.try_reserve_exact(deltas.len()).is_err(){return Deferred;}
    idx.extend(0..deltas.len());idx.sort_unstable_by(|&i,&j|deltas[i].cmp(&deltas[j]));
    idx.dedup_by(|i,j|deltas[*i]==deltas[*j]);
    let mut generators=Vec::new();let mut inverses=Vec::new();let mut bounds=Vec::new();
    if generators.try_reserve_exact(idx.len()).is_err()||inverses.try_reserve_exact(idx.len()).is_err()
        ||bounds.try_reserve_exact(idx.len()).is_err(){return Deferred;}
    for &i in &idx{
        if !proceed(){return Deferred;}
        let mut g=Vec::new();let mut inv=Vec::new();
        if g.try_reserve_exact(r).is_err()||inv.try_reserve_exact(r).is_err(){return Deferred;}
        g.extend_from_slice(&deltas[i]);
        inv.extend(g.iter().map(|&v|if v==0{0}else{q-v}));
        let order=u64::from(q)/g.iter().fold(u64::from(q),|d,&v|gcd(d,u64::from(v)));
        let bound=if idx.binary_search_by(|&j|deltas[j].cmp(&inv)).is_ok(){(order-1).min(1)}else{order-1};
        bounds.push(Some(bound));generators.push(g);inverses.push(inv);
    }
    Translation(ReturnRadius{generators,inverses,bounds,search:None,compositions:0},q)
}

fn packed_preparation_bytes(codec:&crate::permutation_bitmap::PackedAffine)->Option<usize>{
    let Some(c)=codec.coordinates.as_ref() else{return sparse::bytes(codec);};
    let r=c.basis.len();
    let g=c.move_linear.len();
    if packed_translation_only(codec){
        return g.checked_mul(r.checked_mul(2*size_of::<u32>())?.checked_add(
            2*size_of::<Vec<u32>>()+size_of::<Option<u64>>()+size_of::<usize>())?);
    }
    let n=r.checked_add(1)?;
    let array=n.checked_mul(n)?.checked_mul(size_of::<u64>())?;
    // Two persistent operator/inverse arrays, first-observation indexes,
    // temporary exact lookup references and vector metadata. The augmented
    // modular solve, one inverse and one inverse translation are transient.
    g.checked_mul(array.checked_mul(2)?.checked_add(2*size_of::<Vec<u64>>()
        +size_of::<Option<u64>>()+size_of::<usize>()+2*size_of::<&[u64]>())?)?
        .checked_add(array.checked_mul(6)?)
}

fn packed_return_prepare(codec:&crate::permutation_bitmap::PackedAffine,budget:usize,
    proceed:&impl Fn()->bool)->PackedPreparation {
    use PackedPreparation::*;
    let Some(required)=packed_preparation_bytes(codec) else{return Declined;};
    if required>budget||!proceed(){return Deferred;}
    let Some(c)=codec.coordinates.as_ref() else{return match sparse::prepare(codec,budget,proceed){Some(bounds)=>Sparse(bounds),None=>Deferred};};let r=c.basis.len();let n=r+1;let q=u64::from(c.prime);
    let maps=&c.move_linear;let deltas=&c.move_deltas;
    if q<2||maps.is_empty()||maps.len()!=deltas.len()
        ||maps.iter().any(|m|m.len()!=r||m.iter().any(|row|row.len()!=r||row.iter().any(|&v|u64::from(v)>=q)))
        ||deltas.iter().any(|b|b.len()!=r||b.iter().any(|&v|u64::from(v)>=q)){return Declined;}
    if packed_translation_only(codec){return packed_translation_prepare(deltas,c.prime,r,proceed);}
    let mut idx=Vec::new();if idx.try_reserve_exact(maps.len()).is_err(){return Deferred;}
    idx.extend(0..maps.len());
    idx.sort_unstable_by(|&i,&j|maps[i].cmp(&maps[j]).then_with(||deltas[i].cmp(&deltas[j])));
    idx.dedup_by(|i,j|maps[*i]==maps[*j]&&deltas[*i]==deltas[*j]);
    let mut generators=Vec::new();let mut inverses=Vec::new();let mut bounds=Vec::new();
    if generators.try_reserve_exact(idx.len()).is_err()||inverses.try_reserve_exact(idx.len()).is_err()
        ||bounds.try_reserve_exact(idx.len()).is_err(){return Deferred;}
    let mut last=None;let mut inverse:Option<Vec<Vec<u32>>>=None;
    for &i in &idx{
        if !proceed(){return Deferred;}
        if last.map_or(true,|j:usize|maps[j]!=maps[i]){
            let identity=maps[i].iter().enumerate().all(|(k,row)|row.iter().enumerate().all(|(l,&v)|v==u32::from(k==l)));
            inverse=if identity{None}else{
                match crate::permutation_bitmap::PackedAffine::inverse_linear(&maps[i],c.prime,proceed){
                    Ok(Some(a))=>Some(a),Ok(None)=>return Declined,Err(())=>return Deferred,
                }
            };
            last=Some(i);
        }
        let linear=inverse.as_ref().unwrap_or(&maps[i]);
        let mut g=Vec::new();let mut inv=Vec::new();
        if g.try_reserve_exact(n*n).is_err()||inv.try_reserve_exact(n*n).is_err(){return Deferred;}
        for k in 0..r{
            g.extend(maps[i][k].iter().map(|&v|u64::from(v)));g.push(u64::from(deltas[i][k]));
            inv.extend(linear[k].iter().map(|&v|u64::from(v)));
            let d=if inverse.is_none(){u64::from(deltas[i][k])}else{
                linear[k].iter().zip(&deltas[i]).fold(0u64,|s,(&a,&b)|(s+u64::from(a)*u64::from(b))%q)
            };
            inv.push((q-d)%q);
        }
        g.extend(std::iter::repeat(0).take(r));g.push(1);
        inv.extend(std::iter::repeat(0).take(r));inv.push(1);
        // The exact additive order over Z/q of a translation b is
        // q/gcd(q,b_1,...,b_r); no factorization or operator search.
        let bound=if inverse.is_none(){
            Some(q/deltas[i].iter().fold(q,|d,&v|gcd(d,u64::from(v)))-1)
        }else{None};
        generators.push(g);inverses.push(inv);bounds.push(bound);
    }
    let mut available=HashSet::new();if available.try_reserve(generators.len()).is_err(){return Deferred;}
    available.extend(generators.iter().map(Vec::as_slice));
    for (inv,bound) in inverses.iter().zip(&mut bounds){
        if available.contains(inv.as_slice()){
            *bound=Some(bound.unwrap_or(u64::MAX).min(1));
        }
    }
    drop(available);
    Ready(MatrixReturnRadius{n,q,generators,inverses,bounds,search:None,compositions:0})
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
    PackedPending,
    Packed(MatrixReturnRadius),
    PackedTranslation(ReturnRadius,u32),
    PackedSparse(Vec<Option<u64>>),
    PackedDeclined,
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
    pub(crate) fn prepare_packed(&mut self,codec:&crate::permutation_bitmap::PackedAffine,
        budget:usize,proceed:&impl Fn()->bool)->usize{
        if !matches!(self,Self::PackedPending){return 0;}
        let Some(required)=packed_preparation_bytes(codec) else{*self=Self::PackedDeclined;return 0;};
        match packed_return_prepare(codec,budget,proceed){
            PackedPreparation::Ready(proof)=>{*self=Self::Packed(proof);required}
            PackedPreparation::Translation(proof,q)=>{*self=Self::PackedTranslation(proof,q);required}
            PackedPreparation::Sparse(bounds)=>{*self=Self::PackedSparse(bounds);required}
            PackedPreparation::Declined=>{*self=Self::PackedDeclined;0}
            PackedPreparation::Deferred=>0,
        }
    }
    pub(crate) fn is_packed_pending(&self)->bool{matches!(self,Self::PackedPending)}
    pub(crate) fn model(&self)->&'static str{
        match self{Self::Permutation(_)=>"positive-return-word-v1",Self::MatrixModule(_)=>"positive-return-matrix-module-v1",Self::PackedPending|Self::Packed(_)|Self::PackedDeclined=>"positive-return-packed-affine-ring-v1",Self::PackedTranslation(..)=>"positive-return-packed-translation-ring-v1",Self::PackedSparse(_)=>"positive-return-packed-sparse-ring-v1",_=>"positive-return-matrix-ring-v1"}
    }
    pub(crate) fn bound(&self)->Option<u64>{
        match self{Self::Permutation(r)|Self::PackedTranslation(r,_)=>r.bound(),Self::Matrix(r)|Self::Packed(r)=>r.bound(),Self::MatrixModule(r)=>radius(&r.bounds),Self::PackedSparse(bounds)=>radius(bounds),_=>None}
    }
    pub(crate) fn certificate_bounds(&self)->&[Option<u64>]{
        match self{Self::Permutation(r)|Self::PackedTranslation(r,_)=>r.certificate_bounds(),Self::Matrix(r)|Self::Packed(r)=>&r.bounds,Self::MatrixModule(r)=>&r.bounds,Self::PackedSparse(bounds)=>bounds,_=>&[]}
    }
    pub(crate) fn compositions(&self)->u64{
        match self{Self::Permutation(r)|Self::PackedTranslation(r,_)=>r.compositions(),Self::Matrix(r)|Self::Packed(r)=>r.compositions,Self::MatrixModule(r)=>r.compositions,_=>0}
    }
    pub(crate) fn root_evidence(&self)->Option<&RootModuleEvidence>{
        if let Self::MatrixDeclinedWithRoot(e)=self{Some(e)}else{None}
    }
    pub(crate) fn release_root_evidence(&mut self){
        if matches!(self,Self::MatrixDeclinedWithRoot(_)){*self=Self::MatrixDeclined;}
    }
    pub(crate) fn matrix_surjective(&self)->bool{
        matches!(self,Self::Matrix(_)|Self::MatrixModule(_)|Self::Packed(_)|Self::PackedTranslation(..)) || matches!(self,Self::PackedSparse(b) if radius(b).is_some())
    }
    pub(crate) fn may_refine(&self)->bool{
        !matches!(self,Self::MatrixDeclined|Self::MatrixDeclinedWithRoot(_)|Self::PackedDeclined|Self::PackedSparse(_))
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
            Self::Matrix(r)|Self::Packed(r)=>r.refine(target,remaining,proceed),
            Self::PackedTranslation(r,q)=>{
                let modulus=u64::from(*q);
                refine_products(&r.generators,&r.inverses,&mut r.bounds,&mut r.search,&mut r.compositions,
                    target,remaining,proceed,|n|vec![0;n],
                    |g,current,child|child.extend(g.iter().zip(current).map(|(&a,&b)|
                        ((u64::from(a)+u64::from(b))%modulus) as u32)));
            },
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
    fn packed_shift_graph(modulus:u32,shifts:&[i64])->GraphDefinitionV2{
        matrix_graph(modulus,3,shifts.iter().map(|&x|vec![1,0,x,0,0,0,0,0,1]).collect(),vec![0,0,1])
    }
    #[test]
    fn packed_translation_return_words_resume_and_make_old_layers_discardable(){
        let graph=packed_shift_graph(97,&[1,-2]);
        let codec=crate::permutation_bitmap::PackedAffine::compile(&graph,"matrix").unwrap();
        assert!(!graph.inverse_closed().unwrap());
        let required=packed_preparation_bytes(&codec).unwrap();
        let mut proof=ReturnVerifier::PackedPending;
        assert_eq!(proof.prepare_packed(&codec,required-1,&||true),0);
        assert!(proof.is_packed_pending());
        assert_eq!(proof.prepare_packed(&codec,usize::MAX,&||false),0);
        assert!(proof.is_packed_pending());
        assert_eq!(proof.prepare_packed(&codec,required,&||true),required);
        assert!(matches!(proof,ReturnVerifier::PackedTranslation(..)));
        assert_eq!(proof.bound(),Some(96));
        proof.refine(2,0,||true);assert_eq!(proof.bound(),Some(96));
        proof.refine(2,usize::MAX,||true);assert_eq!(proof.bound(),Some(2));
        assert_edges(&graph,2);
        let exact=graph.exact_layers(97).unwrap();
        // Compare every complete layer while retaining only possible
        // predecessor ages, using the actual lossless packed key.
        let mut history:std::collections::BTreeMap<Vec<u8>,u64>=std::collections::BTreeMap::new();
        let mut frontier=vec![graph.start.clone()];
        history.insert(codec.seed(),0);let mut retired=0;
        for (d,want) in exact.into_iter().enumerate(){
            let d=d as u64;
            assert_eq!(frontier.iter().cloned().collect::<std::collections::BTreeSet<_>>(),
                want.into_iter().collect::<std::collections::BTreeSet<_>>());
            let before=history.len();history.retain(|_,age|*age>=d.saturating_sub(2));
            retired+=before-history.len();
            let mut next=Vec::new();
            for state in &frontier{for j in 0..graph.generator_count(){
                let y=graph.successor(state,j).unwrap();let key=codec.pack(&codec.coordinates.as_ref().unwrap().encode_digits(&y).unwrap()).unwrap();
                if let std::collections::btree_map::Entry::Vacant(entry)=history.entry(key){
                    entry.insert(d+1);next.push(y);
                }
            }}
            frontier=next;
        }
        assert!(frontier.is_empty()&&retired>0);
    }
    #[test]
    fn packed_general_affine_inverse_words_and_singular_refusal(){
        let graph=matrix_graph(7,2,vec![vec![2,0,0,0]],vec![1,0]);
        let codec=crate::permutation_bitmap::PackedAffine::compile(&graph,"matrix").unwrap();
        let mut proof=ReturnVerifier::PackedPending;
        assert!(proof.prepare_packed(&codec,usize::MAX,&||true)>0);
        assert!(matches!(proof,ReturnVerifier::Packed(_)));
        assert_eq!(proof.bound(),None);
        proof.refine(2,usize::MAX,||true);assert_eq!(proof.bound(),Some(2));
        assert_edges(&graph,2);
        // The finite composite residue box uses the same exact operator
        // product; no field-only inverse assumption.
        let composite=matrix_graph(6,2,vec![vec![2,3,3,2]],vec![1,0]);
        let codec=crate::permutation_bitmap::PackedAffine::compile(&composite,"matrix-residue").unwrap();
        let mut proof=ReturnVerifier::PackedPending;
        assert!(proof.prepare_packed(&codec,usize::MAX,&||true)>0);
        assert_eq!(proof.bound(),Some(1));assert_edges(&composite,1);
        let singular=matrix_graph(7,1,vec![vec![0]],vec![1]);
        let codec=crate::permutation_bitmap::PackedAffine::compile(&singular,"matrix").unwrap();
        let mut proof=ReturnVerifier::PackedPending;
        assert_eq!(proof.prepare_packed(&codec,usize::MAX,&||true),0);
        assert!(!proof.may_refine());assert_eq!(proof.bound(),None);
    }
    #[test]
    fn sparse_packed_return_proves_operators_and_actual_layers(){
        // q=4, a nilpotent affine chain of length three: the general
        // binomial order certificate is 8, not the characteristic 4.
        let chain=matrix_graph(4,3,vec![vec![1,1,0,0,1,1,0,0,1]],vec![0,0,1]);
        // q=6 transvections, inverse labels, reflection, and translation;
        // multiple interacting changed coordinates, not just translations.
        let mixed=matrix_graph(6,3,vec![vec![1,1,1,0,1,0,0,0,1],vec![1,-1,-1,0,1,0,0,0,1],
            vec![0,1,0,1,0,0,0,0,1],vec![1,0,0,0,1,1,0,0,1],vec![1,0,0,0,1,-1,0,0,1]],vec![0,0,1]);
        let singular=matrix_graph(7,2,vec![vec![0,0,0,1]],vec![1,1]);
        for (graph,want) in [(chain,Some(7)),(mixed,Some(1)),(singular,None)]{
            for sparse_rows in [false,true]{
                let Ok(codec)=crate::permutation_bitmap::PackedAffine::compile_layout_for_test(&graph,"matrix-rooted-sparse",false,sparse_rows) else{assert!(sparse_rows);continue};
                assert!(codec.coordinates.is_none());
                let required=packed_preparation_bytes(&codec).unwrap();
                let mut proof=ReturnVerifier::PackedPending;
                assert_eq!(proof.prepare_packed(&codec,required-1,&||true),0);
                assert!(proof.is_packed_pending());
                assert_eq!(proof.prepare_packed(&codec,required,&||false),0);
                assert!(proof.is_packed_pending());
                assert_eq!(proof.prepare_packed(&codec,required,&||true),required);
                assert_eq!(proof.bound(),want);
                assert_eq!(proof.matrix_surjective(),want.is_some());
                if let Some(r)=want{assert_edges(&graph,r);}
            }
        }
        // Large sparse label set, for which unknown host
        // headroom admits no dense legacy affine receipt.
        let n=81;let mut matrices=Vec::new();
        for i in 0..n-1{
            let mut a=vec![0i64;n*n];for j in 0..n{a[j*n+j]=1;}
            a[i*n+n-1]=1;matrices.push(a);
        }
        let mut root=vec![0;n];root[n-1]=1;
        let graph=matrix_graph(2,n as u32,matrices,root);
        let codec=crate::permutation_bitmap::PackedAffine::compile_layout_for_test(&graph,"matrix-rooted-sparse",false,true).unwrap();
        let required=packed_preparation_bytes(&codec).unwrap();let mut proof=ReturnVerifier::PackedPending;
        assert_eq!(proof.prepare_packed(&codec,required,&||true),required);
        assert_eq!(proof.bound(),Some(1));assert!(required<8192);
    }
    #[test]
    fn ideal_return_certificate_ignores_annihilated_raw_coefficients(){
        use crate::permutation_bitmap::PackedAffine;
        let q=60;let n=7;
        let identity=||(0..n*n).map(|k|i64::from(k/n==k%n)).collect::<Vec<_>>();
        let mut matrices=Vec::new();
        let mut a=identity();a[0]=3;a[n-1]=30;matrices.push(a);
        let mut a=identity();a[2*n-1]=20;matrices.push(a);
        let mut a=identity();a[1]=3;a[2*n-1]=40;matrices.push(a);
        let mut a=identity();a[0]=3;a[1]=3;matrices.push(a);
        for i in 2..n-1{let mut a=identity();a[i*n+n-1]=30;matrices.push(a);}
        let mut root=vec![0;n];root[n-1]=1;
        let graph=matrix_graph(q,n as u32,matrices.clone(),root.clone());
        for sparse_rows in [false,true]{
            let codec=PackedAffine::compile_layout_with_headroom_for_test(&graph,"matrix-rooted-ideal",false,sparse_rows,u64::MAX).unwrap();
            let old=PackedAffine::compile_layout_with_headroom_for_test(&graph,"matrix-rooted-sparse",false,sparse_rows,u64::MAX).unwrap();
            assert!(codec.key_bytes<old.key_bytes);
            let mut proof=ReturnVerifier::PackedPending;
            let required=packed_preparation_bytes(&codec).unwrap();
            assert_eq!(proof.prepare_packed(&codec,required,&||true),required);
            assert_eq!(proof.bound(),Some(1));
            assert!(proof.matrix_surjective());
            let mut want=vec![Some(1);matrices.len()];want[3]=Some(0);
            assert!(matches!(proof,ReturnVerifier::PackedSparse(ref b) if b==&want));
            let layers=graph.exact_layers(100).unwrap();
            assert_eq!(layers.iter().map(Vec::len).sum::<usize>(),6*16);
            assert_edges(&graph,1);
            let mut history=std::collections::HashMap::from([(graph.start.clone(),0usize)]);
            let mut frontier=vec![graph.start.clone()];let mut retired=0;
            for(d,layer)in layers.iter().enumerate(){
                assert_eq!(frontier.iter().collect::<HashSet<_>>(),layer.iter().collect::<HashSet<_>>());
                let before=history.len();history.retain(|_,birth|*birth>=d.saturating_sub(1));retired+=before-history.len();
                let mut next=Vec::new();
                for x in frontier{for g in 0..matrices.len(){let y=graph.successor(&x,g).unwrap();
                    if let std::collections::hash_map::Entry::Vacant(e)=history.entry(y.clone()){e.insert(d+1);next.push(y);}
                }}
                frontier=next;
            }
            assert!(frontier.is_empty()&&retired>0);
            // Every claimed short return is a real labeled word at every
            // physical state, not merely a root-distance inequality.
            for x in layers.iter().flatten(){
                for (g,&bound) in want.iter().enumerate(){
                    let y=graph.successor(x,g).unwrap();
                    if bound==Some(0){assert_eq!(&y,x);}
                    else{assert!((0..matrices.len()).any(|h|graph.successor(&y,h).unwrap()==*x));}
                }
            }
            // Add a map that is genuinely singular on the admitted ideal.
            let mut a=identity();a[0]=0;
            let mut singular_maps=matrices.clone();singular_maps.push(a);
            let singular=matrix_graph(q,n as u32,singular_maps,root.clone());
            let codec=PackedAffine::compile_layout_with_headroom_for_test(&singular,"matrix-rooted-ideal",false,sparse_rows,u64::MAX).unwrap();
            let mut proof=ReturnVerifier::PackedPending;
            assert!(proof.prepare_packed(&codec,usize::MAX,&||true)>0);
            assert_eq!(proof.bound(),None);
            assert!(!proof.matrix_surjective());
        }
    }

    #[test]
    fn ideal_return_randomized_certificates_and_exact_retirement(){
        use crate::permutation_bitmap::PackedAffine;
        let mut seed=127u64;
        let mut rand=|q:u32|{seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);((seed>>32)%u64::from(q)) as i64};
        let mut completed=0;let mut unresolved=0;let mut retired=0;
        for q in [18u32,24,30,60]{
            for case in 0..24{
                let n=3;let ds=[q/2,q/3];
                let mut matrices=Vec::new();
                // All affine maps preserve the product (orders 2,3);
                // arbitrary raw representatives need not preserve bijectivity
                // on the ambient ring. The first two labels force both ideals.
                matrices.push(vec![1,0,i64::from(ds[0]),0,1,0,0,0,1]);
                matrices.push(vec![1,0,0,0,1,i64::from(ds[1]),0,0,1]);
                for _ in 0..3{
                    let mut a=vec![0;9];a[8]=1;
                    for i in 0..2{
                        for j in 0..2{
                            let admissible=(0..q).filter(|&v|(u64::from(v)*u64::from(ds[j]))%u64::from(ds[i])==0).collect::<Vec<_>>();
                            let mut v=admissible[rand(admissible.len() as u32) as usize];
                            if i==j&&case%2==0{v=(1+(q/ds[j])*(rand(ds[j]) as u32))%q;}
                            a[i*n+j]=i64::from(v);
                        }
                        a[i*n+2]=i64::from(ds[i])*rand(q/ds[i]);
                    }
                    matrices.push(a);
                }
                let graph=matrix_graph(q,3,matrices,vec![0,0,1]);
                let codec=PackedAffine::compile_layout_with_headroom_for_test(&graph,"matrix-rooted-ideal",false,false,u64::MAX).unwrap();
                let mut proof=ReturnVerifier::PackedPending;
                assert!(proof.prepare_packed(&codec,usize::MAX,&||true)>0);
                let Some(radius)=proof.bound()else{unresolved+=1;continue;};
                completed+=1;assert_edges(&graph,radius);
                let exact=graph.exact_layers(100).unwrap();
                let mut frontier=vec![graph.start.clone()];
                let mut history=std::collections::HashMap::from([(graph.start.clone(),0u64)]);
                for(depth,layer)in exact.into_iter().enumerate(){
                    let d=depth as u64;
                    assert_eq!(frontier.iter().cloned().collect::<HashSet<_>>(),layer.into_iter().collect::<HashSet<_>>());
                    let before=history.len();history.retain(|_,birth|*birth>=d.saturating_sub(radius));retired+=before-history.len();
                    let mut next=Vec::new();
                    for x in &frontier{for i in 0..graph.generator_count(){let y=graph.successor(x,i).unwrap();
                        if let std::collections::hash_map::Entry::Vacant(e)=history.entry(y.clone()){e.insert(d+1);next.push(y);}
                    }}
                    frontier=next;
                }
                assert!(frontier.is_empty());
            }
        }
        eprintln!("restricted return controls: completed={completed}, unresolved={unresolved}, retired={retired}");
        assert!(completed>0&&unresolved>0);
    }
    #[test]
    fn sparse_return_arbitrary_small_ring_controls(){
        let mut seed=41u64;
        let mut rand=|q:u32|{seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);((seed>>32)%u64::from(q)) as i64};
        let mut completed=0;let mut declined=0;let mut retired=0;
        for q in 2..=7{
            for case in 0..32{
                let n=3;let size=n*n;
                let mut matrices=Vec::new();
                if case%2==0{
                    // Vary arbitrary strictly upper triangular deltas, not
                    // just independent or single-coordinate updates.
                    for _ in 0..3{
                        matrices.push((0..size).map(|i|if i/n<i%n{rand(q)}else{i64::from(i/n==i%n)}).collect());
                    }
                }else{for _ in 0..3{matrices.push((0..size).map(|_|rand(q)).collect());}}
                let root=(0..n).map(|_|rand(q)).collect();
                let g=matrix_graph(q,n as u32,matrices,root);
                let codec=crate::permutation_bitmap::PackedAffine::compile_layout_for_test(&g,"matrix-rooted-sparse",case%3==0,false).unwrap();
                let mut proof=ReturnVerifier::PackedPending;
                let required=packed_preparation_bytes(&codec).unwrap();
                assert_eq!(proof.prepare_packed(&codec,required,&||true),required);
                let Some(radius)=proof.bound() else{declined+=1;continue;};
                completed+=1;assert_edges(&g,radius);
                let exact=g.exact_layers(10000).unwrap();
                let mut frontier=vec![g.start.clone()];let mut history=std::collections::HashMap::from([(g.start.clone(),0u64)]);
                for (depth,layer) in exact.into_iter().enumerate(){
                    let d=depth as u64;
                    assert_eq!(frontier.iter().cloned().collect::<HashSet<_>>(),layer.into_iter().collect::<HashSet<_>>());
                    let before=history.len();history.retain(|_,birth|*birth>=d.saturating_sub(radius));retired+=before-history.len();
                    let mut next=Vec::new();
                    for x in &frontier{for i in 0..g.generator_count(){let y=g.successor(x,i).unwrap();
                        if let std::collections::hash_map::Entry::Vacant(e)=history.entry(y.clone()){e.insert(d+1);next.push(y);}
                    }}
                    frontier=next;
                }
                assert!(frontier.is_empty());
            }
        }
        eprintln!("sparse exact age control: completed={completed}, unresolved={declined}, removed={retired}");
        assert!(completed>0&&declined>0&&retired>0);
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
