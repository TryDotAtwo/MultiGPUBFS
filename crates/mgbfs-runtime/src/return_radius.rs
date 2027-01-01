//! Certified positive return words for arbitrary finite permutation actions.
//! The radius is an upper bound, never an estimate of the actual diameter.

use std::collections::{HashSet, VecDeque};
use std::mem::size_of;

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

struct Search {
    seen:HashSet<Vec<u32>>,
    frontier:VecDeque<(Vec<u32>,u64)>,
    next_label:usize,
}
pub(crate) struct ReturnRadius {
    generators:Vec<Vec<u32>>,
    inverses:Vec<Vec<u32>>,
    bounds:Vec<Option<u64>>,
    search:Option<Search>,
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
        if self.bound().is_some_and(|r|r<=target) || target==0{return;}
        let n=self.generators[0].len();
        // Two owned state vectors, hash bucket/queue growth and metadata.
        let Some(entry)=n.checked_mul(8).and_then(|x|x.checked_add(size_of::<Vec<u32>>()+size_of::<(Vec<u32>,u64)>()+size_of::<u8>())) else{return};
        let mut remaining=budget;
        if self.search.is_none(){
            if entry>remaining{return;}
            let root:Vec<_>=(0..n as u32).collect();
            let mut seen=HashSet::new();let mut frontier=VecDeque::new();
            if seen.try_reserve(1).is_err()||frontier.try_reserve(1).is_err(){return;}
            seen.insert(root.clone());frontier.push_back((root,0));
            self.search=Some(Search{seen,frontier,next_label:0});
            remaining-=entry;
        }
        while proceed() && !self.bound().is_some_and(|r|r<=target){
            let q=self.search.as_mut().unwrap();
            let Some((current,depth))=q.frontier.front() else{break};
            let Some(next_depth)=depth.checked_add(1) else{break};
            if next_depth>target{break;}
            // A composition can discover a bound without retaining the
            // operator. Reserve before doing work so interruption is exact.
            if remaining<entry{break;}
            let generator=&self.generators[q.next_label];
            let mut child=Vec::new();
            if child.try_reserve_exact(n).is_err(){break;}
            child.extend(generator.iter().map(|&x|current[x as usize]));
            self.compositions=self.compositions.saturating_add(1);
            for (inv,bound) in self.inverses.iter().zip(&mut self.bounds){
                if *inv==child && bound.map_or(true,|b| next_depth<b){
                    *bound=Some(next_depth);
                }
            }
            if !q.seen.contains(&child){
                if q.seen.try_reserve(1).is_err()||q.frontier.try_reserve(1).is_err(){break;}
                q.seen.insert(child.clone());q.frontier.push_back((child,next_depth));
                remaining-=entry;
            }
            q.next_label+=1;
            if q.next_label==self.generators.len(){
                q.frontier.pop_front();q.next_label=0;
            }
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
