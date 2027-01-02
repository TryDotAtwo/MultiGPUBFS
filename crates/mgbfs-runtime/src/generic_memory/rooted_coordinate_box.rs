//! Bounded, exact invariant product of per-coordinate value sets.
//! Unlike a field hull, this works on the actual signed wrapping action and
//! arbitrary final moduli. It does not assert that the whole product is reached.
use mgbfs_core::graph_definition::{GraphAction, GraphDefinitionV2};
use std::collections::VecDeque;

#[derive(Debug,Clone,PartialEq,Eq)]
pub(super) struct Bound {
    pub upper:u64,
    pub work:usize,
    pub work_budget:usize,
    pub value_budget:usize,
    pub values:usize,
    pub cardinalities:Vec<usize>,
}
struct Budget{left:usize,values_left:usize}
impl Budget{
    fn pay(&mut self,n:usize)->Option<()> {self.left=self.left.checked_sub(n)?;Some(())}
    fn add_value(&mut self)->Option<()> {self.values_left=self.values_left.checked_sub(1)?;Some(())}
}
fn push<T>(v:&mut Vec<T>,x:T)->Option<()>{v.try_reserve(1).ok()?;v.push(x);Some(())}
fn zeroed<T:Clone>(n:usize,x:T)->Option<Vec<T>>{
    let mut v=Vec::new();v.try_reserve_exact(n).ok()?;v.resize(n,x);Some(v)
}
fn unique(v:&mut Vec<i64>,x:i64,b:&mut Budget)->Option<bool>{
    // Append-only order lets single-source operators consume each new
    // source value exactly once. Count every membership comparison.
    for &y in v.iter(){b.pay(1)?;if x==y{return Some(false);}}
    b.pay(1)?;b.add_value()?;push(v,x)?;Some(true)
}
fn reduce(value:i64,modulo:u32)->i64{
    if modulo==0{value}else{value.rem_euclid(i64::from(modulo))}
}
struct Row<'a>{
    target:usize,coefficients:&'a[i64],modulo:u32,
    sources:Vec<usize>,
}
impl Row<'_>{
    fn image(&self,sets:&[Vec<i64>],processed:&mut [usize],b:&mut Budget)->Option<Vec<i64>>{
        let k=self.sources.len();
        if k==0 {
            if processed[0]!=0{return Some(Vec::new());}
            processed[0]=1;b.pay(1)?;b.add_value()?;
            let mut v=Vec::new();push(&mut v,0)?;return Some(v);
        }
        if k==1 {
            let source=self.sources[0];let c=self.coefficients[source];
            let vals=&sets[source];
            let mut result=Vec::new();
            for &x in &vals[processed[0]..]{
                b.pay(2)?;
                unique(&mut result,reduce(c.wrapping_mul(x),self.modulo),b)?;
            }
            processed[0]=vals.len();
            return Some(result);
        }
        // The difference of two nested Cartesian products is the disjoint
        // union indexed by the first source whose value was newly appended.
        // Exactly these tuples have not yet been propagated by this row.
        let mut current=zeroed(k,0usize)?;
        for (i,&source) in self.sources.iter().enumerate(){current[i]=sets[source].len();}
        let mut index=zeroed(k,0usize)?;
        let mut result=Vec::new();
        let mut earlier_nonempty=true;
        for pivot in 0..k{
            if earlier_nonempty && processed[pivot]<current[pivot]{
                index.fill(0);index[pivot]=processed[pivot];
                loop{
                    let mut sum=0i64;
                    for (j,&source) in self.sources.iter().enumerate(){
                        b.pay(2)?;
                        sum=sum.wrapping_add(self.coefficients[source].wrapping_mul(sets[source][index[j]]));
                    }
                    b.pay(1)?;
                    unique(&mut result,reduce(sum,self.modulo),b)?;
                    let mut j=k;
                    let mut advanced=false;
                    while j>0{
                        j-=1;b.pay(1)?;
                        let end=if j<pivot{processed[j]}else{current[j]};
                        index[j]+=1;
                        if index[j]<end{advanced=true;break;}
                        index[j]=if j==pivot{processed[j]}else{0};
                    }
                    if !advanced{break;}
                }
            }
            earlier_nonempty&=processed[pivot]!=0;
        }
        processed.copy_from_slice(&current);
        Some(result)
    }
}

/// Work cap: the multiply/add and output-reduction count of one complete
/// dense labelled expansion of the actual root. This is an operation-count
/// budget, not a runtime estimate; the initial incidence scan is linear in
/// the existing matrices. No input-dependent family identity or tuned
/// cardinality cutoff. On exhausted work, allocator failure or overflow,
/// return no certificate, never a partial bound.
pub(super) fn compute(graph:&GraphDefinitionV2,prior:Option<u64>)->Option<Bound>{
    let GraphAction::Matrix{rows,cols,generators}=&graph.action else{return None;};
    let n=*rows as usize;let columns=*cols as usize;
    if n==0||columns==0||generators.is_empty()||graph.start.len()!=n.checked_mul(columns)?{return None;}
    if prior==Some(1){return None;}
    let matrix_entries=generators.iter().try_fold(0usize,|v,g|v.checked_add(g.matrix.len()))?;
    let row_count=n.checked_mul(generators.len())?;
    let budget=matrix_entries.checked_mul(columns)?.checked_mul(2)?.checked_add(row_count.checked_mul(columns)?)?;
    // Account every appended value, including temporary images (not only
    // live domains). This cap comes from the actual existing input scalar
    // storage; it is conservative but cannot backdoor a large state search.
    let value_budget=matrix_entries.checked_add(graph.start.len())?;
    let mandatory=row_count.checked_mul(std::mem::size_of::<Row>()+std::mem::size_of::<Vec<usize>>()+std::mem::size_of::<usize>()+std::mem::size_of::<bool>())?
        .checked_add(n.checked_mul(std::mem::size_of::<Vec<usize>>()+std::mem::size_of::<Vec<i64>>())?)?
        .checked_add(matrix_entries.checked_mul(std::mem::size_of::<usize>()*3)?)?
        .checked_add(graph.start.len().checked_mul(std::mem::size_of::<usize>())?)?
        .checked_add(value_budget.checked_mul(std::mem::size_of::<i64>())?)?;
    #[cfg(target_os="linux")]
    if crate::future_host_memory::live_headroom().is_some_and(|headroom|mandatory as u64>headroom){return None;}
    let mut b=Budget{left:budget,values_left:value_budget};
    // Store references to actual rows plus bounded incidence edges. Reserve
    // fallibly; do not duplicate coeff arrays for each physical column.
    let mut actions=Vec::new();actions.try_reserve_exact(row_count).ok()?;
    let mut dependent=zeroed(n,Vec::<usize>::new())?;
    for g in generators{
        if g.matrix.len()!=n.checked_mul(n)?{return None;}
        for (target,coefficients) in g.matrix.chunks_exact(n).enumerate(){
            let mut sources=Vec::new();
            let id=actions.len();
            for (source,&c) in coefficients.iter().enumerate(){
                if c!=0{push(&mut sources,source)?;push(&mut dependent[source],id)?;}
            }
            actions.push(Row{target,coefficients,modulo:g.modulo,sources});
        }
    }
    let mut upper=1u64;
    // One column at a time: no cross-column action, but labels may correlate
    // columns, which only makes this product an overestimate.
    let mut cardinalities=Vec::new();cardinalities.try_reserve_exact(graph.start.len()).ok()?;
    for column in 0..columns{
        let mut sets=Vec::new();sets.try_reserve_exact(n).ok()?;
        for i in 0..n{let mut v=Vec::new();b.add_value()?;push(&mut v,graph.start[i*columns+column])?;sets.push(v);}
        let mut pending=zeroed(row_count,true)?;
        let mut processed=Vec::new();processed.try_reserve_exact(row_count).ok()?;
        for row in &actions{processed.push(zeroed(row.sources.len().max(1),0usize)?);}
        let mut queue=VecDeque::new();queue.try_reserve_exact(row_count).ok()?;
        queue.extend(0..row_count);
        let mut col_bound=1u64;
        while let Some(id)=queue.pop_front(){
            pending[id]=false;
            let row=&actions[id];
            let result=row.image(&sets,&mut processed[id],&mut b)?;
            let before=sets[row.target].len();
            for x in result{unique(&mut sets[row.target],x,&mut b)?;}
            let after=sets[row.target].len();
            if after!=before{
                col_bound=(col_bound/before as u64).checked_mul(after as u64)?;
                if prior.is_some_and(|p|upper.checked_mul(col_bound).map_or(true,|v|v>=p)){
                    // Monotone lower bound on the size of this proposed
                    // product has already reached the existing ceiling.
                    return None;
                }
                for &neighbor in &dependent[row.target]{
                    b.pay(1)?;
                    if !pending[neighbor]{pending[neighbor]=true;queue.push_back(neighbor);}
                }
            }
        }
        upper=upper.checked_mul(col_bound)?;
        cardinalities.extend(sets.iter().map(Vec::len));
    }
    if prior.is_some_and(|v|upper>=v){return None;}
    Some(Bound{upper,work:budget-b.left,work_budget:budget,value_budget,
        values:value_budget-b.values_left,cardinalities})
}

#[cfg(test)]
mod tests{
    use super::*;
    use mgbfs_core::graph_definition::MatrixGeneratorV2;
    use std::collections::{BTreeSet,VecDeque};
    fn graph(n:usize,cols:usize,ops:Vec<(Vec<i64>,u32)>,start:Vec<i64>)->GraphDefinitionV2{
        GraphDefinitionV2{schema:2,name:"box".into(),start,generator_names:(0..ops.len()).map(|i|i.to_string()).collect(),
            expected_max_unique_states:None,
            action:GraphAction::Matrix{rows:n as u32,cols:cols as u32,generators:ops.into_iter().map(|(matrix,modulo)|MatrixGeneratorV2{matrix,modulo}).collect()}}
    }
    fn exact(g:&GraphDefinitionV2,limit:usize)->Option<BTreeSet<Vec<i64>>>{
        let mut seen=BTreeSet::from([g.start.clone()]);let mut queue=VecDeque::from([g.start.clone()]);
        while let Some(v)=queue.pop_front(){for label in 0..g.generator_count(){
            let x=g.successor(&v,label).ok()?;if seen.insert(x.clone()){
                if seen.len()>limit{return None;}queue.push_back(x);
            }
        }}Some(seen)
    }
    #[test]
    fn independent_reflection_domains_bound_exact_physical_orbit(){
        let n=7;let q=2147483647;
        let ops=(0..n).map(|axis|((0..n).flat_map(|i|(0..n).map(move|j|if i==j{if i==axis{-1}else{1}}else{0})).collect(),q)).collect();
        let g=graph(n,1,ops,vec![1;n]);let result=compute(&g,Some(u64::MAX)).unwrap();
        assert_eq!(result.upper,128);assert_eq!(result.cardinalities,vec![2;n]);
        assert_eq!(exact(&g,128).unwrap().len(),result.upper as usize);
        assert!(result.work<=result.work_budget);
        assert!(compute(&g,Some(128)).is_none());
    }
    #[test]
    fn mixed_moduli_wrap_and_noncanonical_roots_have_safe_bound(){
        let n=6;let mut ops=Vec::new();
        for q in [0,2,3,7]{
            let a=(0..n).flat_map(|i|(0..n).map(move|j|if i==j&&i<2{if i==0{i64::MIN}else{-1}}else{0})).collect();
            ops.push((a,q));
        }
        let g=graph(n,1,ops,vec![i64::MAX,-1,0,0,0,0]);
        let seen=exact(&g,10000).unwrap();
        if let Some(result)=compute(&g,None){assert!(seen.len() as u64<=result.upper);}
        // Finite mixed-modulus reset: noncanonical root is included.
        let n=8;let ops=vec![(vec![0;n*n],0),(vec![0;n*n],3)];
        let g=graph(n,2,ops,(0..n*2).map(|i|if i==0{-1}else{0}).collect());
        let result=compute(&g,None).unwrap();assert_eq!(result.upper,2);
        assert_eq!(exact(&g,2).unwrap().len(),2);
    }
    #[test]
    fn coupled_dense_rows_prove_an_upper_bound_not_an_exact_orbit(){
        let n=8usize;
        let ops=(0..2).map(|toggle|{
            let mut a=(0..n).flat_map(|i|(0..n).map(move|j|i64::from(i==j))).collect::<Vec<_>>();
            a[toggle*n+toggle]=-1;a[toggle*n+3]=1;
            a[2*n..3*n].fill(0);a[2*n]=1;a[2*n+1]=1;
            (a,65537)
        }).collect();
        let g=graph(n,1,ops,vec![0,0,0,1,0,0,0,0]);
        let seen=exact(&g,100).unwrap();
        let result=compute(&g,Some(u64::MAX)).unwrap();
        assert_eq!(result.upper,12);assert_eq!(seen.len(),7);
        assert_eq!(result.cardinalities,vec![2,2,3,1,1,1,1,1]);
        assert!(result.work<=result.work_budget&&result.values<=result.value_budget);
    }
    #[test]
    fn diverse_mixed_modular_columns_are_contained_when_proof_finishes(){
        let mut accepted=0;let mut refused=0;
        for seed in 0..96usize{
            let n=4+seed%5;let cols=1+seed%2;
            let ops=(0..3).map(|g|{
                let q=[2,3,6][(seed+g)%3];
                let a=(0..n*n).map(|v|{
                    let i=v/n;let j=v%n;
                    if (i*17+j*23+g*7+seed*13)%11<seed%5{
                        ((i+j+seed+g)%3) as i64-1
                    }else if i==j&&i%3==seed%3{1}else{0}
                }).collect();
                (a,q)
            }).collect();
            let g=graph(n,cols,ops,(0..n*cols).map(|i|if (i+seed)%4==0{-1}else{0}).collect());
            let Some(seen)=exact(&g,4096) else{continue;};
            match compute(&g,None){
                Some(p)=>{assert!(seen.len() as u64<=p.upper);accepted+=1;},
                None=>refused+=1,
            }
        }
        assert!(accepted>0&&refused>0);
    }
    #[test]
    fn arbitrary_dense_small_actions_never_emit_a_false_box_bound(){
        let mut successes=0;let mut refusals=0;
        for seed in 0..80usize{
            let n=3;let q=[2,3,6][seed%3];
            let ops=(0..3).map(|g|{
                let a=(0..n*n).map(|i|((seed*(i+1)+g*7+i*i)%9) as i64-4).collect();
                (a,q)
            }).collect();
            let g=graph(n,1,ops,vec![(seed%q as usize) as i64,1,0]);
            let seen=exact(&g,216).unwrap();
            match compute(&g,Some((q as u64).pow(n as u32))){
                Some(p)=>{assert!(seen.len() as u64<=p.upper);assert!(p.work<=p.work_budget);successes+=1;}
                None=>refusals+=1,
            }
        }
        assert_eq!(successes+refusals,80);
        assert!(refusals>0);
    }
}
