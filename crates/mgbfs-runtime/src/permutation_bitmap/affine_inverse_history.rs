//! Exact inverse-label closure of affine maps over a finite residue ring.
//! A positive result permits three-layer BFS history on the invariant
//! represented hull. It is not a claim that the whole hull is reachable.

fn egcd(mut a:i128,mut b:i128)->(i128,i128,i128){
    let (mut x,mut y,mut u,mut v)=(1,0,0,1);
    while b!=0 {
        let q=a/b;
        (a,b)=(b,a-q*b);
        (x,u)=(u,x-q*u);
        (y,v)=(v,y-q*v);
    }
    (a,x,y)
}

fn reserve<T>(n:usize)->Result<Vec<T>,()> {
    let mut out=Vec::new();out.try_reserve_exact(n).map_err(|_|())?;Ok(out)
}

/// Modular Gaussian elimination with unit pivots constructed by unimodular
/// integer row combinations. Works without factoring the modulus, even
/// when no entry in a column is individually a unit.
pub(super) fn inverse(map:&[Vec<u32>],modulus:u32)->Result<Option<Vec<Vec<u32>>>,()>{
    inverse_with(map,modulus,&||true)
}
pub(super) fn inverse_with(map:&[Vec<u32>],modulus:u32,proceed:&impl Fn()->bool)->Result<Option<Vec<Vec<u32>>>,()>{
    let n=map.len();
    if modulus<2{return Err(());}
    if n==0{return Ok(Some(Vec::new()));}
    let width=n.checked_mul(2).ok_or(())?;
    let m=i128::from(modulus);
    let len=n.checked_mul(width).ok_or(())?;
    let mut a=reserve(len)?;a.resize(len,0u32);
    for (i,row) in map.iter().enumerate(){
        if row.len()!=n||row.iter().any(|&v|v>=modulus){return Err(());}
        a[i*width..i*width+n].copy_from_slice(row);
        a[i*width+n+i]=1;
    }
    for col in 0..n {
        if !proceed(){return Err(());}
        // The gcd of the remaining column and m must be one for an
        // invertible matrix. Pairwise Bezout transformations preserve
        // left invertibility and accumulate that gcd in the pivot.
        for r in col+1..n {
            if !proceed(){return Err(());}
            let x=i128::from(a[col*width+col]);
            if egcd(x,m).0==1 {break;}
            let y=i128::from(a[r*width+col]);
            if y==0 {continue;}
            let (d,s,t)=egcd(x,y);
            if d==0 {continue;}
            for j in 0..width {
                let u=i128::from(a[col*width+j]);
                let v=i128::from(a[r*width+j]);
                a[col*width+j]=(s*u+t*v).rem_euclid(m) as u32;
                a[r*width+j]=((-y/d)*u+(x/d)*v).rem_euclid(m) as u32;
            }
        }
        let (d,s,_)=egcd(i128::from(a[col*width+col]),m);
        if d!=1{return Ok(None);}
        for j in 0..width {
            a[col*width+j]=(i128::from(a[col*width+j])*s).rem_euclid(m) as u32;
        }
        for r in 0..n {
            if !proceed(){return Err(());}
            if r==col {continue;}
            let scale=i128::from(a[r*width+col]);
            if scale==0 {continue;}
            for j in 0..width {
                a[r*width+j]=(i128::from(a[r*width+j])-scale*i128::from(a[col*width+j])).rem_euclid(m) as u32;
            }
        }
    }
    let mut result=reserve(n)?;
    for row in a.chunks_exact(width){
        let mut out=reserve(n)?;out.extend_from_slice(&row[n..]);result.push(out);
    }
    Ok(Some(result))
}

fn identity(map:&[Vec<u32>])->bool{
    map.iter().enumerate().all(|(i,row)|row.iter().enumerate().all(|(j,&v)|v==u32::from(i==j)))
}

/// Return Some(true) only when each exact affine map has its inverse among
/// the original labelled maps. Some(false) is a mathematical counterexample
/// on the hull; None means unavailable proof/workspace. Sort references
/// rather than cloning all matrices, and invert each distinct linear part
/// at most once, regardless of repeated labels or translations.
pub(super) fn inverse_closed(maps:&[Vec<Vec<u32>>],deltas:&[Vec<u32>],rank:usize,modulus:u32)->Option<bool>{
    if modulus<2||maps.is_empty()||maps.len()!=deltas.len()
        ||maps.iter().any(|matrix|matrix.len()!=rank||matrix.iter().any(|row|row.len()!=rank||row.iter().any(|&v|v>=modulus)))
        ||deltas.iter().any(|row|row.len()!=rank||row.iter().any(|&v|v>=modulus)){return None;}
    if rank==0{return Some(true);}
    let mut indices=reserve(maps.len()).ok()?;
    indices.extend(0..maps.len());
    indices.sort_unstable_by(|&i,&j|maps[i].cmp(&maps[j]).then_with(||deltas[i].cmp(&deltas[j])));
    indices.dedup_by(|i,j|maps[*i]==maps[*j]&&deltas[*i]==deltas[*j]);
    let mut last:Option<usize>=None;
    let mut inv:Option<Vec<Vec<u32>>>=None;
    let mut inverse_delta=reserve(rank).ok()?;
    inverse_delta.resize(rank,0u32);
    for &i in &indices {
        if last.map_or(true,|j|maps[i]!=maps[j]){
            inv=if identity(&maps[i]){None}else{
                match inverse(&maps[i],modulus).ok()?{Some(v)=>Some(v),None=>return Some(false)}
            };
            last=Some(i);
        }
        let linear=inv.as_ref().unwrap_or(&maps[i]);
        let negate=|value:u32|if value==0{0}else{modulus-value};
        if inv.is_none() {
            // The translation subgroup needs no dense matrix-vector work.
            for (target,&value) in inverse_delta.iter_mut().zip(&deltas[i]){
                *target=negate(value);
            }
        }else{
            for (target,row) in inverse_delta.iter_mut().zip(linear){
                let value=row.iter().zip(&deltas[i]).fold(0,|sum,(&a,&b)|super::addmul(sum,a,b,modulus));
                *target=negate(value);
            }
        }
        if indices.binary_search_by(|&j|maps[j].cmp(linear).then_with(||deltas[j].cmp(&inverse_delta))).is_err(){
            return Some(false);
        }
    }
    Some(true)
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn all_two_by_two_matrices_over_small_residue_rings(){
        // Independent determinant criterion and direct exact products.
        for m in 2u32..=10{
            for a in 0..m{for b in 0..m{for c in 0..m{for d in 0..m{
                let x=vec![vec![a,b],vec![c,d]];
                let determinant=(i128::from(a)*i128::from(d)-i128::from(b)*i128::from(c)).rem_euclid(i128::from(m));
                let expected=egcd(determinant,i128::from(m)).0==1;
                let actual=inverse(&x,m).unwrap();
                assert_eq!(actual.is_some(),expected,"{m} {x:?}");
                if let Some(y)=actual{
                    for (l,r) in [(&x,&y),(&y,&x)] {
                        for i in 0..2{for j in 0..2{
                            let v=(0..2).fold(0,|s,k|super::super::addmul(s,l[i][k],r[k][j],m));
                            assert_eq!(v,u32::from(i==j));
                        }}
                    }
                }
            }}}}
        }
    }
    #[test]
    fn composite_affine_translation_and_linear_inverse_label_pairs(){
        // Over Z/6 neither 2 nor 3 is a unit, but this matrix is.
        let m=6;let a=vec![vec![2,3],vec![3,2]];
        let b=inverse(&a,m).unwrap().unwrap();
        let delta=vec![1,4];
        let inverse_delta=b.iter().map(|row|{
            let v=row.iter().zip(&delta).fold(0,|s,(&x,&y)|super::super::addmul(s,x,y,m));
            (m-v)%m
        }).collect::<Vec<_>>();
        assert_eq!(inverse_closed(&[a.clone(),b.clone(),a.clone()],&[delta.clone(),inverse_delta.clone(),delta.clone()],2,m),Some(true));
        assert_eq!(inverse_closed(&[a,b],&[delta,vec![0,0]],2,m),Some(false));
        assert_eq!(inverse_closed(&[vec![vec![2]]],&[vec![0]],1,m),Some(false));
    }
}
