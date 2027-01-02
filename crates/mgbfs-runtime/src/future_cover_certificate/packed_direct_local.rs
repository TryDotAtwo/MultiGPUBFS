//! Full-box direct label-image union without an ambient dense module solve.
use super::{CheckedCover,Image,BasisForm,image_payload};
use super::packed_product::PackedProduct;
use super::packed_stream_span::{changed_rows,local_full_image,check_full_annihilator};
use crate::permutation_bitmap::PackedAffine;
use std::mem::size_of;

pub(crate) struct LocalGeometry{pub(crate) max_changed:usize,pub(crate) scratch:usize,pub(crate) active_labels:usize}
pub(crate) fn geometry(c:&PackedAffine)->Option<LocalGeometry>{
    let n=c.rank_digits.checked_add(1)?;let mut m=0;
    for g in 0..c.route_generators() as usize{let changed=(0..c.rank_digits).filter(|&i|{let(b,_,v)=c.delta_row(g,i);b!=0||!v.is_empty()}).count();m=m.max(changed);}
    // Local input columns, transpose A, U/W, output basis (one extra
    // logical row set covers filtered-collect capacity), local diagonal
    // divisors and local/lifted congruence arrays. The changed index and
    // one global residue accumulator are the only full-width scratch.
    let matrix=m.checked_mul(size_of::<Vec<u64>>().checked_add(m.checked_mul(size_of::<u64>())?)?)?;
    let form=size_of::<(u64,Vec<(usize,u64)>)>();let term=size_of::<(usize,u64)>();
    let local=m.checked_mul(form.checked_add(m.checked_mul(2*term)?)?)?;
    let lifted=m.checked_mul(form.checked_add(n.checked_mul(term)?)?)?;
    let scratch=matrix.checked_mul(6)?.checked_add(local)?.checked_add(lifted)?
        .checked_add(m.checked_mul(size_of::<u128>())?)?.checked_add(n.checked_mul(size_of::<usize>()+size_of::<u64>())?)?
        .checked_add(size_of::<BasisForm>()+2*size_of::<Image>()+size_of::<CheckedCover>())?;
    Some(LocalGeometry{max_changed:m,scratch,active_labels:c.route_generators() as usize})
}
pub(crate) enum LocalUnion{Ready(CheckedCover,usize,LocalGeometry),FullBranch,Deferred}
pub(crate) fn prepare(c:&PackedAffine,product:&PackedProduct,budget:usize,proceed:&impl Fn()->bool)->LocalUnion{
    fn inner(c:&PackedAffine,product:&PackedProduct,budget:usize,proceed:&impl Fn()->bool)->Option<LocalUnion>{
        let level=product.fixed_full_level(c)?;if !proceed(){return None;}
        let geom=geometry(c)?;let count=c.route_generators() as usize;if count==0{return None;}
        let mut charge=count.checked_mul(size_of::<Image>())?.checked_add(size_of::<CheckedCover>())?;
        if geom.scratch.checked_add(charge)?>budget{return None;}
        let mut images=Vec::new();images.try_reserve_exact(count).ok()?;
        for g in 0..count{if !proceed(){return None;}let changed=changed_rows(c,g)?;
            if changed.len()>geom.max_changed{return None;}
            let image=local_full_image(c,g,&changed,proceed)?;check_full_annihilator(c,g,&image,proceed)?;
            if image.constraints.is_empty(){return Some(LocalUnion::FullBranch);}
            charge=charge.checked_add(image_payload(&image)?)?;
            if geom.scratch.checked_add(charge)?>budget{return None;}images.push(image);
        }
        images.sort_unstable_by(|a,b|a.constraints.cmp(&b.constraints));images.dedup_by(|a,b|a.constraints==b.constraints);
        let charge=images.iter().try_fold(images.capacity().checked_mul(size_of::<Image>())?.checked_add(size_of::<CheckedCover>())?,|s,im|s.checked_add(image_payload(im)?))?;
        if geom.scratch.checked_add(charge)?>budget||!proceed(){return None;}
        let q=u64::from(c.prime);
        Some(LocalUnion::Ready(CheckedCover{rows:c.rank_digits+1,cols:1,q,physical_bound:q,range_exclusion:false,
            earliest_depth:level,fixed_span:true,images,branch_bounds:None},charge,geom))
    }
    inner(c,product,budget,proceed).unwrap_or(LocalUnion::Deferred)
}
