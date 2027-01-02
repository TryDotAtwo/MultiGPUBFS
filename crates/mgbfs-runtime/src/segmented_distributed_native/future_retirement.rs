//! Experimental native binding of the checked future-image algebra to
//! private, one-bank owner extents. The ordinary CUDA build does not
//! export the scan symbol and therefore leaves this path unavailable.
use super::future_retirement_plan::{PageId, PageScan};
use super::*;
use crate::future_cover_certificate::{
    CheckedCover, CoverVerifier, LiftVerifier, RootModuleEvidence, RootRebaseOutcome, WireBranch, WireConstraint, WireTerm,
};
use mgbfs_core::graph_definition::GraphAction;

#[repr(C)]
#[derive(Clone, Copy)]
struct DeviceCover {
    modulus: u64,
    rows: u32,
    cols: u32,
    image_count: u32,
    constraint_count: u32,
    term_count: u32,
    images: *const WireBranch,
    constraints: *const WireConstraint,
    terms: *const WireTerm,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct DevicePage {
    history: SegmentDescriptor,
    initialized_rows: u64,
    cursor: *mut u64,
    proposed_cursor: *mut u64,
    scan_suffix: *mut u32,
}
const _: [(); 56] = [(); size_of::<DeviceCover>()];
const _: [(); 80] = [(); size_of::<DevicePage>()];
type ScanFn =
    unsafe extern "C" fn(u32, DeviceCover, *const DevicePage, u32, *mut u32, *mut c_void) -> i32;
fn scan_symbol(packed:bool) -> Option<ScanFn> {
    let symbol=if packed {b"mgbfs_future_scan_packed_homogeneous_v1\0".as_slice()}
        else {b"mgbfs_future_scan_pages_v3\0".as_slice()};
    let p = unsafe {
        libc::dlsym(
            libc::RTLD_DEFAULT,
            symbol.as_ptr().cast(),
        )
    };
    if p.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute::<*mut c_void, ScanFn>(p) })
    }
}

type IdealScanFn=unsafe extern "C" fn(u32,DeviceCover,super::affine_packed::Program,
    *const u32,*const DevicePage,u32,*mut u32,*mut c_void)->i32;
fn ideal_scan_symbol()->Option<IdealScanFn>{
    let p=unsafe{libc::dlsym(libc::RTLD_DEFAULT,b"mgbfs_future_scan_packed_ideal_v1\0".as_ptr().cast())};
    if p.is_null(){None}else{Some(unsafe{std::mem::transmute::<*mut c_void,IdealScanFn>(p)})}
}
#[derive(Clone,Copy)]
enum ScanKind{Uniform(ScanFn),Ideal(IdealScanFn)}

// Explicit upper geometry for the span-only proposer: persistent operators
// and old basis; both old and new image forms (U, basis, constraints and
// divisors); merge input (2n columns), A (2n columns), U/W, and column
// witnesses. Include vector-header storage. This is a payload admission
// bound, not a promise about the allocator's private metadata.
fn proof_payload_bound(n: usize, g: usize) -> Option<usize> {
    let square = n.checked_mul(n)?;
    let vector = size_of::<Vec<u64>>();
    let form = n
        .checked_mul(vector)?
        .checked_add(square.checked_mul(size_of::<u64>())?)?;
    let constraints = n
        .checked_mul(size_of::<(u64, Vec<(usize, u64)>)>())?
        .checked_add(square.checked_mul(size_of::<(usize, u64)>())?)?;
    let divisors = n.checked_mul(size_of::<u128>())?;
    let image = form.checked_add(constraints)?;
    let one_form = form.checked_add(image)?.checked_add(divisors)?;
    // Vec capacity growth can round the length upwards; reserve a full
    // second logical row set for vectors formed by push, no hidden cutoff.
    let persistent = g
        .checked_mul(form.checked_add(vector)?)?
        .checked_add(form)?;
    let merge = form.checked_mul(4)?; // two 2n-column matrices
    let transforms = form.checked_mul(2)?;
    let temporaries = one_form
        .checked_mul(2)?
        .checked_add(merge)?
        .checked_add(transforms)?
        .checked_add(image)?
        .checked_add(n.checked_mul(2)?.checked_mul(size_of::<u64>())?)?
        // Lifted output/source row classes use two index vectors and
        // one zero-row bitmap, not a dense table of row signatures.
        .checked_add(n.checked_mul(size_of::<usize>() * 2 + size_of::<bool>())?)?;
    // Old checked cover can coexist during the next proposal.
    persistent.checked_add(temporaries.checked_add(image)?.checked_mul(2)?)
}

fn host_headroom() -> Option<u64> {
    crate::future_host_memory::live_headroom()
}

enum ProofBuilder {
    PackedPending,
    PackedProduct(crate::future_cover_certificate::packed_product::PackedProduct),
    PackedStream(crate::future_cover_certificate::packed_stream_span::PackedStreamSpan),
    Common(CoverVerifier),
    Lift(LiftVerifier),
}
impl ProofBuilder {
    fn next_due(&self, depth: u64) -> bool {
        match self {
            Self::PackedPending=>Some(1),
            Self::PackedProduct(v)=>v.next_earliest_depth(),
            Self::PackedStream(v)=>v.next_earliest_depth(),
            Self::Common(v) => v.next_earliest_depth(),
            Self::Lift(v) => v.next_earliest_depth(),
        }
        .is_some_and(|d| d <= depth)
    }
    fn compatible_root_evidence(&self,e:&RootModuleEvidence)->bool{
        matches!(self,Self::Common(v) if v.compatible_root_evidence(e))
    }
    fn root_rebase(&mut self,start:&[i64],evidence:Option<&RootModuleEvidence>,
        proceed:&impl Fn()->bool)->RootRebaseOutcome{
        match self{
            Self::Common(v)=>v.root_rebase_with(start,true,evidence,proceed),
            Self::Lift(_)|Self::PackedPending|Self::PackedProduct(_)|Self::PackedStream(_)=>RootRebaseOutcome::Declined,
        }
    }
    fn union_due(&self,depth:u64)->bool{
        match self{
            Self::Common(v)=>v.next_union_earliest_depth().is_some_and(|d|d<=depth),
            Self::PackedProduct(v)=>v.next_union_earliest_depth().is_some_and(|d|d<=depth),
            Self::PackedStream(v)=>v.next_union_earliest_depth().is_some_and(|d|d<=depth),_=>false,
        }
    }
    fn advance_union(&mut self,budget:usize,packed:Option<&crate::permutation_bitmap::PackedAffine>,proceed:&impl Fn()->bool)->Option<(CheckedCover,usize)>{
        match self{Self::Common(v)=>v.advance_union_with(budget,proceed),Self::PackedProduct(v)=>v.advance_union(packed?,budget,proceed),Self::PackedStream(v)=>v.advance_union(packed?,budget,proceed),_=>None}
    }
    fn advance(
        &mut self,
        budget: usize,
        packed:Option<&crate::permutation_bitmap::PackedAffine>,
        proceed: &impl Fn() -> bool,
    ) -> Option<(CheckedCover, bool)> {
        match self {
            Self::PackedPending=>None,
            Self::PackedProduct(v)=>v.advance(packed?,proceed).map(|c|(c,false)),
            Self::PackedStream(v)=>v.advance(packed?,proceed).map(|c|(c,false)),
            Self::Common(v) => v.advance_span_with(proceed).map(|c| (c, false)),
            Self::Lift(v) => {
                if let Some(c) = v.advance_with(budget, proceed) {
                    return Some((c, false));
                }
                if !proceed() {
                    return None;
                }
                // Under real proof-storage pressure, try the cheaper
                // common quotient, if one exists. This is an exact
                // fallback, not an assumption that the lift failed.
                let mut fallback = v.common_fallback()?;
                let c = fallback.advance_span_with(proceed)?;
                *self = Self::Common(fallback);
                Some((c, true))
            }
        }
    }
}
pub(super) struct FutureHistory {
    proof: ProofBuilder,
    packed_program_digest:Option<String>,
    union_active:bool,
    union_payload:usize,
    union_steps:u64,
    union_declines:u64,
    union_last_declined_budget:Option<usize>,
    packed_root_active:bool,
    packed_root_attempts:u64,
    packed_root_growth:u64,
    packed_root_columns:usize,
    packed_root_union_steps:u64,
    packed_root_no_gain:bool,
    packed_root_last_declined_budget:Option<usize>,
    local_union_active:bool,
    local_union_attempts:u64,
    local_union_steps:u64,
    local_union_scratch:usize,
    local_union_max_changed:usize,
    local_union_labels:usize,
    local_last_declined_budget:Option<usize>,
    local_no_gain:bool,
    stream_no_gain:bool,
    stream_attempts:u64,
    stream_union_steps:u64,
    stream_last_declined_budget:Option<usize>,
    image_retired_rows:u64,
    image_retired_extent_bytes:u64,
    image_retired_pages:u64,
    batch:BatchRetireStats,
    cover: Option<CheckedCover>,
    scan: ScanKind,
    host_payload: usize,
    root_seed: Option<Vec<i64>>,
    root_bytes: usize,
    root_attempts:u64,
    root_rebases:u64,
    root_evidence_reuses:u64,
    no_image_gain_surjective:bool,
    root_retry:bool,
    generation: u64,
    disabled: bool,
    catchup: bool,
    total_ns: u64,
    proof_ns: u64,
    proof_attempts: u64,
    proof_declines: u64,
    attempted_pages: u64,
    completed_pages: u64,
    borrowed_peak: u64,
    owned_peak: u64,
    scratch_source: Option<&'static str>,
}
impl FutureHistory {
    pub(super) fn new(g: &GraphDefinitionV2, p: &Plan) -> Option<Self> {
        let started = std::time::Instant::now();
        let scan = scan_symbol(false)?;
        let GraphAction::Matrix {
            rows,
            cols,
            generators,
        } = &g.action
        else {
            return None;
        };
        if rows.checked_mul(*cols)? != p.elements
            || p.resident_state.is_some()
            || p.generator_backend != "cuda"
            || !matches!(p.state_bytes, 1 | 8)
            || p.history_layers != 1
        {
            return None;
        }
        let n = *rows as usize;
        let payload = proof_payload_bound(n, generators.len())?;
        let available = usize::try_from(host_headroom()?.checked_div(u64::from(p.world))?).ok()?;
        if payload > available {
            return None;
        }
        let operators: Vec<_> = generators
            .iter()
            .map(|a| (a.modulo, a.matrix.as_slice()))
            .collect();
        let uniform = operators.iter().all(|(p, _)| *p == operators[0].0);
        let common = if uniform {
            CoverVerifier::new(n, *cols as usize, &g.start, &operators)
        } else {
            None
        };
        let proof = if let Some(v) = common {
            ProofBuilder::Common(v)
        } else {
            ProofBuilder::Lift(LiftVerifier::new(n, *cols as usize, &g.start, &operators)?)
        };
        // Preserve the original seed only when the entire explicit root
        // payload fits alongside the already admitted proof workspace.
        // No root closure is bought until actual minimum-extent pressure.
        let root_bytes=std::mem::size_of_val(g.start.as_slice()).checked_add(size_of::<Vec<i64>>())?;
        let mut root_seed=None;
        if matches!(&proof,ProofBuilder::Common(_))&&root_bytes<=available-payload{
            let mut seed=Vec::new();
            if seed.try_reserve_exact(g.start.len()).is_ok(){
                seed.extend_from_slice(&g.start);
                root_seed=Some(seed);
            }
        }
        let root_bytes=if root_seed.is_some(){root_bytes}else{0};
        let initial_ns = elapsed_ns(started);
        Some(Self {
            proof,packed_program_digest:None,union_active:false,union_payload:0,union_steps:0,union_declines:0,
            union_last_declined_budget:None,packed_root_active:false,packed_root_attempts:0,packed_root_growth:0,packed_root_columns:0,packed_root_union_steps:0,packed_root_no_gain:false,packed_root_last_declined_budget:None,local_union_active:false,local_union_attempts:0,local_union_steps:0,local_union_scratch:0,local_union_max_changed:0,local_union_labels:0,local_last_declined_budget:None,local_no_gain:false,stream_no_gain:false,stream_attempts:0,stream_union_steps:0,stream_last_declined_budget:None,image_retired_rows:0,image_retired_extent_bytes:0,image_retired_pages:0,batch:Default::default(),
            cover: None,
            scan:ScanKind::Uniform(scan),
            host_payload: payload.checked_add(root_bytes)?,
            root_seed,root_bytes,root_attempts:0,root_rebases:0,root_evidence_reuses:0,no_image_gain_surjective:false,root_retry:false,
            generation: 0,
            disabled: false,
            catchup: false,
            total_ns: initial_ns,
            proof_ns: initial_ns,
            proof_attempts: 0,
            proof_declines: 0,
            attempted_pages: 0,
            completed_pages: 0,
            borrowed_peak: 0,
            owned_peak: 0,
            scratch_source: None,
        })
    }
    /// Do not copy an operator or buy a proof until real hard extent
    /// pressure. The ordinary exact packed traversal remains the fallback.
    pub(super) fn new_packed(g:&GraphDefinitionV2,p:&Plan,
        codec:&crate::permutation_bitmap::PackedAffine)->Option<Self>{
        // Choose a reader matching the actual resident key format.
        // Older workers cannot interpret a variable ideal key as uniform.
        let scan=if codec.key_layout.is_some(){ScanKind::Ideal(ideal_scan_symbol()?)}
            else{ScanKind::Uniform(scan_symbol(true)?)};

        let spec=p.resident_state.as_ref()?;
        let graph_digest=g.semantic_digest().ok()?.iter().map(|v|format!("{v:02x}")).collect::<String>();
        if p.history_layers!=1 || p.generator_backend!="cuda" || p.state_bytes!=1
            || spec.codec!="affine-packed-v1" || p.elements!=codec.key_bytes
            ||spec.key_bytes!=codec.key_bytes||spec.source_elements!=codec.output_elements
            ||spec.program_digest!=codec.digest||spec.route_labels!=codec.route_labels
            ||codec.receipt["source_graph_digest"].as_str()!=Some(graph_digest.as_str())
            ||codec.receipt["original_generators"]!=serde_json::json!(g.generator_names)
            ||p.generator_bytes<codec.generator_bytes().ok()? || !batch_return_abi_ready(){
            return None;
        }
        Some(Self{proof:ProofBuilder::PackedPending,packed_program_digest:Some(codec.digest.clone()),
            union_active:false,union_payload:0,union_steps:0,union_declines:0,union_last_declined_budget:None,packed_root_active:false,packed_root_attempts:0,packed_root_growth:0,packed_root_columns:0,packed_root_union_steps:0,packed_root_no_gain:false,packed_root_last_declined_budget:None,local_union_active:false,local_union_attempts:0,local_union_steps:0,local_union_scratch:0,local_union_max_changed:0,local_union_labels:0,local_last_declined_budget:None,local_no_gain:false,stream_no_gain:false,stream_attempts:0,stream_union_steps:0,stream_last_declined_budget:None,
            image_retired_rows:0,image_retired_extent_bytes:0,image_retired_pages:0,batch:Default::default(),cover:None,
            scan,host_payload:0,root_seed:None,root_bytes:0,root_attempts:0,
            root_rebases:0,root_evidence_reuses:0,no_image_gain_surjective:false,root_retry:false,
            generation:0,disabled:false,catchup:false,total_ns:0,proof_ns:0,proof_attempts:0,
            proof_declines:0,attempted_pages:0,completed_pages:0,borrowed_peak:0,owned_peak:0,scratch_source:None})
    }
    pub(super) fn retirement(&self)->(u64,u64){(self.image_retired_rows,self.image_retired_extent_bytes)}
    pub(super) fn diagnostics(&self) -> serde_json::Value {
        let (stream_local,stream_dense)=match &self.proof{ProofBuilder::PackedStream(v)=>v.union_geometry(),_=>(0,0)};
        let mut value=serde_json::json!({"optional_total_ns":self.total_ns,"proof_prepare_ns":self.proof_ns,
            "proof_attempts":self.proof_attempts,"proof_declines":self.proof_declines,
            "root_rebase_attempts":self.root_attempts,"root_rebases":self.root_rebases,
            "root_evidence_reuses":self.root_evidence_reuses,
            "no_image_gain_surjective":self.no_image_gain_surjective,
            "attempted_pages":self.attempted_pages,"completed_pages":self.completed_pages,
            "borrowed_peak_bytes":self.borrowed_peak,"owned_peak_bytes":self.owned_peak,
            "last_scratch_source":self.scratch_source,"receipt_disabled":self.disabled,
            "packed_program_digest":self.packed_program_digest,"image_retired_rows":self.image_retired_rows,
            "model":if self.packed_root_active{if self.union_active{"packed-root-homogeneous-union-v1"}else{"packed-root-homogeneous-span-v1"}}else if matches!(self.proof,ProofBuilder::PackedStream(_)){if self.union_active{"packed-stream-homogeneous-union-v1"}else{"packed-stream-homogeneous-span-v1"}}else if matches!(self.proof,ProofBuilder::PackedProduct(_)){if self.local_union_active{"packed-local-homogeneous-union-v1"}else if self.union_active{"packed-product-coset-union-v1"}else{"packed-product-coset-v1"}}else if self.union_active{"packed-homogeneous-image-union-v1"}else if self.packed_program_digest.is_some(){"packed-homogeneous-span-v1"}else{"physical-cover-v3"},
            "union_steps":self.union_steps,"union_declines":self.union_declines,"union_payload_bytes":self.union_payload,
            "cover_branches":self.cover.as_ref().and_then(|c|c.at_depth(c.earliest_depth())).map(|v|v.len()),
            "cover_generation":self.generation,"cover_earliest_depth":self.cover.as_ref().map(CheckedCover::earliest_depth),
            "cover_shape":self.cover.as_ref().map(CheckedCover::shape),
            "cover_informative":self.cover.as_ref().map(CheckedCover::informative),
            "image_retired_pages":self.image_retired_pages,"batch_removed_runs":self.batch.removed_runs,
            "batch_released_snapshot_bytes":self.batch.released_snapshot_bytes,"batch_deferred_shards":self.batch.deferred_shards,
            "batch_readback_bytes":self.batch.readback_bytes,"batch_upload_bytes":self.batch.upload_bytes});
        value["packed_root_attempts"]=self.packed_root_attempts.into();
        value["packed_root_growth"]=self.packed_root_growth.into();
        value["packed_root_columns"]=self.packed_root_columns.into();
        value["packed_root_union_steps"]=self.packed_root_union_steps.into();
        value["packed_root_no_gain"]=self.packed_root_no_gain.into();
        value["local_union_attempts"]=self.local_union_attempts.into();
        value["local_union_steps"]=self.local_union_steps.into();
        value["local_union_scratch_bytes"]=self.local_union_scratch.into();
        value["local_union_max_changed"]=self.local_union_max_changed.into();
        value["local_union_labels"]=self.local_union_labels.into();
        value["local_no_gain"]=self.local_no_gain.into();
        value["stream_attempts"]=self.stream_attempts.into();
        value["stream_union_steps"]=self.stream_union_steps.into();
        value["stream_union_local_labels"]=stream_local.into();
        value["stream_union_dense_labels"]=stream_dense.into();
        value["stream_no_gain"]=self.stream_no_gain.into();
        value
    }
}
#[derive(Default)]
struct BatchRetireStats{
    removed_runs:u64,
    released_snapshot_bytes:u64,
    deferred_shards:u64,
    readback_bytes:u64,
    upload_bytes:u64,
}
pub(super) struct ReturnHistory{
    verifier:crate::return_radius::ReturnVerifier,
    packed_program_digest:Option<String>,
    proof_ns:u64,
    total_ns:u64,
    proof_attempts:u64,
    retired_pages:u64,
    age_retired_rows:u64,
    age_retired_extent_bytes:u64,
    batch:BatchRetireStats,
}
impl ReturnHistory{
    pub(super) fn new(g:&GraphDefinitionV2,p:&Plan,packed:Option<&crate::permutation_bitmap::PackedAffine>)->Option<Self>{
        let started=std::time::Instant::now();
        let elements=match &g.action{
            GraphAction::Permutation{degree,..}=>*degree,
            GraphAction::Matrix{rows,cols,..}=>rows.checked_mul(*cols)?,
        };
        if p.history_layers!=1{return None;}
        let (verifier,packed_program_digest)=if let Some(codec)=packed{
            let spec=p.resident_state.as_ref()?;
            let digest=g.semantic_digest().ok()?.iter().map(|v|format!("{v:02x}")).collect::<String>();
            if spec.codec!="affine-packed-v1"||p.state_bytes!=1||p.elements!=codec.key_bytes
                ||spec.source_elements!=elements||codec.output_elements!=elements
                ||spec.key_bytes!=codec.key_bytes||spec.program_digest!=codec.digest
                ||spec.route_labels!=codec.route_labels
                ||p.generator_bytes<codec.generator_bytes().ok()?
                ||codec.receipt["original_generators"]!=serde_json::json!(g.generator_names)
                ||codec.receipt["source_graph_digest"].as_str()!=Some(digest.as_str()){return None;}
            // No matrix solve or graph clone at startup. Preparation is
            // bought only at the same actual hard extent pressure.
            (crate::return_radius::ReturnVerifier::PackedPending,Some(codec.digest.clone()))
        }else{
            if elements!=p.elements||p.resident_state.is_some(){return None;}
            let host=usize::try_from(host_headroom()?.checked_div(u64::from(p.world))?).ok()?;
            (crate::return_radius::ReturnVerifier::new(g,host)?,None)
        };
        let ns=elapsed_ns(started);
        Some(Self{verifier,packed_program_digest,proof_ns:ns,total_ns:ns,proof_attempts:0,retired_pages:0,age_retired_rows:0,age_retired_extent_bytes:0,batch:Default::default()})
    }
    pub(super) fn retirement(&self)->(u64,u64){(self.age_retired_rows,self.age_retired_extent_bytes)}
    pub(super) fn diagnostics(&self)->serde_json::Value{
        serde_json::json!({"model":self.verifier.model(),"radius":self.verifier.bound(),
            "packed_program_digest":self.packed_program_digest,
            "per_distinct_label_bounds":self.verifier.certificate_bounds(),
            "proof_attempts":self.proof_attempts,"compositions":self.verifier.compositions(),
            "proof_ns":self.proof_ns,"optional_total_ns":self.total_ns,"retired_pages":self.retired_pages,
            "batch_removed_runs":self.batch.removed_runs,"batch_released_snapshot_bytes":self.batch.released_snapshot_bytes,
            "batch_deferred_shards":self.batch.deferred_shards,"batch_readback_bytes":self.batch.readback_bytes,
            "batch_upload_bytes":self.batch.upload_bytes})
    }
}

pub(super) fn batch_return_abi_ready()->bool{
    crate::segmented_strategy::batch_return_radius_abi_ready()
}
struct BatchPageUpdate{
    shard:usize,
    original_runs:u32,
    runs:Vec<BatchHashRun>,
    keep_snapshots:Vec<bool>,
    remove:Vec<PageId>,
    snapshot_bytes:u64,
    rows:u64,
    extent_bytes:u64,
}

fn elapsed_ns(start: std::time::Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

#[derive(Debug)]
struct ScanLayout {
    images: usize,
    constraints: usize,
    terms: usize,
    cursors: usize,
    proposed: usize,
    flags: usize,
    pages: usize,
    error: usize,
    bytes: usize,
}
fn region<T>(end: &mut usize, n: usize) -> Option<usize> {
    let alignment = std::mem::align_of::<T>();
    let start = end.checked_add(alignment - 1)? & !(alignment - 1);
    *end = start.checked_add(n.checked_mul(size_of::<T>())?)?;
    Some(start)
}
impl ScanLayout {
    fn new(ni: usize, nc: usize, nt: usize, np: usize) -> Option<Self> {
        let mut free = 0usize;
        let images = region::<WireBranch>(&mut free, ni)?;
        let constraints = region::<WireConstraint>(&mut free, nc)?;
        let terms = region::<WireTerm>(&mut free, nt)?;
        let cursors = region::<u64>(&mut free, np)?;
        let proposed = region::<u64>(&mut free, np)?;
        let flags = region::<u32>(&mut free, np)?;
        let pages = region::<DevicePage>(&mut free, np)?;
        let error = region::<u32>(&mut free, 1)?;
        Some(Self {
            images,
            constraints,
            terms,
            cursors,
            proposed,
            flags,
            pages,
            error,
            bytes: free,
        })
    }
}
#[derive(Clone, Copy)]
struct ScratchView {
    ptr: *mut c_void,
    bytes: usize,
    source: &'static str,
}
impl ScratchView {
    fn at<T>(&self, offset: usize) -> *mut T {
        unsafe { self.ptr.cast::<u8>().add(offset).cast() }
    }
}
fn offer_scratch(
    best: &mut Option<ScratchView>,
    ptr: *mut c_void,
    bytes: usize,
    source: &'static str,
) {
    if !ptr.is_null()
        && (ptr as usize) % std::mem::align_of::<DevicePage>() == 0
        && best.map_or(true, |b| bytes > b.bytes)
    {
        *best = Some(ScratchView { ptr, bytes, source })
    }
}
fn upload<T>(b: &ScratchView, offset: usize, rows: &[T]) -> Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let bytes = std::mem::size_of_val(rows);
    if offset.checked_add(bytes).map_or(true, |e| e > b.bytes) {
        return Err("FUTURE_SCAN_UPLOAD_RANGE".into());
    }
    crate::generic_native::checked!(cudaMemcpy, unsafe {
        cudaMemcpy(b.at::<c_void>(offset), rows.as_ptr().cast(), bytes, 1)
    })
}

impl SegmentedDistributedBfs {
    // Preserve all-time distinct-vertex counts, including retired keys.
    // Capacity admission uses bank_totals; only residency metrics subtract.
    pub(super) fn resident_bank_totals(&self) -> [u64; 3] {
        let mut rows = self.bank_totals;
        rows[0] = rows[0].saturating_sub(self.future_retired_rows);
        rows
    }

    pub(super) fn maintain_future_pages(
        &mut self,
        boundary_stop: &impl Fn() -> u32,
    ) -> Result<u32> {
        let Some(mut state) = self.future_history.take() else {
            return Ok(0);
        };
        let started = std::time::Instant::now();
        let result = loop {
            let generation = state.generation;
            let result = self.try_future_pages(&mut state, boundary_stop);
            if !matches!(result, Ok(0))
                || !state.catchup
                || boundary_stop() != 0
                || (!state.root_retry && (state.generation == generation
                    || state.cover.as_ref().is_some_and(CheckedCover::fixed_span)
                    || !state.proof.next_due(self.depth)))
            {
                break result;
            }
            // Only an actual inability to admit even the minimum extent
            // justifies catching up more than one suffix step here.
            // Re-read actual headroom and leases after every retirement.
        };
        state.total_ns = state.total_ns.saturating_add(elapsed_ns(started));
        self.future_history = Some(state);
        result
    }

    fn common_retirement_allowed(&self)->bool {
        self.depth!=0 && self.layout.banks==1
            && self.bitmap.is_none() && self.pack4.is_none()
            && self.nearest.is_none() && self.window.is_none() && self.ownership.is_none()
            && self.cold_history.is_none() && self.generation_staging.is_none()
            && !self.plan.parent_transport && !self.packet_resource
    }
    fn private_retirement_allowed(&self)->bool {
        self.common_retirement_allowed() && if self.affine_packed.is_some(){
            self.strategy==SegmentStrategy::Batch && batch_return_abi_ready() &&
                if self.affine_packed.as_ref().is_some_and(|v|v.host.key_layout.is_some()){ideal_scan_symbol().is_some()}else{scan_symbol(true).is_some()}
        }else{self.strategy!=SegmentStrategy::Batch && self.hash_shards.iter().all(Option::is_none)}
    }
    fn return_retirement_allowed(&self)->bool {
        self.common_retirement_allowed() &&
            if self.strategy==SegmentStrategy::Batch{batch_return_abi_ready()}
            else{self.hash_shards.iter().all(Option::is_none)}
    }

    fn private_history_pressure(&self)->Result<Option<(u64,bool)>> {
        // Do not pay for a scan when the next complete extent is readily
        // affordable. When it is not, the existing allocator may shrink
        // the extent, so an attempt can improve actual storage geometry.
        let (mut free, mut total) = (0usize, 0usize);
        crate::generic_native::checked!(cudaMemGetInfo, unsafe {
            mgbfs_cuda::native_owner::cudaMemGetInfo(&mut free, &mut total)
        })?;
        let available = self
            .remaining_bytes
            .min((free as u64).saturating_sub(self.reserve_bytes));
        let mut descriptor_peak=0u64;
        for shard in 0..self.segments.len(){
            descriptor_peak=descriptor_peak.max(self.next_extent_descriptor_bytes(shard)?);
        }
        let spare_matches = self
            .spare_hash_segment
            .as_ref()
            .is_some_and(|s| s.desc.capacity == self.layout.rows_per_bank);
        let preferred = descriptor_peak.saturating_add(if spare_matches {
            0
        } else {
            self.layout.device_bytes
        });
        let minimum_layout = if self.strategy==SegmentStrategy::Batch{
            crate::segmented_history::fit_sorted_segment_layout_with_row_metadata(
                self.plan.elements,self.plan.state_bytes,1,1,u64::MAX,0)
        }else{
            fit_segment_layout_compact(false,self.plan.elements,self.plan.state_bytes,
                1,1,u64::MAX,self.compact_positions)
        }.map_err(str::to_owned)?.ok_or("FUTURE_MINIMUM_EXTENT")?;
        let minimum = descriptor_peak.saturating_add(if spare_matches {
            0
        } else {
            minimum_layout.device_bytes
        });
        // A currently discardable snapshot prefix is an established
        // exact alternative to buying a new operator proof. Count only
        // directories whose raw runs already satisfy the hard lookup cap;
        // do not assume a future migration or successful rebuild.
        let drop_credit=self.hash_shards.iter().flatten()
            .filter(|s|self.hash_lookup_limit.map_or(true,|limit|s.host_count<=limit))
            .flat_map(|s|&s.snapshots).fold(0u64,|n,s|n.saturating_add(s.storage.device_bytes()));
        let after_drop=self.remaining_bytes.saturating_add(drop_credit)
            .min((free as u64).saturating_add(drop_credit).saturating_sub(self.reserve_bytes));
        let hard_pressure = after_drop < minimum;
        if available >= preferred
            || self
                .capacity_limit
                .is_some_and(|limit| self.bank_totals[0] >= limit)
        {
            return Ok(None);
        }
        // If all possible routed edges fit each shard's existing free rows,
        // the next expansion cannot require any additional extent.
        let upper = self
            .counts
            .iter()
            .fold(0u64, |s, &v| s.saturating_add(v))
            .saturating_mul(u64::from(self.base.generators));
        if self.segments.iter().all(|bucket| {
            bucket.iter().fold(0u64, |s, p| {
                s.saturating_add(p.desc.capacity.saturating_sub(p.banks[0]))
            }) >= upper
        }) {
            return Ok(None);
        }
        Ok(Some((available,hard_pressure)))
    }

    pub(super) fn maintain_return_pages(&mut self,boundary_stop:&impl Fn()->u32)->Result<u32>{
        let Some(mut history)=self.return_history.take() else{return Ok(0)};
        let start=std::time::Instant::now();
        let result=loop{
            let before=self.future_retired_rows;
            let result=self.try_return_pages(&mut history,boundary_stop);
            if !matches!(result,Ok(0)) || self.future_retired_rows==before || boundary_stop()!=0 {
                break result
            }
            match self.private_history_pressure(){
                Ok(Some((_,true)))=>{},
                Ok(_)=>break result,
                Err(error)=>break Err(error),
            }
            // Actual minimum-extent pressure remains after a completed
            // retirement: another tighter return certificate can free
            // additional pages. Stop if no progress.
        };
        history.total_ns=history.total_ns.saturating_add(elapsed_ns(start));
        self.return_history=Some(history);
        result
    }

    fn prepare_batch_return(&self, candidates:&[PageId],history:&mut BatchRetireStats)
        ->Result<Vec<BatchPageUpdate>>{
        use super::batch_return_plan as bp;
        let mut needed=0usize;
        for (shard,bucket) in self.segments.iter().enumerate(){
            if !candidates.iter().any(|id|id.0==shard){continue;}
            let item=self.hash_shards[shard].as_ref().ok_or("RETURN_BATCH_DIRECTORY_MISSING")?;
            let n=item.host_count as usize;
            needed=needed.saturating_add(n.saturating_mul(size_of::<BatchHashRun>()+size_of::<bp::Run>()
                +size_of::<(usize,u64,u64)>()+2*size_of::<bool>()))
                .saturating_add(bucket.len().saturating_mul(size_of::<bp::Page>()+2*size_of::<usize>()
                    +2*size_of::<bool>()+size_of::<PageId>()))
                .saturating_add(item.snapshots.len().saturating_mul(size_of::<bp::Snapshot>()+2*size_of::<bool>()));
        }
        let host=host_headroom().and_then(|n|n.checked_div(u64::from(self.plan.world)))
            .and_then(|n|usize::try_from(n).ok()).unwrap_or(0);
        if needed>host{return Ok(Vec::new());}
        let mut updates=Vec::new();
        for (shard,bucket) in self.segments.iter().enumerate(){
            if !candidates.iter().any(|id|id.0==shard){continue;}
            let item=self.hash_shards[shard].as_ref().ok_or("RETURN_BATCH_DIRECTORY_MISSING")?;
            let mut count=0u32;
            crate::generic_native::checked!(cudaMemcpy,unsafe{
                cudaMemcpy((&mut count as *mut u32).cast(),item.count_ptr().cast(),4,2)
            })?;
            history.readback_bytes=history.readback_bytes.saturating_add(4);
            if count!=item.host_count||count>item.capacity{return Err("RETURN_BATCH_DIRECTORY_COUNT".into());}
            let blank=BatchHashRun{segment:0,bank:0,begin:0,length:0,min_hash:0,max_hash:0,hash_fences:[0;7]};
            let mut runs=Vec::new();
            if runs.try_reserve_exact(count as usize).is_err(){return Ok(Vec::new());}
            runs.resize(count as usize,blank);
            if count!=0{
                crate::generic_native::checked!(cudaMemcpy,unsafe{
                    cudaMemcpy(runs.as_mut_ptr().cast(),item.dir.ptr,std::mem::size_of_val(runs.as_slice()),2)
                })?;
            }
            history.readback_bytes=history.readback_bytes
                .saturating_add(std::mem::size_of_val(runs.as_slice()) as u64);
            let shapes:Vec<_>=runs.iter().map(|r|bp::Run{segment:r.segment as usize,bank:r.bank,
                begin:r.begin,length:r.length}).collect();
            let pages:Vec<_>=bucket.iter().enumerate().map(|(i,p)|bp::Page{rows:p.banks[0],
                bytes:p.device_bytes,eligible:candidates.binary_search(&PageId(shard,i)).is_ok()}).collect();
            let snapshots:Vec<_>=item.snapshots.iter().map(|s|bp::Snapshot{runs:s.view.replaced_runs as usize,
                rows:u64::from(s.view.length),device_bytes:s.storage.device_bytes()}).collect();
            let proposal=match bp::select(&pages,&shapes,&snapshots,self.hash_lookup_limit){
                Ok(v)=>v,Err("RETURN_BATCH_HOST_MEMORY")=>return Ok(Vec::new()),Err(e)=>return Err(e.into()),
            };
            let Some(proposal)=proposal else{
                history.deferred_shards=history.deferred_shards.saturating_add(1);
                continue;
            };
            let mut idx=0;
            runs.retain(|_|{let keep=proposal.keep_runs[idx];idx+=1;keep});
            updates.push(BatchPageUpdate{shard,original_runs:count,runs,keep_snapshots:proposal.keep_snapshots,
                remove:proposal.remove.into_iter().map(|i|PageId(shard,i)).collect(),snapshot_bytes:proposal.snapshot_bytes,
                rows:proposal.rows,extent_bytes:proposal.extent_bytes});
        }
        Ok(updates)
    }
    fn commit_batch_return(&mut self,updates:Vec<BatchPageUpdate>,history:&mut BatchRetireStats)->Result<()>{
        for update in updates{
            let item=self.hash_shards[update.shard].as_mut().ok_or("RETURN_BATCH_DIRECTORY_MISSING")?;
            if item.host_count!=update.original_runs||item.snapshots.len()!=update.keep_snapshots.len(){
                return Err("RETURN_BATCH_DIRECTORY_CHANGED".into());
            }
            let n=u32::try_from(update.runs.len()).map_err(|_|"RETURN_BATCH_DIRECTORY_COUNT")?;
            if n!=0{
                crate::generic_native::checked!(cudaMemcpy,unsafe{
                    cudaMemcpy(item.dir.ptr,update.runs.as_ptr().cast(),std::mem::size_of_val(update.runs.as_slice()),1)
                })?;
            }
            crate::generic_native::checked!(cudaMemcpy,unsafe{
                cudaMemcpy(item.count_ptr().cast(),(&n as *const u32).cast(),4,1)
            })?;
            history.upload_bytes=history.upload_bytes.saturating_add(4)
                .saturating_add(std::mem::size_of_val(update.runs.as_slice()) as u64);
            let mut i=0usize;let mut released=0u64;
            item.snapshots.retain(|s|{
                let keep=update.keep_snapshots[i];i+=1;
                if !keep{released=released.saturating_add(s.storage.device_bytes());}
                keep
            });
            if released!=update.snapshot_bytes{return Err("RETURN_BATCH_SNAPSHOT_BYTES".into());}
            self.remaining_bytes=self.remaining_bytes.checked_add(released).filter(|&n|n<=self.storage_budget)
                .ok_or("RETURN_BATCH_STORAGE_ACCOUNTING")?;
            let discarded=update.keep_snapshots.iter().filter(|&&v|!v).count() as u64;
            item.snapshot_retirements=item.snapshot_retirements.saturating_add(discarded);
            item.observe(n,false);
            if self.hash_lookup_limit.is_some_and(|limit|item.searched_series()>limit){
                return Err("RETURN_BATCH_LOOKUP_LIMIT".into());
            }
            history.removed_runs=history.removed_runs.saturating_add(u64::from(update.original_runs-n));
            history.released_snapshot_bytes=history.released_snapshot_bytes.saturating_add(released);
        }
        Ok(())
    }

    fn try_return_pages(&mut self,history:&mut ReturnHistory,boundary_stop:&impl Fn()->u32)->Result<u32>{
        if boundary_stop()!=0 || !self.return_retirement_allowed(){return Ok(0);}
        let Some((_,hard_pressure))=self.private_history_pressure()? else{return Ok(0);};
        let host=host_headroom().and_then(|v|v.checked_div(u64::from(self.plan.world)))
            .and_then(|v|usize::try_from(v).ok()).unwrap_or(0);
        let pages=self.segments.iter().try_fold(0usize,|n,b|n.checked_add(b.len())).unwrap_or(usize::MAX);
        let leases_n=self.current.len().saturating_add(self.previous.len());
        let metadata=pages.saturating_mul(size_of::<(u64,PageScan)>()+size_of::<PageScan>()
            +size_of::<PageId>()+size_of::<[u64;3]>()+size_of::<u32>())
            .saturating_add(leases_n.saturating_mul(size_of::<PageId>()));
        if host<metadata{return Ok(0);}
        let mut leases=Vec::new();
        if leases.try_reserve_exact(leases_n).is_err(){return Ok(0);}
        leases.extend(self.current.iter().chain(&self.previous).map(|r|PageId(r.shard,r.segment)));
        leases.sort_unstable();leases.dedup();
        let mut eligible=Vec::new();
        if eligible.try_reserve_exact(pages).is_err(){return Ok(0);}
        for (shard,bucket) in self.segments.iter().enumerate(){
            for (segment,p) in bucket.iter().enumerate(){
                if p.banks[0]!=0 && p.banks[0]==p.desc.capacity
                    && leases.binary_search(&PageId(shard,segment)).is_err()
                    && p.last_committed_birth<self.depth {
                    eligible.push((p.last_committed_birth,PageScan{shard,segment,
                        initialized:p.banks[0],cursor:p.banks[0],bytes:p.device_bytes}));
                }
            }
        }
        let Some(oldest)=eligible.iter().map(|(birth,_)|*birth).min() else{return Ok(0)};
        let target=self.depth-oldest-1;
        if !history.verifier.bound().is_some_and(|r|r<=target) && hard_pressure && history.verifier.may_refine() {
            let start=std::time::Instant::now();
            history.proof_attempts=history.proof_attempts.saturating_add(1);
            let retain=self.future_history.as_ref().is_some_and(|f|f.root_seed.is_some()&&!f.disabled);
            let mut budget=host-metadata;
            if history.verifier.is_packed_pending(){
                let codec=self.affine_packed.as_ref().ok_or("RETURN_PACKED_PROGRAM_MISSING")?;
                if history.packed_program_digest.as_deref()!=Some(codec.host.digest.as_str()){
                    return Err("RETURN_PACKED_PROGRAM_IDENTITY".into());
                }
                let used=history.verifier.prepare_packed(&codec.host,budget,&||boundary_stop()==0);
                budget=budget.checked_sub(used).ok_or("RETURN_PACKED_HOST_BUDGET")?;
            }
            history.verifier.refine_shared(target,budget,retain,||boundary_stop()==0);
            history.proof_ns=history.proof_ns.saturating_add(elapsed_ns(start));
        }
        if history.verifier.matrix_surjective(){
            if let Some(future)=self.future_history.as_mut(){
                // Every reachable state occurs at arbitrarily late word
                // lengths on a finite bijective invariant root module.
                // The future-image envelope can never exclude that state.
                future.no_image_gain_surjective=true;
                future.root_seed=None;
                future.host_payload=future.host_payload.saturating_sub(future.root_bytes);
                future.root_bytes=0;
            }
        }
        if history.verifier.root_evidence().is_some_and(|e|
            !self.future_history.as_ref().is_some_and(|f|f.root_seed.is_some()&&!f.disabled&&f.proof.compatible_root_evidence(e))){
            history.verifier.release_root_evidence();
        }
        let Some(radius)=history.verifier.bound() else{return Ok(0)};
        if boundary_stop()!=0 || radius>target{return Ok(0);}
        let mut plan=super::future_retirement_plan::age_plan(&eligible,&leases,self.depth,radius,true)
            .map_err(str::to_owned)?;
        if plan.remove.is_empty(){return Ok(0);}
        // No device state scan. Batch reads authoritative raw run metadata
        // only; every page is kept until the whole proposal is admitted.
        self.quiesce()?;
        if let Some(stream)=self.packet.as_ref().and_then(|p|p.stream.as_ref()){
            crate::generic_native::checked!(cudaStreamSynchronize,unsafe{cudaStreamSynchronize(stream.ptr)})?;
        }
        let updates=if self.strategy==SegmentStrategy::Batch{
            let updates=self.prepare_batch_return(&plan.remove,&mut history.batch)?;
            let selected:Vec<_>=updates.iter().flat_map(|u|u.remove.iter().copied()).collect();
            eligible.retain(|(_,p)|selected.binary_search(&PageId(p.shard,p.segment)).is_ok());
            plan=super::future_retirement_plan::age_plan(&eligible,&leases,self.depth,radius,true)
                .map_err(str::to_owned)?;
            let sums=updates.iter().try_fold((0u64,0u64),|(rows,bytes),u|
                Some((rows.checked_add(u.rows)?,bytes.checked_add(u.extent_bytes)?)))
                .ok_or("RETURN_BATCH_SELECTED_TOTALS")?;
            if sums!=(plan.rows,plan.bytes){return Err("RETURN_BATCH_SELECTED_TOTALS".into());}
            updates
        }else{Vec::new()};
        if plan.remove.is_empty()||boundary_stop()!=0{return Ok(0);}
        let rows=self.future_retired_rows.checked_add(plan.rows).filter(|&n|n<=self.bank_totals[0])
            .ok_or("RETURN_HISTORY_LOGICAL_COUNT")?;
        let bytes=self.future_retired_extent_bytes.checked_add(plan.bytes).ok_or("RETURN_HISTORY_BYTES")?;
        for id in &plan.remove{
            let p=&self.segments[id.0][id.1];
            if p.banks[0]!=p.desc.capacity || p.last_committed_birth>=self.depth-radius{
                return Err("RETURN_HISTORY_PAGE_CHANGED".into());
            }
        }
        let removed=plan.remove.len() as u64;
        self.commit_batch_return(updates,&mut history.batch)?;
        for id in plan.remove{self.segments[id.0][id.1].banks=[0;3];}
        let status=self.reclaim_empty_hash_segments()?;
        if status==0{
            self.future_retired_rows=rows;self.future_retired_extent_bytes=bytes;
            history.retired_pages=history.retired_pages.saturating_add(removed);
            history.age_retired_rows=history.age_retired_rows.checked_add(plan.rows).ok_or("RETURN_HISTORY_LOGICAL_COUNT")?;
            history.age_retired_extent_bytes=history.age_retired_extent_bytes.checked_add(plan.bytes).ok_or("RETURN_HISTORY_BYTES")?;
        }
        Ok(status)
    }

    fn try_future_pages(
        &mut self, history:&mut FutureHistory, boundary_stop:&impl Fn()->u32,
    )->Result<u32>{
        history.catchup=false;
        history.root_retry=false;
        if boundary_stop()!=0 || history.disabled || history.no_image_gain_surjective || !self.private_retirement_allowed(){
            return Ok(0);
        }
        let Some((available,hard_pressure))=self.private_history_pressure()? else{return Ok(0);};
        let stream_possible=matches!(history.proof,ProofBuilder::PackedProduct(_))&&!history.stream_no_gain;
        let root_possible=matches!(history.proof,ProofBuilder::PackedProduct(_)|ProofBuilder::PackedStream(_))
            &&!history.local_no_gain&&!history.packed_root_active&&!history.packed_root_no_gain;
        if history.cover.as_ref().is_some_and(|c|c.fixed_span()&&!c.informative())
            && (!hard_pressure||(!stream_possible&&!root_possible&&history.root_seed.is_none()&&(history.packed_program_digest.is_none()||history.union_active||
                matches!(history.proof,ProofBuilder::PackedStream(_)|ProofBuilder::PackedProduct(_))&&!history.proof.union_due(self.depth)))){return Ok(0);}
        let host = host_headroom()
            .and_then(|v| v.checked_div(u64::from(self.plan.world)))
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0);
        if host < history.host_payload {
            return Ok(0);
        }
        let mut leases = Vec::new();
        let Some(lease_count) = self.current.len().checked_add(self.previous.len()) else {
            return Ok(0);
        };
        let lease_bytes = lease_count.saturating_mul(size_of::<PageId>());
        if lease_bytes > host.saturating_sub(history.host_payload)
            || leases.try_reserve_exact(lease_count).is_err()
        {
            return Ok(0);
        }
        leases.extend(
            self.current
                .iter()
                .chain(&self.previous)
                .map(|r| PageId(r.shard, r.segment)),
        );
        leases.sort_unstable();
        leases.dedup();
        let mut scans = vec![];
        let count = self
            .segments
            .iter()
            .try_fold(0usize, |s, b| s.checked_add(b.len()))
            .unwrap_or(usize::MAX);
        let scan_bytes = count.saturating_mul(size_of::<PageScan>() + size_of::<PageId>());
        let host_remaining = host
            .saturating_sub(history.host_payload)
            .saturating_sub(lease_bytes)
            .saturating_sub(scan_bytes);
        if scan_bytes
            > host
                .saturating_sub(history.host_payload)
                .saturating_sub(lease_bytes)
            || scans.try_reserve_exact(count).is_err()
        {
            return Ok(0);
        }
        for (shard, bucket) in self.segments.iter().enumerate() {
            for (segment, p) in bucket.iter().enumerate() {
                // Full private pages are structurally sealed. Partial
                // pages remain a useful append extent instead of forcing
                // a speculative new allocation.
                if p.banks[0] != 0
                    && p.banks[0] == p.desc.capacity
                    && leases.binary_search(&PageId(shard, segment)).is_err()
                {
                    if p.future_cursor > p.banks[0] {
                        return Err("FUTURE_SCAN_CURSOR".into());
                    }
                    scans.push(PageScan {
                        shard,
                        segment,
                        initialized: p.banks[0],
                        cursor: p.future_cursor,
                        bytes: p.device_bytes,
                    });
                }
            }
        }
        if scans.is_empty() {
            return Ok(0);
        }
        // A packed proof is optional and can be expensive. Buy it only
        // when the existing exact allocation cannot admit even a minimum
        // extent after all already-proved index-drop credits.
        if matches!(history.proof,ProofBuilder::PackedPending){
            if !hard_pressure{return Ok(0);}
            let codec=self.affine_packed.as_ref().ok_or("FUTURE_PACKED_PROGRAM_MISSING")?;
            if history.packed_program_digest.as_deref()!=Some(codec.host.digest.as_str()){
                return Err("FUTURE_PACKED_PROGRAM_IDENTITY".into());
            }
            let started=std::time::Instant::now();
            if let Some(c)=codec.host.coordinates.as_ref(){
                let rank=c.basis.len();
                let Some(payload)=rank.checked_add(1).and_then(|n|proof_payload_bound(n,codec.host.route_generators() as usize)) else{return Ok(0);};
                if payload>host_remaining{return Ok(0);}
                history.proof_attempts=history.proof_attempts.saturating_add(1);
                let proof=CoverVerifier::packed_homogeneous(rank,c.prime,&c.move_linear,&c.move_deltas,
                    codec.host.route_labels.as_deref(),&||boundary_stop()==0);
                history.proof_ns=history.proof_ns.saturating_add(elapsed_ns(started));
                let Some(proof)=proof else{return Ok(0);};
                history.proof=ProofBuilder::Common(proof);
                history.host_payload=payload;
            }else{
                use crate::future_cover_certificate::packed_product::PackedProduct;
                let Some(payload)=PackedProduct::payload_bound(&codec.host) else{return Ok(0);};
                if payload>host_remaining{return Ok(0);}
                history.proof_attempts=history.proof_attempts.saturating_add(1);
                let proof=PackedProduct::new(&codec.host,host_remaining);
                history.proof_ns=history.proof_ns.saturating_add(elapsed_ns(started));
                let Some(proof)=proof else{return Ok(0);};
                history.proof=ProofBuilder::PackedProduct(proof);
                history.host_payload=payload;
            }
        }
        let host_remaining=host.saturating_sub(history.host_payload).saturating_sub(lease_bytes).saturating_sub(scan_bytes);
        // One new structural step per pressured committed boundary;
        // a fixed module is reused, not repeatedly recomputed.
        if !history.union_active && !history.cover.as_ref().is_some_and(CheckedCover::fixed_span)
            && history.proof.next_due(self.depth)
        {
            let start = std::time::Instant::now();
            history.proof_attempts = history.proof_attempts.saturating_add(1);
            let proposal = history
                .proof
                .advance(host_remaining, self.affine_packed.as_ref().map(|c|&c.host), &|| boundary_stop() == 0);
            history.proof_ns = history.proof_ns.saturating_add(elapsed_ns(start));
            if let Some((c, changed_builder)) = proposal {
                // A proved fixed span equals the previous exact span.
                // Do not rescan known witnesses in an unchanged set.
                if changed_builder || history.cover.is_none() || !c.fixed_span() {
                    history.generation = history
                        .generation
                        .checked_add(1)
                        .ok_or("FUTURE_COVER_GENERATION")?;
                }
                history.cover = Some(c);
                history.union_last_declined_budget=None;
            } else {
                history.proof_declines = history.proof_declines.saturating_add(1);
            }
        }
        // When the exact common span is no longer useful, try the
        // strictly more expressive label-separated union. Its additional
        // antichain/receipt storage is separately bounded; the existing
        // base payload already reserves one candidate factorization.
        // Never replace a successful union by a weaker common span.
        let start_union=hard_pressure&&history.packed_program_digest.is_some()&&!history.union_active
            &&history.cover.as_ref().is_some_and(|c|c.fixed_span()&&(!c.informative()
                || scans.iter().all(|s|self.segments[s.shard][s.segment].future_scan_generation==history.generation)));
        let advance_union=hard_pressure&&history.union_active
            &&!history.cover.as_ref().is_some_and(CheckedCover::fixed_span);
        if (start_union||advance_union)&&history.proof.union_due(self.depth)
            &&history.union_last_declined_budget.map_or(true,|prior|host_remaining>prior)
            &&boundary_stop()==0{
            let began=std::time::Instant::now();
            history.proof_attempts=history.proof_attempts.saturating_add(1);
            let proposal=history.proof.advance_union(host_remaining,self.affine_packed.as_ref().map(|c|&c.host),&||boundary_stop()==0);
            history.proof_ns=history.proof_ns.saturating_add(elapsed_ns(began));
            if let Some((cover,charge))=proposal{
                let first_union=!history.union_active;
                history.union_active=true;
                history.union_steps=history.union_steps.saturating_add(1);
                if history.packed_root_active{history.packed_root_union_steps=history.packed_root_union_steps.saturating_add(1);}
                else if matches!(history.proof,ProofBuilder::PackedStream(_)){history.stream_union_steps=history.stream_union_steps.saturating_add(1);}
                history.host_payload=history.host_payload.checked_sub(history.union_payload)
                    .and_then(|v|v.checked_add(charge)).ok_or("FUTURE_UNION_HOST_PAYLOAD")?;
                history.union_payload=charge;
                history.union_last_declined_budget=None;
                if first_union||!cover.fixed_span(){
                    history.generation=history.generation.checked_add(1).ok_or("FUTURE_COVER_GENERATION")?;
                }
                history.cover=Some(cover);
            }else if boundary_stop()==0{
                history.union_last_declined_budget=Some(host_remaining);
                history.union_declines=history.union_declines.saturating_add(1);
            }
        }
        let host_remaining=host.saturating_sub(history.host_payload).saturating_sub(lease_bytes).saturating_sub(scan_bytes);
        // A certified whole fixed product permits an exact label-image
        // union by changed-row elimination, without acquiring any full
        // ambient source basis. Only buy it after the cheaper cover
        // was exhausted and the actual local scratch price improves
        // on the full streamed basis representation.
        let local_offer=hard_pressure&&!history.local_union_active&&!history.local_no_gain
            &&matches!(history.proof,ProofBuilder::PackedProduct(_))
            &&history.cover.as_ref().is_some_and(|c|c.fixed_span()&&(!c.informative()
                ||scans.iter().all(|s|self.segments[s.shard][s.segment].future_scan_generation==history.generation)))
            &&(!history.proof.union_due(self.depth)||history.union_active||
                history.union_last_declined_budget.is_some_and(|prior|host_remaining<=prior))
            &&history.local_last_declined_budget.map_or(true,|prior|host_remaining>prior);
        if local_offer&&boundary_stop()==0{
            use crate::future_cover_certificate::{packed_direct_local::{self,LocalUnion},packed_stream_span::PackedStreamSpan};
            if let (ProofBuilder::PackedProduct(product),Some(codec))=(&history.proof,self.affine_packed.as_ref()){
                if product.fixed_full_level(&codec.host).is_some_and(|d|d<=self.depth){
                    let stream_payload=codec.host.rank_digits.checked_add(1).and_then(|n|proof_payload_bound(n,0))
                        .and_then(|b|b.checked_add(PackedStreamSpan::payload_extra(&codec.host)?));
                    if let Some(geom)=packed_direct_local::geometry(&codec.host){
                        let header=(codec.host.route_generators() as usize).checked_mul(std::mem::size_of::<crate::future_cover_certificate::Image>())
                            .and_then(|x|x.checked_add(std::mem::size_of::<CheckedCover>()));
                        let minimum=header.and_then(|x|x.checked_add(geom.scratch));
                        if minimum.is_some_and(|x|x<=host_remaining&&stream_payload.map_or(true,|b|x<b)){
                            let started=std::time::Instant::now();history.local_union_attempts=history.local_union_attempts.saturating_add(1);
                            match packed_direct_local::prepare(&codec.host,product,host_remaining,&||boundary_stop()==0){
                                LocalUnion::Ready(cover,charge,actual)=>{
                                    history.host_payload=history.host_payload.checked_sub(history.union_payload)
                                        .and_then(|v|v.checked_add(charge)).ok_or("FUTURE_LOCAL_UNION_PAYLOAD")?;
                                    history.union_payload=charge;history.union_active=true;history.local_union_active=true;
                                    history.union_steps=history.union_steps.saturating_add(1);history.local_union_steps=history.local_union_steps.saturating_add(1);
                                    history.local_union_scratch=actual.scratch;history.local_union_max_changed=actual.max_changed;history.local_union_labels=actual.active_labels;
                                    history.cover=Some(cover);history.generation=history.generation.checked_add(1).ok_or("FUTURE_COVER_GENERATION")?;
                                    history.local_last_declined_budget=None;
                                }
                                LocalUnion::FullBranch=>{history.local_no_gain=true;history.stream_no_gain=true;}
                                LocalUnion::Deferred=>if boundary_stop()==0{history.local_last_declined_budget=Some(host_remaining);},
                            }
                            history.proof_ns=history.proof_ns.saturating_add(elapsed_ns(started));
                        }else{history.local_last_declined_budget=Some(host_remaining);}
                    }
                }
            }
        }
        let host_remaining=host.saturating_sub(history.host_payload).saturating_sub(lease_bytes).saturating_sub(scan_bytes);
        // A product fixed point can be blind to cross-coordinate module
        // relations. Purchase a streamed exact span only after the cheap
        // cover has no unscanned candidate under hard storage pressure.
        // Keep the old cover unless the new basis strictly contracts.
        let stream_offer=hard_pressure&&!history.stream_no_gain
            &&matches!(&history.proof,ProofBuilder::PackedProduct(v) if v.stream_earliest_depth().is_some_and(|d|d<=self.depth))
            &&history.cover.as_ref().is_some_and(|c|c.fixed_span()&&(!c.informative()
                ||scans.iter().all(|s|self.segments[s.shard][s.segment].future_scan_generation==history.generation)))
            &&(!history.proof.union_due(self.depth)||history.union_active||
                history.union_last_declined_budget.is_some_and(|prior|host_remaining<=prior))
            &&history.stream_last_declined_budget.map_or(true,|prior|host_remaining>prior);
        if stream_offer&&boundary_stop()==0{
            use crate::future_cover_certificate::packed_stream_span::PackedStreamSpan;
            if let (ProofBuilder::PackedProduct(product),Some(codec))=(&history.proof,self.affine_packed.as_ref()){
                let n=codec.host.rank_digits.checked_add(1);
                let payload=n.and_then(|n|proof_payload_bound(n,0)).and_then(|b|b.checked_add(PackedStreamSpan::payload_extra(&codec.host)?));
                if let Some(payload)=payload.filter(|&b|b<=host_remaining){
                    let started=std::time::Instant::now();history.stream_attempts=history.stream_attempts.saturating_add(1);
                    let candidate=PackedStreamSpan::from_product(&codec.host,product).and_then(|mut v|{
                        if v.next_earliest_depth().is_some_and(|d|d<=self.depth){let c=v.advance(&codec.host,&||boundary_stop()==0)?;Some((v,c))}else{None}
                    });
                    if let Some((mut v,cover))=candidate{
                        let replacement=if cover.fixed_span()&&history.local_union_active{
                            // The exact same full-source labelled union is already installed.
                            history.stream_no_gain=true;None
                        }else if cover.fixed_span(){
                            // The fixed common module can hide differing
                            // correlated label images. Buy the exact union
                            // with the residual budget before declaring no gain.
                            history.proof_attempts=history.proof_attempts.saturating_add(1);
                            let extra=host_remaining-payload;
                            match v.advance_union(&codec.host,extra,&||boundary_stop()==0){
                                Some((u,charge))=>Some((u,charge)),
                                None=>{if boundary_stop()==0{
                                    history.union_declines=history.union_declines.saturating_add(1);
                                    if v.next_union_earliest_depth().is_none(){history.stream_no_gain=true;
                                        if product.fixed_full_level(&codec.host).is_some(){history.packed_root_no_gain=true;}}
                                    else{history.stream_last_declined_budget=Some(host_remaining);}
                                }None}
                            }
                        }else{Some((cover,0))};
                        if let Some((cover,charge))=replacement{
                            history.proof=ProofBuilder::PackedStream(v);
                            history.cover=Some(cover);history.host_payload=payload.checked_add(charge).ok_or("FUTURE_STREAM_PAYLOAD")?;
                            history.union_active=charge!=0;history.local_union_active=false;history.union_payload=charge;history.union_last_declined_budget=None;
                            if charge!=0{history.union_steps=history.union_steps.saturating_add(1);history.stream_union_steps=history.stream_union_steps.saturating_add(1);}
                            history.generation=history.generation.checked_add(1).ok_or("FUTURE_COVER_GENERATION")?;
                            history.stream_last_declined_budget=None;
                        }
                    }else if boundary_stop()==0{history.stream_last_declined_budget=Some(host_remaining);}
                    history.proof_ns=history.proof_ns.saturating_add(elapsed_ns(started));
                }else{history.stream_last_declined_budget=Some(host_remaining);}
            }
        }
        let host_remaining=host.saturating_sub(history.host_payload).saturating_sub(lease_bytes).saturating_sub(scan_bytes);
        // A packed ambient union can be blind because unrelated states
        // supply predecessors never reachable from the actual root.
        // Rebase on the least invariant root module only after the
        // previous exact cover has no unscanned candidate at pressure.
        // A full-image label on the entire box rules out this all-length
        // target retirement even on the root-reachable set.
        let packed_root_offer=hard_pressure&&!history.local_no_gain&&!history.packed_root_active&&!history.packed_root_no_gain
            &&matches!(history.proof,ProofBuilder::PackedProduct(_)|ProofBuilder::PackedStream(_))
            &&history.cover.as_ref().is_some_and(|c|c.fixed_span()&&(!c.informative()
                ||scans.iter().all(|s|self.segments[s.shard][s.segment].future_scan_generation==history.generation)))
            &&(!history.proof.union_due(self.depth)||history.union_active||history.union_last_declined_budget.is_some_and(|prior|host_remaining<=prior))
            &&history.packed_root_last_declined_budget.map_or(true,|prior|host_remaining>prior);
        if packed_root_offer&&boundary_stop()==0{
            use crate::future_cover_certificate::{packed_stream_span::{PackedStreamSpan,RootStreamBuild},packed_root_span};
            if let Some(codec)=self.affine_packed.as_ref(){
                let payload=codec.host.rank_digits.checked_add(1).and_then(|n|proof_payload_bound(n,0))
                    .and_then(|b|b.checked_add(PackedStreamSpan::payload_extra(&codec.host)?))
                    .and_then(|b|b.checked_add(packed_root_span::extra(&codec.host)?));
                if let Some(payload)=payload.filter(|&b|b<=host_remaining){
                    let started=std::time::Instant::now();history.packed_root_attempts=history.packed_root_attempts.saturating_add(1);
                    match PackedStreamSpan::from_root(&codec.host,&||boundary_stop()==0){
                        RootStreamBuild::Full=>history.packed_root_no_gain=true,
                        RootStreamBuild::Deferred=>if boundary_stop()==0{history.packed_root_last_declined_budget=Some(host_remaining);},
                        RootStreamBuild::Ready(mut v,growth,columns)=>{
                            if let Some(cover)=v.advance(&codec.host,&||boundary_stop()==0){
                                let replacement=if cover.fixed_span(){
                                    match v.advance_union(&codec.host,host_remaining-payload,&||boundary_stop()==0){
                                        Some((u,charge))=>Some((u,charge)),
                                        None=>{if boundary_stop()==0{if v.next_union_earliest_depth().is_none(){history.packed_root_no_gain=true;}
                                            else{history.packed_root_last_declined_budget=Some(host_remaining);}}None}
                                    }
                                }else{Some((cover,0))};
                                if let Some((cover,charge))=replacement{
                                    history.proof=ProofBuilder::PackedStream(v);history.packed_root_active=true;
                                    history.packed_root_growth=growth;history.packed_root_columns=columns;
                                    history.cover=Some(cover);history.host_payload=payload.checked_add(charge).ok_or("FUTURE_ROOT_PACKED_PAYLOAD")?;
                                    history.union_active=charge!=0;history.local_union_active=false;history.union_payload=charge;
                                    history.union_last_declined_budget=None;
                                    if charge!=0{history.union_steps=history.union_steps.saturating_add(1);history.packed_root_union_steps=1;}
                                    history.generation=history.generation.checked_add(1).ok_or("FUTURE_COVER_GENERATION")?;
                                    history.packed_root_last_declined_budget=None;
                                }
                            }else if boundary_stop()==0{history.packed_root_last_declined_budget=Some(host_remaining);}
                        }
                    }
                    history.proof_ns=history.proof_ns.saturating_add(elapsed_ns(started));
                }else{history.packed_root_last_declined_budget=Some(host_remaining);}
            }
        }
        let host_remaining=host.saturating_sub(history.host_payload).saturating_sub(lease_bytes).saturating_sub(scan_bytes);
        // If the ambient fixed image is blind (or every sealed page
        // has already been checked against it), its next step has zero
        // value. At hard pressure the root-reachable span is a new
        // exact alternative, not a remeasurement of the fixed image.
        let rebase=hard_pressure&&history.root_seed.is_some()
            &&history.cover.as_ref().is_some_and(|c|c.fixed_span()&&(!c.informative()
                ||scans.iter().all(|s|self.segments[s.shard][s.segment].future_scan_generation==history.generation)));
        if rebase&&boundary_stop()==0{
            let started=std::time::Instant::now();
            history.root_attempts=history.root_attempts.saturating_add(1);
            let evidence=self.return_history.as_ref().and_then(|r|r.verifier.root_evidence())
                .filter(|e|history.proof.compatible_root_evidence(e));
            if evidence.is_some(){history.root_evidence_reuses=history.root_evidence_reuses.saturating_add(1);}
            let outcome=history.proof.root_rebase(history.root_seed.as_ref().unwrap(),evidence,&||boundary_stop()==0);
            history.proof_ns=history.proof_ns.saturating_add(elapsed_ns(started));
            let completed=!matches!(&outcome,RootRebaseOutcome::Deferred);
            if let RootRebaseOutcome::Ready(c)=outcome{
                history.root_rebases=history.root_rebases.saturating_add(1);
                history.generation=history.generation.checked_add(1).ok_or("FUTURE_COVER_GENERATION")?;
                history.cover=Some(c);
            }
            if completed{
                if let Some(r)=self.return_history.as_mut(){r.verifier.release_root_evidence();}
                history.root_seed=None;
                history.host_payload=history.host_payload.saturating_sub(history.root_bytes);
                history.root_bytes=0;
            }
        }
        if boundary_stop() != 0 {
            return Ok(0);
        }
        let Some(cover) = history.cover.as_ref() else {
            return Ok(0);
        };
        scans.retain(|s| {
            self.segments[s.shard][s.segment].future_scan_generation != history.generation
                || (history.packed_program_digest.is_some() && s.cursor==s.initialized)
        });
        if scans.is_empty() {
            return Ok(0);
        }
        if !cover.informative() || cover.at_depth(self.depth).is_none() {
            history.catchup = hard_pressure && !cover.fixed_span();
            return Ok(0);
        }
        // Reuse existing *temporary* workspaces, never a resident
        // state or packet payload. The route workspace is used only by
        // kernels on route_stream; owner spill arrays are used only by
        // owner-lane passes. These streams are drained before upload.
        // Packet carousels retain their own payload leases, which are
        // not among the candidate scratch allocations.
        let mut borrowed = None;
        if let Some(route) = &self.route_scratch {
            offer_scratch(&mut borrowed, route.ptr, route.bytes, "route_workspace");
        }
        for lane in &self.lanes {
            for spill in &lane.spill {
                offer_scratch(&mut borrowed, spill.ptr, spill.bytes, "owner_spill");
            }
        }
        // The legacy or isolated local producer metadata queue is
        // also safe after its explicitly drained no-lookahead lease.
        if self
            .packet
            .as_ref()
            .map_or(true, |p| p.future_scratch_reusable())
            && !self.plan.compact_route_lookahead
        {
            let b = &self.send[0].records;
            offer_scratch(&mut borrowed, b.ptr, b.bytes, "producer_metadata");
        }
        let allocation = usize::try_from(available).unwrap_or(usize::MAX);
        // Prefer an existing lease when it is large enough to host one
        // page; otherwise retain the fallible allocation fallback.
        let wire_min = cover.wire_v3(self.depth, host_remaining.saturating_mul(2));
        let Some(wire) = wire_min else { return Ok(0) };
        let min = ScanLayout::new(
            wire.images.len(),
            wire.constraints.len(),
            wire.terms.len(),
            1,
        )
        .map(|l| l.bytes)
        .unwrap_or(usize::MAX);
        let borrowed = borrowed.filter(|b| b.bytes >= min);
        let device = borrowed.map_or(allocation, |b| b.bytes);
        // Select the largest batch that fits the actual scratch geometry.
        // All subsequent batches reuse the same immutable wire and slab.
        let fit = |np| {
            ScanLayout::new(
                wire.images.len(),
                wire.constraints.len(),
                wire.terms.len(),
                np,
            )
            .filter(|l| l.bytes <= device && l.bytes <= host_remaining)
        };
        let mut lo = 0usize;
        let mut hi = scans.len().min(u32::MAX as usize);
        while lo < hi {
            let mid = lo + (hi - lo) / 2 + (hi - lo) % 2;
            if fit(mid).is_some() {
                lo = mid
            } else {
                hi = mid - 1
            }
        }
        if lo == 0 {
            return Ok(0);
        }
        self.quiesce()?;
        if let Some(stream) = self.packet.as_ref().and_then(|p| p.stream.as_ref()) {
            crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                cudaStreamSynchronize(stream.ptr)
            })?;
        }
        let (layout, buffer, chunk_size, owned) = if let Some(buffer) = borrowed {
            let Some(layout) = fit(lo) else { return Ok(0) };
            (layout, buffer, lo, None)
        } else {
            loop {
                let Some(layout) = fit(lo) else { return Ok(0) };
                if let Some(allocation) = RawBuffer::try_new(layout.bytes, self.base.device)? {
                    let buffer = ScratchView {
                        ptr: allocation.ptr,
                        bytes: allocation.bytes,
                        source: "owned",
                    };
                    break (layout, buffer, lo, Some(allocation));
                }
                if lo == 1 {
                    return Ok(0);
                }
                lo /= 2;
            }
        };
        self.future_scan_peak_bytes = self.future_scan_peak_bytes.max(layout.bytes as u64);
        history.scratch_source = Some(buffer.source);
        if let Some(allocation) = owned.as_ref() {
            history.owned_peak = history.owned_peak.max(allocation.bytes as u64);
            self.storage_peak_requested = self.storage_peak_requested.max(
                (self.storage_budget - self.remaining_bytes)
                    .saturating_add(allocation.bytes as u64),
            );
        } else {
            history.borrowed_peak = history.borrowed_peak.max(layout.bytes as u64);
        }
        upload(&buffer, layout.images, &wire.images)?;
        upload(&buffer, layout.constraints, &wire.constraints)?;
        upload(&buffer, layout.terms, &wire.terms)?;
        let c = DeviceCover {
            modulus: wire.modulus,
            rows: wire.rows,
            cols: wire.cols,
            image_count: wire.images.len() as u32,
            constraint_count: wire.constraints.len() as u32,
            term_count: wire.terms.len() as u32,
            images: buffer.at(layout.images),
            constraints: buffer.at(layout.constraints),
            terms: buffer.at(layout.terms),
        };
        let stream = self.base.stream.ptr;
        let mut processed = 0usize;
        let mut cursors = Vec::new();
        let mut pages = Vec::new();
        if cursors.try_reserve_exact(chunk_size).is_err()
            || pages.try_reserve_exact(chunk_size).is_err()
        {
            return Ok(0);
        }
        for chunk in scans.chunks_mut(chunk_size) {
            if boundary_stop() != 0 {
                break;
            }
            cursors.clear();
            pages.clear();
            cursors.extend(chunk.iter().map(|v| v.cursor));
            upload(&buffer, layout.cursors, &cursors)?;
            pages.extend(chunk.iter().enumerate().map(|(i, s)| DevicePage {
                history: self.segments[s.shard][s.segment].desc,
                initialized_rows: s.initialized,
                cursor: buffer.at(layout.cursors + i * size_of::<u64>()),
                proposed_cursor: buffer.at(layout.proposed + i * size_of::<u64>()),
                scan_suffix: buffer.at(layout.flags + i * size_of::<u32>()),
            }));
            upload(&buffer, layout.pages, &pages)?;
            upload(&buffer, layout.error, &[0u32])?;
            history.attempted_pages = history.attempted_pages.saturating_add(chunk.len() as u64);
            let rc=unsafe{match history.scan{
                ScanKind::Uniform(scan)=>scan(self.plan.state_bytes,c,buffer.at(layout.pages),
                    chunk.len()as u32,buffer.at(layout.error),stream),
                ScanKind::Ideal(scan)=>{
                    let codec=self.affine_packed.as_ref().ok_or("FUTURE_IDEAL_PROGRAM_MISSING")?;
                    if codec.host.key_layout.is_none(){return Err("FUTURE_IDEAL_PROGRAM_MISMATCH".into());}
                    scan(self.plan.state_bytes,c,codec.program,codec.status.ptr.cast(),buffer.at(layout.pages),
                        chunk.len()as u32,buffer.at(layout.error),stream)
                }
            }};
            crate::generic_native::checked!(mgbfs_future_scan_pages_v3,rc)?;
            crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                cudaStreamSynchronize(stream)
            })?;
            let mut error = 0u32;
            crate::generic_native::checked!(cudaMemcpy, unsafe {
                cudaMemcpy(
                    (&mut error as *mut u32).cast(),
                    buffer.at::<c_void>(layout.error),
                    4,
                    2,
                )
            })?;
            if error != 0 {
                // No live detector or host cursor has changed yet,
                // including receipts from earlier chunks.
                history.disabled = true;
                if let Some(r)=self.return_history.as_mut(){r.verifier.release_root_evidence();}
                history.root_seed=None;
                history.host_payload=history.host_payload.saturating_sub(history.root_bytes);
                history.root_bytes=0;
                eprintln!(
                    "FUTURE_HISTORY_RECEIPT_REJECTED rank={} depth={} code={}",
                    self.rank, self.depth, error
                );
                return Ok(0);
            }
            crate::generic_native::checked!(cudaMemcpy, unsafe {
                cudaMemcpy(
                    cursors.as_mut_ptr().cast(),
                    buffer.at::<c_void>(layout.cursors),
                    std::mem::size_of_val(cursors.as_slice()),
                    2,
                )
            })?;
            for (s, &cursor) in chunk.iter_mut().zip(&cursors) {
                if cursor < s.cursor || cursor > s.initialized {
                    return Err("FUTURE_SCAN_CURSOR_RESULT".into());
                }
                s.cursor = cursor;
            }
            processed += chunk.len();
            history.completed_pages = history.completed_pages.saturating_add(chunk.len() as u64);
        }
        scans.truncate(processed);
        // The host must validate the entire receipt before making a
        // physical deletion. Temporary scan storage is not live history.
        drop(owned);
        let mut plan = super::future_retirement_plan::plan(
            &scans,
            &leases,
            self.depth,
            cover.earliest_depth(),
            true,
        )
        .map_err(str::to_owned)?;
        let updates=if self.strategy==SegmentStrategy::Batch && !plan.remove.is_empty(){
            let updates=self.prepare_batch_return(&plan.remove,&mut history.batch)?;
            let mut sums=(0u64,0u64);
            let selected=updates.iter().flat_map(|u|u.remove.iter().copied());
            let mut previous=None;
            for id in selected{
                if previous.is_some_and(|p|p>=id)||plan.remove.binary_search(&id).is_err(){return Err("FUTURE_BATCH_SELECTED_PAGE".into());}
                previous=Some(id);
                let scan=scans.binary_search_by_key(&id,|s|PageId(s.shard,s.segment))
                    .map(|i|&scans[i]).map_err(|_|"FUTURE_BATCH_SELECTED_PAGE")?;
                sums.0=sums.0.checked_add(scan.initialized).ok_or("FUTURE_BATCH_SELECTED_TOTALS")?;
                sums.1=sums.1.checked_add(scan.bytes).ok_or("FUTURE_BATCH_SELECTED_TOTALS")?;
            }
            let claimed=updates.iter().try_fold((0u64,0u64),|(rows,bytes),u|Some((rows.checked_add(u.rows)?,bytes.checked_add(u.extent_bytes)?)))
                .ok_or("FUTURE_BATCH_SELECTED_TOTALS")?;
            if sums!=claimed{return Err("FUTURE_BATCH_SELECTED_TOTALS".into());}
            plan.remove.clear();
            plan.remove.extend(updates.iter().flat_map(|u|u.remove.iter().copied()));
            plan.rows=sums.0;plan.bytes=sums.1;
            updates
        }else{Vec::new()};
        if boundary_stop()!=0{return Ok(0);}
        let retired = self
            .future_retired_rows
            .checked_add(plan.rows)
            .filter(|&x| x <= self.bank_totals[0])
            .ok_or("FUTURE_RETIRE_LOGICAL_COUNT")?;
        let retired_bytes = self
            .future_retired_extent_bytes
            .checked_add(plan.bytes)
            .ok_or("FUTURE_RETIRE_EXTENT_COUNT")?;
        for s in &scans {
            let p = &self.segments[s.shard][s.segment];
            if p.banks[0] != s.initialized || p.device_bytes != s.bytes {
                return Err("FUTURE_RETIRE_STALE_PAGE".into());
            }
        }
        for s in &scans {
            let p = &mut self.segments[s.shard][s.segment];
            p.future_cursor = s.cursor;
            p.future_scan_generation = history.generation;
        }
        let no_reclaim=plan.remove.is_empty();
        if !no_reclaim {
            let pages=plan.remove.len() as u64;
            self.commit_batch_return(updates,&mut history.batch)?;
            for PageId(shard, segment) in plan.remove {
                self.segments[shard][segment].banks = [0; 3];
            }
            let status = self.reclaim_empty_hash_segments()?;
            if status != 0 {
                return Ok(status);
            }
            self.future_retired_rows = retired;
            self.future_retired_extent_bytes = retired_bytes;
            history.image_retired_rows=history.image_retired_rows.checked_add(plan.rows).ok_or("FUTURE_RETIRE_LOGICAL_COUNT")?;
            history.image_retired_extent_bytes=history.image_retired_extent_bytes.checked_add(plan.bytes).ok_or("FUTURE_RETIRE_EXTENT_COUNT")?;
            history.image_retired_pages=history.image_retired_pages.checked_add(pages).ok_or("FUTURE_RETIRE_EXTENT_COUNT")?;
        }
        history.root_retry=hard_pressure&&no_reclaim&&processed!=0
            &&cover.fixed_span()&&(history.root_seed.is_some()
                || (history.packed_program_digest.is_some()&&!history.union_active));
        history.catchup = hard_pressure;
        Ok(0)
    }
}

#[cfg(test)]
mod packed_return_binding_tests{
    use super::*;
    #[test]
    fn packed_age_history_binds_native_codec_and_never_accepts_unrelated_resident_state(){
        use mgbfs_core::graph_definition::MatrixGeneratorV2;
        let g=GraphDefinitionV2{schema:2,name:"packed age binding".into(),start:vec![0,0,1],
            generator_names:vec!["forward".into(),"minus-two".into()],expected_max_unique_states:None,
            action:GraphAction::Matrix{rows:3,cols:1,generators:vec![
                MatrixGeneratorV2{matrix:vec![1,0,1,0,0,0,0,0,1],modulo:97},
                MatrixGeneratorV2{matrix:vec![1,0,-2,0,0,0,0,0,1],modulo:97}]}};
        let codec=crate::permutation_bitmap::PackedAffine::compile(&g,"matrix").unwrap();
        let mut plan=Plan::with_storage_history(codec.key_bytes,1,1,128,32,2,codec.generator_bytes().unwrap(),1,1).unwrap();
        plan.resident_state=Some(crate::generic_distributed_memory::ResidentStateSpec{
            codec:"affine-packed-v1".into(),source_elements:codec.output_elements,
            key_bytes:codec.key_bytes,program_digest:codec.digest.clone(),route_labels:codec.route_labels.clone()});
        let mut history=ReturnHistory::new(&g,&plan,Some(&codec)).unwrap();
        assert!(history.verifier.is_packed_pending());
        assert_eq!(history.packed_program_digest.as_deref(),Some(codec.digest.as_str()));
        assert!(ReturnHistory::new(&g,&plan,None).is_none());
        let mut wrong=plan.clone();wrong.resident_state.as_mut().unwrap().program_digest="a".repeat(64);
        assert!(ReturnHistory::new(&g,&wrong,Some(&codec)).is_none());
        let mut wrong_graph=g.clone();wrong_graph.start[0]=1;
        assert!(ReturnHistory::new(&wrong_graph,&plan,Some(&codec)).is_none());
        let mut relabel=g.clone();relabel.generator_names[0]="other".into();
        assert!(ReturnHistory::new(&relabel,&plan,Some(&codec)).is_none());
        let mut rolling=plan.clone();rolling.history_layers=3;
        assert!(ReturnHistory::new(&g,&rolling,Some(&codec)).is_none());
        if crate::segmented_strategy::packed_future_history_abi_ready(){
            let future=FutureHistory::new_packed(&g,&plan,&codec).unwrap();
            assert!(matches!(future.proof,ProofBuilder::PackedPending));
            assert_eq!(future.host_payload,0);
            assert!(FutureHistory::new_packed(&g,&wrong,&codec).is_none());
            assert!(FutureHistory::new_packed(&wrong_graph,&plan,&codec).is_none());
            assert!(FutureHistory::new_packed(&relabel,&plan,&codec).is_none());
            assert!(FutureHistory::new_packed(&g,&rolling,&codec).is_none());
            let mut wrong_labels=plan.clone();
            wrong_labels.resident_state.as_mut().unwrap().route_labels=Some(vec![0]);
            assert!(FutureHistory::new_packed(&g,&wrong_labels,&codec).is_none());
        }
        assert!(history.verifier.prepare_packed(&codec,usize::MAX,&||true)>0);
        history.verifier.refine_shared(2,usize::MAX,false,||true);
        assert_eq!(history.verifier.bound(),Some(2));
        let pages=[(1,PageScan{shard:0,segment:0,initialized:32,cursor:0,bytes:512}),
                   (4,PageScan{shard:0,segment:1,initialized:32,cursor:0,bytes:512})];
        let selected=super::super::future_retirement_plan::age_plan(&pages,&[],6,2,true).unwrap();
        assert_eq!(selected.remove,vec![PageId(0,0)]);
        assert_eq!(selected.rows,32);
    }
    #[test]
    fn ideal_future_history_binds_distinct_scanner_to_actual_program(){
        use mgbfs_core::graph_definition::MatrixGeneratorV2;
        let g=GraphDefinitionV2{schema:2,name:"ideal future binding".into(),start:vec![0,0,1],
            generator_names:vec!["a".into(),"b".into()],expected_max_unique_states:None,
            action:GraphAction::Matrix{rows:3,cols:1,generators:vec![
                MatrixGeneratorV2{matrix:vec![0,0,30,0,0,0,0,0,1],modulo:60},
                MatrixGeneratorV2{matrix:vec![0,0,0,0,0,20,0,0,1],modulo:60}]}};
        let codec=crate::permutation_bitmap::PackedAffine::compile_layout_with_headroom_for_test(&g,"matrix-rooted-ideal",false,false,u64::MAX).unwrap();
        let mut plan=Plan::with_storage_history(codec.key_bytes,1,1,128,32,2,codec.generator_bytes().unwrap(),1,1).unwrap();
        plan.resident_state=Some(crate::generic_distributed_memory::ResidentStateSpec{
            codec:"affine-packed-v1".into(),source_elements:codec.output_elements,key_bytes:codec.key_bytes,
            program_digest:codec.digest.clone(),route_labels:codec.route_labels.clone()});
        if crate::segmented_strategy::packed_ideal_future_history_abi_ready(){
            let history=FutureHistory::new_packed(&g,&plan,&codec).unwrap();
            assert!(matches!(history.scan,ScanKind::Ideal(_)));
            assert_eq!(history.host_payload,0);
            plan.resident_state.as_mut().unwrap().program_digest="b".repeat(64);
            assert!(FutureHistory::new_packed(&g,&plan,&codec).is_none());
        }else{
            assert!(FutureHistory::new_packed(&g,&plan,&codec).is_none());
        }
    }

}
