//! Immutable per-job packed affine CUDA program and bounded source extraction.
use super::*;
use crate::permutation_bitmap::PackedAffine;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Program {
    abi_version: u32,
    struct_bytes: u32,
    prime: u32,
    rank: u32,
    digit_bits: u32,
    packed_bytes: u32,
    generators: u32,
    output_elements: u32,
    transition_rows: u64,
    transition_nnz: u64,
    decode_nnz: u64,
    decode_table_values: u64,
    transition_row_offsets: *const u64,
    transition_columns: *const u32,
    transition_coefficients: *const u32,
    transition_bias: *const u32,
    decode_row_offsets: *const u64,
    decode_columns: *const u32,
    decode_coefficients: *const u32,
    decode_bias: *const u32,
    decode_table_offsets: *const u64,
    decode_table_lengths: *const u32,
    decode_tables: *const i64,
}
#[repr(C)]
pub(super) struct RouteArgs {
    pub program: Program,
    pub program_status: *const u32,
    pub parents: *const u8,
    pub parent_stride: u64,
    pub parent_begin: u64,
    pub seed: u64,
    pub count: u32,
    pub world: u32,
    pub source: u32,
    pub shards: u32,
    pub queue_capacity: u32,
    pub hash_bits: u32,
    pub inline_payload: u32,
    pub reserved: u32,
    pub owner_to_rank: *const u32,
    pub owner_cuts: *const u64,
    pub records: *mut c_void,
    pub payload: *mut u8,
    pub counts: *mut u32,
    pub error: *mut u32,
}
#[repr(C)]
struct DecodeArgs {
    program: Program,
    program_status: *const u32,
    input: *const u8,
    input_stride: u64,
    input_begin: u64,
    output: *mut i64,
    output_stride: u64,
    count: u32,
    reserved: u32,
    error: *mut u32,
}
const _: [(); 152] = [(); size_of::<Program>()];
const _: [(); 272] = [(); size_of::<RouteArgs>()];
const _: [(); 216] = [(); size_of::<DecodeArgs>()];
const _: [(); 8] = [(); std::mem::align_of::<Program>()];
const _: [(); 8] = [(); std::mem::align_of::<RouteArgs>()];
const _: [(); 8] = [(); std::mem::align_of::<DecodeArgs>()];

type Validate = unsafe extern "C" fn(Program, *mut u32, *mut c_void) -> i32;
pub(super) type Route =
    unsafe extern "C" fn(RouteArgs, *mut c_void, usize, u32, *mut c_void) -> i32;
type PrefixRoute = unsafe extern "C" fn(RouteArgs, *mut c_void, usize, u32, u32, *mut c_void) -> i32;
type Decode = unsafe extern "C" fn(DecodeArgs, u32, *mut c_void) -> i32;
#[derive(Clone, Copy)]
struct Functions {
    validate: Validate,
    residue: Option<Validate>,
    route: Route,
    padded: Option<Route>,
    prefix: Option<PrefixRoute>,
    prefix_padded: Option<PrefixRoute>,
    decode: Decode,
}
impl Functions {
    fn load() -> Option<Self> {
        unsafe fn symbol<T: Copy>(name: &[u8]) -> Option<T> {
            let raw = unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr().cast()) };
            if raw.is_null() {
                None
            } else {
                Some(unsafe { std::mem::transmute_copy(&raw) })
            }
        }
        type Version = unsafe extern "C" fn() -> i32;
        unsafe {
            let generation: Version = symbol(b"mgbfs_segmented_affine_packed_abi_v1\0")?;
            let output: Version = symbol(b"mgbfs_segmented_affine_packed_output_abi_v1\0")?;
            if generation() != 1 || output() != 1 {
                return None;
            }
            Some(Self {
                residue: symbol(b"mgbfs_segmented_affine_packed_validate_residue_v1\0"),
                validate: symbol(b"mgbfs_segmented_affine_packed_validate_v1\0")?,
                route: symbol(b"mgbfs_segmented_compact_affine_packed_route_v1\0")?,
                padded: symbol(b"mgbfs_segmented_padded_affine_packed_route_v1\0"),
                prefix: symbol(b"mgbfs_segmented_compact_affine_packed_prefix_route_v1\0"),
                prefix_padded: symbol(b"mgbfs_segmented_padded_affine_packed_prefix_route_v1\0"),
                decode: symbol(b"mgbfs_segmented_affine_packed_decode_v1\0")?,
            })
        }
    }
}
pub(super) fn residue_ready() -> bool {
    Functions::load().and_then(|f| f.residue).is_some()
}
pub(super) fn wide_ready()->bool{Functions::load().and_then(|f|f.padded).is_some()}
pub(super) fn ready() -> bool {
    Functions::load().is_some()
}

pub(super) struct Device {
    pub(super) host: PackedAffine,
    pub(super) program: Program,
    pub(super) status: Buffer,
    route: Route,
    route_launches: Cell<u64>,
    prefix_launches: Cell<u64>,
    prefix_bytes: u32,
    archive_output: bool,
    rolling_history_proof: Option<&'static str>,
    functions: Functions,
    _arrays: Vec<Buffer>,
    output: Buffer,
    error: Buffer,
    decode_readback_ns: Cell<u64>,
    decode_chunks: Cell<u64>,
    decode_payload_bytes: Cell<u64>,
}
impl Device {
    pub(super) fn new(
        host: PackedAffine,
        device: i32,
        stream: *mut c_void,
        archive_output: bool,
        rolling_history_proof: Option<&'static str>,
    ) -> Result<Self> {
        let functions = Functions::load().ok_or("AFFINE_PACKED_NATIVE_ABI_MISSING")?;
        fn upload<T: Copy>(
            values: &[T],
            device: i32,
            arrays: &mut Vec<Buffer>,
        ) -> Result<*const T> {
            let bytes = values
                .len()
                .checked_mul(size_of::<T>())
                .ok_or("AFFINE_PACKED_PROGRAM_LIMIT")?;
            let buffer = Buffer::new(bytes, device)?;
            buffer.upload(values)?;
            let ptr = buffer.ptr.cast();
            arrays.push(buffer);
            Ok(ptr)
        }
        let prefix_bytes=if functions.prefix.is_some()&&functions.prefix_padded.is_some(){
            host.prefix_reuse().filter(|p|p.eligible).map_or(0,|p|p.prefix_bytes)
        }else{0};
        let mut arrays = Vec::new();
        let ideal=host.key_layout.is_some();
        if ideal&&!crate::segmented_strategy::affine_packed_ideal_abi_ready(){return Err("AFFINE_PACKED_IDEAL_ABI_UNAVAILABLE".into());}
        let normalized=host.ideal_device_arrays()?;
        let program = Program {
            abi_version: if ideal{if host.sparse_rows{4}else{3}}else if host.sparse_rows{2}else{1},
            struct_bytes: 152,
            prime: host.prime,
            rank: host.rank_digits as u32,
            digit_bits: host.digit_bits,
            packed_bytes: host.key_bytes,
            generators: host.route_generators(),
            output_elements: host.output_elements,
            transition_rows: host.transition_bias.len() as u64,
            transition_nnz: host.transition_coefficients.len() as u64,
            decode_nnz: host.decode_columns.len() as u64,
            decode_table_values: host.tables.len() as u64,
            transition_row_offsets: upload(normalized.as_ref().map_or(&host.transition_offsets,|v|&v.offsets), device, &mut arrays)?,
            transition_columns: upload(&host.transition_columns, device, &mut arrays)?,
            transition_coefficients: upload(normalized.as_ref().map_or(&host.transition_coefficients,|v|&v.coefficients), device, &mut arrays)?,
            transition_bias: upload(normalized.as_ref().map_or(&host.transition_bias,|v|&v.bias), device, &mut arrays)?,
            decode_row_offsets: upload(&host.decode_offsets, device, &mut arrays)?,
            decode_columns: upload(&host.decode_columns, device, &mut arrays)?,
            decode_coefficients: upload(normalized.as_ref().map_or(&host.decode_coefficients,|v|&v.decode), device, &mut arrays)?,
            decode_bias: upload(&host.decode_bias, device, &mut arrays)?,
            decode_table_offsets: upload(&host.table_offsets, device, &mut arrays)?,
            decode_table_lengths: upload(&host.table_lengths, device, &mut arrays)?,
            decode_tables: upload(&host.tables, device, &mut arrays)?,
        };
        let status = Buffer::new(8, device)?;
        if ideal || host.receipt["adapter"] == "matrix-residue" || host.receipt["adapter"]=="matrix-rooted-sparse" || host.receipt["adapter"]=="matrix-rooted-synchrony" {
            let validate = functions
                .residue
                .ok_or("AFFINE_PACKED_RESIDUE_ABI_REQUIRED")?;
            crate::generic_native::checked!(
                mgbfs_segmented_affine_packed_validate_residue_v1,
                unsafe { validate(program, status.ptr.cast(), stream) }
            )?;
        } else {
            crate::generic_native::checked!(mgbfs_segmented_affine_packed_validate_v1, unsafe {
                (functions.validate)(program, status.ptr.cast(), stream)
            })?;
        }
        crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
            cudaStreamSynchronize(stream)
        })?;
        let mut state = [0u32; 2];
        crate::generic_native::checked!(cudaMemcpy, unsafe {
            cudaMemcpy(state.as_mut_ptr().cast(), status.ptr, 8, 2)
        })?;
        if state != [0, 0x41504631] {
            return Err(format!("AFFINE_PACKED_PROGRAM_VALIDATION:{state:?}"));
        }
        let output = Buffer::new(host.output_bytes().map_err(str::to_owned)?, device)?;
        let error = Buffer::new(4, device)?;
        Ok(Self {
            host,
            program,
            status,
            route: functions.route,
            route_launches: Cell::new(0),
            prefix_launches: Cell::new(0),
            prefix_bytes,
            archive_output,
            rolling_history_proof,
            functions,
            _arrays: arrays,
            output,
            error,
            decode_readback_ns: Cell::new(0),
            decode_chunks: Cell::new(0),
            decode_payload_bytes: Cell::new(0),
        })
    }
    pub(super) fn dispatch(
        &self,
        args: RouteArgs,
        scratch: *mut c_void,
        bytes: usize,
        max_rows: u32,
        stream: *mut c_void,
        padded:bool,
    ) -> Result<()> {
        if self.prefix_bytes!=0 {
            let route=(if padded{self.functions.prefix_padded}else{self.functions.prefix})
                .ok_or("AFFINE_PACKED_PREFIX_ABI_MISSING")?;
            crate::generic_native::checked!(mgbfs_segmented_compact_affine_packed_prefix_route_v1, unsafe {
                route(args,scratch,bytes,max_rows,self.prefix_bytes,stream)
            })?;
        }else{
            let route=if padded{self.functions.padded.ok_or("AFFINE_PACKED_WIDE_PAYLOAD_ABI_MISSING")?}else{self.route};
            crate::generic_native::checked!(mgbfs_segmented_compact_affine_packed_route_v1, unsafe {
                route(args, scratch, bytes, max_rows, stream)
            })?;
        }
        self.route_launches
            .set(self.route_launches.get().saturating_add(1));
        if self.prefix_bytes!=0{
            self.prefix_launches.set(self.prefix_launches.get().saturating_add(1));
        }
        Ok(())
    }
    pub(super) fn decode(
        &self,
        input: *const u8,
        stride: u64,
        begin: u64,
        count: u32,
        stream: *mut c_void,
    ) -> Result<Vec<Vec<i64>>> {
        let mut result = Vec::with_capacity(count as usize);
        let mut done = 0u32;
        let width = self.host.output_elements as usize;
        let chunk_rows = self.host.output_chunk_rows().map_err(str::to_owned)? as u32;
        while done < count {
            let rows = (count - done).min(chunk_rows);
            let values_count = width
                .checked_mul(rows as usize)
                .ok_or("AFFINE_PACKED_OUTPUT_RANGE")?;
            let payload_bytes = values_count
                .checked_mul(size_of::<i64>())
                .ok_or("AFFINE_PACKED_OUTPUT_RANGE")?;
            let readback = std::time::Instant::now();
            crate::generic_native::checked!(cudaMemsetAsync, unsafe {
                cudaMemsetAsync(self.error.ptr, 0, 4, stream)
            })?;
            let args = DecodeArgs {
                program: self.program,
                program_status: self.status.ptr.cast(),
                input,
                input_stride: stride,
                input_begin: begin
                    .checked_add(u64::from(done))
                    .ok_or("AFFINE_PACKED_OUTPUT_RANGE")?,
                output: self.output.ptr.cast(),
                output_stride: u64::from(rows),
                count: rows,
                reserved: 0,
                error: self.error.ptr.cast(),
            };
            crate::generic_native::checked!(mgbfs_segmented_affine_packed_decode_v1, unsafe {
                (self.functions.decode)(args, 1024, stream)
            })?;
            crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                cudaStreamSynchronize(stream)
            })?;
            let mut failed = 0u32;
            crate::generic_native::checked!(cudaMemcpy, unsafe {
                cudaMemcpy((&mut failed as *mut u32).cast(), self.error.ptr, 4, 2)
            })?;
            if failed != 0 {
                return Err(format!("AFFINE_PACKED_OUTPUT_VALIDATION:{failed}"));
            }
            // The existing kernel keeps coalesced SoA columns. A tight stride
            // makes the entire bounded slab one payload transfer, not one
            // synchronous driver call per original coordinate.
            let mut values = vec![0i64; values_count];
            crate::generic_native::checked!(cudaMemcpy, unsafe {
                cudaMemcpy(
                    values.as_mut_ptr().cast(),
                    self.output.ptr,
                    payload_bytes,
                    2,
                )
            })?;
            self.decode_readback_ns.set(
                self.decode_readback_ns
                    .get()
                    .saturating_add(readback.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64),
            );
            self.decode_chunks
                .set(self.decode_chunks.get().saturating_add(1));
            self.decode_payload_bytes.set(
                self.decode_payload_bytes
                    .get()
                    .saturating_add(payload_bytes as u64),
            );
            let mut states = vec![vec![0i64; width]; rows as usize];
            for (element, column) in values.chunks_exact(rows as usize).enumerate() {
                for (state, &value) in states.iter_mut().zip(column) {
                    state[element] = value;
                }
            }
            result.extend(states);
            done += rows;
        }
        Ok(result)
    }
    pub(super) fn decode_stats(&self) -> [u64; 3] {
        [
            self.decode_readback_ns.get(),
            self.decode_chunks.get(),
            self.decode_payload_bytes.get(),
        ]
    }
    pub(super) fn execution(&self) -> serde_json::Value {
        let mut result=serde_json::json!({"generation":"cuda-packed-affine-delta-rows-v1","equality":"all-key-bytes",
            "state_bytes":1,"elements":self.host.key_bytes,"source_elements":self.host.output_elements,
            "original_output":"gpu-original-i64-v1","program_digest":self.host.digest,
            "archive_output":self.archive_output.then_some("gpu-original-i64-v1"),
            "rolling_history_proof":self.rolling_history_proof,
            "variable_ideal_key":self.program.abi_version>=3,
            "packed_future_membership_supported":if self.program.abi_version>=3{crate::segmented_strategy::packed_ideal_future_history_abi_ready()}else{crate::segmented_strategy::packed_future_history_abi_ready()},
            "original_generators":self.host.original_generator_count,
            "route_launches":self.route_launches.get(),
            "shared_hash_prefix_abi":self.functions.prefix.is_some()&&self.functions.prefix_padded.is_some(),
            "shared_hash_prefix_selected":self.prefix_bytes!=0,
            "shared_hash_prefix_launches":self.prefix_launches.get()});
        if let Some(p)=self.host.prefix_reuse(){
            result["shared_hash_prefix_geometry"]=serde_json::json!({
                "scope":"STRUCTURAL_WORK_ONLY","key_bytes":p.key_bytes,"prefix_bytes":p.prefix_bytes,
                "reused_hash_bytes_per_parent":p.reused_hash_bytes,
                "nonzero_prefix_labels":p.nonzero_prefix_labels,
                "scratch_read_write_bytes_per_parent":p.shared_scratch_bytes,
                "structural_eligible":p.eligible});
        }
        if self.host.sparse_rows {
            result["transition_layout"]="sparse-changed-delta-rows-v2".into();
            result["transition_rows"]=self.host.transition_bias.len().into();
        }
        if let Some(labels)=&self.host.route_labels {result["route_labels"]=serde_json::json!(labels);}
        if self.host.key_bytes>24{result["route_payload"]="separate-exact-byte-soa-v1".into();result["route_payload_bytes"]=self.host.key_bytes.into();}
        result
    }
}
