//! Exact byte coordinates for segmented hash. No scalar hull rank is required.
use super::{addmul, layout, AffineCoordinates, Physical, MAX_PROGRAM, MAX_WIDTH};
use mgbfs_core::graph_definition::GraphDefinitionV2;
#[path="rooted_sparse_packed.rs"]
mod rooted_sparse;

// A packed record stores at most 24 bytes inline. The exact key
// itself is a finite-ring digit word; the separately allocated payload
// is bounded by the existing affine coordinate rank and u32 digits.
pub(crate) const MAX_KEY_BYTES: usize = MAX_WIDTH * std::mem::size_of::<u32>();
// The historical Dense tagged limit does not constrain sparse v1 arrays.
// Larger sparse programs still require known host headroom and ordinary
// live native device admission. Keep the old limit for unknown host resources.
const LEGACY_PROGRAM_BYTES: u64 = (MAX_PROGRAM * 8) as u64;
const HOST_STORAGE_REFUSAL: &str = "AFFINE_PACKED_PROGRAM_HOST_MEMORY";
const HOST_STORAGE_UNVERIFIED: &str = "AFFINE_PACKED_PROGRAM_HOST_MEMORY_UNVERIFIED";

fn live_program_headroom() -> Option<u64> {
    #[cfg(target_os = "linux")]
    { crate::future_host_memory::live_headroom() }
    #[cfg(not(target_os = "linux"))]
    { None }
}

#[derive(Clone, Copy)]
enum OutputTable<'a> {
    None,
    Alphabet(&'a [i64]),
    Phase { axis: usize, at: usize, count: u32 },
    Constant(i64),
}
impl OutputTable<'_> {
    fn len(self) -> usize {
        match self {
            Self::None => 0, Self::Alphabet(symbols) => symbols.len(),
            Self::Phase { count, .. } => count as usize, Self::Constant(_) => 1,
        }
    }
    fn allocation_entries(self, position: usize) -> Result<usize, &'static str> {
        match self {
            Self::None => Ok(0),
            Self::Alphabet(symbols) => Ok(if position==0 {symbols.len()} else {0}),
            // All rows of one certified period-p phase are views of the
            // same p + (p-1) consecutive symbols. Repeated seed cycles
            // share the same views; the original physical inverse is kept.
            Self::Phase { at: 0, count, .. } => phase_table_length(count),
            Self::Phase { .. } => Ok(0),
            Self::Constant(_) => Ok(1),
        }
    }
    fn offset(self, target: &mut Vec<i64>) -> Result<u64, &'static str> {
        match self {
            Self::None => Ok(u64::MAX),
            Self::Alphabet(_) => Ok(0),
            Self::Phase { axis, at, count, .. } => {
                let offset=axis.checked_mul(phase_table_length(count)?)
                    .and_then(|base|base.checked_add(at % count as usize))
                    .ok_or("AFFINE_PACKED_PROGRAM_LIMIT")?;
                Ok(offset as u64)
            },
            Self::Constant(value) => {
                let offset=target.len() as u64;
                target.push(value);
                Ok(offset)
            }
        }
    }
}

fn phase_table_length(count: u32) -> Result<usize, &'static str> {
    (count as usize).checked_mul(2).and_then(|v|v.checked_sub(1))
        .ok_or("AFFINE_PACKED_PROGRAM_LIMIT")
}

#[derive(Clone, Copy)]
enum OutputForm<'a> {
    Direct(Option<usize>),
    Structural(&'a [(usize, u32)], u32),
}
impl OutputForm<'_> {
    fn bias(self, coordinates: &AffineCoordinates) -> u32 {
        match self {
            Self::Direct(axis) => axis.map_or(0, |i| coordinates.origin[i]),
            Self::Structural(row, constant) => row.iter().fold(constant, |sum, &(axis, value)|
                addmul(sum, value, coordinates.origin[axis], coordinates.prime)),
        }
    }
    fn coefficient(self, vector: &[u32], prime: u32) -> u32 {
        match self {
            Self::Direct(axis) => axis.map_or(0, |i| vector[i]),
            Self::Structural(row, _) => row.iter().fold(0, |sum, &(axis, value)|
                addmul(sum, value, vector[axis], prime)),
        }
    }
}

fn physical_output(coordinates: &AffineCoordinates, position: usize)
    -> Result<(OutputForm<'_>, OutputTable<'_>), &'static str> {
    let direct = OutputForm::Direct(Some(position));
    Ok(match &coordinates.physical {
        Physical::Canonical | Physical::Residue => (direct, OutputTable::None),
        Physical::ResidueSpan | Physical::Quadratic(_) => return Err("BITMAP_MATRIX_RESIDUE_REQUIRES_DIRECT_PUSH"),
        Physical::Alphabet(symbols) => (direct, OutputTable::Alphabet(symbols)),
        Physical::Structural(model) => {
            let (row, constant) = model.inverse_row(position);
            (OutputForm::Structural(row, constant), OutputTable::None)
        },
        Physical::Phases { start, components } => {
            if let Some((axis, (positions, phase))) = components.iter().enumerate()
                .find(|(_, (positions, _))| positions.contains(&(position as u32))) {
                let at = positions.iter().position(|&i| i as usize == position).unwrap();
                if u64::from(coordinates.prime) != phase.size() || at >= phase.seed().len()
                    || phase.seed().len() < coordinates.prime as usize {
                    return Err("BITMAP_RANK_RANGE");
                }
                (OutputForm::Direct(Some(axis)), OutputTable::Phase { axis, at, count: coordinates.prime })
            } else { (OutputForm::Direct(None), OutputTable::Constant(start[position])) }
        },
    })
}

fn delta_coefficient(value: u32, prime: u32, diagonal: bool) -> u32 {
    // No intermediate value + prime overflow at the u32 modulus boundary.
    if !diagonal { value } else if value == 0 { prime - 1 } else { value - 1 }
}

#[derive(Debug, Clone, Copy)]
struct ProgramShape { transition_rows: usize, transition_nnz: usize, changed_rows:usize, generators:usize, sparse_rows:bool,
    outputs: usize, decode_nnz: usize, table_entries: usize }
impl ProgramShape {
    fn compile(coordinates: &AffineCoordinates, outputs: usize, labels:&[usize]) -> Result<Self, &'static str> {
        let generators = labels.len();
        if generators == 0 || generators >= 0x7fffffff || outputs == 0 || outputs > u32::MAX as usize {
            return Err("AFFINE_PACKED_PROGRAM_LIMIT");
        }
        let r = coordinates.basis.len();
        let mut shape = Self { transition_rows: generators.checked_mul(r).ok_or("AFFINE_PACKED_PROGRAM_LIMIT")?,
            transition_nnz: 0, changed_rows:0, generators, sparse_rows:false, outputs, decode_nnz: 0, table_entries: 0 };
        for &label in labels {
            let map=&coordinates.move_linear[label];
            for (i,row) in map.iter().enumerate() {
                let count = row.iter().enumerate().filter(|&(j,&v)| delta_coefficient(v, coordinates.prime, i==j)!=0).count();
                shape.transition_nnz = shape.transition_nnz.checked_add(count).ok_or("AFFINE_PACKED_PROGRAM_LIMIT")?;
                if count!=0 || coordinates.move_deltas[label][i]!=0 {
                    shape.changed_rows=shape.changed_rows.checked_add(1).ok_or("AFFINE_PACKED_PROGRAM_LIMIT")?;
                }
            }
        }
        for position in 0..outputs {
            let (form, table) = physical_output(coordinates, position)?;
            let count = coordinates.basis.iter().filter(|vector| form.coefficient(vector,coordinates.prime)!=0).count();
            shape.decode_nnz = shape.decode_nnz.checked_add(count).ok_or("AFFINE_PACKED_PROGRAM_LIMIT")?;
            shape.table_entries = shape.table_entries.checked_add(table.allocation_entries(position)?).ok_or("AFFINE_PACKED_PROGRAM_LIMIT")?;
        }
        Ok(shape)
    }
    fn arrays(self) -> Result<[(usize,usize);11], &'static str> {
        let rows=if self.sparse_rows{self.changed_rows}else{self.transition_rows};
        let offsets=rows.checked_add(1).and_then(|v|if self.sparse_rows{v.checked_add(self.generators)?.checked_add(1)}else{Some(v)})
            .ok_or("AFFINE_PACKED_PROGRAM_LIMIT")?;
        let columns=self.transition_nnz.checked_add(if self.sparse_rows{rows}else{0}).ok_or("AFFINE_PACKED_PROGRAM_LIMIT")?;
        Ok([(offsets,8),(columns,4),(self.transition_nnz,4),(rows,4),
            (self.outputs.checked_add(1).ok_or("AFFINE_PACKED_PROGRAM_LIMIT")?,8),
            (self.decode_nnz,4),(self.decode_nnz,4),(self.outputs,4),
            (self.outputs,8),(self.outputs,4),(self.table_entries,8)])
    }
    fn bytes(self) -> Result<u64,&'static str> {
        let mut bytes=160usize;
        for (length,width) in self.arrays()? {
            let array_bytes=length.max(1).checked_mul(width).ok_or("AFFINE_PACKED_PROGRAM_LIMIT")?;
            if array_bytes > isize::MAX as usize { return Err("AFFINE_PACKED_PROGRAM_LIMIT"); }
            bytes=bytes.checked_add(array_bytes).ok_or("AFFINE_PACKED_PROGRAM_LIMIT")?;
        }
        Ok(bytes as u64)
    }
}

fn reserved<T>(length: usize) -> Result<Vec<T>, &'static str> {
    let mut out=Vec::new();
    out.try_reserve_exact(length).map_err(|_| HOST_STORAGE_REFUSAL)?;
    Ok(out)
}

// Explicit new host payloads: arrays, two Value trees (certificate and
// canonical-digest copy), and the serialized digest input. Numeric JSON
// uses at most 20 decimal bytes plus delimiters per node. Labels can escape
// to six bytes per input byte and are present in both Value trees as well.
// This is a conservative payload screen, not a promise about allocator
// overhead or concurrent allocations. All program arrays reserve fallibly.
fn extended_host_payload(shape: ProgramShape, c: &AffineCoordinates, graph: &GraphDefinitionV2,
    metadata: usize, symbols: usize) -> Result<u64, &'static str> {
    let g=c.move_linear.len() as u128; let r=c.basis.len() as u128;
    let a=c.origin.len() as u128;
    let fields = ["schema","prime","rank_digits","digit_bits","key_bytes","original_elements",
        "adapter","origin","pivot_columns","basis","move_linear","move_deltas","original_generators",
        "packing","full_reachable_orbit_certified","domain_kind","source_graph_digest","source_metadata",
        "source_symbols","program_digest"];
    let nodes = 1 + fields.len() as u128 + a + r + r*(a+1) + g*(r*(r+1)+1) + g*(r+1) +
        graph.generator_names.len() as u128 + metadata as u128 + symbols as u128;
    let label_bytes: u128=graph.generator_names.iter().map(|s|s.len() as u128).sum();
    let fixed_text = fields.iter().map(|s|s.len() as u128).sum::<u128>()
        + c.adapter().len() as u128 + "le-bitstring-bytes-v1".len() as u128
        + "invariant-affine-hull".len().max("closed-modular-box".len()) as u128 + 2*64;
    let bytes=u128::from(shape.bytes()?) + nodes * (2*std::mem::size_of::<serde_json::Value>() as u128+22)
        + (label_bytes+fixed_text)*8 + metadata as u128*4 + symbols as u128*8;
    u64::try_from(bytes).map_err(|_| HOST_STORAGE_REFUSAL)
}

#[derive(Clone, Debug)]
pub(crate) struct PackedAffine {
    pub(crate) coordinates: Option<AffineCoordinates>,
    pub(crate) prime:u32,
    pub(crate) rank_digits:usize,
    pub(crate) original_generator_count:usize,
    pub(crate) route_labels: Option<Vec<usize>>,
    pub(crate) digit_bits: u32,
    pub(crate) key_layout: Option<Vec<u64>>,
    pub(crate) key_bytes: u32,
    pub(crate) output_elements: u32,
    pub(crate) sparse_rows: bool,
    pub(crate) transition_offsets: Vec<u64>,
    pub(crate) transition_columns: Vec<u32>,
    pub(crate) transition_coefficients: Vec<u32>,
    pub(crate) transition_bias: Vec<u32>,
    pub(crate) decode_offsets: Vec<u64>,
    pub(crate) decode_columns: Vec<u32>,
    pub(crate) decode_coefficients: Vec<u32>,
    pub(crate) decode_bias: Vec<u32>,
    pub(crate) table_offsets: Vec<u64>,
    pub(crate) table_lengths: Vec<u32>,
    pub(crate) tables: Vec<i64>,
    pub(crate) receipt: serde_json::Value,
    pub(crate) digest: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PackedPrefixReuse {
    pub(crate) key_bytes:u64,
    pub(crate) prefix_bytes:u32,
    pub(crate) reused_hash_bytes:u64,
    pub(crate) nonzero_prefix_labels:u64,
    pub(crate) shared_scratch_bytes:u64,
    pub(crate) eligible:bool,
}
pub(crate) struct IdealDeviceArrays {
    pub(crate) offsets:Vec<u64>,
    pub(crate) coefficients:Vec<u32>,
    pub(crate) bias:Vec<u32>,
    pub(crate) decode:Vec<u32>,
}

impl PackedAffine {
    pub(crate) fn requested() -> Result<Option<String>, &'static str> {
        match std::env::var("MGBFS_SEGMENT_AFFINE_PACKED") {
            Err(std::env::VarError::NotPresent) => Ok(None),
            Ok(value) if value == "0" => Ok(None),
            Ok(value)
                if matches!(
                    value.as_str(),
                    "matrix" | "cyclic" | "permutation" | "matrix-structural" | "matrix-residue" | "matrix-rooted-sparse" | "matrix-rooted-synchrony" | "matrix-rooted-ideal" | "matrix-rooted-synchrony-ideal"
                ) =>
            {
                Ok(Some(value))
            }
            _ => Err("AFFINE_PACKED_ADAPTER_INVALID"),
        }
    }
    pub(crate) fn from_env(graph: &GraphDefinitionV2) -> Result<Option<Self>, &'static str> {
        let Some(adapter) = Self::requested()? else {
            if std::env::var("MGBFS_SEGMENT_AFFINE_SPARSE_ROWS").as_deref()==Ok("1"){
                return Err("AFFINE_PACKED_SPARSE_ROWS_WITHOUT_ADAPTER");
            }
            return Ok(None);
        };
        let sparse=match std::env::var("MGBFS_SEGMENT_AFFINE_SPARSE_ROWS") {
            Err(std::env::VarError::NotPresent)=>false,
            Ok(v) if v=="0"=>false,
            Ok(v) if v=="1"=>true,
            _=>return Err("AFFINE_PACKED_SPARSE_ROWS_INVALID"),
        };
        if sparse && !crate::segmented_strategy::affine_packed_sparse_rows_abi_ready(){
            return Err("AFFINE_PACKED_SPARSE_ROWS_ABI_UNAVAILABLE");
        }
        if adapter.ends_with("-ideal")&&!crate::segmented_strategy::affine_packed_ideal_abi_ready(){return Err("AFFINE_PACKED_IDEAL_ABI_UNAVAILABLE");}
        let program = Self::compile_layout(graph, &adapter, std::env::var("MGBFS_SEGMENT_REDUCE_GENERATORS").as_deref()==Ok("1"),sparse,live_program_headroom)?;
        match std::env::var("MGBFS_SEGMENT_AFFINE_PACKED_EXPECTED") {
            Ok(expected) if expected != program.digest => {
                return Err("AFFINE_PACKED_PROGRAM_IDENTITY")
            }
            Err(std::env::VarError::NotUnicode(_)) => return Err("AFFINE_PACKED_PROGRAM_IDENTITY"),
            _ => {}
        }
        Ok(Some(program))
    }
    pub(crate) fn compile(graph: &GraphDefinitionV2, adapter: &str) -> Result<Self, &'static str> {
        Self::compile_with_headroom(graph, adapter, live_program_headroom)
    }
    fn compile_with_headroom(graph: &GraphDefinitionV2, adapter: &str,
        headroom: impl FnOnce()->Option<u64>) -> Result<Self,&'static str> {
        Self::compile_mode(graph, adapter, false, headroom)
    }
    fn compile_mode(graph:&GraphDefinitionV2, adapter:&str, reduce:bool,
        headroom:impl FnOnce()->Option<u64>) -> Result<Self,&'static str> {
        Self::compile_layout(graph,adapter,reduce,false,headroom)
    }
    #[cfg(test)]
    pub(crate) fn compile_layout_for_test(graph:&GraphDefinitionV2,adapter:&str,reduce:bool,sparse:bool)->Result<Self,&'static str>{
        Self::compile_layout(graph,adapter,reduce,sparse,||None)
    }
    #[cfg(test)]
    pub(crate) fn compile_layout_with_headroom_for_test(graph:&GraphDefinitionV2,adapter:&str,reduce:bool,sparse:bool,headroom:u64)->Result<Self,&'static str>{
        Self::compile_layout(graph,adapter,reduce,sparse,||Some(headroom))
    }
    fn compile_layout(graph:&GraphDefinitionV2, adapter:&str, reduce:bool,sparse_requested:bool,
        headroom:impl FnOnce()->Option<u64>) -> Result<Self,&'static str> {
        if matches!(adapter,"matrix-rooted-sparse"|"matrix-rooted-synchrony"|"matrix-rooted-ideal"|"matrix-rooted-synchrony-ideal") {
            return rooted_sparse::compile(graph,reduce,sparse_requested,adapter.contains("synchrony"),adapter.ends_with("-ideal"),headroom);
        }
        let coordinates = if adapter == "matrix-residue" {
            AffineCoordinates::residue_coordinates(graph, false, true)?
        } else {
            AffineCoordinates::compile(graph, adapter)?
        };
        let r = coordinates.basis.len();
        if r>MAX_WIDTH{return Err("AFFINE_PACKED_RANK_DIGITS_LIMIT");}
        let p = coordinates.prime;
        let digit_bits = 32 - (p - 1).leading_zeros();
        let key_bytes = r
            .checked_mul(digit_bits as usize)
            .and_then(|v| v.checked_add(7))
            .map(|v| (v / 8).max(1))
            .ok_or("AFFINE_PACKED_KEY_BYTES_LIMIT")?;
        if key_bytes > MAX_KEY_BYTES {
            return Err("AFFINE_PACKED_KEY_BYTES_LIMIT");
        }
        // The invariant hull certificate preserves the original full
        // labelled action. Only state-layer traversal may omit identical
        // affine maps and self-loops; no edge multiplicities are reported.
        let mut labels=reserved(coordinates.move_linear.len())?;
        if reduce {
            let mut seen=std::collections::BTreeSet::new();
            for (label,(map,delta)) in coordinates.move_linear.iter().zip(&coordinates.move_deltas).enumerate() {
                let identity=delta.iter().all(|&v|v==0) && map.iter().enumerate().all(|(i,row)|
                    row.iter().enumerate().all(|(j,&v)|v==u32::from(i==j)));
                if !identity && seen.insert((map,delta)) {labels.push(label);}
            }
            // The native queue ABI requires one map even for a singleton.
            if labels.is_empty() {labels.push(0);}
        } else {labels.extend(0..coordinates.move_linear.len());}
        let full_shape=ProgramShape::compile(&coordinates,graph.start.len(),&labels)?;
        let full_bytes=full_shape.bytes()?;
        let shape=if sparse_requested {
            let candidate=ProgramShape{sparse_rows:true,..full_shape};
            if candidate.bytes()? >= full_bytes {return Err("AFFINE_PACKED_SPARSE_ROWS_NOT_SMALLER");}
            candidate
        }else{full_shape};
        let program_bytes=shape.bytes()?;
        let (source_symbols, source_metadata, _) = coordinates.source_device_layout(None);
        // The dense semantic certificate is unchanged; compact device rows
        // must not bypass the previous conservative host proof allowance.
        if full_bytes > LEGACY_PROGRAM_BYTES {
            let required=extended_host_payload(full_shape,&coordinates,graph,source_metadata.len(),source_symbols.len())?;
            let available=headroom().ok_or(HOST_STORAGE_UNVERIFIED)?;
            if required>available {return Err(HOST_STORAGE_REFUSAL);}
        }
        let lens=shape.arrays()?;
        let mut out=Self {
            original_generator_count:coordinates.move_linear.len(),prime:p,rank_digits:r,
            coordinates:Some(coordinates),route_labels:None,digit_bits,key_layout:None,key_bytes:key_bytes as u32,output_elements:shape.outputs as u32,sparse_rows:shape.sparse_rows,
            transition_offsets:reserved(lens[0].0)?,transition_columns:reserved(lens[1].0)?,
            transition_coefficients:reserved(lens[2].0)?,transition_bias:reserved(lens[3].0)?,
            decode_offsets:reserved(lens[4].0)?,decode_columns:reserved(lens[5].0)?,
            decode_coefficients:reserved(lens[6].0)?,decode_bias:reserved(lens[7].0)?,
            table_offsets:reserved(lens[8].0)?,table_lengths:reserved(lens[9].0)?,tables:reserved(lens[10].0)?,
            receipt:serde_json::Value::Null,digest:String::new(),
        };
        let coordinates=out.coordinates.as_ref().unwrap();
        if shape.sparse_rows {
            out.transition_offsets.resize(labels.len()+1,0);
            out.transition_columns.resize(shape.changed_rows,0);
        }
        out.transition_offsets.push(0);
        for (g,&label) in labels.iter().enumerate() {
            let map=&coordinates.move_linear[label];
            let delta=&coordinates.move_deltas[label];
            for (i,row) in map.iter().enumerate() {
                let before=out.transition_coefficients.len();
                for (j,&coefficient) in row.iter().enumerate() {
                    let value=delta_coefficient(coefficient,p,i==j);
                    if value!=0 { out.transition_columns.push(j as u32);out.transition_coefficients.push(value); }
                }
                if shape.sparse_rows {
                    if before==out.transition_coefficients.len() && delta[i]==0 {continue;}
                    out.transition_columns[out.transition_bias.len()]=i as u32;
                }
                out.transition_bias.push(delta[i]);
                out.transition_offsets.push(out.transition_coefficients.len() as u64);
            }
            if shape.sparse_rows {out.transition_offsets[g+1]=out.transition_bias.len() as u64;}
        }
        // The device table ABI already permits shared/overlapping ranges.
        // Materialize each underlying sequence once, not every output row.
        match &coordinates.physical {
            Physical::Alphabet(symbols) => out.tables.extend_from_slice(symbols),
            Physical::Phases { components, .. } => {
                for (_,phase) in components {
                    let period=p as usize;
                    out.tables.extend_from_slice(&phase.seed()[..period]);
                    out.tables.extend_from_slice(&phase.seed()[..period-1]);
                }
            },
            _ => {}
        }
        out.decode_offsets.push(0);
        for position in 0..shape.outputs {
            let (form,table)=physical_output(coordinates,position)?;
            out.decode_bias.push(form.bias(coordinates));
            for (digit,vector) in coordinates.basis.iter().enumerate() {
                let coefficient=form.coefficient(vector,p);
                if coefficient!=0 {out.decode_columns.push(digit as u32);out.decode_coefficients.push(coefficient);}
            }
            out.decode_offsets.push(out.decode_columns.len() as u64);
            let length=table.len();
            out.table_offsets.push(table.offset(&mut out.tables)?);
            out.table_lengths.push(u32::try_from(length).map_err(|_| "AFFINE_PACKED_PROGRAM_LIMIT")?);
        }
        if out.program_bytes()? != program_bytes {return Err("AFFINE_PACKED_PROGRAM_GEOMETRY");}
        let graph_digest = graph
            .semantic_digest()
            .map_err(|_| "AFFINE_PACKED_GRAPH_DIGEST")?
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        out.receipt = serde_json::json!({"schema":1,"prime":p,"rank_digits":r,
            "digit_bits":digit_bits,"key_bytes":key_bytes,"original_elements":graph.start.len(),
            "adapter":coordinates.adapter(),"origin":coordinates.origin,
            "pivot_columns":coordinates.pivot_columns,"basis":coordinates.basis,
            "move_linear":coordinates.move_linear,"move_deltas":coordinates.move_deltas,
            "original_generators":graph.generator_names,"packing":"le-bitstring-bytes-v1",
            "full_reachable_orbit_certified":coordinates.full_orbit(),
            "domain_kind":if adapter == "matrix-residue" { "closed-modular-box" } else { "invariant-affine-hull" },"source_graph_digest":graph_digest,
            "source_metadata":source_metadata,"source_symbols":source_symbols});
        out.digest = layout::canonical_digest(&out.receipt);
        out.receipt["program_digest"] = out.digest.clone().into();
        if labels.len()!=coordinates.move_linear.len() {out.route_labels=Some(labels);}
        Ok(out)
    }
    /// Exact homogeneous delta CSR row of a verified worker program.
    /// Missing sparse rows are identity rows, i.e. zero delta.
    pub(crate) fn delta_row(&self,g:usize,i:usize)->(u32,&[u32],&[u32]){
        let (a,offset,col)=if self.sparse_rows{
            let lo=self.transition_offsets[g] as usize;let hi=self.transition_offsets[g+1] as usize;
            match self.transition_columns[lo..hi].binary_search(&(i as u32)){
                Ok(at)=>(lo+at,self.route_generators() as usize+1,self.transition_bias.len()),
                Err(_)=>return (0,&[],&[]),
            }
        }else{(g*self.rank_digits+i,0,0)};
        let lo=self.transition_offsets[offset+a] as usize;let hi=self.transition_offsets[offset+a+1] as usize;
        (self.transition_bias[a],&self.transition_columns[col+lo..col+hi],&self.transition_coefficients[lo..hi])
    }
    pub(crate) fn route_generators(&self)->u32 {
        self.route_labels.as_ref().map_or(self.original_generator_count,Vec::len) as u32
    }
    /// Exact complete-label prefix work from the immutable sparse program.
    /// The existing validate->prepare->sort scratch can hold M prefixes
    /// per parent iff maximum first-change byte M<=G. Require fewer logical
    /// parent+scratch bytes, compared with the existing overlay arm.
    pub(crate) fn prefix_reuse(&self)->Option<PackedPrefixReuse>{
        let g=self.route_generators() as usize;
        let e=u64::from(self.key_bytes);
        let width=u64::from(self.digit_bits);
        let rank=self.rank_digits as u64;
        let rows=self.transition_bias.len() as u64;
        if !self.sparse_rows||g==0||width==0||rank==0||e==0
           ||self.transition_offsets.len()<g+1{return None;}
        let used=self.key_layout.as_ref().map_or(rank*width,|v|v.last().copied().unwrap_or(0)>>32);
        if used==0{return None;}
        // Mirror the existing CUDA overlay's conservative work gate.
        let ideal=self.key_layout.is_some();
        let low=width&width.wrapping_neg();
        let offset=if ideal{7}else{8-low.min(8)};
        let max_cover=(width+offset+7)/8;
        let min_digits=if ideal{((e-1)*8+width)/width}else{rank};
        if rows!=0&&rows*max_cover>=min_digits*g as u64{return None;}
        let mut sum=0u64;let mut nonzero=0u64;let mut maximum=0u64;
        for label in 0..g{
            let a=*self.transition_offsets.get(label)? as usize;
            let b=*self.transition_offsets.get(label+1)? as usize;
            if a>b||b>rows as usize{return None;}
            let f=if a==b{e}else{
                let digit=*self.transition_columns.get(a)? as usize;
                if digit>=self.rank_digits{return None;}
                let bit=match &self.key_layout{Some(v)=>*v.get(digit)?>>32,None=>digit as u64*width};
                (bit/8).min(e)
            };
            sum+=f;nonzero+=u64::from(f!=0);maximum=maximum.max(f);
        }
        // Each prefix word is written once and read once per nonzero
        // label. Existing overlay reads every unaffected stored byte.
        // Canonical zero-only keys excluded above.
        let scratch=8*(maximum+nonzero);
        Some(PackedPrefixReuse{key_bytes:e,prefix_bytes:maximum as u32,reused_hash_bytes:sum,
             nonzero_prefix_labels:nonzero,shared_scratch_bytes:scratch,
             eligible:maximum<=g as u64&&sum>maximum+scratch})
    }
    pub(crate) fn program_bytes(&self) -> Result<u64, &'static str> {
        let mut bytes = 152usize + 8 + self.key_layout.as_ref().map_or(0,|v|v.len()*8);
        for (length, width) in [
            (self.transition_offsets.len(), 8),
            (self.transition_columns.len(), 4),
            (self.transition_coefficients.len(), 4),
            (self.transition_bias.len(), 4),
            (self.decode_offsets.len(), 8),
            (self.decode_columns.len(), 4),
            (self.decode_coefficients.len(), 4),
            (self.decode_bias.len(), 4),
            (self.table_offsets.len(), 8),
            (self.table_lengths.len(), 4),
            (self.tables.len(), 8),
        ] {
            bytes = bytes
                .checked_add(
                    length
                        .max(1)
                        .checked_mul(width)
                        .ok_or("AFFINE_PACKED_PROGRAM_LIMIT")?,
                )
                .ok_or("AFFINE_PACKED_PROGRAM_LIMIT")?;
        }
        Ok(bytes as u64)
    }
    pub(crate) fn inverse_linear(map:&[Vec<u32>],modulus:u32,proceed:&impl Fn()->bool)
        -> Result<Option<Vec<Vec<u32>>>,()> {
        super::inverse_history::inverse_with(map,modulus,proceed)
    }

    /// The packed state is injective on the invariant represented hull.
    /// Inverse-labelled affine maps therefore prove each reachable edge
    /// reversible, even if the original ambient matrix is singular.
    pub(crate) fn rolling_history_proof(&self, graph:&GraphDefinitionV2)
        -> mgbfs_core::Result<Option<&'static str>> {
        use mgbfs_core::graph_definition::GraphAction;
        // The direct permutation inverse lookup is inexpensive and already
        // establishes closure on the whole physical state space.
        let permutation=matches!(&graph.action,GraphAction::Permutation{..});
        if permutation && graph.inverse_closed()? {return Ok(Some("physical-inverse-closed"));}
        let Some(c)=self.coordinates.as_ref() else {return Ok(None);};
        match super::inverse_history::inverse_closed(&c.move_linear,
            &c.move_deltas,c.basis.len(),c.prime) {
            Some(true)=>Ok(Some("packed-affine-hull-inverse-closed-v1")),
            Some(false)=>Ok(None),
            // Resource/shape uncertainty is not a negative proof. Retain
            // the original independently valid physical closure route.
            None if !permutation && graph.inverse_closed()?=>Ok(Some("physical-inverse-closed")),
            None=>Ok(None),
        }
    }

    pub(crate) fn output_chunk_rows(&self) -> Result<usize, &'static str> {
        let row_bytes=(self.output_elements as usize).checked_mul(8)
            .filter(|&bytes|bytes!=0).ok_or("AFFINE_PACKED_OUTPUT_RANGE")?;
        // Exactly the decoder's existing archive slab contract. The
        // backing GPU buffer need not reserve rows never decoded at once.
        Ok((crate::generic_memory::STATE_ARCHIVE_CHUNK_BYTES/row_bytes).clamp(1,1024))
    }
    pub(crate) fn output_bytes(&self) -> Result<usize,&'static str> {
        (self.output_elements as usize).checked_mul(8)
            .and_then(|bytes|bytes.checked_mul(self.output_chunk_rows().ok()?))
            .ok_or("AFFINE_PACKED_OUTPUT_RANGE")
    }
    pub(crate) fn generator_bytes(&self) -> Result<u64, &'static str> {
        // Charge immutable arrays and the same bounded GPU output that
        // Device::decode uses, including terminal samples in count mode.
        self.program_bytes()?
            .checked_add(self.output_bytes()? as u64)
            .and_then(|bytes|bytes.checked_add(8))
            .ok_or("AFFINE_PACKED_PROGRAM_LIMIT")
    }
    pub(crate) fn seed(&self) -> Vec<u8> {
        vec![0; self.key_bytes as usize]
    }
    /// Lower the already certified residue CSR to ordinal arithmetic,
    /// without changing the host semantic program used by proofs.
    pub(crate) fn ideal_device_arrays(&self)->Result<Option<IdealDeviceArrays>,&'static str>{
        let Some(layout)=&self.key_layout else{return Ok(None);};
        if layout.len()!=self.rank_digits+1||layout.first().map_or(true,|v|v>>32!=0)
            ||layout.last().map_or(true,|v|*v as u32!=0){return Err("AFFINE_PACKED_IDEAL_SHAPE");}
        let mut divisors=reserved::<u32>(self.rank_digits)?;
        for i in 0..self.rank_digits{
            let modulus=layout[i]as u32;
            if modulus==0||self.prime%modulus!=0
                ||(layout[i]>>32)+u64::from(32-(modulus-1).leading_zeros())!=layout[i+1]>>32{
                return Err("AFFINE_PACKED_IDEAL_SHAPE");}
            divisors.push(self.prime/modulus);
        }
        let bits=(layout[self.rank_digits]>>32)as usize;
        if ((bits+7)/8).max(1)!=self.key_bytes as usize{return Err("AFFINE_PACKED_IDEAL_SHAPE");}
        let mut out=IdealDeviceArrays{
            offsets:reserved(layout.len()+self.transition_offsets.len())?,
            coefficients:reserved(self.transition_coefficients.len())?,
            bias:reserved(self.transition_bias.len())?,
            decode:reserved(self.decode_coefficients.len())?};
        out.offsets.extend(layout);out.offsets.extend(&self.transition_offsets);
        let offbase=if self.sparse_rows{self.route_generators()as usize+1}else{0};
        let colbase=if self.sparse_rows{self.transition_bias.len()}else{0};
        for(row,&b)in self.transition_bias.iter().enumerate(){
            let i=if self.sparse_rows{self.transition_columns[row]as usize}else{row%self.rank_digits};
            let d=divisors[i];if b%d!=0{return Err("AFFINE_PACKED_IDEAL_CLOSURE");}
            out.bias.push(b/d);
            for k in self.transition_offsets[offbase+row]as usize..self.transition_offsets[offbase+row+1]as usize{
                let j=self.transition_columns[colbase+k]as usize;
                let v=(u64::from(self.transition_coefficients[k])*u64::from(divisors[j])%u64::from(self.prime))as u32;
                if v%d!=0{return Err("AFFINE_PACKED_IDEAL_CLOSURE");}
                out.coefficients.push(v/d);
            }
        }
        if out.coefficients.len()!=self.transition_coefficients.len(){return Err("AFFINE_PACKED_IDEAL_SHAPE");}
        for(&j,&a)in self.decode_columns.iter().zip(&self.decode_coefficients){
            out.decode.push((u64::from(a)*u64::from(divisors[j as usize])%u64::from(self.prime))as u32);
        }
        Ok(Some(out))
    }
    pub(crate) fn digit_geometry(&self,i:usize)->(usize,usize,u32){
        if let Some(layout)=&self.key_layout{
            let a=(layout[i]>>32) as usize;let b=(layout[i+1]>>32) as usize;
            (a,b-a,self.prime/(layout[i] as u32))
        }else{(i*self.digit_bits as usize,self.digit_bits as usize,1)}
    }
    pub(crate) fn pack(&self, digits: &[u32]) -> Result<Vec<u8>, &'static str> {
        if digits.len()!=self.rank_digits{return Err("AFFINE_PACKED_KEY_CANONICAL");}
        let mut key=self.seed();
        for(i,&digit)in digits.iter().enumerate(){
            let(at,bits,div)=self.digit_geometry(i);
            if digit>=self.prime||digit%div!=0{return Err("AFFINE_PACKED_KEY_CANONICAL");}
            let value=digit/div;
            for bit in 0..bits{let k=at+bit;key[k/8]|=(((value>>bit)&1)as u8)<<(k%8);}
        }
        Ok(key)
    }
    pub(crate) fn unpack(&self,key:&[u8])->Result<Vec<u32>,&'static str>{
        if key.len()!=self.key_bytes as usize{return Err("AFFINE_PACKED_KEY_CANONICAL");}
        let mut digits=vec![0u32;self.rank_digits];
        for(i,digit)in digits.iter_mut().enumerate(){
            let(at,bits,div)=self.digit_geometry(i);let mut value=0;
            for bit in 0..bits{let k=at+bit;value|=u32::from((key[k/8]>>(k%8))&1)<<bit;}
            if value>=self.prime/div{return Err("AFFINE_PACKED_KEY_CANONICAL");}
            *digit=value*div;
        }
        if self.pack(&digits)?!=key{return Err("AFFINE_PACKED_KEY_CANONICAL");}
        Ok(digits)
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use mgbfs_core::graph_definition::{GraphAction, MatrixGeneratorV2};
    // Independent readers of the actual CSR device program. These assertions
    // catch a correct host codec lowered to incorrect generation/output arrays.
    fn program_step(codec: &PackedAffine, label: usize, key: &[u8]) -> Vec<u8> {
        let digits = codec.unpack(key).unwrap();
        let rank = digits.len();
        let target = (0..rank)
            .map(|row| {
                let (at,offset_base,column_base)=if codec.sparse_rows{
                    let lo=codec.transition_offsets[label] as usize;
                    let hi=codec.transition_offsets[label+1] as usize;
                    let Some(index)=(lo..hi).find(|&i|codec.transition_columns[i] as usize==row) else{return digits[row];};
                    (index,codec.route_generators() as usize+1,codec.transition_bias.len())
                }else{(label*rank+row,0,0)};
                (codec.transition_offsets[offset_base+at]..codec.transition_offsets[offset_base+at + 1]).fold(
                    ((digits[row] as u64 + codec.transition_bias[at] as u64) % codec.prime as u64) as u32,
                    |sum, index| {
                        super::super::addmul(
                            sum,
                            codec.transition_coefficients[index as usize],
                            digits[codec.transition_columns[column_base+index as usize] as usize],
                            codec.prime,
                        )
                    },
                )
            })
            .collect::<Vec<_>>();
        codec.pack(&target).unwrap()
    }
    fn program_decode(codec: &PackedAffine, key: &[u8]) -> Vec<i64> {
        let digits = codec.unpack(key).unwrap();
        (0..codec.output_elements as usize)
            .map(|row| {
                let value = (codec.decode_offsets[row]..codec.decode_offsets[row + 1]).fold(
                    codec.decode_bias[row],
                    |sum, index| {
                        super::super::addmul(
                            sum,
                            codec.decode_coefficients[index as usize],
                            digits[codec.decode_columns[index as usize] as usize],
                            codec.prime,
                        )
                    },
                );
                if codec.table_lengths[row] == 0 {
                    i64::from(value)
                } else {
                    assert!(value < codec.table_lengths[row]);
                    codec.tables[codec.table_offsets[row] as usize + value as usize]
                }
            })
            .collect()
    }
    #[test]
    fn sparse_changed_row_codec_preserves_exact_labels_and_compact_geometry(){
        let r=12usize;let q=65537u32;let n=r+1;
        let generators=(0..r).map(|axis|MatrixGeneratorV2{
            matrix:(0..n).flat_map(|i|(0..n).map(move|j|i64::from(i==j||(i==axis&&j==r)))).collect(),
            modulo:q}).collect();
        let g=GraphDefinitionV2{schema:2,name:"translation chart".into(),start:(0..n).map(|i|i64::from(i==r)).collect(),
            generator_names:(0..r).map(|i|i.to_string()).collect(),expected_max_unique_states:None,
            action:GraphAction::Matrix{rows:n as u32,cols:1,generators}};
        let full=PackedAffine::compile_layout(&g,"matrix",false,false,||None).unwrap();
        let sparse=PackedAffine::compile_layout(&g,"matrix",false,true,||None).unwrap();
        assert_eq!(sparse.digest,full.digest);assert_eq!(sparse.receipt,full.receipt);
        assert_eq!(sparse.transition_bias.len(),r);assert_eq!(sparse.transition_columns.len(),r);
        assert_eq!(sparse.transition_offsets.len(),2*r+2);assert_eq!(sparse.transition_coefficients.len(),0);
        assert_eq!((full.program_bytes().unwrap(),sparse.program_bytes().unwrap()),(2328,892));
        for seed in 0..r {
            let digits=(0..r).map(|i|((i+seed)*3719%q as usize) as u32).collect::<Vec<_>>();
            let key=sparse.pack(&digits).unwrap();let physical=program_decode(&full,&key);
            for label in 0..r {
                let child=program_step(&sparse,label,&key);
                assert_eq!(child,program_step(&full,label,&key));
                assert_eq!(program_decode(&sparse,&child),g.successor(&physical,label).unwrap());
            }
        }
    }

    #[test]
    fn wide_packed_key_beyond_inline_record_preserves_every_physical_layer(){
        use std::collections::BTreeSet;
        // Independent coordinate reflections: full affine chart over a
        // high prime, but exactly 2^r reachable states. The key is 28
        // bytes, exceeding the inline record without changing semantics.
        let r=7usize;let q=2147483647u32;
        let matrices=(0..r).map(|axis|{
            let matrix=(0..r).flat_map(|i|(0..r).map(move |j|if i==j{if i==axis{-1}else{1}}else{0})).collect();
            MatrixGeneratorV2{matrix,modulo:q}
        }).collect();
        let g=GraphDefinitionV2{schema:2,name:"wide key reflections".into(),start:vec![1;r],
            generator_names:(0..r).map(|i|i.to_string()).collect(),expected_max_unique_states:Some(1<<r),
            action:GraphAction::Matrix{rows:r as u32,cols:1,generators:matrices}};
        let codec=PackedAffine::compile(&g,"matrix").unwrap();
        assert_eq!((codec.coordinates.as_ref().unwrap().basis.len(),codec.key_bytes),(r,28));
        let mut original=BTreeSet::from([g.start.clone()]);
        let mut physical_seen=original.clone();
        let mut frontier=BTreeSet::from([codec.seed()]);
        let mut seen=frontier.clone();
        while !original.is_empty(){
            assert_eq!(frontier.iter().map(|x|program_decode(&codec,x)).collect::<BTreeSet<_>>(),original);
            let mut next=BTreeSet::new();let mut physical_next=BTreeSet::new();
            for key in &frontier{
                let physical=program_decode(&codec,key);
                assert_eq!(codec.pack(&codec.coordinates.as_ref().unwrap().encode_digits(&physical).unwrap()).unwrap(),*key);
                for label in 0..r{
                    let target=program_step(&codec,label,key);
                    let want=g.successor(&physical,label).unwrap();
                    assert_eq!(program_decode(&codec,&target),want);
                    if seen.insert(target.clone()){next.insert(target);}
                }
            }
            for physical in &original{for label in 0..r{
                let want=g.successor(physical,label).unwrap();
                if physical_seen.insert(want.clone()){physical_next.insert(want);}
            }}
            frontier=next;original=physical_next;
        }
        assert!(frontier.is_empty());
        assert_eq!((seen.len(),physical_seen.len()),(1<<r,1<<r));
        let mut bad=codec.seed();*bad.last_mut().unwrap()|=128;
        assert!(codec.unpack(&bad).is_err());
    }
    #[test]
    fn compact_rooted_program_preserves_wide_exact_actions_with_unknown_headroom(){
        let n=129usize;let r=n-1;let q=2u32;
        let generators=(0..r).map(|axis|{
            let mut matrix=(0..n*n).map(|i|i64::from(i/n==i%n)).collect::<Vec<_>>();
            matrix[axis*n+n-1]=1;
            MatrixGeneratorV2{matrix,modulo:q}
        }).collect();
        let graph=GraphDefinitionV2{schema:2,name:"compact rooted witness".into(),
            start:(0..n).map(|i|i64::from(i==n-1)).collect(),
            generator_names:(0..r).map(|i|i.to_string()).collect(),expected_max_unique_states:None,
            action:GraphAction::Matrix{rows:n as u32,cols:1,generators}};
        let codec=PackedAffine::compile_layout(&graph,"matrix-rooted-sparse",false,true,||None).unwrap();
        assert!(codec.coordinates.is_none());assert_eq!(codec.receipt["schema"],2);
        assert_eq!(codec.rank_digits,r);assert_eq!(codec.key_bytes,16);
        let prefix=codec.prefix_reuse().unwrap();
        assert_eq!(prefix.reused_hash_bytes,960);
        assert!(!prefix.eligible); // hash reduction alone does not pay scratch
        for seed in 0..3 {
            let digits=(0..r).map(|i|((i+seed)%2) as u32).collect::<Vec<_>>();
            let key=codec.pack(&digits).unwrap();let physical=program_decode(&codec,&key);
            for label in 0..r{
                let child=program_step(&codec,label,&key);
                assert_eq!(program_decode(&codec,&child),graph.successor(&physical,label).unwrap());
            }
        }
        assert_eq!(PackedAffine::compile_layout(&graph,"matrix-residue",false,true,||None).err(),
            Some(HOST_STORAGE_UNVERIFIED));
    }

    #[test]
    fn phase_storage_preserves_wide_composite_sparse_wire_under_legacy_headroom(){
        let count=64usize;let n=count+2;let q=12u32;
        let identity=||(0..n*n).map(|i|i64::from(i/n==i%n)).collect::<Vec<_>>();
        let mut generators=Vec::new();
        for i in 0..count{
            let mut a=identity();let (u,v)=if i%2==0{(1,2)}else{(2,1)};
            a[i*n+count]=u;a[i*n+count+1]=v;
            generators.push(MatrixGeneratorV2{matrix:a,modulo:q});
            let mut a=identity();a[i*n+i]=-1;
            generators.push(MatrixGeneratorV2{matrix:a,modulo:q});
        }
        let mut start=vec![0i64;2*count];start.extend([1,0,0,1]);
        let graph=GraphDefinitionV2{schema:2,name:"wide composite phase control".into(),
            generator_names:(0..generators.len()).map(|i|i.to_string()).collect(),expected_max_unique_states:None,
            action:GraphAction::Matrix{rows:n as u32,cols:2,generators},start};
        let actual=PackedAffine::compile_layout(&graph,"matrix-rooted-sparse",false,true,||None).unwrap();
        let ample=PackedAffine::compile_layout(&graph,"matrix-rooted-sparse",false,true,||Some(u64::MAX)).unwrap();
        assert_eq!(actual.receipt,ample.receipt);assert_eq!(actual.key_bytes,64);
        assert_eq!(actual.program_bytes(),ample.program_bytes());
        let prefix=actual.prefix_reuse().unwrap();
        assert_eq!(prefix,PackedPrefixReuse{key_bytes:64,prefix_bytes:63,reused_hash_bytes:4032,
            nonzero_prefix_labels:126,shared_scratch_bytes:1512,eligible:true});
        assert!(PackedAffine::compile_layout(&graph,"matrix-rooted-sparse",false,true,||Some(0)).is_err());
        let ideal=PackedAffine::compile_layout(&graph,"matrix-rooted-ideal",false,true,||Some(u64::MAX)).unwrap();
        assert_eq!(ideal.key_bytes,56);
        for seed in 0..3{
            let digits=(0..actual.rank_digits).map(|i|((i+seed)%q as usize)as u32).collect::<Vec<_>>();
            let key=actual.pack(&digits).unwrap();let physical=program_decode(&actual,&key);
            for label in 0..graph.generator_count(){
                assert_eq!(program_decode(&actual,&program_step(&actual,label,&key)),graph.successor(&physical,label).unwrap());
            }
        }
    }

    #[test]
    fn prefix_extent_not_full_key_controls_existing_scratch(){
        let n=129usize;let q=12u32;
        let identity=||(0..n*n).map(|i|i64::from(i/n==i%n)).collect::<Vec<_>>();
        let mut all=identity();
        for i in 0..n-1{all[i*n+n-1]=1;}
        let mut generators=vec![MatrixGeneratorV2{matrix:all,modulo:q}];
        for i in 0..31{
            let mut matrix=identity();
            matrix[(62+i%2)*n+n-1]=(i%11+1)as i64;
            generators.push(MatrixGeneratorV2{matrix,modulo:q});
        }
        let graph=GraphDefinitionV2{schema:2,name:"prefix extent control".into(),
            start:(0..n).map(|i|i64::from(i==n-1)).collect(),
            generator_names:(0..generators.len()).map(|i|i.to_string()).collect(),expected_max_unique_states:None,
            action:GraphAction::Matrix{rows:n as u32,cols:1,generators}};
        let p=PackedAffine::compile_layout(&graph,"matrix-rooted-sparse",false,true,||None).unwrap();
        assert_eq!(p.key_bytes,64);assert_eq!(p.route_generators(),32);
        assert_eq!(p.prefix_reuse().unwrap(),PackedPrefixReuse{key_bytes:64,prefix_bytes:31,
            reused_hash_bytes:961,nonzero_prefix_labels:31,shared_scratch_bytes:496,eligible:true});
    }

    #[test]
    fn synchronized_rooted_codec_preserves_all_labelled_deviations(){
        use std::collections::BTreeSet;
        for q in 2u32..=7{for cols in [1usize,2]{
            let groups=3usize;let copies=3usize;let r=groups*copies;let n=r+1;
            let mut root=(0..r).flat_map(|i|(0..cols).map(move |j|((i+2*j)%q as usize) as i64)).collect::<Vec<_>>();root.extend(vec![1;cols]);
            let mut generators=Vec::new();
            for group in 0..groups{let mut matrix=(0..n*n).map(|i|i64::from(i/n==i%n)).collect::<Vec<_>>();
                for copy in 0..copies{matrix[(group*copies+copy)*n+n-1]=1;}
                generators.push(MatrixGeneratorV2{matrix,modulo:q});}
            if cols==1{for group in 0..groups{let mut matrix=(0..n*n).map(|i|i64::from(i/n==i%n)).collect::<Vec<_>>();
                for copy in 0..copies{let row=group*copies+copy;let src=((group+1)%groups)*copies+(copy+1)%copies;
                    matrix[row*n+src]=1;matrix[row*n+n-1]=(1-root[src]).rem_euclid(i64::from(q));}
                generators.push(MatrixGeneratorV2{matrix,modulo:q});}}
            let graph=GraphDefinitionV2{schema:2,name:"root-relative synchronization".into(),start:root,
                generator_names:(0..generators.len()).map(|i|i.to_string()).collect(),expected_max_unique_states:None,
                action:GraphAction::Matrix{rows:n as u32,cols:cols as u32,generators}};
            let plain=PackedAffine::compile_layout(&graph,"matrix-rooted-sparse",false,true,||None).unwrap();
            let sync=PackedAffine::compile_layout(&graph,"matrix-rooted-synchrony",false,true,||None).unwrap();
            assert_eq!(sync.rank_digits,groups);assert_eq!(sync.receipt["schema"],3);assert!(sync.coordinates.is_none());
            assert!(sync.program_bytes().unwrap()<plain.program_bytes().unwrap());assert_eq!(sync.decode_columns.len(),r*cols);
            let mut decoded=BTreeSet::new();for mut index in 0..q.pow(groups as u32){let z=(0..groups).map(|_|{let v=index%q;index/=q;v}).collect::<Vec<_>>();
                let key=sync.pack(&z).unwrap();let physical=program_decode(&sync,&key);assert!(decoded.insert(physical.clone()));
                for label in 0..graph.generator_count(){let child=program_step(&sync,label,&key);assert_eq!(program_decode(&sync,&child),graph.successor(&physical,label).unwrap());}}
            assert_eq!(program_decode(&sync,&sync.seed()),graph.start);
        }}
        let q=5;let graph=GraphDefinitionV2{schema:2,name:"zero class cancellation".into(),start:vec![0,1,2,1],
            generator_names:vec!["shift".into(),"cancel".into()],expected_max_unique_states:None,
            action:GraphAction::Matrix{rows:4,cols:1,generators:vec![
                MatrixGeneratorV2{matrix:vec![1,0,0,1,0,1,0,1,0,0,1,0,0,0,0,1],modulo:q},
                MatrixGeneratorV2{matrix:vec![1,0,0,0,0,1,0,0,1,-1,1,1,0,0,0,1],modulo:q}]}};
        let plain=PackedAffine::compile_layout(&graph,"matrix-rooted-sparse",false,false,||None).unwrap();let sync=PackedAffine::compile_layout(&graph,"matrix-rooted-synchrony",false,false,||None).unwrap();
        assert_eq!(plain.rank_digits,3);assert_eq!(sync.rank_digits,1);assert_eq!(sync.decode_columns.len(),2);
        for z in 0..q{let key=sync.pack(&[z]).unwrap();let x=program_decode(&sync,&key);assert_eq!(x[2],2);
            for label in 0..graph.generator_count(){assert_eq!(program_decode(&sync,&program_step(&sync,label,&key)),graph.successor(&x,label).unwrap());}}
    }

    #[test]
    fn ideal_variable_key_preserves_actual_residues_and_all_labels(){
        let q=60u32;let orders=[2u32,3,4,5,6,10].repeat(4);let n=orders.len()+2;
        let root=(0..n).map(|i|if i+1==n{1}else{i as i64%i64::from(q)}).collect::<Vec<_>>();
        let mut generators=Vec::new();
        for(i,&order)in orders.iter().enumerate(){
            let mut a=(0..n*n).map(|k|i64::from(k/n==k%n)).collect::<Vec<_>>();
            a[i*n+n-1]=i64::from(q/order);
            generators.push(MatrixGeneratorV2{matrix:a,modulo:q});
        }
        let mut a=(0..n*n).map(|k|i64::from(k/n==k%n)).collect::<Vec<_>>();
        a[(n-2)*n]=i64::from(orders[0]);a[(n-2)*n+n-1]=(-i64::from(orders[0])*root[0]).rem_euclid(i64::from(q));
        generators.push(MatrixGeneratorV2{matrix:a,modulo:q});
        let mut a=(0..n*n).map(|k|i64::from(k/n==k%n)).collect::<Vec<_>>();
        a[4*n+1]=1;a[4*n+n-1]=(-root[1]).rem_euclid(i64::from(q));
        generators.push(MatrixGeneratorV2{matrix:a,modulo:q});
        let graph=GraphDefinitionV2{schema:2,name:"variable ideal control".into(),
            generator_names:(0..generators.len()).map(|i|i.to_string()).collect(),
            action:GraphAction::Matrix{rows:n as u32,cols:1,generators},start:root,expected_max_unique_states:None};
        let old=PackedAffine::compile_layout_with_headroom_for_test(&graph,"matrix-rooted-sparse",false,true,u64::MAX).unwrap();
        let ideal=PackedAffine::compile_layout_with_headroom_for_test(&graph,"matrix-rooted-ideal",false,true,u64::MAX).unwrap();
        assert_eq!(ideal.rank_digits,25);assert!(ideal.key_bytes<old.key_bytes);
        assert_eq!(ideal.receipt["digit_divisors"][24],60);assert_eq!(ideal.receipt["schema"],4);
        assert_eq!(ideal.program_bytes().unwrap(),old.program_bytes().unwrap()+8*(ideal.rank_digits+1)as u64);
        let device=ideal.ideal_device_arrays().unwrap().unwrap();
        assert_eq!(&device.offsets[..ideal.rank_digits+1],ideal.key_layout.as_ref().unwrap());
        assert_eq!(&device.offsets[ideal.rank_digits+1..],&ideal.transition_offsets);
        for seed in 0..10{
            let digits=orders.iter().enumerate().map(|(i,&o)|((i+seed)as u32%o)*(q/o)).chain([0]).collect::<Vec<_>>();
            let key=ideal.pack(&digits).unwrap();assert_eq!(ideal.unpack(&key).unwrap(),digits);
            for g in 0..graph.generator_count(){
                let expected=old.unpack(&program_step(&old,g,&old.pack(&digits).unwrap())).unwrap();
                assert_eq!(ideal.unpack(&program_step(&ideal,g,&key)).unwrap(),expected);
                let ord=digits.iter().enumerate().map(|(i,&z)|z/ideal.digit_geometry(i).2).collect::<Vec<_>>();
                let mut actual=digits.clone();
                let lo=ideal.transition_offsets[g]as usize;let hi=ideal.transition_offsets[g+1]as usize;
                let ob=ideal.route_generators()as usize+1;let cb=ideal.transition_bias.len();
                for row in lo..hi{
                    let i=ideal.transition_columns[row]as usize;let d=ideal.digit_geometry(i).2;let m=q/d;
                    let mut v=u64::from(ord[i])+u64::from(device.bias[row]);
                    for k in ideal.transition_offsets[ob+row]as usize..ideal.transition_offsets[ob+row+1]as usize{
                        v+=u64::from(device.coefficients[k])*u64::from(ord[ideal.transition_columns[cb+k]as usize]);
                    }
                    actual[i]=(v%u64::from(m))as u32*d;
                }
                assert_eq!(actual,expected);
                for i in 0..ideal.output_elements as usize{
                    let mut v=u64::from(ideal.decode_bias[i]);
                    for k in ideal.decode_offsets[i]as usize..ideal.decode_offsets[i+1]as usize{
                        v+=u64::from(device.decode[k])*u64::from(ord[ideal.decode_columns[k]as usize]);
                    }
                    let mut physical=u64::from(ideal.decode_bias[i]);
                    for k in ideal.decode_offsets[i]as usize..ideal.decode_offsets[i+1]as usize{
                        physical+=u64::from(ideal.decode_coefficients[k])*u64::from(digits[ideal.decode_columns[k]as usize]);
                    }
                    assert_eq!(v%u64::from(q),physical%u64::from(q));
                }
            }
        }
        let mut invalid=vec![0u32;ideal.rank_digits];invalid[0]=1;
        assert!(ideal.pack(&invalid).is_err());
    }
    #[test]
    fn rooted_packed_box_accepts_wide_prime_and_word_divisor_without_span() {
        let n=71usize;
        for q in [2u32,3,4,5] {
            let mut matrix=vec![0i64;n*n];
            for i in 0..n-1 {
                matrix[i*n+i]=if q.is_power_of_two(){i64::MAX}else{-1};
                matrix[i*n+n-1]=1;
            }
            matrix[n*n-1]=1;
            let graph=GraphDefinitionV2{schema:2,name:"rooted packed box".into(),
                start:(0..n).map(|i|i64::from(i==n-1)).collect(),
                generator_names:vec!["map".into()],expected_max_unique_states:None,
                action:GraphAction::Matrix{rows:n as u32,cols:1,
                    generators:vec![MatrixGeneratorV2{matrix,modulo:q}]}};
            assert!(AffineCoordinates::residue_coordinates(&graph,false,false).is_err());
            let codec=PackedAffine::compile(&graph,"matrix-residue").unwrap();
            assert_eq!((codec.coordinates.as_ref().unwrap().basis.len(),codec.prime),(n-1,q));
            assert_eq!(codec.receipt["full_reachable_orbit_certified"],false);
            for k in 0..q {
                let digits=(0..n-1).map(|i|(i as u32+k)%q).collect::<Vec<_>>();
                let key=codec.pack(&digits).unwrap();
                let physical=program_decode(&codec,&key);
                let child=program_step(&codec,0,&key);
                assert_eq!(program_decode(&codec,&child),graph.successor(&physical,0).unwrap());
            }
        }
    }

    #[test]
    fn affine_word_module_lowering_matches_native_residue_program() {
        use std::collections::BTreeSet;
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/affine_module_word_packed.json"
        )).unwrap();
        let graph: GraphDefinitionV2 = serde_json::from_value(fixture["native"].clone()).unwrap();
        let codec = PackedAffine::compile(&graph, "matrix-residue").unwrap();
        assert_eq!(serde_json::json!(codec.digest), fixture["program_digest"]);
        assert_eq!(serde_json::json!(codec.key_bytes), fixture["key_bytes"]);
        let seed = codec.seed();
        let mut frontier = BTreeSet::from([seed.clone()]);
        let mut seen = frontier.clone();
        let mut counts = Vec::new();
        while !frontier.is_empty() {
            counts.push(frontier.len());
            let mut next = BTreeSet::new();
            for key in &frontier {
                let state = program_decode(&codec, key);
                let canonical = codec.pack(&codec.coordinates.as_ref().unwrap().encode_digits(&state).unwrap()).unwrap();
                assert_eq!(&canonical, key);
                for label in 0..graph.generator_names.len() {
                    let child = program_step(&codec, label, key);
                    assert_eq!(program_decode(&codec, &child),
                               graph.successor(&state, label).unwrap());
                    if seen.insert(child.clone()) { next.insert(child); }
                }
            }
            frontier=next;
        }
        assert_eq!(seen.len(),64);
        assert_eq!(serde_json::json!(counts),fixture["layer_sizes"]);
    }

    #[test]
    fn packed_keys_above_u64_preserve_source_states_and_reject_padding() {
        let mut start = vec![0; 67];
        start[0] = 1;
        let graph = GraphDefinitionV2 {
            schema: 2,
            name: "packed-coordinate-witness".into(),
            expected_max_unique_states: None,
            generator_names: vec!["shift".into()],
            start,
            action: GraphAction::Permutation {
                degree: 67,
                generators: vec![(0..67).map(|i| (i + 1) % 67).collect()],
            },
        };
        let codec = PackedAffine::compile(&graph, "permutation").unwrap();
        assert_eq!(codec.key_bytes, 9);
        assert_eq!(codec.tables, [0,1]);
        assert!(codec.table_offsets.iter().all(|&offset|offset==0));
        let mut state = graph.start.clone();
        for _ in 0..67 {
            let digits = codec.coordinates.as_ref().unwrap().encode_digits(&state).unwrap();
            let key = codec.pack(&digits).unwrap();
            assert_eq!(
                codec
                    .coordinates.as_ref().unwrap()
                    .decode_digits(&codec.unpack(&key).unwrap())
                    .unwrap(),
                state
            );
            assert_eq!(program_decode(&codec, &key), state);
            let child = program_step(&codec, 0, &key);
            assert_eq!(
                program_decode(&codec, &child),
                graph.successor(&state, 0).unwrap()
            );
            let mut invalid = key;
            invalid[8] |= 128;
            assert_eq!(
                codec.unpack(&invalid).err(),
                Some("AFFINE_PACKED_KEY_CANONICAL")
            );
            state = graph.successor(&state, 0).unwrap();
        }
    }

    #[test]
    fn binary_row_actions_compile_to_the_canonical_packed_program_above_u64() {
        for n in [9usize, 10] {
            let row_maps = [
                (0..n).map(|row| (row + 1) % n).collect::<Vec<_>>(),
                (0..n)
                    .map(|row| if row < 2 { 1 - row } else { row })
                    .collect(),
            ];
            let graph = GraphDefinitionV2 {
                schema: 2,
                name: "unlisted-row-action".into(),
                generator_names: vec![
                    "original:row-cycle".into(),
                    "original:row-transposition01".into(),
                ],
                expected_max_unique_states: None,
                start: (0..n * n).map(|at| i64::from(at / n == at % n)).collect(),
                action: GraphAction::Matrix {
                    rows: n as u32,
                    cols: n as u32,
                    generators: row_maps
                        .iter()
                        .map(|map| MatrixGeneratorV2 {
                            matrix: (0..n * n)
                                .map(|at| i64::from(at % n == map[at / n]))
                                .collect(),
                            modulo: 2,
                        })
                        .collect(),
                },
            };
            let codec = PackedAffine::compile(&graph, "matrix").unwrap();
            let r = (n - 1) * (n - 1);
            assert_eq!(codec.coordinates.as_ref().unwrap().basis.len(), r);
            assert_eq!(codec.key_bytes as usize, (r + 7) / 8);
            assert!(!codec.coordinates.as_ref().unwrap().full_orbit());
            assert_eq!(
                super::super::AffineRank::compile(&graph, "matrix").err(),
                Some("BITMAP_AFFINE_DOMAIN_OVERFLOW")
            );
            // Independent affine-hull description: permutation matrices have
            // every row/column sum equal to one. Their canonical difference
            // basis is the four-corner square, with ascending interior pivots.
            let expected_pivots = (0..n - 1)
                .flat_map(|row| (0..n - 1).map(move |column| row * n + column))
                .collect::<Vec<_>>();
            assert_eq!(codec.coordinates.as_ref().unwrap().pivot_columns, expected_pivots);
            for (basis, &pivot) in codec.coordinates.as_ref().unwrap().basis.iter().zip(&expected_pivots) {
                let (row, column) = (pivot / n, pivot % n);
                let mut expected = vec![0; n * n];
                for at in [pivot, row * n + n - 1, (n - 1) * n + column, n * n - 1] {
                    expected[at] = 1;
                }
                assert_eq!(basis, &expected);
            }
            let mut state = graph.start.clone();
            for label in [0, 1, 0, 0, 1, 0] {
                let key = codec
                    .pack(&codec.coordinates.as_ref().unwrap().encode_digits(&state).unwrap())
                    .unwrap();
                assert_eq!(program_decode(&codec, &key), state);
                for action in 0..2 {
                    assert_eq!(
                        program_decode(&codec, &program_step(&codec, action, &key)),
                        graph.successor(&state, action).unwrap()
                    );
                }
                state = graph.successor(&state, label).unwrap();
            }
            assert_eq!(
                codec.receipt["original_generators"],
                serde_json::json!(graph.generator_names)
            );
        }
    }

    #[test]
    fn packed_prime_tables_cross_bytes_preserve_duplicate_and_seed_fixing_labels() {
        let mut start = Vec::new();
        for marker in [-11, 1000, 1i64 << 40] {
            start.extend([marker, -7, -7, -7, -7]);
        }
        start.push(-999);
        let mut generators = Vec::new();
        for block in 0..3 {
            let mut action = (0..16).collect::<Vec<u32>>();
            for i in 0..5 {
                action[block * 5 + i] = (block * 5 + (i + 1) % 5) as u32;
            }
            generators.push(action);
        }
        generators.push(generators[0].clone());
        generators.push((0..16).collect());
        let graph = GraphDefinitionV2 {
            schema: 2,
            name: "prime-packed-labels".into(),
            start,
            generator_names: (0..5).map(|i| format!("original-{i}")).collect(),
            expected_max_unique_states: None,
            action: GraphAction::Permutation {
                degree: 16,
                generators,
            },
        };
        let codec = PackedAffine::compile(&graph, "cyclic").unwrap();
        assert_eq!(codec.tables.len(),3*(2*5-1)+1);
        assert_eq!((codec.digit_bits, codec.key_bytes), (3, 2));
        assert_eq!(codec.coordinates.as_ref().unwrap().move_linear.len(), 5);
        for a in 0..5 {
            for b in 0..5 {
                for c in 0..5 {
                    let key = codec.pack(&[a, b, c]).unwrap();
                    let source = program_decode(&codec, &key);
                    assert_eq!(source, codec.coordinates.as_ref().unwrap().decode_digits(&[a, b, c]).unwrap());
                    for label in 0..5 {
                        let child = program_step(&codec, label, &key);
                        assert_eq!(
                            program_decode(&codec, &child),
                            graph.successor(&source, label).unwrap()
                        );
                    }
                }
            }
        }
        assert_eq!(
            codec.unpack(&[7, 0]).err(),
            Some("AFFINE_PACKED_KEY_CANONICAL")
        );
    }

    #[test]
    fn shared_phase_table_uses_period_not_physical_width_and_crosses_old_cap() {
        // Two physical repeats of a long prime phase. The old row-local
        // tables alone exceed the legacy sparse-program allocation limit.
        let p=97usize;
        let start=(0..2*p).map(|i| (i%p) as i64-100).chain([-999]).collect::<Vec<_>>();
        let generator=(0..2*p).map(|i| ((i+1)%(2*p)) as u32)
            .chain([2*p as u32]).collect::<Vec<_>>();
        let graph=GraphDefinitionV2 {
            schema:2,name:"shared phase".into(),start,
            generator_names:vec!["rotate".into()],expected_max_unique_states:None,
            action:GraphAction::Permutation{degree:(2*p+1) as u32,generators:vec![generator]},
        };
        let codec=PackedAffine::compile_with_headroom(&graph,"cyclic",||None).unwrap();
        assert_eq!(codec.tables.len(),2*p);
        assert_eq!(codec.output_chunk_rows().unwrap(),crate::generic_memory::STATE_ARCHIVE_CHUNK_BYTES/((2*p+1)*8));
        assert_eq!(codec.generator_bytes().unwrap(),codec.program_bytes().unwrap()+codec.output_bytes().unwrap() as u64+8);
        assert_eq!(codec.table_offsets[..p],codec.table_offsets[p..2*p]);
        assert!(codec.program_bytes().unwrap()<LEGACY_PROGRAM_BYTES);
        assert!(8*(2*p*p) as u64>LEGACY_PROGRAM_BYTES);
        let mut key=codec.seed();let mut state=graph.start.clone();
        for _ in 0..p {
            assert_eq!(program_decode(&codec,&key),state);
            key=program_step(&codec,0,&key);
            state=graph.successor(&state,0).unwrap();
        }
        assert_eq!(state,graph.start);
    }

    #[test]
    fn singular_ambient_but_inverse_closed_packed_hull_has_exact_rolling_layers() {
        use std::collections::BTreeSet;
        let mut graph=GraphDefinitionV2{
            schema:2,name:"singular ambient translation".into(),start:vec![0,0,1],
            generator_names:vec!["forward".into(),"backward".into()],
            expected_max_unique_states:None,
            action:GraphAction::Matrix{rows:3,cols:1,generators:vec![
                MatrixGeneratorV2{matrix:vec![1,0,1,0,0,0,0,0,1],modulo:97},
                MatrixGeneratorV2{matrix:vec![1,0,-1,0,0,0,0,0,1],modulo:97},
            ]},
        };
        assert!(!graph.inverse_closed().unwrap());
        let codec=PackedAffine::compile(&graph,"matrix").unwrap();
        assert_eq!(codec.rolling_history_proof(&graph).unwrap(),Some("packed-affine-hull-inverse-closed-v1"));
        let reference=graph.exact_layers(97).unwrap();
        let mut previous=BTreeSet::new();
        let mut current=BTreeSet::from([codec.seed()]);
        for expected in reference {
            assert_eq!(current.iter().map(|k|program_decode(&codec,k)).collect::<BTreeSet<_>>(),
                expected.into_iter().collect::<BTreeSet<_>>());
            let mut next=BTreeSet::new();
            for key in &current {
                for label in 0..graph.generator_count() {
                    let child=program_step(&codec,label,key);
                    if !current.contains(&child)&&!previous.contains(&child){next.insert(child);}
                }
            }
            previous=current;current=next;
        }
        assert!(current.is_empty());
        graph.generator_names.pop();
        if let GraphAction::Matrix{generators,..}=&mut graph.action{generators.pop();}
        let directed=PackedAffine::compile(&graph,"matrix").unwrap();
        assert_eq!(directed.rolling_history_proof(&graph).unwrap(),None);
    }

    #[test]
    fn packed_structural_inverse_composes_constants_and_dependent_columns() {
        let row = vec![1, 2, 0, 1, 2, 1];
        let graph = GraphDefinitionV2 {
            schema: 2,
            name: "packed-structural-inverse".into(),
            start: row.iter().chain(&row).copied().collect(),
            generator_names: vec!["shear".into(), "identity".into(), "duplicate".into()],
            expected_max_unique_states: None,
            action: GraphAction::Matrix {
                rows: 2,
                cols: 6,
                generators: vec![
                    MatrixGeneratorV2 {
                        matrix: vec![1, 1, 0, 1],
                        modulo: 3,
                    },
                    MatrixGeneratorV2 {
                        matrix: vec![1, 0, 0, 1],
                        modulo: 3,
                    },
                    MatrixGeneratorV2 {
                        matrix: vec![1, 1, 0, 1],
                        modulo: 3,
                    },
                ],
            },
        };
        let codec = PackedAffine::compile(&graph, "matrix-structural").unwrap();
        let control = PackedAffine::compile(&graph, "matrix").unwrap();
        assert_eq!(
            (
                codec.coordinates.as_ref().unwrap().origin.len(),
                control.coordinates.as_ref().unwrap().origin.len()
            ),
            (1, 12)
        );
        assert_eq!((codec.key_bytes, codec.output_elements), (1, 12));
        assert_eq!(codec.receipt["source_metadata"][3], 3);
        assert_eq!(
            codec.receipt["original_generators"],
            serde_json::json!(graph.generator_names)
        );
        assert_eq!(&codec.decode_bias[6..], &[1, 2, 0, 1, 2, 1]);
        assert!(codec.table_lengths.iter().all(|&length| length == 0));
        for value in 0..3 {
            let key = codec.pack(&[value]).unwrap();
            let source = program_decode(&codec, &key);
            assert_eq!(source, codec.coordinates.as_ref().unwrap().decode_digits(&[value]).unwrap());
            assert_eq!(&source[6..], row.as_slice());
            let control_key = control
                .pack(&control.coordinates.as_ref().unwrap().encode_digits(&source).unwrap())
                .unwrap();
            assert_eq!(program_decode(&control, &control_key), source);
            for label in 0..3 {
                let expected = graph.successor(&source, label).unwrap();
                assert_eq!(
                    program_decode(&codec, &program_step(&codec, label, &key)),
                    expected
                );
                assert_eq!(
                    program_decode(&control, &program_step(&control, label, &control_key)),
                    expected
                );
            }
        }
    }

    fn wide_structural_graph(p: u32, columns: usize) -> GraphDefinitionV2 {
        GraphDefinitionV2 {
            schema: 2,
            name: "unlisted-wide-source".into(),
            start: (0..2 * columns)
                .map(|at| i64::from(at >= columns))
                .collect(),
            generator_names: vec!["shear".into(), "identity".into(), "duplicate".into()],
            expected_max_unique_states: None,
            action: GraphAction::Matrix {
                rows: 2,
                cols: columns as u32,
                generators: [vec![1, 1, 0, 1], vec![1, 0, 0, 1], vec![1, 1, 0, 1]]
                    .into_iter()
                    .map(|matrix| MatrixGeneratorV2 { matrix, modulo: p })
                    .collect(),
            },
        }
    }

    #[test]
    fn packed_structural_wide_source_preserves_all_original_outputs_and_labels() {
        for p in [2, 3] {
            let graph = wide_structural_graph(p, 200);
            let codec = PackedAffine::compile(&graph, "matrix-structural").unwrap();
            assert_eq!(codec.coordinates.as_ref().unwrap().origin.len(), 1);
            assert_eq!((codec.key_bytes, codec.output_elements), (1, 400));
            assert!(codec.coordinates.as_ref().unwrap().full_orbit());
            assert_eq!(
                PackedAffine::compile(&graph, "matrix").err(),
                Some("BITMAP_AFFINE_DIMENSION_LIMIT")
            );
            assert_eq!(
                super::super::AffineRank::compile(&graph, "matrix-structural").err(),
                Some("BITMAP_AFFINE_PHYSICAL_WIDTH_LIMIT")
            );
            assert_eq!(
                codec.receipt["original_generators"],
                serde_json::json!(graph.generator_names)
            );
            for phase in 0..p {
                let source: Vec<_> = (0..400)
                    .map(|at| if at < 200 { i64::from(phase) } else { 1 })
                    .collect();
                let key = codec
                    .pack(&codec.coordinates.as_ref().unwrap().encode_digits(&source).unwrap())
                    .unwrap();
                assert_eq!(program_decode(&codec, &key), source);
                for label in 0..3 {
                    assert_eq!(
                        program_decode(&codec, &program_step(&codec, label, &key)),
                        graph.successor(&source, label).unwrap()
                    );
                }
            }
            assert_eq!(
                super::super::structural::compile(&graph, &mut super::super::Budget(Some(1))).err(),
                Some("BITMAP_AFFINE_COMPILE_WORK_LIMIT")
            );
        }
    }

    #[test]
    fn packed_structural_source_and_ambient_limits_remain_independent() {
        assert_eq!(
            PackedAffine::compile(&wide_structural_graph(3, 2049), "matrix-structural").err(),
            Some("BITMAP_AFFINE_DIMENSION_LIMIT")
        );
        let n = 17;
        let graph = GraphDefinitionV2 {
            schema: 2,
            name: "ambient-overflow".into(),
            start: (0..n * n).map(|at| i64::from(at / n == at % n)).collect(),
            generator_names: vec!["cycle".into()],
            expected_max_unique_states: None,
            action: GraphAction::Matrix {
                rows: n as u32,
                cols: n as u32,
                generators: vec![MatrixGeneratorV2 {
                    matrix: (0..n * n)
                        .map(|at| i64::from(at % n == (at / n + 1) % n))
                        .collect(),
                    modulo: 2,
                }],
            },
        };
        assert_eq!(
            PackedAffine::compile(&graph, "matrix-structural").err(),
            Some("BITMAP_AFFINE_DIMENSION_LIMIT")
        );
    }
    #[test]
    fn dynamic_sparse_program_requires_live_host_headroom_but_preserves_all_labels() {
        // One digit, one output, duplicate labelled nonidentity maps. The
        // actual sparse descriptor has 216+20G bytes; no family-specific rule.
        let n=((LEGACY_PROGRAM_BYTES-216)/20+1) as usize;
        let graph=GraphDefinitionV2 {schema:2,name:"large-labelled-program".into(),
            start:vec![1],generator_names:(0..n).map(|i|format!("g{i}")).collect(),
            expected_max_unique_states:None,
            action:GraphAction::Matrix {rows:1,cols:1,generators:(0..n).map(|_|MatrixGeneratorV2{matrix:vec![2],modulo:3}).collect()}};
        assert_eq!(PackedAffine::compile_with_headroom(&graph,"matrix",||None).err(),Some(HOST_STORAGE_UNVERIFIED));
        assert_eq!(PackedAffine::compile_with_headroom(&graph,"matrix",||Some(0)).err(),Some(HOST_STORAGE_REFUSAL));
        let codec=PackedAffine::compile_with_headroom(&graph,"matrix",||Some(u64::MAX)).unwrap();
        assert_eq!(codec.program_bytes().unwrap(),216+20*n as u64);
        assert_eq!(codec.key_bytes,1);
        for label in 0..n {
            let key=codec.seed();let source=program_decode(&codec,&key);
            assert_eq!(program_decode(&codec,&program_step(&codec,label,&key)),graph.successor(&source,label).unwrap());
        }
        assert_eq!(delta_coefficient(u32::MAX-1,u32::MAX,true),u32::MAX-2);
        let reduced=PackedAffine::compile_mode(&graph,"matrix",true,||None).unwrap();
        assert_eq!(reduced.digest,codec.digest);
        assert_eq!(reduced.receipt,codec.receipt);
        assert_eq!(reduced.route_labels,Some(vec![0]));
        assert_eq!(reduced.program_bytes().unwrap(),236);
        assert_eq!(reduced.route_generators(),1);
        assert_eq!(program_decode(&reduced,&program_step(&reduced,0,&reduced.seed())),
            graph.successor(&graph.start,0).unwrap());
    }

    #[test]
    fn reduction_of_affine_maps_matches_original_bfs_with_identities_and_duplicate_labels(){
        use std::collections::BTreeSet;
        let graph=GraphDefinitionV2 {schema:2,name:"labelled-affine".into(),start:vec![1,0],
            generator_names:(0..5).map(|i|format!("g{i}")).collect(),expected_max_unique_states:None,
            action:GraphAction::Matrix{rows:2,cols:1,generators:
                [vec![1,0,0,1],vec![1,1,0,1],vec![1,0,1,1],vec![1,1,0,1],vec![1,0,0,1]]
                .into_iter().map(|matrix|MatrixGeneratorV2{matrix,modulo:3}).collect()}};
        let codec=PackedAffine::compile_mode(&graph,"matrix",true,||None).unwrap();
        assert_eq!(codec.route_labels,Some(vec![1,2]));
        let full=PackedAffine::compile(&graph,"matrix").unwrap();
        assert_eq!(codec.receipt,full.receipt);
        let mut raw=BTreeSet::from([graph.start.clone()]);let mut seen=raw.clone();
        let mut keys=BTreeSet::from([codec.seed()]);let mut key_seen=keys.clone();
        while !raw.is_empty(){
            assert_eq!(keys.iter().map(|k|program_decode(&codec,k)).collect::<BTreeSet<_>>(),raw);
            raw=raw.iter().flat_map(|state|(0..5).map(|label| graph.successor(state,label).unwrap()).collect::<Vec<_>>())
                .filter(|child|seen.insert(child.clone())).collect();
            keys=keys.iter().flat_map(|key|(0..codec.route_generators() as usize).map(|label|program_step(&codec,label,key)).collect::<Vec<_>>())
                .filter(|child|key_seen.insert(child.clone())).collect();
        }
        assert!(keys.is_empty());
        assert_eq!(seen.len(),8);
        let singleton=GraphDefinitionV2 {start:vec![0,0],..graph};
        let codec=PackedAffine::compile_mode(&singleton,"matrix",true,||None).unwrap();
        assert_eq!(codec.route_labels,Some(vec![0]));
        assert_eq!(program_step(&codec,0,&codec.seed()),codec.seed());
    }

}
