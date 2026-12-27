//! Explicit u=Qz lowering. Never infer a speed or orbit certificate from Q.
use super::{addmul, AffineRank, Budget};
use serde::Deserialize;
use sha2::{Digest, Sha256};

// Below Linux MAX_ARG_STRLEN and Windows' single environment-string limit.
// Launch preflight uses this same cap; larger models keep a canonical arm.
const MAX_JSON_BYTES: usize = 24 * 1024;

#[derive(Clone, Copy, Debug)]
enum Ownership {
    PreservedAxes,
    Cyclic(u32),
    Interval(u32),
}

#[derive(Clone, Debug)]
pub(super) struct Layout {
    pub(super) transform: Vec<Vec<u32>>,
    inverse: Vec<Vec<u32>>,
    owner_axes: Vec<usize>,
    ownership: Ownership,
    canonical: serde_json::Value,
}

pub(super) fn canonical_digest(value: &serde_json::Value) -> String {
    // The certificate has only ASCII fixed keys/adapter strings, integers,
    // booleans and arrays. This is the existing Python sort_keys compact JSON
    // encoding; explicitly sort recursively even if preserve_order is enabled.
    fn sorted(value: &serde_json::Value) -> serde_json::Value {
        match value {
            serde_json::Value::Object(object) => {
                let mut keys: Vec<_> = object.keys().collect();
                keys.sort();
                serde_json::Value::Object(
                    keys.into_iter()
                        .map(|key| (key.clone(), sorted(&object[key])))
                        .collect(),
                )
            }
            serde_json::Value::Array(values) => {
                serde_json::Value::Array(values.iter().map(sorted).collect())
            }
            _ => value.clone(),
        }
    }
    format!(
        "{:x}",
        Sha256::digest(
            serde_json::to_vec(&sorted(value)).expect("native affine certificate is serializable")
        )
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema: u32,
    prime: u32,
    r: usize,
    transform: Vec<Vec<u32>>,
    inverse_transform: Vec<Vec<u32>>,
    owner_axes: Vec<usize>,
    #[serde(default, deserialize_with = "supplied")]
    owner_mode: Option<String>,
    #[serde(default, deserialize_with = "supplied")]
    owner_world: Option<u32>,
    canonical_digest: String,
}

// Keep V1 strict even when the sender explicitly supplied a null ownership field.
fn supplied<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

impl Request {
    fn validate_ownership(
        &self,
        world: u32,
        interval_rank: bool,
    ) -> Result<Ownership, &'static str> {
        // Bind the certificate to the *actual* packet route in both directions.
        // V2 and V3 repartition the transformed rank. Neither fixes any digit.
        match (
            self.schema,
            self.owner_mode.as_deref(),
            self.owner_world,
            interval_rank,
        ) {
            (2, Some("cyclic_rank"), Some(bound), false)
            | (3, Some("interval_rank"), Some(bound), true) => {
                if bound != world || !(2..=128).contains(&world) {
                    return Err("BITMAP_AFFINE_LAYOUT_OWNER_GEOMETRY");
                }
                if !self.owner_axes.is_empty() {
                    return Err("BITMAP_AFFINE_LAYOUT_OWNER_AXES");
                }
                return Ok(if interval_rank {
                    Ownership::Interval(world)
                } else {
                    Ownership::Cyclic(world)
                });
            }
            (1, None, None, false) => {}
            _ => return Err("BITMAP_AFFINE_LAYOUT_BINDING"),
        }
        // V1 preserves rank % world using the low k digits for world=p^k.
        let (mut owners, mut axes) = (1u64, 0usize);
        while owners < u64::from(world) && axes < self.r {
            owners = owners
                .checked_mul(u64::from(self.prime))
                .ok_or("BITMAP_AFFINE_LAYOUT_OWNER_GEOMETRY")?;
            axes += 1;
        }
        if world == 0 || owners != u64::from(world) {
            return Err("BITMAP_AFFINE_LAYOUT_OWNER_GEOMETRY");
        }
        if self.owner_axes != (0..axes).collect::<Vec<_>>() {
            return Err("BITMAP_AFFINE_LAYOUT_OWNER_AXES");
        }
        for (i, row) in self.transform.iter().enumerate() {
            if (i < axes && row.iter().enumerate().any(|(j, &v)| v != u32::from(i == j)))
                || (i >= axes && row[..axes].iter().any(|&v| v != 0))
            {
                return Err("BITMAP_AFFINE_LAYOUT_OWNER_PROOF");
            }
        }
        Ok(Ownership::PreservedAxes)
    }
}

fn product(
    a: &[Vec<u32>],
    b: &[Vec<u32>],
    p: u32,
    budget: &mut Budget,
) -> Result<Vec<Vec<u32>>, &'static str> {
    let columns = b.first().map_or(0, Vec::len);
    budget.charge(
        a.len()
            .checked_mul(b.len())
            .and_then(|v| v.checked_mul(columns))
            .ok_or("BITMAP_AFFINE_LAYOUT_WORK_LIMIT")?,
    )?;
    Ok(a.iter()
        .map(|row| {
            (0..columns)
                .map(|j| {
                    row.iter()
                        .zip(b)
                        .fold(0, |sum, (&v, other)| addmul(sum, v, other[j], p))
                })
                .collect()
        })
        .collect())
}

fn identity(a: &[Vec<u32>]) -> bool {
    a.iter()
        .enumerate()
        .all(|(i, row)| row.iter().enumerate().all(|(j, &v)| v == u32::from(i == j)))
}

impl Layout {
    pub(super) fn describe(&self, pivots: &[usize], ambient: usize) -> serde_json::Value {
        let projection: Vec<Vec<_>> = self
            .transform
            .iter()
            .map(|row| {
                let mut out = vec![0; ambient];
                for (&pivot, &value) in pivots.iter().zip(row) {
                    out[pivot] = value;
                }
                out
            })
            .collect();
        let mut proof = serde_json::json!({"schema":1,"convention":"u=Qz","transform":self.transform,
            "inverse_transform":self.inverse,"owner_axes":self.owner_axes,
            "projection":projection,"canonical":self.canonical,
            "canonical_digest":canonical_digest(&self.canonical),
            "execution_status":"NATIVE_EXPLICIT_LAYOUT_V1","measured_speed_status":"UNVERIFIED",
            "source_group_cost_evidence":"COST_MODEL_ONLY"});
        let (schema, mode, world, status) = match self.ownership {
            Ownership::PreservedAxes => return proof,
            Ownership::Cyclic(world) => (2, "cyclic_rank", world, "NATIVE_CYCLIC_LAYOUT_V2"),
            Ownership::Interval(world) => (3, "interval_rank", world, "NATIVE_INTERVAL_LAYOUT_V3"),
        };
        proof["schema"] = schema.into();
        proof["owner_mode"] = mode.into();
        proof["owner_world"] = world.into();
        proof["execution_status"] = status.into();
        proof
    }
}

impl AffineRank {
    pub(crate) fn requested_layout() -> Result<Option<String>, &'static str> {
        match std::env::var("MGBFS_DENSE_AFFINE_LAYOUT") {
            Err(std::env::VarError::NotPresent) => Ok(None),
            Ok(value) if value == "0" => Ok(None),
            Ok(value) if value.len() <= MAX_JSON_BYTES => Ok(Some(value)),
            _ => Err("BITMAP_AFFINE_LAYOUT_REQUEST_LIMIT"),
        }
    }
    #[cfg(test)]
    pub(super) fn with_layout(self, json: &str, world: u32) -> Result<Self, &'static str> {
        self.with_route_layout(json, world, false)
    }

    pub(crate) fn with_route_layout(
        mut self,
        json: &str,
        world: u32,
        interval_rank: bool,
    ) -> Result<Self, &'static str> {
        if matches!(
            self.physical,
            super::Physical::Residue | super::Physical::ResidueSpan | super::Physical::Quadratic(_)
        ) {
            return Err("BITMAP_MATRIX_RESIDUE_REQUIRES_DIRECT_PUSH");
        }
        if json.len() > MAX_JSON_BYTES {
            return Err("BITMAP_AFFINE_LAYOUT_REQUEST_LIMIT");
        }
        let request: Request =
            serde_json::from_str(json).map_err(|_| "BITMAP_AFFINE_LAYOUT_REQUEST_SHAPE")?;
        let r = self.basis.len();
        if request.prime != self.prime || request.r != r || self.layout.is_some() {
            return Err("BITMAP_AFFINE_LAYOUT_BINDING");
        }
        let canonical = self.describe();
        if request.canonical_digest != canonical_digest(&canonical) {
            return Err("BITMAP_AFFINE_LAYOUT_CANONICAL_MISMATCH");
        }
        for matrix in [&request.transform, &request.inverse_transform] {
            if matrix.len() != r
                || matrix
                    .iter()
                    .any(|row| row.len() != r || row.iter().any(|&v| v >= self.prime))
            {
                return Err("BITMAP_AFFINE_LAYOUT_MATRIX_SHAPE");
            }
        }
        let ownership = request.validate_ownership(world, interval_rank)?;
        let mut budget = Budget::default();
        if !identity(&product(
            &request.transform,
            &request.inverse_transform,
            self.prime,
            &mut budget,
        )?) || !identity(&product(
            &request.inverse_transform,
            &request.transform,
            self.prime,
            &mut budget,
        )?) {
            return Err("BITMAP_AFFINE_LAYOUT_INVERSE_PROOF");
        }
        // basis is stored by columns, transposed from the physical B matrix.
        let transposed: Vec<Vec<_>> = (0..self.origin.len())
            .map(|j| self.basis.iter().map(|row| row[j]).collect())
            .collect();
        let transformed = product(
            &transposed,
            &request.inverse_transform,
            self.prime,
            &mut budget,
        )?;
        self.basis = (0..r)
            .map(|i| transformed.iter().map(|row| row[i]).collect())
            .collect();
        let prime = self.prime;
        let coordinates = &mut self.coordinates;
        for (matrix, delta) in coordinates
            .move_linear
            .iter_mut()
            .zip(&mut coordinates.move_deltas)
        {
            // Conjugating identity cannot change it; pure translations need
            // no cubic work per original generator just to rediscover I.
            if !identity(matrix) {
                *matrix = product(
                    &product(&request.transform, matrix, prime, &mut budget)?,
                    &request.inverse_transform,
                    prime,
                    &mut budget,
                )?;
            }
            *delta = super::matvec(&request.transform, delta, prime, &mut budget)?;
        }
        self.layout = Some(Layout {
            transform: request.transform,
            inverse: request.inverse_transform,
            owner_axes: request.owner_axes,
            ownership,
            canonical,
        });
        Ok(self)
    }
}
