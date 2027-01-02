//! Compact exact rooted modular program. No dense affine model is materialized.
use super::*;
use mgbfs_core::graph_definition::GraphAction;
use std::collections::VecDeque;
use sha2::{Digest,Sha256};
use std::io::{self,Write};
use std::hash::{Hash,Hasher};
use std::collections::hash_map::DefaultHasher;

struct HashWriter(Sha256);
impl Write for HashWriter {
    fn write(&mut self,b:&[u8])->io::Result<usize>{self.0.update(b);Ok(b.len())}
    fn flush(&mut self)->io::Result<()>{Ok(())}
}
fn streaming_digest(value:&serde_json::Value)->String {
    fn write(v:&serde_json::Value,w:&mut HashWriter)->io::Result<()>{
        match v {
            serde_json::Value::Object(o)=>{
                w.write_all(b"{")?;let mut keys=o.keys().collect::<Vec<_>>();keys.sort();
                for (i,k) in keys.into_iter().enumerate(){if i>0{w.write_all(b",")?;}
                    serde_json::to_writer(&mut *w,k)?;w.write_all(b":")?;write(&o[k],w)?;}
                w.write_all(b"}")
            },
            serde_json::Value::Array(a)=>{w.write_all(b"[")?;for(i,x)in a.iter().enumerate(){if i>0{w.write_all(b",")?;}write(x,w)?;}w.write_all(b"]")},
            _=>{serde_json::to_writer(w,v)?;Ok(())}
        }
    }
    let mut writer=HashWriter(Sha256::new());write(value,&mut writer).expect("hash writer");
    format!("{:x}",writer.0.finalize())
}

pub(super) fn compile(graph:&GraphDefinitionV2,reduce:bool,sparse_requested:bool,synchronize:bool,ideal:bool,
    headroom:impl FnOnce()->Option<u64>)->Result<PackedAffine,&'static str>{
    let GraphAction::Matrix{rows,cols,generators}=&graph.action else{return Err("ROOTED_SPARSE_ACTION");};
    let (n,c)=(*rows as usize,*cols as usize);let width=graph.start.len();
    if !(1..=MAX_WIDTH).contains(&width)||n.checked_mul(c)!=Some(width)||generators.is_empty()
        ||generators.len()!=graph.generator_names.len(){return Err("ROOTED_SPARSE_DIMENSION");}
    let q=generators[0].modulo;
    if !(2..1<<31).contains(&q)||graph.start.iter().any(|&v|v<0||v>=i64::from(q)){return Err("ROOTED_SPARSE_CANONICAL");}
    let available=headroom();let limit=available.unwrap_or(LEGACY_PROGRAM_BYTES);
    let words=(n+63)/64;
    let synchrony_scratch=if synchronize{
        // Current/next partition, sorted hash rows, representative maps
        // and one bucket, plus two simultaneous exact coefficient rows.
        width as u128*(6*std::mem::size_of::<usize>()+std::mem::size_of::<u64>()+2*std::mem::size_of::<u32>()) as u128
            +7*std::mem::size_of::<Vec<usize>>() as u128+8
    }else{0};
    let minimum_scratch=n as u128*(words as u128*8+std::mem::size_of::<Vec<u64>>() as u128)+width as u128*24+
        generators.len() as u128*8*std::mem::size_of::<usize>() as u128+synchrony_scratch;
    let minimum_wire=(width as u128*(1+u128::from(synchronize))+generators.len() as u128)*4;
    if minimum_scratch+minimum_wire>u128::from(limit){return Err(HOST_STORAGE_REFUSAL);}
    let origin=graph.start.iter().map(|&v|v as u32).collect::<Vec<_>>();
    let mut deps=vec![vec![0u64;words];n];let mut variable=vec![false;width];
    let mut bias_map=if synchronize{vec![0usize;width]}else{Vec::new()};let mut bias_count=0usize;
    let displacement=|m:&[i64],i:usize|{
        let (row,col)=(i/c,i%c);
        let mut v=0;
        for k in 0..n {v=addmul(v,m[row*n+k].rem_euclid(i64::from(q)) as u32,origin[k*c+col],q);}
        (v+q-origin[i])%q
    };
    for g in generators{
        if g.modulo!=q||g.matrix.len()!=n*n{return Err("ROOTED_SPARSE_CANONICAL");}
        for(i,row) in g.matrix.chunks_exact(n).enumerate(){
            if !q.is_power_of_two()&&super::super::row_may_wrap(row,q){return Err("ROOTED_SPARSE_WRAP");}
            for(j,&v)in row.iter().enumerate(){if v.rem_euclid(i64::from(q))!=0{deps[j][i/64]|=1u64<<(i%64);}}
        }
        // The already-required root displacement scan supplies a
        // necessary exact initial partition by label biases alone.
        let mut signatures=if synchronize{reserved::<(usize,u32,usize)>(width)?}else{Vec::new()};
        for i in 0..width{let d=displacement(&g.matrix,i);if d!=0{variable[i]=true;}
            if synchronize{let old=bias_map[i];if old!=0||d!=0{signatures.push((old,d,i));}}}
        if synchronize{
            // Sort exact pairs, then name blocks in physical-index order.
            // At most width tuple rows plus two width index arrays coexist.
            signatures.sort_unstable();
            let mut reps=vec![width;width];let mut previous=None;let mut rep=width;
            for (old,d,i) in signatures{if previous!=Some((old,d)){previous=Some((old,d));rep=i;}
                reps[i]=rep;}
            let mut ids=vec![0usize;width];bias_count=0;
            for (i,rep) in reps.into_iter().enumerate(){bias_map[i]=if rep==width{0}else{
                if ids[rep]==0{bias_count+=1;ids[rep]=bias_count;}ids[rep]};}
        }
    }
    let mut todo:VecDeque<_>=(0..width).filter(|&i|variable[i]).collect();
    while let Some(i)=todo.pop_front(){let(col,src)=(i%c,i/c);
        for (w,&mask) in deps[src].iter().enumerate(){let mut mask=mask;while mask!=0{
            let j=w*64+mask.trailing_zeros() as usize;mask&=mask-1;let dst=j*c+col;
            if !variable[dst]{variable[dst]=true;todo.push_back(dst);}
        }}
    }
    let mut pivots=(0..width).filter(|&i|variable[i]).collect::<Vec<_>>();
    drop(deps);drop(todo);drop(variable);
    let mut classes=None;
    if synchronize{
        if pivots.is_empty()||bias_count>=pivots.len(){return Err("ROOTED_SYNCHRONY_NO_REDUCTION");}
        // Coarsest stable root-relative equality partition, with the
        // distinguished zero coordinate. Monotone refinement by every
        // actual label; hashes group only, equality always checked.
        let mut map=bias_map;let mut count=bias_count;
        loop{let before=count;
            for g in generators{
                let sig=|i:usize|{let (row,col)=(i/c,i%c);let mut sums=vec![0u32;count+1];
                    for j in 0..n{let block=map[j*c+col];if block!=0{sums[block]=addmul(sums[block],g.matrix[row*n+j].rem_euclid(i64::from(q)) as u32,1,q);}}
                    (map[i],displacement(&g.matrix,i),sums)
                };
                let mut hashed=reserved::<(u64,usize)>(width)?;let mut representative=vec![width;width];
                for i in 0..width{let v=sig(i);if v.0==0&&v.1==0&&v.2.iter().all(|&x|x==0){continue;}
                    let mut h=DefaultHasher::new();v.hash(&mut h);hashed.push((h.finish(),i));}
                hashed.sort_unstable();let mut lo=0;
                while lo<hashed.len(){let hi=lo+hashed[lo..].partition_point(|x|x.0==hashed[lo].0);
                    let mut reps=reserved::<usize>(hi-lo)?;
                    for &(_,i)in &hashed[lo..hi]{let s=sig(i);let found=reps.iter().copied().find(|&j|sig(j)==s);
                        let rep=if let Some(j)=found{j}else{reps.push(i);i};representative[i]=rep;}
                    lo=hi;
                }
                let mut ids=vec![0usize;width];let mut next=reserved::<usize>(width)?;count=0;
                for rep in representative{if rep==width{next.push(0);}else{if ids[rep]==0{count+=1;ids[rep]=count;}next.push(ids[rep]);}}
                map=next;
                if count>=pivots.len(){return Err("ROOTED_SYNCHRONY_NO_REDUCTION");}
            }
            if count==before{break;}
        }
        if count>=pivots.len(){return Err("ROOTED_SYNCHRONY_NO_REDUCTION");}
        let mut reps=reserved::<usize>(count)?;let mut seen=vec![false;count+1];
        for(i,&b)in map.iter().enumerate(){if b!=0&&!seen[b]{seen[b]=true;reps.push(i);}}
        if reps.len()!=count{return Err("ROOTED_SYNCHRONY_SHAPE");}pivots=reps;classes=Some(map);
    }
    let r=pivots.len();
    let bits=32-(q-1).leading_zeros();let mut key_bytes=((r*bits as usize+7)/8).max(1);
    let row_coefficients=|m:&[i64],i:usize,out:&mut [u32]|{
        let dst=pivots[i];
        if let Some(map)=classes.as_ref(){out.fill(0);let(row,col)=(dst/c,dst%c);
            for j in 0..n{let b=map[j*c+col];if b!=0{out[b-1]=addmul(out[b-1],m[row*n+j].rem_euclid(i64::from(q)) as u32,1,q);}}
            out[i]=delta_coefficient(out[i],q,true);
        }else{for(j,&src)in pivots.iter().enumerate(){let v=if dst%c==src%c{m[dst/c*n+src/c].rem_euclid(i64::from(q)) as u32}else{0};
            out[j]=delta_coefficient(v,q,i==j);}}
    };
    let mut coeff=reserved::<u32>(r)?;coeff.resize(r,0);
    let mut lengths=reserved::<(usize,usize)>(generators.len())?;let mut wire_words=width+if synchronize{width}else{r};
    for g in generators {let mut changed=0;let mut nnz=0;
        for i in 0..r{row_coefficients(&g.matrix,i,&mut coeff);let k=coeff.iter().filter(|&&v|v!=0).count();
            if k!=0||displacement(&g.matrix,pivots[i])!=0{changed+=1;nnz+=k;}}
        lengths.push((changed,nnz));
        wire_words=wire_words.checked_add(1+3*changed+2*nnz).ok_or("ROOTED_SPARSE_LIMIT")?;
    }
    let wire_bytes=wire_words.checked_mul(4).ok_or("ROOTED_SPARSE_LIMIT")?;
    let scratch=usize::try_from(minimum_scratch).map_err(|_|HOST_STORAGE_REFUSAL)?;
    if (wire_bytes+scratch) as u64>limit{return Err(HOST_STORAGE_REFUSAL);}
    let mut wire=reserved::<u32>(wire_words)?;wire.extend_from_slice(&origin);
    if let Some(map)=classes.as_ref(){wire.extend(map.iter().map(|&b|if b==0{r as u32}else{(b-1) as u32}));}
    else{wire.extend(pivots.iter().map(|&i|i as u32));}
    let mut ranges=reserved::<(usize,usize)>(generators.len())?;
    for(g,&(changed,_))in generators.iter().zip(&lengths){
        let begin=wire.len();wire.push(changed as u32);
        for i in 0..r{let bias=displacement(&g.matrix,pivots[i]);
            row_coefficients(&g.matrix,i,&mut coeff);let count=coeff.iter().filter(|&&v|v!=0).count();
            if bias==0&&count==0{continue;}
            wire.extend([i as u32,bias,count as u32]);
            for(j,&v)in coeff.iter().enumerate(){if v!=0{wire.extend([j as u32,v]);}}
        }
        ranges.push((begin,wire.len()));
    }
    if wire.len()!=wire_words{return Err("ROOTED_SPARSE_SHAPE");}
    drop(coeff);
    let mut key_layout=None;let mut ideal_divisors=None;
    if ideal{
        fn gcd(mut a:u64,mut b:u64)->u64{while b!=0{let c=a%b;a=b;b=c;}a}
        // All original labels participate before any edge alias reduction.
        // Bound adjacency allocation including amortized Vec growth.
        let all_nnz=lengths.iter().map(|&(_,n)|n as u128).sum::<u128>();
        let ideal_scratch=all_nnz*std::mem::size_of::<(usize,u32)>() as u128+
            r as u128*(std::mem::size_of::<Vec<(usize,u32)>>()+
            4*std::mem::size_of::<usize>()+2*std::mem::size_of::<u32>())as u128+8;
        if wire_bytes as u128+scratch as u128+ideal_scratch>u128::from(limit){return Err(HOST_STORAGE_REFUSAL);}
        let mut counts=vec![0usize;r];
        for &(a,b) in &ranges{let mut at=a+1;while at<b{
            let i=wire[at]as usize;let n=wire[at+2]as usize;at+=3;
            for _ in 0..n{let j=wire[at]as usize;at+=2;if i!=j{counts[j]+=1;}}
        }}
        let mut div=vec![q;r];let mut edges=reserved::<Vec<(usize,u32)>>(r)?;
        for count in counts{edges.push(reserved::<(usize,u32)>(count)?);}
        for &(a,b)in &ranges{let mut at=a+1;
            while at<b{let i=wire[at]as usize;let bias=wire[at+1];let n=wire[at+2]as usize;at+=3;
                div[i]=gcd(u64::from(div[i]),u64::from(bias))as u32;
                for _ in 0..n{let j=wire[at]as usize;let v=wire[at+1];at+=2;if i!=j{edges[j].push((i,v));}}
            }
        }
        let mut pending=div.iter().map(|&d|d<q).collect::<Vec<_>>();
        let mut queue=VecDeque::new();queue.try_reserve_exact(r).map_err(|_|HOST_STORAGE_REFUSAL)?;
        queue.extend((0..r).filter(|&i|pending[i]));
        while let Some(j)=queue.pop_front(){pending[j]=false;
            for &(i,a)in &edges[j]{let d=gcd(u64::from(div[i]),u64::from(a)*u64::from(div[j]))as u32;
                if d!=div[i]{div[i]=d;if !pending[i]{pending[i]=true;queue.push_back(i);}}
            }
        }
        drop(edges);drop(queue);drop(pending);
        let mut meta=reserved::<u64>(r+1)?;let mut offset=0u64;
        for &d in &div{let modulus=q/d;meta.push((offset<<32)|u64::from(modulus));
            offset+=u64::from(32-(modulus-1).leading_zeros());}
        meta.push(offset<<32);
        let new_bytes=((offset as usize+7)/8).max(1);
        if new_bytes>=key_bytes{return Err("ROOTED_IDEAL_NO_REDUCTION");}
        key_bytes=new_bytes;key_layout=Some(meta);ideal_divisors=Some(div);
    }
    let mut labels=reserved::<usize>(generators.len())?;
    labels.extend((0..generators.len()).filter(|&i|!reduce||lengths[i].0!=0));
    if reduce{
        let part=|i:usize|{let(a,b)=ranges[i];&wire[a..b]};
        labels.sort_unstable_by(|&i,&j|part(i).cmp(part(j)).then(i.cmp(&j)));
        // Exact equality only; keep the first original label of each
        // nonidentity program, then restore original route order.
        labels.dedup_by(|i,j|part(*i)==part(*j));labels.sort_unstable();
    }
    if labels.is_empty(){labels.push(0);}
    let nnz=labels.iter().map(|&i|lengths[i].1).sum();
    let changed=labels.iter().map(|&i|lengths[i].0).sum();
    drop(lengths);
    let decode_nnz=classes.as_ref().map_or(r,|m|m.iter().filter(|&&b|b!=0).count());
    let full=ProgramShape{transition_rows:labels.len()*r,transition_nnz:nnz,changed_rows:changed,
        generators:labels.len(),sparse_rows:false,outputs:width,decode_nnz,table_entries:0};
    let shape=if sparse_requested{let sparse=ProgramShape{sparse_rows:true,..full};
        if sparse.bytes()?>=full.bytes()?{return Err("AFFINE_PACKED_SPARSE_ROWS_NOT_SMALLER");}sparse}else{full};
    let program_bytes=shape.bytes()?.checked_add(key_layout.as_ref().map_or(0,|v|8*v.len()as u64)).ok_or(HOST_STORAGE_REFUSAL)?;
    // The earlier checks cover discovery, wire and ideal propagation.
    // Program construction retains only the remaining decoder/range
    // arrays. Streaming report/consensus never overlaps that scratch or
    // the ordinal upload arrays; the exact receipt is moved into the
    // consensus descriptor and back, and peer files are read singly.
    let live_build=(origin.capacity()*std::mem::size_of::<u32>()+
        pivots.capacity()*std::mem::size_of::<usize>()+
        classes.as_ref().map_or(0,|v|v.capacity()*std::mem::size_of::<usize>())+
        ranges.capacity()*std::mem::size_of::<(usize,usize)>()+
        labels.capacity()*std::mem::size_of::<usize>())as u128;
    let label_bytes=graph.generator_names.iter().map(|s|s.len() as u128).sum::<u128>();
    let metadata=label_bytes*8+(graph.generator_names.len() as u128+24)*2*std::mem::size_of::<serde_json::Value>() as u128
        +if ideal{r as u128*4*std::mem::size_of::<serde_json::Value>()as u128}else{0};
    let program=u128::from(program_bytes);let wire_charge=wire_bytes as u128;
    let retained_routes=(labels.capacity()*std::mem::size_of::<usize>())as u128;
    // Keep the proof-string allowance conservative: one local receipt,
    // one peer's encoded record and its parsed Value (three hex copies).
    // Metadata includes label escaping and repeated Value arrays.
    let report_phase=program+6*wire_charge+metadata+retained_routes;
    // Ordinal upload adds a subset of the primitive arrays, bounded by
    // one extra program plus its rank divisor vector; no cloned host
    // program, consensus descriptor or serialized receipt remains.
    let upload_phase=program+(if ideal{program+4*r as u128}else{0})
        +2*wire_charge+metadata+retained_routes;
    let build_phase=program+wire_charge+live_build+if ideal{4*r as u128}else{0};
    let receipt_phase=program+3*wire_charge+metadata+retained_routes+if ideal{4*r as u128}else{0};
    let required=build_phase.max(receipt_phase).max(report_phase).max(upload_phase);
    if required>u128::from(limit){return Err(if available.is_none(){HOST_STORAGE_UNVERIFIED}else{HOST_STORAGE_REFUSAL});}
    let lens=shape.arrays()?;
    let mut out=PackedAffine{coordinates:None,prime:q,rank_digits:r,original_generator_count:generators.len(),
        route_labels:None,digit_bits:bits,key_layout,key_bytes:key_bytes as u32,output_elements:width as u32,sparse_rows:shape.sparse_rows,
        transition_offsets:reserved(lens[0].0)?,transition_columns:reserved(lens[1].0)?,
        transition_coefficients:reserved(lens[2].0)?,transition_bias:reserved(lens[3].0)?,
        decode_offsets:reserved(lens[4].0)?,decode_columns:reserved(lens[5].0)?,
        decode_coefficients:reserved(lens[6].0)?,decode_bias:reserved(lens[7].0)?,
        table_offsets:reserved(lens[8].0)?,table_lengths:reserved(lens[9].0)?,tables:reserved(lens[10].0)?,
        receipt:serde_json::Value::Null,digest:String::new()};
    if shape.sparse_rows{out.transition_offsets.resize(labels.len()+1,0);out.transition_columns.resize(changed,0);}
    out.transition_offsets.push(0);
    for(g,&label)in labels.iter().enumerate(){let(a,b)=ranges[label];let mut at=a+1;
        for i in 0..r{
            if at<b&&wire[at] as usize==i{
                let bias=wire[at+1];let count=wire[at+2] as usize;at+=3;
                if shape.sparse_rows{out.transition_columns[out.transition_bias.len()]=i as u32;}
                for _ in 0..count{out.transition_columns.push(wire[at]);out.transition_coefficients.push(wire[at+1]);at+=2;}
                out.transition_bias.push(bias);out.transition_offsets.push(out.transition_coefficients.len() as u64);
            }else if !shape.sparse_rows{out.transition_bias.push(0);out.transition_offsets.push(out.transition_coefficients.len() as u64);}
        }
        if at!=b{return Err("ROOTED_SPARSE_SHAPE");}
        if shape.sparse_rows{out.transition_offsets[g+1]=out.transition_bias.len() as u64;}
    }
    out.decode_offsets.push(0);let mut at=0;
    for i in 0..width{out.decode_bias.push(origin[i]);
        if let Some(map)=classes.as_ref(){if map[i]!=0{out.decode_columns.push((map[i]-1) as u32);out.decode_coefficients.push(1);}}
        else if pivots.get(at)==Some(&i){out.decode_columns.push(at as u32);out.decode_coefficients.push(1);at+=1;}
        out.decode_offsets.push(out.decode_columns.len() as u64);out.table_offsets.push(0);out.table_lengths.push(0);
    }
    if out.program_bytes()?!=program_bytes{return Err("AFFINE_PACKED_PROGRAM_GEOMETRY");}
    drop(ranges);drop(origin);drop(pivots);drop(classes);
    let graph_digest=graph.semantic_digest().map_err(|_|"AFFINE_PACKED_GRAPH_DIGEST")?.iter().map(|b|format!("{b:02x}")).collect::<String>();
    let mut hex=String::new();hex.try_reserve_exact(2*wire_bytes).map_err(|_|HOST_STORAGE_REFUSAL)?;
    use std::fmt::Write as _;
    for v in wire{for b in v.to_le_bytes(){write!(&mut hex,"{b:02x}").map_err(|_|"ROOTED_SPARSE_SHAPE")?;}}
    out.receipt=serde_json::json!({"schema":if ideal{if synchronize{5}else{4}}else if synchronize{3}else{2},"prime":q,"rank_digits":r,"digit_bits":bits,
        "key_bytes":key_bytes,"original_elements":width,"adapter":if ideal{if synchronize{"matrix-rooted-synchrony-ideal"}else{"matrix-rooted-ideal"}}else if synchronize{"matrix-rooted-synchrony"}else{"matrix-rooted-sparse"},
        "original_generators":graph.generator_names,"packing":if ideal{"le-variable-ideal-bits-v1"}else{"le-bitstring-bytes-v1"},
        "full_reachable_orbit_certified":false,"domain_kind":if ideal{"closed-ideal-box"}else{"closed-modular-box"},
        "source_graph_digest":graph_digest});
    out.receipt["rooted_program"]=serde_json::Value::String(hex);
    if let Some(div)=ideal_divisors{out.receipt["digit_divisors"]=serde_json::json!(div);}
    out.digest=streaming_digest(&out.receipt);out.receipt["program_digest"]=out.digest.clone().into();
    if labels.len()!=generators.len(){out.route_labels=Some(labels);}
    Ok(out)
}
