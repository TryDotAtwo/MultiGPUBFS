"""Bounded failed-job metadata capture. Never copy job env, GPU states or retry work."""
import hashlib,json,os,re,tempfile,time
from pathlib import Path

def _copy(source,destination,limit,offset=0):
 size=source.stat().st_size;start=max(min(offset,size),size-limit)
 with source.open('rb') as stream:stream.seek(start);data=stream.read(limit)
 destination.parent.mkdir(parents=True,exist_ok=True);temporary=destination.with_suffix(destination.suffix+'.tmp');temporary.write_bytes(data);os.replace(temporary,destination)
 return {'bytes':len(data),'source_bytes':size,'offset':start,'truncated':start>offset,'sha256':hashlib.sha256(data).hexdigest()}

def preserve_native_failure(jobs,output,error,*,when,max_bytes=2*1024*1024):
 """Best effort: evidence I/O must never replace the original native failure."""
 report={'schema':1,'status':'CAPTURED','error':str(error),'when':when,'captured_unix':time.time(),'ranks':[],
  'scope':'Failed job phase/response and bounded current-job log only; no environment, states, restart or acceptance claim'}
 try:
  output=Path(output);root=output/'failure-evidence';root.mkdir(parents=True,exist_ok=True)
  for ordinal,job in enumerate(jobs):
   worker=getattr(job,'worker',None);rank=getattr(worker,'rank',ordinal);device=getattr(worker,'device',rank);sequence=getattr(job,'sequence',None)
   row={'rank':rank,'device':device,'pid':getattr(job,'pid',None),'sequence':sequence,'exit_code':getattr(job,'returncode',None),'files':{},'capture_errors':[]}
   destination=root/f'rank-{rank}';destination.mkdir(exist_ok=True)
   if worker is not None and sequence is not None:
    sources={'phase.json':worker.root/f'phase-{sequence:08}.json','response.json':worker.root/f'response-{sequence:08}.json','worker.log':worker.root/'worker.log'}
   else:sources={'phase.json':output/f'rank-{ordinal}.phase.json','worker.log':output/f'rank-{ordinal}.log'}
   for name,source in sources.items():
    try:
     if source.is_file():
      row['files'][name]=_copy(source,destination/name,max_bytes,getattr(job,'log_offset',0) if name=='worker.log' and worker is not None else 0)
    except Exception as failure:row['capture_errors'].append({'file':name,'error':str(failure)})
   report['ranks'].append(row)
  summary=root/'summary.json';old=json.loads(summary.read_text()) if summary.is_file() else {'schema':1,'captures':[]}
  old['captures'].append(report);old['status']=report['status'];old['error']=str(error)
  temporary=summary.with_suffix('.tmp');temporary.write_text(json.dumps(old,indent=2));os.replace(temporary,summary)
 except Exception as failure:report.update(status='CAPTURE_INCOMPLETE',capture_error=str(failure))
 return report


def prepare_admission_retry(output, error):
 """Move a drained, pre-seed attempt aside before an admission fallback."""
 output=Path(output).absolute()
 if not output.exists():return True
 if error.drained_rank_output!=output or (output/'report.json').exists():return False
 try:
  retained=Path(tempfile.mkdtemp(prefix='mgbfs-admission-',dir=output.parent))/'attempt'
  output.rename(retained)
 except OSError:
  return False
 error.retained_rank_output=retained
 old=str(output/'failure-evidence')
 evidence=str(retained/'failure-evidence')
 message=str(error)
 error.args=(message.replace(old,evidence) if old in message else message+'; evidence='+evidence,)
 return True


_RANK_EVIDENCE_BYTES = 4096
_NATIVE_CODE = re.compile(r"[A-Z][A-Z0-9_]{0,63}")
_MEMORY_AGREEMENT = re.compile(r"SEGMENTED_HOST_FAILURE phase=memory rank=([0-9]{1,3})")
_CAPTURE_FILES = ("phase.json", "response.json", "worker.log")
_MEMORY_FIELDS = ("required_bytes", "available_bytes", "reserve_bytes", "min_segment_bytes")


def _bounded_evidence_json(path):
    try:
        with path.open("rb") as stream:
            raw = stream.read(8 * _RANK_EVIDENCE_BYTES + 1)
        if len(raw) <= 8 * _RANK_EVIDENCE_BYTES:
            value = json.loads(raw)
            if isinstance(value, dict):
                return value
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def _bounded_integer(value, minimum=0):
    return value if type(value) is int and minimum <= value < 1 << 64 else None


def _capture_file_metadata(capture):
    files = capture.get("files")
    if not isinstance(files, dict):
        return {}
    evidence = {}
    for name in _CAPTURE_FILES:
        item = files.get(name)
        if not isinstance(item, dict):
            continue
        digest = item.get("sha256")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            continue
        evidence[name] = {key: _bounded_integer(item.get(key)) for key in ("bytes", "source_bytes", "offset")}
        evidence[name].update(sha256=digest, truncated=item.get("truncated") is True)
    return evidence


def _preseed_phase(phase, process, native_code):
    if (phase.get("schema") != 1 or process["pid"] is None or phase.get("pid") != process["pid"]
            or phase.get("rank") != process["rank"] or phase.get("device") != process["device"]
            or phase.get("sequence") != ("" if process["sequence"] is None else str(process["sequence"]))):
        return None
    fault = phase.get("native_error")
    if not isinstance(fault, dict) or fault.get("phase") != "segmented-host-memory":
        return None
    message = fault.get("message")
    if not isinstance(message, str):
        return None
    agreement, _, detail = message.partition(" error=")
    code, _, stats = detail.partition(" ")
    failed_rank = _MEMORY_AGREEMENT.fullmatch(agreement)
    if failed_rank is None or int(failed_rank[1]) >= 128 or code != native_code:
        return None
    pressure = {}
    for entry in stats.split():
        key, _, value = entry.partition("=")
        if key in _MEMORY_FIELDS and 0 < len(value) <= 20 and value.isascii() and value.isdecimal():
            pressure[key] = _bounded_integer(int(value))
    return {"phase": "segmented-host-memory", "refusing_rank": int(failed_rank[1]),
            "secondary_errors": _bounded_integer(phase.get("native_secondary_error_count")),
            "memory_bytes": pressure}


def admission_retry_rank_evidence(output, rank, native_code):
    """Extract a bounded rank summary from the failed attempt before its rename."""
    root = Path(output) / "failure-evidence"
    summary = _bounded_evidence_json(root / "summary.json")
    report = {"rank": rank, "native_code": native_code, "capture_status": "CAPTURE_UNAVAILABLE"}
    captures = summary.get("captures")
    if not isinstance(captures, list) or not captures or not isinstance(captures[-1], dict):
        return report
    ranks = captures[-1].get("ranks")
    if not isinstance(ranks, list):
        return report
    capture = next((row for row in ranks if isinstance(row, dict) and row.get("rank") == rank), None)
    if capture is None:
        return report
    process = {key: _bounded_integer(capture.get(key)) for key in ("pid", "device", "sequence")}
    process.update(rank=rank, exit_code=_bounded_integer(capture.get("exit_code"), -(1 << 31)))
    report.update(process=process, files=_capture_file_metadata(capture))
    folder = root / f"rank-{rank}"
    phase = _preseed_phase(_bounded_evidence_json(folder / "phase.json"), process, native_code)
    report["capture_status"] = "CAPTURE_INCOMPLETE" if phase is None else "CAPTURED"
    if phase is not None:
        report["phase"] = phase
    response = _bounded_evidence_json(folder / "response.json")
    if (process["sequence"] is not None and response.get("schema") == 1
            and response.get("sequence") == process["sequence"] and response.get("ok") is False):
        report["response"] = {"sequence": process["sequence"], "ok": False}
    return report


def write_admission_retry_rank_evidence(output, rows):
    """Persist rank metadata beside the coordinator's retained failed attempt."""
    if not isinstance(rows, (list, tuple)) or not 1 <= len(rows) <= 128:
        return None
    code = rows[0].get("native_code") if isinstance(rows[0], dict) else None
    if not isinstance(code, str) or _NATIVE_CODE.fullmatch(code) is None:
        return None
    try:
        serialized = []
        for rank, row in enumerate(rows):
            if not isinstance(row, dict) or row.get("rank") != rank or row.get("native_code") != code:
                return None
            encoded = json.dumps(row, separators=(",", ":"), allow_nan=False)
            if len(encoded) > _RANK_EVIDENCE_BYTES:
                return None
            serialized.append(encoded)
        root = Path(output) / "failure-evidence"
        root.mkdir(exist_ok=True)
        destination = root / "cluster-ranks.json"
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text('{"schema":1,"ranks":[' + ",".join(serialized) + "]}\n", encoding="utf-8")
        temporary.replace(destination)
    except (OSError, TypeError, ValueError, RecursionError):
        return None
    return destination
