"""Exact Tensor Core domain; backend is chosen by matched BFS prefix timing."""


def require_generator_plan(plan, env):
 """A generic generator pin applies to both provisioning and execution."""
 requested=env.get("MGBFS_GENERIC_GENERATOR")
 if requested is None:return
 if requested not in ("cuda","gemm"):raise ValueError("INVALID_GENERIC_GENERATOR")
 # Older plans without this field only implement CUDA.
 if plan.get("generator_backend","cuda")!=requested:
  if requested=="gemm":raise RuntimeError("NATIVE_GEMM_CAPABILITY_REQUIRED")
  raise RuntimeError("NATIVE_GENERIC_GENERATOR_MISMATCH")


def gemm_supported(graph):
 a=graph.action
 if a['kind']=='permutation':return 1<=a['degree']<=64 and 1<=len(a['generators'])<=64 and all(0<=v<=255 for v in graph.start)
 return a['kind']=='matrix' and 8<=a['rows']<=64 and a['rows']%8==0 and 1<=a['cols']<=64 and 1<=len(a['generators'])<=64 and all(0<=v<=255 for v in graph.start) and all(1<=g['modulo']<=256 and all(0<=v<=255 for v in g['matrix']) for g in a['generators'])
