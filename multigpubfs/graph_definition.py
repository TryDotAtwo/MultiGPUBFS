"""Lossless CayleyPy graph contract. CPU successors are verification oracles only."""
import copy,hashlib,json,os
from functools import cached_property
from pathlib import Path

I64_MIN=-(1<<63);I64_MAX=(1<<63)-1

def wrap_i64(x):
 return ((x+(1<<63))&((1<<64)-1))-(1<<63)

def _integer(x):
 if type(x) is not int or not I64_MIN<=x<=I64_MAX:raise ValueError('GRAPH_INT64_RANGE')
 return x

def _vector(v):
 if not isinstance(v,list):raise ValueError('GRAPH_VECTOR')
 return [_integer(x) for x in v]

def _inverse_action_key(key, n, ring, check):
    """Invert over Z/mZ, including composite m and native wrapping arithmetic."""
    rows = [list(key[i*n:(i+1)*n]) + [int(i == j) for j in range(n)]
            for i in range(n)]
    for col in range(n):
        check()
        # A column may generate the unit ideal without any entry being
        # a unit. Reversible Euclidean row steps produce a gcd pivot.
        for i in range(col + 1, n):
            while rows[i][col]:
                check()
                q = rows[col][col] // rows[i][col]
                rows[col], rows[i] = rows[i], [
                    (a - q*b) % ring for a, b in zip(rows[col], rows[i])]
        try:
            unit = pow(rows[col][col], -1, ring)
        except ValueError:
            return None
        rows[col] = [v * unit % ring for v in rows[col]]
        for i in range(col):
            factor = rows[i][col]
            if factor:
                check()
                rows[i] = [(a - factor*b) % ring for a, b in zip(rows[i], rows[col])]
    return tuple(x for row in rows for x in row[n:])


class GraphDefinition:
 def __init__(self,value):
  self._data=copy.deepcopy(value);self.validate()
 @classmethod
 def permutation(cls,generators,start,*,name='',generator_names=None,expected_max_unique_states=None):
  return cls({'schema':2,'name':name,'generator_names':generator_names or [str(i) for i in range(len(generators))],
   'action':{'kind':'permutation','degree':len(start),'generators':generators},'start':start,'expected_max_unique_states':expected_max_unique_states})
 @classmethod
 def matrix(cls,rows,cols,generators,start,*,name='',generator_names=None,expected_max_unique_states=None):
  return cls({'schema':2,'name':name,'generator_names':generator_names or [str(i) for i in range(len(generators))],
   'action':{'kind':'matrix','rows':rows,'cols':cols,'generators':[{'matrix':list(mx),'modulo':m} for mx,m in generators]},
   'start':start,'expected_max_unique_states':expected_max_unique_states})
 @classmethod
 def from_dict(cls,value):return cls(value)
 @property
 def start(self):return copy.deepcopy(self._data['start'])
 @property
 def action_kind(self):return self._data['action']['kind']
 @property
 def action(self):return copy.deepcopy(self._data['action'])
 @property
 def generator_names(self):return list(self._data['generator_names'])
 @property
 def state_elements(self):return len(self._data['start'])
 @property
 def generator_count(self):return len(self._data['action']['generators'])
 def to_dict(self):return copy.deepcopy(self._data)
 def to_json(self):return json.dumps(self._data,sort_keys=True,separators=(',',':'),ensure_ascii=True)
 def digest(self):
  semantic={k:self._data[k] for k in ('schema','action','start')}
  return hashlib.sha256(json.dumps(semantic,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 def validate(self):
  d=self._data
  if not isinstance(d,dict) or set(d)!={'schema','name','generator_names','action','start','expected_max_unique_states'} or d['schema']!=2:raise ValueError('GRAPH_SCHEMA')
  if not isinstance(d['name'],str):raise ValueError('GRAPH_NAME')
  start=_vector(d['start']);a=d['action']
  if not isinstance(a,dict) or not isinstance(a.get('generators'),list) or not a['generators']:raise ValueError('GRAPH_GENERATORS')
  if not isinstance(d['generator_names'],list) or len(d['generator_names'])!=len(a['generators']) or not all(isinstance(x,str) for x in d['generator_names']):raise ValueError('GRAPH_GENERATOR_NAMES')
  bound=d['expected_max_unique_states']
  if bound is not None and (type(bound) is not int or not 1<=bound<1<<64):raise ValueError('GRAPH_ORBIT_BOUND')
  if a.get('kind')=='permutation':
   n=a.get('degree')
   if set(a)!={'kind','degree','generators'} or type(n) is not int or not 1<=n<=0xffffffff or len(start)!=n:raise ValueError('GRAPH_PERMUTATION_SHAPE')
   expected=list(range(n))
   for g in a['generators']:
    if _vector(g)!=g or sorted(g)!=expected:raise ValueError('GRAPH_PERMUTATION_GENERATOR')
  elif a.get('kind')=='matrix':
   n,m=a.get('rows'),a.get('cols')
   if set(a)!={'kind','rows','cols','generators'} or type(n) is not int or type(m) is not int or min(n,m)<1 or n*m>0xffffffff or len(start)!=n*m:raise ValueError('GRAPH_MATRIX_SHAPE')
   for g in a['generators']:
    if not isinstance(g,dict) or set(g)!={'matrix','modulo'} or len(_vector(g['matrix']))!=n*n:raise ValueError('GRAPH_MATRIX_GENERATOR')
    mod=g['modulo']
    if type(mod) is not int or (mod!=0 and not 2<=mod<=1<<31):raise ValueError('GRAPH_MATRIX_MODULUS')
  else:raise ValueError('GRAPH_ACTION_KIND')
  return self
 def successor(self,state,generator):
  state=_vector(state)
  if len(state)!=self.state_elements or type(generator) is not int or not 0<=generator<self.generator_count:raise ValueError('GRAPH_SUCCESSOR_ARGUMENT')
  a=self._data['action'];g=a['generators'][generator]
  if a['kind']=='permutation':return [state[i] for i in g]
  return self._multiply(g['matrix'],state,a['rows'],a['cols'],g['modulo'])
 @staticmethod
 def _multiply(mx,state,n,m,mod):
  result=[]
  for i in range(n):
   for j in range(m):
    total=wrap_i64(sum(mx[i*n+k]*state[k*m+j] for k in range(n)))
    result.append(total%mod if mod else total)
  return result
 def inverse_closed(self, *, check=None):
  """Exact action-set closure. Never cache an interrupted proof."""
  if check is None:check=lambda:None
  check()
  a=self._data['action'];gs=a['generators']
  if a['kind']=='permutation':
   available=set()
   for g in gs:
    check()
    available.add(tuple(g))
   for g in available:
    check()
    inv=[0]*len(g)
    for i,x in enumerate(g):inv[x]=i
    if tuple(inv) not in available:return False
   return True
  n=a['rows'];mod=gs[0]['modulo']
  if mod and any(not 0<=x<mod for x in self._data['start']):return False
  # Signed wrapping commutes with reduction only for divisors of 2**64.
  # Otherwise prove no overflow on any canonical input before indexing.
  ring=mod or (1<<64)
  keys=set()
  for g in gs:
   check()
   if g['modulo']!=mod:return False
   matrix=g['matrix']
   if mod and mod&(mod-1):
    for i in range(n):
     check()
     if sum(abs(v)*(mod-1) for v in matrix[i*n:(i+1)*n])>I64_MAX:return False
   keys.add(tuple(v%ring for v in matrix))
  paired=set()
  for key in keys:
   if key in paired:continue
   inverse=_inverse_action_key(key,n,ring,check)
   if inverse not in keys:return False
   paired.add(inverse)
  return True
 def xor_orbit(self, *, check=None):
  """Compile exact swap coordinates; cache only a completed analysis."""
  if check is None:return self._xor_orbit
  check()
  if '_xor_orbit' not in self.__dict__:
   from .permutation_coordinates import XorOrbit
   orbit=XorOrbit.compile(self,check=check)
   check()
   self.__dict__['_xor_orbit']=orbit
  return self.__dict__['_xor_orbit']
 @cached_property
 def _xor_orbit(self):
  from .permutation_coordinates import XorOrbit
  return XorOrbit.compile(self)
 def exact_layer_sizes(self,maximum_states):
  """Count layers analytically when certified; otherwise use the bounded oracle."""
  if type(maximum_states) is not int or maximum_states<1:raise ValueError('ORACLE_CAPACITY')
  plan=self.xor_orbit()
  if plan is not None:return plan.count_layers(maximum_states)
  from .workload_geometry import IndependentPermutationLayers, StarTranspositionLayers, transposition_geometry
  geometry=transposition_geometry(self,include_layers=True)
  if geometry is not None and 'layer_sizes' in geometry:return geometry['layer_sizes']
  stars=StarTranspositionLayers.compile(self)
  if stars is not None:return stars.layer_sizes()
  factors=IndependentPermutationLayers.compile(self,complete_transpositions_only=True)
  if factors is not None:return factors.layer_sizes()
  return tuple(map(len,self.exact_layers(maximum_states)))
 def exact_layers(self,maximum_states):
  if type(maximum_states) is not int or maximum_states<1:raise ValueError('ORACLE_CAPACITY')
  seen={tuple(self.start)};frontier={tuple(self.start)};layers=[]
  while frontier:
   layers.append([list(x) for x in sorted(frontier)])
   future=set()
   remaining=maximum_states-len(seen)
   for parent in frontier:
    state=list(parent)
    for generator in range(self.generator_count):
     child=tuple(self.successor(state,generator))
     if child in seen or child in future:continue
     if len(future)==remaining:raise ValueError('ORACLE_CAPACITY')
     future.add(child)
   seen.update(future);frontier=future
  return layers

def _as_python_values(value):
 return value.tolist() if hasattr(value,'tolist') else value

def _lossless_scalar(value):
 # CayleyPy/NumPy scalar conversion must not silently change the graph.
 if isinstance(value,bool):raise ValueError('GRAPH_NONINTEGER_SCALAR')
 try:converted=int(value)
 except (TypeError,ValueError,OverflowError):raise ValueError('GRAPH_NONINTEGER_SCALAR') from None
 if converted!=value:raise ValueError('GRAPH_NONINTEGER_SCALAR')
 return _integer(converted)

def _flatten(value):
 value=_as_python_values(value)
 if isinstance(value,(list,tuple)):
  return [x for item in value for x in _flatten(item)]
 return [_lossless_scalar(value)]

def _cayleypy_matrix(generators, start, options):
 dimension = None
 actions = []
 for generator in generators:
  matrix = _as_python_values(generator.matrix)
  if not isinstance(matrix, (list, tuple)) or not matrix:
   raise ValueError('GRAPH_MATRIX_GENERATOR')
  if dimension is None:
   dimension = len(matrix)
  rows = [_as_python_values(row) for row in matrix]
  if len(rows) != dimension or any(not isinstance(row, (list, tuple)) or len(row) != dimension for row in rows):
   raise ValueError('GRAPH_MATRIX_GENERATOR')
  coefficients = []
  for row in rows:
   for value in row:
    scalar = _as_python_values(value)
    if isinstance(scalar, (list, tuple)):
     raise ValueError('GRAPH_MATRIX_GENERATOR')
    coefficients.append(_lossless_scalar(scalar))
  modulo = _lossless_scalar(_as_python_values(generator.modulo))
  actions.append((coefficients, modulo))
 if dimension is None:
  raise ValueError('GRAPH_GENERATORS')
 if len(start) % dimension:
  raise ValueError('GRAPH_MATRIX_SHAPE')
 return GraphDefinition.matrix(dimension, len(start) // dimension, actions, start, **options)

def from_cayleypy(definition):
 """Preserve CayleyGraphDef generators and start; never substitute a family."""
 if not hasattr(definition,'generators_type'):
  if hasattr(definition,'definition'):definition=definition.definition
  elif hasattr(definition,'graph_def'):definition=definition.graph_def
 kind=definition.generators_type.name;start=_flatten(definition.central_state)
 options={'name':definition.name,'generator_names':list(definition.generator_names)}
 if kind=='PERMUTATION':return GraphDefinition.permutation([_flatten(g) for g in definition.generators_permutations],start,**options)
 if kind=='MATRIX':return _cayleypy_matrix(definition.generators_matrices,start,options)
 raise ValueError('GRAPH_ACTION_KIND')


def _normalize_graph(graph, start=None):
    if isinstance(graph, (str, os.PathLike)):
        source = os.fsdecode(graph)
        graph = json.loads(source if source.lstrip().startswith("{") else Path(source).read_text(encoding="utf-8"))
    if isinstance(graph, dict):
        if "catalog" in graph:
            from .catalog import from_catalog

            graph = from_catalog(graph["catalog"], args=graph.get("args"), kwargs=graph.get("kwargs"))
        else:
            graph = GraphDefinition.from_dict(graph)
    if not isinstance(graph, GraphDefinition):
        graph = from_cayleypy(graph)
    if start is not None:
        graph = GraphDefinition.from_dict(dict(graph.to_dict(), start=_flatten(start)))
    return graph
