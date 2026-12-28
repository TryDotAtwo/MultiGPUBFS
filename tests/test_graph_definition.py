import json,unittest
from types import SimpleNamespace
from unittest.mock import patch
from multigpubfs.graph_definition import GraphDefinition,from_cayleypy

class GraphDefinitionTests(unittest.TestCase):
 def test_directed_and_repeated_labels(self):
  g=GraphDefinition.permutation([[1,2,3,0],[1,0,2,3]],[0,0,1,2])
  self.assertFalse(g.inverse_closed());self.assertEqual(g.successor([0,0,1,2],0),[0,1,2,0])
  layers=g.exact_layers(100);self.assertEqual(sum(map(len,layers)),12)
 def test_rectangular_matrix(self):
  g=GraphDefinition.matrix(2,1,[([1,1,0,1],257)],[256,2])
  self.assertEqual(g.successor([256,2],0),[1,2]);self.assertFalse(g.inverse_closed())
 def test_wrapping_before_modulus(self):
  g=GraphDefinition.matrix(1,1,[([2],7)],[(1<<63)-1])
  self.assertEqual(g.successor(g.start,0),[5])
  h=GraphDefinition.matrix(1,1,[([2],0)],[(1<<63)-1]);self.assertEqual(h.successor(h.start,0),[-2])
 def test_mixed_moduli(self):
  g=GraphDefinition.matrix(1,1,[([2],5),([3],7)],[4])
  self.assertEqual(g.successor([4],0),[3]);self.assertEqual(g.successor([4],1),[5])
 def test_shape_range_and_schema_validation(self):
  for gs,start in [([[0,0]],[0,1]),([[0,1]],[0]),([[0,1]],[0,1<<63])]:
   with self.assertRaises(ValueError):GraphDefinition.permutation(gs,start)
  with self.assertRaises(ValueError):GraphDefinition.matrix(2,1,[([1],3)],[1,2])
  with self.assertRaises(ValueError):GraphDefinition.matrix(1,1,[([1],1)],[1])
 def test_identity_name_independent_order_sensitive(self):
  g=GraphDefinition.permutation([[1,0,2],[0,2,1]],[0,1,2],name='a')
  h=GraphDefinition.permutation([[1,0,2],[0,2,1]],[0,1,2],name='b')
  self.assertEqual(g.digest(),h.digest());self.assertTrue(g.inverse_closed())
  self.assertNotEqual(g.digest(),GraphDefinition.permutation(list(reversed(g.action['generators'])),g.start).digest())
  self.assertEqual(GraphDefinition.from_dict(json.loads(g.to_json())).digest(),g.digest())
 def test_cayleypy_adapter(self):
  x=SimpleNamespace(generators_type=SimpleNamespace(name='PERMUTATION'),generators_permutations=[[1,0]],central_state=[0,0],name='coset',generator_names=['x'])
  g=from_cayleypy(x);self.assertEqual(g.start,[0,0]);self.assertEqual(g.generator_names,['x'])
  x=SimpleNamespace(generators_type=SimpleNamespace(name='MATRIX'),generators_matrices=[SimpleNamespace(matrix=[[1,1],[0,1]],modulo=257)],central_state=[1,2],name='rect',generator_names=['t'])
  self.assertEqual(from_cayleypy(x).successor([1,2],0),[3,2])
 def test_cayleypy_matrix_requires_lossless_moduli_and_square_source_shapes(self):
  first=SimpleNamespace(matrix=SimpleNamespace(tolist=lambda: [[2,1],[0,1]]),
                        modulo=SimpleNamespace(tolist=lambda: 3))
  second=SimpleNamespace(matrix=((1,0),(1,2)),modulo=7.0)
  definition=SimpleNamespace(generators_type=SimpleNamespace(name='MATRIX'),generators_matrices=[first,second],
                             central_state=[4,1],name='mixed-moduli',generator_names=['a','b'])
  graph=from_cayleypy(definition)
  self.assertEqual(graph.generator_names,['a','b'])
  self.assertEqual([graph.successor(graph.start,i) for i in range(2)],[[0,1],[4,6]])
  for bad in (7.5,'7',True,SimpleNamespace(tolist=lambda: [7])):
   with self.subTest(modulo=bad),self.assertRaisesRegex(ValueError,'GRAPH_NONINTEGER_SCALAR'):
    second.modulo=bad
    from_cayleypy(definition)
  second.modulo=7
  for bad in ([[1,0,1,2]],[[1],[0,1,2]],[[[1],[0]],[[1],[2]]]):
   with self.subTest(matrix=bad),self.assertRaisesRegex(ValueError,'GRAPH_MATRIX_GENERATOR'):
    second.matrix=bad
    from_cayleypy(definition)
 def test_bounded_oracle_stops_without_claiming_complete(self):
  g=GraphDefinition.permutation([[1,0,2],[0,2,1]],[0,1,2])
  with patch.object(g,'successor',wraps=g.successor) as successor:
   with self.assertRaisesRegex(ValueError,'ORACLE_CAPACITY'):g.exact_layers(1)
   self.assertEqual(successor.call_count,1)
  self.assertEqual(list(map(len,g.exact_layers(6))),[1,2,2,1])
if __name__=='__main__':unittest.main()

class IndexedInverseClosure(unittest.TestCase):
    def test_composite_ring_and_wrapping_with_label_duplicates(self):
        # Neither first-column entry is a unit mod 6, but A*A = I.
        a = [2, 3, 3, 2]
        self.assertTrue(GraphDefinition.matrix(2, 1, [(a, 6)], [1, 0]).inverse_closed())
        for mod in (0, 6, 7):
            forward = ([1, 1, 0, 1], mod)
            backward = ([1, -1, 0, 1], mod)
            graph = GraphDefinition.matrix(2, 1, [forward, forward, backward], [0, 1])
            self.assertTrue(graph.inverse_closed())
            self.assertFalse(GraphDefinition.matrix(2, 1, [forward], [0, 1]).inverse_closed())
            self.assertFalse(GraphDefinition.matrix(2, 1, [([1, 0, 0, 0], mod)], [0, 1]).inverse_closed())

    def test_large_label_set_admits_history_only_after_closure_proof(self):
        from multigpubfs.memory_admission import TraversalMemory, compile_traversal_arms
        # Repeated labels preserve the action set across the former size cutoff.
        graph = GraphDefinition.permutation([list(range(1024))] * 257, list(range(1024)))
        base = TraversalMemory("segmented24", "batch", "DEFAULT", {"shards": 1})
        def arms(deadline):
            return compile_traversal_arms(
                graph, "balanced", base, lambda _: base,
                {"segmented_hash_history_retention_v1": True}, {}, balanced_key="current",
                automatic=True, compact_allowed=False, save_all_states=False, world=1,
                deadline=deadline)
        self.assertIn("hash_full_history", arms(None))
        expired = arms(0)
        self.assertNotIn("hash_full_history", expired)
        self.assertIn("current", expired)

    def test_action_reduction_is_not_gated_by_state_width(self):
        from multigpubfs.memory_admission import TraversalMemory, reduced_hash_generators
        base = TraversalMemory("segmented24", "batch", "DEFAULT", {})
        caps = dict(segmented_generator_reduction_v1=True,
                    segmented_matrix_generator_reduction_v1=True)
        width = 131073
        move = list(range(1, width)) + [0]
        graphs = (GraphDefinition.permutation([move, move], list(range(width))),
                  GraphDefinition.matrix(1, width, [([2], 3), ([2], 3)], [1]*width))
        for graph in graphs:
            def offer(deadline):
                return reduced_hash_generators(graph, base, caps, {}, save_all_states=False, deadline=deadline)
            self.assertIsNone(offer(0))
            self.assertEqual(offer(None).workers.reduce_generators, "1")
            self.assertEqual(graph.generator_count, 2)

    def test_cancelled_analysis_has_no_cached_verdict(self):
        graph = GraphDefinition.permutation([[1, 0]], [0, 1])
        with self.assertRaises(TimeoutError):
            graph.inverse_closed(check=self.fail_deadline)
        self.assertTrue(graph.inverse_closed())

    @staticmethod
    def fail_deadline():
        raise TimeoutError


class OverflowInverseGuard(unittest.TestCase):
 def test_wrapping_can_fake_modular_inverse(self):
  g=GraphDefinition.matrix(1,1,[([(1<<63)-1],3)],[2]);self.assertEqual(g.successor([2],0),[1]);self.assertFalse(g.inverse_closed())
  for modulus in (0,4):self.assertTrue(GraphDefinition.matrix(1,1,[([(1<<63)-1],modulus)],[2]).inverse_closed())
  self.assertTrue(GraphDefinition.matrix(1,1,[([100],101)],[2]).inverse_closed())

class LosslessAdapterScalars(unittest.TestCase):
 def test_adapter_rejects_fractional_boolean_and_text_labels(self):
  from multigpubfs.graph_definition import _flatten
  for bad in (0.5,True,'1',float('inf'),float('nan')):
   with self.assertRaises(ValueError):_flatten(bad)
  self.assertEqual(_flatten([1.0,-2,3]),[1,-2,3])
  with self.assertRaises(ValueError):_flatten(1<<63)


class AffineCoordinateCertificates(unittest.TestCase):
 def assert_original_graph(self, graph, coordinates, count):
  # Independent original signed-state successor/BFS; no compiled transitions
  # are used to construct the expected states, labels or distance layers.
  expected=[set(map(tuple,layer)) for layer in graph.exact_layers(count)]
  start=coordinates.encode(graph.start)
  frontier,seen,layers={start},{start},[]
  while frontier:
   layers.append({coordinates.decode(rank) for rank in frontier})
   future=set()
   for rank in frontier:
    state=coordinates.decode(rank)
    self.assertEqual(coordinates.encode(state),rank)
    for label in range(graph.generator_count):
     child=coordinates.step(rank,label)
     original=tuple(graph.successor(list(state),label))
     self.assertEqual(coordinates.decode(child),original)
     self.assertEqual(coordinates.encode(original),child)
     future.add(child)
   frontier=future-seen;seen.update(frontier)
  self.assertEqual(layers,expected)
  self.assertEqual(len(seen),count)
  self.assertEqual(coordinates.labels,tuple(graph.generator_names))

 def test_matrix_closure_gains_nonseed_unitriangular_coordinate(self):
  from multigpubfs.affine_coordinates import compile_matrix_coordinates
  identity=[1,0,0,0,1,0,0,0,1]
  first,second=identity.copy(),identity.copy()
  first[1]=second[5]=1
  graph=GraphDefinition.matrix(3,3,[(first,2),(second,2)],identity,generator_names=['E12','E23'])
  coordinates=compile_matrix_coordinates(graph)
  plain=compile_matrix_coordinates(graph,precompress=False)
  self.assertEqual(plain.pivot_columns,(1,2,5))
  self.assertEqual((len(plain.origin),len(coordinates.origin)),(9,3))
  self.assertEqual(coordinates.matrix_structure.variable_entries,(1,2,5))
  self.assertEqual(coordinates.matrix_structure.kind,'unitriangular')
  self.assertEqual(coordinates.domain,8)
  self.assertFalse(coordinates.full_orbit) # Hull, although this particular orbit fills it.
  self.assertEqual(len(coordinates.basis),3) # E13 is still gained by affine closure.
  self.assert_original_graph(graph,coordinates,8)
  self.assert_structural_native_bridge(graph,'upper')

 def test_matrix_dependent_columns_keep_physical_equality_and_constants(self):
  from multigpubfs.affine_coordinates import compile_matrix_coordinates
  row=[1,2,0,1,2,1]
  graph=GraphDefinition.matrix(2,6,[([1,1,0,1],3)],row+row,generator_names=['shear'])
  coordinates=compile_matrix_coordinates(graph)
  plain=compile_matrix_coordinates(graph,precompress=False)
  certificate=coordinates.matrix_structure
  self.assertEqual(certificate.independent_columns,(0,))
  self.assertEqual(certificate.column_coefficients,(tuple(row),))
  self.assertEqual(certificate.precompressed_elements,2)
  self.assertEqual((len(plain.origin),len(coordinates.origin)),(12,1))
  self.assertEqual(certificate.variable_entries,(0,))
  self.assertEqual(certificate.constant_entries,((1,1),))
  self.assertEqual(coordinates.domain,plain.domain)
  self.assertTrue(coordinates.full_orbit) # Restricted map really is a translation.
  self.assert_original_graph(graph,coordinates,3)
  tampered=graph.start;tampered[2]=1
  with self.assertRaisesRegex(ValueError,'COLUMN_SPACE'):coordinates.encode(tampered)
  with self.assertRaisesRegex(ValueError,'CONSTANT_MASK'):coordinates.encode(row+[0]*6)
  bridge=self.assert_structural_native_bridge(graph)
  self.assertEqual(len(bridge.device_metadata),52)
  self.assertEqual(bridge.metadata_floor_bytes,216)

 def test_matrix_common_unitriangular_basis_and_bounded_fallback(self):
  from multigpubfs.affine_coordinates import compile_matrix_coordinates
  identity=[1,0,0,0,1,0,0,0,1]
  lower_first,lower_second=identity.copy(),identity.copy()
  lower_first[3]=lower_second[7]=1
  graph=GraphDefinition.matrix(3,3,[(lower_first,2),(lower_second,2),(identity,2)],identity)
  for search_budget in (100_000,1):
   with self.subTest(search_budget=search_budget):
    coordinates=compile_matrix_coordinates(graph,maximum_basis_work=search_budget)
    certificate=coordinates.matrix_structure
    self.assertEqual(len(coordinates.origin),3)
    self.assertEqual(certificate.basis_search,'CERTIFIED' if search_budget>1 else 'BUDGET_FALLBACK')
    if search_budget>1:
     self.assertEqual(certificate.kind,'unitriangular')
     self.assertNotEqual(certificate.basis_change,((1,0,0),(0,1,0),(0,0,1)))
    self.assert_original_graph(graph,coordinates,8)
  self.assert_structural_native_bridge(graph,'lower')
  # A nonunit triangular action has a variable diagonal and a fixed one.
  diagonal=GraphDefinition.matrix(2,2,[([2,0,0,1],3)],[1,0,0,1])
  coordinates=compile_matrix_coordinates(diagonal)
  self.assertEqual(coordinates.matrix_structure.kind,'triangular')
  self.assertEqual(coordinates.matrix_structure.variable_entries,(0,))
  self.assertFalse(coordinates.full_orbit)
  self.assert_original_graph(diagonal,coordinates,2)
  # Nonunipotent generators with no complete common flag retain exact fallback.
  swap=GraphDefinition.matrix(2,2,[([0,1,1,0],3)],[1,0,0,1])
  coordinates=compile_matrix_coordinates(swap)
  self.assertEqual(coordinates.matrix_structure.basis_search,'NO_COMMON_UNITRIANGULAR_FLAG')
  self.assertEqual(coordinates.matrix_structure.kind,'general-fixed-mask')
  self.assert_original_graph(swap,coordinates,2)

 def test_zero_rank_and_constant_matrix_representations(self):
  from multigpubfs.affine_coordinates import compile_matrix_coordinates
  graphs=[GraphDefinition.matrix(2,3,[([1,1,0,1],3)],[0]*6),
          GraphDefinition.matrix(2,3,[([1,0,0,1],3)],[1,2,0,1,2,0])]
  for graph in graphs:
   with self.subTest(start=graph.start):
    coordinates=compile_matrix_coordinates(graph)
    self.assertEqual(coordinates.origin,())
    self.assertEqual(coordinates.domain,1)
    self.assertTrue(coordinates.full_orbit)
    self.assert_original_graph(graph,coordinates,1)
    self.assert_structural_native_bridge(graph)
    bad=graph.start;bad[0]=(bad[0]+1)%3
    with self.assertRaises(ValueError):coordinates.encode(bad)

 def assert_structural_native_bridge(self,graph,fixture=None):
  from copy import deepcopy
  from pathlib import Path
  from multigpubfs.matrix_native_bridge import CAPABILITY,compile_matrix_structural_bridge
  bridge=compile_matrix_structural_bridge(graph,{CAPABILITY:True})
  self.assertIsNotNone(bridge)
  self.assertEqual(bridge.coordinates.labels,tuple(graph.generator_names))
  self.assertEqual(bridge.graph_digest,graph.digest())
  self.assertEqual(bridge.canonical_native_mode,'matrix')
  self.assertEqual(bridge.coordinates.domain,bridge.canonical.domain)
  self.assertEqual(bridge.metadata_floor_bytes,8+4*len(bridge.device_metadata))
  self.assertTrue(bridge.native_admission_required)
  self.assertEqual(bridge.selection_evidence,'COMPARABLE_MEASURED_WORK_REQUIRED')
  certificate=bridge.certificate()
  self.assertTrue(bridge.validate_native_certificate(certificate))
  for field in ('domain','device_metadata_words','full_reachable_orbit_certified'):
   tampered=deepcopy(certificate)
   tampered[field]=None
   with self.assertRaisesRegex(ValueError,'NATIVE_CERTIFICATE_MISMATCH'):bridge.validate_native_certificate(tampered)
  tampered=deepcopy(certificate)
  tampered['matrix_structure']['physical_projection']=[[]]
  with self.assertRaisesRegex(ValueError,'NATIVE_CERTIFICATE_MISMATCH'):bridge.validate_native_certificate(tampered)
  tampered=deepcopy(certificate)
  tampered['full_reachable_orbit_certified']=int(tampered['full_reachable_orbit_certified'])
  with self.assertRaisesRegex(ValueError,'NATIVE_CERTIFICATE_MISMATCH'):bridge.validate_native_certificate(tampered)
  if fixture:
   expected=json.loads((Path(__file__).parent/'fixtures'/'matrix-structural-native-v1.json').read_text())
   self.assertEqual(certificate,expected[fixture])
   self.assertEqual(list(bridge.device_metadata),expected['device_metadata'][fixture])
  for layer in graph.exact_layers(100):
   for state in layer:
    rank=bridge.coordinates.encode(state)
    control=bridge.canonical_rank(rank)
    self.assertEqual(bridge.structural_rank(control),rank)
    self.assertEqual(bridge.canonical.decode(control),tuple(state))
    for label in range(graph.generator_count):
     self.assertEqual(bridge.canonical_rank(bridge.coordinates.step(rank,label)),bridge.canonical.step(control,label))
  env=bridge.native_environment({'keep':'value'})
  self.assertEqual(env,{'keep':'value','MGBFS_DENSE_AFFINE_COORDINATES':'matrix-structural'})
  for override in ('0','matrix','cyclic'):
   with self.assertRaisesRegex(ValueError,'EXPLICIT_OVERRIDE'):
    bridge.native_environment({'MGBFS_DENSE_AFFINE_COORDINATES':override})
  with self.assertRaisesRegex(ValueError,'LAYOUT_NOT_BOUND'):
   bridge.native_environment({'MGBFS_DENSE_AFFINE_LAYOUT':'{"schema":1}'})
  return bridge

 def test_structural_native_bridge_preserves_capability_deadline_and_unavailable_control(self):
  from multigpubfs.affine_coordinates import AffineBudgetExceeded
  from multigpubfs.matrix_native_bridge import CAPABILITY,compile_matrix_structural_bridge
  graph=GraphDefinition.matrix(2,2,[([1,1,0,1],3)],[1,0,0,1])
  with patch('multigpubfs.matrix_native_bridge.compile_structural_matrix_coordinates') as compile_model:
   self.assertIsNone(compile_matrix_structural_bridge(graph,{}))
   self.assertIsNone(compile_matrix_structural_bridge(graph,{CAPABILITY:1}))
   compile_model.assert_not_called()
  for limits in ({'deadline':0},{'maximum_work':1}):
   with self.subTest(limits=limits),self.assertRaises(AffineBudgetExceeded):
    compile_matrix_structural_bridge(graph,{CAPABILITY:True},**limits)
  with patch('multigpubfs.matrix_native_bridge.compile_matrix_coordinates',
             side_effect=AffineBudgetExceeded('AFFINE_COMPILE_WORK_LIMIT')):
   bridge=compile_matrix_structural_bridge(graph,{CAPABILITY:True})
  self.assertIsNone(bridge.canonical)
  self.assertIsNone(bridge.canonical_certificate())
  self.assertEqual(bridge.canonical_exclusion,'AFFINE_COMPILE_WORK_LIMIT')
  self.assertTrue(bridge.validate_native_certificate(bridge.certificate()))
  with self.assertRaisesRegex(ValueError,'CONTROL_UNAVAILABLE'):bridge.canonical_rank(0)
  with self.assertRaisesRegex(ValueError,'CONTROL_UNAVAILABLE'):bridge.structural_rank(0)
  with patch('multigpubfs.matrix_native_bridge.compile_matrix_coordinates',
             side_effect=AffineBudgetExceeded('AFFINE_COMPILE_DEADLINE')):
   with self.assertRaisesRegex(AffineBudgetExceeded,'DEADLINE'):
    compile_matrix_structural_bridge(graph,{CAPABILITY:True})

 def test_permutation_plane_is_not_a_full_orbit(self):
  from multigpubfs.affine_coordinates import compile_permutation_coordinates
  graph=GraphDefinition.permutation([[1,2,0]],[1,0,0])
  coordinates=compile_permutation_coordinates(graph)
  self.assertEqual((coordinates.prime,coordinates.domain),(2,4))
  self.assertFalse(coordinates.full_orbit)
  self.assert_original_graph(graph,coordinates,3)
  self.assertIn((1,1,1),{coordinates.decode(rank) for rank in range(4)})
  with self.assertRaises(ValueError):coordinates.encode([1,1,0])
  # Symbol labels are exact, including negative values; absent symbols reject.
  signed=GraphDefinition.permutation([[1,2,0]],[-7,100,-7])
  signed_coordinates=compile_permutation_coordinates(signed)
  self.assert_original_graph(signed,signed_coordinates,3)
  with self.assertRaises(ValueError):signed_coordinates.encode([-7,101,-7])

 @staticmethod
 def phase_graph(prime):
  start=[]
  for block in range(3):start.extend([100+block]+[-10-block]*(prime-1))
  start.append(-999)
  rotate,reflect=list(range(len(start))),list(range(len(start)))
  for block in range(3):
   for digit in range(prime):
    rotate[block*prime+digit]=block*prime+(digit+1)%prime
    if block:reflect[block*prime+digit]=block*prime+(-digit)%prime
  return GraphDefinition.permutation([rotate,reflect,rotate.copy(),list(range(len(start)))],start,
                                    generator_names=['R','S','same-action','stay'])

 def test_hidden_prime_translation_from_affine_generators(self):
  from multigpubfs.affine_coordinates import compile_cyclic_phase_coordinates
  from multigpubfs.affine_packed import certificate
  # Neither generator is a translation. Two coupled copies share one digit.
  for p,scale in ((5,-1),(7,2)):
   order=list(range(p))
   order[0],order[2]=order[2],order[0]
   def action(b):
    move=list(range(2*p))
    for base in (0,p):
     for i,j in enumerate(order):
      move[base+j]=base+order[(scale*i+b)%p]
    return move
   seed=[int(i%p==order[0]) for i in range(2*p)]
   graph=GraphDefinition.permutation([action(0),action(1),action(1)],seed)
   coordinates=compile_cyclic_phase_coordinates(graph)
   self.assertEqual(coordinates.domain,p)
   self.assertEqual(len(coordinates.move_linear),3)
   self.assert_original_graph(graph,coordinates,p)
   self.assertTrue(certificate(graph,coordinates)["source_metadata"])

 def test_complete_local_phase_tables_keep_seed_fixing_generators(self):
  from multigpubfs.affine_coordinates import compile_cyclic_phase_coordinates
  for prime in (3,5):
   with self.subTest(prime=prime):
    graph=self.phase_graph(prime)
    self.assertEqual(graph.successor(graph.start,1),graph.start)
    coordinates=compile_cyclic_phase_coordinates(graph)
    self.assertEqual(coordinates.local_verification,'COMPLETE')
    self.assertEqual(coordinates.domain,prime**2)
    self.assertEqual(coordinates.basis,((1,0,0),(0,1,1)))
    self.assertEqual(coordinates.move_deltas[1],(0,0))
    self.assertNotEqual(coordinates.move_linear[1],coordinates.move_linear[0])
    self.assertFalse(coordinates.full_orbit)
    self.assert_original_graph(graph,coordinates,prime**2)
    from multigpubfs.physical_coordinates import certify_affine_basis
    changed=certify_affine_basis(coordinates,((1,1),(0,1)))
    self.assertFalse(changed.full_orbit)
    self.assertNotEqual(changed.M[1],coordinates.M[1])
    import json
    from multigpubfs.physical_coordinates import AffineLayoutPlan
    explicit=AffineLayoutPlan(changed,changed.transform,changed.inverse_transform,(),(0,),(1,),(),
                              None,None,1,'EXPLICIT','UNMEASURED')
    certificate=dict(prime=prime,origin=list(coordinates.origin),pivot_columns=list(coordinates.pivot_columns),
                     basis=[list(row) for row in coordinates.basis],
                     move_linear=[[list(row) for row in matrix] for matrix in coordinates.move_linear],
                     move_deltas=[list(row) for row in coordinates.move_deltas],domain=coordinates.domain,
                     adapter=coordinates.adapter_kind,domain_kind='invariant-affine-hull',
                     full_reachable_orbit_certified=False)
    wire=json.loads(explicit.native_request(certificate))
    self.assertEqual((wire['prime'],wire['r'],wire['transform']),(prime,2,[[1,1],[0,1]]))
    self.assertEqual(explicit.native_lowering,'PENDING_EXPLICIT_LAYOUT_ABI')
    # Full edge/codec conjugacy plus the preceding original BFS proves the
    # same labeled layers without repeating the original graph traversal.
    for rank in range(coordinates.domain):
     state=coordinates.decode(rank);mapped=changed.encode(state)
     self.assertEqual(changed.decode(mapped),state)
     for label in range(graph.generator_count):
      self.assertEqual(changed.decode(changed.step(mapped,label)),tuple(graph.successor(list(state),label)))
    translations=GraphDefinition.permutation([graph.action['generators'][0]],graph.start)
    translation_coordinates=compile_cyclic_phase_coordinates(translations)
    self.assertTrue(translation_coordinates.full_orbit)
    self.assertEqual(translation_coordinates.domain,prime)
    self.assert_original_graph(translations,translation_coordinates,prime)
  # A complete marker-phase action can be a nonaffine permutation. Reject it
  # instead of inferring affinity from f(0),f(1) or an early BFS prefix.
  graph=GraphDefinition.permutation([[1,2,3,4,0],[0,2,1,3,4]],[1,0,0,0,0])
  self.assertIsNone(compile_cyclic_phase_coordinates(graph))

 def test_actual_matrix_arithmetic_and_compile_limits(self):
  from multigpubfs.affine_coordinates import (AffineBudgetExceeded, AffineCoordinates,
                                            compile_matrix_coordinates, compile_permutation_coordinates)
  for graph in (
   GraphDefinition.matrix(1,1,[([1],4)],[1]),
   GraphDefinition.matrix(1,1,[([1],3),([1],5)],[1]),
   GraphDefinition.matrix(1,1,[([1],3)],[3]),
   GraphDefinition.matrix(1,1,[([(1<<63)-1],3)],[2]),
   GraphDefinition.matrix(1,1,[([1],0)],[1]),
  ):
   with self.subTest(graph=graph.to_json()):self.assertIsNone(compile_matrix_coordinates(graph))
  # Signed wrapping preserves parity even when the dot product overflows.
  parity=GraphDefinition.matrix(2,1,[([(1<<63)-1,(1<<63)-1,1,0],2)],[1,1])
  self.assert_original_graph(parity,compile_matrix_coordinates(parity),3)
  odd=GraphDefinition.matrix(1,1,[([-1],5)],[1])
  self.assert_original_graph(odd,compile_matrix_coordinates(odd),2)
  graph=GraphDefinition.permutation([[1,2,0]],[1,0,0])
  for limits in ({'maximum_work':1},{'deadline':0}):
   with self.subTest(limits=limits),self.assertRaises(AffineBudgetExceeded):
    compile_permutation_coordinates(graph,**limits)
  with self.assertRaisesRegex(ValueError,'DIMENSION_LIMIT'):
   compile_permutation_coordinates(graph,maximum_dimension=2)
  with self.assertRaisesRegex(ValueError,'PRIME_REQUIRED'):
   AffineCoordinates.compile(4,[((1,),)],[(1,)],(0,))

 def test_coefficients_remain_exact_beyond_scalar_rank(self):
  from multigpubfs.affine_coordinates import AffineCoordinates
  width=65
  cycle=tuple(tuple(int(column==(row+1)%width) for column in range(width)) for row in range(width))
  coordinates=AffineCoordinates.compile(2,[cycle],[(1,)+(0,)*(width-1)],(0,)*width)
  self.assertEqual(coordinates.domain,1<<65)
  self.assertEqual(coordinates.rank_bits,65)
  source=(0,)*(width-1)+(1,)
  digits=coordinates.encode_digits(source)
  self.assertEqual(coordinates.decode_digits(digits),source)
  self.assertEqual(coordinates.decode_digits(coordinates.step_digits(digits,0)),(1,)+(0,)*62+(1,0))
  with self.assertRaisesRegex(ValueError,'SCALAR_RANK_OVERFLOW'):coordinates.encode(source)
  with self.assertRaisesRegex(ValueError,'SCALAR_RANK_OVERFLOW'):coordinates.decode(0)
