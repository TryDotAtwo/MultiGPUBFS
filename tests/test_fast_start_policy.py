import unittest
from unittest.mock import patch
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.autotune import _choose_size_profile_uncached
class FastPolicy(unittest.TestCase):
 def graph(self):return GraphDefinition.permutation([[1,0,2],[0,2,1]],[0,1,2])
 def select(self,graph,sm_count,allow_specialized=False):
  admission={'devices':[0],'size_profile_capability':1,
             'plan':dict(capacity=50000,batch=64,elements=graph.state_elements,state_bytes=1),
             'inventory':[dict(device=0,sm_count=sm_count,threads_per_sm=1024)]}
  with patch('multigpubfs.autotune._admit',return_value=admission) as admit,patch('multigpubfs.launch.run_graph',side_effect=AssertionError('cold replay')):
   result=_choose_size_profile_uncached(graph,[0],None,3,'native',{},allow_specialized=allow_specialized)
  admit.assert_called_once()
  return result
 def test_conjugate_generators_use_the_same_live_wave_bound(self):
  n=7
  for edge in (0,1):
   swap=list(range(n));swap[edge],swap[edge+1]=swap[edge+1],swap[edge]
   graph=GraphDefinition.permutation([list(range(1,n))+[0],[n-1]+list(range(n-1)),swap],list(range(n)))
   for allow in (False,True):
    result=self.select(graph,5,allow)
    self.assertEqual(result['status'],'FAST_START_LIVE_SIZE_TUNING')
    self.assertTrue(result['online_size_tuning']);self.assertFalse(result['measured'])
    self.assertEqual(self.select(graph,4,allow)['status'],'SMALL_OR_SHORT_WORKLOAD_CONSERVATIVE_PROFILE')
 def test_modular_state_space_uses_the_same_bound(self):
  graph=GraphDefinition.matrix(1,1,[([1],2048)],[1])
  self.assertEqual(self.select(graph,2)['status'],'FAST_START_LIVE_SIZE_TUNING')
  self.assertEqual(self.select(graph,1)['status'],'SMALL_OR_SHORT_WORKLOAD_CONSERVATIVE_PROFILE')
 def test_explicit_history_preserves_selector(self):
  expected={'backend':'generic','status':'SMALL_OR_SHORT_WORKLOAD_CONSERVATIVE_PROFILE'}
  with patch('multigpubfs.autotune._admit',side_effect=AssertionError('unexpected fast admission')),patch('multigpubfs.autotune.choose_profile',return_value=expected) as select:
   p=_choose_size_profile_uncached(self.graph(),[0,1],64,60,'native',{'MGBFS_GENERIC_HISTORY':'sorted'})
  self.assertEqual(p,expected);select.assert_called_once()
