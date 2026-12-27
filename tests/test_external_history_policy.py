import unittest
from multigpubfs import GraphDefinition
from multigpubfs.distributed_launch import _external_variants,_phase_environment,_merge_local_sorted_plans
class ExternalHistoryPolicy(unittest.TestCase):
 def setUp(self):self.g=GraphDefinition.permutation([[1,2,0]],list(range(3)))
 def test_unforced_holds_shards_constant_across_native_lane_range(self):
  v=_external_variants(self.g,{})
  self.assertEqual({p[4] for p in v},{'hash','sorted'})
  self.assertEqual({p[5] for p in v if p[4]=='sorted'},set(range(1,9)))
  self.assertEqual(len({p[0] for p in v if p[4]=='sorted'}),1)
  self.assertEqual({(p[0],p[5]) for p in _external_variants(self.g,{'MGBFS_GENERIC_OWNER_LANES':'3'},hardware_shards=[2,5]) if p[4]=='sorted'},{(5,3)})
  self.assertTrue(all(p[3]=='none' and p[0]>=p[5] for p in v if p[4]=='sorted'))
 def test_sorted_history_alone_does_not_pin_lanes(self):
  variants=_external_variants(self.g,{'MGBFS_GENERIC_HISTORY':'sorted'},hardware_shards=[1,11])
  self.assertEqual({v[5] for v in variants if v[0]==11},set(range(1,9)))
  self.assertEqual(len(variants),len(set(variants)))
 def test_forced_hash_excludes_sorted(self):self.assertEqual({p[4] for p in _external_variants(self.g,{'MGBFS_GENERIC_HISTORY':'hash'})},{'hash'})
 def test_forced_sorted_respects_lane_and_removes_radix(self):
  v=_external_variants(self.g,{'MGBFS_GENERIC_HISTORY':'sorted','MGBFS_GENERIC_OWNER_LANES':'8'})
  self.assertTrue(all(p[4]=='sorted' and p[5]==8 and p[0]>=8 and p[3]=='none' for p in v))
 def test_forced_radix_excludes_sorted_history_candidates(self):self.assertEqual({p[4] for p in _external_variants(self.g,{'MGBFS_GENERIC_SORT':'radix'})},{'hash'})
 def test_sorted_batch_is_a_constraint_at_every_admission(self):
  from multigpubfs.distributed_launch import _external_profile_plans
  def admit(label,inventory,count,requested,*,batch,**kwargs):
   self.assertEqual(batch,7)
   return dict(inventory=inventory,plan=dict(capacity=6 if count==2 else 7,batch=batch))
  env={'MGBFS_GENERIC_HISTORY':'sorted'}
  _,variants,plans,common=_external_profile_plans(self.g,env,[],None,7,admit,False)
  self.assertEqual(common,7)
  self.assertGreater(len(variants),1)
  self.assertTrue(all(v[1]==1 and v[0]!=2 for v in variants))
 def test_phase_environment_isolation(self):
  e={'MGBFS_GENERIC_HISTORY':'hash','MGBFS_GENERIC_OWNER_LANES':'1'}
  v=_phase_environment(e,'parent','none','sorted',8)
  self.assertEqual(e['MGBFS_GENERIC_HISTORY'],'hash');self.assertEqual(v['MGBFS_GENERIC_OWNER_LANES'],'8');self.assertEqual(v['MGBFS_GENERIC_HISTORY'],'sorted')
class LocalSortedPlans(unittest.TestCase):
 def parts(self,world):
  fields={'world':world,'shards':8,'elements':25,'state_bytes':1,'history_layers':3,'history_algorithm':'SORTED_RUNS','owner_lanes':4,'batch':64,'queue_capacity':32,'generator_bytes':300,'parent_transport':True,'sort_candidates':False}
  return [{'graph_digest':'g','device':i%8,'free_bytes':100000,'total_bytes':200000,'plan':dict(fields,capacity=100+i,sorted_owner_bytes=1000+i)} for i in range(world)]
 def test_weighted_capacity_and_duplicate_local_ids_at_128_ranks(self):
  parts=self.parts(128);v=_merge_local_sorted_plans(parts,'g',None)
  self.assertEqual(v['owner_cuts'][0],0);self.assertEqual(v['owner_cuts'][-1],1<<32);self.assertEqual(len(v['rank_plans']),128)
  self.assertTrue(all(a<b for a,b in zip(v['owner_cuts'],v['owner_cuts'][1:])))
 def test_different_native_scratch_sizes_are_preserved(self):
  p=self.parts(2);v=_merge_local_sorted_plans(p,'g',None);self.assertNotEqual(v['rank_plans'][0]['sorted_owner_bytes'],v['rank_plans'][1]['sorted_owner_bytes'])
 def test_shared_geometry_mismatch_rejected(self):
  p=self.parts(2);p[1]['plan']['batch']=32
  with self.assertRaisesRegex(RuntimeError,'TRANSPORT_GEOMETRY'):_merge_local_sorted_plans(p,'g',None)
 def test_rank_graph_mismatch_rejected(self):
  p=self.parts(2);p[1]['graph_digest']='other'
  with self.assertRaisesRegex(RuntimeError,'IDENTITY'):_merge_local_sorted_plans(p,'g',None)
 def test_explicit_capacity_mismatch_rejected(self):
  with self.assertRaisesRegex(RuntimeError,'CAPACITY'):_merge_local_sorted_plans(self.parts(2),'g',100)


class ColdHistoryIdentity(unittest.TestCase):
    def test_only_rank_local_storage_fields_may_differ_after_capability_check(self):
        from multigpubfs.distributed_launch import _segmented_environment_identity
        from multigpubfs.launch import _COLD_HISTORY_ENV, _COLD_HISTORY_RANK_BUDGET

        transport = {"MGBFS_SEGMENT_EXACT_EXCHANGE": "1", "MGBFS_SEGMENT_STRATEGY": "batch"}
        first = dict(transport, **dict(zip(_COLD_HISTORY_ENV, ("/local/a", "1048576", "4194304"))))
        second = dict(transport, **dict(zip(_COLD_HISTORY_ENV, ("/scratch/b", "2097152", "8388608"))))
        self.assertNotEqual(_segmented_environment_identity(first), _segmented_environment_identity(second))
        first[_COLD_HISTORY_RANK_BUDGET] = second[_COLD_HISTORY_RANK_BUDGET] = "1"
        expected = _segmented_environment_identity(first)
        self.assertEqual(expected, _segmented_environment_identity(second))
        self.assertNotEqual(expected, _segmented_environment_identity(transport))
        # Exact coordinate codecs must agree at the consumer handshake too.
        for setting, value in (("MGBFS_DENSE_CYCLIC_PHASE", "1"), ("MGBFS_DENSE_PRIME_PHASE_SPAN", "1"),
                               ("MGBFS_DENSE_AFFINE_COORDINATES", "matrix"), ("MGBFS_DENSE_AFFINE_LAYOUT", "{}"),
                               ("MGBFS_DENSE_AFFINE_BINARY", "1")):
            selected = dict(first, **{setting: value})
            self.assertNotEqual(expected, _segmented_environment_identity(selected))
        second["MGBFS_SEGMENT_EXACT_EXCHANGE"] = "0"
        self.assertNotEqual(expected, _segmented_environment_identity(second))

    def test_archive_budget_values_are_rank_local_but_capping_mode_agrees(self):
        from multigpubfs.distributed_launch import _segmented_environment_identity
        from multigpubfs.host_memory import STATE_ARCHIVE_DISK_ENV

        first, second = ({STATE_ARCHIVE_DISK_ENV: str(limit)} for limit in (4 << 20, 8 << 20))
        identity = _segmented_environment_identity(first, save_all_states=True)
        self.assertEqual(identity, _segmented_environment_identity(second, save_all_states=True))
        self.assertNotEqual(identity, _segmented_environment_identity({}, save_all_states=True))
        self.assertEqual(_segmented_environment_identity(first), _segmented_environment_identity({}))


if __name__=='__main__':unittest.main()
