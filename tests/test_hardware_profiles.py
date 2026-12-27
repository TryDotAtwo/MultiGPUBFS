import unittest
from multigpubfs.hardware_profiles import startup_policy,shard_candidates
class HardwareProfiles(unittest.TestCase):
 def test_actual_breakpoints_keep_full_admitted_capacity(self):
  plan=dict(capacity=900000000,table_slots=1025)
  profile=startup_policy([dict(sm_count=29,l2_bytes=4096),dict(sm_count=109,l2_bytes=2048)],plan)
  self.assertTrue({1,2,29,109,3,5}.issubset(profile['shards']))
  self.assertEqual(profile['probe_capacity_per_rank'],plan['capacity'])
  self.assertEqual(startup_policy([],dict(capacity=24))['probe_capacity_per_rank'],24)
 def test_missing_properties_use_legal_interval(self):
  profile=startup_policy([],dict(capacity=1))
  lo,hi=profile['legal_shard_range']
  self.assertTrue(all(lo<=s<=hi for s in profile['shards']))
  self.assertIn(lo,profile['shards'])
  self.assertTrue(any(s*s==lo*hi for s in shard_candidates([],{})))
 def test_only_compatible_layouts_share_trial_costs(self):
  from multigpubfs.hardware_profiles import profile_offer,trial_layout
  base=trial_layout({},1,1024,'full','none','cuda')
  next_map=dict(base,shards=7)
  times=[.0001,.001,.01,.1,1.]
  pilot=dict(trial_layout=base,layer_sizes=[1,10,100,1000,10000,100000],layer_seconds=times,
             wall_seconds=sum(times)+.1,status='INCOMPLETE')
  self.assertFalse(profile_offer([],base,2)['probe'])
  self.assertTrue(profile_offer([],base,3)['probe'])
  self.assertFalse(profile_offer([pilot],base,60)['probe'])
  self.assertTrue(profile_offer([pilot],next_map,60)['probe'])
  self.assertTrue(profile_offer([pilot],dict(base,batch=512),60)['probe'])
  sorted_base=trial_layout(dict(owner_lanes=1,history_algorithm='SORTED_RUNS'),7,512,'full','none','cuda')
  sorted_pilot=dict(pilot,trial_layout=sorted_base)
  lanes=profile_offer([sorted_pilot],dict(sorted_base,owner_lanes=3),60)
  self.assertTrue(lanes['probe'])
  self.assertEqual(lanes['axis'],'owner_lanes')
  self.assertEqual(lanes['value']['observed']['expanded'],sum(pilot['layer_sizes'][1:-1]))
  both=profile_offer([sorted_pilot],dict(sorted_base,owner_lanes=3,shards=8),60)
  self.assertNotIn('value',both)
  changed=profile_offer([pilot],dict(next_map,route={'compact_transport':True}),60)
  self.assertNotIn('value',changed)
  costly=dict(pilot,wall_seconds=10000)
  decision=profile_offer([costly],next_map,float('inf'))
  self.assertFalse(decision['probe'])
  self.assertGreater(decision['value']['overhead_seconds'],9000)
  independent=profile_offer([costly],dict(next_map,transport='parent'),float('inf'))
  self.assertNotIn('value',independent)
  self.assertFalse(independent['probe'])
  self.assertEqual(independent['reason'],'NO_NET_INDEPENDENT_VALUE')
  self.assertTrue(changed['probe'])
  # An inconsistent clock cannot be used to finance a trial on either path.
  for target in (next_map,dict(next_map,transport='parent')):
   self.assertFalse(profile_offer([dict(pilot,wall_seconds=0.)],target,60)['probe'])
  self.assertFalse(profile_offer([pilot],dict(next_map,transport='parent'),3)['probe'])
  self.assertFalse(profile_offer([dict(pilot,status='COMPLETE')],next_map,60)['probe'])
 def test_commit_evidence_uses_inputs_and_phase_reset(self):
  from multigpubfs.hardware_profiles import matched_choice
  a=dict(layer_sizes=[1,7,7,10000000],layer_seconds=[1,.0004,.0004])
  b=dict(a,layer_seconds=[1,.0001,.0005])
  c=dict(a,layer_seconds=[1,.0003,.0003])
  winner,_,receipt=matched_choice([a,b,c],range(1,3))
  self.assertEqual(receipt['inputs'],14)
  self.assertEqual(winner,2)
  self.assertEqual(matched_choice([a,b],range(1,3))[0],0)

class AdmissionInventory(unittest.TestCase):
 def test_snapshot_uses_cpu_plan_not_repeated_device_probe(self):
  import tempfile,json,subprocess
  from unittest.mock import patch
  from multigpubfs import GraphDefinition
  from multigpubfs.autotune import _admit
  calls=[]
  def query(command,**kwargs):calls.append(command);return subprocess.CompletedProcess(command,0,json.dumps({'plan':{'capacity':24}}),'')
  with tempfile.TemporaryDirectory() as d,patch('multigpubfs.autotune.native_query',side_effect=query):
   _admit(GraphDefinition.permutation([[1,0]],[0,1]),[0],None,4,'native',{'_MGBFS_PROFILE_INVENTORY':'[{"device":0,"free_bytes":123}]'},d)
  self.assertEqual(calls[0][1],'graph-plan');self.assertEqual(calls[0][-1],'auto')
