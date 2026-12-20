import re
import unittest
from pathlib import Path
class StartupTrace(unittest.TestCase):
 def test_trace_disabled_without_diagnostic_flag(self):
  source=Path('crates/mgbfs-runtime/src/job_phase.rs').read_text()
  self.assertRegex(source,r'if\s+let\s+Some\(path\)\s*=\s*std::env::var_os\("MGBFS_DIAGNOSTIC_TRACE_FILE"\)\s*\{')
 def test_inventory_checkpoints_precede_calls(self):
  text=Path('crates/mgbfs-runtime/src/generic_session.rs').read_text()
  arm=re.search(r'Some\("inventory"\)\s*=>\s*\{(.*?)Some\("graph-local-plan"\)',text,re.S)
  self.assertIsNotNone(arm)
  source=arm.group(1)
  for phase,call in [('inventory-cudaSetDevice','cudaSetDevice('),('inventory-cudaMemGetInfo','cudaMemGetInfo('),('inventory-hardware-info','mgbfs_generic_hardware_info(')]:
   self.assertLess(source.index(f'job_phase::set("{phase}")'),source.index(call))
 def test_thread_probe(self):
  import tempfile
  from multigpubfs.diagnostics import _component
  with tempfile.TemporaryDirectory() as folder:
   self.assertTrue(_component('thread',Path(folder),None,None,5)['thread_start_join_verified'])
