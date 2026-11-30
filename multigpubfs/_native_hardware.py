"""Isolated CUDA driver and optional packaged runtime discovery."""
import ctypes as C,json,sys

class DriverProbeError(RuntimeError):
 pass

def ck(code,operation):
 if not code:return
 driver_failure=((operation in ('cuDriverGetVersion','cuInit') and code in (34,803,804)) or
                 (operation=='cudaGetDeviceCount' and code in (35,36,803,804)))
 error=DriverProbeError if driver_failure else RuntimeError
 raise error(operation+' returned CUDA status '+str(code))

def discover(runtime=None):
 try:lib=C.CDLL('libcuda.so.1')
 except OSError as error:raise DriverProbeError(str(error)) from error
 lib.cuDriverGetVersion.argtypes=[C.POINTER(C.c_int)];lib.cuDriverGetVersion.restype=C.c_int
 version=C.c_int();ck(lib.cuDriverGetVersion(C.byref(version)),'cuDriverGetVersion')
 lib.cuInit.argtypes=[C.c_uint];lib.cuInit.restype=C.c_int;ck(lib.cuInit(0),'cuInit')
 lib.cuDeviceGetCount.argtypes=[C.POINTER(C.c_int)];lib.cuDeviceGetCount.restype=C.c_int
 count=C.c_int();ck(lib.cuDeviceGetCount(C.byref(count)),'cuDeviceGetCount')
 if not 0<count.value<=128:raise RuntimeError('No supported visible CUDA GPU set; run inside the allocated GPU job')
 lib.cuDeviceGet.argtypes=[C.POINTER(C.c_int),C.c_int];lib.cuDeviceGet.restype=C.c_int
 lib.cuDeviceGetAttribute.argtypes=[C.POINTER(C.c_int),C.c_int,C.c_int];lib.cuDeviceGetAttribute.restype=C.c_int
 lib.cuDeviceGetName.argtypes=[C.c_void_p,C.c_int,C.c_int];lib.cuDeviceGetName.restype=C.c_int
 lib.cuDeviceGetPCIBusId.argtypes=[C.c_void_p,C.c_int,C.c_int];lib.cuDeviceGetPCIBusId.restype=C.c_int
 devices=[]
 for logical in range(count.value):
  device=C.c_int();ck(lib.cuDeviceGet(C.byref(device),logical),'cuDeviceGet');cc=[]
  for attribute in (75,76):
   value=C.c_int();ck(lib.cuDeviceGetAttribute(C.byref(value),attribute,device.value),'cuDeviceGetAttribute');cc.append(value.value)
  name=C.create_string_buffer(256);ck(lib.cuDeviceGetName(name,len(name),device.value),'cuDeviceGetName')
  pci=C.create_string_buffer(32)
  pci_status=lib.cuDeviceGetPCIBusId(pci,len(pci),device.value)
  devices.append({'logical_id':logical,'name':name.value.decode(errors='replace'),'compute_capability':cc,
                  'pci_bus_id':None if pci_status else pci.value.decode('ascii')})
 if runtime is not None:
  cudart=C.CDLL(runtime);cudart.cudaGetDeviceCount.argtypes=[C.POINTER(C.c_int)];cudart.cudaGetDeviceCount.restype=C.c_int
  found=C.c_int();ck(cudart.cudaGetDeviceCount(C.byref(found)),'cudaGetDeviceCount')
  if found.value!=count.value:raise RuntimeError('CUDA driver and runtime disagree on visible GPU count')
 return {'driver_api':version.value,'devices':devices}
if __name__=='__main__':
 try:print(json.dumps(discover(*sys.argv[1:])),flush=True)
 except DriverProbeError as error:
  print(json.dumps({'driver_error':str(error)}),flush=True);raise SystemExit(1)
 except Exception as error:print(str(error),file=sys.stderr,flush=True);raise SystemExit(1)
