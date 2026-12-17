"""Sample NVIDIA process memory, including native GGML and PyTorch allocations."""
import json,os,resource,subprocess,threading,time
from pathlib import Path

class PeakMemory:
    def __init__(self,output,interval=0.2):
        self.output=Path(output);self.interval=interval;self.current_phase='loading'
        self.started=time.monotonic();self.pid=os.getpid();self.samples=[];self.errors=set()
        self.stop_event=threading.Event();self.lock=threading.Lock()
        self.sample();self.thread=threading.Thread(target=self._loop,daemon=True);self.thread.start()
    def sample(self):
        with self.lock:
            try:
                query=subprocess.run(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_gpu_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=5)
                devices={}
                for line in query.stdout.splitlines():
                    parts=[p.strip() for p in line.split(',')]
                    if len(parts)!=3 or parts[0]!=str(self.pid):continue
                    if parts[2] in ('N/A','[N/A]'):raise RuntimeError('Process GPU memory unavailable')
                    devices[parts[1]]=int(parts[2])*1024**2
                if len(devices)>1:raise RuntimeError('Unexpected multi-GPU inference process')
                self.samples.append({'seconds':time.monotonic()-self.started,'phase':self.current_phase,'process_gpu_allocated_bytes':sum(devices.values()),'gpu_uuid':next(iter(devices),None)})
            except Exception as exc:self.errors.add(repr(exc))
    def phase(self,name):
        self.sample()
        with self.lock:self.current_phase=name
        self.sample()
    def _loop(self):
        while not self.stop_event.wait(self.interval):self.sample()
    def finish(self):
        self.sample();self.stop_event.set();self.thread.join()
        phases={}
        for row in self.samples:phases[row['phase']]=max(phases.get(row['phase'],0),row['process_gpu_allocated_bytes'])
        self.output.write_text(''.join(json.dumps(s)+'\n' for s in self.samples))
        return {'sampling_interval_seconds':self.interval,'sample_count':len(self.samples),'process_gpu_peak_bytes':max((s['process_gpu_allocated_bytes'] for s in self.samples),default=0),'gpu_peak_by_phase_bytes':phases,'gpu_uuids':sorted({s['gpu_uuid'] for s in self.samples if s['gpu_uuid']}),'process_os_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'errors':sorted(self.errors),'scope':'nvidia-smi/NVML per-process used GPU memory, includes native GGML, CUDA contexts/workspaces, PyTorch tensors and reserved allocator caches. MiB accounting and 0.2s target sampling can miss brief peaks; subprocess query time extends the sampling period. PyTorch peaks are separate and must not be added to this total.'}
