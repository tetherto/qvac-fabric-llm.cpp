"""Keep one pipeline stage resident in CUDA at a time."""
import copy
import ctypes
import os
import time
import torch
from native_model import NativeModel
from tiled_head import install_tiled_head


def add_nested(a, b):
    out=copy.deepcopy(a)
    for key,value in b.items():
        if isinstance(value,dict):
            out[key]=add_nested(out.get(key,{}),value)
        else:
            out[key]=out.get(key,0)+value
    return out


class StagedNativeModel(NativeModel):
    def __init__(self, library, weights, variant):
        self._retired={}
        self._last={}
        self._weights=weights
        self._variant=variant
        self.reloads=0
        self.reload_seconds=0.
        super().__init__(library,weights,variant)

    def info(self):
        current=super().info() if self.handle else {}
        result=copy.deepcopy(current or self._last)
        for key in ('calls','stage_ms','op_profile_ms'):
            result[key]=add_nested(self._retired.get(key,{}),current.get(key,{}))
        for key in ('bridge_ms','graph_builds'):
            result[key]=self._retired.get(key,0)+current.get(key,0)
        result['max_cached_graph_buffer_bytes']=max(self._retired.get('max_cached_graph_buffer_bytes',0),current.get('max_cached_graph_buffer_bytes',0))
        result.update(native_resident=bool(self.handle),native_reloads=self.reloads,native_reload_seconds=self.reload_seconds)
        return result

    def suspend(self):
        if self.handle:
            self._last=super().info()
            self._retired=self.info()
            super().close()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    def run_raw(self,*args,**kwargs):
        if not self.handle:
            started=time.perf_counter()
            self.handle=self.lib.dflow_native_open(os.fsencode(self._weights),self._variant.encode())
            if not self.handle:
                raise RuntimeError(self.lib.dflow_native_error().decode())
            self.reloads+=1
            self.reload_seconds+=time.perf_counter()-started
            if not super().info()['backend'].startswith('CUDA'):
                raise RuntimeError('CUDA is required after reload')
        return super().run_raw(*args,**kwargs)


class StagedVae:
    def __init__(self, root, native, text_encoder, memory):
        from dflow.vae import VAE_REVISION
        self.revision=VAE_REVISION
        self.compiled=False
        self.vae=None
        self.root=root
        self.native=native
        self.text_encoder=text_encoder
        self.memory=memory
        self.decode_seconds=0.

    def decode(self, latents):
        from dflow.vae import DFlowVae
        if not torch.isfinite(latents).all().item():
            raise RuntimeError('Nonfinite latents')
        self.memory.phase('vae_staging')
        self.native.suspend()
        self.text_encoder.to('cpu')
        torch.cuda.empty_cache()
        if self.vae is None:
            self.vae=DFlowVae.from_pretrained(device=torch.device('cuda:0'),compile=False,local_dir=self.root/'models/dinac3_96')
            self.vae.model.encoder.to('cpu')
            install_tiled_head(self.vae)
        else:
            self.vae.model.decoder.to('cuda:0')
        torch.cuda.empty_cache()
        self.memory.phase('vae_decode')
        started=time.perf_counter()
        rgb=self.vae.decode(latents)
        torch.cuda.synchronize()
        self.decode_seconds+=time.perf_counter()-started
        if not torch.isfinite(rgb).all().item():
            raise RuntimeError('Nonfinite decoded image')
        self.vae.model.decoder.to('cpu')
        torch.cuda.empty_cache()
        self.memory.phase('image_conversion')
        return rgb
