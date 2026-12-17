"""DFlow v0.7 QVAC GGML CUDA denoiser; host staging is timed."""
import ctypes
import json
import math
import os
import torch
from dflow.configuration import DFLOW_2B_CONFIG
from dflow.modeling import PreparedText
from dflow.rope3d import text_rope_rows, joint_rope_rows
from dflow.types import DFlowPath


def position(sin, cos):
    return torch.stack([cos[:, ::2], -sin[:, ::2], sin[:, ::2], cos[:, ::2]], dim=-1).reshape(-1, 64, 2, 2).contiguous()


class NativeModel(torch.nn.Module):
    def __init__(self, library, weights, variant):
        super().__init__()
        self.register_parameter("device_anchor", torch.nn.Parameter(torch.empty(0, device="cuda:0"), requires_grad=False))
        self.config = DFLOW_2B_CONFIG
        self.lib = ctypes.CDLL(str(library))
        self.lib.dflow_native_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        self.lib.dflow_native_open.restype = ctypes.c_void_p
        self.lib.dflow_native_error.restype = ctypes.c_char_p
        self.lib.dflow_native_run_v07.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_float] + [ctypes.c_void_p] * 7
        self.lib.dflow_native_run_v07.restype = ctypes.c_int
        self.lib.dflow_native_info.argtypes = [ctypes.c_void_p]
        self.lib.dflow_native_info.restype = ctypes.c_char_p
        self.lib.dflow_native_close.argtypes = [ctypes.c_void_p]
        self.handle = self.lib.dflow_native_open(os.fsencode(weights), variant.encode())
        if not self.handle:
            raise RuntimeError(self.lib.dflow_native_error().decode())
        if not self.info()["backend"].startswith("CUDA"):
            self.close()
            raise RuntimeError("The image experiment requires GGML CUDA; CPU fallback is rejected")
        self.rope_cache = {}
        self.mask_cache = {}
        self.frequencies = torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float32) / 127)

    def info(self):
        return json.loads(self.lib.dflow_native_info(self.handle))

    def close(self):
        if self.handle:
            self.lib.dflow_native_close(self.handle)
            self.handle = None

    def run_raw(self, inputs, path="full", scale=1.):
        if torch.is_grad_enabled():
            raise RuntimeError("Inference only")
        tensors = {k: v.detach().to(device="cpu", dtype=torch.float32).contiguous() for k,v in inputs.items()}
        n = tensors["latents"].shape[0] if "latents" in tensors else 0
        length = tensors["text"].shape[0]
        if tensors["text"].shape != (length, 2304) or tensors["pe"].shape != (n+length,64,2,2):
            raise ValueError("Invalid native text/RoPE shape")
        if n and (tensors["latents"].shape != (n,96) or tensors["time"].numel() != 256):
            raise ValueError("Invalid native latent/timestep shape")
        for key in ("mask", "base_mask"):
            if key in tensors and tensors[key].shape != ((n+length+31)//32*32,n+length):
                raise ValueError("Invalid native attention mask")
        if path not in ("full", "path_drop"):
            raise ValueError("Unsupported routing")
        output = torch.empty((n,96) if n else (length,2304), dtype=torch.float32)
        pointers = [tensors[k].data_ptr() if k in tensors else None for k in ("latents","text","time","pe","mask","base_mask")]
        status = self.lib.dflow_native_run_v07(self.handle,n,length,int(path != "full"),scale,*pointers,output.data_ptr())
        if status:
            raise RuntimeError(self.lib.dflow_native_error().decode())
        if not torch.isfinite(output).all().item():
            raise RuntimeError("Non-finite native output")
        return output

    @torch.no_grad()
    def prepare_text(self, text):
        if text.tokens.shape[0] != 1:
            raise ValueError("Batch size 1 required")
        if text.key_bias is not None and (text.key_bias != 0).any().item():
            raise ValueError("Prompt emphasis unsupported")
        if text.value_scale is not None and (text.value_scale != 1).any().item():
            raise ValueError("Prompt emphasis unsupported")
        sin,cos = text_rope_rows(self.config,text.tokens.shape[1],device=torch.device("cpu"))
        output = self.run_raw({"text":text.tokens[0],"pe":position(sin,cos)})
        return PreparedText(tokens=output[None],key_bias=None,value_scale=None)

    @torch.no_grad()
    def forward(self,latents,timestep,prepared,*,path,self_attention_query_scale,suffix_caption_bias,register_bias=0.,generator=None):
        if latents.shape[:2] != (1,96) or generator is not None:
            raise ValueError("Only deterministic full/path-drop batch-one forwards are supported")
        if path not in (DFlowPath.FULL,DFlowPath.PATH_DROP) or prepared.key_bias is not None or prepared.value_scale is not None:
            raise ValueError("Unsupported routing/emphasis")
        h,w = latents.shape[2:]
        key = (h,w,prepared.length)
        if key not in self.rope_cache:
            if len(self.rope_cache) >= 4:
                self.rope_cache.clear()
            sin,cos = joint_rope_rows(self.config,text_length=prepared.length,grid_height=h,grid_width=w,device=torch.device("cpu"))
            self.rope_cache[key] = position(sin,cos)
        angles = timestep.detach().cpu().reshape(1,1)*1000*self.frequencies[None]
        inputs = {"latents":latents.flatten(2).transpose(1,2)[0],"text":prepared.tokens[0],
                  "time":torch.cat([torch.sin(angles),torch.cos(angles)],dim=-1),"pe":self.rope_cache[key]}
        if suffix_caption_bias or register_bias:
            mask_key = (*key,suffix_caption_bias,register_bias)
            if mask_key not in self.mask_cache:
                if len(self.mask_cache) >= 4:
                    self.mask_cache.clear()
                length = h*w+prepared.length
                masks = {}
                if register_bias:
                    base = torch.zeros(((length+31)//32*32,length))
                    base[:,length-3:] = register_bias
                    masks["base_mask"] = base
                if suffix_caption_bias:
                    suffix = masks["base_mask"].clone() if register_bias else torch.zeros(((length+31)//32*32,length))
                    suffix[:,h*w:length-3] = suffix_caption_bias
                    masks["mask"] = suffix
                self.mask_cache[mask_key] = masks
            inputs.update(self.mask_cache[mask_key])
        output = self.run_raw(inputs,path=path.value,scale=float(self_attention_query_scale.item()))
        return output.T.reshape(1,96,h,w).to("cuda:0").contiguous(memory_format=torch.channels_last)
