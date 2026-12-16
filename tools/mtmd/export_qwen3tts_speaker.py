#!/usr/bin/env python3
"""Export a variable-length Qwen3-TTS speaker encoder from the libmtmd projector."""

import argparse
import hashlib
from pathlib import Path

from export_qwen3tts_coreml import F, GGUFReader, ct, dequantize, np, torch


# The largest reflection pad is four frames. The engine defaults to 30 s at 24 kHz.
MIN_FRAMES = 5
MAX_FRAMES = 30 * 24000 // 256


class SpeakerEncoder(torch.nn.Module):
    def __init__(self, reader):
        super().__init__()
        tensors = {t.name: t for t in reader.tensors}

        def load(name):
            t = tensors[name]
            return torch.from_numpy(np.array(dequantize(t.data, t.tensor_type), dtype=np.float32, copy=True))

        names = ["a.conv1d.0", "a.conv_out", "a.asp_tdnn", "a.asp_attn", "mm.a.fc"]
        for i in range(1, 4):
            names.extend(f"a.blk.{i}.{k}" for k in ("conv_pw1", "conv_pw2", "se_conv1", "se_conv2"))
            names.extend(f"a.blk.{i}.res2.{j}" for j in range(7))
        for name in names:
            self.register_buffer(name.replace(".", "_") + "_w", load(name + ".weight"))
            self.register_buffer(name.replace(".", "_") + "_b", load(name + ".bias"))

    def conv(self, x, name, dilation=1, pad=0):
        key = name.replace(".", "_")
        if pad:
            x = F.pad(x, (pad, pad), mode="reflect")
        return F.conv1d(x, getattr(self, key + "_w"), getattr(self, key + "_b"), dilation=dilation)

    def forward(self, mels):
        x = F.relu(self.conv(mels, "a.conv1d.0", pad=2))
        blocks = []
        for i, dilation in enumerate((2, 3, 4), start=1):
            prefix = f"a.blk.{i}."
            parts = F.relu(self.conv(x, prefix + "conv_pw1")).split(64, dim=1)
            outputs = [parts[0]]
            for j, part in enumerate(parts[1:]):
                h = part if j == 0 else part + outputs[-1]
                outputs.append(F.relu(self.conv(h, prefix + f"res2.{j}", dilation, dilation)))
            h = F.relu(self.conv(torch.cat(outputs, dim=1), prefix + "conv_pw2"))
            gate = F.relu(self.conv(h.mean(dim=-1, keepdim=True), prefix + "se_conv1"))
            x = x + h * torch.sigmoid(self.conv(gate, prefix + "se_conv2"))
            blocks.append(x)

        x = F.relu(self.conv(torch.cat(blocks, dim=1), "a.conv_out"))
        mean = x.mean(dim=-1, keepdim=True)
        std = ((x - mean).square().mean(dim=-1, keepdim=True) + 1e-12).sqrt()
        stats = torch.cat((x, mean.expand_as(x), std.expand_as(x)), dim=1)
        a = torch.tanh(F.relu(self.conv(stats, "a.asp_tdnn")))
        weights = self.conv(a, "a.asp_attn").softmax(dim=-1)
        mean = (x * weights).sum(dim=-1, keepdim=True)
        std = (((x - mean).square() * weights).sum(dim=-1, keepdim=True) + 1e-12).sqrt()
        return self.conv(torch.cat((mean, std), dim=1), "mm.a.fc").squeeze(-1)


def export_model(mmproj: Path, output: Path):
    reader = GGUFReader(mmproj)
    kind = reader.get_field("clip.gen.audio.projector_type")
    if kind is None or kind.contents() != "qwen3tts_gen":
        raise ValueError("Expected a Qwen3-TTS projector")
    encoder = SpeakerEncoder(reader).eval()
    with torch.inference_mode():
        traced = torch.jit.trace(encoder, torch.zeros(1, 128, 256))
    frames = ct.RangeDim(lower_bound=MIN_FRAMES, upper_bound=MAX_FRAMES, default=256)
    ml = ct.convert(
        traced,
        inputs=[ct.TensorType(name="mels", shape=(1, 128, frames), dtype=np.float32)],
        outputs=[ct.TensorType(name="speaker_embedding", dtype=np.float32)],
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT32,
        skip_model_load=True,
    )
    with mmproj.open("rb") as f:
        ml.user_defined_metadata["qwen3tts_mmproj_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    ml.user_defined_metadata["qwen3tts_speaker_contract"] = "1"
    ml.save(str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mmproj", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    export_model(args.mmproj, args.output)
