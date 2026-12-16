#!/usr/bin/env python3
"""Export the streaming Qwen3-TTS waveform decoder from the libmtmd projector."""

import argparse
import hashlib
from pathlib import Path

from export_qwen3tts_coreml import F, GGUFReader, ct, dequantize, np, torch


BLOCKS = ((8, 768), (5, 384), (4, 192), (3, 96))
CHUNKS = (2, 4, 8)
# Entry and final convolutions, plus each transposed-convolution tail and
# three dilated residual convolutions (kernel 7, dilations 1, 3, 9).
HISTORY = 6 * 1024 + sum(c * (stride + 6 * (1 + 3 + 9)) for stride, c in BLOCKS) + 6 * 96


class Decoder(torch.nn.Module):
    def __init__(self, reader):
        super().__init__()
        prefix = "a.gen.wav.dac."
        for tensor in reader.tensors:
            if not tensor.name.startswith(prefix):
                continue
            data = np.array(dequantize(tensor.data, tensor.tensor_type), dtype=np.float32, copy=True)
            if tensor.name.endswith(".weight"):
                if data.ndim == 2:
                    data = data[None, :, :]
                data = data[:, :, None, :]
            self.register_buffer(tensor.name[len(prefix):].replace(".", "_"), torch.from_numpy(data))

    def weight(self, name):
        return getattr(self, name.replace(".", "_"))

    def snake(self, x, name):
        alpha = self.weight(name + ".alpha").reshape(1, -1, 1, 1)
        beta = self.weight(name + ".beta").reshape(1, -1, 1, 1)
        return x + torch.sin(x * alpha).square() * beta

    def forward(self, features, history):
        # Single fixed shape for the ANE. Return causal history at each valid
        # boundary so that padding never leaks into the next chunk.
        states = [[] for _ in CHUNKS]
        span = 4
        cursor = 0

        def previous(channels, width):
            nonlocal cursor
            end = cursor + channels * width
            result = history[cursor:end].reshape(1, channels, 1, width)
            cursor = end
            return result

        def conv(x, name, kernel, channels, dilation=1):
            pad = (kernel - 1) * dilation
            if pad:
                x = torch.cat((previous(channels, pad), x), dim=3)
                for state, frames in zip(states, CHUNKS):
                    start = span * frames
                    state.append(x[:, :, :, start:start + pad].reshape(-1))
            return F.conv2d(x, self.weight(name + ".weight"), self.weight(name + ".bias"), dilation=(1, dilation))

        x = conv(features, "entry", 7, 1024)
        for layer, (stride, channels) in enumerate(BLOCKS):
            name = f"blk.{layer}"
            x = self.snake(x, name + ".snake")
            weight = self.weight(name + ".conv.weight")
            y = F.conv_transpose2d(x, weight, stride=(1, stride))
            # Only the last valid timestep contributes to the overlap tail.
            for state, frames in zip(states, CHUNKS):
                if frames == CHUNKS[-1]:
                    tail = y[:, :, :, -stride:]
                else:
                    end = span * frames
                    last = x[:, :, :, end - 1:end]
                    tail = F.conv_transpose2d(last, weight, stride=(1, stride))[:, :, :, stride:]
                state.append(tail.reshape(-1))
            span *= stride
            head = y[:, :, :, :stride] + previous(channels, stride)
            x = torch.cat((head, y[:, :, :, stride:-stride]), dim=3)
            x = x + self.weight(name + ".conv.bias").reshape(1, -1, 1, 1)
            for index, dilation in enumerate((1, 3, 9)):
                res = f"{name}.res.{index}"
                h = conv(self.snake(x, res + ".act1"), res + ".conv1", 7, channels, dilation)
                x = x + conv(self.snake(h, res + ".act2"), res + ".conv2", 1, channels)
        pcm = conv(self.snake(x, "post_snake"), "post_conv", 7, 96)
        assert cursor == HISTORY
        return pcm.clamp(-1, 1).reshape(-1), torch.cat([torch.cat(state) for state in states])


def export_model(mmproj: Path, output: Path):
    reader = GGUFReader(mmproj)
    kind = reader.get_field("clip.gen.audio.projector_type")
    if kind is None or kind.contents() != "qwen3tts_gen":
        raise ValueError("Expected a Qwen3-TTS projector")
    decoder = Decoder(reader).eval()
    inputs = (torch.zeros(1, 1024, 1, 32), torch.zeros(HISTORY))
    with torch.inference_mode():
        traced = torch.jit.trace(decoder, inputs)
    ml = ct.convert(
        traced,
        inputs=[ct.TensorType(name=k, shape=t.shape, dtype=np.float32) for k, t in zip(("features", "history"), inputs)],
        outputs=[ct.TensorType(name=k, dtype=np.float32) for k in ("pcm", "updated")],
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    with mmproj.open("rb") as f:
        ml.user_defined_metadata["qwen3tts_mmproj_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    ml.user_defined_metadata["qwen3tts_decoder_contract"] = "1"
    ml.save(str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mmproj", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    export_model(args.mmproj, args.output)
