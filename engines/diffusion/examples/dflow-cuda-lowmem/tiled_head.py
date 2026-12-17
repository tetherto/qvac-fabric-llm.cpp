"""Tile only the spatial VAE head; the attention trunk still sees every token."""
import torch


def install_tiled_head(vae, tile=8, halo=9):
    head = vae.model.decoder.conv_up_head
    if head.blocks_per_level != 3 or len(head.upsamples) != 3:
        raise ValueError('Recheck the spatial halo for this VAE architecture')
    original = head.forward

    def forward(features):
        b, _, h, w = features.shape
        result = None
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                y1, x1 = min(y + tile, h), min(x + tile, w)
                # Fixed source shapes reuse convolution workspaces at image edges.
                sh, sw = min(h, tile + 2 * halo), min(w, tile + 2 * halo)
                sy = min(max(0, y - halo), h - sh)
                sx = min(max(0, x - halo), w - sw)
                ey, ex = sy + sh, sx + sw
                rgb = original(features[..., sy:ey, sx:ex].contiguous())
                if result is None:
                    result = torch.empty((b, 3, h * 16, w * 16), dtype=rgb.dtype, device='cpu')
                result[..., y*16:y1*16, x*16:x1*16] = rgb[..., (y-sy)*16:(y1-sy)*16, (x-sx)*16:(x1-sx)*16].cpu()
                del rgb
                torch.cuda.synchronize()
        return result.to(features.device)

    head.forward = forward
    return original
