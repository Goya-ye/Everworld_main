"""Reusable CUDA point renderer with the same splat/tie rules as the CPU path."""
import numpy as np


class PointRenderer:
    def __init__(self, points, colors, backend='auto', auto_min_points=20000):
        if backend not in ('auto', 'cpu', 'cuda'):
            raise ValueError('render_backend must be auto, cpu or cuda')
        self.backend = 'cpu'
        self.points, self.colors = points, colors
        if backend == 'auto' and len(points) < auto_min_points:
            return
        if backend != 'cpu':
            try:
                import torch
            except ImportError:
                if backend == 'cuda':
                    raise RuntimeError('CUDA rendering requires PyTorch')
            else:
                if torch.cuda.is_available():
                    self.torch = torch
                    # Keep double precision for historical camera geometry and rounding.
                    self.points = torch.as_tensor(np.asarray(points), dtype=torch.float64, device='cuda')
                    self.colors = torch.as_tensor(np.asarray(colors), dtype=torch.uint8, device='cuda')
                    self.backend = 'cuda'
                elif backend == 'cuda':
                    raise RuntimeError('CUDA rendering requested but no CUDA device is available')

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.points = self.colors = None
        if self.backend == 'cuda':
            self.torch.cuda.empty_cache()

    def render(self, c2w, K, width, height, radius=1):
        if width <= 0 or height <= 0 or radius < 0:
            raise ValueError('Invalid rendering dimensions or point radius')
        if self.backend == 'cpu':
            from .geometry import render
            return render(self.points, self.colors, c2w, K, width, height, radius)
        torch = self.torch
        with torch.inference_mode():
            pose = torch.as_tensor(np.asarray(c2w), dtype=torch.float64, device='cuda')
            intrinsic = torch.as_tensor(np.asarray(K), dtype=torch.float64, device='cuda')
            camera = (self.points - pose[:3, 3]) @ pose[:3, :3]
            valid = torch.isfinite(camera).all(1) & (camera[:, 2] > 1e-4)
            q, colors = camera[valid], self.colors[valid]
            uv = q @ intrinsic.T
            uv = torch.round(uv[:, :2] / uv[:, 2:]).to(torch.int64)
            inside = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
            uv, q, colors = uv[inside], q[inside], colors[inside]
            count = len(q)
            flat = uv[:, 1] * width + uv[:, 0]
            nearest = torch.full((height * width,), float('inf'), dtype=torch.float64, device='cuda')
            nearest.scatter_reduce_(0, flat, q[:, 2], reduce='amin', include_self=True)
            # Resolve equal-depth points by original input order, without sorting
            # the cloud. A farther point at the same center cannot win any splat.
            ids = torch.arange(count, device='cuda')
            candidates = torch.where(q[:, 2] == nearest[flat], ids, count)
            winners = torch.full((height * width,), count, dtype=torch.int64, device='cuda')
            winners.scatter_reduce_(0, flat, candidates, reduce='amin', include_self=True)
            center_rgb = torch.zeros((height * width, 3), dtype=torch.uint8, device='cuda')
            occupied = winners < count
            center_rgb[occupied] = colors[winners[occupied]]
            center_rgb = center_rgb.reshape(height, width, 3)
            nearest = nearest.reshape(height, width)
            rgb = torch.zeros_like(center_rgb)
            zbuf = torch.full_like(nearest, float('inf'))
            # Splat only the image-sized winner map, not all points nine times.
            # Strict depth comparison preserves the historical offset tie order.
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    x0, x1 = max(0, -dx), min(width, width - dx)
                    y0, y1 = max(0, -dy), min(height, height - dy)
                    if x0 >= x1 or y0 >= y1:
                        continue
                    source = nearest[y0:y1, x0:x1]
                    target = zbuf[y0+dy:y1+dy, x0+dx:x1+dx]
                    target_rgb = rgb[y0+dy:y1+dy, x0+dx:x1+dx]
                    closer = source < target
                    target_rgb.copy_(torch.where(closer[..., None], center_rgb[y0:y1, x0:x1], target_rgb))
                    target.copy_(torch.where(closer, source, target))
            depth = torch.where(torch.isfinite(zbuf), zbuf, 0).to(torch.float32)
            return rgb.cpu().numpy(), depth.cpu().numpy()
