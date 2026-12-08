"""Bounded, job-scoped reuse of SAM3's prompt-independent image encoder.

Only the image-only ViT trunk outputs are cached, before the feature pyramid.
Detection, text, visual prompts and tracking states still run independently
through SAM's normal reset. The smaller trunk tensors fit long sampled clips
without storing the much larger multi-scale detection/tracking feature maps.
The upstream installation is never modified. Hooks are restored on exit.
"""
from contextlib import AbstractContextManager


class SamImageFeatureCache(AbstractContextManager):
    def __init__(self, detector, max_mib=4096):
        self.detector = detector
        self.limit = int(max_mib * 1024**2)
        self.cache = {}
        self.batch = None
        self.active = None
        self.stats = dict(hits=0, misses=0, stored_frames=0, bytes=0,
                          budget_skips=0, enabled=self.limit > 0)
        self.saved = []

    @staticmethod
    def _copy_tree(value, device):
        import torch
        memo = {}
        size = 0

        def copy(item):
            nonlocal size
            if isinstance(item, torch.Tensor):
                if id(item) not in memo:
                    result = item.detach().to(device=device, copy=True)
                    memo[id(item)] = result
                    size += result.numel() * result.element_size()
                return memo[id(item)]
            if isinstance(item, dict):
                return {k: copy(v) for k, v in item.items()}
            if isinstance(item, list):
                return [copy(v) for v in item]
            if isinstance(item, tuple):
                return tuple(copy(v) for v in item)
            if item is None or isinstance(item, (bool, int, float, str)):
                return item
            raise TypeError(f'Unsupported SAM visual feature type: {type(item).__name__}')

        return copy(value), size

    @staticmethod
    def _nbytes(value):
        import torch
        seen = set()

        def size(item):
            if isinstance(item, torch.Tensor):
                if id(item) in seen:
                    return 0
                seen.add(id(item))
                return item.numel() * item.element_size()
            if isinstance(item, dict):
                return sum(size(v) for v in item.values())
            if isinstance(item, (list, tuple)):
                return sum(size(v) for v in item)
            return 0

        return size(value)

    def _install(self, obj, name, method):
        self.saved.append((obj, name, name in vars(obj), vars(obj).get(name)))
        setattr(obj, name, method)

    def __enter__(self):
        if not self.limit:
            return self
        import torch
        detector = self.detector
        original_get = detector._get_img_feats
        trunk = detector.backbone.vision_backbone.trunk
        original_trunk = trunk.forward

        def get_features(backbone_out, img_ids):
            if 'backbone_fpn' in backbone_out or detector.training or torch.is_grad_enabled():
                return original_get(backbone_out, img_ids)
            batch = backbone_out['img_batch_all_stages']
            if self.batch is not batch:
                self.cache.clear()
                self.stats['bytes'] = 0
                self.batch = batch  # Keep the identity alive; no pointer-reuse hits.
            ids = torch.unique(img_ids) if img_ids.numel() > 1 else img_ids
            device = torch.device(detector.device)
            key = (tuple(ids.tolist()), str(device),
                   torch.is_autocast_enabled(device.type), str(torch.get_autocast_dtype(device.type)))
            previous, self.active = self.active, key
            try:
                return original_get(backbone_out, img_ids)
            finally:
                self.active = previous

        def forward_trunk(*args, **kwargs):
            key = self.active
            if key is not None and key in self.cache:
                self.stats['hits'] += 1
                # Fresh tensors protect the snapshot from downstream writes.
                return self._copy_tree(self.cache[key], detector.device)[0]
            visual = original_trunk(*args, **kwargs)
            if key is not None and key not in self.cache:
                self.stats['misses'] += 1
                size = self._nbytes(visual)
                if self.stats['bytes'] + size <= self.limit:
                    self.cache[key], _ = self._copy_tree(visual, 'cpu')
                    self.stats['bytes'] += size
                    self.stats['stored_frames'] += len(key[0])
                else:
                    # Keep admitted frames instead of thrashing on repeated full
                    # traversals. Uncached frames use unmodified SAM computation.
                    self.stats['budget_skips'] += 1
            return visual

        self._install(detector, '_get_img_feats', get_features)
        self._install(trunk, 'forward', forward_trunk)
        return self

    def __exit__(self, *exc):
        for obj, name, existed, value in reversed(self.saved):
            if existed:
                setattr(obj, name, value)
            else:
                delattr(obj, name)
        self.saved.clear()
        self.cache.clear()
        self.batch = self.active = None
