"""Strict inference checkpoint loading without initializing overwritten weights."""


def load_inference_model(factory, checkpoint, device='cuda', mode='meta_mmap', mark=None):
    import torch
    mark=mark or (lambda name:None)
    if mode not in ('meta_mmap','standard'):
        raise ValueError('vggt_load_mode must be meta_mmap or standard')
    if mode=='standard':
        model=factory().eval();mark('model_construction')
        model=model.to(device)
        if str(device).startswith('cuda'):torch.cuda.synchronize()
        mark('model_to_cuda')
        weights=torch.load(checkpoint,map_location='cpu',weights_only=True);mark('checkpoint_read')
        model.load_state_dict(weights,strict=True)
        if str(device).startswith('cuda'):torch.cuda.synchronize()
        mark('load_state_dict')
        return model

    with torch.device('meta'):model=factory().eval()
    mark('model_construction')
    weights=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
    mark('checkpoint_read')
    # Standard copy-loading casts to the constructor's dtype. Preserve that
    # behavior when assigning checkpoint tensors instead of copying into them.
    expected=model.state_dict()
    for name,tensor in weights.items():
        if name in expected and tensor.dtype!=expected[name].dtype:
            weights[name]=tensor.to(dtype=expected[name].dtype)
    model.load_state_dict(weights,strict=True,assign=True)
    # The pinned VGGT constructor creates its two nonpersistent normalization
    # buffers on CPU. Never materialize an unknown meta buffer as garbage.
    remaining=[name for name,t in list(model.named_parameters())+list(model.named_buffers()) if t.is_meta]
    if remaining:raise RuntimeError(f'Unmaterialized model tensors after checkpoint load: {remaining}')
    del weights,expected
    mark('load_state_dict')
    model=model.to(device)
    if str(device).startswith('cuda'):torch.cuda.synchronize()
    mark('model_to_cuda')
    return model
