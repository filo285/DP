"""Streaming MC-dropout estimates for multiclass segmentation (entropy in nats)."""
from contextlib import contextmanager, nullcontext
from dp2.common.uncertainty import ProbabilityAccumulator

import torch
from torch import nn

_DROPOUT_TYPES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d,
                  nn.AlphaDropout, nn.FeatureAlphaDropout)


def _cacheable_head(model):
    """Only the project's standard ResNet U-Net has a verified deterministic trunk."""
    from segmentation_models_pytorch import Unet
    from segmentation_models_pytorch.encoders.resnet import ResNetEncoder
    if type(model) is not Unet or type(model.encoder) is not ResNetEncoder:
        return None
    head = model.segmentation_head
    if (model.classification_head is not None or type(head) is not nn.Sequential
            or not isinstance(head[0], nn.Dropout2d) or head[0].inplace):
        return None
    head_modules = set(head.modules())
    if any(isinstance(m, _DROPOUT_TYPES) for m in model.modules() if m not in head_modules):
        return None
    return head


@contextmanager
def dropout_inference(model):
    """Enable only dropout; restore every module's original mode even on failure."""
    modules = list(model.modules())
    states = [m.training for m in modules]
    dropout_types = _DROPOUT_TYPES
    if not any(isinstance(m, dropout_types) and 0 < m.p < 1 for m in modules):
        raise ValueError("MC dropout requires an existing dropout layer with 0 < p < 1")
    try:
        model.eval()
        for m in modules:
            if isinstance(m, dropout_types):
                m.train()
        yield
    finally:
        for m, state in zip(modules, states):
            m.training = state


@torch.inference_mode()
def mc_dropout_predict(model, images, passes=30, seed=None, valid_mask=None, cache_features=True,
                       capture_extremes=False, postprocess=None):
    """Average softmax probabilities, never logits or integer class labels.

    Welford accumulation needs O(B*C*H*W) memory regardless of pass count.
    A seed gives repeatability for a fixed batch/device and preserves caller RNG.
    Standard ResNet U-Nets reuse deterministic decoder features within this call.
    Other architectures (or dropout outside the head) use full forward passes.
    """
    if isinstance(passes, bool) or not isinstance(passes, int) or passes < 2:
        raise ValueError("passes must be an integer >= 2")
    devices = [images.device.index if images.device.index is not None else torch.cuda.current_device()] if images.is_cuda else []
    rng_context = torch.random.fork_rng(devices=devices) if seed is not None else nullcontext()
    with rng_context, dropout_inference(model):
        if seed is not None:
            torch.random.default_generator.manual_seed(seed)
            for device in devices:
                torch.cuda.default_generators[device].manual_seed(seed)
        accumulator = ProbabilityAccumulator(valid_mask=valid_mask, capture_extremes=capture_extremes,
                                             postprocess=postprocess)
        head = _cacheable_head(model) if cache_features else None
        if head is None:
            for _ in range(passes):
                accumulator.update_logits(model(images))
        else:
            features = []
            handle = head.register_forward_pre_hook(lambda module, args: features.append(args[0]))
            try:
                accumulator.update_logits(model(images))
            finally:
                handle.remove()
            for _ in range(passes - 1):
                accumulator.update_logits(head(features[0]))
        return accumulator.result()
