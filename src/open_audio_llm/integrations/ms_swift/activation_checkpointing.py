"""Scoped control of Transformers layer checkpointing during one forward pass."""

from contextlib import contextmanager


@contextmanager
def skip_layer_recomputation(layers):
    active = [layer for layer in layers if getattr(layer, "gradient_checkpointing", False)]
    try:
        for layer in active:
            layer.gradient_checkpointing = False
        yield len(active)
    finally:
        for layer in active:
            layer.gradient_checkpointing = True
