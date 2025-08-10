# -*- coding: utf-8 -*-

"""
Patches for torch.compile compatibility.

This module marks certain Flash Linear Attention (FLA) utility functions as
"allowed in graph" for torch._dynamo/torch.compile to avoid graph breaks
triggered by Triton device property queries.

Usage:
  import flame.compile_patches as _
  # then construct/compile model
"""

from __future__ import annotations

import torch

try:
    # FLA utils rely on Triton device utilities internally
    from fla.utils import (
        get_multiprocessor_count,
        get_available_device,
        map_triton_backend_to_torch_device,
    )

    # Mark these as safe to keep inside FX graphs to prevent graph breaks
    # during compilation. This allows dynamo to capture them as call_function
    # nodes instead of breaking the graph.
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "allow_in_graph"):
        torch.compiler.allow_in_graph(get_multiprocessor_count)
        torch.compiler.allow_in_graph(get_available_device)
        torch.compiler.allow_in_graph(map_triton_backend_to_torch_device)
except Exception:
    # Best-effort patching; if FLA is not present, silently ignore.
    pass


