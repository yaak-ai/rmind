"""Engine precision check for in-graph camera preprocessing, without PyTorch.

Serving engines carry camera preprocessing as ONNX nodes named `preprocess/*`.
The engine inspector must show none of their layers below fp32. Standard library
only, so `verify_d12_trt.py` can run on a device as a standalone copy next to it.
"""

import re
from collections.abc import Mapping
from typing import Any, Final

SCOPE: Final = "preprocess"
_REDUCED_PRECISION: Final = re.compile(
    r"\b(Half|FP16|BFloat16|BF16|FP8|FP4|Int8|INT8)\b"
)


def precision_violations(engine_information: Mapping[str, Any]) -> list[str]:
    """Engine layers under the `preprocess` scope that read or write anything
    but fp32 / integer tensors, from the TensorRT engine inspector's JSON
    (`LayerInformationFormat.JSON`, detailed profiling verbosity).

    The preprocessing graph holds integers up to 2^23 and pixel coordinates up to
    1920: fp16 turns it into garbage (255 LSB) and bf16 / int8 are worse, so a
    serving engine must have no such layer. A fused layer that mixes preprocessing
    with model layers counts as preprocessing.

    Raises:
        ValueError: If the inspector JSON has no per-layer formats (built
            without detailed profiling verbosity) or no preprocessing layer.
    """
    layers = [
        layer
        for layer in engine_information.get("Layers", [])
        if isinstance(layer, dict)
    ]
    if not layers:
        message = "engine inspector has no layer details (build with detailed profiling verbosity)"
        raise ValueError(message)
    # TensorRT 10 keeps ONNX node names as layer names; TensorRT 11 (Myelin) names
    # its kernels itself and lists the ONNX nodes in `Metadata`
    scoped = [
        layer
        for layer in layers
        if f"{SCOPE}/" in str(layer.get("Name", "")) + str(layer.get("Metadata", ""))
    ]
    if not scoped:
        message = f"no engine layer carries the {SCOPE!r} scope"
        raise ValueError(message)
    violations = []
    for layer in scoped:
        formats = [
            str(tensor.get("Format/Datatype", tensor.get("Datatype", "")))
            for tensor in (*layer.get("Inputs", []), *layer.get("Outputs", []))
        ]
        if any(_REDUCED_PRECISION.search(text) for text in formats):
            violations.append(f"{str(layer.get('Name'))[:120]}: {formats}")
    return violations
