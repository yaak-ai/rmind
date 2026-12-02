"""The `lens.*` config resolvers and spec helpers (see `rmind.preprocess`)."""

from collections.abc import Mapping
from typing import Any

from omegaconf import DictConfig, ListConfig, OmegaConf


class LensUnavailableError(ImportError):
    """The lens package (yaak-ai/lens) is needed but not installed."""


def lens_package() -> Any:
    """The lens package, or a clear error naming what needs it.

    Raises:
        LensUnavailableError: If lens is not installed.
    """
    try:
        import lens  # ruff: ignore[import-outside-top-level]  # private yaak-ai/lens
        import lens.bundle  # ruff: ignore[import-outside-top-level, unused-import]
        import lens.cache  # ruff: ignore[import-outside-top-level, unused-import]
        import lens.stages  # ruff: ignore[import-outside-top-level, unused-import]
    except ImportError as error:
        message = (
            "preprocess.spec needs the lens package (yaak-ai/lens): install it into this "
            "environment, e.g. `uv pip install -e <lens checkout>`"
        )
        raise LensUnavailableError(message) from error
    return lens


def plain_spec(spec: Any) -> dict[str, Any]:
    """A lens spec as a plain dict (from a Hydra/OmegaConf node, a mapping, YAML text or a path)."""
    if isinstance(spec, (DictConfig, ListConfig)):
        spec = OmegaConf.to_container(spec, resolve=True)
    if isinstance(spec, Mapping):
        return {str(k): v for k, v in spec.items()}
    return lens_package().load(spec)


def _size(spec: Any) -> tuple[int, int]:
    """(w, h) of the spec's output."""
    lens = lens_package()
    w, h = lens.stages.out_size(lens.validate(plain_spec(spec)))
    return int(w), int(h)


def out_hw(spec: Any) -> list[int]:
    """[h, w] of the spec's output (timm's `img_size` order)."""
    w, h = _size(spec)
    return [h, w]


def grid(spec: Any, patch_size: int) -> list[int]:
    """[rows, cols] of the patch grid.

    Raises:
        ValueError: Unless both sides of the output divide by the patch size.
    """
    w, h = _size(spec)
    p = int(patch_size)
    if p <= 0 or w % p or h % p:
        message = (
            f"preprocess.spec outputs {w}x{h}, which is not a whole number of {p}x{p} patches; "
            f"change the last resize to a multiple of {p} (e.g. {w - w % p}x{h - h % p})"
        )
        raise ValueError(message)
    return [h // p, w // p]


def num_patches(spec: Any, patch_size: int) -> int:
    rows, cols = grid(spec, patch_size)
    return rows * cols


def shape(spec: Any, *lead: int) -> list[int]:
    """The model input tensor shape: `lead` dims + the spec's output (`[3, h, w]` for chw,
    `[h, w, 3]` for hwc), e.g. `${lens.shape:${preprocess.spec},1,6}` -> [1, 6, 3, h, w]."""
    w, h = _size(spec)
    layout = plain_spec(spec).get("output", {}).get("layout", "chw")
    return [*(int(x) for x in lead), *([3, h, w] if layout == "chw" else [h, w, 3])]


def contract_sha256(spec: Any) -> str:
    lens = lens_package()
    return str(lens.contract_sha256(lens.validate(plain_spec(spec))))


def preprocess_spec(node: Any) -> dict[str, Any]:
    """The validated spec of a `preprocess` node: its `spec`, or the lens template named by its
    `template` (e.g. D12's `d12_v1_full`). A bare spec is accepted too.

    Raises:
        ValueError: If the node has both or neither.
    """
    if isinstance(node, (DictConfig, Mapping)) and (
        "spec" in node or "template" in node
    ):
        spec, name = node.get("spec"), node.get("template")
        if (spec is None) == (name is None):
            message = "preprocess needs exactly one of `spec` (a lens spec) or `template` (a name)"
            raise ValueError(message)
        node = template(name) if name is not None else spec
    lens = lens_package()
    return dict(lens.validate(plain_spec(node)))


def template(name: str) -> dict[str, Any]:
    """A frozen lens template (e.g. d12_v1_full) as a plain spec."""
    return dict(lens_package().legacy_spec(str(name)))


def register_resolvers() -> None:
    """Register the `lens.*` resolvers (idempotent)."""
    for name, function in (
        ("lens.out_hw", out_hw),
        ("lens.grid", grid),
        ("lens.num_patches", num_patches),
        ("lens.shape", shape),
        ("lens.contract", contract_sha256),
        ("lens.template", template),
    ):
        OmegaConf.register_new_resolver(name, function, replace=True, use_cache=False)
