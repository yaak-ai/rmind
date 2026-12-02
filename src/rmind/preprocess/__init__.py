"""Camera preprocessing as part of the training config: one lens spec per experiment.

An experiment that opts in has one top-level `preprocess:` node::

    preprocess:
      spec:          # the lens spec (YAML, yaak-ai/lens docs/spec.md): THE place to change it
        lens: 1
        input: {...}
        ops: [...]
        output: {...}
      patch_size: 16 # the image backbone's patch size
      cache:         # how training frames relate to the spec (see `rmind.preprocess.transform`)
        at: 1        # the frames on disk are the spec's prefix after ops[:at]; the tail runs at load
        check: true  # assert the frame cache's recorded prefix contract (false: unrecorded frames)
        datasheet: null  # where the frame cache is described (goes into the model's README)

Everything that depends on the preprocessing is derived from `preprocess.spec` with the resolvers
registered here (on `import rmind`), never typed a second time::

    img_size: ${lens.out_hw:${preprocess.spec}}                       # [h, w]
    grid_size: ${lens.grid:${preprocess.spec},${preprocess.patch_size}}  # [h / p, w / p]
    patches: ${lens.num_patches:${preprocess.spec},${preprocess.patch_size}}
    _args_: ${lens.shape:${preprocess.spec},1,6}                      # [1, 6, 3, h, w]
    spec: ${lens.template:d12_v1_full}                                # a frozen lens template

`lens.grid` and `lens.num_patches` fail when the output size is not a multiple of the patch size, so
a bad spec stops the run at startup. The resolvers need the `lens` package (yaak-ai/lens, private);
configs that do not use them resolve without it.
"""

from rmind.preprocess.spec import (
    LensUnavailableError,
    contract_sha256,
    grid,
    lens_package,
    num_patches,
    out_hw,
    plain_spec,
    preprocess_spec,
    register_resolvers,
    shape,
    template,
)

__all__ = [
    "LensUnavailableError",
    "contract_sha256",
    "grid",
    "lens_package",
    "num_patches",
    "out_hw",
    "plain_spec",
    "preprocess_spec",
    "register_resolvers",
    "shape",
    "template",
]
