# Camera preprocessing as part of the model (`preprocess`)

A trained model is only valid on images made by exactly the preprocessing it was trained with.
rmind keeps that preprocessing in the training config, derives everything else from it, and makes
it travel with the model in every form the model takes. The spec format and the checks come from
[lens](https://github.com/yaak-ai/lens) (private; `docs/spec.md`, `docs/bundle.md` there).

## One place to change it

An experiment that opts in has one `preprocess` node: a lens spec (YAML), or the name of a frozen
lens template.

```yaml
preprocess:
  spec: {lens: 1, input: {...}, ops: [...], output: {...}}   # or: template: d12_v1_full
  patch_size: 16
  cache: {at: 1, check: false, datasheet: null}
```

Everything that depends on it is derived with resolvers registered by `import rmind`:

| resolver                                    | gives             | used for                                      |
| ------------------------------------------- | ----------------- | --------------------------------------------- |
| `${lens.out_hw:${preprocess.spec}}`         | `[h, w]`          | `TimmBackbone.img_size`                       |
| `${lens.grid:${preprocess.spec},16}`        | `[h/16, w/16]`    | `PatchPositionEmbedding2D.grid_size`          |
| `${lens.num_patches:${preprocess.spec},16}` | `h/16 * w/16`     | foresight tokens, `GramAnchoringLoss.patches` |
| `${lens.shape:${preprocess.spec},1,6}`      | `[1, 6, 3, h, w]` | ONNX export input                             |
| `${lens.template:d12_v1_full}`              | a frozen spec     |                                               |

`lens.grid` and `lens.num_patches` fail at startup when the output is not a whole number of
patches. Example: `experiment=yaak/control_transformer/pretrain_lens` (the car control transformer,
256x256 with the crop) and `pretrain_lens_400x224` (no crop, 400x224 = 25 x 14 patches). The second
changes only the spec; `img_size`, `grid_size`, the foresight tokens and the Gram loss follow.
The default `pretrain` config is unchanged.

Fine-tuning: `experiment=yaak/control_transformer/finetune_lens preprocess=<the pretrain's choice>`.
The fine-tuned model takes its image transform from the pretrained checkpoint; the run stops at
startup unless that transform is the `preprocess` spec (`check_model_transform`), so the bundle the
fine-tune writes is always the right one. A model pretrained with the old torchvision transform
cannot be fine-tuned under `preprocess`.

### Changing the preprocessing, step by step

1. Copy `config/preprocess/yaak/control_transformer_256.yaml` (or start from it with
   `defaults: [/preprocess/yaak/control_transformer_256@_here_, _self_]`) and edit `spec.ops`.
1. `python -m lens diff config/preprocess/yaak/control_transformer_256.yaml <new>.yaml --cache-at 1`:
   what changes, the new patch grid, and whether the frames on disk stay valid (retrain only) or
   must be extracted again.
1. `python -m lens preview <new>.yaml --frames <video or PNGs>`: what the model will see, with the
   patch grid on top.
1. Train with `preprocess=<new>`. Sizes, patch grid and patch counts follow; the checkpoint, the
   W&B artifact, the ONNX export and the engine carry the new spec. Serving reads it from the
   engine's sidecar; nothing else is edited.

D12: `d12_frames=kit_png` / `kit_png_full` set `preprocess.template` to the frames' serving
template. The D12 sizes stay literals in the experiment; `train_d12_fm` checks them against the spec.

## Two-level frames

Training frames are the spec's *prefix*: the image after `ops[:at]` (`preprocess.cache.at`). The
model's input transform, `rmind.preprocess.transform.LensTail`, runs the rest (the tail) on each
batch with the lens kernels, so a new crop or final size needs a retrain, not new frames.
`python -m lens diff old.yaml new.yaml --cache-at 1` says which one a change needs.

## The bundle: lens.yaml travels with the model

| form               | what carries the spec                                                            | written by                                                 |
| ------------------ | -------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| checkpoint         | `ckpt["lens"]` (the lens.yaml text)                                              | `LensBundleCallback` (added for any run with `preprocess`) |
| W&B model artifact | `model.ckpt` + `lens.yaml` + `README.md`; metadata `lens.contract_sha256`        | `LensWandbLogger`                                          |
| ONNX               | metadata `lens.yaml`; `model.onnx.lens.yaml`, `lens.yaml`, `README.md` beside it | `export_d12_fm`, `export_onnx`                             |
| TensorRT engine    | `<engine>.lens.yaml` with the engine's, the ONNX's and its weights' sha256       | `just convert-models` (`rmind.scripts.bind_engine`)        |

The README is generated from the run's own config: the W&B run, the rmind and lens commits and the
frame cache's data sheet. The exports refuse a checkpoint without a bundle, or one whose spec is not
the config's (an edited `preprocess` without a retrain). `--lens-from-config` (D12) adopts the
config's spec for a checkpoint trained before bundles and records that in the provenance.

Check any of them: `python -m lens bundle verify <file or directory>`. A lost ONNX sidecar comes
back from the metadata: `python -m lens bundle restore model.onnx`.
