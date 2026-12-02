export HOSTNAME := `hostname`
export PYTHONBREAKPOINT := "patdb.debug"
export PATDB_CODE_STYLE := "vim"
export BETTER_EXCEPTIONS := "1"
export LOVELY_TENSORS := "1"
export HYDRA_FULL_ERROR := "1"
export RERUN_STRICT := "1"
export WANDB_DIR := "wandb_logs"
export TORCHDYNAMO_VERBOSE := "1"
export PYTORCH_CUDA_ALLOC_CONF := "expandable_segments:True"

# export PYTHONOPTIMIZE := "1" # incompatible w/ torch.export in 2.10

_default:
    @just --list --unsorted

sync:
    uv sync --all-extras --all-groups --locked

setup: sync
    prek install --overwrite

check:
    uv format --check
    uv run ruff check
    uv check --all-extras

check-git:
    uv run rmind-check-git

# build image tagged with HEAD commit; requires a clean, pushed tree so the tag is truthful
docker-build *ARGS: check-git
    docker build \
        --build-arg COMMIT_SHA=$(git rev-parse HEAD) \
        -t rmind:$(git rev-parse HEAD) \
        {{ ARGS }} .

prek *ARGS:
    prek --all-files {{ ARGS }}

# generate config files from templates with ytt
generate-config:
    ytt --file {{ justfile_directory() }}/config/_templates \
        --output-files {{ justfile_directory() }}/config/ \
        --output yaml \
        --ignore-unknown-comments \
        --strict

train *ARGS: generate-config check-git
    uv run \
        --extra train \
        rmind-train \
        --config-path {{ justfile_directory() }}/config \
        --config-name train.yaml \
        {{ ARGS }}

# train without the git cleanliness check — for docker, where the image is pinned to a commit
train-unsafe *ARGS: generate-config
    uv run \
        --extra train \
        rmind-train \
        --config-path {{ justfile_directory() }}/config \
        --config-name train.yaml \
        {{ ARGS }}

train-debug *ARGS: generate-config
    WANDB_MODE=disabled \
    uv run \
        --extra train \
        rmind-train \
        --config-path {{ justfile_directory() }}/config \
        --config-name train.yaml \
        experiment=yaak/control_transformer/pretrain \
        datamodule=yaak/train_debug \
        ++model.encoder.disable=true \
        {{ ARGS }}

train-action *ARGS: generate-config
    uv run rmind-train \
          --config-path {{ justfile_directory() }}/config \
          --config-name train.yaml \
          experiment=yaak/action_tokenizer/pretrain \
          datamodule=yaak/action_train \
          {{ ARGS }}

predict +ARGS: generate-config
    uv run \
        --extra train --extra predict \
        rmind-predict \
        --config-path {{ justfile_directory() }}/config \
        --config-name predict.yaml \
        {{ ARGS }}

predict-policy-with-permutations +ARGS: generate-config
    uv run \
        --extra train --extra predict \
        rmind-predict \
        --config-path {{ justfile_directory() }}/config \
        --config-name predict.yaml \
        --multirun \
        inference=yaak/control_transformer/policy_with_features_permutation \
        permutation=baseline,speed,cam_front_left,waypoints,all_observations \
        {{ ARGS }}

test *ARGS: generate-config
    uv run \
        --all-extras --group test \
        pytest --capture=no -v {{ ARGS }}

# refresh recorded test snapshots (e.g. training_step_losses.json)
update-snapshots:
    uv run python -m tests.scripts.update_snapshots

export-onnx *ARGS: generate-config
    uv run \
        --extra export \
        rmind-export-onnx \
        --config-path {{ justfile_directory() }}/config \
        --config-name export_onnx.yaml \
        {{ ARGS }}

# builds the engine, then writes <engine>.lens.yaml (the ONNX's lens bundle, bound to the
# engine's and the ONNX's sha256) and a README.md: the engine never travels without its
# preprocessing. Needs an ONNX exported with its lens bundle (lens package installed).
convert-models model engine:
    trtexec \
        --onnx="{{ model }}" \
        --saveEngine="{{ engine }}" \
        --skipInference \
        --avgTiming=16 \
        --memPoolSize=workspace:24G \
        --builderOptimizationLevel=5
    uv run python -m rmind.scripts.bind_engine "{{ engine }}" --onnx "{{ model }}" \
        --prov builder=trtexec "tensorrt=$(trtexec 2>&1 | grep -o 'TensorRT v[0-9]*' | head -1)"

onnxvis *ARGS:
    uvx --python 3.12 --with=ai-edge-model-explorer --from=model-explorer-onnx onnxvis {{ ARGS }}

# start rerun server and viewer
rerun *ARGS:
    uv run rerun --serve-web {{ ARGS }}

clean:
    rm -rf dist outputs lightning_logs wandb artifacts
