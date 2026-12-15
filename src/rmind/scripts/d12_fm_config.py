"""Camera-layout configuration shared by audit and training launchers."""

from omegaconf import DictConfig, OmegaConf

PALLET_TAG_OFFSET_M = 0.5  # the sim pallet's tag, from its centre along +x
GOAL_AXIS_SCALES = (0.1, 1.0, 5.0)  # 1 / m

CAMERA_LAYOUTS: dict[str, tuple[str, ...]] = {
    "forward": ("cam_fork", "cam_left_forward", "cam_right_forward"),
    "backward": ("cam_fork", "cam_left_backward", "cam_right_backward"),
    "fork": ("cam_fork",),
}

# `fast_d12_fm --preset`: overrides of `d12_fm` for simulated 10 Hz jobs. Validation
# windows every 0.5 s (full: every fresh frame). `debug` predicts 6 actions, exactly one
# 5 Hz inference period. Name -> action horizon, overrides.
_FAST: tuple[str, ...] = (
    "lr=3e-4",
    "+frame_repeat=3",
    "datamodule.train.batch_size=8",
    "datamodule.train.num_workers=4",
    "trainer.accumulate_grad_batches=1",
    "model.encoder.checkpoint=false",
)
_SHORT: tuple[str, ...] = (
    *_FAST,
    "lr_warmup_steps=500",
    "datamodule.val.batch_size=32",
    "datamodule.val.num_workers=8",
    "datamodule.val.dataset.samples.pipeline.functions.2.func.stride=15",
    "trainer.val_check_interval=2000",
    "trainer.logger.log_model=false",
)
PRESETS: dict[str, tuple[int, tuple[str, ...]]] = {
    "debug": (6, (*_SHORT, "num_layers=2", "lr_total_steps=4000")),
    "experiment": (50, (*_SHORT, "num_layers=4", "lr_total_steps=15000")),
    "full": (50, (*_FAST, "lr_total_steps=90000")),
}

# The native token-time RTC flow head (docs/d12_native_rtc.md), shared by the RTC
# fine-tune launcher (train_d12_rtc) and RTC-from-scratch training (train_d12_fm
# --fm-head rtc), so both build the identical head.
RTC_FM_HEAD: dict[str, object] = {
    "_target_": "rmind.components.rtc_flow_head.TokenTimeFlowHead",
    "feat_dim": 512,
    "action_dim": 3,
    "action_horizon": 50,
    "channel_dim": 256,
    "channel_hidden_dim": 512,
    "token_hidden_dim": 64,
    "num_layers": 4,
    "max_prefix": 6,
    "time_embedding_mode": "native",
}
RTC_FM_INFERENCE_STEPS = 5


def configure_cameras(config: DictConfig, layout: str) -> None:
    cameras = CAMERA_LAYOUTS[layout]
    config.cameras = list(cameras)
    config.num_cameras = len(cameras)
    config.image_remap = OmegaConf.create({
        camera: ["data", camera] for camera in cameras
    })
    config.wandb.tags = [tag for tag in config.wandb.tags if tag != "three_cameras"] + [
        "single_camera" if len(cameras) == 1 else "three_cameras",
        f"camera_layout:{layout}",
    ]
    config.wandb.notes += f" Camera order: {list(cameras)}."
    if layout == "fork":
        config.wandb.notes = config.wandb.notes.replace(
            "three-camera", "fork-camera-only"
        )


def configure_goal_heading(config: DictConfig, encoding: str = "pose") -> None:
    """Feed the two goal tokens poses, [fwd, lat, cos, sin, valid], with the pallet's and
    the dropoff's heading relative to the ego's. `pose` takes the `*_pose` columns as
    they are; `axis` the uncut `*_pose_m` ones, through `GoalAxis`. The export names its
    inputs after the columns, which tells inference what a model takes."""
    suffix = "pose_m" if encoding == "axis" else "pose"
    paths = config.model.input_transform._args_[0].paths.continuous
    paths.relative_ego_pos = ["data", f"relative_pallet_{suffix}"]
    paths.relative_dropoff_pos = ["data", f"relative_dropoff_{suffix}"]
    embedding = config.relative_position_embedding
    embedding._args_[0].in_features = 5
    if encoding == "axis":
        # two vectors per scale, the doubled angle and the validity flag
        embedding._args_[0].in_features = 4 * len(GOAL_AXIS_SCALES) + 3
        embeddings = config.model.observation_embeddings.modules
        for name, tag_offset in (
            ("relative_ego_pos", PALLET_TAG_OFFSET_M),
            ("relative_dropoff_pos", 0.0),  # the goal is the pallet's centre
        ):
            axis = {
                "_target_": "rmind.components.nn.GoalAxis",
                "tag_offset": tag_offset,
                "scales": list(GOAL_AXIS_SCALES),
            }
            embeddings[name] = {**embedding, "_args_": [axis, *embedding._args_]}
    config.wandb.tags += ["goal_heading", f"goal_encoding:{encoding}"]


def dataset_overrides(layout: str) -> list[str]:
    return ["datamodule=palletjack/d12_fm_backward"] if layout == "backward" else []
