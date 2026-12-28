"""Camera-layout configuration shared by audit and training launchers."""

from copy import deepcopy

from omegaconf import DictConfig, OmegaConf, open_dict

from rmind.data.d12 import ROUTE_HINT

GOAL_AXIS_SCALES = (0.1, 1.0, 5.0)  # 1 / m

CAMERA_LAYOUTS: dict[str, tuple[str, ...]] = {
    "forward": ("cam_fork", "cam_left_forward", "cam_right_forward"),
    "backward": ("cam_fork", "cam_left_backward", "cam_right_backward"),
    "drive_end": ("cam_fork", "cam_left_forward", "cam_right_forward", "cam_forward"),
    "fork": ("cam_fork",),
}

# `fast_d12_fm --preset`: overrides of `d12_fm` for simulated 10 Hz jobs. Validation
# windows every 0.5 s (full: every fresh frame). `debug` predicts 6 actions, exactly one
# 5 Hz inference period. Name -> action horizon, overrides.
BATCH_SIZE = 8
_FAST: tuple[str, ...] = (
    "lr=3e-4",
    "+frame_repeat=3",
    f"datamodule.train.batch_size={BATCH_SIZE}",
    "datamodule.train.num_workers=4",
    "trainer.accumulate_grad_batches=1",
    "model.encoder.checkpoint=false",
    # twice the steps per second, same gradients within rounding
    "model.encoder.attention_impl=flex",
    "+compile_layers=encoder.layers",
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
    # only shows that a run works: it understates what its data can do
    "quick": (50, (*_SHORT, "num_layers=4", "lr_total_steps=15000")),
    "experiment": (50, (*_SHORT, "num_layers=4", "lr_total_steps=45000")),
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

FORK_ENTRY: tuple[str, ...] = ("always", "until-lift")


def configure_cameras(config: DictConfig, layout: str) -> None:
    cameras = CAMERA_LAYOUTS[layout]
    config.cameras = list(cameras)
    config.num_cameras = len(cameras)
    config.image_remap = OmegaConf.create({
        camera: ["data", camera] for camera in cameras
    })
    config.wandb.tags = [tag for tag in config.wandb.tags if tag != "three_cameras"] + [
        {1: "single_camera", 3: "three_cameras", 4: "four_cameras"}[len(cameras)],
        f"camera_layout:{layout}",
    ]
    config.wandb.notes += f" Camera order: {list(cameras)}."
    if layout == "fork":
        config.wandb.notes = config.wandb.notes.replace(
            "three-camera", "fork-camera-only"
        )
    elif layout == "drive_end":
        config.wandb.notes = config.wandb.notes.replace("three-camera", "four-camera")


def configure_goal_heading(
    config: DictConfig, *, fork_entry: str | None = None
) -> None:
    """Feed the two goal tokens the poses of the pallet's centre and of its goal, [fwd m,
    lat m, cos, sin, valid], through `GoalAxis`; with `fork_entry` (`FORK_ENTRY`) the
    pallet's token also tells from which end the forks go in. The export names its inputs
    after the columns, which tells inference what a model takes."""
    paths = config.model.input_transform._args_[0].paths.continuous
    paths.relative_ego_pos = ["data", "relative_pallet_centre_pose_m"]
    paths.relative_dropoff_pos = ["data", "relative_dropoff_pose_m"]
    embedding = config.relative_position_embedding
    # two vectors per scale, the doubled angle and the validity flag
    embedding._args_[0].in_features = 4 * len(GOAL_AXIS_SCALES) + 3
    axis = {
        "_target_": "rmind.components.nn.GoalAxis",
        "scales": list(GOAL_AXIS_SCALES),
    }
    embedding._args_ = [axis, *embedding._args_]
    config.wandb.tags += ["goal_heading", "goal_encoding:axis"]
    if fork_entry:
        paths.relative_ego_pos = ["data", "relative_pallet_entry_pose_m"]
        pallet = deepcopy(embedding)
        pallet._args_[0] = {**axis, "entry": True}
        pallet._args_[1].in_features += 2
        if fork_entry == "until-lift":
            paths.relative_ego_pos[-1] = "relative_pallet_entry_until_lift_pose_m"
            pallet._args_[0] = {**axis, "entry": True, "entry_flag": True}
            pallet._args_[1].in_features += 1
        config.observation_embeddings.relative_ego_pos = pallet
        config.wandb.tags += ["fork_entry", f"fork_entry:{fork_entry}"]


def configure_route_hint(config: DictConfig, ahead: bool | float = True) -> None:
    """Add the route's next reversal and the current leg's direction (`rmind.data.d12.ROUTE_HINT`) as one more observation
    token, through the goals' `GoalAxis` with the heading as it is and the leg as its sixth value: call after
    `configure_goal_heading`."""
    with open_dict(config):
        config.include_route_hint = ahead
        embedding = deepcopy(config.relative_position_embedding)
        embedding._args_[0] = {**embedding._args_[0], "entry": True, "entry_flag": True}
        embedding._args_[1].in_features += 3
        config.model.input_transform._args_[0].paths.continuous[ROUTE_HINT] = ["data", ROUTE_HINT]
        config.observations[ROUTE_HINT] = ["continuous", ROUTE_HINT]
        config.observation_embeddings[ROUTE_HINT] = embedding
        config.num_observations += 1
        config.wandb.tags += [ROUTE_HINT]


def configure_wheel_angle(config: DictConfig) -> None:
    """Add the measured drive wheel angle as one more observation token."""
    with open_dict(config):
        config.include_wheel_angle = True
        paths = config.model.input_transform._args_[0].paths.continuous
        paths.wheel_angle = ["data", "wheel_angle"]
        config.observations.wheel_angle = ["continuous", "wheel_angle"]
        embeddings = config.observation_embeddings
        embeddings.wheel_angle = embeddings.fork_height
        embeddings.wheel_angle._args_[0].in_features = 1
        config.num_observations += 1
        config.wandb.tags += ["wheel_angle"]


def configure_ego_noise(config: DictConfig) -> None:
    """Train on wrong truck poses (`EgoNoise`)."""
    paths = config.model.input_transform._args_[0].paths.continuous
    config.trainer.callbacks.append({
        "_target_": "rmind.data.d12_ego_noise.EgoNoise",
        "column": paths.relative_dropoff_pos[-1],
    })
    config.wandb.tags += ["ego_noise"]


def dataset_overrides(layout: str) -> list[str]:
    return ["datamodule=palletjack/d12_fm_backward"] if layout == "backward" else []
