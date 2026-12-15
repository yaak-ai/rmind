"""Camera-layout configuration shared by audit and training launchers."""

from omegaconf import DictConfig, OmegaConf

CAMERA_LAYOUTS: dict[str, tuple[str, ...]] = {
    "forward": ("cam_fork", "cam_left_forward", "cam_right_forward"),
    "backward": ("cam_fork", "cam_left_backward", "cam_right_backward"),
    "fork": ("cam_fork",),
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


def configure_goal_heading(config: DictConfig) -> None:
    """Feed the two goal tokens their `*_pose` columns, [fwd, lat, cos, sin, valid]
    (the pallet's and the dropoff's heading relative to the ego's), under the same
    token and export input names: the export manifest's width (5, not 2) tells
    inference which ones a model takes."""
    paths = config.model.input_transform._args_[0].paths.continuous
    paths.relative_ego_pos = ["data", "relative_pallet_pose"]
    paths.relative_dropoff_pos = ["data", "relative_dropoff_pose"]
    config.relative_position_embedding._args_[0].in_features = 5
    config.wandb.tags += ["goal_heading"]


def dataset_overrides(layout: str) -> list[str]:
    return ["datamodule=palletjack/d12_fm_backward"] if layout == "backward" else []
