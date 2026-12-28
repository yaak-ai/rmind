"""Build an rbyte sample table from a D12 job: `data.mcap` + per-camera directories.

`D12RowTableBuilder` and `D12EpisodeWindower` are pipefunc stages driven from
`config/_templates/dataset/palletjack/d12.lib.yml`: per job, the builder decodes the
mcap into a per-frame row table, a DuckDB stage in the config turns the world-frame
positions into the ego-frame intention tokens, the windower slices sliding
episodes, and the pipeline concatenates jobs. There is no sample parquet on disk -
samples are built at load time, so adding a signal is a config change and nothing
can go stale. The clock reasoning below is the whole reason the row builder is
Python and not a DuckDB query.

Job layout (`/nasa/data/d12/yaak/{job-id}/`):

    data.mcap                            protobuf + zstd, palleter.* schemas, as
                                         recorded - NOT read for training
    data_for_training.mcap               the same, with steering sign-corrected
                                         to the 2026-10-02 convention (08-25 and
                                         09-10 recorded it negated); `MCAP_FILE`
    job-id.txt                          the recording's UUID
    {camera}/video.mp4                   h264 1920x1080, one per camera
    {camera}/frame_info_{camera}.txt     "w,h,codec" then one ns stamp per frame
    {camera}/frames/{W}x{H}/%06d.jpg     what training reads, from
                                         `scripts/extract_d12_frames.sh`

Job directories are named by datetime (`2026-08-25--13-44-11`), which is what the
sample table records as `input_id`.

Actuations come from the mcap and are already in convenient units:

    traction   linde/traction.traction_pct            percent -> /100 -> [-1, 1]
    steering   lindelot/adc.steering_angle_normalised  already [-1, 1]
    fork1      linde/fork.fork1_pct                    percent -> /100 -> [-1, 1]
    speed      lindelot/vehicle_state.speed            m/s, for the speed token

Observations (model inputs, not targets):

    speed                 lindelot/vehicle_state.speed             m/s
    fork_above_300        lindelot/vehicle_state.fork_above_300    bool -> 0.0 / 1.0
    relative_ego_pos      rtls/pose + rtls/pallet_pose     WORLD ego, pallet, target
    relative_dropoff_pos  rtls/pose + dropoff.parquet      -> ego frame IN THE CONFIG
    relative_pallet_pose  the same + the pallet / dropoff  (+ their headings, where
    relative_dropoff_pose headings                          known)
    relative_pallet_centre_pose_m   the same poses in metres, uncut, the pallet's of
    relative_dropoff_pose_m         its centre instead of its tag
    relative_pallet_entry_pose_m    the centre with the heading of the forks inside it
    relative_pallet_entry_until_lift_pose_m   the same, and 1 until the first lift

The two `relative_*` tokens are the intention (see the constants block). This
module does NOT compute them: it emits the WORLD-frame ego pose, live pallet
position, and the precomputed dropoff target, and the dataset config's DuckDB
stage rotates them into the vehicle frame and scales them - the same split the car
model uses for waypoints. The row builder and the episode windower are two
pipefunc stages with that transform in between.

`fork_above_300` is a height switch on the mast: whether the fork is raised past
300 mm. It is recorded together with a `_valid` companion, which is False for the
first second or so of a job before the ECU has answered - those rows are dropped
rather than passed off as a confident False, since "not lifted" and "don't know
yet" are different states and the model would learn the wrong thing from the
conflation. `fork_above_1300` exists in the same message but is constant on the
jobs recorded so far, so it is not carried.

CLOCKS -- the one thing to understand here. Three timebases are in play:

  * mcap `log_time`, which every signal shares. This is the join clock.
  * `frame_info` stamps, which are a DIFFERENT epoch (~160 s offset on the job
    this was written against) AND synthesized at exactly nominal fps, so they
    carry no real per-frame timing.
  * the video's own PTS, likewise rewritten to exactly nominal fps by the muxer.

So neither the video nor `frame_info` can say which real capture an encoded frame
is. The bridge is the mcap's own `cam_{camera}/frame` topic, which pairs a real
`log_time` with each published frame -- but there are typically MORE of those than
encoded frames (13 more, on the reference job), because captures get published and
then dropped before encoding. Anchoring at the first frame and at the last
disagreed by exactly those 13 frames, so the drops are not all at one end.

`--pairing index` therefore pairs encoded frame i with the i-th published frame,
which is exact iff every drop is at the tail. `_pairing_skew` measures and reports
the disagreement so a malformed job is visible rather than silently misaligned;
anything beyond `--max-skew-s` is refused. The real fix belongs upstream: have the
recorder stamp encoded frames from the capture clock, and this whole problem goes
away.
"""

import hashlib
import itertools
import json
import os
import zlib
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Final, NamedTuple, final

import numpy as np
import polars as pl
from mcap.reader import make_reader
from mcap.well_known import MessageEncoding
from pydantic import InstanceOf, validate_call
from rbyte.samples.mcap import ProtobufDecoderFactory
from structlog import get_logger

if TYPE_CHECKING:
    from mcap.records import Message, Schema

logger = get_logger(__name__)

CAMERAS: Final = ("cam_fork", "cam_left_forward", "cam_right_forward")

# the training copy of each job's recording (see the job layout above)
MCAP_FILE: Final = "data_for_training.mcap"

# a skew needs at least two frames to be measurable
MIN_FRAMES_FOR_SKEW: Final = 2


class Signal(NamedTuple):
    """One scalar column of the sample table, and where it comes from.

    Everything lands as float32 whatever the wire type, because that is what the
    model's continuous inputs and Gaussian heads take.
    """

    topic: str
    field: str
    scale: float = 1.0
    dtype: pl.DataType = pl.Float32()
    # companion boolean field that says the reading is meaningful; rows where it
    # is False are dropped rather than trusted
    valid_field: str | None = None


# column name -> source. Scale brings percent to [-1, 1].
SIGNALS: Final = {
    "traction": Signal("linde/traction", "traction_pct", 0.01),
    "steering": Signal("lindelot/adc", "steering_angle_normalised"),
    "fork1": Signal("linde/fork", "fork1_pct", 0.01),
    "speed": Signal("lindelot/vehicle_state", "speed"),
    "fork_above_300": Signal(
        "lindelot/vehicle_state",
        "fork_above_300",
        dtype=pl.Boolean(),
        valid_field="fork_above_300_valid",
    ),
}

# optional input (`include_wheel_angle`): the MEASURED drive wheel angle, + = left, about
# +-90 deg at full lock; `steering` is the command
WHEEL_ANGLE: Final = {"wheel_angle": Signal("linde/wheel_angle", "angle_deg", 1 / 90)}

# alternative traction sources, selectable with --traction-source
TRACTION_SOURCES: Final = {
    "reported": ("linde/traction", "traction_pct"),
    "applied": ("lindelot/applied", "traction_pct"),
    "command": ("lindelot/vehicle_state", "traction_command_pct"),
}

# --- intention: two ego-frame position tokens -----------------------------------
#
# The RTLS topics carry the vehicle pose (`rtls/pose`) and the pallet position
# (`rtls/pallet_pose`) in ONE world frame, in metres (gnss is all-zero indoors and
# unused). `rtls/*` is the unified topic every training mcap carries, whatever
# system recorded it: on 2026-08-25 it holds the pozyx fixes (`source` 2), on
# 2026-09-10 it is bit-identical to the legacy `qorvo/*` topics (`source` 1), and
# from 2026-10-02 on it is the only one. Never read `qorvo/*` or `pozyx/*`.
#
# `relative_ego_pos` points the model at the pallet to pick up;
# `relative_dropoff_pos` at where to leave it - the dropoff, which is NOT a
# sensor reading and comes from `dropoff.parquet` (written by
# `scripts.prepare_dropoff`, joined by time so it can vary within a job). This
# module emits both targets and the ego pose in WORLD metres; the dataset config
# translates by -ego, rotates by -heading and scales to ~[-1, 1], so the frame
# transform lives in one place, exactly as the car model's waypoints.
#
# `rtls/pose` carries heading (CCW from +x, degrees; `has_heading` is set on every
# fix recorded so far), which the config's rotation depends on. Fixes the RTLS
# itself flagged `rejected` (~1% on some 2026-08-25 jobs) are dropped before the
# join, so the nearest-in-time join falls back to a neighbouring good fix.
#
# The pallet and dropoff HEADINGS (degrees, the same convention) are optional:
# `rtls/pallet_pose` carries one only where `has_heading` (the sim's physics
# pallet; a single real UWB tag has none), `dropoff.parquet` only with a
# `heading_deg` column (the heading to set the pallet down at). Unknown is null;
# the config turns them into the `*_pose` tokens' (cos, sin, valid).
#
# These are inputs, never targets.
POSE_TOPIC: Final = "rtls/pose"
PALLET_TOPIC: Final = "rtls/pallet_pose"
DROPOFF_FILE: Final = "dropoff.parquet"
# what the policy was told of the pallet, where it differs from the live pallet (a far pickup's rough request,
# then a perception-like pose): `rtls/pallet_pose`'s fields, read in its place when the job has the file
TOLD_PALLET_FILE: Final = "told_pallet.parquet"

# optional input (`include_route_hint`): [fwd m, lat m, cos, sin, shown, leg] of the route's next reversal, in the ego frame,
# and the direction of the current leg (+1 forks first, -1 drive end first). A leg moves more than `LEG_M` one way; shorter
# reversals belong to the surrounding leg, a standstill to the leg that follows. On the last leg the pose and `shown` are 0.
# Training reads it from the recorded drive, the evaluator from the planner's route (far_train/ROUTE_HINT_SPEC.md).
ROUTE_HINT: Final = "relative_route_hint_m"
# `include_route_hint` as a number: the pose is instead the one so many metres further along the current leg, or its end, and always
# shown. A planner knows the pallet and the truck only roughly, the recorded drive ended exactly there: every leg is moved by a
# constant drawn error, so that the hint leads around the walls and the cameras to the pallet.
ROUTE_SD: Final = (0.1, 0.1, np.pi / 90)     # m, m, rad
LEG_M: Final = 0.3
JUMP_M: Final = 0.5    # m between two rows: the simulator placing the truck, no motion

# the world-frame columns the row builder emits for the config to transform
WORLD_POSITION_COLUMNS: Final = (
    "ego_x",
    "ego_y",
    "ego_heading",
    "pallet_x",
    "pallet_y",
    "pallet_heading",
    "target_x",
    "target_y",
    "target_heading",
)

POSITION_DIM: Final = 2  # (forward, lateral); z/height is `fork_above_300`'s job

# the ego-frame token columns the config's DuckDB stage produces from the above:
# [fwd, lat], and the `*_pose` ones [fwd, lat, cos, sin, valid] with the heading
# relative to the ego's (zeros and valid 0 where it is unknown); `*_pose_m` in metres,
# uncut, the pallet's of its centre instead of its tag; `relative_pallet_entry_pose_m`
# with the heading of the forks once inside, which tells the fork entry;
# `relative_pallet_entry_until_lift_pose_m` adds a sixth value, 1 until the forks have
# once been above 300 mm in the job (`lifted`), then 0 to its end
POSITIONS: Final = (
    "relative_ego_pos",
    "relative_dropoff_pos",
    "relative_pallet_pose",
    "relative_dropoff_pose",
    "relative_pallet_centre_pose_m",
    "relative_pallet_entry_pose_m",
    "relative_pallet_entry_until_lift_pose_m",
    "relative_dropoff_pose_m",
)

# `episodes(setdown_weight=...)`: the raw row clock, and what counts as near a set-down
RAW_HZ: Final = 30
SETDOWN_LEVER: Final = 0.2  # fork1 below -this: lowering
SETDOWN_MARGIN_S: Final = 2.0

# `episodes(standing_start=...)`, km/h: a standing truck's first speed is below 0.05, one
# taken over while rolling has 0.4 to 2.5; above MAX_SPEED it is the jolt of the simulator
# placing a standing truck, which fades within 0.3 s
STANDING_SPEED: Final = 0.1
AT_REST: Final = -0.01  # policies see 0 to this; 0 is a bin edge of the speed tokenizer
MAX_SPEED: Final = 4.0
JOLT_ROWS: Final = RAW_HZ // 2

# what the cameras see of the simulated truck: `sim_job.json: truck` (none, real, ...), or
# by name prefix for the jobs converted before it was recorded
TRUCK_LOOKS: Final = {"v2f10": "none", "dg5": "none", "dg6": "none", "v2b": "mesh"}

# optional: the same intention plus `fork_above_300` as ONE per-frame vector, for a
# model that fuses a goal into every patch (`PatchPolicy`) instead of taking
# separate tokens; the dataset config builds it when the experiment wants it
GOAL: Final = "goal"

# the policy's targets - the columns that become action chunks
ACTIONS: Final = ("traction", "steering", "fork1")


def resolve_signal(name: str, traction_source: str) -> Signal:
    """The signal `name`, with traction redirected to the selected source."""
    signal = (SIGNALS | WHEEL_ANGLE)[name]
    if name != "traction":
        return signal

    topic, field = TRACTION_SOURCES[traction_source]

    return signal._replace(topic=topic, field=field)


def truck_look(job_dir: Path) -> str:
    """How the truck looks in a job's images; looks must not mix in one training set.

    Raises:
        ValueError: if a simulated job does not say.
    """
    path = job_dir / "sim_job.json"
    if not path.is_file():
        return "recorded"
    look = json.loads(path.read_text()).get(
        "truck", TRUCK_LOOKS.get(job_dir.name.split("-")[0])
    )
    if look is None:
        msg = f"{path} does not say what the cameras see of the truck (`truck`)"
        raise ValueError(msg)
    return look


class Mast(NamedTuple):
    """A job's simulated mast; a training set mixes values only where it declares so."""

    dead_up_s: float = 0.0  # how long it waits before it moves up from rest
    dead_down_s: float = 0.0
    speed: float = 1.0  # factor


def simulated_mast(job_dir: Path) -> Mast | None:
    """The mast of a job; those before 2026-12-15 do not say: no wait.

    None, valid beside any value, for levels c1 and c2: their only stroke lifts from the
    floor, where the wait is a separate one that did not change.
    """
    path = job_dir / "sim_job.json"
    job = json.loads(path.read_text()) if path.is_file() else {}
    if job.get("result", {}).get("level") in {"c1", "c2"}:
        return None
    return Mast(*job.get("mast_dead_s", (0.0, 0.0)), job.get("mast_speed", 1.0))


def encoded_frame_count(camera_dir: Path, camera: str) -> int:
    """Number of encoded frames, from `frame_info` (one stamp per encoded frame)."""
    info = (camera_dir / f"frame_info_{camera}.txt").read_text().split()

    return len(info) - 1  # first token is the "w,h,codec" header


def _read_topics(
    path: Path, fields: dict[str, dict[str, pl.DataType]]
) -> dict[str, pl.DataFrame]:
    """What `rbyte.samples.mcap.McapReader` returns, decoding each topic as one batch:
    its one polars frame per message takes 25-40 s a job and holds the GIL."""
    messages: defaultdict[str, list[Message]] = defaultdict(list)
    schemas: dict[str, Schema | None] = {}
    with path.open("rb") as stream:
        reader = make_reader(stream, validate_crcs=True)
        for schema, channel, message in reader.iter_messages(topics=list(fields)):
            messages[channel.topic].append(message)
            schemas[channel.topic] = schema

    factory = ProtobufDecoderFactory()
    return {
        topic: factory
        .decoder_for(MessageEncoding.Protobuf, schemas[topic])(  # ty: ignore[call-non-callable]
            [message.data for message in rows]
        )
        .with_columns(log_time=pl.Series([message.log_time for message in rows]))
        .select(pl.col(name).cast(dtype) for name, dtype in fields[topic].items())
        for topic, rows in messages.items()
    }


def read_mcap(
    path: Path, cameras: tuple[str, ...], traction_source: str
) -> dict[str, pl.DataFrame]:
    """Decode the signal and per-camera frame topics into polars frames."""
    fields: dict[str, dict[str, pl.DataType]] = {
        f"cam_{c.removeprefix('cam_')}/frame": {
            "log_time": pl.Datetime("ns"),
            "pts_ns": pl.Int64(),
        }
        for c in cameras
    }
    for name in (*SIGNALS, *WHEEL_ANGLE):
        signal = resolve_signal(name, traction_source)
        topic = fields.setdefault(signal.topic, {"log_time": pl.Datetime("ns")})
        topic[signal.field] = signal.dtype
        if signal.valid_field is not None:
            topic[signal.valid_field] = pl.Boolean()

    # ego pose and pallet pose, for the intention tokens
    fields[POSE_TOPIC] = {
        "log_time": pl.Datetime("ns"),
        "x_m": pl.Float32(),
        "y_m": pl.Float32(),
        "heading_deg": pl.Float32(),
        "rejected": pl.Boolean(),
    }
    fields[PALLET_TOPIC] = {
        "log_time": pl.Datetime("ns"),
        "x_m": pl.Float32(),
        "y_m": pl.Float32(),
        "heading_deg": pl.Float32(),
        "has_heading": pl.Boolean(),
        "rejected": pl.Boolean(),
    }

    return _read_topics(path, fields)


def _pairing_skew(frames: pl.DataFrame, encoded: int) -> float:
    """Seconds of disagreement between anchoring at the first vs the last frame.

    Zero when the published and encoded frame counts match. Otherwise it is the
    duration of the surplus published frames, i.e. the worst-case misalignment
    `--pairing index` can introduce.
    """
    published = len(frames)
    if published <= encoded or encoded < MIN_FRAMES_FOR_SKEW:
        return 0.0

    pts = frames["pts_ns"].to_list()

    return (pts[published - 1] - pts[encoded - 1]) / 1e9


def row_table(
    job_dir: Path,
    *,
    cameras: tuple[str, ...],
    reference: str,
    traction_source: str,
    max_skew_s: float,
    include_fork_height: bool = False,
    include_wheel_angle: bool = False,
    include_route_hint: bool | float = False,
) -> pl.DataFrame:
    """One row per reference-camera frame: frame indices, signals, WORLD positions.

    The ego-frame rotation and metre scaling are NOT done here - they live in the
    dataset config's DuckDB stage (see `WORLD_POSITION_COLUMNS`). This decodes,
    aligns the camera clocks and signals, joins the world-frame ego pose, live
    pallet position and precomputed dropoff target, and drops not-yet-valid rows.

    Raises:
        ValueError: if a camera is missing, or its pairing skew exceeds `max_skew_s`.
    """
    topics = read_mcap(job_dir / MCAP_FILE, cameras, traction_source)

    per_camera: dict[str, pl.DataFrame] = {}
    for camera in cameras:
        camera_dir = job_dir / camera
        if not camera_dir.is_dir():
            msg = f"no {camera} in {job_dir}"
            raise ValueError(msg)

        frames = topics[f"cam_{camera.removeprefix('cam_')}/frame"].sort("log_time")
        encoded = encoded_frame_count(camera_dir, camera)
        skew = _pairing_skew(frames, encoded)
        logger.info(
            "camera",
            camera=camera,
            published=len(frames),
            encoded=encoded,
            pairing_skew_s=round(skew, 4),
        )
        if abs(skew) > max_skew_s:
            msg = (
                f"{camera}: pairing skew {skew:.3f}s exceeds --max-skew-s "
                f"{max_skew_s}; {len(frames)} published vs {encoded} encoded frames, "
                "so frame-to-timestamp pairing is not trustworthy for this job"
            )
            raise ValueError(msg)

        # pair encoded frame i with the i-th published frame (see module docstring)
        per_camera[camera] = (
            frames
            .head(encoded)
            .with_row_index(f"{camera}/frame_idx")
            .select(pl.col(f"{camera}/frame_idx").cast(pl.Int32), pl.col("log_time"))
        )

    table = per_camera[reference].rename({f"{reference}/frame_idx": "frame_idx"})

    # nearest-in-time frame of every other camera, and the signals
    for camera, frames in per_camera.items():
        if camera != reference:
            table = table.join_asof(frames, on="log_time", strategy="nearest")

    validity: list[str] = []
    for name in (*SIGNALS, *(WHEEL_ANGLE if include_wheel_angle else ())):
        signal = resolve_signal(name, traction_source)
        columns = [(pl.col(signal.field).cast(pl.Float32) * signal.scale).alias(name)]
        if signal.valid_field is not None:
            validity.append(valid := f"{name}/valid")
            columns.append(pl.col(signal.valid_field).alias(valid))

        series = topics[signal.topic].sort("log_time").select("log_time", *columns)
        table = table.join_asof(series, on="log_time", strategy="nearest")

    table = _world_positions(table, topics, job_dir)
    if include_fork_height:
        table = join_fork_height(table, read_fork_height(job_dir))

    table = (
        _drop_invalid(table, validity)
        .rename({"frame_idx": f"{reference}/frame_idx"})
        .with_columns(lifted=pl.col("fork_above_300").cum_max())
    )
    if include_route_hint:
        meta = job_dir / "sim_job.json"
        job = json.loads(meta.read_text()) if meta.is_file() else {}
        switch = job.get("switch") and job["switch"] | {"epoch_ns": job["clock_offset_ns"] + job["start_ns"]}
        if switch:
            switch["believed"] = job["belief"]["pallet"]
        ahead = None if include_route_hint is True else include_route_hint
        rng = np.random.default_rng(zlib.crc32(job_dir.name.encode()))
        table = table.with_columns(pl.Series(ROUTE_HINT, route_hint(table, switch, ahead, rng)))
    return table


def route_hint(table: pl.DataFrame, switch: dict | None = None, ahead: float | None = None, rng: np.random.Generator | None = None) -> np.ndarray:  # ruff: ignore[too-many-locals]
    """`ROUTE_HINT` of every row of a whole job, (rows, 6). With a far pickup's pp `switch` (its sim_job.json's, the true and the
    believed pallet [x, y, yaw]): a reversal reached after the switch is shown to the rows before it where a planner on the believed
    pallet would put it, moved with the pallet from the true pose to the believed one."""
    x, y, heading = (table[name].to_numpy().astype(np.float64) for name in ("ego_x", "ego_y", "ego_heading"))
    seconds = (table["log_time"].dt.epoch("ns").to_numpy() - (switch or {}).get("epoch_ns", 0)) / 1e9
    cos, sin = np.cos(np.radians(heading)), np.sin(np.radians(heading))
    step = np.diff(x, prepend=x[0]) * cos + np.diff(y, prepend=y[0]) * sin
    path = np.cumsum(np.where(np.abs(step) < JUMP_M, step, 0.0))     # + = forks first
    turns, direction, extreme = [], 0.0, 0
    for i in range(1, len(path)):
        if not direction:
            if abs(path[i] - path[0]) > LEG_M:
                direction, extreme = np.sign(path[i] - path[0]), i
        elif (path[i] - path[extreme]) * direction > 0:
            extreme = i
        elif (path[extreme] - path[i]) * direction > LEG_M:
            turns.append(extreme)
            direction, extreme = -direction, i
    first = direction * (-1) ** len(turns) if direction else 0.0       # the direction of the first leg
    hint = np.zeros((len(path), 6), dtype=np.float32)
    bounds = [-1, *turns, len(path) - 1]
    for k, (start, end) in enumerate(itertools.pairwise(bounds)):
        rows = slice(start + 1, end + 1)
        hint[rows, 5] = first * (-1) ** k
        if k < len(turns) or ahead:
            to = np.full(end - start, end)
            if ahead:
                driven = np.maximum.accumulate(path[rows] * hint[end, 5])
                to = np.minimum(start + 1 + np.searchsorted(driven, driven + ahead), end)
            ex, ey, eh = x[to], y[to], np.radians(heading[to])
            if switch is not None:
                before = (seconds[rows] < switch["t"]) & (seconds[to] >= switch["t"])
                ex[before], ey[before], eh[before] = believed_pose(ex[before], ey[before], eh[before], switch)
            if ahead:
                ex, ey, eh = (v + e for v, e in zip((ex, ey, eh), rng.normal(0.0, ROUTE_SD), strict=True))
            dx, dy = ex - x[rows], ey - y[rows]
            angle = eh - np.radians(heading[rows])
            hint[rows, :5] = np.stack([cos[rows] * dx + sin[rows] * dy, cos[rows] * dy - sin[rows] * dx,
                                       np.cos(angle), np.sin(angle), np.ones_like(angle)], axis=-1)
    return hint


def believed_pose(x: float, y: float, yaw: float, switch: dict) -> tuple[float, float, float]:
    """A world pose moved with the pallet from its true pose to the believed one (`switch`'s [x, y, yaw] each)."""
    (tx, ty, ta), (bx, by, ba) = switch["true"], switch["believed"]
    c, s = np.cos(ta), np.sin(ta)
    u, v = c * (x - tx) + s * (y - ty), -s * (x - tx) + c * (y - ty)
    return bx + np.cos(ba) * u - np.sin(ba) * v, by + np.sin(ba) * u + np.cos(ba) * v, yaw - ta + ba


def read_fork_height(job_dir: Path) -> pl.DataFrame | None:
    """Read live height, falling back to a unique retrofit sidecar.

    Raises:
        ValueError: If the MCAP lacks a summary or sidecars are ambiguous.
    """

    path = job_dir / MCAP_FILE
    with path.open("rb") as stream:
        summary = make_reader(stream).get_summary()
        if summary is None:
            message = f"missing MCAP summary in {path}"
            raise ValueError(message)
        topics = {channel.topic for channel in summary.channels.values()}
    topic = "fork/height"
    if topic not in topics:
        sidecars = sorted(job_dir.glob("height--*.mcap"))
        if not sidecars:
            return None
        if len(sidecars) != 1:
            message = f"ambiguous height sidecars in {job_dir}: {sidecars}"
            raise ValueError(message)
        path = sidecars[0]
        topic = "fork/height_retrofit"
    fields: dict[str, pl.DataType] = {
        "log_time": pl.Datetime("ns"),
        "height_m": pl.Float32(),
        "sigma_m": pl.Float32(),
        "valid": pl.Boolean(),
    }
    return _read_topics(path, {topic: fields})[topic].sort("log_time")


def join_fork_height(table: pl.DataFrame, height: pl.DataFrame | None) -> pl.DataFrame:
    """Add [height/2.3, uncertainty/2.3, valid], using only recent past samples."""
    if height is None or height.is_empty():
        return table.with_columns(pl.lit([0.0, 0.0, 0.0]).alias("fork_height"))
    joined = table.join_asof(
        height, on="log_time", strategy="backward", tolerance="250ms"
    )
    valid = (
        pl.col("valid").fill_null(value=False)
        & pl.col("height_m").is_finite().fill_null(value=False)
        & pl.col("sigma_m").is_finite().fill_null(value=False)
        & (pl.col("sigma_m") >= 0).fill_null(value=False)
    )
    return joined.with_columns(
        pl.concat_list(
            pl.when(valid).then(pl.col("height_m") / 2.3).otherwise(0.0),
            pl.when(valid).then(pl.col("sigma_m") / 2.3).otherwise(0.0),
            valid.cast(pl.Float32),
        ).alias("fork_height")
    ).drop("height_m", "sigma_m", "valid")


def _read_dropoff(job_dir: Path) -> pl.DataFrame:
    """The precomputed world-frame dropoff target(s), sorted by time; the heading
    is null for a file without a `heading_deg` column.

    Raises:
        ValueError: if the file is missing - it is a separate preprocessing step.
    """
    path = job_dir / DROPOFF_FILE
    if not path.is_file():
        msg = (
            f"{path} missing: run `python -m rmind.scripts.prepare_dropoff "
            f"--job-dir {job_dir}` first"
        )
        raise ValueError(msg)

    dropoff = pl.read_parquet(path)
    heading = (
        pl.col("heading_deg") if "heading_deg" in dropoff.columns else pl.lit(None)
    )

    return dropoff.sort("log_time").select(
        "log_time",
        pl.col("x_m").cast(pl.Float32).alias("target_x"),
        pl.col("y_m").cast(pl.Float32).alias("target_y"),
        heading.cast(pl.Float32).alias("target_heading"),
    )


def _world_positions(
    table: pl.DataFrame, topics: dict[str, pl.DataFrame], job_dir: Path
) -> pl.DataFrame:
    """Join world-frame ego pose, live pallet, and dropoff target onto the table.

    No rotation or scaling: those are the config's job. The dropoff uses a BACKWARD
    asof (the target in effect at or before each frame); any frames earlier than
    the first target row inherit it by back-filling, so a single-row file is simply
    a constant goal.

    Raises:
        ValueError: if the job carries no pallet tag fix.
    """
    ego = (
        topics[POSE_TOPIC]
        .filter(~pl.col("rejected"))
        .sort("log_time")
        .select(
            "log_time",
            pl.col("x_m").alias("ego_x"),
            pl.col("y_m").alias("ego_y"),
            pl.col("heading_deg").alias("ego_heading"),
        )
    )
    told = job_dir / TOLD_PALLET_FILE
    pallet = (
        (
            pl.read_parquet(told).with_columns(has_heading=True, rejected=False)
            if told.is_file()
            else topics[PALLET_TOPIC]
        )
        .filter(~pl.col("rejected"))
        .sort("log_time")
        .select(
            "log_time",
            pl.col("x_m").cast(pl.Float32).alias("pallet_x"),
            pl.col("y_m").cast(pl.Float32).alias("pallet_y"),
            pl
            .when(pl.col("has_heading"))
            .then(pl.col("heading_deg"))
            .cast(pl.Float32)
            .alias("pallet_heading"),
        )
    )
    if pallet.is_empty():
        msg = f"no {PALLET_TOPIC!r} fixes in the job"
        raise ValueError(msg)

    target = _read_dropoff(job_dir)

    return (
        table
        .join_asof(ego, on="log_time", strategy="nearest")
        .join_asof(pallet, on="log_time", strategy="nearest")
        .join_asof(target, on="log_time", strategy="backward")
        # frames before the first target row inherit it
        .with_columns(
            pl.col("target_x", "target_y", "target_heading").fill_null(
                strategy="backward"
            )
        )
    )


def _drop_invalid(table: pl.DataFrame, validity: list[str]) -> pl.DataFrame:
    """Drop rows any `_valid` companion marks as not-yet-known, and the columns.

    These are a prefix in practice - the ECU has not answered for the first
    second or so of a job - and dropping a prefix leaves the timeline contiguous.
    A gap in the middle would instead make a sliding episode window silently span
    a time discontinuity, so that case is warned about rather than hidden.
    """
    if not validity:
        return table

    keep = pl.all_horizontal(validity)
    kept = table.filter(keep).drop(validity)
    dropped = len(table) - len(kept)
    if dropped:
        invalid = table.with_row_index("_row").filter(~keep)["_row"].to_list()
        contiguous_prefix = invalid == list(range(dropped))
        logger.info(
            "dropped rows with invalid readings",
            rows=dropped,
            of=len(table),
            columns=validity,
            contiguous_prefix=contiguous_prefix,
        )
        if not contiguous_prefix:
            logger.warning(
                "invalid rows are not a leading run: episode windows may span the "
                "resulting gap",
                first=invalid[0],
                last=invalid[-1],
            )

    return kept


def episodes(
    table: pl.DataFrame,
    *,
    cameras: tuple[str, ...],
    episode_length: int,
    step: int,
    stride: int,
    horizon: int = 1,
    action_step: int | None = None,
    require_contiguous: bool = False,
    frame_repeat: int = 1,
    setdown_weight: int = 1,
    standing_start: int = 0,
) -> pl.DataFrame:
    """Sliding windows over a positioned row table, on the RAW frame grid.

    One row of `table` per reference-camera frame (~30Hz). An episode is
    `episode_length` frames `step` rows apart, and a clip starts every `stride`
    rows. `stride < step` starts clips between grid points, so every raw-frame
    phase is used; `stride == step` is a single fixed grid (what val wants, so its
    clip set never moves).

    `horizon > 1` makes the episode predict action CHUNKS: the action columns
    (`ACTIONS`) then run `horizon - 1` steps past the last frame - `episode_length
    + horizon - 1` values at the same spacing - so `ChunkFields` can unfold the
    chunk starting at every frame. Everything else (frames, observations) stays
    `episode_length` long, so no frame is decoded only to be thrown away.

    List-valued columns (the `POSITIONS` 2-vectors, `goal`) window to
    `Array(f32, (n, width))`; `input_id` is carried through from the row builder.

    `frame_repeat > 1` keeps only clips whose every history row shows a freshly
    rendered frame: a sim job rendered at 10Hz repeats each picture onto the ~30Hz
    grid (`sim_session_to_job --frame-hz-out`, picture i -> frame_idx i*repeat ..
    i*repeat+repeat-1), and the other clips would see frames 33-67 ms stale, which
    the closed loop never does - it observes on arriving frames. Harmless on jobs
    that were not repeated: it only thins their clips.

    `setdown_weight > 1` repeats every clip whose last frame lies within
    `SETDOWN_MARGIN_S` of a fork-lowering command (`fork1` below
    `-SETDOWN_LEVER`) that many times: the set-down (lower to the floor, then pull
    out) is ~1-2 s of a ~75 s job, and the policy otherwise learns its duration
    instead of when it is done.

    `standing_start > 0` adds the clips of a truck that has stood for that many rows
    before the job begins, as it does when a policy takes over: those rows repeat the
    first one, and their chunks are the first row's, the expert driving off. A job that
    begins rolling gets none. Clips that show the jolt of a simulated truck being placed
    are left out. A standing truck's speed is 0 in every other clip and `AT_REST` in the
    rest: the recorded sign tells where it is about to go, which no policy can know.

    An action that is NaN is no label: a correction round's truck was driven by the policy
    there, not by the expert. Clips without one wholly labelled chunk are left out; the loss
    leaves out the other chunks (`PatchPolicyContinuous`).

    Raises:
        ValueError: if the job is too short for one episode.
    """
    clip = episode_length + horizon - 1
    if action_step is not None and action_step < 1:
        message = "action_step must be positive"
        raise ValueError(message)
    if standing_start and action_step is None:
        message = "standing_start needs action_step"
        raise ValueError(message)
    span = (
        (clip - 1) * step + 1
        if action_step is None
        else (episode_length - 1) * step + (horizon - 1) * action_step + 1
    )
    if len(table) < span:
        msg = f"{len(table)} usable frames < one clip of {span} raw frames"
        raise ValueError(msg)

    if standing_start:
        speed = table["speed"].to_numpy().copy()
        if abs(speed[0]) > MAX_SPEED:
            speed[1:JOLT_ROWS] = np.nan
        elif abs(speed[0]) > STANDING_SPEED:
            standing_start = 0
    starts = np.arange(-standing_start, len(table) - span + 1, stride)
    if standing_start:
        rows = np.maximum(starts[:, None] + step * np.arange(episode_length), 0)
        starts = starts[np.isfinite(speed[rows]).all(axis=1)]
    if require_contiguous:
        frame_indices = table[f"{cameras[0]}/frame_idx"].to_numpy()
        first, last = np.maximum(starts, 0), starts + span - 1
        starts = starts[frame_indices[last] - frame_indices[first] == last - first]
        if not len(starts):
            message = "no contiguous action windows remain"
            raise ValueError(message)
    if frame_repeat > 1:
        fresh = table[f"{cameras[0]}/frame_idx"].to_numpy() % frame_repeat == 0
        rows = np.maximum(starts[:, None] + step * np.arange(episode_length), 0)
        starts = starts[fresh[rows].all(axis=1)]
        if not len(starts):
            message = "no clips on fresh frames remain"
            raise ValueError(message)
    labelled = np.isfinite(table.select(ACTIONS).to_numpy()).all(axis=1)
    if not labelled.all():
        if action_step is None:
            message = "actions without a label need action_step"
            raise ValueError(message)
        rows = np.maximum(starts[:, None] + step * np.arange(episode_length), 0)
        chunks = rows[..., None] + action_step * np.arange(horizon)
        starts = starts[labelled[chunks].all(axis=-1).any(axis=-1)]
        if not len(starts):
            message = "no clips with labels remain"
            raise ValueError(message)
    if setdown_weight > 1:
        lowering = np.flatnonzero(table["fork1"].to_numpy() < -SETDOWN_LEVER)
        anchors = starts + step * (episode_length - 1)
        margin = round(SETDOWN_MARGIN_S * RAW_HZ)
        near = np.zeros(len(starts), dtype=bool)
        if len(lowering):
            at = np.searchsorted(lowering, anchors)
            gap = np.minimum(
                np.abs(anchors - lowering[np.clip(at, 0, len(lowering) - 1)]),
                np.abs(anchors - lowering[np.clip(at - 1, 0, len(lowering) - 1)]),
            )
            near = gap <= margin
        starts = np.sort(np.r_[starts, np.repeat(starts[near], setdown_weight - 1)])
    input_id = table["input_id"][0]  # constant within a job

    history = [f"{c}/frame_idx" for c in cameras] + [
        name for name in SIGNALS if name not in ACTIONS or horizon == 1
    ]
    history += [name for name in WHEEL_ANGLE if name in table.columns]
    chunked = list(ACTIONS) if horizon > 1 else []
    lists = [c for c in (*POSITIONS, GOAL, "fork_height", ROUTE_HINT) if c in table.columns]

    def gather(column: str, n: int) -> np.ndarray:
        values = table[column]
        array = np.stack(values.to_list()) if column in lists else values.to_numpy()
        return array[np.maximum(starts[:, None] + step * np.arange(n), 0)]

    columns: dict[str, pl.Series] = {
        "input_id": pl.Series("input_id", [input_id] * len(starts), pl.String())
    }
    for column in history:
        dtype = pl.Int32() if column.endswith("frame_idx") else pl.Float32()
        array = gather(column, episode_length).astype(
            np.int32 if column.endswith("frame_idx") else np.float32
        )
        if standing_start and column == "speed":
            stands = starts[:, None] + step * np.arange(episode_length) <= 0
            at_rest = AT_REST * (starts[:, None] // frame_repeat % 2)
            array = np.where(stands, at_rest, array).astype(np.float32)
        columns[column] = pl.Series(column, array, pl.Array(dtype, episode_length))
    for column in chunked:
        if action_step is None:
            array = gather(column, clip).astype(np.float32)
        else:
            rows = np.maximum(starts[:, None] + step * np.arange(episode_length), 0)
            indices = rows[..., None] + action_step * np.arange(horizon)
            array = table[column].to_numpy()[indices].astype(np.float32)
        columns[column] = pl.Series(
            column, array, pl.Array(pl.Float32(), array.shape[1:])
        )
    for column in lists:
        array = gather(column, episode_length).astype(np.float32)
        columns[column] = pl.Series(
            column, array, pl.Array(pl.Float32(), array.shape[1:])
        )

    return pl.DataFrame(list(columns.values()))


@final
class D12RowTableBuilder:
    """Pipefunc stage: one D12 job directory -> its per-frame row table.

    Emits the WORLD-frame ego/pallet/target columns; the dataset config's DuckDB
    stage turns them into the ego-frame tokens before `D12EpisodeWindower` windows
    the result. Data-layout parameters (cameras, reference timeline, pairing guard)
    are fixed per dataset and set here.

    `cache` keeps each job's table as a parquet file named after its inputs' content,
    these parameters and this module's source, so a change to any of them rebuilds it.
    """

    @validate_call
    def __init__(
        self,
        *,
        cameras: tuple[str, ...],
        reference: str = "cam_fork",
        traction_source: str = "command",
        max_skew_s: float = 1.0,
        include_fork_height: bool = False,
        include_wheel_angle: bool = False,
        include_route_hint: bool | float = False,
        cache: Path | None = None,
    ) -> None:
        if reference not in cameras:
            msg = f"reference {reference!r} not in cameras {cameras}"
            raise ValueError(msg)
        if traction_source not in TRACTION_SOURCES:
            msg = f"unknown traction source {traction_source!r}"
            raise ValueError(msg)

        self._cameras = cameras
        self._reference = reference
        self._traction_source = traction_source
        self._max_skew_s = max_skew_s
        self._include_fork_height = include_fork_height
        self._include_wheel_angle = include_wheel_angle
        self._include_route_hint = include_route_hint
        self._cache = cache

    @validate_call
    def __call__(self, *, job_dir: Path) -> pl.DataFrame:
        if self._cache is None:
            return self._build(job_dir)

        path = self._cache / f"{job_dir.name}-{self._key(job_dir)}.parquet"
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(f".{os.getpid()}.tmp")
            self._build(job_dir).write_parquet(partial)
            partial.replace(path)

        return pl.read_parquet(path)

    def _key(self, job_dir: Path) -> str:
        parameters = (
            version("rbyte"),
            self._cameras,
            self._reference,
            self._traction_source,
            self._max_skew_s,
            self._include_fork_height,
            self._include_wheel_angle,
            self._include_route_hint,
        )
        digest = hashlib.sha256(repr(parameters).encode())
        for path in (
            Path(__file__),
            job_dir / MCAP_FILE,
            job_dir / DROPOFF_FILE,
            *sorted(job_dir.glob(TOLD_PALLET_FILE)),
            *sorted(job_dir.glob("height--*.mcap")),
            *(job_dir / c / f"frame_info_{c}.txt" for c in self._cameras),
        ):
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        return digest.hexdigest()[:16]

    def _build(self, job_dir: Path) -> pl.DataFrame:
        table = row_table(
            job_dir,
            cameras=self._cameras,
            reference=self._reference,
            traction_source=self._traction_source,
            max_skew_s=self._max_skew_s,
            include_fork_height=self._include_fork_height,
            include_wheel_angle=self._include_wheel_angle,
            include_route_hint=self._include_route_hint,
        ).with_columns(pl.lit(job_dir.name).alias("input_id"))

        logger.info(
            "built d12 row table",
            job=job_dir.name,
            frames=len(table),
            signal_ranges=table.select(list(SIGNALS)).describe().to_dicts(),
            # world metres, to sanity-check the scale applied downstream
            world_ranges=table.select(WORLD_POSITION_COLUMNS).describe().to_dicts(),
        )

        return table


@final
class DuckDBStage:
    """A pipefunc stage that runs one DuckDB query over a `row_table` input.

    The query itself lives in the dataset config (that is the point - the
    intention transform is config, like the car waypoints); this only gives it a
    named signature pipefunc can bind, so it needs no `makefun`. The query must
    read `FROM row_table`.
    """

    @validate_call
    def __init__(self, *, query: str) -> None:
        self._query = query

    def __call__(self, *, row_table: InstanceOf[pl.DataFrame]) -> pl.DataFrame:
        from rbyte.samples.duckdb import (  # ruff: ignore[import-outside-top-level]
            DuckDBQuery,
        )

        return DuckDBQuery(query=self._query)(row_table=row_table)


@final
class InputStage:
    """A pipefunc stage that calls `func(input)` through one named `input` parameter.

    rbyte's `DataFrameAligner.__call__(input=None, **kwargs)` reads to pipefunc as a
    second required input called `kwargs`; this pins the signature to `input` alone
    (what `makefun.create_function` does in the car templates, without the
    dependency). Bind it to the upstream output with `renames: {input: ...}`.
    """

    @validate_call
    def __init__(self, *, func: InstanceOf[object]) -> None:
        self._func = func

    def __call__(self, *, input: object) -> pl.DataFrame:
        return self._func(input)  # ty: ignore[call-non-callable]


@final
class D12EpisodeWindower:
    """Pipefunc stage: a positioned row table -> its sliding-window episodes.

    The training parameters that shape the episodes are constructor arguments so
    the dataset config can wire them to the experiment's values. All three
    spacings are in RAW reference-camera frames (~30Hz); see `episodes`.
    """

    @validate_call
    def __init__(
        self,
        *,
        cameras: tuple[str, ...],
        episode_length: int = 6,
        step: int = 3,
        stride: int = 3,
        horizon: int = 1,
        action_step: int | None = None,
        require_contiguous: bool = False,
        frame_repeat: int = 1,
        setdown_weight: int = 1,
        standing_start: int = 0,
    ) -> None:
        self._cameras = cameras
        self._episode_length = episode_length
        self._step = step
        self._stride = stride
        self._horizon = horizon
        self._action_step = action_step
        self._require_contiguous = require_contiguous
        self._frame_repeat = frame_repeat
        self._setdown_weight = setdown_weight
        self._standing_start = standing_start

    @validate_call
    def __call__(self, *, frames: InstanceOf[pl.DataFrame]) -> pl.DataFrame:
        samples = episodes(
            frames,
            cameras=self._cameras,
            episode_length=self._episode_length,
            step=self._step,
            stride=self._stride,
            horizon=self._horizon,
            action_step=self._action_step,
            require_contiguous=self._require_contiguous,
            frame_repeat=self._frame_repeat,
            setdown_weight=self._setdown_weight,
            standing_start=self._standing_start,
        )
        logger.info("windowed d12 episodes", episodes=len(samples))

        return samples
