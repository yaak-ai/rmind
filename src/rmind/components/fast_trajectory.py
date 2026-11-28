"""FAST tokenizer for ego trajectories (https://arxiv.org/abs/2501.09747), applied to poses.

encode: poses (P, A) -> DCT-II over the P poses, per axis -> round(gamma_a * c) -> integers
        -> flatten low to high frequency with the axes interleaved (c0_x c0_y c0_th c1_x ...)
        -> one character per integer -> BPE token ids
decode: the inverse; rounding is the only lossy step, BPE is lossless.

Unlike a learned VQ tokenizer, the DCT and the rounding are fixed, so the reconstruction error
is set by `gammas` alone and is the same for every kind of trajectory. Only the BPE merge
table is fitted (`fit`), and it only changes how many tokens a trajectory takes.
"""

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Self, final

import numpy as np
import torch
from tokenizers import Tokenizer, models, trainers
from torch import Tensor, nn

# integers are written as code points BASE + (value - value_min); BASE skips control/ASCII
# characters, and the whole alphabet stays far below the surrogate range (0xD800)
_BASE = 0x100
_MAX_ALPHABET = 0xD800 - _BASE


def dct_basis(n: int) -> np.ndarray:
    """Orthonormal DCT-II matrix (n, n): coefficients = basis @ signal, signal = basis.T @ coefficients."""
    k = np.arange(n)[:, None]
    m = np.cos(np.pi * (2 * np.arange(n) + 1) * k / (2 * n))
    scale = np.full((n, 1), np.sqrt(2.0 / n))
    scale[0] = np.sqrt(1.0 / n)
    return m * scale


@final
class FASTTrajectoryTokenizer:
    def __init__(
        self,
        *,
        num_poses: int = 10,
        gammas: Sequence[float] = (10.0, 10.0, 100.0),
        value_min: int | None = None,
        value_max: int | None = None,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self.num_poses = num_poses
        self.gammas = np.asarray(gammas, dtype=np.float64)
        self.num_axes = len(self.gammas)
        self.value_min = value_min
        self.value_max = value_max
        self.tokenizer = tokenizer
        self._basis = dct_basis(num_poses)

    # --- fixed part: DCT + rounding ----------------------------------------------------

    def coefficients(self, poses: np.ndarray) -> np.ndarray:
        """(..., P, A) poses -> (..., P, A) rounded DCT coefficients (int64)."""
        c = np.einsum(
            "kn,...na->...ka", self._basis, np.asarray(poses, dtype=np.float64)
        )
        return np.round(c * self.gammas).astype(np.int64)

    def poses(self, coefficients: np.ndarray) -> np.ndarray:
        """(..., P, A) integer coefficients -> (..., P, A) poses."""
        c = np.asarray(coefficients, dtype=np.float64) / self.gammas
        return np.einsum("kn,...ka->...na", self._basis, c)

    # --- integers <-> characters ---------------------------------------------------------

    def _fitted(self) -> tuple[Tokenizer, int, int]:
        """Return (tokenizer, value_min, value_max).

        Raises:
            RuntimeError: before fit() or load().
        """
        if self.tokenizer is None or self.value_min is None or self.value_max is None:
            msg = "tokenizer is not fitted; call fit() or load()"
            raise RuntimeError(msg)
        return self.tokenizer, self.value_min, self.value_max

    @staticmethod
    def _to_string(coefficients: np.ndarray, value_min: int, value_max: int) -> str:
        flat = np.clip(
            coefficients.reshape(-1), value_min, value_max
        )  # (P*A,) frequency-major
        return "".join(chr(_BASE + int(v) - value_min) for v in flat)

    def _from_string(self, text: str, value_min: int) -> np.ndarray:
        values = [ord(ch) - _BASE + value_min for ch in text]
        n = self.num_poses * self.num_axes
        values = (values + [0] * n)[
            :n
        ]  # malformed lengths: pad with zeros (high frequencies) or truncate
        return np.asarray(values, dtype=np.int64).reshape(self.num_poses, self.num_axes)

    # --- BPE ------------------------------------------------------------------------------

    def fit(
        self, poses: np.ndarray, *, vocab_size: int = 4096, margin: int = 16
    ) -> Self:
        """Fit the alphabet range and the BPE merges on (N, P, A) training poses.

        Raises:
            ValueError: if the alphabet is too large, or `vocab_size` leaves no room for merges.
        """
        coefficients = self.coefficients(poses)
        self.value_min = int(coefficients.min()) - margin
        self.value_max = int(coefficients.max()) + margin
        alphabet_size = self.value_max - self.value_min + 1
        if alphabet_size > _MAX_ALPHABET:
            msg = f"alphabet of {alphabet_size} values is too large; lower gammas"
            raise ValueError(msg)
        if vocab_size <= alphabet_size:
            msg = f"vocab_size {vocab_size} must exceed the alphabet size {alphabet_size} to leave room for merges"
            raise ValueError(msg)
        alphabet = [chr(_BASE + i) for i in range(alphabet_size)]
        tokenizer = Tokenizer(models.BPE())
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size, initial_alphabet=alphabet, show_progress=False
        )
        value_min, value_max = self.value_min, self.value_max
        tokenizer.train_from_iterator(
            (self._to_string(c, value_min, value_max) for c in coefficients),
            trainer=trainer,
            length=len(coefficients),
        )
        self.tokenizer = tokenizer
        return self

    def encode(self, poses: np.ndarray) -> list[list[int]]:
        """(N, P, A) poses -> one list of token ids per trajectory."""
        tokenizer, value_min, value_max = self._fitted()
        strings = [
            self._to_string(c, value_min, value_max) for c in self.coefficients(poses)
        ]
        return [e.ids for e in tokenizer.encode_batch(strings)]

    def decode(self, token_ids: Iterable[Sequence[int]]) -> np.ndarray:
        """Token id lists -> (N, P, A) poses."""
        tokenizer, value_min, _ = self._fitted()
        vocab = {i: tok for tok, i in tokenizer.get_vocab().items()}
        coefficients = [
            self._from_string("".join(vocab.get(i, "") for i in ids), value_min)
            for ids in token_ids
        ]
        return self.poses(np.stack(coefficients))

    @property
    def vocab_size(self) -> int:
        return self._fitted()[0].get_vocab_size()

    # --- persistence ----------------------------------------------------------------------

    def save(self, directory: str | Path) -> None:
        tokenizer, _, _ = self._fitted()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        tokenizer.save(str(directory / "tokenizer.json"))
        meta = {
            "num_poses": self.num_poses,
            "gammas": self.gammas.tolist(),
            "value_min": self.value_min,
            "value_max": self.value_max,
        }
        (directory / "fast_trajectory.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, directory: str | Path) -> "FASTTrajectoryTokenizer":
        directory = Path(directory)
        meta = json.loads((directory / "fast_trajectory.json").read_text())
        return cls(
            **meta, tokenizer=Tokenizer.from_file(str(directory / "tokenizer.json"))
        )


@final
class FASTTrajectoryDecoder(nn.Module):
    """`FASTTrajectoryTokenizer.decode` as a batched, traceable module (ONNX export): (b, T) token ids ->
    (b, P, A) poses.

    Each id is looked up in a table of its integer coefficients and their count; the counts' cumulative
    sum places them in the frequency-major (P * A,) sequence, which is cut at P * A and zero-padded as in
    `decode`. Ids without a BPE token (the objective's BOS / EOS / PAD, up to `num_ids`) decode to nothing,
    so an EOS-padded row decodes like the row cut at its first EOS. The tables are non-persistent buffers
    (not in the checkpoint), rebuilt from the tokenizer.
    """

    def __init__(self, fast: FASTTrajectoryTokenizer, num_ids: int) -> None:
        super().__init__()
        tokenizer, value_min, _ = fast._fitted()  # noqa: SLF001
        vocab = tokenizer.get_vocab()
        width = max(len(token) for token in vocab)
        values = torch.zeros(num_ids, width, dtype=torch.long)
        lengths = torch.zeros(num_ids, dtype=torch.long)
        for token, i in vocab.items():
            values[i, : len(token)] = torch.tensor([
                ord(ch) - _BASE + value_min for ch in token
            ])
            lengths[i] = len(token)
        self.num_poses, self.num_axes = fast.num_poses, fast.num_axes
        self.register_buffer("values", values, persistent=False)
        self.register_buffer("lengths", lengths, persistent=False)
        self.register_buffer(
            "basis",
            torch.from_numpy(dct_basis(fast.num_poses)).float(),
            persistent=False,
        )
        self.register_buffer(
            "gammas", torch.from_numpy(fast.gammas).float(), persistent=False
        )

    def forward(self, ids: Tensor) -> Tensor:
        n = self.num_poses * self.num_axes
        lengths = self.lengths[ids]  # (b, T)
        start = (
            lengths.cumsum(1) - lengths
        )  # first position of each token's coefficients
        k = torch.arange(self.values.shape[1], device=ids.device)
        position = start[..., None] + k  # (b, T, width)
        valid = (k < lengths[..., None]) & (position < n)
        # invalid entries add 0 to a spare slot n
        position = torch.where(valid, position, n).flatten(1)
        values = torch.where(valid, self.values[ids], 0).flatten(1)
        flat = torch.zeros(ids.shape[0], n + 1, dtype=values.dtype, device=ids.device)
        flat = flat.scatter_add(1, position, values)[:, :n]
        coefficients = (
            flat.reshape(-1, self.num_poses, self.num_axes).float() / self.gammas
        )
        return torch.einsum("kn,bka->bna", self.basis, coefficients)


class FASTTrajectoryEmbedding(nn.Module):
    """Trajectory -> one embedding with a trained TRAJECTORY head's own FAST token embeddings, no new parameters:
    (N, P, A) poses -> FAST token ids (DCT + rounding + BPE, the head's tokenizer) -> that head's token + position
    embeddings (copied from `checkpoint`, frozen buffers) -> mean over the tokens -> LayerNorm without affine
    parameters -> (N, dim).

    FAST has no sequence-level embedding, so the tokens are mean-pooled: the result is a bag of tokens (position
    embeddings only add a length-dependent term), not order-aware. Used e.g. as the action stand-in of the
    forward-dynamics objective on data without CAN actions (the ego's realised future trajectory). Tokenization runs
    on the CPU; nothing here trains.
    """

    def __init__(
        self, tokenizer_dir: str, checkpoint: str, prefix: str = "objectives.trajectory", max_tokens: int = 32
    ) -> None:
        super().__init__()
        path = Path(tokenizer_dir)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[1] / path  # relative to src/rmind, like TrajectoryObjective
        self.fast = FASTTrajectoryTokenizer.load(path)
        state = _load_state_dict(checkpoint)
        token = state[f"{prefix}.token_embedding.weight"].float()  # (vocab + 3, dim): BPE ids, then BOS / EOS / PAD
        position = state[f"{prefix}.position.weight"].float()  # (max_tokens, dim)
        if token.shape[0] != self.fast.vocab_size + 3:
            msg = f"{checkpoint}: token embedding {tuple(token.shape)} does not match the tokenizer ({self.fast.vocab_size} + 3)"
            raise ValueError(msg)
        # frozen copies (persistent: a fine-tuned checkpoint reloads them without the source checkpoint)
        self.register_buffer("token_embedding", token)
        self.register_buffer("position", position[:max_tokens])
        self.max_tokens = min(max_tokens, position.shape[0])

    def forward(self, poses: Tensor) -> Tensor:
        ids = self.fast.encode(poses.detach().float().cpu().numpy())
        n = max(1, min(max(len(i) for i in ids), self.max_tokens))
        tokens = torch.zeros((len(ids), n), dtype=torch.long)
        mask = torch.zeros((len(ids), n, 1))
        for row, seq in enumerate(ids):
            kept = seq[:n]
            if kept:
                tokens[row, : len(kept)] = torch.tensor(kept)
                mask[row, : len(kept)] = 1.0
        tokens, mask = tokens.to(poses.device), mask.to(poses.device)
        x = (self.token_embedding[tokens] + self.position[:n]) * mask
        pooled = x.sum(1) / mask.sum(1).clamp(min=1.0)
        # parameter-free LayerNorm: the head's embeddings are small (tied logits, ~0.02) and the mean shrinks them
        # further; normalise to the scale of the world latent they are fused with
        return torch.nn.functional.layer_norm(pooled, pooled.shape[-1:])


def _load_state_dict(checkpoint: str) -> dict[str, Tensor]:
    """A Lightning checkpoint's state_dict from a local path or a W&B model artifact id (e.g. yaak/rmind/model-<id>:v9)."""
    path = Path(checkpoint)
    if not path.exists():
        import wandb  # noqa: PLC0415

        run = wandb.run
        artifact = (
            run.use_artifact(checkpoint)
            if run is not None and not run.disabled
            else wandb.Api().artifact(checkpoint, type="model")
        )
        path = Path(artifact.download()) / "model.ckpt"
    return torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
