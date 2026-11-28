import numpy as np
import torch

from rmind.components.objectives.trajectory import IGNORE, TrajectoryObjective
from rmind.components.transformer import CrossAttentionDecoder

DIM = 32
FAST_TOLERANCE_M = 0.1  # FAST rounding at gamma 10 (x, y) / 100 (theta)
FLOAT32_TOLERANCE = 1e-4
BATCH = 2


def _decoder(*, causal: bool) -> CrossAttentionDecoder:
    return CrossAttentionDecoder(
        dim_model=DIM, num_layers=2, num_heads=4, causal=causal
    ).eval()


def test_causal_decoder_ignores_future_queries() -> None:
    torch.manual_seed(0)
    decoder = _decoder(causal=True)
    key = torch.randn(2, 5, DIM)
    x = torch.randn(2, 6, DIM)
    y = x.clone()
    y[:, 4:] = torch.randn(2, 2, DIM)  # change only the last two queries
    with torch.no_grad():
        a, b = decoder(x, key, key), decoder(y, key, key)
    assert torch.allclose(a[:, :4], b[:, :4], atol=1e-6)
    assert not torch.allclose(a[:, 4:], b[:, 4:])


def test_non_causal_decoder_is_unchanged_by_default() -> None:
    torch.manual_seed(0)
    decoder = _decoder(causal=False)
    key = torch.randn(2, 5, DIM)
    x = torch.randn(2, 6, DIM)
    y = x.clone()
    y[:, 5] = torch.randn(2, DIM)
    with torch.no_grad():
        a, b = decoder(x, key, key), decoder(y, key, key)
    assert not torch.allclose(a[:, 0], b[:, 0])  # every query sees every other one


def _objective() -> TrajectoryObjective:
    return TrajectoryObjective(
        decoder=_decoder(causal=True),
        tokenizer_dir="assets/fast_trajectory_h10",
        dim=DIM,
    )


def test_targets_are_shifted_inputs_and_decode_back() -> None:
    obj = _objective()
    t = torch.arange(1, 11, dtype=torch.float32) / 3
    poses = torch.stack([torch.zeros(10), 10 * t, torch.zeros(10)], -1)[None].repeat(
        3, 1, 1
    )  # 36 km/h straight
    inputs, targets = obj._encode(poses)  # noqa: SLF001
    assert (inputs[:, 0] == obj.bos).all()
    valid = targets != IGNORE
    n = valid.sum(1)
    assert (targets[torch.arange(3), n - 1] == obj.eos).all()
    # inputs after BOS are the targets before EOS
    assert torch.equal(inputs[0, 1 : n[0]], targets[0, : n[0] - 1])
    ids = [targets[0, : n[0] - 1].tolist()]
    rec = obj.fast.decode(ids)[0]
    assert np.abs(rec - poses[0].numpy()).max() < FAST_TOLERANCE_M


def test_compute_and_generate_shapes() -> None:
    obj = _objective().eval()
    latent = torch.randn(BATCH, 6, 8, DIM)
    poses, ids = obj.generate(latent)
    assert poses.shape == (BATCH, 10, 3)
    assert len(ids) == BATCH


def test_tied_output_layer_is_the_embedding_and_never_emits_bos_pad() -> None:
    obj = _objective().eval()
    assert obj.tie_embeddings  # tied by default
    assert not hasattr(
        obj.head, "weight"
    )  # only a bias; the weight is the token embedding
    key = torch.randn(BATCH, 8, DIM)
    tokens = torch.full((BATCH, 1), obj.bos)
    logits = obj._logits(key, tokens)  # noqa: SLF001
    assert (
        logits.shape[-1] == obj.token_embedding.num_embeddings
    )  # same ids as the input
    with torch.no_grad():
        obj.head.bias[obj.bos] = 1e4  # even a huge BOS / PAD logit must not be emitted
        obj.head.bias[obj.pad] = 1e4
    _, ids = obj.generate_from_key(key)
    assert all(obj.bos not in row and obj.pad not in row for row in ids)


def test_parameters_are_named_for_selective_adamw() -> None:
    from rmind.components.optimizers import SelectiveAdamW  # noqa: PLC0415

    for tie in (True, False):
        obj = TrajectoryObjective(
            decoder=_decoder(causal=True),
            tokenizer_dir="assets/fast_trajectory_h10",
            dim=DIM,
            tie_embeddings=tie,
        )
        SelectiveAdamW(
            obj,
            weight_decay=0.1,
            weight_decay_module_blacklist=(torch.nn.Embedding, torch.nn.LayerNorm),
            lr=1e-4,
        )


def test_first_sample_is_greedy_with_its_logprob() -> None:
    torch.manual_seed(0)
    obj = _objective().eval()
    key = torch.randn(BATCH, 8, DIM)
    _, greedy = obj.generate_from_key(key)
    samples, logprob = obj.sample_from_key(key, num_samples=4)
    assert [row[0] for row in samples] == greedy
    assert logprob.shape == (BATCH, 4)
    assert (logprob <= 0).all()
    # the log-probability is the model's: re-score the greedy sequence with teacher forcing
    # (EOS is part of the sequence unless decoding stopped at the token limit)
    ended = len(greedy[0]) < obj.max_tokens - 1
    seq = torch.tensor([*greedy[0], obj.eos] if ended else greedy[0])
    inputs = torch.cat([torch.tensor([obj.bos]), seq[:-1]])[None]
    logits = obj._logits(key[:1], inputs)[0].float()  # noqa: SLF001
    logits[:, [obj.bos, obj.pad]] = float("-inf")
    rescored = logits.log_softmax(-1).gather(1, seq[:, None]).sum()
    assert torch.allclose(rescored, logprob[0, 0], atol=1e-4)


def test_most_likely_is_at_least_as_likely_as_greedy() -> None:
    torch.manual_seed(0)
    obj = _objective().eval()
    poses, stats = obj.generate_most_likely(
        torch.randn(BATCH, 6, 8, DIM), num_samples=8
    )
    assert poses.shape == (BATCH, 10, 3)
    for ok, greedy, best in zip(
        stats["greedy_valid"],
        stats["greedy_logprob"],
        stats["best_logprob"],
        strict=True,
    ):
        if ok:  # greedy is a candidate, so the chosen one is at least as likely
            assert best >= greedy


def test_traceable_decoder_matches_the_tokenizer() -> None:
    obj = _objective()
    rng = np.random.default_rng(0)
    poses = np.cumsum(rng.normal(0, 2, (16, 10, 3)), 1)
    ids = obj.fast.encode(poses)
    # malformed decodes too: truncated (zero-padded high frequencies) and too long (cut)
    ids += [ids[0][:-2], ids[1] + ids[2]]
    width = obj.max_tokens - 1
    rows = torch.full((len(ids), width), obj.eos)
    for r, seq in enumerate(ids):
        rows[r, : min(len(seq), width)] = torch.tensor(seq[:width])
    expected = obj.fast.decode([
        row[: row.index(obj.eos)] if obj.eos in row else row for row in rows.tolist()
    ])
    assert np.abs(obj.fast_decoder(rows).numpy() - expected).max() < FLOAT32_TOLERANCE


SPEED_BINS = 512
INIT_STD = 0.02  # speed embedding default init, as the token / position embeddings


class _Episode:
    """Minimal stand-in: `get(speed_source)` returns (b, t, 1) speed bins."""

    def __init__(self, bins: torch.Tensor) -> None:
        self.bins = bins

    def get(self, key: tuple[str, ...]) -> torch.Tensor:
        assert key == ("input_tokens", "continuous", "speed")
        return self.bins


def _speed_objective(*, zero_init: bool = True) -> TrajectoryObjective:
    return TrajectoryObjective(
        decoder=_decoder(causal=True),
        tokenizer_dir="assets/fast_trajectory_h10",
        dim=DIM,
        speed_embedding=torch.nn.Embedding(SPEED_BINS, DIM),
        speed_embedding_zero_init=zero_init,
    )


def test_speed_embedding_default_init_is_small_random() -> None:
    torch.manual_seed(0)
    w = _speed_objective(zero_init=False).speed_embedding.weight  # ty:ignore[possibly-unbound-attribute]
    assert torch.count_nonzero(w) == w.numel()
    assert abs(float(w.std()) - INIT_STD) < INIT_STD / 4


def test_speed_conditioning_reads_the_last_timestep_and_starts_as_identity() -> None:
    torch.manual_seed(0)
    obj = _speed_objective().eval()
    bins = torch.tensor([[[10], [20], [30]], [[400], [410], [420]]])  # (b=2, t=3, 1)
    cond = obj._cond(_Episode(bins))  # noqa: SLF001
    assert cond is not None
    assert cond.shape == (2, DIM)
    assert torch.count_nonzero(cond) == 0  # zero-initialized
    key = torch.randn(2, 8, DIM)
    tokens = torch.full((2, 4), obj.bos)
    with torch.no_grad():
        a = obj._logits(key, tokens)  # noqa: SLF001
        b = obj._logits(key, tokens, cond)  # noqa: SLF001
    assert torch.equal(a, b)  # an unconditioned checkpoint decodes identically
    # the embedding row read is the last timestep's bin
    with torch.no_grad():
        obj.speed_embedding.weight[30] = 1.0  # ty:ignore[possibly-unbound-attribute]
    assert torch.equal(obj._cond(_Episode(bins))[0], torch.ones(DIM))  # noqa: SLF001


def test_speed_conditioning_learns_from_zero_and_changes_the_decode() -> None:
    torch.manual_seed(0)
    obj = _speed_objective().train()
    key = torch.randn(2, 8, DIM)
    tokens = torch.full((2, 4), obj.bos)
    cond = obj.speed_embedding(torch.tensor([5, 300]))  # ty:ignore[call-non-callable]
    obj._logits(key, tokens, cond).sum().backward()  # noqa: SLF001
    grad = obj.speed_embedding.weight.grad  # ty:ignore[possibly-unbound-attribute]
    assert grad is not None
    assert grad[5].abs().sum() > 0  # gradient reaches the zero-initialized rows
    assert grad[6].abs().sum() == 0  # only the rows used
    obj.eval()
    with torch.no_grad():
        obj.speed_embedding.weight.normal_()  # ty:ignore[possibly-unbound-attribute]
    latent = torch.randn(1, 6, 8, DIM)
    slow = obj._cond(_Episode(torch.tensor([[[20]]])))  # noqa: SLF001
    fast = obj._cond(_Episode(torch.tensor([[[400]]])))  # noqa: SLF001
    with torch.no_grad():
        ls = obj._logits(obj._key(latent), torch.full((1, 3), obj.bos), slow)  # noqa: SLF001
        lf = obj._logits(obj._key(latent), torch.full((1, 3), obj.bos), fast)  # noqa: SLF001
    assert not torch.allclose(ls, lf)
