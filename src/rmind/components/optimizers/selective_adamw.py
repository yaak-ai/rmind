from typing import Any

from pydantic import InstanceOf, validate_call
from torch.nn import Module
from torch.optim.adamw import AdamW


class SelectiveAdamW(AdamW):
    """AdamW with selective weight decay.

    https://stats.stackexchange.com/questions/576463/why-not-perform-weight-decay-on-layernorm-embedding
    """

    @validate_call
    def __init__(
        self,
        module: InstanceOf[Module],
        *,
        weight_decay: float = 1e-2,
        weight_decay_module_blacklist: tuple[type[Module], ...],
        **kwargs: Any,
    ) -> None:
        if "params" in kwargs or weight_decay == 0.0:  # noqa: RUF069
            raise ValueError

        weight_decay_param_blacklist = set()
        submodules = dict(module.named_modules())
        # frozen parameters (requires_grad=False, e.g. ControlTransformer `trainable`) get no optimizer state
        params = {k: p for k, p in module.named_parameters() if p.requires_grad}
        for param_name in params:
            submodule_name, param_type = param_name.rsplit(sep=".", maxsplit=1)
            match param_type:
                case "weight":
                    if isinstance(
                        submodules[submodule_name], weight_decay_module_blacklist
                    ):
                        weight_decay_param_blacklist.add(param_name)

                case "bias" | "in_proj_bias":
                    weight_decay_param_blacklist.add(param_name)

                # LoRA adapters (rmind.components.lora): low-rank deltas, no decay
                case "lora_A" | "lora_B":
                    weight_decay_param_blacklist.add(param_name)

                # https://github.com/pytorch/pytorch/blob/v2.7.0/torch/nn/modules/activation.py#L1091
                case (
                    "in_proj_weight" | "cls_token" | "reg_token" | "gamma_1" | "gamma_2"
                ):
                    pass

                case _:
                    msg = f"Handling of param_type '{param_type}' is not implemented"
                    raise NotImplementedError(msg)

        # keep `named_parameters` order: optimizer state is saved by position, so the order
        # must be the same in every process (set iteration order changes with the hash seed)
        param_groups = [
            {
                "weight_decay": 0.0,
                "params": [
                    p for k, p in params.items() if k in weight_decay_param_blacklist
                ],
            },
            {
                "weight_decay": weight_decay,
                "params": [
                    p
                    for k, p in params.items()
                    if k not in weight_decay_param_blacklist
                ],
            },
        ]

        super().__init__(params=param_groups, **kwargs)
