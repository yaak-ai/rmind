from importlib.metadata import version

from omegaconf import OmegaConf

from rmind.preprocess import register_resolvers

__version__ = version(__package__ or __name__)

# arithmetic in interpolations, e.g. "${eval:(${episode_length} + ${action_horizon} - 1) * 10}i"
OmegaConf.register_new_resolver("eval", eval, replace=True)  # ruff: ignore[non-empty-init-module, suspicious-eval-usage]

# camera preprocessing: ${lens.out_hw:${preprocess.spec}} etc. (rmind.preprocess)
register_resolvers()  # ruff: ignore[non-empty-init-module]

__all__ = ["__version__"]
