"""Supported response distributions and explicit link choices."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Gaussian:
    link: str = "identity"


@dataclass(frozen=True)
class Binomial:
    """Bernoulli observations encoded as 0 and 1."""
    link: str = "logit"


@dataclass(frozen=True)
class Poisson:
    link: str = "log"


@dataclass(frozen=True)
class Gamma:
    link: str = "inverse"


@dataclass(frozen=True)
class NegativeBinomial:
    """NB2 with known positive dispersion, Var(Y|X) = mu + alpha * mu**2."""
    alpha: float = 1.0
    link: str = "log"

    def __post_init__(self):
        if not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be positive and finite")


def validate(family):
    options = {Gaussian: ("identity",), Binomial: ("logit", "probit"),
               Poisson: ("log",), Gamma: ("log", "inverse"), NegativeBinomial: ("log",)}
    if type(family) not in options or family.link not in options[type(family)]:
        raise ValueError("Unsupported family or link")
