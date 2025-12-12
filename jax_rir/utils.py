from enum import Enum
from typing import Union

import jax.numpy as jnp
from jax.experimental import checkify


DEFAULT_SOUND_SPEED: float = 343.0


class PolarPattern(Enum):
    OMNI = 0
    HOMNI = 1
    CARD = 2
    HYPCARD = 3,
    SUBCARD = 4
    BIDIR = 5


ArrayOrList = Union[list[float], list[int], jnp.ndarray]


def assert_all_positive(array: jnp.ndarray) -> None:
    assert jnp.all(array > 0)


def check_arg_room_size(room_size: jnp.ndarray) -> None:
    assert isinstance(room_size, jnp.ndarray)
    assert room_size.shape == (3,)
    assert_all_positive(array=room_size)
