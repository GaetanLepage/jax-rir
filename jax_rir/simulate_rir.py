from functools import partial
from typing import Optional

import jax
import jax.numpy as jnp

from . import utils


@jax.jit
def t2n(
    rirs_duration: float,
    room_size: utils.ArrayOrList,
    sound_speed: float = utils.DEFAULT_SOUND_SPEED
) -> jnp.ndarray:

    # Check provided arguments
    _room_size: jnp.ndarray = jnp.array(room_size)
    # utils.check_arg_room_size(room_size=_room_size)

    # assert rirs_duration > 0
    # assert sound_speed > 0

    nb_img: jnp.ndarray = 2 * rirs_duration / (_room_size / sound_speed)
    nb_img = jnp.ceil(nb_img).astype(jnp.int32)

    return nb_img


@partial(jax.jit, static_argnames=['spkr_pattern', 'mic_pattern'])
def simulate_rir(
    room_size: jnp.ndarray,
    beta: float,
    src_pos: jnp.ndarray,
    mic_pos: jnp.ndarray,
    nb_img: jnp.ndarray,
    t_max: float,
    fs: float,
    t_diff: float = -1,
    spkr_pattern: str = 'omni',
    mic_pattern: str = 'omni',
    src_ori: Optional[jnp.ndarray] = None,
    mic_ori: Optional[jnp.ndarray] = None,
    sound_speed: float = utils.DEFAULT_SOUND_SPEED
) -> jnp.ndarray:

    # If t_diff was not provided, set it to t_max
    t_diff = jnp.maximum(t_diff, t_max)

    src_pos = src_pos.astype()

    if src_ori is None:
        src_ori = jnp.zeros_like(src_pos)
    if mic_ori is None:
        mic_ori = jnp.zeros_like(src_pos)

    return src_ori
