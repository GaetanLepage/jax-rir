import jax
import jax.numpy as jnp

from . import utils


def t2n(
    rirs_duration: float,
    room_size: utils.ArrayOrList,
    sound_speed: float = 343.0
) -> jnp.ndarray:

    # Check provided arguments
    _room_size: jnp.ndarray = jnp.array(room_size)
    utils.check_arg_room_size(room_size=_room_size)

    assert rirs_duration > 0
    assert sound_speed > 0

    nb_img: int = 2 * rirs_duration / (_room_size / sound_speed)
    return [int(n) for n in jnp.ceil(nb_img)]
