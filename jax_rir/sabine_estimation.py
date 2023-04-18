import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.optimize import minimize, OptimizeResults

from . import utils


def _compute_t60_error(
    x: jnp.ndarray,
    t_60: float,
    room_size: jnp.ndarray,
    abs_weights: jnp.ndarray
) -> float:

    alphas: jnp.ndarray = x * abs_weights
    surfaces: jnp.ndarray = jnp.array(
        [
            room_size[1] * room_size[2],
            room_size[0] * room_size[2],
            room_size[0] * room_size[1]
        ]
    )
    sabine_estimation: jnp.ndarray = jnp.array(
        [
            alphas[0] + alphas[1],
            alphas[2] + alphas[3],
            alphas[4] + alphas[5]
        ]
    ) @ surfaces

    volume: jnp.ndarray = jnp.prod(room_size)

    error: jnp.ndarray = lax.cond(
        # condition
        sabine_estimation == 0,

        # true_fun
        lambda t_60, volume, sabine_estimation: t_60,

        # false_fun
        lambda t_60, volume, sabine_estimation: jnp.abs(
            t_60 - 0.161 * volume / sabine_estimation
        ),

        # operands
        t_60, volume, sabine_estimation
    )

    return error


def beta_sabine_estimation(
    room_size: utils.ArrayOrList,
    t_60: float,
    abs_weights: jnp.ndarray = jnp.repeat(1.0, 6)
) -> jnp.ndarray:

    # Check provided arguments
    _room_size: jnp.ndarray = jnp.array(room_size)
    utils.check_arg_room_size(room_size=_room_size)

    # abs_weights
    abs_weights = jnp.array(abs_weights)
    abs_weights /= abs_weights.max()
    optimization_result: OptimizeResults = minimize(
        fun=_compute_t60_error,
        x0=jnp.repeat(0.5, 6),
        args=(
            t_60,
            _room_size,
            abs_weights
        ),
        method='BFGS'
    )

    beta_estimation: jnp.ndarray = jnp.sqrt(
        1 - optimization_result.x * abs_weights
    ).astype(jnp.float32)

    return beta_estimation


def att2t_sabine_estimator(
    att_db: float,
    t_60: float
) -> float:
    """
    Estimation of the time for the RIR to reach a certain attenuation using the Sabine model.

    Args:
        att_db (float):
            Desired attenuation (in dB).
        t_60 (float):
            Reverberation time of the room (seconds to reach 60dB attenuation).

    Returns:
        attenuation time (float):
            Time (in seconds) to reach the desired attenuation.

    """
    return att_db / 60.0 * t_60
