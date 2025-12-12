#!/usr/bin/env python3
"""
Example for computing the RIR between several sources and receivers.
"""

import jax.numpy as jnp
import matplotlib.pyplot as plt
from math import ceil

import jax_rir
# gpuRIR.activateMixedPrecision(False)
# gpuRIR.activateLUT(True)

# Size of the room [m]
room_sz = [3, 3, 2.5]

# Number of sources
nb_src = 2

# Positions of the sources [m]
pos_src = jnp.array(
    [
        [1, 2.9, 0.5],
        [1, 2, 0.5]
    ]
)

# Number of receivers
nb_rcv = 3

# Position of the receivers [m]
pos_rcv = jnp.array(
    [
        [0.5, 1, 0.5],
        [1, 1, 0.5],
        [1.5, 1, 0.5]
    ]
)

# Vectors pointing in the same direction than the receivers
orV_rcv = jnp.tile(
    jnp.array([0, 1, 0]),
    (nb_rcv, 1)
)

# Receiver polar pattern
mic_pattern = "card"

# Absortion coefficient ratios of the walls
abs_weights = [0.9] * 5 + [0.5]

# Time for the RIR to reach 60dB of attenuation [s]
t_60 = 1.0

# Attenuation when start using the diffuse reverberation model [dB]
att_diff = 15.0

# Attenuation at the end of the simulation [dB]
att_max = 60.0

# Sampling frequency [Hz]
fs = 16000.0

# Reflection coefficients
beta: jnp.ndarray = jax_rir.beta_sabine_estimation(
    room_size=room_sz,
    t_60=t_60,
    abs_weights=abs_weights
)

# Time to start the diffuse reverberation model [s]
t_diff = jax_rir.att2t_sabine_estimator(
    att_db=att_diff,
    t_60=t_60
)

# Time to stop the simulation [s]
t_max = jax_rir.att2t_sabine_estimator(
    att_db=att_max,
    t_60=t_60
)

# Number of image sources in each dimension
nb_img = jax_rir.t2n(
    rirs_duration=t_diff,
    room_size=room_sz
)

rirs: jnp.ndarray = jax_rir.simulate_rir(
    room_sz,
    beta,
    pos_src,
    pos_rcv,
    nb_img=nb_img,
    t_max=t_max,
    fs=fs,
    t_diff=t_diff,
    mic_ori=orV_rcv,
    mic_pattern=mic_pattern
)
print(rirs)

t = jnp.arange(int(ceil(t_max * fs))) / fs
# plt.plot(t, rirs.reshape(nb_src * nb_rcv, -1).transpose())
# plt.show()
