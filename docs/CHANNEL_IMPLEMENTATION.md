# CHANNEL_IMPLEMENTATION.md

This file defines the first deterministic channel model for `isac_fas_sim`.

## 1. Purpose

The channel model must generate full selected-placement CSI after fixed port indices have been converted to physical coordinates.

The scheduler uses compressed CSI summary features. The FD solver and evaluator use the full CSI arrays.

## 2. Inputs

Required inputs:

```text
port_coordinates [N_a, d_p]
user_positions [K, d_p]
object_positions [U, d_p]
rb_frequencies [B]
SystemConfig
```

Optional first-version inputs:

```text
scatterer_positions_comm [K, L_path-1, d_p]
scatterer_positions_sensing [U, L_s_path-1, d_p]
random_seed
```

## 3. Output

Return `ChannelBatch` with:

```text
h [K,B,N_a]
a [U,B,N_a]
H [K,B,N_a,N_a]
A [U,B,N_a,N_a]
```

## 4. LoS spherical-wave response

For a receiver or target at position `p` and active port coordinate `q_n`:

```text
d_n = ||p - q_n||_2
```

The response at frequency `f` is:

```text
response_n(f,p) = exp(-j*2*pi*f*d_n/c) / max(d_n, d_min_channel)
```

Variables:

- `f`: RB center frequency.
- `c`: speed of light.
- `d_min_channel`: numerical lower bound for distance.

## 5. Communication channel

For the first implementation, use LoS plus optional synthetic scatterer paths.

LoS path delay:

```text
tau_los[k] = ||user_positions[k] - bs_reference||_2 / c
```

For scatterer path `ell`, compute total path length:

```text
path_length = ||scatterer - bs_reference||_2 + ||user - scatterer||_2
```

and delay:

```text
tau_path[ell,k] = path_length / c
```

The channel is:

```text
h[k,b,n] = sum_ell alpha[ell,k] * exp(-j*2*pi*f_b*tau_path[ell,k]) * response_ell[n]
```

For the LoS path, `response_ell[n]` is the direct spherical response from port `n` to the user.

For a scatterer path, `response_ell[n]` is the spherical response from port `n` to the scatterer, multiplied by a scalar scatterer-to-user phase/amplitude term.

## 6. Sensing vector

Use the same structure for sensing objects:

```text
a[u,b,n] = sum_ell beta[ell,u] * exp(-j*2*pi*f_b*tau_s[ell,u]) * response_s_ell[n]
```

For the first implementation, the LoS sensing vector can use the direct spherical response from active ports to object position.

## 7. Reproducibility

Path gains and synthetic scatterers must be deterministic under a config seed.

Tests must verify:

1. fixed seed gives identical CSI;
2. changing port indices changes CSI;
3. changing user/object position changes CSI;
4. nonzero delay spread creates RB-dependent CSI;
5. Gram matrices equal outer products.
