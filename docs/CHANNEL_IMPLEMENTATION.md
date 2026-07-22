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
path_gain_mode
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

For the first implementation, use LoS plus optional one-bounce scatterer paths.
The LoS channel is the direct spherical response:

```text
h_los[k,b,n] = response_n(f_b, user_positions[k])
```

For scatterer path `ell`, the physical one-bounce response is:

```text
h_scatter[ell,k,b,n] =
    alpha[ell,k]
    * response_n(f_b, scatterer_positions_comm[k,ell])
    * scalar_response(f_b, scatterer_positions_comm[k,ell], user_positions[k])
```

Do not multiply either term by an additional reference-delay phase. The
spherical responses already contain the direct and one-bounce path phases.

The full communication channel is:

```text
h[k,b,n] = h_los[k,b,n] + sum_ell h_scatter[ell,k,b,n]
```

## 6. Sensing vector

Use the same structure for sensing objects:

```text
a_los[u,b,n] = response_n(f_b, object_positions[u])
```

```text
a_scatter[ell,u,b,n] =
    beta[ell,u]
    * response_n(f_b, scatterer_positions_sensing[u,ell])
    * scalar_response(f_b, scatterer_positions_sensing[u,ell], object_positions[u])
```

```text
a[u,b,n] = a_los[u,b,n] + sum_ell a_scatter[ell,u,b,n]
```

## 7. Path gain mode

Scatterer reflection coefficients use `SystemConfig.path_gain_mode`:

```text
deterministic: alpha and beta are real fixed coefficients
random:        alpha and beta keep the old synthetic random complex phases
```

The default is `deterministic`.

## 8. Reproducibility

Path gains and synthetic scatterers must be deterministic under a config seed.

Tests must verify:

1. fixed seed gives identical CSI;
2. changing port indices changes CSI;
3. changing user/object position changes CSI;
4. nonzero delay spread creates RB-dependent CSI;
5. Gram matrices equal outer products.
