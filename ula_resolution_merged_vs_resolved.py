"""Generate a publication-quality MUSIC angular-resolution comparison.

The script simulates the same two uncorrelated narrowband sources for a short
and a long half-wavelength ULA.  It searches a small, deterministic list of
parameter candidates until the short array has a merged response and the long
array has two resolved responses according to programmatic peak/valley tests.
"""

# %% Imports and reproducible experiment settings
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks


# Fixed seed used to derive an independent, repeatable realization per array.
RANDOM_SEED = 20260720

# Number of independently generated source snapshots (called L in the prompt).
NUM_SNAPSHOTS = 200

# Number of uncorrelated, equal-power sources used by the MUSIC model.
NUM_SOURCES = 2

# The short ULA always contains eight half-wavelength-spaced sensors.
N_SHORT = 8

# Candidate source separations, tested in the exact order specified.
DELTA_U_CANDIDATES = (0.08, 0.07, 0.09, 0.06)

# Candidate long-array sensor counts, tested in the exact order specified.
N_LONG_CANDIDATES = (32, 40, 48)

# Candidate receiver SNR values in dB, tested in the exact order specified.
SNR_DB_CANDIDATES = (5.0, 3.0, 8.0)

# Dense direction-cosine grid; 8001 points exceeds the requested minimum 4001.
U_SCAN = np.linspace(-0.16, 0.16, 8001, dtype=float)

# Lowest normalized spectrum level shown in the final figure.
DISPLAY_FLOOR_DB = -25.0


@dataclass(frozen=True)
class SpectrumResult:
    """One array's normalized MUSIC spectrum and its display-clipped copy."""

    u_scan: np.ndarray
    spectrum_db: np.ndarray
    display_db: np.ndarray


@dataclass(frozen=True)
class AcceptanceResult:
    """Peak locations, valley depths, and pass/fail decisions for both arrays."""

    short_peak_locations: np.ndarray
    long_peak_locations: np.ndarray
    short_valley_depth_db: float
    long_valley_depth_db: float
    short_is_merged: bool
    long_is_resolved: bool
    short_description: str


@dataclass(frozen=True)
class SelectedExperiment:
    """The first deterministic candidate that meets all visual requirements."""

    n_short: int
    n_long: int
    u1: float
    u2: float
    snr_db: float
    num_snapshots: int
    short_spectrum: SpectrumResult
    long_spectrum: SpectrumResult
    diagnostics: AcceptanceResult
    candidate_number: int


# %% ULA signal model and MUSIC pseudospectrum
def steering_vector(num_sensors: int, u: float | np.ndarray) -> np.ndarray:
    """Return a_N(u) for a half-wavelength ULA.

    The sensor index n is zero based, so each entry is exp(j*pi*n*u).  A scalar
    ``u`` returns shape [N], while a scan vector returns shape [N, num_points].
    """

    # Sensor indices n = 0, ..., N-1 define the ULA element positions in d/lambda.
    sensor_indices = np.arange(num_sensors, dtype=float)

    # Converting u to at least 1-D enables one vectorized expression for all scans.
    u_values = np.atleast_1d(np.asarray(u, dtype=float))

    # This is exactly [1, exp(j*pi*u), ..., exp(j*pi*(N-1)*u)]^T.
    steering = np.exp(1j * np.pi * sensor_indices[:, None] * u_values[None, :])
    return steering[:, 0] if np.ndim(u) == 0 else steering


def simulate_music_spectrum(
    num_sensors: int,
    source_locations: tuple[float, float],
    snr_db: float,
    num_snapshots: int,
    u_scan: np.ndarray,
    random_seed: int,
) -> SpectrumResult:
    """Generate array data, estimate covariance, and calculate MUSIC in dB."""

    # A deterministic seed sequence gives every array size its own realization.
    # Reusing this rule across candidates preserves reproducibility and independence.
    seed_sequence = np.random.SeedSequence([random_seed, num_sensors])
    rng = np.random.default_rng(seed_sequence)

    # A = [a_N(u1), a_N(u2)] has shape [N, K].
    steering_matrix = steering_vector(num_sensors, np.asarray(source_locations))

    # S contains two independent, unit-variance circular complex Gaussian sources.
    source_samples = (
        rng.standard_normal((NUM_SOURCES, num_snapshots))
        + 1j * rng.standard_normal((NUM_SOURCES, num_snapshots))
    ) / np.sqrt(2.0)

    # The noiseless received signal A S has shape [N, L].
    noiseless_data = steering_matrix @ source_samples

    # W0 is independent, unit-variance circular complex Gaussian receiver noise.
    unscaled_noise = (
        rng.standard_normal((num_sensors, num_snapshots))
        + 1j * rng.standard_normal((num_sensors, num_snapshots))
    ) / np.sqrt(2.0)

    # Measured average powers make the requested finite-sample SNR exact.
    signal_power = float(np.mean(np.abs(noiseless_data) ** 2))
    unscaled_noise_power = float(np.mean(np.abs(unscaled_noise) ** 2))
    snr_linear = 10.0 ** (snr_db / 10.0)
    noise_scale = np.sqrt(signal_power / (snr_linear * unscaled_noise_power))
    receiver_noise = noise_scale * unscaled_noise

    # X = A S + W is the observed narrowband array snapshot matrix.
    received_data = noiseless_data + receiver_noise

    # R_hat = X X^H / L is the Hermitian sample spatial covariance matrix.
    sample_covariance = received_data @ received_data.conj().T / num_snapshots

    # eigh returns eigenvalues in ascending order for a Hermitian matrix.
    eigenvalues, eigenvectors = np.linalg.eigh(sample_covariance)
    del eigenvalues  # Only the eigenvector ordering is needed after decomposition.

    # The smallest N-K eigenvectors span the estimated receiver-noise subspace E_n.
    noise_subspace = eigenvectors[:, : num_sensors - NUM_SOURCES]

    # Evaluate all steering vectors on the dense scan grid at once.
    scan_steering = steering_vector(num_sensors, u_scan)

    # E_n^H a_N(u) is the projection of a scan vector onto the noise subspace.
    noise_projection = noise_subspace.conj().T @ scan_steering

    # MUSIC is the reciprocal squared projection norm; true directions are near-null.
    projection_energy = np.sum(np.abs(noise_projection) ** 2, axis=0)
    machine_floor = np.finfo(float).tiny
    music_linear = 1.0 / np.maximum(projection_energy, machine_floor)

    # Independently normalize this array's spectrum so its maximum is exactly 0 dB.
    normalized_linear = music_linear / np.max(music_linear)
    spectrum_db = 10.0 * np.log10(normalized_linear)
    spectrum_db -= np.max(spectrum_db)

    # Clip only the plotted copy; peak tests use the full, unclipped dB spectrum.
    display_db = np.maximum(spectrum_db, DISPLAY_FLOOR_DB)

    # Guard the normalization contract explicitly for future edits to this script.
    assert float(np.max(spectrum_db)) == 0.0
    assert float(np.max(display_db)) == 0.0

    return SpectrumResult(u_scan=u_scan, spectrum_db=spectrum_db, display_db=display_db)


# %% Programmatic merged/resolved acceptance tests
def _peak_indices(
    spectrum_db: np.ndarray,
    u_scan: np.ndarray,
    minimum_height_db: float,
    minimum_prominence_db: float,
) -> np.ndarray:
    """Detect stable local maxima using physical grid spacing for peak distance."""

    # Requiring 0.004 direction-cosine separation suppresses sample-grid duplicates.
    grid_spacing = float(u_scan[1] - u_scan[0])
    minimum_distance_samples = max(1, int(round(0.004 / grid_spacing)))

    # scipy.signal.find_peaks performs the required programmatic local-peak detection.
    peak_indices, _ = find_peaks(
        spectrum_db,
        height=minimum_height_db,
        prominence=minimum_prominence_db,
        distance=minimum_distance_samples,
    )
    return peak_indices


def _valley_depth_db(
    spectrum_db: np.ndarray,
    left_peak_index: int,
    right_peak_index: int,
) -> float:
    """Return how far the inter-peak valley lies below the lower peak."""

    # Sort indices so the inclusive slice always runs from left peak to right peak.
    left_index, right_index = sorted((left_peak_index, right_peak_index))

    # The lower peak is the more negative of the two independently normalized heights.
    lower_peak_height_db = float(
        min(spectrum_db[left_index], spectrum_db[right_index])
    )

    # The minimum between peaks is the inter-peak valley level.
    valley_level_db = float(np.min(spectrum_db[left_index : right_index + 1]))
    return lower_peak_height_db - valley_level_db


def evaluate_acceptance(
    short_spectrum: SpectrumResult,
    long_spectrum: SpectrumResult,
    u1: float,
    u2: float,
) -> AcceptanceResult:
    """Apply the requested merged-short and resolved-long conditions."""

    # Detect dominant short-array peaks; -6 dB excludes visually minor ripples.
    short_all_indices = _peak_indices(
        short_spectrum.spectrum_db,
        short_spectrum.u_scan,
        minimum_height_db=-6.0,
        minimum_prominence_db=0.05,
    )

    # Only peaks between the true directions participate in the short-array test.
    short_interval_mask = (
        (short_spectrum.u_scan[short_all_indices] >= u1)
        & (short_spectrum.u_scan[short_all_indices] <= u2)
    )
    short_interval_indices = short_all_indices[short_interval_mask]

    # Sort short peaks from largest to smallest so "two strongest" is unambiguous.
    if short_interval_indices.size:
        short_height_order = np.argsort(
            short_spectrum.spectrum_db[short_interval_indices]
        )[::-1]
        short_interval_indices = short_interval_indices[short_height_order]

    # One dominant local maximum is directly classified as a merged response.
    if short_interval_indices.size == 1:
        short_is_merged = True
        short_valley_depth_db = 0.0
        short_description = "single dominant peak"
        reported_short_indices = short_interval_indices

    # With multiple local maxima, a valley shallower than 1.5 dB is still merged.
    elif short_interval_indices.size >= 2:
        reported_short_indices = short_interval_indices[:2]
        short_valley_depth_db = _valley_depth_db(
            short_spectrum.spectrum_db,
            int(reported_short_indices[0]),
            int(reported_short_indices[1]),
        )
        short_is_merged = short_valley_depth_db < 1.5
        short_description = "two nearby maxima with a shallow valley"

    # No detected in-interval maximum does not demonstrate the requested merged peak.
    else:
        short_is_merged = False
        short_valley_depth_db = float("nan")
        short_description = "no dominant in-interval peak"
        reported_short_indices = short_interval_indices

    # Detect visually dominant long-array peaks over the complete scan interval.
    long_all_indices = _peak_indices(
        long_spectrum.spectrum_db,
        long_spectrum.u_scan,
        minimum_height_db=-6.0,
        minimum_prominence_db=0.5,
    )

    # "Near" adapts to separation while keeping the two matching windows disjoint.
    source_separation = u2 - u1
    peak_match_tolerance = 0.25 * source_separation

    # Match the strongest detected peak in each non-overlapping true-target window.
    matched_long_indices: list[int] = []
    for true_location in (u1, u2):
        near_mask = (
            np.abs(long_spectrum.u_scan[long_all_indices] - true_location)
            <= peak_match_tolerance
        )
        nearby_indices = long_all_indices[near_mask]
        if nearby_indices.size == 0:
            matched_long_indices = []
            break
        strongest_nearby = int(
            nearby_indices[
                np.argmax(long_spectrum.spectrum_db[nearby_indices])
            ]
        )
        matched_long_indices.append(strongest_nearby)

    # Two distinct matches are required before evaluating the inter-peak valley.
    if len(matched_long_indices) == 2 and len(set(matched_long_indices)) == 2:
        matched_long_indices.sort()
        long_valley_depth_db = _valley_depth_db(
            long_spectrum.spectrum_db,
            matched_long_indices[0],
            matched_long_indices[1],
        )
        long_is_resolved = long_valley_depth_db >= 3.0
    else:
        long_valley_depth_db = float("nan")
        long_is_resolved = False

    # Convert index diagnostics to direction-cosine locations for reporting.
    short_peak_locations = short_spectrum.u_scan[reported_short_indices]
    long_peak_locations = long_spectrum.u_scan[
        np.asarray(matched_long_indices, dtype=int)
    ]

    return AcceptanceResult(
        short_peak_locations=short_peak_locations,
        long_peak_locations=long_peak_locations,
        short_valley_depth_db=short_valley_depth_db,
        long_valley_depth_db=long_valley_depth_db,
        short_is_merged=short_is_merged,
        long_is_resolved=long_is_resolved,
        short_description=short_description,
    )


def select_experiment() -> SelectedExperiment:
    """Return the first ordered candidate satisfying both visual conditions."""

    # product preserves the specified order of every parameter candidate list.
    candidate_iterator = product(
        DELTA_U_CANDIDATES,
        N_LONG_CANDIDATES,
        SNR_DB_CANDIDATES,
    )

    for candidate_number, (delta_u, n_long, snr_db) in enumerate(
        candidate_iterator, start=1
    ):
        # Symmetric directions keep the initial Delta_u=0.08 pair at -0.04,+0.04.
        u1 = -delta_u / 2.0
        u2 = delta_u / 2.0
        source_locations = (u1, u2)

        # The two arrays use the same directions, SNR, and snapshot count.
        short_spectrum = simulate_music_spectrum(
            num_sensors=N_SHORT,
            source_locations=source_locations,
            snr_db=snr_db,
            num_snapshots=NUM_SNAPSHOTS,
            u_scan=U_SCAN,
            random_seed=RANDOM_SEED,
        )
        long_spectrum = simulate_music_spectrum(
            num_sensors=n_long,
            source_locations=source_locations,
            snr_db=snr_db,
            num_snapshots=NUM_SNAPSHOTS,
            u_scan=U_SCAN,
            random_seed=RANDOM_SEED,
        )

        # No curve is fabricated: selection relies only on simulated MUSIC outputs.
        diagnostics = evaluate_acceptance(
            short_spectrum=short_spectrum,
            long_spectrum=long_spectrum,
            u1=u1,
            u2=u2,
        )

        if diagnostics.short_is_merged and diagnostics.long_is_resolved:
            return SelectedExperiment(
                n_short=N_SHORT,
                n_long=n_long,
                u1=u1,
                u2=u2,
                snr_db=snr_db,
                num_snapshots=NUM_SNAPSHOTS,
                short_spectrum=short_spectrum,
                long_spectrum=long_spectrum,
                diagnostics=diagnostics,
                candidate_number=candidate_number,
            )

    raise RuntimeError(
        "None of the deterministic parameter candidates met both peak/valley "
        "acceptance conditions."
    )


# %% Publication-quality single-axes figure and output reporting
def create_figure(selected: SelectedExperiment) -> tuple[plt.Figure, plt.Axes]:
    """Create the requested clean, 16:9, one-axes comparison figure."""

    # Large sans-serif typography and editable SVG/PDF text suit academic slides.
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 17,
            "axes.labelsize": 21,
            "xtick.labelsize": 17,
            "ytick.labelsize": 17,
            "legend.fontsize": 16.5,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )

    # A 12.8 x 7.2 inch canvas has the exact 16:9 aspect ratio used by slides.
    figure = plt.figure(figsize=(12.8, 7.2), facecolor="white")

    # add_axes explicitly creates exactly one axes (no subplots are used).
    axes = figure.add_axes([0.105, 0.145, 0.865, 0.81], facecolor="white")

    # Muted orange distinguishes the broad merged response without dominating it.
    axes.plot(
        selected.short_spectrum.u_scan,
        selected.short_spectrum.display_db,
        color="#B36B25",
        linewidth=2.6,
        label="Short aperture: merged peak",
        zorder=2,
    )

    # Solid blue emphasizes the two narrow, resolved long-aperture peaks.
    axes.plot(
        selected.long_spectrum.u_scan,
        selected.long_spectrum.display_db,
        color="#1F5AA6",
        linewidth=2.6,
        label="Long aperture: two resolved peaks",
        zorder=3,
    )

    # Dashed reference lines mark the two true direction-cosine locations.
    for true_location in (selected.u1, selected.u2):
        axes.axvline(
            true_location,
            color="#4A4A4A",
            linestyle=(0, (5, 5)),
            linewidth=1.5,
            alpha=0.72,
            zorder=1,
        )

        # A compact downward arrow makes each dashed line read as a true target.
        axes.annotate(
            "",
            xy=(true_location, -1.9),
            xytext=(true_location, 0.65),
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#3F3F3F",
                "linewidth": 1.4,
                "mutation_scale": 12,
            },
            annotation_clip=False,
            zorder=4,
        )

    # Requested scan limits, dB limits, and PowerPoint-friendly major ticks.
    axes.set_xlim(-0.16, 0.16)
    axes.set_ylim(DISPLAY_FLOOR_DB, 1.0)
    axes.set_xticks(np.arange(-0.16, 0.1601, 0.04))
    axes.set_yticks([-25, -20, -15, -10, -5, 0])

    # Axis wording follows the requested direction-cosine and normalization labels.
    axes.set_xlabel("Direction cosine $u$", labelpad=11)
    axes.set_ylabel("Normalized MUSIC spectrum (dB)", labelpad=13)

    # A light, unobtrusive major grid supports approximate reading on a slide.
    axes.grid(
        True,
        which="major",
        color="#D9D9D9",
        linewidth=0.85,
        alpha=0.72,
    )
    axes.set_axisbelow(True)

    # Thin neutral spines keep the white plot clean; top/right borders are removed.
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    axes.spines["left"].set_color("#555555")
    axes.spines["bottom"].set_color("#555555")
    axes.spines["left"].set_linewidth(1.1)
    axes.spines["bottom"].set_linewidth(1.1)
    axes.tick_params(axis="both", colors="#333333", width=1.0, length=5)

    # The legend occupies empty upper-right scan space and avoids the central peaks.
    legend = axes.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#D0D0D0",
        framealpha=0.96,
        borderpad=0.7,
        handlelength=3.0,
    )
    legend.get_frame().set_linewidth(0.9)

    # This assertion enforces the user's one-figure/one-axes design constraint.
    assert len(figure.axes) == 1
    return figure, axes


def save_figure(figure: plt.Figure, output_directory: Path) -> tuple[Path, ...]:
    """Save PNG, SVG, and PDF versions next to the script or notebook."""

    # The common stem is exactly the filename requested by the prompt.
    output_stem = output_directory / "ula_resolution_merged_vs_resolved"
    output_paths = tuple(output_stem.with_suffix(suffix) for suffix in (".png", ".svg", ".pdf"))

    # The PNG uses 350 dpi, while SVG/PDF remain vector publication formats.
    figure.savefig(output_paths[0], dpi=350, facecolor="white")
    figure.savefig(output_paths[1], facecolor="white")
    figure.savefig(output_paths[2], facecolor="white")
    return output_paths


def _format_locations(locations: np.ndarray) -> str:
    """Format detected direction-cosine peaks compactly and consistently."""

    return "[" + ", ".join(f"{location:+.5f}" for location in locations) + "]"


def print_summary(selected: SelectedExperiment, output_paths: tuple[Path, ...]) -> None:
    """Print all selected parameters and requested peak/valley diagnostics."""

    # A single-peak merged response has no two-peak valley, reported as 0 dB by design.
    short_valley_note = (
        " (single dominant peak; no inter-peak notch)"
        if selected.diagnostics.short_description == "single dominant peak"
        else ""
    )

    print("Selected reproducible MUSIC resolution experiment")
    print(f"  candidate number = {selected.candidate_number}")
    print(f"  N_short = {selected.n_short}")
    print(f"  N_long = {selected.n_long}")
    print(f"  u1 = {selected.u1:+.5f}")
    print(f"  u2 = {selected.u2:+.5f}")
    print(f"  SNR = {selected.snr_db:g} dB")
    print(f"  snapshots L = {selected.num_snapshots}")
    print(f"  fixed random seed = {RANDOM_SEED}")
    print("Detected peak locations")
    print(
        "  short aperture = "
        f"{_format_locations(selected.diagnostics.short_peak_locations)}"
    )
    print(
        "  long aperture = "
        f"{_format_locations(selected.diagnostics.long_peak_locations)}"
    )
    print("Valley depths relative to the lower nearby peak")
    print(
        f"  short aperture = {selected.diagnostics.short_valley_depth_db:.3f} dB"
        f"{short_valley_note}"
    )
    print(
        f"  long aperture = {selected.diagnostics.long_valley_depth_db:.3f} dB"
    )
    print(
        "Acceptance = PASS: short response is merged and long response is resolved."
    )
    print("Saved figure files")
    for output_path in output_paths:
        print(f"  {output_path.resolve()}")


def main(
    output_directory: str | Path | None = None,
    show: bool = True,
) -> tuple[SelectedExperiment, plt.Figure, plt.Axes]:
    """Run the candidate search, save all outputs, report diagnostics, and plot."""

    # Default to the current directory so the function also works naturally in Jupyter.
    resolved_output_directory = (
        Path.cwd() if output_directory is None else Path(output_directory)
    ).resolve()

    # Select only a genuine simulated realization that passes both visual checks.
    selected = select_experiment()
    figure, axes = create_figure(selected)
    output_paths = save_figure(figure, resolved_output_directory)
    print_summary(selected, output_paths)

    # Display after saving and reporting; notebook backends render this inline.
    if show:
        plt.show()

    return selected, figure, axes


# %% Execute when run as a standalone Python script
if __name__ == "__main__":
    main(output_directory=Path(__file__).resolve().parent, show=True)
