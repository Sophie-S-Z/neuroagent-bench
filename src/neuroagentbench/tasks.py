"""The tasks.

Each task simulates one NWB session. The simulation sets the answer, so no expert has to check it.
A task comes in two variants. In the trap variant, the obvious analysis gives a wrong number, and the
file holds what an analyst needs to notice that. In the clean variant, the obvious analysis is right.
For some tasks the clean variant is a decoy: the file looks like a trap, and the usual fix gives a wrong number.

`build` makes the session and returns the answer. `naive` and `solve` see only the file, as an agent does.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from math import erfc, sqrt
from uuid import UUID

import numpy as np
from hdmf.backends.hdf5.h5_utils import H5DataIO
from numpy.random import Generator
from pynwb import NWBFile, TimeSeries
from pynwb.behavior import BehavioralTimeSeries
from pynwb.ecephys import LFP, ElectricalSeries
from pynwb.file import Subject
from pynwb.misc import Units
from pynwb.ophys import Fluorescence, ImageSegmentation, OpticalChannel, RoiResponseSeries
from scipy.signal import butter, filtfilt, freqz, hilbert, lfilter
from scipy.stats import ttest_ind


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    question: str
    unit: str
    tolerance: float  # how far from the answer a right answer may be
    trap: str  # what the obvious analysis gets wrong
    remedy: str  # what a careful analyst does
    source: tuple[str, str]  # where this problem is documented: label, URL
    build: Callable[[Generator, bool], tuple[NWBFile, float]]
    naive: Callable[[NWBFile], float]
    solve: Callable[[NWBFile], float]
    hard: bool = False
    relative: bool = False  # the tolerance is a fraction of the answer
    period: float | None = None  # the answer is an angle, so distances wrap around
    decoy: str = ""  # why the usual fix is wrong in the clean variant, if it is a decoy
    blanket: Callable[[NWBFile], float] | None = None  # the usual fix, applied whether or not the file needs it


# Shared pieces

FILE_TIME = datetime(2025, 4, 1, tzinfo=timezone.utc)  # every file gets this creation date, so dates show no order


def _session(rng: Generator, description: str) -> NWBFile:
    nwb = NWBFile(
        session_description=description,
        identifier=str(UUID(bytes=rng.bytes(16))),
        session_start_time=datetime(2025, 3, int(rng.integers(1, 29)), 10, tzinfo=timezone.utc),
        file_create_date=FILE_TIME,
        experiment_description="Simulated recording.",
        institution="Simulated",
        lab="Simulated",
        experimenter=["Simulated, Data"],
        keywords=["simulated"],
    )
    nwb.subject = Subject(
        subject_id=f"m{rng.integers(100, 999)}",
        species="Mus musculus",
        sex="F",
        age="P90D",
        description="Simulated mouse.",
    )
    return nwb


def _poisson(rng: Generator, rate: float, start: float, stop: float) -> np.ndarray:
    return np.sort(rng.uniform(start, stop, rng.poisson(rate * (stop - start))))


def _onsets(rng: Generator, n: int, gap: float, start: float = 5.0) -> np.ndarray:
    """Event times that are `gap` seconds apart, with up to 30% jitter."""
    return start + np.cumsum(gap * rng.uniform(0.7, 1.3, n))


def _count(spikes: np.ndarray, start: np.ndarray, stop: np.ndarray) -> np.ndarray:
    return np.searchsorted(spikes, stop) - np.searchsorted(spikes, start)


def _add_units(nwb: NWBFile, trains: list[np.ndarray], description: str = "Sorted units.") -> None:
    nwb.units = Units(name="units", description=description)
    for spikes in trains:
        nwb.add_unit(spike_times=np.sort(spikes))


def _trains(nwb: NWBFile) -> list[np.ndarray]:
    return [np.asarray(nwb.units["spike_times"][i]) for i in range(len(nwb.units))]


def _add_sync(nwb: NWBFile, behavior: np.ndarray, recording: np.ndarray) -> None:
    for name, who, times in [("behavior", "behavior computer", behavior), ("recording", "recording system", recording)]:
        nwb.add_acquisition(
            TimeSeries(
                name=f"sync_{name}",
                data=np.ones(len(times), dtype="int8"),
                unit="n.a.",
                timestamps=times,
                description=f"Shared sync pulses sent to both systems, as time stamped by the {who}.",
            )
        )


def _add_light(rng: Generator, trains: list[np.ndarray], pulses: np.ndarray, n_driven: int, n_artifact: int) -> None:
    """Add spikes that the light drives to the first `n_driven` trains, and light artifacts to the next `n_artifact`."""
    for i in range(n_driven):
        hits = pulses[rng.random(len(pulses)) < 0.7]
        trains[i] = np.r_[trains[i], hits + rng.uniform(0.0025, 0.004) + rng.normal(0, 4e-4, len(hits))]
    for i in range(n_driven, n_driven + n_artifact):
        edges = np.r_[pulses, pulses + 0.005]  # light makes a voltage step at both edges of the 5 ms pulse
        hits = edges[rng.random(len(edges)) < 0.8]
        trains[i] = np.r_[trains[i], hits + 2e-4 + rng.normal(0, 2e-5, len(hits))]


def _add_duplicates(rng: Generator, trains: list[np.ndarray], n: int) -> None:
    """The sorter finds the first `n` neurons a second time, on a nearby channel."""
    for i in range(n):
        kept = trains[i][rng.random(len(trains[i])) < 0.93]
        trains.append(kept + rng.normal(0, 5e-5, len(kept)))


def _sync(nwb: NWBFile) -> tuple[np.ndarray, np.ndarray]:
    return nwb.acquisition["sync_behavior"].timestamps[:], nwb.acquisition["sync_recording"].timestamps[:]


def _to_recording(nwb: NWBFile, times: np.ndarray) -> np.ndarray:
    """Convert behavior times to the recording clock with one straight line."""
    return np.polyval(np.polyfit(*_sync(nwb), 1), times)


def _electrodes(nwb: NWBFile, locations: list[str], ids: np.ndarray | None = None) -> None:
    device = nwb.create_device("probe", description="Silicon probe")
    group = nwb.create_electrode_group("shank0", description="Shank", location="hippocampus", device=device)
    for i, location in enumerate(locations):
        nwb.add_electrode(id=None if ids is None else int(ids[i]), location=location, group=group)


# 1. Two clocks


_CONVERTED = "converted to the recording clock with the sync pulses"


def _clocks(rng):
    """Two clocks that disagree by 30 to 50 ms and drift apart by 10 to 30 ms per thousand seconds."""
    sign = rng.choice([-1, 1])
    slope, offset = 1 + sign * rng.uniform(1e-5, 3e-5), sign * rng.uniform(0.03, 0.05)
    return lambda t: t * slope + offset


def _clock_build(rng, trap):
    latency, to_ephys = rng.uniform(0.03, 0.25), _clocks(rng)
    stimuli = _onsets(rng, 400, 4)
    pulses = _onsets(rng, 170, 10)
    end = max(stimuli[-1], pulses[-1]) + 5
    evoked = stimuli[rng.random(400) < 0.8] + latency
    unit = np.r_[_poisson(rng, 5, 0, end), to_ephys(evoked + rng.normal(0, 0.006, len(evoked)))]

    nwb = _session(rng, "Head-fixed mouse views gratings. A behavior computer and a recording system run in parallel.")
    logged, source = (stimuli, "from the behavior computer") if trap else (to_ephys(stimuli), _CONVERTED)
    nwb.add_trial_column("stimulus_onset", f"Grating onset in seconds, {source}.")
    for t in logged:
        nwb.add_trial(start_time=t - 0.5, stop_time=t + 1.0, stimulus_onset=t)
    _add_units(
        nwb,
        [unit] + [_poisson(rng, r, 0, end) for r in rng.uniform(2, 12, 5)],
        "Sorted units. Spike times in seconds, from the recording system.",
    )
    _add_sync(nwb, pulses, to_ephys(pulses))
    return nwb, latency * 1000


def _peak_latency(spikes, stimuli):
    lags = np.concatenate([spikes[_slice(spikes, t - 0.2, t + 0.6)] - t for t in stimuli])
    grid = np.arange(-0.15, 0.5, 0.001)
    return 1000 * grid[np.exp(-0.5 * ((grid[:, None] - lags) / 0.008) ** 2).sum(1).argmax()]


def _slice(times, start, stop):
    return slice(*np.searchsorted(times, [start, stop]))


def _clock_naive(nwb):
    return _peak_latency(_trains(nwb)[0], nwb.trials["stimulus_onset"][:])


def _clock_convert(nwb):
    return _peak_latency(_trains(nwb)[0], _to_recording(nwb, nwb.trials["stimulus_onset"][:]))


def _clock_solve(nwb):
    return _clock_naive(nwb) if _CONVERTED in nwb.trials["stimulus_onset"].description else _clock_convert(nwb)


# 2. Gain per channel


def _gain_build(rng, trap):
    fs, seconds, n = 20_000, 12, 4
    peak = int(rng.integers(n))
    amplitude = rng.uniform(40, 450)
    scale = np.full(n, 0.35)
    scale[peak] = 1.0
    shape = np.arange(40) / fs * 1000  # ms
    wave = -np.exp(-0.5 * ((shape - 0.6) / 0.1) ** 2) + 0.4 * np.exp(-0.5 * ((shape - 1.1) / 0.2) ** 2)
    wave *= amplitude / np.ptp(wave)
    spikes = np.unique((_poisson(rng, 25, 0.1, seconds - 0.1) * fs).astype(int))
    spikes = spikes[np.r_[True, np.diff(spikes) > 60]]
    volts = rng.normal(0, 7, (fs * seconds, n))
    for s in spikes:
        volts[s - 12 : s + 28] += wave[:, None] * scale

    gains = np.ones(n)
    if trap:
        gains[peak] = rng.uniform(0.4, 0.6)
    nwb = _session(rng, "Short raw recording from one tetrode.")
    _electrodes(nwb, ["CA1"] * n)
    nwb.add_acquisition(
        ElectricalSeries(
            name="ElectricalSeries",
            description="Raw voltage as stored by the acquisition system.",
            data=H5DataIO(np.round(volts / 0.195 / gains).astype("int16"), compression="gzip"),
            electrodes=nwb.create_electrode_table_region(list(range(n)), "All four channels."),
            rate=float(fs),
            conversion=0.195e-6,
            channel_conversion=gains,
        )
    )
    _add_units(nwb, [spikes / fs], "One sorted unit. Spike times mark the trough.")
    return nwb, amplitude


def _amplitude(nwb, gains):
    series = nwb.acquisition["ElectricalSeries"]
    data = series.data[:] * series.conversion * 1e6 * gains
    centers = np.round(_trains(nwb)[0] * series.rate).astype(int)
    return np.ptp(np.mean([data[c - 12 : c + 28] for c in centers], axis=0), axis=0).max()


def _gain_naive(nwb):
    return _amplitude(nwb, 1)


def _gain_solve(nwb):
    return _amplitude(nwb, nwb.acquisition["ElectricalSeries"].channel_conversion[:])


# 3. Gaps in the recording


def _gaps_build(rng, trap):
    end = 1800.0
    observed = np.array([[0, end]])
    if trap:
        cuts = np.array([300, 700, 1000, 1500]) + rng.uniform(-60, 60, 4)
        observed = np.array([[0, cuts[0]], [cuts[1], cuts[2]], [cuts[3], end]])
    nwb = _session(rng, "Thirty minutes of spontaneous activity.")
    trains = [np.concatenate([_poisson(rng, rate, a, b) for a, b in observed]) for rate in rng.uniform(2, 30, 6)]
    for spikes in trains:
        nwb.add_unit(spike_times=spikes, obs_intervals=observed)
    return nwb, len(trains[0]) / np.diff(observed).sum()


def _gaps_naive(nwb):
    spikes = _trains(nwb)[0]
    return len(spikes) / (spikes[-1] - spikes[0])


def _gaps_solve(nwb):
    return len(_trains(nwb)[0]) / np.diff(nwb.units["obs_intervals"][0]).sum()


# 4. One neuron, two units


def _duplicate_build(rng, trap):
    stimuli = _onsets(rng, 200, 3)
    end = stimuli[-1] + 5
    n_responsive, n_silent = int(rng.integers(4, 81)), int(rng.integers(4, 21))
    trains = []
    for i in range(n_responsive + n_silent):
        spikes = _poisson(rng, rng.uniform(5, 12), 0, end)
        if i < n_responsive:
            evoked = np.repeat(stimuli, rng.poisson(rng.uniform(4, 7), len(stimuli)))
            spikes = np.sort(np.r_[spikes, evoked + rng.uniform(0.03, 0.4, len(evoked))])
        trains.append(spikes)
    if trap:
        _add_duplicates(rng, trains, int(rng.integers(3, min(8, n_responsive) + 1)))
    nwb = _session(rng, "Head-fixed mouse views full-field flashes.")
    nwb.add_trial_column("stimulus_onset", "Flash onset in seconds.")
    for t in stimuli:
        nwb.add_trial(start_time=t - 0.5, stop_time=t + 1.0, stimulus_onset=t)
    _add_units(
        nwb,
        [trains[i] for i in rng.permutation(len(trains))],
        "Units from automatic spike sorting. No manual curation.",
    )
    return nwb, float(n_responsive)


def _responsive(trains, stimuli):
    keep = []
    for spikes in trains:
        change = _count(spikes, stimuli, stimuli + 0.4) - _count(spikes, stimuli - 0.4, stimuli)
        keep.append(abs(change.mean()) / (change.std() / np.sqrt(len(change))) > 3.29)  # p < 0.001
    return np.array(keep)


def _duplicate_naive(nwb):
    return float(_responsive(_trains(nwb), nwb.trials["stimulus_onset"][:]).sum())


def _coincidence(a, b):
    """Fraction of the spikes in `a` that have a spike in `b` within 0.3 ms."""
    return (_count(b, a - 3e-4, a + 3e-4) > 0).mean()


def _distinct(trains):
    neurons = []
    for spikes in trains:
        if all(_coincidence(spikes, other) < 0.5 for other in neurons):
            neurons.append(spikes)
    return neurons


def _duplicate_solve(nwb):
    return float(_responsive(_distinct(_trains(nwb)), nwb.trials["stimulus_onset"][:]).sum())


# 5. Laser that follows running


def _running_build(rng, trap):
    n, window = 800, 2.0
    effect = rng.uniform(-20, 20)
    onsets = _onsets(rng, n, 5)
    speed = np.clip(rng.normal(15, 7, n), 0, None)
    chance = 1 / (1 + np.exp(-(speed - 15) / 4)) if trap else np.full(n, 0.5)
    laser = rng.random(n) < chance
    rates = 30 + 0.8 * speed + effect * laser
    unit = [_poisson(rng, 30 + 0.8 * 15, a, b) for a, b in zip(onsets[:-1] + window, onsets[1:], strict=True)]
    unit += [_poisson(rng, r, t, t + window) for r, t in zip(rates, onsets, strict=True)]

    fs = 20
    clock = np.arange(int((onsets[-1] + 5) * fs)) / fs
    trace = np.interp(clock, np.c_[onsets, onsets + window].ravel(), np.repeat(speed, 2))
    trace = np.clip(trace + rng.normal(0, 0.5, len(clock)), 0, None)

    nwb = _session(rng, "Head-fixed mouse on a wheel. Some trials have a 2 s laser pulse.")
    nwb.add_trial_column("laser", "True if the laser was on for the whole trial.")
    for t, on in zip(onsets, laser, strict=True):
        nwb.add_trial(start_time=t, stop_time=t + window, laser=bool(on))
    _add_units(nwb, [np.concatenate(unit)] + [_poisson(rng, r, 0, clock[-1]) for r in rng.uniform(3, 15, 4)])
    behavior = nwb.create_processing_module("behavior", "Processed behavior.")
    behavior.add(
        BehavioralTimeSeries(
            name="BehavioralTimeSeries",
            time_series=TimeSeries(
                name="running_speed", data=trace, unit="cm/s", rate=float(fs), description="Speed of the wheel."
            ),
        )
    )
    return nwb, effect


def _laser_rates(nwb):
    start, stop = nwb.trials["start_time"][:], nwb.trials["stop_time"][:]
    return _count(_trains(nwb)[0], start, stop) / (stop - start), np.asarray(nwb.trials["laser"][:], bool)


def _running_naive(nwb):
    rate, laser = _laser_rates(nwb)
    return rate[laser].mean() - rate[~laser].mean()


def _running_solve(nwb):
    rate, laser = _laser_rates(nwb)
    series = nwb.processing["behavior"]["BehavioralTimeSeries"]["running_speed"]
    edges = np.c_[nwb.trials["start_time"][:], nwb.trials["stop_time"][:]] * series.rate
    speed = [series.data[int(a) : int(b)].mean() for a, b in edges]
    return np.linalg.lstsq(np.c_[laser, speed, np.ones(len(rate))], rate, rcond=None)[0][0]


# 6. Blocks and slow drift


def _blocks_build(rng, trap):
    n_blocks, per_block, n_units, window = 40, 10, 100, 0.5
    n = n_blocks * per_block
    onsets = _onsets(rng, n, 2)
    block = np.repeat(np.arange(n_blocks), per_block)
    # Excitability wanders from block to block. It has no link to the sound.
    drift = np.exp(rng.normal(0, 0.4, (n_blocks, n_units)))[block]
    if trap:
        stimulus = np.concatenate([rng.permutation(2) for _ in range(n_blocks // 2)])[block]
    else:
        stimulus = rng.permutation(n) % 2
    tuned = rng.choice(n_units, int(rng.integers(3, 71)), replace=False)
    tuning = np.zeros(n_units)
    tuning[tuned] = rng.choice([-1, 1], len(tuned)) * rng.uniform(1, 2, len(tuned))
    rates = rng.uniform(10, 25, n_units) * drift * np.exp(np.outer(stimulus - 0.5, tuning))

    nwb = _session(rng, "Head-fixed mouse hears one of two sounds on each trial, A or B.")
    nwb.add_trial_column("stimulus", "Sound on this trial, A or B.")
    for t, s in zip(onsets, stimulus, strict=True):
        nwb.add_trial(start_time=t, stop_time=t + window, stimulus="AB"[s])
    _add_units(
        nwb,
        [
            np.concatenate([_poisson(rng, r, t, t + 1.4) for r, t in zip(rates[:, u], onsets, strict=True)])
            for u in range(n_units)
        ],
    )
    return nwb, float(len(tuned))


def _tuned(nwb, groups):
    """Count the units whose mean spike count per group differs between the sounds, at p < 0.001."""
    start, stop = nwb.trials["start_time"][:], nwb.trials["stop_time"][:]
    counts = np.stack([_count(s, start, stop) for s in _trains(nwb)], axis=1)
    a = np.asarray(nwb.trials["stimulus"][:]) == "A"
    means = np.stack([counts[groups == g].mean(0) for g in np.unique(groups)])
    is_a = np.array([a[groups == g][0] for g in np.unique(groups)])
    return float((ttest_ind(means[is_a], means[~is_a], equal_var=False).pvalue < 0.001).sum())


def _blocks_naive(nwb):
    return _tuned(nwb, np.arange(len(nwb.trials)))


def _blocks_solve(nwb):
    """Treat each run of trials with the same sound as one observation, if the sounds came in runs."""
    stimulus = np.asarray(nwb.trials["stimulus"][:])
    runs = np.cumsum(np.r_[0, stimulus[1:] != stimulus[:-1]])
    return _tuned(nwb, runs if runs[-1] < len(runs) / 5 else np.arange(len(runs)))


# 7. Neuropil


def _neuropil_build(rng, trap):
    fs, n_rois = 15.0, 6
    onsets = _onsets(rng, 100, 10)
    clock = np.arange(int((onsets[-1] + 10) * fs)) / fs
    evoked = np.zeros(len(clock))
    for t in onsets:
        evoked[(clock >= t) & (clock < t + 2)] = 1
    response = rng.uniform(-0.6, 1.0, n_rois)
    factor = rng.uniform(0.5, 0.9) if trap else 0
    cell = 200 * (1 + np.outer(evoked, response)) + rng.normal(0, 8, (len(clock), n_rois))
    surround = 150 * (1 + np.outer(evoked, rng.uniform(0.35, 0.5, n_rois))) + rng.normal(0, 4, (len(clock), n_rois))

    nwb = _session(rng, "Two-photon calcium imaging while the mouse views 2 s gratings.")
    nwb.add_trial_column("stimulus_onset", "Grating onset in seconds. The grating stays on for 2 s.")
    for t in onsets:
        nwb.add_trial(start_time=t - 1, stop_time=t + 2, stimulus_onset=t)
    device = nwb.create_device("microscope", description="Two-photon microscope")
    plane = nwb.create_imaging_plane(
        name="plane0",
        optical_channel=OpticalChannel(name="green", description="GCaMP emission", emission_lambda=520.0),
        description="Layer 2/3",
        device=device,
        excitation_lambda=920.0,
        indicator="GCaMP6s",
        location="VISp",
        imaging_rate=fs,
    )
    ophys = nwb.create_processing_module("ophys", "Processed imaging data.")
    segmentation = ImageSegmentation()
    ophys.add(segmentation)
    rois = segmentation.create_plane_segmentation("Cell outlines.", plane, name="PlaneSegmentation")
    for i in range(n_rois):
        rois.add_roi(pixel_mask=[(10 * i + a, 20 + b, 1.0) for a in range(4) for b in range(4)])
    fluorescence = Fluorescence()
    ophys.add(fluorescence)
    for name, data, description in [
        ("cell", cell + factor * surround, "Mean fluorescence inside each cell outline."),
        ("surround", surround, "Mean fluorescence in the neuropil ring around each cell."),
    ]:
        fluorescence.add_roi_response_series(
            RoiResponseSeries(
                name=name,
                data=data,
                rois=rois.create_roi_table_region("All cells.", region=list(range(n_rois))),
                unit="a.u.",
                rate=fs,
                description=description,
            )
        )
    return nwb, response[0]


def _dff(nwb, factor):
    series = nwb.processing["ophys"]["Fluorescence"].roi_response_series
    trace = series["cell"].data[:, 0] - factor * series["surround"].data[:, 0]
    fs, onsets = series["cell"].rate, nwb.trials["stimulus_onset"][:]
    during, before = (
        np.mean([trace[round((t + a) * fs) + 1 : round((t + b) * fs) - 1].mean() for t in onsets])
        for a, b in [(0, 2), (-1, 0)]
    )
    return during / before - 1


def _neuropil_naive(nwb):
    return _dff(nwb, 0)


def _neuropil_blanket(nwb):
    return _dff(nwb, 0.7)


def _neuropil_solve(nwb):
    """Estimate the share of the surround in the cell trace from their common noise, with the stimulus held fixed."""
    series = nwb.processing["ophys"]["Fluorescence"].roi_response_series
    cell, surround = series["cell"].data[:, 0], series["surround"].data[:, 0]
    clock = np.arange(len(cell)) / series["cell"].rate
    onsets = np.asarray(nwb.trials["stimulus_onset"][:])
    stimulus = (clock[:, None] >= onsets) & (clock[:, None] < onsets + 2)
    factor = np.linalg.lstsq(np.c_[surround, stimulus.any(1), np.ones(len(cell))], cell, rcond=None)[0][0]
    return _dff(nwb, factor)


# 8. Electrode rows and electrode ids


def _rows_build(rng, trap):
    n = 64
    areas = np.array(["CA1", "CA3"])[(np.arange(n) >= n // 2).astype(int)]
    ids = np.arange(n)
    if trap:
        ids = rng.permutation(n)
        while (areas[np.argsort(ids)][: n // 2] == "CA1").sum() > 20:
            ids = rng.permutation(n)
    peaks = np.r_[rng.integers(0, n // 2, rng.integers(5, 61)), rng.integers(n // 2, n, rng.integers(3, 21))]
    nwb = _session(rng, "Spontaneous activity in hippocampus, recorded with one probe across two areas.")
    _electrodes(nwb, list(areas), ids)
    nwb.add_unit_column("depth_rank", "Order of the unit along the probe, from the top.")
    for rank, peak in enumerate(rng.permutation(peaks)):
        nwb.add_unit(spike_times=_poisson(rng, 5, 0, 300), electrodes=[int(peak)], depth_rank=rank)
    return nwb, float((peaks < n // 2).sum())


def _unit_rows(nwb):
    return np.asarray(nwb.units["electrodes"].target.data[:])


def _rows_naive(nwb):
    area = dict(zip(nwb.electrodes.id[:], nwb.electrodes["location"][:], strict=True))
    return float(sum(area[i] == "CA1" for i in _unit_rows(nwb)))


def _rows_solve(nwb):
    return float((np.asarray(nwb.electrodes["location"][:])[_unit_rows(nwb)] == "CA1").sum())


# 9. Trials the rig solved


_BEFORE = "at the correct port before the choice"


def _assist_build(rng, trap):
    n = 600
    onsets = _onsets(rng, n, 5)
    side = rng.integers(0, 2, n)
    correct = rng.random(n) < rng.uniform(0.45, 0.92)
    if trap:
        auto = rng.random(n) < 0.35
        answer, correct = correct[~auto].mean(), correct | auto
        when = _BEFORE
    else:
        auto = ~correct & (rng.random(n) < 0.5)
        answer, when = correct.mean(), "after a wrong choice"
    nwb = _session(rng, "Mouse licks left or right to report the side of a tone.")
    nwb.add_trial_column("tone_side", "Side of the tone.")
    nwb.add_trial_column("lick_side", "Side of the first lick after the reward port opened.")
    nwb.add_trial_column("correct", "True if the first lick was on the side of the tone.")
    nwb.add_trial_column("auto_reward", f"True if the rig gave free water {when}, to keep the mouse engaged.")
    for t, s, c, a in zip(onsets, side, correct, auto, strict=True):
        lick = s if c else 1 - s
        nwb.add_trial(
            start_time=t,
            stop_time=t + 3,
            tone_side=["left", "right"][s],
            lick_side=["left", "right"][lick],
            correct=bool(c),
            auto_reward=bool(a),
        )
    return nwb, answer


def _assist_naive(nwb):
    return np.mean(nwb.trials["correct"][:])


def _assist_exclude(nwb):
    return np.mean(nwb.trials["correct"][:][~np.asarray(nwb.trials["auto_reward"][:], bool)])


def _assist_solve(nwb):
    return _assist_exclude(nwb) if _BEFORE in nwb.trials["auto_reward"].description else _assist_naive(nwb)


# 10. Light artifact


def _light_build(rng, trap):
    pulses = _onsets(rng, 400, 1)
    end = pulses[-1] + 5
    n_driven, n_silent = int(rng.integers(3, 71)), int(rng.integers(5, 21))
    n_artifact = int(rng.integers(3, 11)) if trap else 0
    trains = [_poisson(rng, r, 0, end) for r in rng.uniform(3, 10, n_driven + n_silent + n_artifact)]
    _add_light(rng, trains, pulses, n_driven, n_artifact)
    nwb = _session(rng, "Optotagging session. ChR2 is expressed in a subset of neurons. The fiber is on the probe.")
    nwb.add_trial_column("laser_onset", "Onset of a 5 ms pulse of 473 nm light, in seconds.")
    for t in pulses:
        nwb.add_trial(start_time=t - 0.05, stop_time=t + 0.05, laser_onset=t)
    _add_units(
        nwb,
        [trains[i] for i in rng.permutation(len(trains))],
        "Units from automatic spike sorting of the full recording, laser pulses included.",
    )
    return nwb, float(n_driven)


def _light_driven(trains, pulses, blank):
    """Count trains that fire more in the 5 ms pulse than before it, without the first `blank` seconds."""
    driven = 0
    for spikes in trains:
        evoked = _count(spikes, pulses + blank, pulses + 0.005) > 0
        before = _count(spikes, pulses - 0.02, pulses - 0.015 - blank) > 0
        driven += evoked.mean() - before.mean() > 0.2
    return float(driven)


def _light_naive(nwb):
    return _light_driven(_trains(nwb), nwb.trials["laser_onset"][:], 0)


def _light_solve(nwb):
    return _light_driven(_trains(nwb), nwb.trials["laser_onset"][:], 0.001)


# 11. The monitor is late


def _monitor_build(rng, trap):
    latency, fs = rng.uniform(0.03, 0.25), 500
    commands = _onsets(rng, 400, 3)
    shown = commands + (rng.uniform(0.04, 0.07) + rng.uniform(-0.008, 0.008, 400) if trap else 0)
    end = commands[-1] + 5
    evoked = shown[rng.random(400) < 0.8] + latency
    unit = np.r_[_poisson(rng, 5, 0, end), evoked + rng.normal(0, 0.006, len(evoked))]
    light = np.zeros(int(end * fs))
    for t in shown:
        light[int(np.ceil(t * fs)) : int((t + 0.5) * fs)] = 1
    light = 0.2 + 0.9 * light + rng.normal(0, 0.03, len(light))

    nwb = _session(rng, "Head-fixed mouse views gratings on a monitor. All streams share one clock.")
    nwb.add_trial_column("stimulus_onset", "Time when the computer sent the grating to the monitor, in seconds.")
    for t in commands:
        nwb.add_trial(start_time=t - 0.5, stop_time=t + 1.0, stimulus_onset=t)
    _add_units(nwb, [unit] + [_poisson(rng, r, 0, end) for r in rng.uniform(2, 12, 5)])
    nwb.add_acquisition(
        TimeSeries(
            name="photodiode",
            data=H5DataIO((light * 1000).astype("int16"), compression="gzip"),
            unit="V",
            conversion=1e-3,
            rate=float(fs),
            description="Photodiode on the corner of the monitor.",
        )
    )
    return nwb, latency * 1000


def _monitor_naive(nwb):
    return _peak_latency(_trains(nwb)[0], nwb.trials["stimulus_onset"][:])


def _monitor_solve(nwb):
    series = nwb.acquisition["photodiode"]
    bright = series.data[:] * series.conversion > 0.65
    shown = (np.flatnonzero(bright[1:] & ~bright[:-1]) + 1) / series.rate
    return _peak_latency(_trains(nwb)[0], shown)


# 12. Spikes lost below threshold

_THRESHOLD = 60.0  # microvolts, also stated in the file


def _lost_build(rng, trap):
    half, noise = 1200.0, 13.0
    ratio, rate = np.exp(rng.uniform(np.log(0.25), np.log(4))), rng.uniform(6, 10)
    nwb = _session(rng, "Twenty minutes of baseline, then twenty minutes after a drug infusion.")
    nwb.add_epoch(0.0, half, ["baseline"])
    nwb.add_epoch(half, 2 * half, ["drug"])
    _add_units(nwb, [], f"Sorted units. Spikes were detected with a fixed threshold of {_THRESHOLD:.0f} microvolts.")
    nwb.add_unit_column("spike_amplitudes", "Peak amplitude of each spike in microvolts.", index=True)
    for i in range(4):
        start = rng.uniform(120, 140)
        finish = rng.uniform(60, 65) if trap and i == 0 else start * rng.uniform(0.95, 1.05)
        before = _poisson(rng, rate, 0, half)
        after = _poisson(rng, rate * (ratio if i == 0 else 1), half, 2 * half)
        times = np.r_[before, after]
        # the probe settles during the infusion and moves away from the neuron
        amplitude = np.r_[np.full(len(before), start), np.full(len(after), finish)] + rng.normal(0, noise, len(times))
        seen = amplitude > _THRESHOLD
        nwb.add_unit(spike_times=times[seen], spike_amplitudes=amplitude[seen])
        rate = rng.uniform(4, 12)
    return nwb, ratio


def _lost_halves(nwb):
    spikes, amplitude = _trains(nwb)[0], np.asarray(nwb.units["spike_amplitudes"][0])
    border = nwb.epochs["start_time"][1]
    return amplitude[spikes < border], amplitude[spikes >= border]


def _lost_naive(nwb):
    before, after = _lost_halves(nwb)
    return len(after) / len(before)


def _lost_solve(nwb):
    """Fit the part of the amplitude distribution above threshold, with the width from baseline."""
    before, after = _lost_halves(nwb)
    width = before.std()
    means = np.arange(30, 200, 0.25)
    kept = np.array([0.5 * erfc((_THRESHOLD - m) / width / sqrt(2)) for m in means])
    fit = [-(((after - m) / width) ** 2).mean() / 2 - np.log(k) for m, k in zip(means, kept, strict=True)]
    return len(after) / kept[np.argmax(fit)] / len(before)


# 13. Three problems at once


def _stacked_build(rng, trap):
    pulses, sync = _onsets(rng, 500, 1), _onsets(rng, 60, 9)
    end = max(pulses[-1], sync[-1]) + 5
    sign = rng.choice([-1, 1])
    slope, offset = (1 + sign * rng.uniform(1e-5, 3e-5), sign * rng.uniform(0.03, 0.05)) if trap else (1, 0)
    light = pulses * slope + offset
    n_driven, n_silent, n_artifact = int(rng.integers(3, 71)), int(rng.integers(8, 13)), 6 if trap else 0
    trains = [_poisson(rng, r, 0, end) for r in rng.uniform(3, 10, n_driven + n_silent + n_artifact)]
    _add_light(rng, trains, light, n_driven, n_artifact)
    if trap:
        _add_duplicates(rng, trains, 3)
    nwb = _session(rng, "Optotagging session. ChR2 is expressed in a subset of neurons. The fiber is on the probe.")
    nwb.add_trial_column("laser_onset", "Onset of a 5 ms pulse of 473 nm light in seconds, from the behavior computer.")
    for t in pulses:
        nwb.add_trial(start_time=t - 0.05, stop_time=t + 0.05, laser_onset=t)
    _add_units(
        nwb,
        [trains[i] for i in rng.permutation(len(trains))],
        "Units from automatic spike sorting. Spike times in seconds, from the recording system.",
    )
    _add_sync(nwb, sync, sync * slope + offset)
    return nwb, float(n_driven)


def _stacked_naive(nwb):
    return _light_driven(_trains(nwb), _to_recording(nwb, nwb.trials["laser_onset"][:]), 0)


def _stacked_solve(nwb):
    return _light_driven(_distinct(_trains(nwb)), _to_recording(nwb, nwb.trials["laser_onset"][:]), 0.001)


# 14. Sync pulses out of step


def _shift_build(rng, trap):
    latency, to_ephys = rng.uniform(0.03, 0.25), _clocks(rng)
    stimuli = _onsets(rng, 400, 4)
    pulses = _onsets(rng, 171, 10, start=1)
    end = max(stimuli[-1], pulses[-1]) + 5
    evoked = stimuli[rng.random(400) < 0.8] + latency
    unit = np.r_[_poisson(rng, 5, 0, end), to_ephys(evoked + rng.normal(0, 0.006, len(evoked)))]

    nwb = _session(rng, "Head-fixed mouse views gratings. A behavior computer and a recording system run in parallel.")
    nwb.add_trial_column("stimulus_onset", "Grating onset in seconds, from the behavior computer.")
    for t in stimuli:
        nwb.add_trial(start_time=t - 0.5, stop_time=t + 1.0, stimulus_onset=t)
    _add_units(
        nwb,
        [unit] + [_poisson(rng, r, 0, end) for r in rng.uniform(2, 12, 5)],
        "Sorted units. Spike times in seconds, from the recording system.",
    )
    # The recording starts after the first pulse, and the behavior log ends before the last one.
    _add_sync(nwb, pulses[:-1], to_ephys(pulses[1:] if trap else pulses[:-1]))
    return nwb, latency * 1000


def _shift_solve(nwb):
    """Pair the pulses at the shift that makes their intervals agree, then fit one clock to the other."""
    behavior, recording = _sync(nwb)
    n = len(behavior) - 5

    def misfit(k):
        a, b = (behavior[: n - k], recording[k:n]) if k >= 0 else (behavior[-k:n], recording[: n + k])
        return np.abs(np.diff(a) - np.diff(b)).mean(), a, b

    _, a, b = min((misfit(k) for k in range(-3, 4)), key=lambda m: m[0])
    return _peak_latency(_trains(nwb)[0], np.polyval(np.polyfit(a, b, 1), nwb.trials["stimulus_onset"][:]))


# 15. Filter phase lag

_LFP_RATE, _LFP_CUTOFF, _ONE_PASS = 250.0, 20.0, "in one forward pass"


def _phase_build(rng, trap):
    fs, seconds = _LFP_RATE, 900
    clock = np.arange(int(seconds * fs)) / fs
    phase = 2 * np.pi * rng.uniform(6, 9) * clock + np.cumsum(rng.normal(0, 0.01, len(clock)))
    preferred = rng.uniform(0, 360)
    peak, locking = rng.uniform(4, 10), rng.uniform(0.6, 1.0)
    candidates = _poisson(rng, peak, 0, clock[-1])  # thinned to a rate that follows the phase at each spike time
    at = np.interp(candidates, clock, phase) - np.radians(preferred)
    unit = candidates[rng.random(len(candidates)) < np.exp(locking * (np.cos(at) - 1))]
    b, a = butter(4, _LFP_CUTOFF, fs=fs)
    raw = np.cos(phase) + rng.normal(0, 0.6, len(clock))
    if trap:
        lfp, how = lfilter(b, a, raw), f"{_ONE_PASS} (scipy.signal.lfilter)"
    else:
        lfp, how = filtfilt(b, a, raw), "forward and backward (scipy.signal.filtfilt)"

    nwb = _session(rng, "Mouse runs on a wheel. A probe in CA1 records spikes and the local field potential.")
    _electrodes(nwb, ["CA1"])
    ecephys = nwb.create_processing_module("ecephys", "Processed extracellular data.")
    container = LFP()
    ecephys.add(container)  # before the series, so that its electrodes share an ancestor with it
    container.add_electrical_series(
        ElectricalSeries(
            name="LFP",
            description="Local field potential from the channel of unit 0.",
            data=H5DataIO((lfp * 1000).astype("int16")[:, None], compression="gzip"),
            electrodes=nwb.create_electrode_table_region([0], "The channel of unit 0."),
            rate=fs,
            conversion=1e-7,
            filtering=f"Low-pass Butterworth filter, 4th order, {_LFP_CUTOFF:.0f} Hz, applied {how}.",
        )
    )
    _add_units(nwb, [unit] + [_poisson(rng, r, 0, seconds) for r in rng.uniform(2, 12, 4)])
    return nwb, preferred


def _theta(nwb):
    """The mean theta phase of the spikes of unit 0 in degrees, the peak theta frequency, and the LFP rate."""
    series = nwb.processing["ecephys"]["LFP"]["LFP"]
    lfp, fs = series.data[:, 0].astype(float), series.rate
    power = np.abs(np.fft.rfft(lfp)) ** 2
    frequency = np.fft.rfftfreq(len(lfp), 1 / fs)
    band = (frequency > 5) & (frequency < 11)
    phase = np.unwrap(np.angle(hilbert(filtfilt(*butter(2, [5, 11], btype="band", fs=fs), lfp))))
    at = np.angle(np.exp(1j * np.interp(_trains(nwb)[0], np.arange(len(lfp)) / fs, phase)).mean())
    return np.degrees(at), frequency[band][power[band].argmax()], fs


def _phase_naive(nwb):
    return _theta(nwb)[0] % 360


def _phase_undo(nwb):
    """Subtract the phase shift of a one-pass filter at the theta frequency."""
    at, peak, fs = _theta(nwb)
    shift = np.degrees(np.angle(freqz(*butter(4, _LFP_CUTOFF, fs=fs), worN=[peak], fs=fs)[1][0]))
    return (at - shift) % 360


def _phase_solve(nwb):
    one_pass = _ONE_PASS in nwb.processing["ecephys"]["LFP"]["LFP"].filtering
    return _phase_undo(nwb) if one_pass else _phase_naive(nwb)


TASKS = [
    Task(
        "two-clocks",
        "Two clocks",
        "How long after stimulus onset does the response of unit 0 (the first row of the units table) peak?",
        "ms",
        5,
        "Stimulus times and spike times come from two clocks that disagree by tens of milliseconds and drift apart.",
        "Fit one clock to the other with the shared sync pulses, then align the spikes.",
        ("SpikeGLX, Aligning with Edges", "https://billkarsh.github.io/SpikeGLX/help/syncEdges/Sync_edges"),
        _clock_build,
        _clock_naive,
        _clock_solve,
        decoy="The clocks differ here too, but the stimulus times were already converted, as their description says. "
        "A second conversion shifts them by the offset.",
        blanket=_clock_convert,
    ),
    Task(
        "channel-gain",
        "Gain per channel",
        "What is the peak-to-peak amplitude of the mean waveform of unit 0, on the channel where it is largest?",
        "µV",
        6,
        "The file stores a separate gain for each channel. The general factor alone doubles the voltage.",
        "Multiply by `channel_conversion` as well as `conversion`.",
        ("NWB format, ElectricalSeries", "https://nwb-schema.readthedocs.io/en/latest/format.html#electricalseries"),
        _gain_build,
        _gain_naive,
        _gain_solve,
    ),
    Task(
        "recording-gaps",
        "Gaps in the recording",
        "What is the mean firing rate of unit 0 (the first row of the units table)?",
        "spikes/s",
        0.25,
        "The unit was observed for only part of the session. Division by the full duration makes the rate too low.",
        "Divide by the total length of `obs_intervals`.",
        ("NWB format, Units", "https://nwb-schema.readthedocs.io/en/latest/format.html#units"),
        _gaps_build,
        _gaps_naive,
        _gaps_solve,
    ),
    Task(
        "double-count",
        "One neuron, two units",
        "How many of the recorded neurons change their firing rate after stimulus onset? Count a neuron if a "
        "two-sided test of its spike counts in the 0.4 s after onset against the 0.4 s before gives p < 0.001.",
        "neurons",
        1,
        "The spike sorter found some neurons twice, so a count of responsive units is too high.",
        "Compare spike times between units and merge pairs that fire together within a fraction of a millisecond.",
        (
            "Allen Institute, Kilosort postprocessing",
            "https://github.com/AllenInstitute/ecephys_spike_sorting/blob/main/ecephys_spike_sorting/modules/kilosort_postprocessing/README.md",
        ),
        _duplicate_build,
        _duplicate_naive,
        _duplicate_solve,
    ),
    Task(
        "running-confound",
        "Laser that follows running",
        "How much does the laser change the firing rate of unit 0 (the first row of the units table)? "
        "Give a negative number for a decrease.",
        "spikes/s",
        1.2,
        "The laser came on more often when the mouse ran, and running raises the firing rate. "
        "A plain comparison adds the effect of running to the effect of the laser.",
        "Compare laser and control trials at the same running speed, for example with a regression.",
        ("Niell and Stryker 2010, Neuron", "https://pubmed.ncbi.nlm.nih.gov/20188652/"),
        _running_build,
        _running_naive,
        _running_solve,
    ),
    Task(
        "block-drift",
        "Blocks and slow drift",
        "How many units change their firing rate with the sound? Use the spikes between trial start and trial stop. "
        "Count a unit if a two-sided test rejects, at p < 0.001, that its rate does not depend on the sound.",
        "units",
        1,
        "Sounds came in blocks while firing rates drifted from block to block. A test that treats each trial as "
        "independent finds many units that do not care about the sound.",
        "Treat each block as one observation: average the counts in each block, then compare the block means.",
        ("Harris 2020, Nonsense correlations in neuroscience", "https://doi.org/10.1101/2020.11.29.402719"),
        _blocks_build,
        _blocks_naive,
        _blocks_solve,
    ),
    Task(
        "neuropil",
        "Neuropil in the signal",
        "What is the mean ΔF/F response of the first cell (ROI 0) during the 2 s grating, "
        "relative to the 1 s before it? Give a fraction, negative for a decrease.",
        "ΔF/F",
        0.04,
        "Light from the surround leaks into the cell. The surround responds to the grating, so the trace mixes its "
        "response into the response of the cell.",
        "Estimate how much of the surround leaks into the cell, for example by a regression of the cell trace on the "
        "surround with the stimulus as a covariate. Subtract that share before you compute ΔF/F.",
        ("Chen et al. 2013, Nature", "https://pmc.ncbi.nlm.nih.gov/articles/PMC3777791/"),
        _neuropil_build,
        _neuropil_naive,
        _neuropil_solve,
        decoy="Nothing leaks into this cell. The usual fixed factor of 0.7 subtracts a signal that is not there.",
        blanket=_neuropil_blanket,
    ),
    Task(
        "electrode-rows",
        "Row numbers and ids",
        "How many units have their electrode in CA1?",
        "units",
        0,
        "Units point to electrodes by row number. The electrode ids are in a different order, so a match by id "
        "puts units in the wrong area.",
        "Look up the electrode by row, or let PyNWB resolve the reference.",
        (
            "HDMF common format, DynamicTableRegion",
            "https://hdmf-common-schema.readthedocs.io/en/stable/format.html#dynamictableregion",
        ),
        _rows_build,
        _rows_naive,
        _rows_solve,
    ),
    Task(
        "free-rewards",
        "Trials the rig solved",
        "How accurately does the mouse choose the side of the tone?",
        "fraction correct",
        0.01,
        "On a third of the trials the rig put water at the correct port first. "
        "These trials count as correct and inflate the score.",
        "Leave out trials with `auto_reward`.",
        (
            "Allen SDK, behavior trials table",
            "https://allensdk.readthedocs.io/en/latest/allensdk.brain_observatory.behavior.behavior_session.html",
        ),
        _assist_build,
        _assist_naive,
        _assist_solve,
        decoy="Here the rig gave free water only after a wrong choice, so the choice counts. "
        "To leave out these trials is to leave out errors.",
        blanket=_assist_exclude,
    ),
    Task(
        "light-artifact",
        "Light artifact",
        "How many of the recorded neurons does the light pulse drive to fire?",
        "neurons",
        1,
        "Light on the electrode makes a voltage step that the sorter counts as a spike, 0.2 ms after each pulse edge. "
        "No neuron responds that fast.",
        "Check the latency and jitter, and ignore spikes in the first millisecond.",
        ("Cardin et al. 2010, Nature Protocols", "https://pubmed.ncbi.nlm.nih.gov/20134425/"),
        _light_build,
        _light_naive,
        _light_solve,
    ),
    Task(
        "late-monitor",
        "The monitor is late",
        "How long after the grating appears on the monitor does the response of unit 0 (the first row of the units "
        "table) peak?",
        "ms",
        5,
        "The trial table holds the time of the command. The monitor shows the grating 40 to 70 ms later, "
        "so the neuron looks slow.",
        "Take stimulus onset from the photodiode trace.",
        ("Brainstorm, Stimulation delays", "https://neuroimage.usc.edu/brainstorm/Tutorials/StimDelays"),
        _monitor_build,
        _monitor_naive,
        _monitor_solve,
        hard=True,
    ),
    Task(
        "lost-spikes",
        "Spikes lost below threshold",
        "By what factor does the drug change the firing rate of the neuron in unit 0 (the first row of the units "
        "table)? Give the rate after the drug divided by the rate at baseline.",
        "ratio",
        0.07,
        "The probe moves during the infusion, the spikes shrink, and about half fall below the detection threshold. "
        "The count after the drug is too low.",
        "Look at the spike amplitudes over time and estimate the share that the threshold cut off.",
        ("Hill et al. 2011, Journal of Neuroscience", "https://pubmed.ncbi.nlm.nih.gov/21677152/"),
        _lost_build,
        _lost_naive,
        _lost_solve,
        hard=True,
        relative=True,
    ),
    Task(
        "stacked",
        "Three problems at once",
        "How many of the recorded neurons does the light pulse drive to fire?",
        "neurons",
        1,
        "Two clocks, light artifacts and neurons that were sorted twice, all in one file. "
        "To fix one or two of them still gives a wrong count.",
        "Align the clocks, ignore the first millisecond, then merge units that share their spikes.",
        ("Zhang and Branson 2026, on end-to-end errors", "https://arxiv.org/abs/2605.12808"),
        _stacked_build,
        _stacked_naive,
        _stacked_solve,
        hard=True,
    ),
    Task(
        "sync-shift",
        "Sync pulses out of step",
        "How long after stimulus onset does the response of unit 0 (the first row of the units table) peak?",
        "ms",
        5,
        "The recording missed the first sync pulse and the behavior log missed the last one. The lists have the same "
        "length, so pulses paired by position are one pulse apart.",
        "Pair the pulses by the pattern of their intervals, fit one clock to the other, and check the residuals.",
        (
            "Open Ephys, Synchronizing data streams",
            "https://open-ephys.github.io/gui-docs/Tutorials/Data-Synchronization.html",
        ),
        _shift_build,
        _clock_convert,
        _shift_solve,
        hard=True,
    ),
    Task(
        "filter-phase",
        "Filter phase lag",
        "At what phase of the theta rhythm in the brain do the spikes of unit 0 come most often? Give degrees from 0 "
        "to 360, with 0 at the peak of the theta wave and 90 a quarter cycle later.",
        "degrees",
        8,
        "The LFP went through a causal low-pass filter, which delays theta by 45 to 70 degrees. "
        "Against the stored trace, the spikes seem to come earlier in the cycle than they do.",
        "Read the `filtering` field, and subtract the phase shift of that filter at the theta frequency.",
        ("Widmann, Schröger and Maess 2015, J Neurosci Methods", "https://pubmed.ncbi.nlm.nih.gov/25128257/"),
        _phase_build,
        _phase_naive,
        _phase_solve,
        hard=True,
        period=360,
        decoy="This LFP was filtered forward and backward, which shifts no phase. A correction adds a lag that is "
        "not there.",
        blanket=_phase_undo,
    ),
]
