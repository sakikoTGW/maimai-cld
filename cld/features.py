"""Chart-only statistics for the additive CLD model.

Each row contains all events at one onset, in packet_temporal_v1 format.
All window sizes are in seconds. No labels or per-song metadata are used.
"""
import numpy as np

CHANNELS = (
    'gap_s_log1p', 'bpm_log1p', 'pseudo_offset_s', 'seconds_from_start_log1p',
    'local_nps_before', 'local_nps_after',
    'packet_size_log1p', 'holds_active_log1p', 'slides_active_log1p',
    'max_hold_seconds', 'max_trace_seconds',
    'tap_count_log1p', 'hold_count_log1p', 'slide_count_log1p', 'touch_count_log1p',
    'break_count_log1p', 'ex_count_log1p',
    'distinct_lanes_log1p', 'lane_entropy', 'mean_pairwise_lane_distance',
    'max_lane_span', 'centroid_x', 'centroid_y', 'left_right_imbalance',
    'lane_1', 'lane_2', 'lane_3', 'lane_4', 'lane_5', 'lane_6', 'lane_7', 'lane_8',
    'shape_straight_fraction', 'shape_arc_fraction', 'shape_loop_fraction',
    'shape_complex_fraction',
    'centroid_step_units', 'repeat_lane_fraction', 'direction_consistency',
    'unknown_segment_timing_log1p',
    'on_beat_fraction', 'subdivision_log2', 'beat_phase',
    'touch_group_diversity', 'touch_index_mean',
)

CONFIG_TYPES = ('trill', 'staircase', 'jack', 'slide_tap', 'double_slide',
                'loop_slide', 'far_jump')
CLOCK = ('chord_double', 'chord_triple', 'triplet_grid', 'offgrid', 'burst')
FEATURES = (
    'log_per_minute', 'coverage', 'log_duration', 'log_intensity',
    'log_peak_intensity', 'log_mean_strain', 'log_top6_strain',
    'log_burst_rate', 'log_dense_context', 'log_fast_rate', 'log_slow_rate',
    'log_early_rate', 'log_late_rate', 'log_bpm_rate', 'log_overlap_distance',
)
CONTROLS = (
    'log_packets', 'log_seconds', 'log_nps', 'log_max_half', 'bpm', 'bpm_std',
    'gap10', 'gap50', 'gap90', 'log_peak_clock', 'simultaneous', 'onbeat',
) + CLOCK


def segment(packets, names=CHANNELS):
    """Detect overlapping instances with inclusive, zero-based packet boundaries.

    Keep float32 during the inverse log transform, as in the original segmenter.
    The later whole-chart summaries use float64 before this transformation.
    """
    col = {name: i for i, name in enumerate(names)}
    T = len(packets)
    gap = np.expm1(packets[:, col['gap_s_log1p']]).astype(np.float64)
    gap = np.maximum(gap, 0.)
    onset = np.concatenate([[0.], np.cumsum(gap[1:])]) if T else np.zeros(0)
    size = np.rint(np.expm1(packets[:, col['packet_size_log1p']])).astype(int)
    tap = np.rint(np.expm1(packets[:, col['tap_count_log1p']])).astype(int)
    touch = np.rint(np.expm1(packets[:, col['touch_count_log1p']])).astype(int)
    slide = np.rint(np.expm1(packets[:, col['slide_count_log1p']])).astype(int)
    slides_active = np.expm1(packets[:, col['slides_active_log1p']])
    lane_hist = np.stack([packets[:, col[f'lane_{lane}']] for lane in range(1, 9)], axis=1)
    dominant = np.argmax(lane_hist, axis=1) + 1
    single = (size == 1) & (lane_hist.max(axis=1) > .5)
    # centroid_step_units is already a raw distance (not log1p): do not expm1 it.
    step = packets[:, col['centroid_step_units']].astype(np.float64)
    loop = packets[:, col['shape_loop_fraction']] > 0
    subdiv = np.rint(np.exp2(packets[:, col['subdivision_log2']])).astype(int)
    phase = packets[:, col['beat_phase']]
    instances = []

    def emit(kind, start, end, intensity, **extra):
        duration = float(onset[end] - onset[start])
        instances.append({'type': kind, 'start_packet': int(start), 'end_packet': int(end),
                          'start_s': float(onset[start]), 'end_s': float(onset[end]),
                          'packets': int(end - start + 1), 'duration_s': duration,
                          'intensity': float(intensity), **extra})

    # trill: alternating two lanes, rapid, single-note packets
    i = 0
    while i < T - 1:
        if not single[i]:
            i += 1
            continue
        a = dominant[i]
        b = dominant[i + 1] if single[i + 1] else 0
        if b == 0 or b == a or gap[i + 1] > .25:
            i += 1
            continue
        j = i + 1
        while j + 1 < T and single[j + 1] and gap[j + 1] <= .25:
            expected = a if (j + 1 - i) % 2 == 0 else b
            if dominant[j + 1] != expected:
                break
            j += 1
        if j - i + 1 >= 4:
            count = j - i + 1
            rate = (count - 1) / max(1e-6, onset[j] - onset[i])
            emit('trill', i, j, rate, lanes=f'{min(a, b)}-{max(a, b)}', notes=count)
        i = j if j > i else i + 1

    # staircase: monotone step of 1..2 lanes per packet, rapid
    i = 0
    while i < T - 1:
        if not single[i] or not single[i + 1]:
            i += 1
            continue
        delta = (dominant[i + 1] - dominant[i])
        if delta > 4:
            delta -= 8
        if delta < -4:
            delta += 8
        if abs(delta) not in (1, 2) or gap[i + 1] > .30:
            i += 1
            continue
        j = i + 1
        while j + 1 < T and single[j + 1] and gap[j + 1] <= .30:
            d = dominant[j + 1] - dominant[j]
            if d > 4:
                d -= 8
            if d < -4:
                d += 8
            if d != delta:
                break
            j += 1
        if j - i + 1 >= 4:
            count = j - i + 1
            emit('staircase', i, j, (count - 1) / max(1e-6, onset[j] - onset[i]),
                 direction='up' if delta > 0 else 'down', notes=count)
        i = j if j > i else i + 1

    # jack: same lane repeated
    i = 0
    while i < T - 1:
        if not single[i]:
            i += 1
            continue
        j = i
        while j + 1 < T and single[j + 1] and dominant[j + 1] == dominant[i] and gap[j + 1] <= .25:
            j += 1
        if j - i + 1 >= 3:
            count = j - i + 1
            emit('jack', i, j, (count - 1) / max(1e-6, onset[j] - onset[i]), lane=int(dominant[i]), notes=count)
        i = j + 1

    # slide_tap requires new notes. double_slide counts active paths and
    # can be true at several consecutive onsets, with no new SLIDE.
    for i in range(T):
        if size[i] == 2:
            emit('chord_double', i, i, 2., notes=2)
        elif size[i] >= 3:
            emit('chord_triple', i, i, float(size[i]), notes=int(size[i]))
        if slide[i] >= 1 and (tap[i] >= 1 or touch[i] >= 1):
            emit('slide_tap', i, i, float(slide[i] + tap[i] + touch[i]))
        if slides_active[i] >= 2 - 1e-6:
            emit('double_slide', i, i, float(slides_active[i]))
        if loop[i]:
            emit('loop_slide', i, i, 1.)
        if step[i] >= 1.0:
            emit('far_jump', i, i, float(step[i]))
        if subdiv[i] in (3, 6, 12, 24):
            emit('triplet_grid', i, i, 1.)
        # off the binary quarter-beat grid (allow tiny numeric tolerance)
        scaled = phase[i] * 4
        if abs(scaled - round(scaled)) > .02:
            emit('offgrid', i, i, 1.)

    # burst: dense run of any packets with gap <= .15 s
    rapid = np.zeros(T, bool)
    rapid[1:] = gap[1:] <= .15
    i = 0
    while i < T:
        if not rapid[i]:
            i += 1
            continue
        j = i
        while j + 1 < T and rapid[j + 1]:
            j += 1
        count = j - i + 1
        if count >= 8:
            emit('burst', i, j, (count - 1) / max(1e-6, onset[j] - onset[i]), notes=int(size[i:j + 1].sum()))
        i = j + 1
    return instances, onset, size


def strain(signal, t):
    """Accumulate loads exponentially with a one-second decay constant."""
    if t[-1] > 600:
        # Avoid exponent underflow for very long custom charts.
        out = signal.astype(float, copy=True)
        decay = np.exp(-np.diff(t))
        for i, factor in enumerate(decay, 1):
            out[i] += out[i - 1] * factor
        return out
    weights = np.exp(t - t[-1])
    return np.cumsum(signal * weights) / weights


def _top_six(values):
    return np.partition(values, -6)[-6:].mean()


def _encode(p, items, gap, t, size, bpm):
    """Construct the 17 base time controls and seven rows of 15 summaries."""
    n = len(t)
    duration = t[-1]
    minutes = duration / 60
    cumulative = np.r_[0., size.cumsum()]
    half = (cumulative[t.searchsorted(t + 0.5, side='right')] - cumulative[:-1]) * 2
    prev = strain(size, t)
    modes = {k: [] for k in CONFIG_TYPES + CLOCK}
    for item in items:
        modes[item['type']].append(item)
    clock = [
        np.log(n), np.log(duration), np.log(size.sum() / duration),
        np.log1p(half.max()), bpm.mean(), bpm.std(),
        *np.quantile(gap[1:], [0.1, 0.5, 0.9]), np.log1p(_top_six(prev)),
        (size > 1).mean(), p['on_beat_fraction'].mean(),
    ]
    clock.extend(np.log1p(len(modes[k]) / minutes) for k in CLOCK)
    z = np.zeros((len(CONFIG_TYPES), len(FEATURES)))
    dist = p['mean_pairwise_lane_distance']
    for j, key in enumerate(CONFIG_TYPES):
        use = modes[key]
        if not use:
            continue
        start = np.array([v['start_packet'] for v in use])
        end = np.array([v['end_packet'] for v in use])
        intensity = np.log1p([max(0, v['intensity']) for v in use])
        # Difference array: overlapping instances contribute throughout their spans.
        spans = np.zeros(n + 1)
        np.add.at(spans, start, intensity)
        np.add.at(spans, end + 1, -intensity)
        pulse = np.maximum(spans.cumsum()[:-1], 0.)
        decayed = strain(pulse, t)
        rate = len(use) / minutes
        z[j] = [
            np.log1p(rate), (end - start + 1).sum() / n,
            np.log1p((t[end] - t[start]).sum() / minutes),
            intensity.mean(), intensity.max(),
            np.log1p(decayed.mean()), np.log1p(_top_six(decayed)),
            np.log1p((gap[start] < 0.15).sum() / minutes),
            np.log1p(prev[start].mean()),
            np.log1p((half[start] >= 10).sum() / minutes),
            np.log1p((half[start] < 6).sum() / minutes),
            np.log1p((t[start] < duration * 0.333).sum() / minutes),
            np.log1p((t[start] > duration * 0.667).sum() / minutes),
            np.log1p(rate * bpm[start].mean() / 180),
            np.log1p((pulse * dist).sum() / minutes),
        ]
    return clock, z


def _windows(p, gap, t, size, bpm):
    """Summarize 25 time channels by mean, spread and four quantiles."""
    prefix = np.r_[0., size.cumsum()]
    stats = [
        gap, np.r_[gap[1:], 0.], size, p['on_beat_fraction'],
        p['subdivision_log2'], p['beat_phase'], bpm,
    ]
    i = np.arange(len(t))
    for scale in (0.25, 0.5, 1., 2., 4., 8.):
        lo = t.searchsorted(t - scale)
        hi = t.searchsorted(t + scale, side='right')
        stats.extend([
            (prefix[i + 1] - prefix[lo]) / scale,
            (prefix[hi] - prefix[i]) / scale,
            (hi - lo) / (2. * scale),
        ])
    x = np.stack(stats, axis=1)
    quantiles = np.quantile(x, [0.1, 0.5, 0.9, 0.99], axis=0)
    return np.r_[x.mean(0), x.std(0), quantiles.ravel()]


def _block(p, gap, t, columns, note_block=False):
    """Compute 11 summaries per note channel or five per spatial channel."""
    n = len(t)
    out = []
    for col in columns:
        q = p[col]
        if col.endswith('_log1p'):
            q = np.rint(np.expm1(q))
        if col in ('centroid_x', 'centroid_y'):
            q = abs(q)
        active = q > 0
        out.extend([
            q.mean(), q.std(), active.mean(), np.log1p(q.sum() * 60 / t[-1]),
            np.sum(q * (gap <= 0.15)) / n,
        ])
        if note_block:
            out.extend([
                q[active].mean() if active.any() else 0.,
                np.sum(np.diff(t[active]) < 0.4) / n,
                np.mean(q[:-1] * (gap[1:] < 0.15)),
            ])
            prefix = np.r_[0., np.cumsum(q)]
            for duration in (0.5, 2., 6.):
                stop = t.searchsorted(t + duration, side='right')
                out.append(np.log1p(_top_six(prefix[stop] - prefix[:-1]) / duration))
    return np.asarray(out)


def extract(packets, names=CHANNELS):
    """Return T (167,), N (110,), S (80,) and C (7, 15) for one chart."""
    names = tuple(names)
    packets = np.asarray(packets, dtype=np.float32)
    if packets.ndim != 2 or packets.shape[1] != len(CHANNELS) or len(packets) < 6:
        raise ValueError('Expected at least six onset packets with 45 columns')
    if names != CHANNELS:
        if len(names) != len(CHANNELS) or set(names) != set(CHANNELS):
            raise ValueError('Packet channels differ from the CLD input schema')
        packets = np.ascontiguousarray(packets[:, [names.index(k) for k in CHANNELS]])
    if not np.isfinite(packets).all():
        raise ValueError('Packets must be finite')
    p = {name: packets[:, i].astype(float) for i, name in enumerate(CHANNELS)}
    gap = np.maximum(np.expm1(p['gap_s_log1p']), 0.)
    gap[0] = 0.
    t = gap.cumsum()
    size = np.rint(np.expm1(p['packet_size_log1p']))
    bpm = np.expm1(p['bpm_log1p'])
    if t[-1] <= 0 or size.sum() <= 0:
        raise ValueError('Expected notes spanning positive time')
    items, _, _ = segment(packets)
    clock, config = _encode(p, items, gap, t, size, bpm)
    time = np.concatenate((clock, _windows(p, gap, t, size, bpm)))
    notes = _block(p, gap, t, CHANNELS[7:17], note_block=True)
    space = _block(p, gap, t, CHANNELS[17:24] + CHANNELS[32:39] + CHANNELS[43:45])
    if not all(np.isfinite(x).all() for x in (time, notes, space, config)):
        raise ValueError('Feature extraction produced a non-finite value')
    return time, notes, space, config
