"""Convert one simai difficulty to the CLD model's 45-channel packet sequence.

This implementation preserves the original TNSC feature convention. Note onsets
are grouped at microsecond precision, while SLIDE and HOLD interval endpoints
retain their original precision. Chart titles and level labels are not inputs.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import numpy as np

from ._clock import ClockV3, branch_trace_timing, branch_wait_seconds, duration_seconds

PARSER_URL = (
    "https://raw.githubusercontent.com/Asowerp/maimai-difficulty-predictor/"
    "e36444f0451b6dfb15e4995e371a7b8c1a96bac9/src/charter/simai.py"
)
PARSER_SHA256 = "6d82c8e833e50d32d292b8d83529f5714148db7591485a4a2dfba64607c8edc1"


@lru_cache(maxsize=1)
def _load_parser(source: bytes) -> ModuleType:
    """Check and execute the same bytes, without using any local bytecode cache."""
    if hashlib.sha256(source).hexdigest() != PARSER_SHA256:
        raise ValueError(f"Unrecognized simai parser. Fetch the pinned file from {PARSER_URL}")
    name = "_cld_simai_" + PARSER_SHA256
    module = ModuleType(name)
    module.__file__ = "simai.py"
    sys.modules[name] = module  # dataclasses resolves annotations through sys.modules
    try:
        exec(compile(source, module.__file__, "exec", dont_inherit=True), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def parse_file(path, slot, parser_path, bpm=None) -> tuple[np.ndarray, list[str]]:
    """Read a UTF-8 maidata.txt slot and return an (N, 45) float32 matrix and names.

    Pass the pinned Asowerp simai.py as parser_path. The default starting BPM
    comes from &wholebpm. Explicit tempo changes in the chart remain effective.
    """
    parser = _load_parser(Path(parser_path).read_bytes())
    doc = parser.parse_maidata(Path(path).read_text(encoding="utf-8-sig"), parse_charts=False)
    bodies = {c.slot: c.body for c in doc.charts if c.body.strip()}
    if slot not in bodies:
        raise ValueError(f"Missing or empty inote_{slot}. Available slots: {sorted(bodies)}")
    if bpm is None:
        bpm = doc.metadata.get("wholebpm", "").strip() or None
    if bpm is not None:
        bpm = float(bpm)
        if not math.isfinite(bpm) or bpm <= 0:
            raise ValueError("Initial BPM must be finite and positive")
    parsed = parser.parse_chart(bodies[slot], initial_bpm=bpm)
    if parsed.warnings:
        raise ValueError(f"Parser warnings for inote_{slot}: {parsed.warnings[0]}")
    return _encode_chart(parsed), list(CHANNELS)


SHAPES = ("-", "^", "<", ">", "v", "p", "q", "pp", "qq", "s", "z", "V", "w")
MODIFIERS = ("break", "ex", "firework", "star", "spinning_star", "force_normal", "no_head", "no_fade")
NOTE_TYPES = ('tap', 'hold', 'slide', 'touch', 'touch_hold')
LOOP_SHAPES = ('p', 'q', 'pp', 'qq')
ARC_SHAPES = ('^', '<', '>', 'v', 'V')
COMPLEX_SHAPES = ('s', 'z', 'w')
DENOMINATORS = (96, 48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1)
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
_INDEX = {name: index for index, name in enumerate(CHANNELS)}
LANE_ANGLE = {lane: (lane - 1) * (2 * math.pi / 8) for lane in range(1, 9)}


def _key(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _flags(value):
    value = value or {}
    unknown = [name for name, enabled in value.items()
               if enabled and name not in MODIFIERS + ("head_break", "trace_break")]
    if unknown:
        raise ValueError("Unencoded parser modifier: " + str(unknown))
    return tuple(bool(value.get(flag, False)) for flag in MODIFIERS)


def _lane(value, *, required=False):
    if value is None and not required:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 8:
        raise ValueError("Outer lane/index must be an integer from 1 to 8")
    return value


def _event_descriptor(event, clock):
    if event.type not in NOTE_TYPES:
        raise ValueError("Sequence encoding refuses unknown/unsupported event types")
    bpm = clock.head_bpm(event.time_tick)
    head = clock.event_time_seconds(event)
    slide = event.slide or {}
    flags = _flags(event.modifiers)
    touch_group, touch_index = event.touch_group, event.touch_index
    if touch_group is not None and touch_group not in "ABCDE":
        raise ValueError("Unsupported Touch group")
    if event.type in ("touch", "touch_hold") and touch_group is None:
        raise ValueError("Touch event needs a position group")
    descriptor = {
        "type": event.type, "time": head, "beat": float(Fraction(str(event.time_tick)) / 96),
        "bpm": bpm, "pseudo": float(event.pseudo_offset_ms or 0) / 1000,
        "lane": _lane(event.lane, required=event.type not in ("touch", "touch_hold")),
        "touch_group": touch_group, "touch_index": _lane(touch_index), "flags": flags,
        "head_break": bool(slide.get("head_break", False)),
        "trace_break": bool(slide.get("trace_break", False)),
        "duration": None if event.type == "slide" else duration_seconds(
            event.duration_seconds, event.duration_tick, bpm, field="event duration"),
        "branches": [],
    }
    if event.type == "slide":
        if not slide.get("branches"):
            raise ValueError("Slide event needs parsed branches")
        for branch in slide["branches"]:
            timing = branch_trace_timing(branch, bpm)
            encoded_segments = []
            for index, segment in enumerate(branch["segments"]):
                shape = segment.get("shape")
                if shape not in SHAPES:
                    raise ValueError("Unencoded Slide shape")
                via = segment.get("via") or []
                if len(via) > 1:
                    raise ValueError("Current parser schema supports at most one via lane")
                encoded_segments.append({
                    "shape": shape, "start": _lane(segment.get("start"), required=True),
                    "end": _lane(segment.get("end"), required=True),
                    "via": _lane(via[0]) if via else None, "flags": _flags(segment.get("modifiers")),
                    "trace_break": bool(segment.get("trace_break", False)),
                    "duration": timing["declared_segment_seconds"][index],
                    "start_offset": timing["segment_start_offsets"][index],
                    "end_offset": timing["segment_end_offsets"][index],
                    "duration_scope_branch": timing["mode"] == "whole_chain_final" and index == len(branch["segments"]) - 1,
                })
            descriptor["branches"].append({
                "start": _lane(branch.get("start"), required=True),
                "end": _lane(branch.get("end"), required=True), "flags": _flags(branch.get("modifiers")),
                "trace_break": bool(branch.get("trace_break", False)), "wait": branch_wait_seconds(branch, bpm),
                "trace": timing["trace_seconds"], "mode": timing["mode"], "segments": encoded_segments,
            })
        descriptor["branches"].sort(key=_key)
    descriptor["visible"] = event.type != "slide" or not flags[MODIFIERS.index("no_head")]
    return descriptor


def require(condition, message):
    if not condition:
        raise ValueError(message)


def lane_xy(lane):
    angle = LANE_ANGLE[int(lane)]
    return math.sin(angle), math.cos(angle)


def ring_distance(first, second):
    delta = abs(LANE_ANGLE[int(first)] - LANE_ANGLE[int(second)]) % (2 * math.pi)
    return min(delta, 2 * math.pi - delta)


def subdivision(beat):
    """Coarsest denominator that expresses this beat position exactly.

    Returning the simplest grid (1 for on-beat, 2 for eighths at phase .5, 3 for
    triplets) keeps the channel a reading of rhythmic placement rather than of the
    finest grid the tick clock could in principle express.
    """
    phase = beat % 1.
    for denominator in reversed(DENOMINATORS):
        if abs(phase * denominator - round(phase * denominator)) < 1e-6:
            return denominator
    return 1


def packet_records(parsed):
    """Group every visible attack by exact onset; keep unknown-timing counts honest."""
    clock = ClockV3(parsed)
    descriptors = [_event_descriptor(event, clock) for event in parsed.events]
    descriptors.sort(key=lambda item: (item['time'], _key(item)))
    packets, spans, unknown_segments = {}, [], 0
    for item in descriptors:
        if item['type'] not in NOTE_TYPES:
            continue
        onset = round(float(item['time']), 6)
        packet = packets.setdefault(onset, {'time': float(item['time']), 'beat': item['beat'],
                                            'bpm': item['bpm'], 'pseudo': item['pseudo'],
                                            'events': []})
        packet['events'].append(item)
        if item['visible']:
            spans.append((float(item['time']), float(item['time']) + float(item['duration'] or 0.),
                          item['type'] in ('hold', 'touch_hold')))
        for branch in item['branches']:
            begin = float(item['time']) + float(branch['wait'])
            spans.append((begin, begin + float(branch['trace']), False))
            for segment in branch['segments']:
                if segment['start_offset'] is None or segment['duration'] is None:
                    unknown_segments += 1
    return packets, spans, unknown_segments


def _packet_values(onset, packet, spans, previous, unknown_segments, started):
    values = np.zeros(len(CHANNELS), dtype=np.float64)
    events = packet['events']
    visible = [item for item in events if item['visible']]
    lanes = [item['lane'] for item in visible if item['lane']]
    lanes_array = np.asarray(lanes, dtype=np.float64)

    values[_INDEX['gap_s_log1p']] = math.log1p(max(0., onset - previous['time'])) if previous else 0.
    values[_INDEX['bpm_log1p']] = math.log1p(float(packet['bpm'] or 0.))
    values[_INDEX['pseudo_offset_s']] = float(packet['pseudo'])
    values[_INDEX['seconds_from_start_log1p']] = math.log1p(max(0., onset - started))

    kinds = {name: sum(item['type'] == name for item in visible) for name in NOTE_TYPES}
    breaks = sum(bool(item['head_break']) for item in visible)
    ex = sum(bool(item['flags'][5]) for item in visible)
    values[_INDEX['packet_size_log1p']] = math.log1p(len(visible))
    values[_INDEX['tap_count_log1p']] = math.log1p(kinds['tap'])
    values[_INDEX['hold_count_log1p']] = math.log1p(kinds['hold'])
    values[_INDEX['slide_count_log1p']] = math.log1p(kinds['slide'])
    values[_INDEX['touch_count_log1p']] = math.log1p(kinds['touch'])
    values[_INDEX['break_count_log1p']] = math.log1p(breaks)
    values[_INDEX['ex_count_log1p']] = math.log1p(ex)

    holds = [end - begin for begin, end, is_hold in spans if is_hold and begin <= onset < end]
    slides = [end - begin for begin, end, is_hold in spans if not is_hold and begin <= onset < end]
    values[_INDEX['holds_active_log1p']] = math.log1p(len(holds))
    values[_INDEX['slides_active_log1p']] = math.log1p(len(slides))
    values[_INDEX['max_hold_seconds']] = max(holds, default=0.)
    values[_INDEX['max_trace_seconds']] = max(slides, default=0.)

    if len(lanes_array):
        histogram = np.array([np.sum(lanes_array == lane) for lane in range(1, 9)]) / len(lanes_array)
        values[_INDEX['distinct_lanes_log1p']] = math.log1p(len(np.unique(lanes_array)))
        probability = histogram[histogram > 0]
        values[_INDEX['lane_entropy']] = float(-(probability * np.log2(probability)).sum())
        if len(lanes_array) > 1:
            pair = [ring_distance(int(a), int(b))
                    for i, a in enumerate(lanes_array) for b in lanes_array[i + 1:]]
            values[_INDEX['mean_pairwise_lane_distance']] = float(np.mean(pair))
            values[_INDEX['max_lane_span']] = float(max(pair))
        coordinates = np.array([lane_xy(int(lane)) for lane in lanes_array])
        values[_INDEX['centroid_x']] = float(coordinates[:, 0].mean())
        values[_INDEX['centroid_y']] = float(coordinates[:, 1].mean())
        left = float(np.sum(np.sin([LANE_ANGLE[int(lane)] for lane in lanes_array]) < 0))
        values[_INDEX['left_right_imbalance']] = abs(left - (len(lanes_array) - left)) / len(lanes_array)
        values[_INDEX['repeat_lane_fraction']] = float(np.mean(
            [1. if previous and lane in previous['lanes'] else 0. for lane in lanes_array]))
        for lane in range(1, 9):
            values[_INDEX[f'lane_{lane}']] = histogram[lane - 1]
    else:
        values[_INDEX['left_right_imbalance']] = 0.

    shapes = [segment['shape'] for item in events for branch in item['branches']
              for segment in branch['segments']]
    if shapes:
        total = len(shapes)
        values[_INDEX['shape_straight_fraction']] = shapes.count('-') / total
        values[_INDEX['shape_arc_fraction']] = sum(shape in ARC_SHAPES for shape in shapes) / total
        values[_INDEX['shape_loop_fraction']] = sum(shape in LOOP_SHAPES for shape in shapes) / total
        values[_INDEX['shape_complex_fraction']] = sum(shape in COMPLEX_SHAPES for shape in shapes) / total

    values[_INDEX['unknown_segment_timing_log1p']] = math.log1p(unknown_segments)
    beat = float(packet['beat'])
    values[_INDEX['on_beat_fraction']] = float(abs(beat - round(beat)) < 1e-6)
    values[_INDEX['subdivision_log2']] = math.log2(subdivision(beat))
    values[_INDEX['beat_phase']] = beat % 1.

    groups = {item['touch_group'] for item in events if item['touch_group']}
    values[_INDEX['touch_group_diversity']] = float(len(groups))
    indices = [item['touch_index'] for item in events if item['touch_index']]
    values[_INDEX['touch_index_mean']] = float(np.mean(indices)) / 8. if indices else 0.

    centroid = np.array([values[_INDEX['centroid_x']], values[_INDEX['centroid_y']]])
    if previous is not None and len(lanes_array) and previous['centroid_size']:
        step = float(np.linalg.norm(centroid - previous['centroid']))
        values[_INDEX['centroid_step_units']] = step
        if previous['step'] > 0 and step > 0:
            values[_INDEX['direction_consistency']] = float(
                (previous['centroid'] - previous['centroid_before']) @ (centroid - previous['centroid']) > 0)
    return values


def _encode_chart(parsed):
    """Represent all onsets in the chart, including pseudo-simultaneous events."""
    packets, spans, unknown_segments = packet_records(parsed)
    require(packets, 'Chart has no timed attacks')
    order = sorted(packets)
    started = order[0]
    channels = np.zeros((len(order), len(CHANNELS)), dtype=np.float32)
    previous = None
    for row, onset in enumerate(order):
        values = _packet_values(onset, packets[onset], spans, previous, unknown_segments, started)
        channels[row] = values.astype(np.float32)
        lanes = {item['lane'] for item in packets[onset]['events'] if item['lane'] and item['visible']}
        coordinates = np.array([lane_xy(int(lane)) for lane in lanes]) if lanes else np.zeros((0, 2))
        centroid = coordinates.mean(axis=0) if len(coordinates) else np.zeros(2)
        previous = {'time': onset, 'lanes': lanes, 'centroid': centroid,
                    'centroid_before': previous['centroid'] if previous else centroid,
                    'centroid_size': len(coordinates),
                    'step': float(np.linalg.norm(centroid - previous['centroid'])) if previous else 0.}
    require(np.isfinite(channels).all(), 'Non-finite packet channel')
    return channels
