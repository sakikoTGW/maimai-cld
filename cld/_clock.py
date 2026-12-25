"""Piecewise BPM clock and SLIDE interval timing, preserving the training conventions."""
from __future__ import annotations

import bisect
import math
from fractions import Fraction
from typing import Any


def _number(value: Any, field: str, *, positive: bool = False) -> Fraction:
    try:
        result = value if isinstance(value, Fraction) else Fraction(str(value))
        finite = math.isfinite(float(result))
    except (ValueError, TypeError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not finite or result < 0 or (positive and result == 0):
        raise ValueError(f"{field} must be finite and {'positive' if positive else 'non-negative'}")
    return result


def _duration(seconds: Any, ticks: Any, head_bpm: Any, field: str) -> Fraction | None:
    bpm = _number(head_bpm, "head BPM", positive=True)
    if seconds is not None:
        return _number(seconds, field)
    if ticks is not None:
        return _number(ticks, field) / 96 * 60 / bpm
    return None


def duration_seconds(seconds: Any, ticks: Any, head_bpm: Any, *, field="duration") -> float | None:
    """Explicit seconds first, musical duration at head BPM otherwise."""
    result = _duration(seconds, ticks, head_bpm, field)
    return None if result is None else float(result)


def _wait(branch: dict, head_bpm: Any) -> Fraction:
    result = _duration(branch.get("wait_seconds"), branch.get("wait_tick"),
                       head_bpm, "branch wait")
    if result is None:
        raise ValueError("Slide branch needs an explicit parsed wait")
    return result


def branch_wait_seconds(branch: dict, head_bpm: Any) -> float:
    return float(_wait(branch, head_bpm))


def branch_trace_timing(branch: dict, head_bpm: Any) -> dict:
    """Return trace length, declared durations and known offsets from trace start.

    For final-only chains, the last declared duration has branch scope. Only the
    first segment's start and last segment's end are known. For a one-segment
    branch the two timing forms coincide and mode is 'all_segments'.
    """
    segments = branch.get("segments") or []
    if not segments:
        raise ValueError("Slide branch needs ordered parsed segments")
    values = [_duration(segment.get("duration_seconds"), segment.get("duration_tick"),
                        head_bpm, "slide segment duration") for segment in segments]
    if all(value is not None for value in values):
        mode = "all_segments"
        trace = sum(values, Fraction(0))
        starts, ends, cursor = [], [], Fraction(0)
        for value in values:
            starts.append(cursor)
            cursor += value
            ends.append(cursor)
    elif values[-1] is not None and all(value is None for value in values[:-1]):
        mode = "whole_chain_final"
        trace = values[-1]
        starts = [Fraction(0)] + [None] * (len(values) - 1)
        ends = [None] * (len(values) - 1) + [trace]
    else:
        raise ValueError("Slide chain must time every segment or only its final segment")
    return {
        "mode": mode,
        "trace_seconds": float(trace),
        "declared_segment_seconds": [None if value is None else float(value) for value in values],
        "segment_start_offsets": [None if value is None else float(value) for value in starts],
        "segment_end_offsets": [None if value is None else float(value) for value in ends],
    }


class ClockV3:
    """Exact rational onset clock; portable public methods return seconds as float."""

    def __init__(self, parsed: Any):
        if getattr(parsed, "ticks_per_whole", None) != 384:
            raise ValueError("Timing v3 requires the audited 384 ticks/whole IR")
        initial = parsed.initial_bpm if parsed.initial_bpm is not None else 120
        changes = {Fraction(0): _number(initial, "initial BPM", positive=True)}
        for change in parsed.timing_changes:
            if change.kind == "bpm":
                changes[_number(change.time_tick, "BPM tick")] = _number(change.value, "BPM", positive=True)
        # Last control at a tick wins; repeated unchanged BPM is not new content.
        effective = []
        for tick, bpm in sorted(changes.items()):
            if not effective or bpm != effective[-1][1]:
                effective.append((tick, bpm))
        self._ticks = [tick for tick, _ in effective]
        self._bpms = [bpm for _, bpm in effective]
        self._elapsed = [Fraction(0)]
        for index in range(1, len(effective)):
            self._elapsed.append(self._elapsed[-1] +
                                 (self._ticks[index] - self._ticks[index - 1]) / 96 * 60 / self._bpms[index - 1])

    def _tick_index(self, tick: Any):
        value = _number(tick, "event tick")
        return value, max(0, bisect.bisect_right(self._ticks, value) - 1)

    def head_bpm(self, tick: Any) -> float:
        _, index = self._tick_index(tick)
        return float(self._bpms[index])

    def seconds_at_tick(self, tick: Any) -> float:
        value, index = self._tick_index(tick)
        return float(self._elapsed[index] + (value - self._ticks[index]) / 96 * 60 / self._bpms[index])

    def event_time_seconds(self, event: Any) -> float:
        value, index = self._tick_index(event.time_tick)
        onset = self._elapsed[index] + (value - self._ticks[index]) / 96 * 60 / self._bpms[index]
        offset = _number(event.pseudo_offset_ms or 0, "pseudo offset") / 1000
        return float(onset + offset)
