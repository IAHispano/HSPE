"""Bound the context of an Offline detector inside a standalone ONNX graph."""

from __future__ import annotations

import onnx
from onnx import TensorProto as T, helper as oh

from .predictor import HOP, OFFLINE_LEFT_FRAMES, OFFLINE_RIGHT_FRAMES, OFFLINE_WINDOW_FRAMES, WINDOW_FADE_FRAMES


def window_offline(model: onnx.ModelProto) -> onnx.ModelProto:
    """Wrap one copy of the Offline network in a loop and blend adjacent predictions.

    Each iteration produces one fixed-width row for the scan outputs. The final row
    may contain padding. Only real frames are gathered, including the last partial
    window. The network never sees the scan padding.
    """
    meta = {item.key: item.value for item in model.metadata_props}
    if (meta.get("causal") != "False" or meta.get("windowed_offline") == "True"
            or int(meta["hop_size"]) != HOP):
        raise ValueError("Expected a single-pass Offline graph at the native hop")
    g = model.graph
    width, fade = OFFLINE_WINDOW_FRAMES, WINDOW_FADE_FRAMES
    step = width - fade
    if not 0 < fade < step:
        raise ValueError("Adjacent windows must overlap at most once per frame")
    nodes, body, const = [], [], []

    def value(name, dtype, shape):
        return oh.make_tensor_value_info(name, dtype, shape)

    def constant(name, data, dtype=T.INT64):
        vector = isinstance(data, list)
        const.append(oh.make_tensor(name, dtype, [len(data)] if vector else [], data if vector else [data]))
        return name

    def op(dst, kind, output, *inputs, **kwargs):
        dst.append(oh.make_node(kind, inputs, [output], **kwargs))
        return output

    zero = constant("win_zero", 0)
    one = constant("win_one", 1)
    hop = constant("win_hop", HOP)
    stride = constant("win_stride", step)
    overlap = constant("win_overlap", fade)
    size = constant("win_width", width)
    axis = constant("win_axis", [1])
    axes = constant("win_axes", [0])
    yes = constant("win_yes", True, T.BOOL)
    shape = op(nodes, "Shape", "audio_shape", "audio")
    samples = op(nodes, "Gather", "sample_count", shape, one)
    length = op(nodes, "Div", "complete_frames", samples, hop)
    n = op(nodes, "Max", "frame_count", length, one)
    # ceil((n - fade) / step), with at least one iteration.
    rounded = op(nodes, "Add", "rounded_length", n, constant("win_round", step - fade - 1))
    count = op(nodes, "Max", "win_count", op(nodes, "Div", "windows", rounded, stride), one)

    start = op(body, "Mul", "win_start", "iteration", stride)
    left = op(body, "Sub", "win_start_pad", start, constant("left_context", OFFLINE_LEFT_FRAMES))
    left = op(body, "Max", "first_frame", left, zero)
    right = op(body, "Add", "win_stop_pad", start, constant("right_span", width + OFFLINE_RIGHT_FRAMES))
    first = op(body, "Mul", "first_sample", left, hop)
    stop = op(body, "Mul", "stop_sample", right, hop)
    begin = op(body, "Unsqueeze", "begin_slice", first, axes)
    end = op(body, "Unsqueeze", "end_slice", stop, axes)
    window = op(body, "Slice", "window_audio", "audio", begin, end, axis)
    # The phase front end requires at least two hops even for sub-hop requests.
    available = op(body, "Sub", "remaining_samples", samples, first)
    missing = op(body, "Sub", "shortfall", constant("minimum_samples", 2 * HOP), available)
    missing = op(body, "Max", "short_pad", missing, zero)
    pad = op(body, "Concat", "wave_pad", constant("pad_prefix", [0, 0, 0]),
             op(body, "Unsqueeze", "short_tail", missing, axes), axis=0)
    op(body, "Pad", "win_audio", window, pad)
    for node in g.node:
        for i, name in enumerate(node.input):
            if name == "audio":
                node.input[i] = "win_audio"
        body.append(node)

    offset = op(body, "Sub", "center_start", start, left)
    offset_v = op(body, "Unsqueeze", "center_offset", offset, axes)
    limit = op(body, "Add", "center_end", offset, size)
    limit_v = op(body, "Unsqueeze", "center_limit", limit, axes)
    remaining = op(body, "Sub", "remaining_frames", n, start)
    gap = op(body, "Sub", "row_gap", size, remaining)
    gap = op(body, "Max", "row_pad_size", zero, gap)
    row_pad = op(body, "Concat", "row_pad", "pad_prefix",
                 op(body, "Unsqueeze", "row_tail", gap, axes), axis=0)
    op(body, "Identity", "continue_loop", "condition")
    for key in ("pitch", "confidence"):
        # Trim the extra analysis frame added for very short audio.
        end_frame = op(body, "Sub", key + "_stop", limit_v, "row_tail")
        center = op(body, "Slice", key + "_center", key, offset_v, end_frame, axis)
        op(body, "Pad", key + "_row", center, row_pad)

    loop = oh.make_graph(
        body, "offline_window",
        [value("iteration", T.INT64, []), value("condition", T.BOOL, [])],
        [value("continue_loop", T.BOOL, []), value("pitch_row", T.FLOAT, [1, width]),
         value("confidence_row", T.FLOAT, [1, width])], list(g.initializer),
    )
    nodes.append(oh.make_node("Loop", [count, yes], ["pitch_rows", "confidence_rows"], body=loop))

    # An overlap has two predictions, exactly 'fade' positions apart in the flattened rows.
    t = op(nodes, "Range", "frame", zero, n, one)
    last = op(nodes, "Sub", "last_row", count, one)
    row = op(nodes, "Min", "row", op(nodes, "Div", "possible_row", t, stride), last)
    index = op(nodes, "Add", "index", t, op(nodes, "Mul", "extra", row, overlap))
    prev = op(nodes, "Max", "previous", zero, op(nodes, "Sub", "earlier", index, overlap))
    pos = op(nodes, "Sub", "position", t, op(nodes, "Mul", "row_start", row, stride))
    mix = op(nodes, "And", "mix", op(nodes, "Greater", "has_previous", row, zero),
             op(nodes, "Less", "near_start", pos, overlap))
    weights = constant("crossfade", [(i + .5) / fade for i in range(fade)] + [1.] * step, T.FLOAT)
    weight = op(nodes, "Gather", "weight", weights, pos)
    dominant = op(nodes, "GreaterOrEqual", "dominant", weight, constant("half", .5, T.FLOAT))
    flat = constant("flat", [1, -1])
    for key in ("pitch", "confidence"):
        rows = op(nodes, "Reshape", key + "_flat", key + "_rows", flat)
        a = op(nodes, "Gather", key + "_a", rows, prev, axis=1)
        b = op(nodes, "Gather", key + "_b", rows, index, axis=1)
        if key == "pitch":
            ratio = op(nodes, "Div", "ratio", b, a)
            delta = op(nodes, "Log", "log_ratio", ratio)
            close = op(nodes, "Less", "close", op(nodes, "Abs", "distance", delta),
                       constant("log_tolerance", .12, T.FLOAT))
            scaled = op(nodes, "Mul", "scaled_log", delta, weight)
            blend = op(nodes, "Mul", "geometric", a, op(nodes, "Exp", "factor", scaled))
            choice = op(nodes, "Where", "choice", dominant, b, a)
            mixed = op(nodes, "Where", "pitch_mix", close, blend, choice)
        else:
            diff = op(nodes, "Sub", "confidence_delta", b, a)
            mixed = op(nodes, "Add", "confidence_mix", a, op(nodes, "Mul", "scaled_delta", diff, weight))
        op(nodes, "Where", key, mix, mixed, b)

    wrapped = oh.make_graph(nodes, "hspe_offline", list(g.input), list(g.output), const)
    model.graph.CopyFrom(wrapped)
    oh.set_model_props(model, {**meta, "windowed_offline": "True"})
    onnx.checker.check_model(model)
    return model
