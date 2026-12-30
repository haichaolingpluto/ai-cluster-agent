"""Explicit synthetic communication-cost model for experiments."""


def allreduce_time_ps(message_bytes, bandwidth_bytes_per_ps, latency_ps, contenders=1, alpha=0.0):
    if not isinstance(message_bytes, int) or message_bytes <= 0:
        raise ValueError("message bytes must be positive")
    if bandwidth_bytes_per_ps <= 0 or latency_ps < 0:
        raise ValueError("bandwidth and latency are invalid")
    if not isinstance(contenders, int) or contenders <= 0:
        raise ValueError("contenders must be positive")
    if alpha < 0:
        raise ValueError("alpha must be nonnegative")
    # Explicit model: shared bandwidth is reduced by the configured contender term.
    divisor = contenders + alpha * (contenders - 1)
    transfer = message_bytes / bandwidth_bytes_per_ps * divisor
    return int(transfer + latency_ps + 0.999999999)


def explain(message_bytes, bandwidth_bytes_per_ps, latency_ps, contenders=1, alpha=0.0):
    duration = allreduce_time_ps(message_bytes, bandwidth_bytes_per_ps, latency_ps, contenders, alpha)
    return {"message_bytes": message_bytes, "bandwidth_bytes_per_ps": bandwidth_bytes_per_ps,
            "latency_ps": latency_ps, "contenders": contenders, "alpha": alpha,
            "duration_ps": duration, "byte_semantics": "input_bytes_per_rank",
            "boundary": "explicit synthetic contention model; not measured network wire time"}
