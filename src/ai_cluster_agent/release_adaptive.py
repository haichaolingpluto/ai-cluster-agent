"""Step 30: cost-aware candidate limits for the two packed step-29 policies."""
from .release_budget import BUDGETS
from .release_cost_fast import Fast

MODES = ("plain", "rscs")
# Native projection target (microseconds), minimum, maximum. Not a deadline.
RULES = {"adaptive": (100, 3, 5), "tight": (60, 3, 5), "loose": (160, 3, 5),
         "wide": (100, 3, 13)}
VARIANTS = tuple(f"{mode}_{v}" for mode in MODES for v in (*BUDGETS, *RULES))
PRIMARY = "rscs_adaptive"
REFERENCES = ("rscs_5", "plain_13")
TOLERANCE_PCT = 1.
CALIBRATION_SHA = "34f504de244a7eee4924537d7523c17d2f645e65ee9ad30e9bc8c25e6ff984e0"


def estimate(states, chunk, tenth_ns, rule):
    """Inspect only arrived work at a link-idle boundary. No timers or pending jobs."""
    n = blocks = compute = 0
    for state in states.values():
        phase = state["phase"]
        if phase == "done":
            continue
        n += 1
        blocks += (state["remaining"] + chunk - 1) // chunk
        compute += phase in ("queued", "compute")
    # Each projected receive, compute completion or release may scan n states.
    predicted_ns = (tenth_ns * n * (blocks + n + compute) + 9) // 10
    target, floor, ceiling = rule
    cap = min(ceiling, max(floor, target * 1000 // predicted_ns))
    return n, blocks, compute, predicted_ns, cap


class Adaptive(Fast):
    """Same scoring and pruning as Fast. Only change the prefix before generation."""
    def __init__(self, jobs, capacity, variant, projection, tenth_ns):
        mode, _, label = variant.partition("_")
        if mode not in MODES or label not in RULES or type(tenth_ns) is not int or tenth_ns < 1:
            raise ValueError("invalid adaptive policy or calibration")
        super().__init__(jobs, capacity, f"{mode}_5", projection, "packed")
        self.policy = variant
        self.rule = RULES[label]
        self.tenth_ns = tenth_ns
        self.budgets = []

    def orders(self):
        self.observation = estimate(self.states, self.chunk_bytes, self.tenth_ns, self.rule)
        cap = self.observation[-1]
        if cap != self.cap:
            # Step 29's plain-policy cache key assumes a fixed cap.
            self.last_key = None
            self.cap = cap
        return super().orders()

    def choose(self):
        self.observation = None
        sender = super().choose()
        # No budget or cost scan for forced decisions.
        self.budgets.append(self.observation)
        return sender

    def run(self):
        result = super().run()
        result["budgets"] = self.budgets
        return result


def controller(jobs, capacity, variant, projection, coefficient):
    if variant not in VARIANTS:
        raise ValueError("unknown experiment variant")
    if variant.split("_")[1].isdigit():
        return Fast(jobs, capacity, variant, projection, "packed")
    return Adaptive(jobs, capacity, variant, projection, coefficient)
