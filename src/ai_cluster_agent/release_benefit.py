"""Step 31: an observed release-time opportunity gates the step-30 search."""
from .release_adaptive import Adaptive, controller as previous
from .release_budget import action
from .release_cost_fast import Fast

CONTROLS = ("rscs_3", "rscs_4", "rscs_5", "rscs_adaptive",
            "plain_3", "plain_4", "plain_5", "plain_13", "plain_adaptive")
# (screen releases, allow one continuation, apply cost ceiling)
DESIGN = {
    "rscs_joint": (True, True, True),
    "rscs_value": (True, False, True),
    "rscs_carry": (False, True, True),
    "rscs_nocost": (True, True, False),
    "plain_carry": (False, True, True),
}
PRIMARY = "rscs_joint"
VARIANTS = CONTROLS + tuple(DESIGN)


def potential(base_wire, base_post, alt_wire, alt_post, partner, partner_is_base):
    """How much earlier could this group's last owner release in a two-job swap?

    The third-party partner (if any) has a frozen, isolated release estimate.
    Times are relative to now, in simulated microseconds.
    """
    alt = alt_wire + alt_post
    if partner_is_base:
        before = max(base_wire + base_post, base_wire + alt)
        after = max(alt, alt_wire + base_wire + base_post)
    else:
        before = max(base_wire + alt, partner)
        after = max(alt, partner)
    return max(0., before - after)


def prefix(available, gain, position, quantum):
    """Reserve room for the best opportunity, always keeping the original order."""
    if gain <= 0:
        return 0
    return min(available, max(position+1, int(available * min(1., gain/quantum))))


class Benefit(Adaptive):
    def __init__(self, jobs, capacity, variant, projection, tenth_ns):
        if variant not in DESIGN:
            raise ValueError("unknown benefit variant")
        super().__init__(jobs, capacity, variant.split("_")[0]+"_adaptive", projection, tenth_ns)
        self.policy = variant
        self.screen, self.continue_once, self.cost_aware = DESIGN[variant]
        self.quantum = self.latency + self.chunk_bytes/self.bandwidth
        self.last_send = None

    def wire(self, i):
        remaining = self.states[i]["remaining"]
        return (remaining/self.bandwidth +
                self.latency*((remaining+self.chunk_bytes-1)//self.chunk_bytes))

    def isolated(self, i):
        s, j = self.states[i], self.jobs[i]
        if s["phase"] == "post":
            return max(0., j.predicted_post_us - (self.now-s["phase_start"]))
        delay = (max(0., j.predicted_compute_us - (self.now-s["phase_start"]))
                 if s["phase"] == "compute" else 0.)
        return delay + self.wire(i) + j.predicted_post_us

    def screen_orders(self, orders, since, base):
        best, position = 0., 0
        base_wire = self.wire(base)
        base_post = self.jobs[base].predicted_post_us
        for k in range(1, len(orders)):
            order = orders[k]
            alt = action(order, since, base)
            if alt == base:
                continue
            partner = None
            if len(order) == 2:
                partner = order[1] if order[0] == alt else order[0]
            other = self.isolated(partner) if partner and partner != base else 0.
            gain = potential(base_wire, base_post, self.wire(alt),
                             self.jobs[alt].predicted_post_us, other, partner == base)
            if gain > best:
                best, position = gain, k
        return best, position

    def decide(self):
        prior, self.last_send = self.last_send, None
        since = {i:self.states[i]["ready"] for i in self.ready()}
        overdue = [i for i in since if self.now-since[i] >= self.max_wait]
        if overdue:
            return min(overdue, key=lambda i:(since[i], i)), since, "aged", (), ()
        if len(since) == 1:
            return next(iter(since)), since, "single", (), ()
        base = self.base(since)
        # Arrivals are append-only. Equal ownership and equal arrived count
        # imply that no admission/release or change of the waiting list occurred.
        if prior is not None:
            sender, active, owners, arrived, previous_base = prior
            if (previous_base == base and arrived == len(self.states) and
                    active == tuple(since) and owners == self.owners):
                return sender, since, "continue", (), ()

        if self.cost_aware:
            orders = self.orders()
        else:
            orders = Fast.orders(self)  # Fixed ceiling 5. No load scan.
            self.observation = (None, None, None, None, 5)
        if len(orders) == 1:
            return base, since, "empty", orders, ()
        if all(action(o, since, base) == base for o in orders[1:]):
            return base, since, "same", orders, ()
        if self.screen:
            gain, position = self.screen_orders(orders, since, base)
            cap = prefix(len(orders), gain, position, self.quantum)
            self.observation += (len(orders), gain, position, cap)
            if not cap:
                return base, since, "no_gain", (), ()
            orders = orders[:cap]
        costs = self.pack_and_score(since,orders)
        sender = action(orders[costs.index(min(costs))], since, base)
        if self.continue_once:
            self.last_send = (sender, tuple(since), self.owners.copy(), len(self.states), base)
        return sender, since, "scored", orders, costs


def controller(jobs, capacity, variant, projection, coefficient):
    if variant in CONTROLS:
        return previous(jobs, capacity, variant, projection, coefficient)
    return Benefit(jobs, capacity, variant, projection, coefficient)
