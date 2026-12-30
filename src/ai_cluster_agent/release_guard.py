"""Exploratory step 31 variant. Keep a small search when release gain is zero."""
from .release_benefit import Benefit, PRIMARY
from .release_budget import action

GUARD = "rscs_guard"


class Guard(Benefit):
    def __init__(self, jobs, capacity, projection, tenth_ns):
        super().__init__(jobs, capacity, PRIMARY, projection, tenth_ns)
        self.policy = GUARD

    def decide(self):
        decision = super().decide()
        if decision[2] != "no_gain":
            return decision
        base, since = decision[:2]
        # This path follows a fresh Fast.orders() lookup in packed mode.
        orders = self.last_orders[:3]
        if all(action(o, since, base) == base for o in orders[1:]):
            return decision
        self.observation = self.observation[:-1] + (len(orders),)
        costs = self.pack_and_score(since, orders)
        sender = action(orders[costs.index(min(costs))], since, base)
        self.last_send = (sender, tuple(since), self.owners.copy(), len(self.states), base)
        return sender, since, "guard", orders, costs
