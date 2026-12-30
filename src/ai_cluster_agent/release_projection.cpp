// Step 28. Predict a static preference order on a link-idle observation.
// Inputs have no future arrivals, realized durations, or simulation end times.
// Fixed-size arrays cover the 48-job development windows. Python validates
// the model domain. The execution engine remains release_search.Engine.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

namespace {
constexpr int limit = 48;
enum Phase { queued, compute, ready, post, sending, done };

struct Observation {
    uint64_t mask, bytes;
    double compute_us, post_us, elapsed, since;
    int phase, rank;
};

struct State {
    uint64_t bytes;
    double time;  // stage end, ready since, or finish according to phase
    Phase phase;
};

double project(const Observation *obs, int n, double now, int first, int second,
               int chunk, double latency, double bandwidth, double age, int event_limit) {
    State state[limit];
    uint64_t used = 0;
    for (int i = 0; i < n; ++i) {
        const auto &x = obs[i];
        if (x.phase != queued) used |= x.mask;
        double when = x.since;
        if (x.phase == compute || x.phase == post) {
            const double length = x.phase == compute ? x.compute_us : x.post_us;
            when = now + std::max(0., length - x.elapsed);
        }
        state[i] = {x.bytes, when, Phase(x.phase)};
    }

    const double inf = std::numeric_limits<double>::infinity();
    double t = now, receive = inf;
    int left = n, sender = -1;
    for (int step = 0; step < event_limit; ++step) {
        if (receive <= t) {
            auto &s = state[sender];
            s.bytes -= std::min<uint64_t>(chunk, s.bytes);
            s.phase = s.bytes ? ready : post;
            s.time = s.bytes ? t : t + obs[sender].post_us;
            receive = inf;
        }
        bool admit = step == 0;
        for (int i = 0; i < n; ++i) {
            auto &s = state[i];
            if (s.time > t) continue;
            if (s.phase == compute) {
                s.phase = ready;
                s.time = t;
            } else if (s.phase == post) {
                used &= ~obs[i].mask;
                s.phase = done;
                s.time = t;
                --left;
                admit = true;
            }
        }
        if (!left) {
            double cost = 0;
            for (int i = 0; i < n; ++i) cost += state[i].time - now;
            return cost;
        }
        // Input iteration is exactly (arrival, ID) order. No new arrivals.
        if (admit) {
            for (int i = 0; i < n; ++i) {
                if (state[i].phase != queued || (used & obs[i].mask)) continue;
                used |= obs[i].mask;
                state[i].phase = compute;
                state[i].time = t + obs[i].compute_us;
            }
        }
        double next = inf;
        int aged = -1, shortest = -1;
        for (int i = 0; i < n; ++i) {
            const auto &s = state[i];
            if (s.phase == compute || s.phase == post) next = std::min(next, s.time);
            if (receive != inf || s.phase != ready) continue;
            if (t - s.time >= age &&
                (aged < 0 || std::make_pair(s.time, obs[i].rank) <
                             std::make_pair(state[aged].time, obs[aged].rank))) aged = i;
            if (shortest < 0 || std::make_pair(s.bytes, obs[i].rank) <
                                std::make_pair(state[shortest].bytes, obs[shortest].rank)) shortest = i;
        }
        if (shortest >= 0) {
            sender = shortest;
            if (second >= 0 && state[second].phase == ready) sender = second;
            if (first >= 0 && state[first].phase == ready) sender = first;
            if (aged >= 0) sender = aged;
            state[sender].phase = sending;
            receive = t + latency + std::min<uint64_t>(chunk, state[sender].bytes) / bandwidth;
        }
        next = std::min(next, receive);
        if (!std::isfinite(next) || next <= t) return -1;
        t = next;
    }
    return -1;
}
}  // namespace

extern "C" int predict(const Observation *obs, int n, double now, const int *orders,
                       int count, int chunk, double latency, double bandwidth,
                       double age, int event_limit, double *scores) {
    if (n <= 0 || n > limit) return -1;
    for (int i = 0; i < count; ++i) {
        const int a = orders[2*i], b = orders[2*i + 1];
        if (a >= n || b >= n) return -1;
        scores[i] = project(obs, n, now, a, b, chunk, latency, bandwidth, age, event_limit);
        if (scores[i] < 0 || !std::isfinite(scores[i])) return -1;
    }
    return 0;
}
