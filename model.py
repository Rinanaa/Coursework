import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import solve_ivp


@dataclass
class Params:
    N: float = 100_000
    I0: float = 10
    beta0: float = 0.35
    gamma: float = 0.125
    ef: float = 0.8
    T: float = 600
    p0: float = 0.0
    v0: float = 0.0
    tv: float = 0.0
    dtv: float = 0.0
    u0: float = 0.0
    tu: float = 0.0
    dtu: float = 0.0

    @property
    def R0(self):
        return self.beta0 / self.gamma

    def baseline(self):
        return replace(self, p0=0.0, v0=0.0, u0=0.0)

    def vacc_on(self, t):
        return (self.v0 > 0) & (self.dtv > 0) & (t >= self.tv) & (t < self.tv + self.dtv)

    def npi_on(self, t):
        return (self.u0 > 0) & (self.dtu > 0) & (t >= self.tu) & (t < self.tu + self.dtu)

    def v(self, t):
        return np.where(self.vacc_on(t), self.v0, 0.0)

    def beta(self, t):
        return np.where(self.npi_on(t), self.beta0 * (1 - self.u0), self.beta0)


def simulate(p, dt=0.1, rtol=1e-8, atol=1e-6):
    S0 = (1 - p.ef * p.p0) * (p.N - p.I0)
    y = np.array([S0, p.p0 * p.ef * (p.N - p.I0), p.I0, 0.0, p.p0 * (p.N - p.I0)])
    grid = np.round(np.arange(0.0, p.T + dt / 2, dt), 10)
    out = np.empty((5, grid.size))
    out[:, 0] = y

    cuts = {0.0, float(p.T)}
    if p.v0 > 0 and p.dtv > 0:
        cuts |= {p.tv, p.tv + p.dtv}
    if p.u0 > 0 and p.dtu > 0:
        cuts |= {p.tu, p.tu + p.dtu}
    cuts = sorted(t for t in cuts if 0 <= t <= p.T)
    for a, b in zip(cuts[:-1], cuts[1:]):
        mid = (a + b) / 2
        v, beta = float(p.v(mid)), float(p.beta(mid))

        def f(t, y):
            S, V, I, R, D = y
            inf, vac = beta * S * I / p.N, v * S
            return [-inf - p.ef * vac, p.ef * vac, inf - p.gamma * I, p.gamma * I, vac]

        mask = (grid > a) & (grid <= b)
        t_eval = np.union1d(grid[mask], [b])
        sol = solve_ivp(f, (a, b), y, rtol=rtol, atol=atol, t_eval=t_eval)
        out[:, mask] = sol.y[:, np.isin(t_eval, grid[mask])]
        y = sol.y[:, -1]
    return dict(zip("SVIRD", out), t=grid, p=p)


METRICS = {
    "peak": "Висота піку, % населення",
    "t_peak": "День піку",
    "attack": "Перехворіло, % населення",
    "duration": "Тривалість епідемії, діб",
    "doses": "Щеплень, % населення",
}


def metrics(sol):
    p, t, S, I = sol["p"], sol["t"], sol["S"], sol["I"]
    k = int(np.argmax(I))
    t_peak = float(t[k])
    if 0 < k < t.size - 1:
        y0, y1, y2 = I[k - 1:k + 2]
        if y0 - 2 * y1 + y2 < 0:
            t_peak += 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (t[1] - t[0])

    sick = np.nonzero(I >= 1.0)[0]
    if sick.size == 0:
        duration = 0.0
    elif sick[-1] == t.size - 1:
        duration = math.inf
    else:
        duration = float(t[sick[-1] + 1])

    inc = p.beta(t) * S * I / p.N
    j = int(np.argmax(inc))
    return {
        "peak": 100 * I[k] / p.N,
        "peak_abs": I[k],
        "t_peak": t_peak,
        "S_peak": S[k],
        "inc_max": inc[j],
        "t_inc_max": float(t[j]),
        "S_end": 100 * S[-1] / p.N,
        "attack": 100 * sol["R"][-1] / p.N,
        "duration": duration,
        "doses": 100 * sol["D"][-1] / p.N,
    }


def run(p):
    return metrics(simulate(p))


def final_size(N, S0, R0):
    x = N - 1.0
    for _ in range(100):
        e = S0 * math.exp(-R0 * x / N)
        step = (x - N + e) / (1 - R0 / N * e)
        x -= step
        if abs(step) < 1e-10:
            break
    return x


def analytic(p):
    R0, N, S0 = p.R0, p.N, p.N - p.I0
    Ss = N / R0
    return {
        "S*": Ss,
        "T2": math.log(2) / (p.beta0 - p.gamma),
        "Imax": N - Ss * (1 + math.log(S0 / Ss)),
        "Rinf": final_size(N, S0, R0),
        "pc": 1 - 1 / R0,
        "pmin": (1 - 1 / R0) / p.ef,
        "efmin": 1 - 1 / R0,
        "tau": math.log(R0 * S0 / N) / (p.ef * 0.02),
    }


PARAMS = {
    "v0": ("Інтенсивність вакцинації v₀, 1/доба", "vacc"),
    "tv": ("Початок вакцинації tᵥ, доба", "vacc"),
    "dtv": ("Тривалість вакцинації Δtᵥ, діб", "vacc"),
    "u0": ("Частка уникнутих контактів u₀", "npi"),
    "tu": ("Початок обмежень tᵤ, доба", "npi"),
    "dtu": ("Тривалість обмежень Δtᵤ, діб", "npi"),
    "p0": ("Доепідемічне охоплення p₀", "pre"),
    "ef": ("Ефективність вакцини ef", None),
    "beta0": ("Швидкість передачі β₀, 1/доба", None),
}


def threshold_value(p, kind, level):
    if kind == "base":
        return level / 100 * run(p.baseline())["peak"]
    if kind == "prevent":
        return 100 * p.I0 / p.N * (1 + 1e-9)
    return level


def find_minimum(p, name, lo, hi, limit, n=21, tol=1e-4):
    ok = lambda x: run(replace(p, **{name: float(x)}))["peak"] <= limit
    xs = np.linspace(lo, hi, n)
    i = next((i for i, x in enumerate(xs) if ok(x)), None)
    if i is None:
        return None
    if i == 0:
        return float(xs[0])
    a, b = float(xs[i - 1]), float(xs[i])
    while b - a > tol * max(1.0, abs(b)):
        m = (a + b) / 2
        a, b = (a, m) if ok(m) else (m, b)
    return b


def compare_strategies(p):
    base = p.baseline()
    rows = [("Без втручання", base)]
    if p.p0 > 0:
        rows.append(("Доепідемічна вакцинація", replace(base, p0=p.p0)))
    if p.v0 > 0 and p.dtv > 0:
        rows.append(("Реактивна вакцинація",
                     replace(base, v0=p.v0, tv=p.tv, dtv=p.dtv)))
    if p.u0 > 0 and p.dtu > 0:
        rows.append(("Нефармакологічні заходи",
                     replace(base, u0=p.u0, tu=p.tu, dtu=p.dtu)))
    if len(rows) > 2:
        rows.append(("Комбінована", p))
    return [(name, q, run(q) | {"npi_days": q.u0 * q.dtu}) for name, q in rows]


if __name__ == "__main__":
    p = Params()
    m = run(p)
    for k, v in analytic(p).items():
        print(f"{k} = {v:.4f}")
    print(f"чисельно: Imax = {m['peak_abs']:.2f}, "
          f"R(T) = {m['attack'] * p.N / 100:.2f}, S у піку = {m['S_peak']:.1f}")
