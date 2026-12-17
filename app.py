import locale
import math
import os
import textwrap
import tkinter as tk
import tkinter.font as tkfont
from dataclasses import replace
from tkinter import ttk, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from model import (Params, simulate, metrics, run, find_minimum, threshold_value,
                   compare_strategies, PARAMS, METRICS)

matplotlib.rcParams["savefig.directory"] = os.path.expanduser("~")
try:
    locale.setlocale(locale.LC_NUMERIC, "uk_UA.UTF-8")
    matplotlib.rcParams["axes.formatter.use_locale"] = True
except locale.Error:
    pass

COLORS = {"S": "#1f77b4", "V": "#2ca02c", "I": "#d62728", "R": "#7f7f7f"}
NAMES = {"S": "S – сприйнятливі", "V": "V – вакциновані", "I": "I – інфіковані",
         "R": "R – одужалі"}
SYMBOL = {"v0": "v₀", "tv": "tᵥ", "dtv": "Δtᵥ", "u0": "u₀", "tu": "tᵤ", "dtu": "Δtᵤ",
          "p0": "p₀", "ef": "ef", "beta0": "β₀"}
CURVES = "Криві I(t) для значень з таблиці"
NONE = "— немає —"
RANGES = {"v0": ("0,01", "0,05", "0,01"), "tv": ("0", "60", "15"), "dtv": ("15", "120", "15"),
          "u0": ("0,2", "0,8", "0,15"), "tu": ("0", "60", "15"), "dtu": ("15", "120", "15"),
          "p0": ("0,1", "0,9", "0,2"), "ef": ("0,6", "1", "0,1"), "beta0": ("0,3", "0,45", "0,05")}
DEP_COLS = [("peak", "Пік, %"), ("t_peak", "День піку"), ("attack", "Перехворіло, %"),
            ("E_peak", "Зниження піку, %"), ("E_attack", "Відвернено, %"),
            ("doses", "Щеплень, %"), ("duration", "Тривалість, діб")]
DISEASE = [("N", "Населення N, осіб"), ("I0", "Інфікованих на початку I₀"),
           ("beta0", "Швидкість передачі β₀, 1/доба"), ("gamma", "Швидкість одужання γ, 1/доба"),
           ("ef", "Ефективність вакцини ef"), ("T", "Горизонт T, діб")]
GROUPS = [
    ("pre", "Доепідемічна вакцинація", [("p0", "Частка щеплених p₀", 0.5)]),
    ("vacc", "Реактивна вакцинація", [("v0", "Інтенсивність v₀, 1/доба", 0.02),
                                      ("tv", "Початок tᵥ, доба", 15),
                                      ("dtv", "Тривалість Δtᵥ, діб", 60)]),
    ("npi", "Нефармакологічні заходи", [("u0", "Частка уникнутих контактів u₀", 0.5),
                                        ("tu", "Початок tᵤ, доба", 15),
                                        ("dtu", "Тривалість Δtᵤ, діб", 60)]),
]
DEFAULTS = {k: getattr(Params(), k) for k, _ in DISEASE} | {
    k: v for _, _, fields in GROUPS for k, _, v in fields}


def fmt(x, d=1):
    if x is None or math.isnan(x):
        return "–"
    if math.isinf(x):
        return "не завершилась"
    if round(x, d) == 0:
        x = 0.0
    return f"{x:.{d}f}".replace(".", ",")


def xfmt(x):
    x = float(x)
    if x.is_integer():
        return str(int(x))
    return f"{x:.4f}".rstrip("0").replace(".", ",")


def people(x):
    return f"{x:,.0f}".replace(",", " ")


def num(s):
    return float(s.strip().replace(",", ".").replace(" ", ""))


def add_relative(m, mb):
    m["E_peak"] = 100 * (1 - m["peak"] / mb["peak"])
    m["E_attack"] = 100 * (1 - m["attack"] / mb["attack"])
    return m


def table_values(lo, hi, step):
    if step <= 0 or hi < lo:
        raise ValueError
    n = int(math.floor((hi - lo) / step + 1e-9)) + 1
    return np.round(lo + step * np.arange(n), 10)


def dense_values(lo, hi, extra, n=41):
    return np.unique(np.round(np.concatenate([np.linspace(lo, hi, n), extra]), 10))


def set_entry(e, value):
    e.delete(0, "end")
    e.insert(0, value)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Модель SVIR: поширення інфекції з профілактичним втручанням")
        self.geometry("1280x820")
        self._setup_fonts()
        self.entries, self.groups = {}, {}
        self._build_params()
        self.nb = ttk.Notebook(self)
        self.nb.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        self._build_dynamics()
        self._build_dependence()
        self._build_strategies()
        self.after(100, self.do_dynamics)

    def _setup_fonts(self):
        fams = set(tkfont.families())
        family = next((f for f in ("Ubuntu", "Noto Sans", "DejaVu Sans") if f in fams), None)
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
            font = tkfont.nametofont(name)
            font.configure(size=11, **({"family": family} if family else {}))
        ttk.Style(self).configure("Treeview", rowheight=24)

    def _field(self, parent, key, label):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=1)
        ttk.Label(row, text=label).pack(side="left")
        self.entries[key] = ttk.Entry(row, width=12)
        self.entries[key].pack(side="right", padx=(12, 0))

    def _build_params(self):
        left = ttk.Frame(self, padding=6)
        left.pack(side="left", fill="y")
        f = ttk.LabelFrame(left, text="Населення та хвороба", padding=6)
        f.pack(fill="x", pady=4)
        for key, label in DISEASE:
            self._field(f, key, label)
        self.r0_label = ttk.Label(f)
        self.r0_label.pack(anchor="w", pady=(4, 0))

        for g, title, fields in GROUPS:
            self.groups[g] = tk.BooleanVar(value=False)
            box = ttk.Checkbutton(left, text=title, variable=self.groups[g])
            lf = ttk.LabelFrame(left, padding=6, labelwidget=box)
            lf.pack(fill="x", pady=4)
            for key, label, _ in fields:
                self._field(lf, key, label)

        ttk.Button(left, text="Скинути до початкових значень",
                   command=self.reset).pack(fill="x", pady=(8, 4))
        ttk.Button(left, text="Розрахувати", command=self.calculate).pack(fill="x")
        self.reset()

    def reset(self):
        for k, v in DEFAULTS.items():
            set_entry(self.entries[k], xfmt(v))
        for var in self.groups.values():
            var.set(False)

    def calculate(self):
        self.nb.select(0)
        self.do_dynamics()

    def read_params(self, force_groups=()):
        try:
            vals = {k: num(e.get()) for k, e in self.entries.items()}
        except ValueError:
            messagebox.showerror("Помилка", "Перевірте, що в усіх полях записано числа.")
            return None
        for g, key in (("pre", "p0"), ("vacc", "v0"), ("npi", "u0")):
            if not (self.groups[g].get() or g in force_groups):
                vals[key] = 0.0
        p = Params(**vals)
        errors = [text for bad, text in [
            (not 0 <= p.p0 <= 1, "p₀ має бути від 0 до 1"),
            (not 0 <= p.u0 < 1, "u₀ має бути від 0 до 1 (без 1)"),
            (not 0 < p.ef <= 1, "ef має бути від 0 до 1"),
            (p.v0 < 0 or p.beta0 < 0 or p.gamma <= 0, "швидкості мають бути додатними"),
            (not 0 < p.I0 < p.N, "має бути 0 < I₀ < N"),
        ] if bad]
        if errors:
            messagebox.showerror("Помилка", "\n".join(errors))
            return None
        self.r0_label.config(text=f"R₀ = β₀/γ = {fmt(p.R0, 2)}")
        return p

    def _tab(self, text):
        tab = ttk.Frame(self.nb, padding=6)
        self.nb.add(tab, text=text)
        return tab

    def _figure(self, parent):
        fig = Figure(figsize=(8, 5), dpi=100, layout="constrained")
        canvas = FigureCanvasTkAgg(fig, master=parent)
        bar = ttk.Frame(parent)
        bar.pack(side="bottom", fill="x")
        NavigationToolbar2Tk(canvas, bar).update()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        return fig, canvas

    def _wrapped_label(self, parent):
        label = ttk.Label(parent, justify="left")
        label.pack(side="bottom", fill="x", pady=4)
        label.bind("<Configure>", lambda e: label.config(wraplength=e.width))
        return label

    def _busy(self, on):
        self.config(cursor="watch" if on else "")
        self.update()

    @staticmethod
    def _plot_I(ax, sol, **kw):
        ax.plot(sol["t"], 100 * sol["I"] / sol["p"].N, **kw)

    @staticmethod
    def _time_axes(ax, xmax, ylabel="Інфіковані I, % населення", fontsize=None):
        ax.set_xlabel("Час, доби")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, xmax)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=fontsize)

    def _build_dynamics(self):
        tab = self._tab("Динаміка")
        self.dyn_text = self._wrapped_label(tab)
        self.dyn_fig, self.dyn_canvas = self._figure(tab)

    def do_dynamics(self):
        p = self.read_params()
        if p is None:
            return
        sol, base = simulate(p), simulate(p.baseline())
        m, mb = metrics(sol), metrics(base)
        vaccinated = p.p0 > 0 or p.v0 > 0
        self.dyn_fig.clear()
        ax = self.dyn_fig.add_subplot()
        for k in "SVIR":
            if k != "V" or vaccinated:
                ax.plot(sol["t"], 100 * sol[k] / p.N, color=COLORS[k], lw=2, label=NAMES[k])
        if vaccinated or p.u0 > 0:
            self._plot_I(ax, base, ls="--", color=COLORS["I"], lw=1.2, label="I без втручання")
        if p.v0 > 0 and p.dtv > 0:
            ax.axvspan(p.tv, p.tv + p.dtv, color=COLORS["V"], alpha=0.10, label="вакцинація")
        if p.u0 > 0 and p.dtu > 0:
            ax.axvspan(p.tu, p.tu + p.dtu, color="#ff7f0e", alpha=0.12, label="обмеження")
        self._time_axes(ax, p.T, "% населення")
        self.dyn_canvas.draw()

        lines = [
            f"Пік: {fmt(m['peak'], 2)} % ({people(m['peak_abs'])} осіб) на {fmt(m['t_peak'])} добу; "
            f"сприйнятливих у цей момент {people(m['S_peak'])} осіб "
            f"(поріг S* = N/R₀ = {people(p.N / p.R0)}).",
            f"Найбільше нових заражень: {people(m['inc_max'])} осіб за добу "
            f"(на {fmt(m['t_inc_max'])} добу).   "
            f"Перехворіло: {fmt(m['attack'], 2)} % ({people(m['attack'] * p.N / 100)} осіб).   "
            f"Залишились сприйнятливими: {fmt(m['S_end'], 2)} %.",
            f"Тривалість: {fmt(m['duration'])} діб."
            + (f"   Щеплень: {fmt(m['doses'])} %." if vaccinated else ""),
        ]
        if vaccinated or p.u0 > 0:
            add_relative(m, mb)
            lines.append(f"Без втручання: пік {fmt(mb['peak'])} % на {fmt(mb['t_peak'])} добу, "
                         f"перехворіло {fmt(mb['attack'])} %, тривалість {fmt(mb['duration'])} діб.   "
                         f"Зниження піку: {fmt(m['E_peak'])} %, відвернено захворювань: "
                         f"{fmt(m['E_attack'])} %.")
        self.dyn_text.config(text="\n".join(lines))

    def _range_row(self, parent, text, with_none):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=text, width=17).pack(side="left")
        names = [label for label, _ in PARAMS.values()]
        cb = ttk.Combobox(row, state="readonly", width=31, values=[NONE] * with_none + names)
        cb.current(0)
        cb.pack(side="left", padx=4)
        entries = []
        for label in ("від", "до", "крок таблиці"):
            ttk.Label(row, text=label).pack(side="left", padx=(8, 2))
            entries.append(ttk.Entry(row, width=7))
            entries[-1].pack(side="left")
        return cb, *entries

    def _build_dependence(self):
        tab = self._tab("Залежність")
        self.dep_param, self.dep_lo, self.dep_hi, self.dep_step = self._range_row(
            tab, "Змінюємо:", False)

        row = ttk.Frame(tab)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text="Показник:", width=17).pack(side="left")
        self.dep_metric = ttk.Combobox(row, state="readonly", width=31,
                                       values=list(METRICS.values()) + [CURVES])
        self.dep_metric.current(0)
        self.dep_metric.pack(side="left", padx=4)
        ttk.Button(row, text="Побудувати", command=self.do_dependence).pack(side="left", padx=8)
        self.dep_marks = tk.BooleanVar(value=False)
        ttk.Checkbutton(row, text="позначити на графіку значення з таблиці",
                        variable=self.dep_marks).pack(side="left", padx=8)

        self.thr_on = tk.BooleanVar(value=False)
        search = ttk.Frame(tab)
        toggle = ttk.Checkbutton(
            tab, text="Шукати мінімальний рівень втручання", variable=self.thr_on,
            command=lambda: search.pack(fill="x", after=toggle, padx=(24, 0))
            if self.thr_on.get() else search.pack_forget())
        toggle.pack(anchor="w", pady=(4, 2))
        self.dep2_param, self.dep2_lo, self.dep2_hi, self.dep2_step = self._range_row(
            search, "Другий параметр:", True)
        goal = ttk.Frame(search)
        goal.pack(fill="x", pady=2)
        ttk.Label(goal, text="Мета: пік не більший за").pack(side="left")
        self.thr_value = ttk.Entry(goal, width=6)
        self.thr_value.insert(0, "10")
        self.thr_value.pack(side="left", padx=4)
        self.thr_kind = ttk.Combobox(goal, state="readonly", width=34,
                                     values=["% населення", "% від піку без втручання",
                                             "запобігти спалаху (I не зростає)"])
        self.thr_kind.current(0)
        self.thr_kind.pack(side="left")
        ttk.Button(goal, text="Знайти мінімум", command=self.do_minimum).pack(side="left", padx=8)

        self.dep_param.bind("<<ComboboxSelected>>", lambda _: self._default_range(1))
        self.dep2_param.bind("<<ComboboxSelected>>", lambda _: self._default_range(2))
        self._default_range(1)

        self.dep_text = self._wrapped_label(tab)
        frame = ttk.Frame(tab)
        self.dep_tree = ttk.Treeview(frame, show="headings", height=6)
        sb = ttk.Scrollbar(frame, orient="vertical", command=self.dep_tree.yview)
        self.dep_tree.configure(yscrollcommand=sb.set)
        self.dep_tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        frame.pack(side="bottom", fill="x", pady=4)
        self.dep_fig, self.dep_canvas = self._figure(tab)

    def _key(self, which):
        if which == 1:
            return list(PARAMS)[self.dep_param.current()]
        i = self.dep2_param.current()
        return list(PARAMS)[i - 1] if i else None

    def _default_range(self, which):
        key = self._key(which)
        entries = ((self.dep_lo, self.dep_hi, self.dep_step) if which == 1
                   else (self.dep2_lo, self.dep2_hi, self.dep2_step))
        for e, v in zip(entries, RANGES[key] if key else ("", "", "")):
            set_entry(e, v)

    def _dep_setup(self, with_second):
        k1, k2 = self._key(1), self._key(2) if with_second else None
        if k1 == k2:
            messagebox.showerror("Помилка", "Другий параметр має відрізнятися від першого.")
            return None
        groups = {PARAMS[k][1] for k in (k1, k2) if k}
        if "ef" in (k1, k2) and not ({"pre", "vacc"} & groups or self.groups["pre"].get()
                                     or self.groups["vacc"].get()):
            groups.add("vacc")
        p = self.read_params(force_groups=groups)
        if p is None:
            return None
        try:
            ranges = [(num(lo.get()), num(hi.get()),
                       table_values(num(lo.get()), num(hi.get()), num(step.get())))
                      for lo, hi, step in [(self.dep_lo, self.dep_hi, self.dep_step),
                                           (self.dep2_lo, self.dep2_hi, self.dep2_step)][:1 + bool(k2)]]
        except ValueError:
            messagebox.showerror("Помилка", "«Від», «до» і «крок таблиці» мають бути числами, "
                                            "«від» < «до», крок додатний.")
            return None
        return p, k1, ranges[0], k2, ranges[1] if k2 else None

    def _fill_table(self, heads, rows):
        tree = self.dep_tree
        ids = [f"c{i}" for i in range(len(heads))]
        tree.configure(columns=ids)
        for i, (cid, h) in enumerate(zip(ids, heads)):
            tree.heading(cid, text=h)
            width = max([70, 8 * len(h) + 14] + [8 * len(str(r[i])) + 14 for r in rows])
            tree.column(cid, width=width, minwidth=60, anchor="center")
        tree.delete(*tree.get_children())
        for r in rows:
            tree.insert("", "end", values=r)

    def _new_axes(self):
        self.dep_fig.clear()
        return self.dep_fig.add_subplot()

    def do_dependence(self):
        setup = self._dep_setup(with_second=False)
        if setup is None:
            return
        p, k, (lo, hi, xs), _, _ = setup
        curves = self.dep_metric.get() == CURVES
        if curves and len(xs) > 12:
            messagebox.showinfo("Криві", "Для кривих I(t) задайте крок, що дає не більше 12 значень.")
            return
        base = simulate(p.baseline())
        mb = metrics(base)
        self._busy(True)
        sols = [simulate(replace(p, **{k: float(x)})) for x in xs]
        ms = [add_relative(metrics(s), mb) for s in sols]

        cols = [c for c in DEP_COLS if c[0] != "doses" or any(m["doses"] > 0 for m in ms)]
        rows = [["без втручання"] + [fmt(add_relative(dict(mb), mb)[c]) for c, _ in cols]]
        rows += [[xfmt(x)] + [fmt(m[c]) for c, _ in cols] for x, m in zip(xs, ms)]
        self._fill_table([SYMBOL[k]] + [h for _, h in cols], rows)

        ax = self._new_axes()
        if curves:
            cmap = matplotlib.colormaps["viridis"]
            self._plot_I(ax, base, ls="--", color="k", lw=1.2, label="без втручання")
            for i, (x, s) in enumerate(zip(xs, sols)):
                self._plot_I(ax, s, lw=1.8, color=cmap(i / max(len(xs) - 1, 1)),
                             label=f"{SYMBOL[k]} = {xfmt(x)}")
            tmax = max(p.T if math.isinf(m["duration"]) else m["duration"] for m in ms)
            self._time_axes(ax, min(p.T, max(tmax * 1.05, 50)), fontsize=9)
        else:
            mkey = list(METRICS)[self.dep_metric.current()]
            value = lambda m: np.nan if math.isinf(m[mkey]) else m[mkey]
            known = dict(zip(xs, ms))
            grid = dense_values(lo, hi, xs)
            ys = [value(known[x] if x in known else run(replace(p, **{k: float(x)})))
                  for x in grid]
            color = "#d62728" if mkey == "peak" else "#1f77b4"
            ax.plot(grid, ys, lw=2, color=color)
            if self.dep_marks.get():
                ax.plot(xs, [value(m) for m in ms], "o", ms=6, color=color)
            ax.set_xlabel(PARAMS[k][0])
            ax.set_ylabel(METRICS[mkey])
            ax.grid(alpha=0.3)
        self._busy(False)
        self.dep_canvas.draw()
        note = "Зниження піку й відвернені захворювання – відносно сценарію без втручання."
        if any(math.isinf(m["duration"]) for m in ms):
            note += "  «Не завершилась» – на кінець горизонту ще є хворі."
        self.dep_text.config(text=note)

    def do_minimum(self):
        setup = self._dep_setup(with_second=True)
        if setup is None:
            return
        p, k1, (lo, hi, _), k2, r2 = setup
        kind = ("abs", "base", "prevent")[self.thr_kind.current()]
        try:
            level = num(self.thr_value.get()) if kind != "prevent" else 0.0
        except ValueError:
            messagebox.showerror("Помилка", "Перевірте значення мети.")
            return
        limit = threshold_value(p, kind, level)
        span = f"[{xfmt(lo)}; {xfmt(hi)}]"

        if k2 is None:
            self._busy(True)
            x = find_minimum(p, k1, lo, hi, limit)
            self._busy(False)
            if x is None:
                self.dep_text.config(text=f"На проміжку {span} мети (пік ≤ {fmt(limit, 3)} %) "
                                          f"не досягнуто.")
                return
            self.dep_metric.current(0)
            self.do_dependence()
            m = run(replace(p, **{k1: x}))
            ax = self.dep_fig.axes[0]
            if kind != "prevent":
                ax.axhline(limit, ls="--", color="k", lw=1, label=f"мета: пік ≤ {fmt(limit)} %")
            ax.axvline(x, color="#2ca02c", lw=1.5, label=f"мінімум ≈ {xfmt(x)}")
            ax.legend()
            self.dep_canvas.draw()
            name = PARAMS[k1][0].split(",")[0]
            self.dep_text.config(text=f"{name}: найменше значення ≈ {fmt(x, 4)}  "
                                      f"(пік {fmt(m['peak'], 2)} % на {fmt(m['t_peak'])} добу, "
                                      f"щеплень {fmt(m['doses'])} %, мета: пік ≤ {fmt(limit, 3)} %).")
            return

        lo2, hi2, ys = r2
        grid = dense_values(lo2, hi2, ys, 13)
        self._busy(True)
        res = {}
        for y in grid:
            q = replace(p, **{k2: float(y)})
            res[y] = find_minimum(q, k1, lo, hi, threshold_value(q, kind, level))
        self._busy(False)
        rows = []
        for y in ys:
            x = res[y]
            if x is None:
                rows.append([xfmt(y), "недосяжно", "–", "–"])
            else:
                m = run(replace(p, **{k1: x, k2: float(y)}))
                rows.append([xfmt(y), fmt(x, 4), fmt(m["peak"], 2), fmt(m["doses"])])
        self._fill_table([SYMBOL[k2], f"Найменше {SYMBOL[k1]}", "Пік, %", "Щеплень, %"], rows)

        ax = self._new_axes()
        nan = lambda x: np.nan if x is None else x
        ax.plot(grid, [nan(res[y]) for y in grid], lw=2, color="#2ca02c")
        if self.dep_marks.get():
            ax.plot(ys, [nan(res[y]) for y in ys], "o", ms=6, color="#2ca02c")
        ax.set_xlabel(PARAMS[k2][0])
        label = PARAMS[k1][0]
        ax.set_ylabel(textwrap.fill("Найменше " + label[0].lower() + label[1:], 30))
        ax.grid(alpha=0.3)
        self.dep_canvas.draw()
        self.dep_text.config(text=f"Мета: пік ≤ {fmt(limit, 3)} % (для кожного значення другого "
                                  f"параметра шукається найменше значення першого на {span}). "
                                  f"Розриви – мети не досягнуто.")

    def _build_strategies(self):
        tab = self._tab("Стратегії")
        top = ttk.Frame(tab)
        top.pack(fill="x")
        ttk.Button(top, text="Порівняти", command=self.do_strategies).pack(side="left")
        ttk.Label(top, text="Порівнюються втручання, ввімкнені ліворуч, з їхніми параметрами;\n"
                            "комбінована стратегія – усі ввімкнені разом.",
                  foreground="#666").pack(side="left", padx=10)
        cols = ("peak", "t_peak", "attack", "duration", "doses", "npi_days")
        heads = ("Пік, %", "День піку", "Перехворіло, %", "Тривалість, діб",
                 "Щеплень, %", "u₀·Δtᵤ, діб")
        self.str_tree = ttk.Treeview(tab, columns=cols, height=6)
        self.str_tree.heading("#0", text="Стратегія")
        self.str_tree.column("#0", width=210)
        for c, h in zip(cols, heads):
            self.str_tree.heading(c, text=h)
            self.str_tree.column(c, width=120, minwidth=90, anchor="center")
        self.str_tree.pack(side="bottom", fill="x", pady=4)
        self.str_fig, self.str_canvas = self._figure(tab)

    def do_strategies(self):
        p = self.read_params()
        if p is None:
            return
        if not any(v.get() for v in self.groups.values()):
            messagebox.showinfo("Стратегії", "Увімкніть ліворуч хоча б одне втручання.")
            return
        tree = self.str_tree
        tree.delete(*tree.get_children())
        self.str_fig.clear()
        ax = self.str_fig.add_subplot()
        colors = ["#000000", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]
        for (name, q, m), c in zip(compare_strategies(p), colors):
            base = name == "Без втручання"
            self._plot_I(ax, simulate(q), color=c, lw=1.2 if base else 2,
                         ls="--" if base else "-", label=name)
            tree.insert("", "end", text=name, values=[fmt(m[k]) for k in tree["columns"]])
        self._time_axes(ax, p.T)
        self.str_canvas.draw()


if __name__ == "__main__":
    App().mainloop()
