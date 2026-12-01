"""The two-sided scan algorithm: judge only the uncertain middle of a ranking of the undecided rows.

``scores`` ranks the rows a view leaves undecided (higher = more likely to satisfy the query).

1. Probe. ``n_probe`` rows at evenly spaced ranks are judged. Their smoothed positive share p gives the split rank
   m = round(p * n_rows): the m best-ranked rows form TOP (output unless judged FALSE), the rest BOTTOM (rejected
   unless judged TRUE).
2. Scan. Rows are judged outward from the split on both sides; the stop rule is evaluated after every ``batch``
   returned calls.
3. Stop rule. For each side, an error is a TOP row judged FALSE or a BOTTOM row judged TRUE. The error rate of the
   side's unjudged rows is estimated as the minimum, over the suffix windows w0, 2 w0, 4 w0, ... of its judged rows,
   of the Jeffreys upper bound at level ``conf`` (1 with fewer than w0 judged rows), and, with ``mean_window``, at
   most the posterior mean of the last ``mean_window`` rows. With FP = rate_top * |TOP unjudged|,
   FN = rate_bottom * |BOTTOM unjudged| and TP = judged TRUE + |TOP unjudged| - FP, TOP closes when
   TP / (TP + FP) >= gamma_precision and BOTTOM closes when TP / (TP + FN) >= gamma_recall.
4. Output. The rows judged TRUE and the unjudged TOP rows. With ``gamma_precision = 1`` there is no probe and no
   TOP: rows are judged best-first until the recall target is met.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from numbers import Integral

import numpy as np


def monotone_tail_bound(errors: Sequence[int], conf: float, w0: int, grow: float = 2.0) -> float:
    """Minimum over suffix windows (w0, w0 * grow, ..., all) of the Jeffreys upper bound of the error rate."""
    from scipy.stats import beta

    e = np.asarray(errors, dtype=float)
    n = len(e)
    if n < w0:
        return 1.0
    c = np.concatenate([[0.0], np.cumsum(e)])
    ws, w = [], float(w0)
    while w < n:
        ws.append(int(w))
        w *= grow
    ws.append(n)
    ws = np.array(ws)
    k = c[n] - c[n - ws]
    return float(np.min(beta.ppf(conf, k + 0.5, ws - k + 0.5)))


@dataclass(frozen=True)
class TwoSidedConfig:
    gamma_recall: float = 0.95
    gamma_precision: float | None = None  # None: same as gamma_recall; 1.0: no probe and no TOP
    batch: int = 32                        # returned judge calls between two evaluations of the stop rule
    conf: float = 0.95                     # level of the per-window upper bound
    w0: int = 50                           # smallest window of the upper bound
    n_probe: int = 32                      # rows judged at evenly spaced ranks before the scan
    mean_window: int | None = 200          # window of the posterior-mean rate estimate; None disables it

    def __post_init__(self) -> None:
        if not 0 < self.gamma_recall <= 1:
            raise ValueError("gamma_recall must be in (0, 1]")
        if self.gamma_precision is not None and not 0 < self.gamma_precision <= 1:
            raise ValueError("gamma_precision must be None or in (0, 1]")
        for name, minimum in (("batch", 1), ("w0", 1), ("n_probe", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not 0 < self.conf < 1:
            raise ValueError("conf must be in (0, 1)")
        if self.mean_window is not None and (isinstance(self.mean_window, bool)
                                             or not isinstance(self.mean_window, Integral) or self.mean_window < 1):
            raise ValueError("mean_window must be None or an integer >= 1")

    @property
    def gp(self) -> float:
        return self.gamma_recall if self.gamma_precision is None else self.gamma_precision


def side_rate(errors: Sequence[int], cfg: TwoSidedConfig) -> float:
    """Estimate the error rate of the unjudged rows of one side from the errors of its judged rows, in scan order."""
    r = monotone_tail_bound(errors, cfg.conf, cfg.w0)
    if cfg.mean_window and len(errors) >= cfg.mean_window:
        r = min(r, (sum(errors[-cfg.mean_window:]) + 0.5) / (cfg.mean_window + 1))
    return r


@dataclass
class TwoSidedResult:
    decisions: dict[int, bool]             # judged row -> LLM decision
    accepted: np.ndarray                   # unjudged TOP rows, output without a call
    calls: int
    rounds: int                            # probe round plus calls / batch, rounded up
    checks: list[dict] = field(default_factory=list)

    @property
    def est_precision(self) -> float | None:
        return self.checks[-1]["est_precision"] if self.checks else None

    @property
    def est_recall(self) -> float | None:
        return self.checks[-1]["est_recall"] if self.checks else None


def _probe_rows(order0: np.ndarray, n_probe: int) -> np.ndarray:
    n_rows = len(order0)
    if n_probe >= n_rows:
        return order0
    return order0[np.unique(np.floor((np.arange(n_probe) + 0.5) * n_rows / n_probe).astype(int))]


def _split(order0: np.ndarray, probe_decisions: Sequence[bool], gp: float) -> int:
    """Return the split rank m from the positive share of the probes (0 when ``gp`` is 1)."""
    if gp >= 1.0:
        return 0
    n_rows = len(order0)
    share = (sum(bool(d) for d in probe_decisions) + 0.5) / (len(probe_decisions) + 1)
    return int(min(max(round(n_rows * share), 0), n_rows))


def two_sided_pipelined(scores: Sequence[float], judge_one: Callable[[int], bool], cfg: TwoSidedConfig,
                        concurrency: int) -> TwoSidedResult:
    """Run the two-sided scan algorithm (see the module docstring) with up to ``concurrency`` judge calls in flight.

    After the probes return, each side is scanned from the split outward and the sides alternate while both are
    open; the stop rule reads only returned calls. A closed side starts no new row, but its calls in flight finish
    and keep their decisions. ``judge_one(row) -> bool`` must be thread-safe.
    """
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    if isinstance(concurrency, bool) or not isinstance(concurrency, Integral) or concurrency < 1:
        raise ValueError("concurrency must be an integer >= 1")
    s0 = np.asarray(scores, dtype=float)
    n_rows = len(s0)
    gr, gp = cfg.gamma_recall, cfg.gp
    decisions: dict[int, bool] = {}
    res = TwoSidedResult(decisions, np.zeros(0, int), 0, 0)
    if n_rows == 0:
        return res
    order0 = np.argsort(-s0, kind="stable")
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        probes = _probe_rows(order0, cfg.n_probe) if gp < 1.0 else np.zeros(0, int)
        futures = {pool.submit(judge_one, int(i)): int(i) for i in probes}
        for future in futures:
            decisions[futures[future]] = bool(future.result())
        if len(probes):
            res.calls += len(probes)
            res.rounds += 1
        m = _split(order0, [decisions[int(i)] for i in probes], gp)
        seq = {"top": [int(i) for i in order0[:m][::-1] if int(i) not in decisions],
               "bot": [int(i) for i in order0[m:] if int(i) not in decisions]}
        started = {"top": 0, "bot": 0}
        closed = {"top": len(seq["top"]) == 0, "bot": len(seq["bot"]) == 0}
        undecided = {"top": len(seq["top"]), "bot": len(seq["bot"])}
        last_check = 0

        def side_errors(side: str) -> list[int]:
            rows = seq[side]
            return [int(not decisions[rows[k]]) if side == "top" else int(decisions[rows[k]])
                    for k in range(started[side]) if rows[k] in decisions]

        def check() -> None:
            q = side_rate(side_errors("top"), cfg) if undecided["top"] else 0.0
            r = side_rate(side_errors("bot"), cfg) if undecided["bot"] else 0.0
            fp, fn = q * undecided["top"], r * undecided["bot"]
            tp = sum(decisions.values()) + undecided["top"] - fp
            res.checks.append(dict(calls=res.calls, top_unjudged=undecided["top"], bottom_unjudged=undecided["bot"],
                                   rate_top=q, rate_bottom=r,
                                   est_precision=tp / (tp + fp) if tp + fp > 0 else 1.0,
                                   est_recall=tp / (tp + fn) if tp + fn > 0 else 1.0))
            if undecided["top"] == 0 or (tp > 0 and tp / (tp + fp) >= gp):
                closed["top"] = True
            if undecided["bot"] == 0 or (tp > 0 and tp / (tp + fn) >= gr):
                closed["bot"] = True

        check()
        pending: dict = {}
        turn = "top"

        def can_start(side: str) -> bool:
            return not closed[side] and started[side] < len(seq[side])

        while True:
            while len(pending) < concurrency and (can_start("top") or can_start("bot")):
                side = turn if can_start(turn) else ("bot" if turn == "top" else "top")
                i = seq[side][started[side]]
                started[side] += 1
                pending[pool.submit(judge_one, i)] = (side, i)
                res.calls += 1
                turn = "bot" if side == "top" else "top"
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                side, i = pending.pop(future)
                decisions[i] = bool(future.result())
                undecided[side] -= 1
            grown = len(decisions)
            exhausted = any(not closed[s] and started[s] == len(seq[s]) and undecided[s] == 0
                            for s in ("top", "bot"))
            if grown - last_check >= cfg.batch or exhausted:
                last_check = grown
                if not (closed["top"] and closed["bot"]):
                    check()
    res.rounds += -(-(res.calls - len(probes)) // cfg.batch)
    res.accepted = np.array([i for i in seq["top"] if i not in decisions], dtype=int)
    return res
