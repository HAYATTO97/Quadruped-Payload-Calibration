#!/usr/bin/env python3
"""Phase 1 Stage A — O100 온라인 SAC 세션의 C 학습 판정과 GP coverage gate.

2026-08-21 작업지시서(`results/payload_rl/docs/phase1_online_sac_gp_handoff_20260821.md`)
§4 를 코드로 고정한다. 게이트 문턱은 자료를 본 뒤 바꾸지 않기 위해 상수로 박아 둔다.

두 판정은 독립이다.
  - C_LEARNING_GATE  : 학습된 정책이 상수 기준선을 이기는가 (SAC 성패)
  - GP_COVERAGE_GATE : 이 자료로 고정 최적점 B 를 식별할 수 있는가 (추가수집 발동 여부)

SAC 가 실패해도 coverage gate 가 PASS 면 추가수집하지 않고, SAC 가 성공해도 FAIL 이면 G40 을
수행한다 — 지시서 §4.3.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Any

import numpy as np

# ── 사전 고정 게이트 문턱 (지시서 §4.3) ─────────────────────────
CI_HALF_MAX = 0.005        # gate1: y* 95% CI 반폭 상한 [m]
GP_LIN_DIFF_MAX = 0.005    # gate2: GP y* 와 선형 zero crossing 차이 상한 [m]
BRACKET_WINDOW = 0.02      # gate3: 후보 양쪽 창 폭 [m]
BRACKET_MIN = 5            # gate3: 창 안 한쪽 최소 표본 수
SPLIT_DIFF_MAX = 0.005     # gate4: first/last half y* 차이 상한 [m]
EDGE_MARGIN = 0.002        # gate5: 후보가 action box 경계에서 떨어져야 하는 거리 [m]

Z95 = 1.959963985


# ── 자료 적재 ────────────────────────────────────────────────
def load_stats(stats_csv: str) -> dict[str, np.ndarray]:
    import csv
    with open(stats_csv, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("reason") == "success"]
    if not rows:
        raise SystemExit(f"success 행이 없다: {stats_csv}")
    out: dict[str, np.ndarray] = {}
    for key in ("episode", "offset_x", "offset_y", "mass", "d_lat_bias",
                "d_lat_rms", "d_lat_resid_sd", "ep_reward", "alpha",
                "critic_loss", "actor_loss"):
        out[key] = np.array([float(r[key]) for r in rows], dtype=float)
    out["n"] = np.array([len(rows)])
    return out


def find_session_files(result_dir: str) -> dict[str, str]:
    result_dir = os.path.realpath(os.path.expanduser(result_dir))
    stats = sorted(glob.glob(os.path.join(result_dir, "*", "stats", "training_stats_*.csv")))
    if not stats:
        raise SystemExit(f"training_stats CSV 를 못 찾았다: {result_dir}")
    buf = os.path.join(result_dir, "buffer", "replay_buffer.npz")
    return {"stats": stats[-1], "buffer": buf, "ckpt_dir": os.path.join(result_dir, "checkpoints")}


# ── 선형 zero crossing + delta method ────────────────────────
def linear_zero_crossing(y: np.ndarray, bias: np.ndarray) -> dict[str, float]:
    X = np.column_stack([np.ones_like(y), y])
    beta, *_ = np.linalg.lstsq(X, bias, rcond=None)
    resid = bias - X @ beta
    dof = len(y) - 2
    s2 = float(resid @ resid / dof)
    cov = s2 * np.linalg.inv(X.T @ X)
    b0, b1 = float(beta[0]), float(beta[1])
    ystar = -b0 / b1
    grad = np.array([-1.0 / b1, b0 / b1 ** 2])
    se = float(np.sqrt(grad @ cov @ grad))
    return {
        "intercept": b0, "slope": b1,
        "slope_se": float(np.sqrt(cov[1, 1])),
        "resid_sd": float(np.sqrt(s2)),
        "r2": float(1.0 - resid.var() / bias.var()),
        "y_star": ystar, "se": se,
        "ci_half": Z95 * se, "n": int(len(y)),
    }


# ── GP posterior 와 zero crossing 의 표집 CI ─────────────────
def gp_zero_crossing(y: np.ndarray, bias: np.ndarray, *, n_draws: int = 4000,
                     seed: int = 20260821) -> dict[str, Any]:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

    span = float(y.max() - y.min())
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * RBF(length_scale=span / 3.0, length_scale_bounds=(span / 20, span * 5))
              + WhiteKernel(noise_level=float(bias.var()) or 1e-4,
                            noise_level_bounds=(1e-8, 1e1)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                  n_restarts_optimizer=5, random_state=seed)
    gp.fit(y.reshape(-1, 1), bias)
    grid = np.linspace(y.min(), y.max(), 601)
    mean, sd = gp.predict(grid.reshape(-1, 1), return_std=True)

    def crossing(curve: np.ndarray) -> float | None:
        sign = np.sign(curve)
        idx = np.where(np.diff(sign) != 0)[0]
        if len(idx) == 0:
            return None
        # 후보가 여럿이면 |bias| 가 가장 작은 교차를 쓴다
        best = idx[np.argmin(np.abs(curve[idx]))]
        x0, x1 = grid[best], grid[best + 1]
        f0, f1 = curve[best], curve[best + 1]
        return float(x0 - f0 * (x1 - x0) / (f1 - f0))

    y_star = crossing(mean)
    rng = np.random.default_rng(seed)
    draws = gp.sample_y(grid.reshape(-1, 1), n_samples=n_draws, random_state=seed)
    roots = np.array([r for r in (crossing(draws[:, i]) for i in range(n_draws)) if r is not None])
    lo, hi = (float(np.percentile(roots, 2.5)), float(np.percentile(roots, 97.5))) if len(roots) else (float("nan"),) * 2
    return {
        "y_star": y_star,
        "ci_lo": lo, "ci_hi": hi,
        "ci_half": (hi - lo) / 2.0 if np.isfinite(lo) else float("nan"),
        "draws_with_root": int(len(roots)), "n_draws": n_draws,
        "kernel": str(gp.kernel_),
        "log_marginal_likelihood": float(gp.log_marginal_likelihood_value_),
        "grid": grid.tolist(), "mean": mean.tolist(), "sd": sd.tolist(),
    }


def quadratic_sensitivity(y: np.ndarray, bias: np.ndarray) -> dict[str, float]:
    X = np.column_stack([np.ones_like(y), y, y ** 2])
    beta, *_ = np.linalg.lstsq(X, bias, rcond=None)
    resid = bias - X @ beta
    dof = len(y) - 3
    cov = float(resid @ resid / dof) * np.linalg.inv(X.T @ X)
    c, b, a = (float(v) for v in beta)
    disc = b * b - 4 * a * c
    roots = []
    if a != 0 and disc >= 0:
        roots = sorted((-b + s * np.sqrt(disc)) / (2 * a) for s in (1, -1))
        roots = [r for r in roots if y.min() <= r <= y.max()]
    return {
        "quad_coef": a, "quad_se": float(np.sqrt(cov[2, 2])),
        "quad_t": a / float(np.sqrt(cov[2, 2])),
        "roots_in_range": roots,
    }


def cv_residuals(y: np.ndarray, bias: np.ndarray, *, folds: int = 5,
                 seed: int = 20260821) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    parts = np.array_split(order, folds)
    resid = np.zeros_like(bias)
    for i in range(folds):
        test = parts[i]
        train = np.concatenate([parts[j] for j in range(folds) if j != i])
        X = np.column_stack([np.ones(len(train)), y[train]])
        beta, *_ = np.linalg.lstsq(X, bias[train], rcond=None)
        resid[test] = bias[test] - (beta[0] + beta[1] * y[test])
    const = bias - bias.mean()
    return {
        "cv_resid_sd": float(resid.std(ddof=1)),
        "cv_rmse": float(np.sqrt((resid ** 2).mean())),
        "const_rmse": float(np.sqrt((const ** 2).mean())),
        "cv_r2": float(1.0 - (resid ** 2).mean() / (const ** 2).mean()),
    }


# ── GP coverage gate ────────────────────────────────────────
def coverage_gate(stats: dict[str, np.ndarray], box_half: float,
                  *, seed: int = 20260821) -> dict[str, Any]:
    y, bias = stats["offset_y"], stats["d_lat_bias"]
    lin = linear_zero_crossing(y, bias)
    gp = gp_zero_crossing(y, bias, seed=seed)
    quad = quadratic_sensitivity(y, bias)
    cv = cv_residuals(y, bias, seed=seed)

    half = len(y) // 2
    first = linear_zero_crossing(y[:half], bias[:half])
    last = linear_zero_crossing(y[half:], bias[half:])

    cand = gp["y_star"] if gp["y_star"] is not None else lin["y_star"]
    left = int(np.sum((y >= cand - BRACKET_WINDOW) & (y < cand)))
    right = int(np.sum((y > cand) & (y <= cand + BRACKET_WINDOW)))

    checks = [
        {"id": 1, "name": "y* 95% CI 반폭",
         "value": lin["ci_half"], "limit": CI_HALF_MAX,
         "pass": bool(lin["ci_half"] <= CI_HALF_MAX)},
        {"id": 2, "name": "GP - 선형 zero crossing 차이",
         "value": abs(cand - lin["y_star"]), "limit": GP_LIN_DIFF_MAX,
         "pass": bool(abs(cand - lin["y_star"]) <= GP_LIN_DIFF_MAX)},
        {"id": 3, "name": f"후보 ±{BRACKET_WINDOW} 양쪽 표본",
         "value": min(left, right), "limit": BRACKET_MIN,
         "pass": bool(left >= BRACKET_MIN and right >= BRACKET_MIN)},
        {"id": 4, "name": "first/last half y* 차이",
         "value": abs(first["y_star"] - last["y_star"]), "limit": SPLIT_DIFF_MAX,
         "pass": bool(abs(first["y_star"] - last["y_star"]) <= SPLIT_DIFF_MAX)},
        {"id": 5, "name": "후보의 action box 여유",
         "value": box_half - abs(cand), "limit": EDGE_MARGIN,
         "pass": bool(box_half - abs(cand) >= EDGE_MARGIN
                      and y.min() <= cand <= y.max())},
    ]
    hist, edges = np.histogram(y, bins=np.arange(-box_half - 0.005,
                                                 box_half + 0.0051, 0.01))
    return {
        "gate": "PASS" if all(c["pass"] for c in checks) else "FAIL",
        "checks": checks,
        "candidate_y_star": cand,
        "linear": lin, "gp": {k: v for k, v in gp.items()
                              if k not in ("grid", "mean", "sd")},
        "gp_curve": {k: gp[k] for k in ("grid", "mean", "sd")},
        "quadratic": quad, "cv": cv,
        "first_half": first, "last_half": last,
        "bracket_left": left, "bracket_right": right,
        "histogram": {"counts": hist.tolist(), "edges": edges.tolist()},
    }


# ── C 정책 진단 ─────────────────────────────────────────────
def _actor_forward(ck: dict, states: np.ndarray) -> np.ndarray:
    """deterministic action = scale * tanh(mean_head(h)) + bias (실제 배포 경로와 동일)."""
    import torch
    sd = ck["actor"]
    h = torch.from_numpy(states.astype(np.float32))
    for i in (0, 2):
        h = torch.relu(torch.nn.functional.linear(h, sd[f"net.{i}.weight"], sd[f"net.{i}.bias"]))
    mean = torch.nn.functional.linear(h, sd["mean_head.weight"], sd["mean_head.bias"])
    scale = ck["action_scale"].reshape(1, -1)
    bias = ck["action_bias"].reshape(1, -1)
    return (scale * torch.tanh(mean) + bias).detach().numpy(), torch.tanh(mean).detach().numpy()


def _critic_forward(ck: dict, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
    import torch
    sd = ck["critic"]
    x = torch.from_numpy(np.column_stack([states, actions]).astype(np.float32))
    outs = []
    for q in ("q1", "q2"):
        h = x
        for i in (0, 2):
            h = torch.relu(torch.nn.functional.linear(h, sd[f"{q}.{i}.weight"], sd[f"{q}.{i}.bias"]))
        outs.append(torch.nn.functional.linear(h, sd[f"{q}.4.weight"], sd[f"{q}.4.bias"]))
    return torch.min(*outs).detach().numpy().reshape(-1)


def policy_diagnostics(ckpt_dir: str, buffer_path: str, milestones: list[int],
                       *, seed: int = 20260821) -> dict[str, Any]:
    import torch
    with np.load(buffer_path) as data:
        states = data["states"]
        actions = data["actions"]
        rewards = data["rewards"]

    out: dict[str, Any] = {"buffer_size": int(len(states)), "milestones": {}}
    for step in milestones:
        path = os.path.join(ckpt_dir, f"ep_{step:04d}.pt")
        if not os.path.isfile(path):
            out["milestones"][str(step)] = {"missing": path}
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        act, tanh_pre = _actor_forward(ck, states)
        rec = {
            "arch": {k: (int(v) if isinstance(v, (int, float)) else v)
                     for k, v in ck["arch"].items()},
            "action_scale": [float(v) for v in ck["action_scale"].reshape(-1)],
            "action_bias": [float(v) for v in ck["action_bias"].reshape(-1)],
            "update_count": int(ck["update_count"]),
            "alpha": float(torch.exp(ck["log_alpha"])),
            "det_action": {
                "mean": [float(v) for v in act.mean(axis=0)],
                "sd": [float(v) for v in act.std(axis=0)],
                "min": [float(v) for v in act.min(axis=0)],
                "max": [float(v) for v in act.max(axis=0)],
            },
            "saturation_frac": [float(v) for v in (np.abs(tanh_pre) > 0.99).mean(axis=0)],
        }
        if step == max(milestones):
            dy = act[:, 1]
            rec["support"] = {
                "behavior_y_min": float(actions[:, 1].min()),
                "behavior_y_max": float(actions[:, 1].max()),
                "inside_frac": float(np.mean((dy >= actions[:, 1].min())
                                             & (dy <= actions[:, 1].max()))),
            }
            q = _critic_forward(ck, states, actions)
            rec["critic_in_sample"] = {
                "rmse": float(np.sqrt(np.mean((q - rewards) ** 2))),
                "const_rmse": float(np.sqrt(np.mean((rewards - rewards.mean()) ** 2))),
                "r2": float(1.0 - np.mean((q - rewards) ** 2)
                            / np.mean((rewards - rewards.mean()) ** 2)),
                "note": "학습에 쓴 자료라 hold-out 이 아니다 — 진단용",
            }
        out["milestones"][str(step)] = rec

    out["ablation"] = reward_model_ablation(states, actions, rewards, seed=seed)
    live = states.std(axis=0) > 1e-6
    out["state_dims"] = {"total": int(states.shape[1]),
                         "constant": int((~live).sum()),
                         "live": int(live.sum())}
    return out


def reward_model_ablation(states: np.ndarray, actions: np.ndarray,
                          rewards: np.ndarray, *, folds: int = 5,
                          seed: int = 20260821) -> dict[str, Any]:
    """gamma=0 이라 Q(s,a)=r(s,a) 다. 상태를 넣는 것이 hold-out 에서 이득인지 본다."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    live = states[:, states.std(axis=0) > 1e-6]
    ay = actions[:, 1:2]
    feats = {
        "action_only": np.column_stack([actions, ay ** 2]),
        "action_y_only": np.column_stack([ay, ay ** 2]),
        "state_plus_action": np.column_stack([live, actions, ay ** 2]),
        "state_only": live,
    }
    alphas = np.logspace(-3, 3, 25)
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    const_mse = float(np.mean((rewards - rewards.mean()) ** 2))
    res: dict[str, Any] = {"const_rmse": float(np.sqrt(const_mse)), "folds": folds}
    for name, X in feats.items():
        pred = np.zeros_like(rewards, dtype=float)
        for tr, te in kf.split(X):
            model = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
            model.fit(X[tr], rewards[tr])
            pred[te] = model.predict(X[te])
        mse = float(np.mean((pred - rewards) ** 2))
        res[name] = {"rmse": float(np.sqrt(mse)), "r2": float(1.0 - mse / const_mse)}
    return res


# ── 보고서 ──────────────────────────────────────────────────
def render_markdown(report: dict[str, Any]) -> str:
    g, p = report["coverage"], report["policy"]
    lin, gp = g["linear"], g["gp"]
    L = [f"# Phase 1 Stage A 보고 — {report['result_dir']}", "",
         f"- 표본: success {lin['n']} 행 / buffer {p['buffer_size']}",
         f"- action box: offset_y ∈ ±{report['box_half']:.3f} m", ""]
    L += ["## GP coverage gate — **%s**" % g["gate"], "",
          "| # | 검사 | 값 | 문턱 | 판정 |", "|---|---|---|---|---|"]
    for c in g["checks"]:
        L.append("| %d | %s | %.4f | %.4f | %s |"
                 % (c["id"], c["name"], c["value"], c["limit"],
                    "PASS" if c["pass"] else "**FAIL**"))
    L += ["", "### 추정",
          f"- 선형: slope {lin['slope']:+.3f} ± {lin['slope_se']:.3f}, "
          f"resid sd {lin['resid_sd']:.4f}, R² {lin['r2']:.3f}",
          f"- **y\\* (선형) = {lin['y_star']:+.4f} ± {lin['se']:.4f}** "
          f"(95% CI 반폭 {lin['ci_half']:.4f})",
          f"- y\\* (GP) = {gp['y_star']:+.4f}, 95% CI "
          f"[{gp['ci_lo']:+.4f}, {gp['ci_hi']:+.4f}]",
          f"- 2차항 {g['quadratic']['quad_coef']:+.2f} "
          f"(t={g['quadratic']['quad_t']:+.2f})",
          f"- 5-fold CV: resid sd {g['cv']['cv_resid_sd']:.4f}, R² {g['cv']['cv_r2']:.3f}",
          f"- 전반 y\\* {g['first_half']['y_star']:+.4f} ± {g['first_half']['se']:.4f} / "
          f"후반 {g['last_half']['y_star']:+.4f} ± {g['last_half']['se']:.4f}",
          f"- bracketing: 왼쪽 {g['bracket_left']} / 오른쪽 {g['bracket_right']}", ""]
    L += ["## C 정책", "", "| step | update | alpha | det dy 평균 | sd | 포화률 |",
          "|---|---|---|---|---|---|"]
    for step, rec in p["milestones"].items():
        if "missing" in rec:
            L.append(f"| {step} | (없음) | | | | |")
            continue
        d = rec["det_action"]
        L.append("| %s | %d | %.3f | %+.4f | %.4f | %.2f |"
                 % (step, rec["update_count"], rec["alpha"], d["mean"][1],
                    d["sd"][1], rec["saturation_frac"][1]))
    ab = p["ablation"]
    L += ["", "### 보상모형 hold-out (%d-fold, gamma=0 이라 Q≡r)" % ab["folds"], "",
          "| 특징 | RMSE | R² |", "|---|---|---|",
          "| 상수 기준선 | %.4f | 0.000 |" % ab["const_rmse"]]
    for name in ("action_y_only", "action_only", "state_plus_action", "state_only"):
        L.append("| %s | %.4f | %+.3f |" % (name, ab[name]["rmse"], ab[name]["r2"]))
    L += ["", f"- 살아있는 state 차원 {p['state_dims']['live']}/{p['state_dims']['total']}"
              f" (상수 {p['state_dims']['constant']})",
          f"- C_LEARNING_GATE: **{report['c_learning_gate']}**", ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result-dir", required=True, help="O100 세션 루트")
    ap.add_argument("--box-half", type=float, default=0.04,
                    help="ss_delta_xy_range (절대 offset box 반폭)")
    ap.add_argument("--milestones", default="25,50,75,100")
    ap.add_argument("--seed", type=int, default=20260821)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-md", default="")
    args = ap.parse_args()

    files = find_session_files(args.result_dir)
    stats = load_stats(files["stats"])
    milestones = [int(v) for v in args.milestones.split(",") if v.strip()]

    coverage = coverage_gate(stats, args.box_half, seed=args.seed)
    policy = policy_diagnostics(files["ckpt_dir"], files["buffer"], milestones,
                                seed=args.seed)
    ab = policy["ablation"]
    best_with_state = ab["state_plus_action"]["r2"]
    best_action = max(ab["action_only"]["r2"], ab["action_y_only"]["r2"])
    c_gate = "PASS" if (best_with_state > 0 and best_with_state >= best_action) else "FAIL"

    report = {
        "result_dir": os.path.realpath(os.path.expanduser(args.result_dir)),
        "stats_csv": files["stats"], "buffer": files["buffer"],
        "box_half": args.box_half, "seed": args.seed,
        "thresholds": {"ci_half_max": CI_HALF_MAX, "gp_lin_diff_max": GP_LIN_DIFF_MAX,
                       "bracket_window": BRACKET_WINDOW, "bracket_min": BRACKET_MIN,
                       "split_diff_max": SPLIT_DIFF_MAX, "edge_margin": EDGE_MARGIN},
        "coverage": coverage, "policy": policy,
        "c_learning_gate": c_gate,
        "next_stage": "G40" if coverage["gate"] == "FAIL" else "V54",
    }
    md = render_markdown(report)
    print(md)
    if args.out_json:
        with open(args.out_json, "w") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print(f"\n[json] {args.out_json}")
    if args.out_md:
        with open(args.out_md, "w") as fh:
            fh.write(md + "\n")
        print(f"[md]   {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
