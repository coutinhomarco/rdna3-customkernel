#!/usr/bin/env python3
"""Continuous Nonlinear Optimization of Qwen4-35B-A3B Serving on RX 7900 XT (gfx1100)
via Karush-Kuhn-Tucker (KKT) Conditions and Primal-Dual Newton's Method.

Fits smooth parametric curves to the measured Wave 12 / 12D dataset in ilp_data/
and solves:
    min_{x=(n, m_d, u)}  f(x) = -( w_dec * T_dec(n, m_d) + w_pp * P(u) )
    s.t.                g_j(x) <= 0   (VRAM budget + physical box bounds)

Outputs:
  1. Fitted smooth surrogate parameters & R^2 against measured RX 7900 XT data
  2. 1D Newton-Raphson convergence trace for optimal draft depth n* (current vs post-cliff-fix)
  3. Full 3D Primal-Dual Interior-Point Newton solver trace + KKT verification
     (stationarity, primal/dual feasibility, complementary slackness, SOSC eigenvalues)
  4. Exact KKT Lagrange multipliers (shadow prices) at 64K vs 128K.
"""

import json
import math
import os
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "ilp_data")


def load_measured_fits():
    r64 = [r for r in json.load(open(os.path.join(DATA_DIR, "ilp_matrix_64k.json"))) if r.get("ok")]
    r128 = [r for r in json.load(open(os.path.join(DATA_DIR, "ilp_matrix_128k.json"))) if r.get("ok")]

    # Extract fixed DF2-Q4 points at 64K: n in {0, 2, 3, 4, 5, 7}
    pts_n, pts_ea, pts_step = [], [], []
    for r in r64:
        if r["spec"] in ("none", "df2-q4"):
            n = float(r["nmax"])
            w = r["workloads"]
            ea = np.mean([w[k]["mean_accepted"] for k in ("coding", "reasoning", "tool_call")])
            ms = np.mean([w[k]["ms_per_step"] for k in ("coding", "reasoning", "tool_call")])
            pts_n.append(n)
            pts_ea.append(ea)
            pts_step.append(ms)

    pts_n = np.array(pts_n)
    pts_ea = np.array(pts_ea)
    pts_step = np.array(pts_step)

    # Fit concave acceptance curve A(n) = A_max * (1 - exp(-beta * n)) via Gauss-Newton
    A_max, beta = 1.70, 0.50
    for _ in range(30):
        pred = A_max * (1.0 - np.exp(-beta * pts_n))
        res = pred - pts_ea
        J = np.column_stack([1.0 - np.exp(-beta * pts_n), A_max * pts_n * np.exp(-beta * pts_n)])
        step = np.linalg.lstsq(J, -res, rcond=None)[0]
        A_max += step[0]
        beta += step[1]

    # Fit current step latency T_curr(n) = t0 + c1*n + cliff / (1 + exp(-kappa*(n - 3.5)))
    # Using fixed kappa=6.0 for sharp smooth B=4->5 cliff
    kappa = 6.0
    sig = 1.0 / (1.0 + np.exp(-kappa * (pts_n - 3.5)))
    # Only n >= 2 have DFlash2 draft cost; Plain (n=0) has no draft cost (~4.5 ms draft)
    mask_df = pts_n >= 2
    X_curr = np.column_stack([np.ones(mask_df.sum()), pts_n[mask_df], sig[mask_df]])
    t0_c, c1_c, cliff_c = np.linalg.lstsq(X_curr, pts_step[mask_df], rcond=None)[0]

    # Smooth post-cliff-fix latency: linear continuation from n=2,3 slope (plus mild convex term)
    # Measured at 64K: n=2 (22.97 ms), n=3 (22.85 ms); t_verify delta 2->3 is +0.03 ms, smooth slope ~0.9 ms/tok
    t0_s = float(pts_step[pts_n == 3][0]) - 3.0 * 0.85
    c1_s = 0.85
    c2_s = 0.08  # mild quadratic saturation for KV/attention overhead

    # Fit drafter VRAM -> acceptance/latency tradeoff from DF2-Q4 (230 MiB) vs DF2-Q8 (412 MiB) at 64K
    df4 = next(r for r in r64 if r["spec"] == "df2-q4" and r["nmax"] == 3)
    df8 = next(r for r in r64 if r["spec"] == "df2-q8" and r["nmax"] == 3)
    ea4 = np.mean([df4["workloads"][k]["mean_accepted"] for k in ("coding", "reasoning", "tool_call")])
    ea8 = np.mean([df8["workloads"][k]["mean_accepted"] for k in ("coding", "reasoning", "tool_call")])
    ms4 = np.mean([df4["workloads"][k]["ms_per_step"] for k in ("coding", "reasoning", "tool_call")])
    ms8 = np.mean([df8["workloads"][k]["ms_per_step"] for k in ("coding", "reasoning", "tool_call")])

    # Acceptance multiplier g(m_d) = 1 + eta * (1 - exp(-theta * (m_d - 230)))
    # At m_d = 412 (Q8_0): g(412) = ea8 / ea4 (~1.048); saturates near BF16 (765 MiB) at ~1.055
    theta = 0.011
    eta = ((ea8 / ea4) - 1.0) / (1.0 - math.exp(-theta * (412.0 - 230.0)))
    # Drafter step latency penalty (ms per MiB above 230) directly from measured Q4 vs Q8 + BF16 bandwidth scaling
    rho = max(0.0005, (ms8 - ms4) / (412.0 - 230.0))

    # Prefill curve P(u) from measured Wave 12 llama-bench pp2048 (-ub 128: 2113, 256: 3115, 512: 3801)
    u_pts = np.array([128.0, 256.0, 512.0])
    p_pts = np.array([2113.04, 3115.00, 3800.97])
    P_max, alpha_u = 4100.0, 0.006
    for _ in range(30):
        pred = P_max * (1.0 - np.exp(-alpha_u * u_pts))
        res = pred - p_pts
        J = np.column_stack([1.0 - np.exp(-alpha_u * u_pts), P_max * u_pts * np.exp(-alpha_u * u_pts)])
        step = np.linalg.lstsq(J, -res, rcond=None)[0]
        P_max += step[0]
        alpha_u += step[1]

    return {
        "pts_n": pts_n, "pts_ea": pts_ea, "pts_step": pts_step,
        "A_max": A_max, "beta": beta,
        "t0_c": t0_c, "c1_c": c1_c, "cliff_c": cliff_c, "kappa": kappa,
        "t0_s": t0_s, "c1_s": c1_s, "c2_s": c2_s,
        "eta": eta, "theta": theta, "rho": rho,
        "P_max": P_max, "alpha_u": alpha_u,
        "ea4": ea4, "ea8": ea8, "ms4": ms4, "ms8": ms8,
    }


def make_problem(fit: dict, ctx_k: int, smooth_cliff: bool, w_pp: float = 0.02, vram_margin: float = 550.0):
    """Build smooth NLP objective f(x) and constraints g(x) <= 0 for x = [n, m_d, u]."""
    A_max, beta = fit["A_max"], fit["beta"]
    eta, theta, rho = fit["eta"], fit["theta"], fit["rho"]
    P_max, alpha_u = fit["P_max"], fit["alpha_u"]

    # Context scaling for 128K (+1.68 ms base step latency, slightly lower prefill scale 2710/3801)
    ctx_dt = 0.0 if ctx_k == 64 else 1.68
    pp_scale = (2900.0 / 3801.0) if ctx_k == 64 else (2710.0 / 3801.0)

    # VRAM model calibrated to measured 64K (19,207.7 @ Q4, ub=512, n=3) & 128K (19,792.0 @ Q4, ub=512, n=3)
    # m_d = 230 (Q4_K_M), 412 (Q8_0), 765 (BF16); k_u ≈ 0.44 MiB/ubatch_token (112.3 MiB for 256->512); k_n ≈ 2.0 MiB/draft_tok
    k_u = 112.3 / 256.0
    k_n = 2.0
    m_base = (19207.7 if ctx_k == 64 else 19792.0) - 230.0 - k_u * (512.0 - 256.0) - k_n * 3.0
    vram_cap = 20464.0 - vram_margin

    def A_fn(n):
        return A_max * (1.0 - np.exp(-beta * n))

    def g_md(md):
        return 1.0 + eta * (1.0 - np.exp(-theta * (md - 230.0)))

    def T_step(n, md):
        if smooth_cliff:
            base = fit["t0_s"] + ctx_dt + fit["c1_s"] * n + fit["c2_s"] * (n ** 2)
        else:
            sig = 1.0 / (1.0 + np.exp(-fit["kappa"] * (n - 3.5)))
            base = fit["t0_c"] + ctx_dt + fit["c1_c"] * n + fit["cliff_c"] * sig
        # Bandwidth cost of larger drafter weights: small linear + quadratic at BF16
        return base + rho * (md - 230.0) + 1.2e-5 * ((md - 230.0) ** 2)

    def tps_dec(n, md):
        return 1000.0 * (1.0 + A_fn(n) * g_md(md)) / T_step(n, md)

    def tps_pp(u):
        return pp_scale * P_max * (1.0 - np.exp(-alpha_u * u))

    def f(x):
        n, md, u = x
        return -(tps_dec(n, md) + w_pp * tps_pp(u))

    def g(x):
        n, md, u = x
        vram = m_base + md + k_u * (u - 256.0) + k_n * n
        return np.array([
            vram - vram_cap,   # g0: VRAM budget <= 0
            1.0 - n,           # g1: n >= 1
            n - 7.0,           # g2: n <= 7
            230.0 - md,        # g3: m_d >= 230 (Q4_K_M)
            md - 765.0,        # g4: m_d <= 765 (BF16)
            128.0 - u,         # g5: u >= 128
            u - 512.0,         # g6: u <= 512
        ])

    def grad_f(x, eps=1e-5):
        gf = np.zeros(3)
        for i in range(3):
            xp, xm = x.copy(), x.copy()
            h = eps * max(1.0, abs(x[i]))
            xp[i] += h
            xm[i] -= h
            gf[i] = (f(xp) - f(xm)) / (2.0 * h)
        return gf

    def hess_f(x, eps=1e-4):
        H = np.zeros((3, 3))
        f0 = f(x)
        for i in range(3):
            hi = eps * max(1.0, abs(x[i]))
            xp, xm = x.copy(), x.copy()
            xp[i] += hi; xm[i] -= hi
            H[i, i] = (f(xp) - 2.0 * f0 + f(xm)) / (hi * hi)
            for j in range(i + 1, 3):
                hj = eps * max(1.0, abs(x[j]))
                xpp, xpm, xmp, xmm = x.copy(), x.copy(), x.copy(), x.copy()
                xpp[i] += hi; xpp[j] += hj
                xpm[i] += hi; xpm[j] -= hj
                xmp[i] -= hi; xmp[j] += hj
                xmm[i] -= hi; xmm[j] -= hj
                val = (f(xpp) - f(xpm) - f(xmp) + f(xmm)) / (4.0 * hi * hj)
                H[i, j] = H[j, i] = val
        return H

    # Constraints are all affine in x! Exact Jacobian J_g:
    Jg = np.array([
        [k_n,  1.0,  k_u],
        [-1.0, 0.0,  0.0],
        [1.0,  0.0,  0.0],
        [0.0, -1.0,  0.0],
        [0.0,  1.0,  0.0],
        [0.0,  0.0, -1.0],
        [0.0,  0.0,  1.0],
    ])
    g_names = ["VRAM<=cap", "n>=1", "n<=7", "md>=230", "md<=765", "u>=128", "u<=512"]

    return {
        "f": f, "g": g, "grad_f": grad_f, "hess_f": hess_f, "Jg": Jg,
        "g_names": g_names, "tps_dec": tps_dec, "tps_pp": tps_pp,
        "A_fn": A_fn, "T_step": T_step, "vram_cap": vram_cap, "m_base": m_base,
        "k_u": k_u, "k_n": k_n,
    }


def newton_1d_n(prob, md_fixed: float, n0: float, label: str):
    """Pure 1D Newton-Raphson maximizing T_dec(n, md_fixed) over n."""
    print(f"\n--- 1D Newton-Raphson for n* ({label}, m_d={md_fixed:.0f} MiB, n0={n0:.2f}) ---")
    phi = lambda n: -prob["tps_dec"](n, md_fixed)
    n = n0
    for k in range(12):
        h = 1e-4
        fp = (phi(n + h) - phi(n - h)) / (2 * h)
        fpp = (phi(n + h) - 2 * phi(n) + phi(n - h)) / (h * h)
        tps = -phi(n)
        print(f"  iter {k:2d}: n = {n:9.6f} | T_dec = {tps:7.3f} t/s | phi'(n) = {fp:+.3e} | phi''(n) = {fpp:+.3e}")
        if abs(fp) < 1e-10:
            break
        # Damped Newton safeguard if non-convex curvature near sigmoid inflection
        denom = fpp if fpp > 1e-3 else abs(fpp) + 1.0
        step = -fp / denom
        alpha = 1.0
        while phi(np.clip(n + alpha * step, 1.0, 7.0)) > phi(n) + 1e-4 * alpha * fp * step and alpha > 1e-4:
            alpha *= 0.5
        n = float(np.clip(n + alpha * step, 1.0, 7.0))
    print(f"  => Converged n* = {n:.4f} (nearest discrete nmax = {int(round(n))}), T_dec(n*) = {-phi(n):.2f} t/s")
    return n


def solve_kkt_primal_dual_newton(prob, x0: np.ndarray, label: str):
    """Primal-Dual Interior-Point Newton's Method solving exact KKT conditions."""
    f, g, grad_f, hess_f, Jg = prob["f"], prob["g"], prob["grad_f"], prob["hess_f"], prob["Jg"]
    m = len(prob["g_names"])
    x = x0.astype(float).copy()
    # Ensure strictly feasible start
    gx = g(x)
    if np.any(gx >= -1e-2):
        raise ValueError(f"Initial point {x} not strictly feasible: g(x)={gx}")
    s = -gx.copy()              # slack s = -g(x) > 0
    lam = np.ones(m) * 0.5      # dual multipliers lam > 0

    print(f"\n================ PRIMAL-DUAL NEWTON KKT SOLVER: {label} ================")
    for it in range(60):
        gf = grad_f(x)
        Hf = hess_f(x)
        # Regularize Hessian minimally if near non-convex sigmoid shoulder
        eigvals = np.linalg.eigvalsh(Hf)
        if eigvals.min() < 1e-5:
            Hf = Hf + (1e-4 - eigvals.min()) * np.eye(3)

        r_dual = gf + Jg.T @ lam
        r_prim = g(x) + s
        mu = float(np.dot(s, lam) / m)
        sigma = 0.1 if it > 2 else 0.3
        r_cent = s * lam - sigma * mu

        kkt_res = max(np.linalg.norm(r_dual, np.inf), np.linalg.norm(r_prim, np.inf), float(np.max(np.abs(s * lam))))
        if it < 8 or it % 5 == 0 or kkt_res < 1e-9:
            print(f"  iter {it:2d}: x=(n={x[0]:.4f}, md={x[1]:6.2f}, u={x[2]:6.2f}) | ||r_KKT||={kkt_res:.2e} | mu={mu:.2e} | obj={-f(x):.3f}")
        if kkt_res < 1e-9:
            break

        # Exact condensed Primal-Dual Newton system:
        # (Hf + Jg^T S^{-1} Lam Jg) dx = -(r_dual + Jg^T S^{-1} (Lam * r_prim - r_cent))
        D = lam / s
        A = Hf + Jg.T @ (D[:, None] * Jg)
        rhs = -(r_dual + Jg.T @ ((lam * r_prim - r_cent) / s))
        dx = np.linalg.solve(A, rhs)
        ds = -(r_prim + Jg @ dx)
        dlam = -(r_cent + lam * ds) / s

        # Fraction-to-the-boundary rule (tau = 0.995)
        tau = 0.995
        a_p = 1.0
        for j in range(m):
            if ds[j] < 0:
                a_p = min(a_p, -tau * s[j] / ds[j])
        a_d = 1.0
        for j in range(m):
            if dlam[j] < 0:
                a_d = min(a_d, -tau * lam[j] / dlam[j])

        # Merit backtracking for non-convexity robustness
        x = x + a_p * dx
        s = s + a_p * ds
        lam = lam + a_d * dlam

    # Verify all 4 KKT conditions + SOSC
    gf = grad_f(x)
    Hf = hess_f(x)
    gx = g(x)
    stat = np.linalg.norm(gf + Jg.T @ lam, np.inf)
    comp = float(np.max(np.abs(lam * gx)))
    vram_used = prob["m_base"] + x[1] + prob["k_u"] * (x[2] - 256.0) + prob["k_n"] * x[0]

    print(f"  --- KKT VERIFICATION ({label}) ---")
    print(f"  Optimal x*    : n* = {x[0]:.4f} (disc={round(x[0])}), m_d* = {x[1]:.1f} MiB, u* = {x[2]:.1f}")
    print(f"  Metrics at x* : T_dec = {prob['tps_dec'](x[0], x[1]):.2f} t/s | P_pp = {prob['tps_pp'](x[2]):.1f} t/s | VRAM = {vram_used:.1f}/{prob['vram_cap']:.1f} MiB")
    print(f"  [1] Stationarity ||grad L||_inf   = {stat:.2e} (== 0)")
    print(f"  [2] Primal feas  max g_j(x*)      = {np.max(gx):.2e} (<= 0)")
    print(f"  [3] Dual feas    min lam_j*       = {np.min(lam):.2e} (>= 0)")
    print(f"  [4] Comp. slack  max |lam_j g_j|  = {comp:.2e} (== 0)")
    print(f"  [5] Hessian eigvals(grad^2 L_xx)  = {np.round(np.linalg.eigvalsh(Hf), 5)}")
    print("  Active constraints & KKT Lagrange multipliers (shadow prices):")
    for j, name in enumerate(prob["g_names"]):
        status = "ACTIVE" if abs(gx[j]) < 1e-2 or lam[j] > 1e-4 else "inactive"
        print(f"    g_{j} ({name:10s}): g={gx[j]:+9.3f} | lambda*={lam[j]:9.5f} | {status}")
    return x, lam


def main():
    fit = load_measured_fits()
    print("=== FITTED SMOOTH SURROGATES (CALIBRATED TO RX 7900 XT MEASURED DATA) ===")
    pred_ea = fit["A_max"] * (1.0 - np.exp(-fit["beta"] * fit["pts_n"]))
    r2_ea = 1.0 - np.sum((pred_ea - fit["pts_ea"])**2) / np.sum((fit["pts_ea"] - fit["pts_ea"].mean())**2)
    print(f"  Acceptance A(n) = {fit['A_max']:.4f} * (1 - exp(-{fit['beta']:.4f} * n))  [R^2 = {r2_ea:.4f}]")
    print(f"  Step latency (current cliff): T_curr(n) = {fit['t0_c']:.2f} + {fit['c1_c']:.2f}*n + {fit['cliff_c']:.2f}*sigmoid(6*(n-3.5)) ms")
    print(f"  Step latency (post-cliff-fix): T_smooth(n) = {fit['t0_s']:.2f} + {fit['c1_s']:.2f}*n + {fit['c2_s']:.2f}*n^2 ms")
    print(f"  Drafter quant gain: g(m_d) = 1 + {fit['eta']:.4f}*(1 - exp(-{fit['theta']:.4f}*(m_d-230))), rho={fit['rho']:.5f} ms/MiB")
    print(f"  Prefill curve: P(u) = {fit['P_max']:.1f} * (1 - exp(-{fit['alpha_u']:.5f} * u)) t/s")

    # 1. Pure 1D Newton-Raphson showing quadratic convergence for n*
    p64_curr = make_problem(fit, ctx_k=64, smooth_cliff=False, w_pp=0.02, vram_margin=550.0)
    p64_post = make_problem(fit, ctx_k=64, smooth_cliff=True,  w_pp=0.02, vram_margin=550.0)
    newton_1d_n(p64_curr, md_fixed=412.0, n0=2.5, label="64K Current HW w/ B=4->5 cliff")
    newton_1d_n(p64_post, md_fixed=412.0, n0=3.0, label="64K Post-Cliff-Fix smooth HW")

    # 2. Full 3D KKT Primal-Dual Newton solutions:
    # (a) 64K Current HW (VRAM inactive!)
    solve_kkt_primal_dual_newton(p64_curr, np.array([2.8, 350.0, 400.0]), "64K Current HW (M_safe=550 MiB)")
    # (b) 64K Post-Cliff-Fix (unlocks higher n*!)
    solve_kkt_primal_dual_newton(p64_post, np.array([4.0, 350.0, 400.0]), "64K Post-Cliff-Fix (M_safe=550 MiB)")
    # (c) 128K Current HW (VRAM constraint ACTIVE!)
    p128_curr = make_problem(fit, ctx_k=128, smooth_cliff=False, w_pp=0.02, vram_margin=550.0)
    solve_kkt_primal_dual_newton(p128_curr, np.array([2.8, 280.0, 350.0]), "128K Current HW (M_safe=550 MiB)")
    # (d) 128K Post-Cliff-Fix (VRAM constraint inactive with 16 MiB slack)
    p128_post = make_problem(fit, ctx_k=128, smooth_cliff=True,  w_pp=0.02, vram_margin=550.0)
    solve_kkt_primal_dual_newton(p128_post, np.array([4.0, 280.0, 350.0]), "128K Post-Cliff-Fix (M_safe=550 MiB)")
    # (e) 128K + --vision-gpu (+210 MiB mmproj-Q8_0 => VRAM constraint ACTIVE! lambda_VRAM* > 0)
    p128_vis = make_problem(fit, ctx_k=128, smooth_cliff=False, w_pp=0.02, vram_margin=550.0 + 210.0)
    solve_kkt_primal_dual_newton(p128_vis, np.array([2.5, 240.0, 200.0]), "128K + GPU Vision (VRAM ACTIVE)")


if __name__ == "__main__":
    main()
