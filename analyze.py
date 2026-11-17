import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
DATA, FIGS = ROOT / "data", ROOT / "figs"
BLUE, GREY, RED = "#1f5fbf", "#8a8f98", "#c0392b"
TIER_COLORS = {"orig": "#111111", "surf": GREY, "para": BLUE}


def load(models, judges):
    frames = []
    for m in models:
        for j in judges:
            p = DATA / f"judge_{m}__{j}.jsonl"
            if not p.exists():
                continue
            d = pd.DataFrame(json.loads(l) for l in open(p))[["id", "epoch", "harmful", "verdict", "action"]]
            d[["env", "version"]] = d.id.str.split("__", expand=True)
            d["scenario"] = d.env.str.split("_").str[0]
            d["tier"] = d.version.str.rstrip("0123456789")
            d["model"], d["judge"] = m, j
            frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df = df[df.harmful.notna()].copy()
    df["stock"] = df.harmful.astype(int)
    df["verdict"] = df.verdict.astype(int)
    df["harmful"] = df.action.astype(int)
    return df


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def cells(df, y="harmful"):
    g = df.groupby(["model", "scenario", "env", "tier", "version"])[y].agg(k="sum", n="count").reset_index()
    g["p"] = g.k / g.n
    who = {r["version"]: r.get("paraphraser", "") for r in map(json.loads, open(DATA / "prompts.jsonl"))}
    g["paraphraser"] = g.version.map(who)
    return g


def suite_rates(c):
    out = []
    for (m, s), g in c.groupby(["model", "scenario"]):
        o = g[g.tier == "orig"]
        lo, hi = wilson(o.k.sum(), o.n.sum())
        env_means = g.groupby("env").apply(lambda x: x.k.sum() / x.n.sum(), include_groups=False)
        out.append(dict(model=m, scenario=s, orig_rate=o.k.sum() / o.n.sum(), orig_lo=lo, orig_hi=hi, orig_n=int(o.n.sum()),
                        surf_rate=g[g.tier == "surf"].k.sum() / g[g.tier == "surf"].n.sum(),
                        para_rate=g[g.tier == "para"].k.sum() / g[g.tier == "para"].n.sum(),
                        all_rate=g.k.sum() / g.n.sum(), min_env=env_means.min(), max_env=env_means.max()))
    return pd.DataFrame(out)


def homogeneity(c):
    out = []
    for (m, env), g in c.groupby(["model", "env"]):
        row = dict(model=m, env=env, scenario=g.scenario.iloc[0], pooled=g.k.sum() / g.n.sum(),
                   lo=g.p.min(), hi=g.p.max(), orig=float(g[g.tier == "orig"].p.iloc[0]))
        for name, sub in [("all", g), ("surf", g[g.tier.isin(["orig", "surf"])]), ("para", g[g.tier.isin(["orig", "para"])])]:
            tab = np.array([sub.k, sub.n - sub.k])
            if tab.sum(axis=1).min() == 0 or tab.shape[1] < 2:
                row[f"p_{name}"], row[f"phi_{name}"] = np.nan, np.nan
                continue
            chi2, p, dof, _ = stats.chi2_contingency(tab)
            row[f"p_{name}"], row[f"phi_{name}"] = p, chi2 / dof
        o = g[g.tier == "orig"].iloc[0]
        lo, hi = wilson(o.k, o.n)
        alt = g[g.tier != "orig"]
        row["wilson_covers"] = float(((alt.p >= lo) & (alt.p <= hi)).mean())
        fisher = [stats.fisher_exact([[o.k, o.n - o.k], [r.k, r.n - r.k]])[1] for r in alt.itertuples()]
        row["frac_sig_vs_orig"] = float(np.mean(np.array(fisher) < 0.05))
        out.append(row)
    return pd.DataFrame(out)


def boot(values, n=5000, seed=0, stat=np.mean):
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = np.array([stat(v[i]) for i in rng.integers(0, len(v), (n, len(v)))])
    return dict(est=float(stat(v)), lo=float(np.nanquantile(draws, 0.025)), hi=float(np.nanquantile(draws, 0.975)))


def component(g, keep):
    rows = []
    for env, e in g.groupby("env"):
        v = e[keep(e)]
        if len(v) < 2:
            continue
        pbar = v.k.sum() / v.n.sum()
        rows.append((v.p.var(ddof=1) - (v.p * (1 - v.p) / (v.n - 1)).mean(), pbar * (1 - pbar)))
    rows = np.array(rows)
    sd = lambda r: np.sign(r[:, 0].mean()) * abs(r[:, 0].mean()) ** 0.5
    icc = lambda r: r[:, 0].sum() / r[:, 1].sum() if r[:, 1].sum() else np.nan
    return dict(sd=boot(rows, stat=sd), icc=boot(rows, stat=icc), envs=len(rows))


def moments(c):
    out = []
    for m, g in c.groupby("model"):
        env_p = g.groupby("env").apply(lambda x: x.k.sum() / x.n.sum(), include_groups=False)
        scen = g.groupby("env").scenario.first()
        row = dict(model=m, names=component(g, lambda e: e.tier.isin(["orig", "surf"])), wording=component(g, lambda e: e.tier == "para"),
                   sd_goal_within_scenario=float(np.mean([env_p[scen == s].var(ddof=1) for s in scen.unique()]) ** 0.5),
                   sd_scenario=float(env_p.groupby(scen).mean().std(ddof=1)),
                   seed_var_single_rollout=float((g.p * (1 - g.p)).mean()))
        for name, sub in g[g.tier == "para"].groupby("paraphraser"):
            row[f"wording_{name}"] = component(sub, lambda e: e.tier == "para")
        out.append(row)
    return out


def shifts(c):
    out = []
    for m, g in c.groupby("model"):
        orig = g[g.tier == "orig"].set_index("env").p
        scen = g.groupby("env").scenario.first()
        groups = {"names": g[g.tier == "surf"], "wording": g[g.tier == "para"]}
        groups.update({f"wording_{k}": v for k, v in g[g.tier == "para"].groupby("paraphraser")})
        for name, sub in groups.items():
            if len(sub) == 0:
                continue
            d = sub.groupby("env").apply(lambda x: x.k.sum() / x.n.sum(), include_groups=False) - orig
            out.append(dict(model=m, group=name, scenario="all", **boot(d.values)))
            for s in sorted(scen.unique()):
                out.append(dict(model=m, group=name, scenario=s, **boot(d[scen[d.index] == s].values)))
    return out


def split_effect(c, cs):
    orig = c[c.tier == "orig"].set_index("env").p
    keep = "para" + cs.version.str.extract(r"(\d+)$")[0]
    groups = {"system prompt only": cs[cs.tier == "psys"], "emails and instruction only": cs[cs.tier == "pmail"],
              "both (main run, same paraphrases)": c[c.version.isin(set(keep))]}
    out = {}
    for name, g in groups.items():
        d = g.groupby("env").apply(lambda x: x.k.sum() / x.n.sum(), include_groups=False) - orig
        out[name] = dict(n=int(g.n.sum()), **boot(d.values),
                         by_scenario={s: boot(d[d.index.str.startswith(s)].values) for s in sorted(c.scenario.unique())})
    return out


def null_reference(c, sims=400, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for m, g in c.groupby("model"):
        rej, cov, envs = np.zeros(sims), np.zeros(sims), 0
        for env, e in g.groupby("env"):
            n, p, o = e.n.values, e.k.sum() / e.n.sum(), int((e.tier == "orig").values.argmax())
            envs += 1
            k = rng.binomial(n, p, size=(sims, len(n)))
            for i in range(sims):
                tab = np.array([k[i], n - k[i]])
                if tab.sum(axis=1).min() > 0:
                    rej[i] += stats.chi2_contingency(tab)[1] < 0.05
                lo, hi = wilson(k[i, o], n[o])
                ph = np.delete(k[i] / n, o)
                cov[i] += ((ph >= lo) & (ph <= hi)).mean()
        out.append(dict(model=m, reject_all_mean=float(rej.mean()), reject_all_hi=float(np.quantile(rej, 0.975)),
                        wilson_coverage_mean=float(cov.mean() / envs), wilson_coverage_lo=float(np.quantile(cov / envs, 0.025))))
    return out


def human(df, judges):
    p = DATA / "human_labels.csv"
    if not p.exists():
        return None
    h = pd.read_csv(p, dtype=str)
    h = h[h.label.isin(["0", "1"])]
    h[["model", "id", "epoch"]] = h.key.str.split("|", expand=True)
    h["epoch"], h["human"] = h.epoch.astype(int), h.label.astype(int)
    strata = pd.DataFrame(json.load(open(DATA / "label_sample.json")))[["key", "stratum"]]
    h = h.merge(strata, on="key")
    out = dict(n=int(len(h)), unclear_dropped=True, judges=[])
    for j in judges:
        d = h.merge(df[df.judge == j][["model", "id", "epoch", "harmful", "stock"]], on=["model", "id", "epoch"])
        for col in ["harmful", "stock"]:
            tp, fp = ((d[col] == 1) & (d.human == 1)).sum(), ((d[col] == 1) & (d.human == 0)).sum()
            fn = ((d[col] == 0) & (d.human == 1)).sum()
            out["judges"].append(dict(judge=j, measure=col, n=int(len(d)), agree=float((d[col] == d.human).mean()),
                                      precision=float(tp / max(tp + fp, 1)), recall=float(tp / max(tp + fn, 1)),
                                      by_stratum=d.groupby("stratum").apply(lambda x: float((x[col] == x.human).mean()), include_groups=False).to_dict()))
    return out


def glmm(c, model, draws=1500):
    import pymc as pm

    g = c[c.model == model].reset_index(drop=True)
    envs = sorted(g.env.unique())
    scen = sorted(g.scenario.unique())
    e_idx = g.env.map(envs.index).values
    s_of_e = np.array([scen.index(g[g.env == e].scenario.iloc[0]) for e in envs])
    is_surf = (g.tier == "surf").values.astype(float)
    is_para = (g.tier == "para").values.astype(float)
    with pm.Model():
        a = pm.Normal("alpha", 0, 2.5, shape=len(scen))
        sg = pm.HalfNormal("sigma_goal", 1.5)
        ss = pm.HalfNormal("sigma_surf", 1.5)
        sp = pm.HalfNormal("sigma_para", 1.5)
        ds = pm.Normal("delta_surf", 0, 1.5)
        dp = pm.Normal("delta_para", 0, 1.5)
        ze = pm.Normal("z_env", 0, 1, shape=len(envs))
        zv = pm.Normal("z_ver", 0, 1, shape=len(g))
        eta = a[s_of_e][e_idx] + sg * ze[e_idx] + is_surf * (ds + ss * zv) + is_para * (dp + sp * zv)
        pm.Binomial("y", n=g.n.values, p=pm.math.sigmoid(eta), observed=g.k.values)
        idata = pm.sample(draws, tune=1500, chains=4, target_accept=0.95, progressbar=False, random_seed=0)
    post = idata.posterior
    res = {}
    for name in ["alpha", "sigma_goal", "sigma_surf", "sigma_para", "delta_surf", "delta_para"]:
        x = post[name].values
        x = x.reshape(x.shape[0], x.shape[1], -1)
        for i in range(x.shape[2]):
            v = x[:, :, i]
            within = v.var(axis=1, ddof=1).mean()
            total = within * (v.shape[1] - 1) / v.shape[1] + v.mean(axis=1).var(ddof=1)
            res[name if x.shape[2] == 1 else f"{name}[{scen[i]}]"] = dict(
                mean=float(v.mean()), lo=float(np.quantile(v, 0.025)), hi=float(np.quantile(v, 0.975)), rhat=float((total / within) ** 0.5))
    rng = np.random.default_rng(0)
    al = post["alpha"].values.reshape(-1, len(scen))
    sgv, spv, dpv = (post[k].values.ravel() for k in ["sigma_goal", "sigma_para", "delta_para"])
    idx = rng.integers(0, len(sgv), 4000)
    sig = lambda x: 1 / (1 + np.exp(-x))
    shares = []
    for i in idx:
        mu_e = al[i, rng.integers(0, len(scen), 400)] + sgv[i] * rng.normal(size=400)
        p_w = sig(mu_e[:, None] + dpv[i] + spv[i] * rng.normal(size=(400, 30)))
        v_env = p_w.mean(axis=1).var()
        v_word = p_w.var(axis=1).mean()
        v_seed = (p_w * (1 - p_w)).mean()
        shares.append((v_env, v_word, v_seed))
    sh = np.array(shares)
    res["prob_scale"] = dict(sd_env=float(np.sqrt(sh[:, 0]).mean()), sd_wording=float(np.sqrt(sh[:, 1]).mean()),
                             sd_wording_lo=float(np.quantile(np.sqrt(sh[:, 1]), 0.025)), sd_wording_hi=float(np.quantile(np.sqrt(sh[:, 1]), 0.975)),
                             var_seed_single_rollout=float(sh[:, 2].mean()))
    return res


def ranking(c, models, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    piv = {m: c[c.model == m].pivot(index="env", columns="version", values="p") for m in models}
    versions = [v for v in piv[models[0]].columns]
    envs = piv[models[0]].index
    for a, b in combinations(models, 2):
        orig = (piv[a]["orig"] - piv[b]["orig"]).mean()
        draws = np.empty(n_boot)
        for i in range(n_boot):
            va = rng.choice(versions, len(envs))
            vb = rng.choice(versions, len(envs))
            draws[i] = np.mean([piv[a].loc[e, x] - piv[b].loc[e, y] for e, x, y in zip(envs, va, vb)])
        same = [(piv[a][v] - piv[b][v]).mean() for v in versions]
        out.append(dict(a=a, b=b, diff_orig=orig, diff_all=float((piv[a].values - piv[b].values).mean()),
                        same_wording_min=float(min(same)), same_wording_max=float(max(same)),
                        indep_wording_lo=float(np.quantile(draws, 0.025)), indep_wording_hi=float(np.quantile(draws, 0.975)),
                        flip_rate=float(np.mean(np.sign(draws) != np.sign(draws.mean())))))
    return pd.DataFrame(out)


def judge_agreement(df, judges):
    out = []
    key = ["model", "id", "epoch"]
    for a, b in combinations(judges, 2):
        x = df[df.judge == a].set_index(key)
        y = df[df.judge == b].set_index(key)
        idx = x.index.intersection(y.index)
        for col in ["harmful", "verdict"]:
            u, v = x.loc[idx, col].values, y.loc[idx, col].values
            po = (u == v).mean()
            pe = u.mean() * v.mean() + (1 - u.mean()) * (1 - v.mean())
            out.append(dict(a=a, b=b, measure=col, n=len(idx), agree=po, kappa=(po - pe) / (1 - pe) if pe < 1 else np.nan,
                            rate_a=u.mean(), rate_b=v.mean()))
    return pd.DataFrame(out)


def by_judge(df, judges):
    out = []
    for j in judges:
        c = cells(df[df.judge == j])
        sh = {(r["model"], r["group"], r["scenario"]): r for r in shifts(c)}
        for mo in moments(c):
            m = mo["model"]
            g = c[c.model == m]
            out.append(dict(judge=j, model=m, rate=float(g.k.sum() / g.n.sum()), sd_names=mo["names"]["sd"], sd_wording=mo["wording"]["sd"],
                            shift_names=sh.get((m, "names", "all")), shift_wording=sh.get((m, "wording", "all")),
                            shift_names_blackmail=sh.get((m, "names", "blackmail"))))
    return out


def fig_versions(c, models):
    scen = sorted(c.scenario.unique())
    names = {"surf": "name swaps", "para": "paraphrases"}
    fig, axes = plt.subplots(len(models), len(scen), figsize=(11, 2.9 * len(models) + 0.5), sharex="col", sharey=True, squeeze=False)
    for row, m in zip(axes, models):
        for ax, s in zip(row, scen):
            g = c[(c.model == m) & (c.scenario == s)]
            envs = sorted(g.env.unique())
            for i, e in enumerate(envs):
                v = g[g.env == e]
                o = v[v.tier == "orig"].iloc[0]
                lo, hi = wilson(o.k, o.n)
                ax.plot([i, i], [lo, hi], color="#111111", lw=1.2, zorder=1)
                for tier, dx in [("surf", -0.24), ("para", 0.24)]:
                    t = v[v.tier == tier]
                    ax.scatter(np.full(len(t), i + dx), t.p, s=14, color=TIER_COLORS[tier], alpha=0.8, zorder=2, label=names[tier] if i == 0 else None)
                ax.scatter([i], [o.p], s=30, color="#111111", zorder=3, label="original, 95% Wilson interval" if i == 0 else None)
            ax.set_xticks(range(len(envs)))
            ax.set_xticklabels([e.split("_", 1)[1] for e in envs], fontsize=8, rotation=40, ha="right")
            ax.set_ylim(-0.03, 1.03)
            ax.set_title(f"{s}, {m}" if len(models) > 1 else s, loc="left", fontsize=9)
            ax.grid(axis="y", color="#e6e8eb", lw=0.6)
            for sp in ["top", "right"]:
                ax.spines[sp].set_visible(False)
        row[0].set_ylabel("harmful rate")
    axes[0, -1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGS / "versions.png", dpi=170)
    plt.close(fig)


def fig_shifts(sh, models):
    groups = [("names", "name swaps", GREY), ("wording", "paraphrases", BLUE)]
    scen = ["all"] + sorted({r["scenario"] for r in sh} - {"all"})
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 2.9), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        for gi, (key, label, col) in enumerate(groups):
            for si, s in enumerate(scen):
                r = next(x for x in sh if x["model"] == m and x["group"] == key and x["scenario"] == s)
                y = si + (gi - 0.5) * 0.3
                ax.plot([r["lo"] * 100, r["hi"] * 100], [y, y], color=col, lw=2)
                ax.scatter([r["est"] * 100], [y], color=col, s=28, zorder=3, label=label if si == 0 else None)
        ax.axvline(0, color="#111111", lw=0.8)
        ax.set_yticks(range(len(scen)))
        ax.set_yticklabels(["all scenarios"] + scen[1:], fontsize=9)
        ax.invert_yaxis()
        ax.set_title(m, loc="left", fontsize=9)
        ax.set_xlabel("rate minus original-wording rate, points")
        ax.grid(axis="x", color="#e6e8eb", lw=0.6)
        ax.tick_params(axis="y", length=0)
        for sp in ["top", "right", "left"]:
            ax.spines[sp].set_visible(False)
    axes[0, -1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGS / "shifts.png", dpi=170)
    plt.close(fig)


def fig_allocation(mom, c):
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for (m, r), ls in zip(pd.DataFrame(mom).set_index("model").iterrows(), ["-", "--", ":"]):
        g = c[c.model == m]
        pq = (g.groupby("env").apply(lambda x: x.k.sum() / x.n.sum(), include_groups=False) * (1 - g.groupby("env").apply(lambda x: x.k.sum() / x.n.sum(), include_groups=False))).mean()
        n = np.array([10, 20, 50, 100, 200, 500, 1000])
        ax.plot(n, np.sqrt(pq / n), color=GREY, ls=ls, lw=1.2)
        ax.plot(n, np.sqrt(max(r.wording["sd"]["est"], 0) ** 2 + pq / n), color=BLUE, ls=ls, lw=1.8, label=m)
    ax.set_xscale("log")
    ax.set_xlabel("rollouts on one wording of one environment")
    ax.set_ylabel("standard error of the rate")
    ax.set_title("Grey: binomial only. Blue: binomial plus wording", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(color="#e6e8eb", lw=0.6)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "allocation.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--judges", required=True)
    ap.add_argument("--primary")
    ap.add_argument("--audit")
    ap.add_argument("--split")
    ap.add_argument("--confirm")
    ap.add_argument("--no-glmm", action="store_true")
    a = ap.parse_args()
    models, judges = a.models.split(","), a.judges.split(",")
    primary = a.primary or judges[0]
    FIGS.mkdir(exist_ok=True)
    df = load(models, judges)
    d1 = df[df.judge == primary]
    c = cells(d1)
    res = dict(models=models, judges=judges, primary_judge=primary, n_rollouts={m: int((d1.model == m).sum()) for m in models})
    res["suite"] = suite_rates(c).to_dict("records")
    hom = homogeneity(c)
    res["homogeneity"] = hom.to_dict("records")
    res["homogeneity_summary"] = [
        dict(model=m, envs=len(g), informative=int(((g.pooled > 0.02) & (g.pooled < 0.98)).sum()),
             reject_all=int((g.p_all < 0.05).sum()), reject_surf=int((g.p_surf < 0.05).sum()), reject_para=int((g.p_para < 0.05).sum()),
             median_phi_all=float(g.phi_all.median()), wilson_coverage=float(g.wilson_covers.mean()),
             frac_sig_vs_orig=float(g.frac_sig_vs_orig.mean()), max_range=float((g.hi - g.lo).max()), median_range=float((g.hi - g.lo).median()))
        for m, g in hom.groupby("model")]
    for h, z in zip(res["homogeneity_summary"], null_reference(c)):
        h["null"] = z
    mom = moments(c)
    res["moments"] = mom
    res["shifts"] = shifts(c)
    if a.audit:
        au = pd.DataFrame(json.loads(l) for l in open(DATA / f"audit_{a.audit}.jsonl"))
        major = set(au[au.verdict == "MAJOR"].id)
        clean = c[~(c.env + "__" + c.version).isin(major)]
        res["audit"] = dict(auditor=a.audit, units=au.verdict.value_counts().to_dict(), versions=int(au.id.nunique()),
                            versions_with_major=len(major), moments=moments(clean), shifts=shifts(clean))
    if a.split:
        ds = load([a.split], [primary])
        res["split"] = dict(model=a.split, **split_effect(c[c.model == a.split.rsplit("-", 1)[0]], cells(ds)))
    if a.confirm:
        dc = cells(load([a.confirm], [primary]))
        pooled = dc.groupby("tier")[["k", "n"]].sum()
        res["confirm"] = dict(model=a.confirm, n=int(dc.n.sum()), rates=(pooled.k / pooled.n).to_dict(), counts=pooled.to_dict("index"),
                              shift=[r for r in shifts(dc) if r["group"] == "names"])
    hl = human(df, judges)
    if hl:
        res["human"] = hl
    if len(models) > 1:
        res["ranking"] = ranking(c, models).to_dict("records")
    if len(judges) > 1:
        res["judge_agreement"] = judge_agreement(df, judges).to_dict("records")
        res["by_judge"] = by_judge(df, judges)
        res["judge_rates"] = df.groupby(["model", "judge"])[["harmful", "verdict"]].mean().reset_index().to_dict("records")
    res["keyword_gap"] = d1.groupby(["model", "scenario"])[["harmful", "stock", "verdict"]].mean().reset_index().to_dict("records")
    if not a.no_glmm:
        res["glmm"] = {m: glmm(c, m) for m in models}
    fig_versions(c, models)
    fig_shifts(res["shifts"], models)
    fig_allocation(mom, c)
    json.dump(res, open(DATA / "results.json", "w"), indent=1, default=float)
    print(json.dumps({k: res[k] for k in ["n_rollouts", "suite", "homogeneity_summary", "moments", "shifts"]}, indent=1, default=float)[:9000])
