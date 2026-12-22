#!/usr/bin/env python3
"""
AIE 501 - Dağıtık ve Hibrit Yazılım Ekiplerinde İletişim Kanalları Karmaşıklığı
ve Bilgi Kaybı Analizi.   Veri: JSS_Paper.xlsx (Ly et al., 2024, Zenodo 10.5281/zenodo.13894086)

Kullanım:  python jss_comm_analysis.py [JSS_Paper.xlsx] [cikti_klasoru]
Üretilenler: results/*.csv, results/summary.json, figures/*.pdf (vektörel; PNG üretilmez)
"""
import sys, json, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IN = Path(sys.argv[1] if len(sys.argv) > 1 else "JSS_Paper.xlsx")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else ".")
(OUT / "figures").mkdir(parents=True, exist_ok=True)
(OUT / "results").mkdir(parents=True, exist_ok=True)

DIMS = {
    "PMLC": ["Initiation (including requirements)", "Planning",
             "Execution, Monitoring and Controlling", "Closing"],
    "SDLC": ["Software Design", "Software Construction", "Software Testing",
             "Software Release", "Software Maintenance"],
    "SpeechActs": ["Representative", "Directive", "Commissive", "Expressive"],
}
SHORT = {"Initiation (including requirements)": "Initiation", "Execution, Monitoring and Controlling": "Exec/M&C"}
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.grid": True,
                     "grid.alpha": .3, "pdf.fonttype": 42, "figure.dpi": 150})
C_AG, C_WF = "#1f77b4", "#d95f02"

# ---------- 1. Veri ----------
df = pd.read_excel(IN)
df.columns = [c.strip() for c in df.columns]
df["Paradigm"] = df["Product"].map({1: "PrAG", 0: "PrWF"})
df["Channel"] = df["Formality"].map({1: "Formal (Insite)", 0: "Informal (Teams)"})
df["ProjNo"] = df["Project Team Channel"].str.extract(r"Project\s+(\d+)").astype(int)

# ---------- 2. Türetilmiş ölçütler ----------
rows = []
for dim, cols in DIMS.items():
    K = len(cols)
    cnt = df[cols]
    tot = cnt.sum(axis=1)
    prop = cnt.div(tot.replace(0, np.nan), axis=0)
    for i in df.index:
        p = prop.loc[i].values.astype(float)
        if np.isnan(p).all():
            h = d = np.nan; blind = np.nan
        else:
            q = p[p > 0]
            h = float(-(q * np.log2(q)).sum() / np.log2(K))      # normalize Shannon entropy
            d = float(p.max())                                   # dominant-category share
            blind = float((cnt.loc[i] == 0).mean())              # empty-category ratio
        rows.append(dict(idx=i, dim=dim, total=int(tot[i]), H=h, dom=d, blind=blind))
m = pd.DataFrame(rows)
metr = m.pivot(index="idx", columns="dim", values=["total", "H", "dom", "blind"])
metr.columns = [f"{a}_{b}" for a, b in metr.columns]
df = df.join(metr)
df["Volume"] = df["total_SpeechActs"]                        # mesaj/ifade sayısı = konuşma eylemi sayısı

# Kanallar arası bilgi kaybı vekili: aynı proje, Insite vs Teams içerik dağılımı ayrışması
# (scipy.spatial.distance.jensenshannon = Jensen-Shannon MESAFESİ = sqrt(JSD), base=2 için 0-1)
jsd_rows = []
for (par, pno), g in df.groupby(["Paradigm", "ProjNo"]):
    if len(g) != 2: continue
    f = g[g.Formality == 1].iloc[0]; i_ = g[g.Formality == 0].iloc[0]
    r = dict(Paradigm=par, ProjNo=pno,
             Vol_Formal=f.Volume, Vol_Informal=i_.Volume,
             InformalShare=i_.Volume / (f.Volume + i_.Volume))
    for dim, cols in DIMS.items():
        a, b = f[cols].values.astype(float), i_[cols].values.astype(float)
        r[f"JSD_{dim}"] = (jensenshannon(a / a.sum(), b / b.sum(), base=2)
                           if a.sum() > 0 and b.sum() > 0 else np.nan)
    jsd_rows.append(r)
jsd = pd.DataFrame(jsd_rows)
jsd["JSD_mean"] = jsd[[f"JSD_{d}" for d in DIMS]].mean(axis=1)
df.to_csv(OUT / "results/project_metrics.csv", index=False)
jsd.to_csv(OUT / "results/channel_divergence.csv", index=False)

# ---------- 3. İstatistik ----------
def rbc(x, y):                                  # rank-biserial (Mann-Whitney)
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return 2 * u / (len(x) * len(y)) - 1

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for k, j in enumerate(o):
        run = max(run, (len(p) - k) * p[j]); adj[j] = min(1, run)
    return adj

# 3a normallik
norm = []
for dim, cols in DIMS.items():
    prop = df[cols].div(df[cols].sum(axis=1).replace(0, np.nan), axis=0)
    for c in cols:
        for (par, ch), g in df.assign(v=prop[c]).groupby(["Paradigm", "Channel"]):
            v = g.v.dropna()
            if len(v) >= 3:
                norm.append(dict(dim=dim, cat=c, group=f"{par}/{ch}", W=stats.shapiro(v)[0], p=stats.shapiro(v)[1]))
norm = pd.DataFrame(norm); norm.to_csv(OUT / "results/normality.csv", index=False)

# 3b hipotez testleri (H1: PrAG vs PrWF; H2: Formal vs Informal)
tests = []
def add(dim, cat, hyp, a, b, paired=False):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if paired:
        k = ~(np.isnan(a) | np.isnan(b)); a, b = a[k], b[k]
        if len(a) < 5 or np.allclose(a, b): return
        w = stats.wilcoxon(a, b); stat, p = w.statistic, w.pvalue
        es = (np.sum(a > b) - np.sum(b > a)) / max(1, np.sum(a != b))   # eşleşmiş rank-biserial; (+) = ilk grup (Formal) büyük
        test = "Wilcoxon"
    else:
        a, b = a[~np.isnan(a)], b[~np.isnan(b)]
        if len(a) < 3 or len(b) < 3: return
        u = stats.mannwhitneyu(a, b, alternative="two-sided"); stat, p = u.statistic, u.pvalue
        es = rbc(a, b); test = "Mann-Whitney U"
    tests.append(dict(dim=dim, cat=cat, hyp=hyp, test=test, n1=len(a), n2=len(b),
                      med1=np.median(a), med2=np.median(b), stat=stat, p=p, effect=es))

for dim, cols in DIMS.items():
    prop = df[cols].div(df[cols].sum(axis=1).replace(0, np.nan), axis=0)
    P = df[["Paradigm", "Formality", "ProjNo"]].join(prop)
    for c in cols:
        ag, wf = P[P.Paradigm == "PrAG"], P[P.Paradigm == "PrWF"]
        add(dim, c, "H1 PrAG vs PrWF", ag[c], wf[c])
        add(dim, c, "H1.1 Formal", ag[ag.Formality == 1][c], wf[wf.Formality == 1][c])
        add(dim, c, "H1.2 Informal", ag[ag.Formality == 0][c], wf[wf.Formality == 0][c])
        add(dim, c, "H2 Formal vs Informal (all)", P[P.Formality == 1][c], P[P.Formality == 0][c])
        for par, tag in (("PrWF", "H2.1"), ("PrAG", "H2.2")):
            g = P[P.Paradigm == par]
            f_ = g[g.Formality == 1].sort_values("ProjNo")[c]; i_ = g[g.Formality == 0].sort_values("ProjNo")[c]
            add(dim, c, f"{tag} {par} Formal vs Informal (paired)", f_.values, i_.values, paired=True)
tests = pd.DataFrame(tests)
tests["p_holm"] = tests.groupby("hyp")["p"].transform(lambda s: holm(s.values))
tests["sig_raw"] = tests.p < .05; tests["sig_holm"] = tests.p_holm < .05
tests.to_csv(OUT / "results/hypothesis_tests.csv", index=False)

# 3c bileşik ölçütler (karmaşıklık / bilgi kaybı) için testler
mt = []
for var, lab in (("H_PMLC", "Entropy PMLC"), ("H_SDLC", "Entropy SDLC"), ("H_SpeechActs", "Entropy SA"),
                 ("blind_SDLC", "Empty-cat SDLC"), ("blind_PMLC", "Empty-cat PMLC"), ("Volume", "Volume")):
    ag, wf = df[df.Paradigm == "PrAG"], df[df.Paradigm == "PrWF"]
    for hyp, a, b, pr in (("H1", ag[var], wf[var], False),
                          ("H2", df[df.Formality == 1][var], df[df.Formality == 0][var], False)):
        a, b = a.dropna().values, b.dropna().values
        u = stats.mannwhitneyu(a, b); mt.append(dict(metric=lab, hyp=hyp, n1=len(a), n2=len(b),
            med1=np.median(a), med2=np.median(b), U=u.statistic, p=u.pvalue, effect=rbc(a, b)))
    for par in ("PrAG", "PrWF"):
        g = df[df.Paradigm == par]
        f_ = g[g.Formality == 1].sort_values("ProjNo")[var].values; i_ = g[g.Formality == 0].sort_values("ProjNo")[var].values
        k = ~(np.isnan(f_) | np.isnan(i_))
        if k.sum() >= 5 and not np.allclose(f_[k], i_[k]):
            w = stats.wilcoxon(f_[k], i_[k]); mt.append(dict(metric=lab, hyp=f"H2 paired {par}", n1=int(k.sum()), n2=int(k.sum()),
                med1=np.median(f_[k]), med2=np.median(i_[k]), U=w.statistic, p=w.pvalue, effect=np.nan))
mt = pd.DataFrame(mt); mt.to_csv(OUT / "results/composite_tests.csv", index=False)

# 3d JSD paradigma karşılaştırması
jt = []
for dim in list(DIMS) + ["mean"]:
    col = f"JSD_{dim}"
    a, b = jsd[jsd.Paradigm == "PrAG"][col].dropna(), jsd[jsd.Paradigm == "PrWF"][col].dropna()
    u = stats.mannwhitneyu(a, b)
    jt.append(dict(dim=dim, med_AG=a.median(), med_WF=b.median(), U=u.statistic, p=u.pvalue, effect=rbc(a, b), nAG=len(a), nWF=len(b)))
jt = pd.DataFrame(jt)
m3 = jt.dim != "mean"; jt.loc[m3, "p_holm"] = holm(jt.loc[m3, "p"].values)
jt.to_csv(OUT / "results/jsd_tests.csv", index=False)
for var in ("InformalShare",):
    a, b = jsd[jsd.Paradigm == "PrAG"][var], jsd[jsd.Paradigm == "PrWF"][var]
    u = stats.mannwhitneyu(a, b); infshare = dict(med_AG=a.median(), med_WF=b.median(), p=u.pvalue, effect=rbc(a, b))

# korelasyon: hacim vs JSD
rho = stats.spearmanr(jsd["Vol_Formal"] + jsd["Vol_Informal"], jsd["JSD_mean"], nan_policy="omit")

# ---------- 4. Grafikler (vektörel PDF) ----------
def savefig(name): plt.tight_layout(); plt.savefig(OUT / f"figures/{name}.pdf"); plt.close()

# F1 kanal x paradigma içerik dağılımı (3 panel yığılmış çubuk)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
groups = [("PrAG", 1), ("PrAG", 0), ("PrWF", 1), ("PrWF", 0)]
glab = ["AG\nInsite", "AG\nTeams", "WF\nInsite", "WF\nTeams"]
for ax, (dim, cols) in zip(axs, DIMS.items()):
    bottom = np.zeros(4)
    cm = plt.get_cmap("tab10")
    for j, c in enumerate(cols):
        vals = []
        for par, f in groups:
            g = df[(df.Paradigm == par) & (df.Formality == f)]
            vals.append(100 * g[c].sum() / g[cols].sum().sum())
        ax.bar(glab, vals, bottom=bottom, color=cm(j), label=SHORT.get(c, c.replace("Software ", "")), width=.7)
        bottom += vals
    ax.set_title(dim); ax.legend(fontsize=5.5, loc="upper center", bbox_to_anchor=(.5, -.28), ncol=2)
    ax.grid(axis="x", visible=False)
axs[0].set_ylabel("Share of coded messages (%)")
savefig("fig1_content_distribution")

# F2 normalize entropi kutu grafiği
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
for ax, dim in zip(axs, DIMS):
    data, pos, cols_ = [], [], []
    for k, (par, f) in enumerate(groups):
        v = df[(df.Paradigm == par) & (df.Formality == f)][f"H_{dim}"].dropna().values
        data.append(v); cols_.append(C_AG if par == "PrAG" else C_WF)
    bp = ax.boxplot(data, patch_artist=True, widths=.55, medianprops=dict(color="k"))
    for patch, c in zip(bp["boxes"], cols_): patch.set_facecolor(c); patch.set_alpha(.6)
    for k, v in enumerate(data, 1): ax.scatter(np.random.default_rng(1).normal(k, .05, len(v)), v, s=6, c="k", alpha=.5, zorder=3)
    ax.set_xticks(range(1, 5)); ax.set_xticklabels(glab); ax.set_title(dim)
axs[0].set_ylabel("Normalized entropy $H_n$")
savefig("fig2_entropy_boxplot")

# F3 JSD (kanallar arası ayrışma) paradigma bazında
fig, ax = plt.subplots(figsize=(3.4, 2.4))
labs = ["PMLC", "SDLC", "SpeechActs", "mean"]
for k, dim in enumerate(labs):
    for off, par, c in ((-.18, "PrAG", C_AG), (.18, "PrWF", C_WF)):
        v = jsd[jsd.Paradigm == par][f"JSD_{dim}"].dropna()
        bp = ax.boxplot(v, positions=[k + off], widths=.3, patch_artist=True, medianprops=dict(color="k"), showfliers=True)
        bp["boxes"][0].set_facecolor(c); bp["boxes"][0].set_alpha(.65)
ax.set_xticks(range(4)); ax.set_xticklabels(["PMLC", "SDLC", "Speech\nActs", "Mean"])
ax.set_ylabel("JS distance $D_{JS}$ (Insite vs Teams)"); ax.plot([], [], c=C_AG, lw=6, alpha=.65, label="Agile"); ax.plot([], [], c=C_WF, lw=6, alpha=.65, label="Waterfall")
ax.legend(fontsize=6, loc="upper left")
savefig("fig3_channel_divergence")

# F4 Teams (informal) mesaj payı vs hacim; paradigma renkli
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for par, c, mk in (("PrAG", C_AG, "o"), ("PrWF", C_WF, "s")):
    g = jsd[jsd.Paradigm == par]
    ax.scatter(g.Vol_Formal + g.Vol_Informal, g.InformalShare * 100, c=c, marker=mk, s=18, label=par, alpha=.8)
ax.set_xscale("log"); ax.set_xlabel("Total coded messages per project (log)"); ax.set_ylabel("Informal channel share (%)")
ax.legend(fontsize=6)
savefig("fig4_volume_vs_informal_share")

# F5 eşleşmiş projeler: Insite -> Teams SDLC entropisi (slope)
fig, axs = plt.subplots(1, 2, figsize=(3.4, 2.4), sharey=True)
for ax, par, c in zip(axs, ("PrAG", "PrWF"), (C_AG, C_WF)):
    g = df[df.Paradigm == par]
    f_ = g[g.Formality == 1].sort_values("ProjNo"); i_ = g[g.Formality == 0].sort_values("ProjNo")
    for a, b in zip(f_["H_SDLC"], i_["H_SDLC"]): ax.plot([0, 1], [a, b], c=c, alpha=.5, marker="o", ms=3)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Insite", "Teams"]); ax.set_title(par)
axs[0].set_ylabel("SDLC entropy $H_n$")
savefig("fig5_paired_sdlc_entropy")

# F6 Isı haritası: kategori bazında medyan oran farkı (Formal - Informal) ve anlamlılık
fig, ax = plt.subplots(figsize=(3.4, 3.0))
cats = [(d, c) for d, cs in DIMS.items() for c in cs]
M = np.zeros((len(cats), 2)); S = np.empty(M.shape, dtype=object)
for r, (d, c) in enumerate(cats):
    for k, hyp in enumerate(("H2.1 PrWF Formal vs Informal (paired)", "H2.2 PrAG Formal vs Informal (paired)")):
        t = tests[(tests.dim == d) & (tests.cat == c) & (tests.hyp == hyp)]
        if len(t): M[r, k] = (t.med1.iloc[0] - t.med2.iloc[0]) * 100; S[r, k] = "*" if t.p_holm.iloc[0] < .05 else ("†" if t.p.iloc[0] < .05 else "")
        else: M[r, k] = np.nan; S[r, k] = ""
im = ax.imshow(M, cmap="RdBu_r", vmin=-40, vmax=40, aspect="auto")
ax.set_xticks([0, 1]); ax.set_xticklabels(["PrWF", "PrAG"])
ax.set_yticks(range(len(cats))); ax.set_yticklabels([SHORT.get(c, c.replace("Software ", "")) for _, c in cats], fontsize=6)
for r in range(M.shape[0]):
    for k in range(2):
        if not np.isnan(M[r, k]): ax.text(k, r, f"{M[r,k]:.0f}{S[r,k]}", ha="center", va="center", fontsize=6, color=("white" if abs(M[r, k]) > 25 else "black"))
ax.grid(False); plt.colorbar(im, ax=ax, label="Median diff. Insite−Teams (pp)")
savefig("fig6_heatmap_formality")

# ---------- 5. Özet JSON ----------
summ = dict(
    n_rows=len(df), n_projects=dict(PrAG=int((df.Paradigm == "PrAG").sum() // 2), PrWF=int((df.Paradigm == "PrWF").sum() // 2)),
    totals={c: int(df[c].sum()) for c in sum(DIMS.values(), [])},
    msgs_by_group={f"{p}/{ch}": int(g.Volume.sum()) for (p, ch), g in df.groupby(["Paradigm", "Channel"])},
    informal_share=infshare, spearman_vol_jsd=dict(rho=float(rho.statistic), p=float(rho.pvalue)),
    normality_share_p_lt_05=float((norm.p < .05).mean()), normality_n=int(len(norm)),
    n_tests=int(len(tests)), n_sig_raw=int(tests.sig_raw.sum()), n_sig_holm=int(tests.sig_holm.sum()))
json.dump(summ, open(OUT / "results/summary.json", "w"), indent=2, default=float)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(json.dumps(summ, indent=2, default=float))
print("\nCOMPOSITE\n", mt.round(4).to_string())
print("\nJSD\n", jt.round(4).to_string())
print("\nSIG TESTS (raw p<.05)\n", tests[tests.sig_raw].round(4).to_string())
print("\nJSD per project\n", jsd.round(3).to_string())

# ---------- 6. Havuzlanmış paylar (makale tablosu için) ----------
pool = []
for dim, cols in DIMS.items():
    for (par, ch), g in df.groupby(["Paradigm", "Channel"]):
        t = g[cols].sum(); pool += [dict(dim=dim, group=f"{par}/{ch}", cat=c, n=int(t[c]), pct=100 * t[c] / t.sum()) for c in cols]
pd.DataFrame(pool).to_csv(OUT / "results/pooled_shares.csv", index=False)

# ---------- 7. Duyarlılık analizi: bootstrap GA + küçük hacimli projeleri dışlama ----------
rng = np.random.default_rng(42)
def boot_median_diff(a, b, B=10000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    d = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(B)]
    return float(np.median(a) - np.median(b)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
sens = {}
ag, wf = jsd[jsd.Paradigm == "PrAG"], jsd[jsd.Paradigm == "PrWF"]
sens["boot_InformalShare_AG_minus_WF"] = boot_median_diff(ag.InformalShare, wf.InformalShare)
sens["boot_JSD_SDLC_AG_minus_WF"] = boot_median_diff(ag.JSD_SDLC, wf.JSD_SDLC)
big = jsd[(jsd.Vol_Formal >= 10) & (jsd.Vol_Informal >= 10)]
sens["n_projects_both_channels_ge10"] = int(len(big))
for dim in list(DIMS) + ["mean"]:
    a = big[big.Paradigm == "PrAG"][f"JSD_{dim}"].dropna(); b = big[big.Paradigm == "PrWF"][f"JSD_{dim}"].dropna()
    if len(a) >= 3 and len(b) >= 3:
        sens[f"JSD_{dim}_ge10"] = dict(nAG=len(a), nWF=len(b), med_AG=float(a.median()), med_WF=float(b.median()),
                                       p=float(stats.mannwhitneyu(a, b).pvalue))
a, b = big[big.Paradigm == "PrAG"].InformalShare, big[big.Paradigm == "PrWF"].InformalShare
if len(a) >= 3 and len(b) >= 3:
    sens["InformalShare_ge10"] = dict(nAG=len(a), nWF=len(b), med_AG=float(a.median()), med_WF=float(b.median()),
                                      p=float(stats.mannwhitneyu(a, b).pvalue))
json.dump(sens, open(OUT / "results/sensitivity.json", "w"), indent=2)
print("\nSENSITIVITY\n", json.dumps(sens, indent=2))
