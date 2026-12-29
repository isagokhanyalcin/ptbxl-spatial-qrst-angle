"""Revision 1 (JECG-D-26-00996): analyses requested by Reviewer 2.
Rebuilds the analysis cohort exactly as 01_analysis_paper2.py (from its spatial_vectors.csv cache) and adds:
  R2.2  age- and sex-specific spatial limits: miss rates, by sex and age group
  R2.4  reasons for ECGs dropped from the multivariable model
  R2.5  Wilson 95% CIs for miss proportions
  R2.6  heart-rate dependence of the spatial angle in the healthy group
  R2.7  medians (IQR) of the angles in the healthy group, for the abstract
Usage: python3 -I 04_revision_analyses.py <data_dir> <rerun_dir_with_spatial_vectors.csv> <out_dir>
"""
import sys, ast, os, json, warnings
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportion_confint

warnings.filterwarnings("ignore")
D, C, O = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(O, exist_ok=True)
R = {}

# ---- cohort, identical to 01_analysis_paper2.py ----
db = pd.read_csv(f"{D}/ptbxl_database.csv", index_col="ecg_id")
scp = pd.read_csv(f"{D}/scp_statements.csv", index_col=0); diag = scp[scp.diagnostic == 1]
db["scp"] = db.scp_codes.apply(ast.literal_eval)
db["sup"] = db.scp.apply(lambda d: sorted({diag.loc[k, "diagnostic_class"] for k in d if k in diag.index}))
db["norm_only"] = db.sup.apply(lambda s: s == ["NORM"])
db["path"] = db.sup.apply(lambda s: len(s) > 0 and s != ["NORM"])
for c in ["MI", "STTC", "HYP", "CD"]:
    db[c] = db.sup.apply(lambda s, c=c: c in s)
db["afib"] = db.scp.apply(lambda d: "AFIB" in d or "AFLT" in d)
db["pace"] = db.pacemaker.notna() | db.scp.apply(lambda d: "PACE" in d)
db["noise"] = db[["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]].notna().any(axis=1)
db["age_ok"] = db.age < 300
db["female"] = db.sex == 1
u = pd.read_csv(f"{D}/unig_features.csv").set_index("ecg_id")
g = pd.read_csv(f"{D}/12sl_features.csv").set_index("ecg_id")
fold = lambda a: (a.abs()).where(a.abs() <= 180, 360 - a.abs())
sp = pd.read_csv(f"{C}/spatial_vectors.csv", index_col="ecg_id")
feat = pd.DataFrame({"fr_gl": fold(u.QRS_AxisFront_Global - u.T_AxisFront_Global),
                     "fr_ge": fold(g.R_AxisFrontal_Global - g.T_AxisFront_Global),
                     "glasgow_vm": u["VM_Ang_QRS-T"], "indet": u.QRS_AxisIndet_Global == 1,
                     "qrsd": g.QRS_Dur_Global, "hr": g.get("HR_Ventr_Global")})
x = db.join(feat, how="inner").join(sp, how="inner")
x = x[x.fr_gl.notna() & x.fr_ge.notna() & x.sp_mean.notna()]
x = x[~x.pace]
x = x[~x.indet.fillna(False).astype(bool)]
x = x.sort_values(["patient_id", "recording_date"]).groupby("patient_id", sort=False).head(1)
R["n_cohort"] = len(x)

ref = x[x.norm_only & x.validated_by_human & x.age_ok & (x.age >= 18) & ~x.afib & ~x.noise].copy()
R["n_ref"] = len(ref)
lim = {m: {sx: ref.loc[ref.female == sx, m].quantile(.975) for sx in [False, True]} for m in ["sp_mean", "fr_gl"]}
x["sp_abn"] = np.where(x.female, x.sp_mean > lim["sp_mean"][True], x.sp_mean > lim["sp_mean"][False])
x["fr_abn_ref"] = np.where(x.female, x.fr_gl > lim["fr_gl"][True], x.fr_gl > lim["fr_gl"][False])
x["fr_abn_90"] = x.fr_gl > 90
ab = x[x.sp_abn]
R["check_primary"] = {"spatial_abn": int(len(ab)), "missed_90": int((~ab.fr_abn_90).sum()), "missed_ref": int((~ab.fr_abn_ref).sum())}


def wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson")
    return [round(100 * k / n, 1), round(100 * lo, 1), round(100 * hi, 1)]


# ---- R2.5: Wilson CIs for miss proportions (primary analysis) ----
ci = {"missed_90": wilson(int((~ab.fr_abn_90).sum()), len(ab)),
      "missed_ref": wilson(int((~ab.fr_abn_ref).sum()), len(ab))}
abt = ab.copy()
abt["zt_tert"] = pd.qcut(abt.zt, 3, labels=["low", "mid", "high"])
abt["zq_tert"] = pd.qcut(abt.zq, 3, labels=["low", "mid", "high"])
rows = []
for col in ["zt_tert", "zq_tert"]:
    for lev, d in abt.groupby(col, observed=True):
        rows.append({"by": col, "level": lev, "n": len(d),
                     "missed_90_pct_ci": wilson(int((~d.fr_abn_90).sum()), len(d)),
                     "missed_ref_pct_ci": wilson(int((~d.fr_abn_ref).sum()), len(d))})
pd.DataFrame(rows).to_csv(f"{O}/rev_missed_ci_by_tertile.csv", index=False)
R["missed_ci_overall"] = ci

# ---- R2.5 (cont.): Wilson CIs for Supplementary Table S3 (sex-specific versus pooled spatial limit) ----
pooled = ref.sp_mean.quantile(.975)
x["sp_abn_pooled"] = x.sp_mean > pooled
rows = []
for rule, col in [("sex-specific", "sp_abn"), ("pooled", "sp_abn_pooled")]:
    for grp, d in [("all", x), ("men", x[~x.female]), ("women", x[x.female])]:
        a = d[d[col]]
        rows.append({"limit": rule, "group": grp, "spatial_abn": len(a),
                     "missed_ref_pct_ci": wilson(int((~a.fr_abn_ref).sum()), len(a)),
                     "missed_90_pct_ci": wilson(int((~a.fr_abn_90).sum()), len(a))})
pd.DataFrame(rows).to_csv(f"{O}/rev_sex_vs_pooled_ci.csv", index=False)

# ---- R2.4: ECGs dropped from the multivariable model ----
R["model_drop"] = {"spatially_abnormal": int(len(ab)),
                   "age_masked_over_89": int((~ab.age_ok).sum()),
                   "qrsd_missing_among_age_ok": int((ab.age_ok & ab.qrsd.isna()).sum()),
                   "in_model": int((ab.age_ok & ab.qrsd.notna()).sum())}

# ---- R2.2: age- and sex-specific spatial limits ----
bins = [17, 29, 39, 49, 59, 69, 79, 1000]; labs = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", ">=80"]
ref["agegrp"] = pd.cut(ref.age, bins, labels=labs)
lim_age = ref.groupby(["agegrp", "female"], observed=True).sp_mean.quantile(.975)
lim_age_fr = ref.groupby(["agegrp", "female"], observed=True).fr_gl.quantile(.975)
ad = x[x.age >= 18].copy()  # masked ages (300) fall into >=80
ad["agegrp"] = pd.cut(ad.age, bins, labels=labs)
key = list(zip(ad.agegrp, ad.female))
ad["lim_sp_age"] = [lim_age.loc[k] for k in key]
ad["lim_fr_age"] = [lim_age_fr.loc[k] for k in key]
ad["sp_abn_age"] = ad.sp_mean > ad.lim_sp_age
ad["fr_abn_age"] = ad.fr_gl > ad.lim_fr_age
R["agespec_n_adults"] = len(ad); R["agespec_n_excluded_under18"] = int((x.age < 18).sum())
out = []
for grp, d in [("all adults", ad), ("men", ad[~ad.female]), ("women", ad[ad.female])] + \
              [(f"women {a}", ad[ad.female & (ad.agegrp == a)]) for a in labs] + \
              [(f"men {a}", ad[~ad.female & (ad.agegrp == a)]) for a in labs]:
    r = {"group": grp, "n": len(d)}
    for rule, col in [("sex", "sp_abn"), ("age_sex", "sp_abn_age")]:
        a = d[d[col]]
        r[f"spatial_abn_{rule}"] = len(a)
        if len(a):
            r[f"missed90_{rule}"] = wilson(int((~a.fr_abn_90).sum()), len(a))
            r[f"missedref_{rule}"] = wilson(int((~a.fr_abn_ref).sum()), len(a))
            if rule == "age_sex":
                r["missedref_agefrontal_age_sex"] = wilson(int((~a.fr_abn_age).sum()), len(a))
    out.append(r)
T_age = pd.DataFrame(out); T_age.to_csv(f"{O}/rev_agespecific_limits_missrates.csv", index=False)
pd.DataFrame({"sp_mean_p97.5": lim_age, "fr_gl_p97.5": lim_age_fr}).reset_index().to_csv(f"{O}/rev_agespecific_limit_values.csv", index=False)
R["agespec_reclass"] = {"abnormal_sex_only": int((ad.sp_abn & ~ad.sp_abn_age).sum()),
                        "abnormal_agesex_only": int((~ad.sp_abn & ad.sp_abn_age).sum()),
                        "women_80plus_abn_sex": int((ad.female & (ad.agegrp == ">=80") & ad.sp_abn).sum()),
                        "women_80plus_abn_agesex": int((ad.female & (ad.agegrp == ">=80") & ad.sp_abn_age).sum())}

# ---- R2.6: heart rate ----
rh = ref[ref.hr.notna()].copy()
R["hr"] = {"n": len(rh), "hr_median": float(rh.hr.median()), "hr_q1": float(rh.hr.quantile(.25)), "hr_q3": float(rh.hr.quantile(.75)),
           "spearman_sp_mean_hr": float(stats.spearmanr(rh.sp_mean, rh.hr)[0]),
           "spearman_p": float(stats.spearmanr(rh.sp_mean, rh.hr)[1])}
rh["hr10"] = rh.hr / 10; rh["age10"] = rh.age / 10; rh["fem"] = rh.female.astype(int)
ols = smf.ols("sp_mean ~ hr10 + age10 + fem", rh).fit()
qr = smf.quantreg("sp_mean ~ hr10 + age10 + fem", rh).fit(q=0.975)
R["hr"]["ols_per10bpm"] = [float(ols.params.hr10), float(ols.conf_int().loc["hr10", 0]), float(ols.conf_int().loc["hr10", 1]), float(ols.pvalues.hr10)]
R["hr"]["q975_per10bpm"] = [float(qr.params.hr10), float(qr.conf_int().loc["hr10", 0]), float(qr.conf_int().loc["hr10", 1]), float(qr.pvalues.hr10)]
rh["hrband"] = pd.cut(rh.hr, [0, 59, 79, 99, 400], labels=["<60", "60-79", "80-99", ">=100"])
hb = []
for (b, f), d in rh.groupby(["hrband", "female"], observed=True):
    hb.append({"hr_band": b, "sex": "F" if f else "M", "n": len(d), "median": d.sp_mean.median(), "p97.5": d.sp_mean.quantile(.975)})
for b, d in rh.groupby("hrband", observed=True):
    hb.append({"hr_band": b, "sex": "all", "n": len(d), "median": d.sp_mean.median(), "p97.5": d.sp_mean.quantile(.975)})
pd.DataFrame(hb).to_csv(f"{O}/rev_heart_rate_bands.csv", index=False)
# frontal for comparison
R["hr"]["spearman_fr_gl_hr"] = float(stats.spearmanr(rh.fr_gl, rh.hr)[0])
# miss rate with HR >= 100 excluded
ab2 = x[x.sp_abn & (x.hr < 100)]
R["hr"]["missed_ref_hr_lt100"] = wilson(int((~ab2.fr_abn_ref).sum()), len(ab2))
R["hr"]["n_spabn_hr_lt100"] = len(ab2)

# ---- R2.7: medians for abstract ----
R["ref_medians"] = {}
for sx, lab in [(False, "men"), (True, "women")]:
    for m in ["sp_mean", "sp_peak", "fr_gl"]:
        v = ref.loc[ref.female == sx, m]
        R["ref_medians"][f"{lab}_{m}"] = [round(v.median(), 1), round(v.quantile(.25), 1), round(v.quantile(.75), 1)]

def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return round(float(o), 4)
    if isinstance(o, (np.integer,)): return int(o)
    return o
json.dump(clean(R), open(f"{O}/rev_key_results.json", "w"), indent=1)
pd.set_option("display.width", 250, "display.max_columns", 30)
print(json.dumps(clean(R), indent=1)); print(T_age.to_string()); print(pd.read_csv(f"{O}/rev_heart_rate_bands.csv").to_string())
print(pd.read_csv(f"{O}/rev_missed_ci_by_tertile.csv").to_string())
