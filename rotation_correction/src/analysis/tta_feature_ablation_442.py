"""4.4.2 mandatory TTA feature ablation for the frozen PCR-Cali pipeline."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rotation_correction.src.analysis import negative_correction_risk_alpha_policy_v1 as alpha_policy
from rotation_correction.src.analysis import negative_correction_risk_classifier_v1 as risk_cls
from rotation_correction.src.analysis.experiment_settings import SETTING_CONFIGS, REPO_ROOT

try:
    from scipy.stats import spearmanr
except Exception:  # pragma: no cover
    spearmanr = None

OUT = REPO_ROOT / "rotation_correction" / "runs" / "analysis" / "4.4.2_tta_feature_ablation"
LONG = REPO_ROOT / "rotation_correction" / "runs" / "analysis" / "4.4.1_tta_response_core_analysis" / "per_sample_tta_calibratability_long.csv"
SEED = 42
ALPHA_GRID = np.asarray([0.0, 0.25, 0.50, 0.75, 1.0, 1.25, 1.50], dtype=np.float64)
VARIANTS = ("PCR-Cali fixed", "Adaptive w/o TTA", "Base + Stability", "Base + Alignment", "Full TTA", "TTA-shuffled")
BASE = ("pred_pitch", "pred_yaw", "pred_roll", "delta_pcr_x", "delta_pcr_y", "delta_pcr_z", "delta_pcr_norm")


def _nested_root(setting: str) -> Path:
    return REPO_ROOT / "rotation_correction" / "runs" / "results" / f"{setting}_pcrcali_rf_nested_oof" / setting


def _fold_paths(setting: str, fold: int) -> dict[str, Path]:
    root = _nested_root(setting) / f"fold_{fold}"
    return {"train": root / "train_oof" / "per_sample.csv", "val": root / "val_results" / "base_eval" / "per_sample.csv", "test": root / "test_results" / "base_eval" / "per_sample.csv"}


def _load_long(path: Path, setting: str) -> pd.DataFrame:
    cols = ["setting", "split", "outer_fold", "sample_id", "feature_name", "tta_score", "alpha_star", "e_base", "e_pcr", "g_pcr"]
    parts = []
    for chunk in pd.read_csv(path, usecols=cols, chunksize=500_000):
        chunk = chunk[chunk.setting == setting]
        if not chunk.empty:
            parts.append(chunk)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def _wide(long: pd.DataFrame, setting: str, split: str, fold: int) -> pd.DataFrame:
    d = long[(long.setting == setting) & (long.split == split)].copy()
    if setting.startswith("aflw2000"):
        d = d[pd.to_numeric(d.outer_fold, errors="coerce") == fold]
    if d.empty:
        return pd.DataFrame(columns=["sample_id"])
    return d.pivot_table(index="sample_id", columns="feature_name", values="tta_score", aggfunc="first").reset_index()


def _read_split(path: Path, split: str, fold: int) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["sample_id"] = d["sample_id"].astype(str) if "sample_id" in d.columns else alpha_policy.base._sample_ids(d, fold).astype(str)
    d = alpha_policy.base._append_required_columns(d, pcr_method="pose_only_pcr_cali", multiply_side="left", buffer_deg=0.1)
    d["sample_id"] = d["sample_id"].astype(str)
    d["split"] = split
    return d


def _attach(frame: pd.DataFrame, wide: pd.DataFrame) -> pd.DataFrame:
    out = frame.merge(wide, on="sample_id", how="left", suffixes=("", "_tta"))
    # Existing split files may not have the normalized names after appending.
    if "pred_pitch" not in out: out["pred_pitch"] = alpha_policy.base._numeric(out, "pitch_pred")
    if "pred_yaw" not in out: out["pred_yaw"] = alpha_policy.base._numeric(out, "yaw_pred")
    if "pred_roll" not in out: out["pred_roll"] = alpha_policy.base._numeric(out, "roll_pred")
    return out


def _oracle(frame: pd.DataFrame) -> np.ndarray:
    return alpha_policy._oracle_alpha(frame, multiply_side="left", alpha_grid=ALPHA_GRID)[0]


def _feature_groups(columns: list[str], tta_columns: set[str]) -> tuple[list[str], list[str], list[str]]:
    tta = [c for c in columns if c in tta_columns and c not in BASE]
    stability = [c for c in tta if any(c.endswith(s) for s in ("tta_std_deg", "tta_range_deg", "drift_max_norm_deg", "drift_mean_norm_deg", "source_drift_norm_deg"))]
    alignment = [c for c in tta if any(c.endswith(s) for s in ("cos_drift_pcr", "projection_on_pcr_deg", "abs_projection_on_pcr_deg", "signed_projection_ratio"))]
    return tta, stability, alignment


def _matrix(frame: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return frame[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)


def _fit_predict(train: pd.DataFrame, evals: dict[str, pd.DataFrame], cols: list[str], seed: int, shuffle: bool) -> dict[str, np.ndarray]:
    tr = _matrix(train, cols)
    xs = {k: _matrix(v, cols) for k, v in evals.items()}
    if shuffle:
        rng = np.random.default_rng(seed)
        for k in xs:
            # Preserve the Base columns and permute complete TTA vectors only.
            perm = rng.permutation(len(xs[k])); xs[k][:, len(BASE):] = xs[k][perm, len(BASE):]
        perm = rng.permutation(len(tr)); tr[:, len(BASE):] = tr[perm, len(BASE):]
    y = pd.to_numeric(train["alpha_star"], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(y)
    model = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("reg", RandomForestRegressor(n_estimators=400, max_depth=8, min_samples_leaf=20, random_state=seed, n_jobs=-1)),
    ])
    model.fit(tr[valid], y[valid])
    return {k: np.clip(model.predict(x), 0.0, 1.5) for k, x in xs.items()}


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 2 or np.unique(a[m]).size < 2 or np.unique(b[m]).size < 2:
        return np.nan
    if spearmanr is None:
        return np.nan
    return float(spearmanr(a[m], b[m]).statistic)


def _strength(frame: pd.DataFrame, pred: np.ndarray, target: np.ndarray, setting: str, fold, variant: str) -> dict:
    m = np.isfinite(pred) & np.isfinite(target)
    if m.sum() < 2:
        print(f"WARNING {setting} fold {fold} {variant}: fewer than two valid alpha pairs")
    if np.unique(pred[m]).size < 2 or np.unique(target[m]).size < 2:
        print(f"WARNING {setting} fold {fold} {variant}: Spearman undefined (constant alpha values)")
    return {"setting": setting, "outer_fold": fold, "variant": variant, "alpha_mae": float(np.mean(np.abs(pred[m] - target[m]))) if m.any() else np.nan, "alpha_spearman": _spearman(pred, target), "alpha_pred_mean": float(np.mean(pred[m])) if m.any() else np.nan, "alpha_pred_std": float(np.std(pred[m])) if m.any() else np.nan, "alpha_star_mean": float(np.mean(target[m])) if m.any() else np.nan, "n_samples": int(m.sum())}


def _final(frame: pd.DataFrame, alpha: np.ndarray, setting: str, fold, variant: str) -> tuple[dict, np.ndarray]:
    e_final = alpha_policy._apply_alpha(frame, alpha, multiply_side="left")
    e_base = alpha_policy.base._numeric(frame, "e_base").to_numpy(dtype=float)
    e_pcr = alpha_policy.base._numeric(frame, "e_pcr").to_numpy(dtype=float)
    m = np.isfinite(e_base) & np.isfinite(e_pcr) & np.isfinite(e_final)
    if not m.any(): return {"setting": setting, "outer_fold": fold, "variant": variant, "geo": np.nan, "ncr": np.nan, "anm": np.nan, "rescue_rate": np.nan, "new_harm_rate": np.nan, "n_samples": 0}, e_final
    eb, ep, ef = e_base[m], e_pcr[m], e_final[m]
    gp, gf = eb - ep, eb - ef
    neg_p, neg_f = gp < 0, gf < 0
    rescue_den = neg_p.sum(); new_den = (~neg_p).sum()
    harm_mag = np.maximum(-gf, 0.0)
    anm = float(harm_mag.sum() / neg_f.sum()) if neg_f.any() else np.nan
    return {"setting": setting, "outer_fold": fold, "variant": variant, "geo": float(ef.mean()), "ncr": float(neg_f.mean()), "anm": anm, "rescue_rate": float((neg_p & ~neg_f).sum() / rescue_den) if rescue_den else np.nan, "new_harm_rate": float(((~neg_p) & neg_f).sum() / new_den) if new_den else np.nan, "n_samples": int(m.sum())}, e_final


def _bootstrap_diff(frame: pd.DataFrame, a: np.ndarray, b: np.ndarray, reps: int, seed: int) -> list[dict]:
    eb = alpha_policy.base._numeric(frame, "e_base").to_numpy(float); ep = alpha_policy.base._numeric(frame, "e_pcr").to_numpy(float)
    ea = alpha_policy._apply_alpha(frame, a, multiply_side="left"); e_b = alpha_policy._apply_alpha(frame, b, multiply_side="left")
    m = np.isfinite(eb) & np.isfinite(ep) & np.isfinite(ea) & np.isfinite(e_b); eb,ep,ea,e_b=eb[m],ep[m],ea[m],e_b[m]
    rng=np.random.default_rng(seed); vals={"geo":[],"ncr":[],"anm":[]}
    for _ in range(reps):
        ix=rng.integers(0,len(eb),len(eb));
        def met(e):
            g=eb[ix]-e[ix]; neg=g<0; return float(e[ix].mean()), float(neg.mean()), float(np.maximum(-g,0).sum()/neg.sum()) if neg.any() else np.nan
        ma,mb=met(ea),met(e_b)
        for k,x,y in zip(vals,(ma[0],ma[1],ma[2]),(mb[0],mb[1],mb[2])): vals[k].append(x-y)
    out=[]
    for metric,v in vals.items():
        point=({"geo":float(ea.mean()-e_b.mean()),"ncr":float(((eb-ea)<0).mean()-((eb-e_b)<0).mean()),"anm":float(np.maximum(-(eb-ea),0).sum()/max(1,((eb-ea)<0).sum())-np.maximum(-(eb-e_b),0).sum()/max(1,((eb-e_b)<0).sum()))})[metric]
        out.append({"metric":metric,"point_difference":point,"ci_low":float(np.percentile(v,2.5)),"ci_high":float(np.percentile(v,97.5)),"n_samples":int(len(eb)),"bootstrap_reps":reps})
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    strengths=[]; finals=[]; manifests=[]; comparisons=[]; all_rows=[]
    for cfg in SETTING_CONFIGS:
        long = _load_long(LONG, cfg.name)
        if long.empty:
            print(f"WARNING missing TTA long-table rows: {cfg.name}")
            continue
        folds=[1] if cfg.dataset == "BIWI" else [1,2,3,4,5]
        for fold in folds:
            paths=_fold_paths(cfg.name, fold)
            if not all(p.exists() for p in paths.values()):
                print(f"WARNING missing split files: {cfg.name} fold {fold}"); continue
            frames={k:_read_split(p,k,fold) for k,p in paths.items()}
            # Train OOF already contains the leakage-controlled alpha_star. For
            # outer val/test, recompute the same grid oracle used by PCR-Cali.
            for k in ("val","test"): frames[k]["alpha_star"]=_oracle(frames[k])
            wides={k:_wide(long,cfg.name,k,fold) for k in frames}
            frames={k:_attach(frames[k],wides[k]) for k in frames}
            common=set(frames["train"].columns)&set(frames["val"].columns)&set(frames["test"].columns)
            tta_names=set(wides["train"].columns)-{"sample_id"}
            tta, stability, alignment=_feature_groups(sorted(common), tta_names); full=sorted(tta)
            variant_cols={"PCR-Cali fixed":[],"Adaptive w/o TTA":list(BASE),"Base + Stability":list(BASE)+stability,"Base + Alignment":list(BASE)+alignment,"Full TTA":list(BASE)+full,"TTA-shuffled":list(BASE)+full}
            manifests.append({"setting":cfg.name,"outer_fold":fold,"input_files":{k:str(v) for k,v in paths.items()},"seed":SEED,"rf":{"n_estimators":400,"max_depth":8,"min_samples_leaf":20,"imputer":"median","scaler":"standard","alpha_clip":[0.0,1.5]},"variants":{k:{"features":v,"dimension":len(v)} for k,v in variant_cols.items()},"tta_feature_count":len(full),"stability_count":len(stability),"alignment_count":len(alignment)})
            evals={"train":frames["train"],"val":frames["val"],"test":frames["test"]}
            preds={}
            for variant in VARIANTS:
                if variant=="PCR-Cali fixed":
                    preds[variant]={k:np.ones(len(v)) for k,v in evals.items()}
                else:
                    preds[variant]=_fit_predict(frames["train"],evals,variant_cols[variant],SEED+fold,variant=="TTA-shuffled")
                for split,frame in evals.items():
                    target=frame["alpha_star"].to_numpy(float)
                    if split == "test":
                        strengths.append(_strength(frame,preds[variant][split],target,cfg.name,fold,variant))
                    fm,_=_final(frame,preds[variant][split],cfg.name,fold,variant)
                    if split == "test":
                        finals.append(fm)
                all_rows.append((cfg,fold,frames,preds))
            if cfg.dataset=="BIWI":
                for left,right in (("Full TTA","Adaptive w/o TTA"),("Full TTA","TTA-shuffled")):
                    for row in _bootstrap_diff(frames["test"],preds[left]["test"],preds[right]["test"],2000,SEED+100+fold):
                        comparisons.append({"setting":cfg.name,"outer_fold":fold,"split":"test","comparison":f"{left} vs {right}",**row})
    sf=pd.DataFrame(strengths); ff=pd.DataFrame(finals)
    sf.to_csv(OUT/"per_fold_strength_metrics.csv",index=False); ff.to_csv(OUT/"per_fold_final_metrics.csv",index=False)
    pd.DataFrame(comparisons).to_csv(OUT/"paired_bootstrap_comparisons.csv",index=False)
    (OUT/"feature_manifest.json").write_text(json.dumps(manifests,indent=2,ensure_ascii=False),encoding="utf-8")
    rows=[]
    for cfg in SETTING_CONFIGS:
        sub=ff[ff.setting==cfg.name]
        st=sf[sf.setting==cfg.name]
        base_geo=sub[sub.variant=="Adaptive w/o TTA"].set_index("outer_fold").geo
        base_ncr=sub[sub.variant=="Adaptive w/o TTA"].set_index("outer_fold").ncr
        base_anm=sub[sub.variant=="Adaptive w/o TTA"].set_index("outer_fold").anm
        for variant in VARIANTS:
            x=sub[sub.variant==variant].set_index("outer_fold"); a=st[st.variant==variant].set_index("outer_fold")
            if x.empty: continue
            def fmt(col):
                z=x[col].to_numpy(float); return f"{np.mean(z):.4f} ± {np.std(z,ddof=1):.4f}" if len(z)>1 else f"{z[0]:.4f}"
            rows.append({"setting":cfg.name,"variant":variant,"alpha_mae":fmt("alpha_mae") if "alpha_mae" in x else fmt_from(a,"alpha_mae"),"alpha_spearman":fmt_from(a,"alpha_spearman"),"geo":fmt("geo"),"ncr":fmt("ncr"),"anm":fmt("anm"),"rescue_rate":fmt("rescue_rate"),"new_harm_rate":fmt("new_harm_rate"),"delta_Geo_vs_Adaptive":fmt_delta(x.geo,base_geo),"delta_NCR_vs_Adaptive":fmt_delta(x.ncr,base_ncr),"delta_ANM_vs_Adaptive":fmt_delta(x.anm,base_anm),"n_samples":int(x.n_samples.sum())})
    pd.DataFrame(rows).to_csv(OUT/"paper_tta_ablation_summary.csv",index=False)
    readme = "# 4.4.2 TTA feature ablation\n\n"
    readme += "This analysis reuses frozen PCR-Cali split predictions and oracle alpha labels; only the RandomForest alpha regressor input set changes.\n\n"
    readme += "Variants: PCR-Cali fixed (alpha=1); Adaptive w/o TTA (7 Base features); Base + Stability; Base + Alignment; Full TTA; TTA-shuffled. The latter independently permutes rows of the complete TTA feature vector within each train/val/test split, while preserving Base features and within-row TTA feature relations.\n\n"
    readme += "BIWI uses the fixed train/val/test split. AFLW2000-3D uses the five existing outer folds, with each fold fitted independently. Imputer (median), StandardScaler and RandomForestRegressor are fitted on train only; alpha is clipped to [0,1.5]. Seed=42, RandomForest n_estimators=400, max_depth=8, min_samples_leaf=20.\n\n"
    readme += "Outputs: per_fold_strength_metrics.csv (alpha prediction metrics), per_fold_final_metrics.csv (geodesic/NCR/ANM and transitions), paper_tta_ablation_summary.csv (test summary and deltas vs Adaptive), paired_bootstrap_comparisons.csv (BIWI paired bootstrap for Full vs Adaptive and shuffled), feature_manifest.json (features/dimensions/provenance).\n\n"
    full = pd.DataFrame(rows)
    for setting in full.setting.unique():
        r = full[(full.setting == setting) & (full.variant == "Full TTA")]
        b = full[(full.setting == setting) & (full.variant == "Adaptive w/o TTA")]
        if not r.empty and not b.empty:
            rr = r.iloc[0]
            readme += f"{setting}: Full TTA delta Geo/NCR/ANM vs Adaptive = {rr['delta_Geo_vs_Adaptive']}, {rr['delta_NCR_vs_Adaptive']}, {rr['delta_ANM_vs_Adaptive']}; lower Geo/NCR/ANM is respectively {float(rr['delta_Geo_vs_Adaptive'].split()[0].replace('+/-','')) < 0}, {float(rr['delta_NCR_vs_Adaptive'].split()[0].replace('+/-','')) < 0}, {float(rr['delta_ANM_vs_Adaptive'].split()[0].replace('+/-','')) < 0}.\n"
    (OUT/"README.md").write_text(readme, encoding="utf-8")
    print("Setting | Variant | alpha_MAE | alpha_Spearman | Geo | NCR | ANM")
    for r in rows: print(f"{r['setting']} | {r['variant']} | {r['alpha_mae']} | {r['alpha_spearman']} | {r['geo']} | {r['ncr']} | {r['anm']}")
    print("Full TTA deltas vs Adaptive w/o TTA (test):")
    for r in rows:
        if r["variant"]=="Full TTA": print(r["setting"],"|",r["delta_Geo_vs_Adaptive"],"|",r["delta_NCR_vs_Adaptive"],"|",r["delta_ANM_vs_Adaptive"])


def fmt_from(df,col):
    z=df[col].to_numpy(float); return f"{np.mean(z):.4f} ± {np.std(z,ddof=1):.4f}" if len(z)>1 else f"{z[0]:.4f}"
def fmt_delta(a,b):
    z=np.asarray(a,float)-np.asarray(b,float); return f"{np.mean(z):+.4f} ± {np.std(z,ddof=1):.4f}" if len(z)>1 else f"{z[0]:+.4f}"

if __name__ == "__main__": main()
