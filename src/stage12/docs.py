"""Prompt / prior-bank / dataset / training documentation from stored records only (no LLM call, nothing reconstructed).
A value that no stored record contains is written as UNVERIFIED together with the reason."""
from __future__ import annotations

import json

import numpy as np
import yaml

from src.datasets.dataset_info import DATASETS
from src.stage12.common import (ALPHA_GRID, ARCH, BETA_GRID, CONFIGS, DATASETS_, DS_LABEL, GAMMA_GRID, KNOW, OUT, OUT11,
                                PROJECT_ROOT, RES, SEEDS, SHUFFLE_SEED, class_names, head_path, load_json, now, rel,
                                save_json, sha256_file)
from src.stage12.tables import md_table, write

PB = RES / "prior_bank"


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()] if p.exists() else []


def prompt_docs():
    from src.ugl_net.cpar.prior_bank import load_bank, shuffled
    PB.mkdir(parents=True, exist_ok=True)
    gin = jl(KNOW / "generation/batches/s07r_gen_input.jsonl")
    rin = jl(KNOW / "review/batches/s07r_rev_input.jsonl")
    rec = {r["custom_id"]: r for r in jl(KNOW / "generation/s07r_gen_records_PRIVATE.jsonl")}
    reg = {r["custom_id"]: r for r in jl(KNOW / "generation/s07r_regen_records_PRIVATE.jsonl")}
    rev = {r["custom_id"]: r for r in jl(KNOW / "review/s07r_rev_records_PRIVATE.jsonl")}
    if not gin or not rec:
        (RES / "LLM_PROMPT.md").write_text("# LLM prompt\n\nUNVERIFIED: the stored batch request files are missing.\n")
        return
    body = gin[0]["body"]
    user = body["input"][0]["content"][0]["text"]
    models = sorted({r["model"] for r in rec.values()} | {r.get("model") for r in reg.values()} - {None})
    pay = json.loads(user) if user.strip().startswith("{") else None
    banks, rows, allb = {}, [], {}
    for ds in DATASETS_:
        b = load_bank(KNOW / "llm" / f"{ds}_bank.json")
        sh = shuffled(b, SHUFFLE_SEED)
        banks[ds], cl = b, class_names(ds)
        pairs = sorted(b["entries"])
        perm = np.random.default_rng(SHUFFLE_SEED).permutation(len(pairs))
        ent = {}
        for p, e in b["entries"].items():
            t = ds[0]
            r0, r1 = rec.get(f"s07r:gen:{t}:{p}"), next((v for k, v in reg.items() if k.endswith(f":{t}:{p}")), None)
            src = r1 if r1 and r1.get("entry") and list(r1["entry"]["ratings"]) == list(e["ratings"]) else r0
            ent[p] = {"class_a": p.split("__")[0], "class_b": p.split("__")[1], "ratings_0_4": e["ratings"],
                      "prior_vector": e["prior"], "fallback": e["fallback"],
                      "origin": "regenerated after review" if src is r1 and r1 else "first generation",
                      "response_reasons": src["entry"]["reasons"] if src and src.get("entry") else "UNVERIFIED (no stored response)",
                      "xyz_distinguishability": src["entry"].get("xyz_distinguishability") if src and src.get("entry") else None,
                      "ratings_equal_stored_response": bool(src and src.get("entry") and list(src["entry"]["ratings"]) == list(e["ratings"]))}
            i = pairs.index(p)
            rows.append({"dataset": DS_LABEL[ds], "pair": p, **{f"rating:{g}": int(v) for g, v in zip(b["group_ids"], e["ratings"])},
                         **{f"prior:{g}": float(v) for g, v in zip(b["group_ids"], e["prior"])}, "origin": ent[p]["origin"],
                         "A8 vector taken from": pairs[perm[i]]})
        allb[ds] = {"classes": cl, "group_ids": b["group_ids"], "n_pairs": b["n_pairs"], "vector_dimension": len(b["group_ids"]),
                    "content_sha256": b["content_sha256"], "transform": b["transform"], "entries": ent,
                    "shuffled_control_A8": {"permutation_seed": SHUFFLE_SEED, "content_sha256": sh["content_sha256"],
                                            "fixed_points": sh["meta"]["fixed_points"],
                                            "mapping_pair_to_source_pair": {pairs[i]: pairs[perm[i]] for i in range(len(pairs))},
                                            "pairs_with_unchanged_vector": int(sum(sh["entries"][p]["ratings"] == b["entries"][p]["ratings"] for p in pairs))}}
    save_json(RES / "LLM_PRIOR_BANK.json", {"model": models, "created": now(), "datasets": allb})
    write("LLM_PRIOR_BANK", rows, "LLM class-pair relevance bank (ratings and normalised prior vectors)", latex=False)
    import shutil
    shutil.copy2(RES / "tables/LLM_PRIOR_BANK.csv", PB / "LLM_PRIOR_BANK.csv")
    from src.stage12.figures import prior_heatmap
    for ds in DATASETS_:
        prior_heatmap(ds, banks[ds])
    ver = {}
    for r in rev.values():
        v = (r.get("review") or r.get("entry") or {}).get("verdict", "UNVERIFIED")
        ver[v] = ver.get(v, 0) + 1
    ex = [p for p in ("Road__Road_marking", "Building__Fence", "Pole__Fence") if p in allb["Toronto3D"]["entries"]]
    exP = [p for p in ("Building__Barrier", "Pole__Bollard", "Barrier__Car") if p in allb["ParisLille3D"]["entries"]]
    extr = [{"dataset": DS_LABEL[d], "pair": p, **dict(zip(banks[d]["group_ids"], banks[d]["entries"][p]["ratings"]))}
            for d, q in (("Toronto3D", ex), ("ParisLille3D", exP)) for p in q]
    params = {k: v for k, v in body.items() if k not in ("instructions", "input", "text")}
    L = ["# LLM prompt and prior bank (stored historical records)", "",
         f"Every item is copied from the stored request / response files; no API call was made in Stage 12 ({now()}).", "",
         f"- Model string returned by the provider: `{', '.join(models)}`. Internal version behind this name: UNVERIFIED (not exposed by the provider).",
         f"- Requests: {len(gin)} generation, {len(rin)} review, {len(reg)} regeneration. Review verdicts: {ver}.",
         f"- Request parameters: `{json.dumps(params, sort_keys=True)}`",
         "- Pairs: " + ", ".join(DS_LABEL[d] + " " + str(allb[d]["n_pairs"]) for d in DATASETS_) + "; vector dimension 10 (feature groups).",
         "- Content sent: class names with generic definitions, feature-group definitions, sensing assumption, rating scale. No points, labels, statistics or predictions.",
         "", "## From rating to weight", "",
         "1. Integer ratings r in {0..4} per unordered pair and group.",
         "2. v = (r - 2) / 2; v = v - mean over the 10 groups; P = v / max(1, max|v|).",
         "3. P[c1, c2] = P[c2, c1]: **the prior does not distinguish the Top-1 / Top-2 order**. Order enters only through the class embeddings.",
         "4. log w = alpha * (tanh(a) - mean tanh(a)) + gamma * P; weights multiply the standardised columns of each group.",
         "5. The ratings are assumed relevances, not measured feature importances.", "",
         "## System instructions (verbatim)", "", "```text", body["instructions"], "```", "",
         "## User message (verbatim, first request)", "", "```json", json.dumps(pay, indent=1, ensure_ascii=False) if pay else user, "```", "",
         "## Response format (verbatim)", "", "```json", json.dumps(body.get("text", "UNVERIFIED (not in the stored request)"), indent=1), "```", "",
         "## Review instructions (verbatim)", "", "```text", rin[0]["body"]["instructions"] if rin else "UNVERIFIED (file missing)", "```", "",
         "## Class definitions sent", ""]
    from src.ugl_net.cpar.semantic_prompts import CLASS_DEFINITIONS, SCALE
    for ds in DATASETS_:
        L += [f"### {DS_LABEL[ds]}", "", md_table([{"class": c, "definition": t} for c, t in CLASS_DEFINITIONS[ds].items()]), ""]
    L += ["## Rating scale", "", md_table([{"rating": k, "meaning": v} for k, v in SCALE.items()]), "",
          "## Example pairs (ratings)", "", md_table(extr), "",
          "Full bank: `LLM_PRIOR_BANK.json`, `prior_bank/LLM_PRIOR_BANK.csv`; heatmaps in `prior_bank/`.", ""]
    (RES / "LLM_PROMPT.md").write_text("\n".join(L), encoding="utf-8")


def split_counts(ds, scene, split):
    """Raw-point counts per class of one split of one scene, read directly from the processed arrays."""
    from src.datasets import dataset_info as DI
    root = PROJECT_ROOT / "datasets/processed" / ds / scene
    code = {"train": DI.SPLIT_TRAIN, "validation": DI.SPLIT_VAL, "heldout": DI.SPLIT_HELDOUT}[split]
    sp = np.load(root / "split.npy")
    r2s, lab = np.load(root / "raw_to_sub.npy", mmap_mode="r"), np.load(root / "raw_labels.npy", mmap_mode="r")
    h = np.zeros(256, np.int64)
    for a in range(0, len(r2s), 5_000_000):
        h += np.bincount(np.asarray(lab[a:a + 5_000_000])[sp[np.asarray(r2s[a:a + 5_000_000])] == code], minlength=256)
    return h, int((sp == code).sum())


def dataset_docs():
    L = ["# Dataset splits and preprocessing", "", "Counts are read from the processed arrays.", ""]
    rows, cls = [], []
    for ds in DATASETS_:
        d, names = DATASETS[ds], class_names(ds)
        per = {}
        for sp in ("train", "validation", "heldout"):
            sc = d["train_pool"] if sp != "heldout" else d["heldout"]
            tot = np.zeros(len(names), np.int64)
            for s in sc:
                h, nv = split_counts(ds, s, sp)
                tot += h[:len(names)]
                rows.append({"dataset": DS_LABEL[ds], "split": sp, "scene": s, "raw points": int(h.sum()),
                             "ignored raw points": int(h[255]), "voxels (0.06 m)": nv})
            per[sp] = tot
        cls += [{"dataset": DS_LABEL[ds], "train id": i, "class": n,
                 "raw label": [k for k, v in d["raw_to_train"].items() if v == i][0],
                 **{f"{sp} raw points": int(per[sp][i]) for sp in per}} for i, n in enumerate(names)]
        L += [f"## {DS_LABEL[ds]}", "",
              f"- Files: {', '.join(sorted(d['files'].values()))}. Release version string: UNVERIFIED (the shipped files carry no version field).",
              f"- Training and validation: spatially disjoint parts of {', '.join(d['train_pool'])}; held-out: {', '.join(d['heldout'])}.",
              f"- Unlabelled official test files (not used): {', '.join(d['unlabeled_test']) or 'none'}.",
              "- Ignored: raw label 0 (unclassified) -> 255, excluded from loss and metrics.", ""]
    L += ["## Scenes", "", md_table(write("DATASET_SCENES", rows, "Points and voxels per scene and split")), "",
          "## Classes", "", md_table(write("DATASET_CLASSES", cls, "Class mapping and labelled raw points")), "",
          "## Preprocessing", "",
          "- Grid subsampling at 0.06 m; predictions return to raw points through the saved raw-to-voxel map.",
          "- Input: XYZ relative to the patch centre (no colour, no intensity).",
          "- A 5 m buffer separates training and validation voxels; every neighbourhood is computed inside one split of one scene.",
          "- Context neighbourhoods: 16 and 32 nearest voxels; vertical columns of 2 m and 5 m.",
          "- The held-out scenes were already evaluated in Stages 08 to 11F. They are not used for any choice here, but they are not an untouched test set.", ""]
    (RES / "DATASET_SPLITS.md").write_text("\n".join(L), encoding="utf-8")


def training_docs():
    from src.stage11.common import baseline_ckpt, baseline_dir
    from src.datasets.patch_dataset import load_class_weights
    from src.stage08.models import torch_load
    com = yaml.safe_load((PROJECT_ROOT / "configs/ugl_net/common.yaml").read_text())
    t, bb = com["training"], []
    for ds in DATASETS_:
        for s in SEEDS:
            st = load_json(baseline_dir(ARCH, ds, s) / "status.json", {})
            ck = torch_load(baseline_ckpt(ARCH, ds, s))
            bb.append({"dataset": DS_LABEL[ds], "seed": s, "epochs run": ck["state"].get("epoch") if not st.get("epoch") else st["epoch"],
                       "best epoch": ck["state"]["best_epoch"], "checkpoint sha256": sha256_file(baseline_ckpt(ARCH, ds, s))[:16]})
    bcfg = yaml.safe_load(open(baseline_dir(ARCH, "Toronto3D", 42) / "config.yaml"))
    env = load_json(head_path("A0", "Toronto3D", 42)[0] / "metrics.json", {}).get("environment", "UNVERIFIED")
    heads = []
    for ds in DATASETS_:
        for s in SEEDS:
            for c in CONFIGS:
                if c == "A5" or (c == "R0" and s != 42):
                    continue
                rd, src = head_path(c, ds, s)
                x = load_json(rd / "status.json")
                heads.append({"dataset": DS_LABEL[ds], "seed": s, "config": c, "source": src,
                              **({"epochs": x.get("epoch"), "best epoch": x.get("best_epoch"), "stop": x.get("stop_reason"),
                                  "extended to 200": x.get("extended"), "status": x.get("status")} if x else {"status": "not trained yet"})})
    write("HEAD_TRAINING_RUNS", heads, "Epochs and stopping of every head", latex=False)
    L = ["# Training configuration", "", "Values are read from stored configs, checkpoints and logs.", "",
         "## Backbone (frozen in Stage 12)", "", "```yaml", yaml.safe_dump({k: bcfg[k] for k in ("train", "augmentation", "model_cfg")}, sort_keys=False).strip(), "```", "",
         md_table(bb), "", "## Refinement head", "", md_table([
             {"item": "seeds", "value": "42, 123, 2027 (head seed = backbone seed)"},
             {"item": "batch", "value": f"{t['batch_size']} samples x {t['points_per_sample']} voxels = {t['batch_size'] * t['points_per_sample']} voxels per step"},
             {"item": "steps per epoch", "value": t["steps_per_epoch"]}, {"item": "optimizer", "value": json.dumps(t["optimizer"])},
             {"item": "scheduler", "value": json.dumps(t["scheduler"]) + "; not restarted on extension"},
             {"item": "loss", "value": "binary cross-entropy KEEP / SWITCH weighted by inverse-sqrt class frequency; voxels whose label is outside Top-2 are masked"},
             {"item": "gradient clipping", "value": t["gradient_clipping"]}, {"item": "precision", "value": t["mixed_precision"]},
             {"item": "epochs", "value": f"min {t['min_epochs']}, max {t['initial_max_epochs']}, extension to {t['absolute_max_epochs']} if still improving at 100"},
             {"item": "early stopping", "value": json.dumps(t["early_stopping"])},
             {"item": "selection", "value": "validation mIoU, 5 % gate, threshold 0.5"},
             {"item": "training pool", "value": "10 % lowest-margin labelled training voxels per scene"},
             {"item": "inference budget beta", "value": "5 % lowest-margin voxels per scene; switch iff P > 0.5"}]), "",
         "Difference from the historical runs, fixed before training: the reused heads had a 50-epoch cap, new heads may continue "
         "to 100 / 200. All reused heads except A1 (Paris-Lille-3D, seed 123) already met the stopping rule at epoch 50 or 51.", "",
         "Class weights: " + "; ".join(DS_LABEL[d] + " " + str([round(float(x), 4) for x in load_class_weights(d)]) for d in DATASETS_), "",
         "## Grids (frozen before training)", "", f"- alpha: {ALPHA_GRID}\n- gamma: {GAMMA_GRID}\n- beta: {BETA_GRID} (inference only)", "",
         "## Environment", "", "```json", json.dumps(env, indent=1, default=str), "```", "", "## Runs", "", md_table(heads, 200), ""]
    (RES / "TRAINING_CONFIGURATION.md").write_text("\n".join(L), encoding="utf-8")


def write_docs(log=print):
    RES.mkdir(parents=True, exist_ok=True)
    prompt_docs()
    dataset_docs()
    training_docs()
    log("documentation written")
