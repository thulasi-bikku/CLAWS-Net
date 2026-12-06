"""Train / evaluate CLAWS-Net with the patient-level hold-out protocol of the manuscript (70/15/15),
or with patient-wise stratified k-fold cross-validation (--cv). Hyper-parameters default to
configs/claws_net.yaml; every value can be overridden on the command line."""
import argparse, os
import numpy as np, pandas as pd, torch, yaml
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, f1_score
from claws_net.data import NoduleDataset, collate, load_manifest, patient_folds, patient_holdout_split, VIEWS
from claws_net.losses import CompositeLoss
from claws_net.metrics import (binary_metrics, subtype_metrics, youden_threshold, bootstrap_auc_ci,
                               feature_diversity, imbalance_score)
from claws_net.models import CLAWSNet
from claws_net.utils import seed_everything, save_json, plot_roc, plot_cm, plot_history

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cfg = yaml.safe_load(open(os.path.join(HERE, "configs", "claws_net.yaml")))
ft, ls, ml = cfg["finetune"], cfg["loss"], cfg["model"]

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--external", default=None, help="optional manifest of an external test set")
ap.add_argument("--out", default="results/run")
ap.add_argument("--cv", action="store_true", help="use patient-wise stratified k-fold CV instead of the hold-out split")
ap.add_argument("--fold", type=int, default=0); ap.add_argument("--n_folds", type=int, default=5)
ap.add_argument("--epochs", type=int, default=ft["epochs"]); ap.add_argument("--bs", type=int, default=ft["batch_size"])
ap.add_argument("--lr", type=float, default=ft["lr"]); ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--patience", type=int, default=ft["early_stopping_patience"])
ap.add_argument("--pretrained", default=None, help="SimCLR encoder checkpoint (.pt)")
ap.add_argument("--views", nargs="+", default=list(VIEWS))
ap.add_argument("--no_ctf", action="store_true"); ap.add_argument("--no_awdf", action="store_true")
ap.add_argument("--depth", type=int, default=ml["depth"]); ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--seed", type=int, default=cfg["split"]["seed"])
a = ap.parse_args(); seed_everything(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(a.out, exist_ok=True)

df = load_manifest(a.manifest); root = os.path.dirname(a.manifest)
if a.cv:
    tr, va, te = patient_folds(df, a.n_folds, a.seed)[a.fold]
else:
    s = cfg["split"]; tr, va, te = patient_holdout_split(df, s["train"], s["val"], s["test"], a.seed)
assert not (set(df.iloc[tr].pid) & set(df.iloc[te].pid)) and not (set(df.iloc[va].pid) & set(df.iloc[te].pid)), "patient leakage"
print(f"train {len(tr)} | val {len(va)} | test {len(te)} nodules")

D = lambda idx, train: NoduleDataset(df.iloc[idx], root, tuple(a.views), train=train)
mk = lambda ds, sh: DataLoader(ds, a.bs, shuffle=sh, collate_fn=collate, num_workers=a.workers, pin_memory=True)
dl_tr, dl_va, dl_te = mk(D(tr, True), True), mk(D(va, False), False), mk(D(te, False), False)

model = CLAWSNet(n_views=len(a.views), d=ml["d_model"], heads=ml["heads"], depth=a.depth, n_subtypes=ml["n_subtypes"],
                 use_ctf=not a.no_ctf, use_awdf=not a.no_awdf).to(dev)
if a.pretrained:
    model.load_pretrained_encoder(torch.load(a.pretrained, map_location=dev)); print("loaded SimCLR encoder")

sub_counts = np.bincount(df.iloc[tr].query("subtype >= 0")["subtype"], minlength=ml["n_subtypes"]).astype(np.float32) + 1.0
crit = CompositeLoss(ls["focal_gamma"], ls["focal_alpha"], ls["margin"], ls["lambda_kl"],
                     torch.tensor(sub_counts), ml["n_subtypes"]).to(dev)
opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")


@torch.no_grad()
def predict(dl):
    model.eval(); P, Y, S, SP, F, VW, L = [], [], [], [], [], [], 0.0
    for b in dl:
        v = [x.to(dev) for x in b["views"]]; ym, ys = b["label"].to(dev), b["subtype"].to(dev)
        out = model(v); L += crit(out, ym, ys)[0].item() * len(ym)
        P += torch.sigmoid(out["mal"]).cpu().tolist(); Y += b["label"].tolist()
        S += b["subtype"].tolist(); SP += out["sub"].argmax(1).cpu().tolist()
        F += out["feat"].cpu().tolist(); VW += out["view_w"].cpu().tolist()
    return np.array(Y), np.array(P), np.array(S), np.array(SP), L / max(1, len(Y)), np.array(F), np.array(VW)


hist = {"train_loss": [], "val_loss": [], "val_auc": [], "val_f1": []}; best, bad = -1.0, 0
for ep in range(a.epochs):
    model.train(); tot = 0.0
    for b in tqdm(dl_tr, desc=f"epoch {ep + 1}/{a.epochs}", leave=False):
        v = [x.to(dev) for x in b["views"]]
        with torch.autocast(dev, enabled=dev == "cuda"):
            out = model(v)
        loss, _ = crit({k: (t.float() if torch.is_tensor(t) else t) for k, t in out.items()}, b["label"].to(dev), b["subtype"].to(dev))
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); tot += loss.item()
    sched.step()
    y, p, _, _, vl, _, _ = predict(dl_va)
    auc, f1 = binary_metrics(y, p)["auc"], f1_score(y, (p >= 0.5).astype(int), zero_division=0)
    for k, val in zip(hist, (tot / len(dl_tr), vl, auc, f1)): hist[k].append(val)
    print(f"epoch {ep + 1}: train {hist['train_loss'][-1]:.4f} | val loss {vl:.4f} | val AUC {auc:.4f} | val F1 {f1:.4f}")
    if f1 > best:
        best, bad = f1, 0; torch.save(model.state_dict(), f"{a.out}/best.pt")
    else:
        bad += 1
        if bad >= a.patience: print("early stopping"); break

model.load_state_dict(torch.load(f"{a.out}/best.pt", map_location=dev))
yv, pv, *_ = predict(dl_va); thr = youden_threshold(yv, pv)      # decision threshold fixed on the validation set only
res = {"args": vars(a), "val_threshold": thr, "n": {"train": len(tr), "val": len(va), "test": len(te)}}; curves = {}
sets = {"test": dl_te}
if a.external:
    edf = load_manifest(a.external)
    sets["external"] = mk(NoduleDataset(edf, os.path.dirname(a.external), tuple(a.views)), False)
for name, dl in sets.items():
    y, p, s, sp, _, feat, vw = predict(dl); m = binary_metrics(y, p, thr)
    m["auc_ci95"] = bootstrap_auc_ci(y, p); m["subtype"] = subtype_metrics(s, sp)
    m["feature_diversity"] = feature_diversity(feat); m["imbalance_score"] = imbalance_score(y, (p >= thr).astype(int))
    m["mean_region_weight_per_view(axial,coronal,sagittal)"] = vw.mean(0).tolist() if len(a.views) == 3 else None
    res[name] = m; curves[name] = (y, p)
    pd.DataFrame({"label": y, "prob": p, "subtype": s, "subtype_pred": sp}).to_csv(f"{a.out}/pred_{name}.csv", index=False)
    plot_cm([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], ["Benign", "Malignant"], f"{a.out}/cm_{name}.png", f"{name} (threshold {thr:.2f})")
    print(name, {k: round(v, 4) for k, v in m.items() if isinstance(v, float)})
    if (s >= 0).sum() > 0:
        mm = s >= 0
        plot_cm(confusion_matrix(s[mm], sp[mm], labels=[0, 1, 2]), ["Adeno", "Squam", "Other"], f"{a.out}/cm_subtype_{name}.png", f"subtype, {name}")
plot_roc(curves, f"{a.out}/roc.png"); plot_history(hist, f"{a.out}/history.png")
pd.DataFrame(hist).to_csv(f"{a.out}/history.csv", index=False); save_json(res, f"{a.out}/metrics.json")
