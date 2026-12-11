"""PR curves of the detectors (results/det_*_pr.npz) -> docs/det_pr_curves.png; verification AP summary bars -> docs/ver_summary.png."""
import glob, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(__file__), "..", "results"); D = os.path.join(os.path.dirname(__file__), "..", "docs")
files = {"ours, paper anchors": "det_ours_paper_pr.npz", "ours, k-means anchors": "det_ours_kmeans_pr.npz",
         "MTCNN (library defaults)": "det_ref_mtcnn_pr.npz", "MTCNN (relaxed thr.)": "det_ref_mtcnn_relaxed_pr.npz", "OpenCV Haar": "det_ref_haar_pr.npz"}
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for a, s in zip(ax, ("easy", "medium", "hard")):
    for name, f in files.items():
        p = os.path.join(R, f)
        if os.path.exists(p):
            z = np.load(p); a.plot(z[f"{s}_rec"], z[f"{s}_prec"], label=name)
    a.set_title(f"WIDER FACE val, {s}"); a.set_xlabel("recall"); a.set_xlim(0, 1); a.set_ylim(0, 1); a.grid(alpha=.3)
ax[0].set_ylabel("precision"); ax[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(D, "det_pr_curves.png"), dpi=130)

rows = []
for fn, tag in (("ver_siamese_tuned.json", "siamese"), ("ver_baselines.json", "")):
    for r in json.load(open(os.path.join(R, fn))):
        rows.append(((tag + " " + (r.get("loss") or r.get("method"))).strip(), r["eer"]))
names = sorted(set(n for n, _ in rows), key=lambda n: np.mean([e for m, e in rows if m == n]))
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.boxplot([[e for m, e in rows if m == n] for n in names], vert=False, labels=names)
ax.set_xlabel("EER on test pairs (10 subject-disjoint splits; lower is better)"); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(D, "ver_eer.png"), dpi=130)
