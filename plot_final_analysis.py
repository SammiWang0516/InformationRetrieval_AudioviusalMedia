"""Additional figures for SI 650 final report. Run from repository root."""
import csv
from pathlib import Path
from statistics import mean
from textwrap import fill
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

BASE = Path("data/evaluation")
OUT = Path("figures/final_analysis")
OUT.mkdir(parents=True, exist_ok=True)

def load(path):
    with open(BASE / path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

rows = load("results/tuned_comparison.csv")
sweep = load("results/alpha_sweep.csv")
images = load("results/image_results.csv")
queries = load("checkpoint/queries_40_bilingual.csv")
methods = ["Random", "BM25", "BM25+MT", "Dense-full", "Dense-plot", "Hybrid"]
lang_color = {"en": "#2363A5", "zh": "#D07136"}
ink = "#22364A"
grid = "#DDE5EB"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
    "text.color": ink, "axes.titleweight": "bold",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": grid, "savefig.facecolor": "white"})

def metric(data, key, method=None, lang=None, intent=None):
    values = [float(r[key]) for r in data if r[key] != ""
        and (method is None or r.get("method") == method)
        and (lang is None or r["language"] == lang)
        and (intent is None or r["type"] == intent)]
    return mean(values)

def save(fig, name, note):
    fig.text(.02, .015, note, fontsize=9, color="#526575")
    fig.savefig(OUT / (name + ".png"), dpi=260, bbox_inches="tight", pad_inches=.14)
    plt.close(fig)

def title(fig, main, sub):
    fig.text(.03, .96, main, fontsize=19, weight="bold", va="top")
    fig.text(.03, .905, sub, fontsize=10.5, color="#526575", va="top")

# 1. Compact score matrix; best score outlined in each metric.
keys = ["pooled_nDCG_at_10", "pooled_AP_at_10", "RR_at_10"]
data = np.array([[metric(rows, k, m, intent="known-item" if j == 2 else None)
                 for j,k in enumerate(keys)] for m in methods])
fig, ax = plt.subplots(figsize=(9, 5.5))
title(fig, "Hybrid has the highest overall scores",
      "Six text-retrieval methods evaluated against the expanded judgment pool")
fig.subplots_adjust(left=.23, right=.95, top=.78, bottom=.13)
cm = LinearSegmentedColormap.from_list("scores", ["#F4F7FA", "#BDD8EA", "#26729F", "#103F60"])
im = ax.imshow(data, cmap=cm, vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(3), ["nDCG@10\n40 queries", "MAP@10\n40 queries", "MRR@10\n20 known-item"])
ax.xaxis.tick_top()
ax.set_yticks(range(6), methods)
ax.tick_params(length=0)
for i in range(6):
    for j in range(3):
        v = data[i,j]
        ax.text(j,i,f"{v:.3f}", ha="center", va="center", fontsize=13,
                color="white" if v>.63 else ink, weight="bold" if i==np.argmax(data[:,j]) else "normal")
for j in range(3):
    i = np.argmax(data[:,j])
    ax.add_patch(plt.Rectangle((j-.48,i-.48),.96,.96, fill=False, ec="#F5C451", lw=3))
for s in ax.spines.values(): s.set_visible(False)
ax.set_xticks(np.arange(-.5,3,1),minor=True)
ax.set_yticks(np.arange(-.5,6,1),minor=True)
ax.grid(which="minor",color="white",linewidth=2)
fig.colorbar(im, ax=ax, fraction=.04, pad=.045, label="Score")
save(fig,"01_score_matrix","MRR is calculated only on known-item queries; higher is better for all metrics.")

# 2. Language gap: dumbbells, separated by search intent.
fig, axs = plt.subplots(1,2,figsize=(13,5.8),sharey=True)
title(fig,"Translation closes the language gap; dense retrieval helps discovery",
      "English vs. Chinese performance for the same underlying information needs")
fig.subplots_adjust(left=.13,right=.96,top=.77,bottom=.17,wspace=.27)
for ax, (intent,k,heading) in zip(axs,[
    ("known-item","RR_at_10","Known-item · MRR@10"),
    ("exploratory","pooled_nDCG_at_10","Exploratory · nDCG@10")]):
    for i,m in enumerate(methods):
        en,zh=[metric(rows,k,m,l,intent) for l in ["en","zh"]]
        ax.plot([en,zh],[i,i],lw=3,color="#B8C5CE",zorder=1)
        ax.scatter(en,i,s=85,color=lang_color["en"],zorder=3,label="English" if i==0 else None)
        ax.scatter(zh,i,s=105,marker="D",facecolors="none",edgecolors=lang_color["zh"],linewidth=2,zorder=4,
                   label="Chinese" if i==0 else None)
        ax.text(en,i-.19,f"{en:.2f}",ha="center",va="bottom",fontsize=9,color=lang_color["en"])
        ax.text(zh,i+.19,f"{zh:.2f}",ha="center",va="top",fontsize=9,color=lang_color["zh"])
    ax.set_title(heading,loc="left",fontsize=13,pad=12)
    ax.set_xlim(-.055,1.055); ax.set_ylim(5.65,-.65)
    ax.set_yticks(range(6),methods); ax.set_xticks(np.arange(0,1.01,.2))
    ax.set_xlabel("Score"); ax.grid(axis="x",color=grid); ax.set_axisbelow(True)
    ax.tick_params(axis="y",length=0)
handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(.97,.89), ncol=2, frameon=False)
save(fig,"02_language_gap","10 English and 10 Chinese queries per intent. Shorter connection = smaller absolute language difference.")

# 3. Actual hybrid alpha sweep.
alphas=sorted({float(r["alpha"]) for r in sweep})
fig,axs=plt.subplots(1,2,figsize=(12,5.6),sharey=True)
title(fig,"Hybrid weight trades exact-item accuracy for exploratory relevance",
      "The selected compromise is 40% translated BM25 and 60% dense-plot")
fig.subplots_adjust(left=.09,right=.97,top=.76,bottom=.19,wspace=.22)
for ax,(intent,k,heading) in zip(axs,[
    ("known-item","RR_at_10","Known-item · MRR@10"),
    ("exploratory","pooled_nDCG_at_10","Exploratory · nDCG@10")]):
    for l,label in [("en","English"),("zh","Chinese")]:
        ys=[metric([r for r in sweep if float(r["alpha"])==a],k,lang=l,intent=intent) for a in alphas]
        ax.plot(alphas,ys,marker="o",lw=2.4,ms=4,color=lang_color[l],label=label)
        if .4 in alphas:
            y=ys[alphas.index(.4)]
            ax.scatter(.4,y,s=80,color=lang_color[l],edgecolor="white",zorder=5)
            ax.annotate(f"{y:.3f}",(.4,y),xytext=(8,9 if l=="en" else -13),textcoords="offset points",color=lang_color[l],fontsize=9)
    ax.axvline(.4,ls="--",color="#60788A",lw=1.6)
    ax.set_title(heading,loc="left",fontsize=13,pad=10)
    ax.set_xlim(0,1); ax.set_ylim(0,1.08)
    ax.set_xticks(np.arange(0,1.01,.2)); ax.grid(axis="y",color=grid)
    ax.set_xlabel("BM25 weight (alpha)")
    ax.text(0,-.19,"Dense only",transform=ax.transAxes,ha="left",fontsize=9)
    ax.text(1,-.19,"BM25 + MT only",transform=ax.transAxes,ha="right",fontsize=9)
axs[0].set_ylabel("Score")
axs[1].legend(frameon=False,loc="lower left")
save(fig,"03_hybrid_weight_sweep","Alpha was tuned and evaluated on the same 40 queries; this is not independent validation.")

# 4. Paired differences by information need, hybrid versus dense-plot.
lookup={(r["query_id"],r["method"]):r for r in rows}
fig,axs=plt.subplots(1,2,figsize=(14,6.5),sharex=True)
title(fig,"Hybrid gains are not uniform across individual searches",
      "Per-query difference: Hybrid score minus Dense-plot score")
fig.subplots_adjust(left=.18,right=.97,top=.80,bottom=.16,wspace=.50)
for ax,(intent,k,heading) in zip(axs,[
    ("known-item","RR_at_10","Known-item · change in RR@10"),
    ("exploratory","pooled_nDCG_at_10","Exploratory · change in nDCG@10")]):
    subset=[q for q in queries if q["type"]==intent]
    groups=sorted({q["group_id"] for q in subset})
    ax.axvspan(-1,0,color="#FAEFE8",zorder=0); ax.axvspan(0,1,color="#EAF4F7",zorder=0)
    ax.axvline(0,color="#60788A",lw=1.3)
    for l,label,offset in [("en","English",-.12),("zh","Chinese",.12)]:
        vals=[]
        for g in groups:
            q=next(q for q in subset if q["group_id"]==g and q["language"]==l)
            qid=q["query_id"]
            vals.append(float(lookup[qid,"Hybrid"][k])-float(lookup[qid,"Dense-plot"][k]))
        ax.scatter(vals,np.arange(len(groups))+offset,s=45,color=lang_color[l],
                   marker="o" if l=="en" else "D",label=label,zorder=3)
    names = {
        "G001":"Project Hail Mary", "G002":"The Wild Robot",
        "G003":"Inside Out 2", "G004":"Flow", "G005":"Dog Man",
        "G006":"Wicked", "G007":"Anora", "G008":"The Substance",
        "G009":"A Minecraft Movie", "G010":"Lilo & Stitch",
        "G011":"Human–animal friendship", "G012":"Space survival",
        "G013":"Family reconciliation", "G014":"Fantasy adventure",
        "G015":"Detective mystery", "G016":"Growing up",
        "G017":"AI / human connection", "G018":"Disaster survival",
        "G019":"Long-distance romance", "G020":"Superheroes"
    }
    ax.set_yticks(range(len(groups)), [names.get(g,g) for g in groups], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(-1.04,1.04); ax.set_xticks([-1,-.5,0,.5,1])
    ax.set_title(heading,loc="left",fontsize=12,pad=10)
    ax.set_xlabel("Dense-plot better   ←   Difference   →   Hybrid better")
    ax.grid(axis="y",color="white",lw=1)
axs[1].legend(frameon=False,loc="lower right")
save(fig,"04_query_level_tradeoffs","Each row is one information need with two language versions. Differences are descriptive, not significance tests.")

# 5. Cumulative retrieval success on a logarithmic rank axis.
fig,ax=plt.subplots(figsize=(10,5.8))
title(fig,"CLIP finds 16 of 40 targets in the first ten results",
      "Cumulative exact-target retrieval success, by image-query source")
fig.subplots_adjust(left=.10,right=.96,top=.78,bottom=.15)
max_rank=max(int(r["rank"]) for r in images)
ks=np.unique(np.r_[1,2,3,5,10,20,50,100,200,500,1000,max_rank,
                   [int(r["rank"]) for r in images]])
for group,label,color,lw in [
    (images,"All queries (n=40)","#173F60",3),
    ([r for r in images if r["source"]=="known-item target"],"Known-item target selection (n=10)","#D07136",2),
    ([r for r in images if r["source"]=="random"],"Random target selection (n=30)","#31918A",2)]:
    if not group: continue
    ys=[mean(int(r["rank"])<=int(k) for r in group) for k in ks]
    ax.step(ks,ys,where="post",label=label,color=color,lw=lw)
for k in [1,10]:
    y=mean(int(r["rank"])<=k for r in images)
    ax.scatter(k,y,color="#173F60",s=55,zorder=4)
    ax.annotate(f"{sum(int(r['rank'])<=k for r in images)}/40 = {y:.1%}",(k,y),
                xytext=(8,-21 if k==1 else 10),textcoords="offset points",fontsize=11,weight="bold")
ax.axvline(10,color="#90A4AE",ls="--",lw=1)
ax.set_xscale("log"); ax.set_xlim(.93,max_rank*1.12); ax.set_ylim(0,1.04)
ax.set_xlabel("Rank cutoff K (log scale)"); ax.set_ylabel("Hit@K")
ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.grid(axis="y",color=grid)
ax.legend(frameon=False,loc="lower right")
save(fig,"05_image_rank_curve","All 40 queries use known image targets; the two source groups differ in how targets were selected. MRR@10 = %.3f." % mean(float(r["RR_at_10"]) for r in images))

# 6. Optional visual error analysis uses the repository's own query and poster files.
examples=[next(r for r in images if r["query_id"]==i) for i in ["IQ01","IQ02","IQ10"]]
def poster(doc_id):
    return Path("data/images/posters")/(doc_id.split(":")[-1]+".jpg")
paths=[(Path("data/images/queries")/(r["query_id"]+".jpg"),poster(r["doc_id"]),poster(r["top1_doc_id"])) for r in examples]
if all(p.is_file() for triple in paths for p in triple):
    from PIL import Image
    fig,axs=plt.subplots(3,3,figsize=(9.5,11))
    title(fig,"Visual similarity does not always identify the correct film",
          "Three actual CLIP retrieval cases: success, near miss, and failure")
    fig.subplots_adjust(left=.06,right=.96,top=.85,bottom=.06,wspace=.12,hspace=.48)
    for i,(r,triple) in enumerate(zip(examples,paths)):
        labels=[f"{r['query_id']} · Query backdrop",
                f"Correct: {r['title_en']}\nRank {r['rank']} · similarity {float(r['target_score']):.3f}",
                f"Top-1: {r['top1_title']}\nSimilarity {float(r['top1_score']):.3f}"]
        for j,(p,label) in enumerate(zip(triple,labels)):
            ax=axs[i,j]
            with Image.open(p) as im: ax.imshow(im.convert("RGB"))
            label="\n".join(fill(line,28) for line in label.splitlines())
            ax.set_title(label,fontsize=10,color="#26729F" if j==1 else ink)
            ax.axis("off")
    save(fig,"06_image_error_examples","Query and poster images are taken from the repository; ranks and scores are from image_results.csv.")
else:
    print("Optional image example panel skipped: repository image files are missing.")

print("Created figures in", OUT)
for p in sorted(OUT.glob("*.png")): print(p.name)
