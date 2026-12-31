"""Reproduce charts from the supplied local benchmark CSVs. Requires matplotlib."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
HERE = Path(__file__).resolve().parent

def read(name):
    with (HERE/name).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

cpu = {int(r["elements"]): r for r in read("cpu_local.csv")}
gpu = sorted(read("gpu_local.csv"), key=lambda r:int(r["elements"]))
n = [int(r["elements"]) for r in gpu]
c = [float(cpu[i]["cpu_ms"]) for i in n]
k = [float(r["gpu_kernel_ms"]) for r in gpu]
e = [float(r["gpu_e2e_ms"]) for r in gpu]
assert all(r["verified"]=="true" for r in [*cpu.values(), *gpu])
blocks=[64,128,256,512,1024]
sweep=[read(f"block_{b}.csv")[0] for b in blocks]
assert all(int(r["threads_per_block"])==b and int(r["elements"])==1048576 and r["verified"]=="true" for b,r in zip(blocks,sweep))
bk=[1000*float(r["gpu_kernel_ms"]) for r in sweep]
be=[float(r["gpu_e2e_ms"]) for r in sweep]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":"#213047","text.color":"#213047","xtick.color":"#42536a","ytick.color":"#42536a"})
blue,green,orange="#3875b9","#11856a","#c16c24"
def styling(ax):
    ax.grid(True, axis="y", which="major", alpha=.18)
    ax.set_axisbelow(True)
def header(fig,title,subtitle):
    fig.text(.08,.95,"BEYOND THE TENSOR  /  WEEK 01",fontsize=10,fontweight="bold",color=blue)
    fig.text(.08,.885,title,fontsize=22,fontweight="bold")
    fig.text(.08,.835,subtitle,fontsize=10,color="#42536a")
def save(fig,name):
    fig.savefig(HERE/(name+".png"),dpi=180,facecolor="white")
    fig.savefig(HERE/(name+".svg"),facecolor="white")
    plt.close(fig)
f,ax=plt.subplots(figsize=(10.2,6.1))
f.subplots_adjust(left=.12,right=.93,top=.73,bottom=.19)
header(f,"GPU compute speed is not application speed","FP32 vector addition · Ryzen 9 5900HX vs. RTX 3070 Laptop GPU · 21 trials per size")
for v,l,col in [(c,"CPU — single software thread",blue),(k,"GPU — kernel events",green),(e,"GPU — transfer-inclusive",orange)]:
    ax.plot(n,v,marker="o",linewidth=2.3,label=l,color=col)
ax.set_xscale("log",base=2);ax.set_yscale("log");ax.set_xticks(n,["1K","16K","65K","1M","16.7M"])
ax.set_xlabel("Vector elements");ax.set_ylabel("Median elapsed time (ms)")
styling(ax);ax.legend(loc="upper left",frameon=False,fontsize=9)
f.text(.08,.055,"Allocation and warm-up excluded. CPU baseline is not a multicore benchmark. Lower is better.",fontsize=9,color="#42536a")
save(f,"cpu_gpu_latency")
f,ax=plt.subplots(figsize=(10.2,6.1))
f.subplots_adjust(left=.12,right=.93,top=.73,bottom=.19)
header(f,"A faster kernel can still lose overall","Speedup = CPU median / GPU median · Above 1× is faster than the CPU baseline")
ax.plot(n,[a/b for a,b in zip(c,k)],marker="o",linewidth=2.3,label="GPU kernel only",color=green)
ax.plot(n,[a/b for a,b in zip(c,e)],marker="o",linewidth=2.3,label="GPU transfer-inclusive",color=orange)
ax.axhline(1,color="#43546a",linestyle="--",linewidth=1.2,label="CPU parity (1×)")
ax.set_xscale("log",base=2);ax.set_yscale("log");ax.set_xticks(n,["1K","16K","65K","1M","16.7M"])
ax.set_xlabel("Vector elements");ax.set_ylabel("Speedup (×)")
styling(ax);ax.legend(loc="upper left",frameon=False,fontsize=9)
ax.annotate(f"{c[-1]/k[-1]:.2f}×",xy=(n[-1],c[-1]/k[-1]),xytext=(-10,9),textcoords="offset points",ha="right",color=green,fontweight="bold")
ax.annotate(f"{c[-1]/e[-1]:.2f}×",xy=(n[-1],c[-1]/e[-1]),xytext=(-10,-17),textcoords="offset points",ha="right",color=orange,fontweight="bold")
f.text(.08,.055,"GPU timing includes different scopes; only the transfer-inclusive line measures the copy-in/copy-out path.",fontsize=9,color="#42536a")
save(f,"cpu_gpu_speedup")
f,(a,b)=plt.subplots(1,2,figsize=(11,6))
f.subplots_adjust(left=.09,right=.95,top=.69,bottom=.18,wspace=.3)
header(f,"Block size changes timing, not logical work","1,048,576 elements · 32,768 logical warps in every launch · Separate timing scopes")
for ax,values,title,unit,colour in [(a,bk,"Kernel only","µs",green),(b,be,"Including transfers","ms",orange)]:
    x=range(len(blocks))
    bars=ax.bar(x,values,color=[colour if v==min(values) else "#afbfce" for v in values],width=.68)
    ax.set_xticks(list(x),[str(t) for t in blocks]);ax.set_xlabel("Threads / block")
    ax.set_ylabel(f"Median elapsed time ({unit})");ax.set_title(title,loc="left",fontweight="bold",pad=12)
    ax.set_ylim(0,max(values)*1.22);styling(ax)
    for p,v in zip(bars,values):
        ax.text(p.get_x()+p.get_width()/2,p.get_height()+max(values)*.025,f"{v:.2f}",ha="center",fontsize=9)
f.text(.08,.055,"Green/orange highlights the lowest observed median, not a statistically proven optimum.",fontsize=9,color="#42536a")
save(f,"block_size_sweep")
