"""Original conceptual figures, backed by the sources in ../references.md."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
OUT=Path(__file__).resolve().parent
BG="#101827"; FG="#f1f5f9"; MUT="#a8b8cd"; PANEL="#192638"
CPU="#6ea8fe"; GPU="#45d6aa"; CTRL="#e7a453"; CACHE="#aa94ee"
def canvas(title, subtitle, height=7.5):
    fig,ax=plt.subplots(figsize=(12,height),facecolor=BG)
    ax.set(xlim=(0,1200),ylim=(0,height*100)); ax.axis("off"); ax.set_facecolor(BG)
    fig.subplots_adjust(left=0,right=1,bottom=0,top=1)
    y=height*100
    txt(ax,48,y-33,"BEYOND THE TENSOR  /  WEEK 01",11,MUT,ha="left",weight="bold")
    txt(ax,48,y-77,title,23,FG,ha="left",weight="bold")
    txt(ax,48,y-111,subtitle,12,MUT,ha="left")
    return fig,ax
def txt(ax,x,y,s,size=12,color=FG,ha="center",weight="normal"):
    ax.text(x,y,s,fontsize=size,color=color,ha=ha,va="center",fontweight=weight,family="DejaVu Sans")
def box(ax,x,y,w,h,face=PANEL,edge="#41566e",r=10):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",facecolor=face,edgecolor=edge,linewidth=1.2))
def rect(ax,x,y,w,h,c):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor="none"))
def arrow(ax,x,y,x2,y2,c=MUT):
    ax.add_patch(FancyArrowPatch((x,y),(x2,y2),arrowstyle="-|>",mutation_scale=14,color=c,linewidth=1.5))
def save(fig,name):
    fig.savefig(OUT/(name+".png"),dpi=150,facecolor=BG)
    fig.savefig(OUT/(name+".svg"),facecolor=BG)
    plt.close(fig)
# CPU / GPU: no quantitative area claim.
fig,ax=canvas("CPU vs. GPU: different priorities","Conceptual comparison of architectural emphasis, not a chip floorplan.")
for x, color, label, subtitle in [(48,CPU,"CPU","Low-latency, general-purpose execution"),(620,GPU,"GPU","High aggregate throughput")]:
    box(ax,x,153,532,445,edge=color)
    txt(ax,x+266,565,label,21,color,weight="bold")
    txt(ax,x+266,531,subtitle,12,MUT)
for row in range(2):
    for col in range(2):
        x=77+col*245; y=328-row*111
        box(ax,x,y,230,98,face=BG,edge="#48698a",r=7)
        rect(ax,x+11,y+55,208,29,CTRL); txt(ax,x+115,y+69,"Control",10,BG,weight="bold")
        rect(ax,x+11,y+11,99,35,CACHE); txt(ax,x+60,y+28,"Cache",10,BG,weight="bold")
        rect(ax,x+120,y+11,99,35,GPU); txt(ax,x+170,y+28,"Compute",10,BG,weight="bold")
box(ax,77,166,475,36,face=CACHE,edge=CACHE,r=4)
txt(ax,314,184,"Shared cache (illustrative)",10,BG,weight="bold")
for row in range(2):
    for col in range(3):
        x=642+col*162;y=322-row*104
        box(ax,x,y,151,93,face=BG,edge="#357864",r=5)
        rect(ax,x+6,y+8,12,76,CTRL)
        rect(ax,x+25,y+69,118,15,CACHE)
        for a in range(4):
            for b in range(5):
                rect(ax,x+25+b*24,y+8+a*14,19,10,GPU)
box(ax,642,166,475,36,face=CACHE,edge=CACHE,r=4)
txt(ax,879,184,"Shared cache (illustrative)",10,BG,weight="bold")
txt(ax,314,471,"Fewer, more complex cores",13,FG,weight="bold")
txt(ax,879,471,"Many parallel execution units",13,FG,weight="bold")
for i,(c,label) in enumerate([(CTRL,"Control"),(CACHE,"Cache"),(GPU,"Compute")]):
    x=315+i*205;rect(ax,x,105,20,20,c);txt(ax,x+30,115,label,11,MUT,ha="left")
txt(ax,600,70,"Both architectures support parallel execution. Resource counts and proportions are illustrative.",11,MUT)
txt(ax,48,30,"Source: NVIDIA CUDA Programming Guide, Introduction (§1.1.2); Intel CPU/GPU architecture comparison.",9,MUT,ha="left")
save(fig,"cpu_vs_gpu")
# CUDA execution: consistent example 4 blocks x 64 threads, 2 illustrative SMs, 2 resident blocks per SM.
fig,ax=canvas("From CUDA launch to GPU execution","Illustrative launch: 4 blocks × 64 threads = 256 logical threads",height=9.0)
box(ax,325,701,550,60,edge=CPU);txt(ax,600,731,"Host launches kernel: <<<4, 64>>>",15,CPU,weight="bold")
arrow(ax,600,700,600,675)
box(ax,48,476,1104,194,edge=CPU)
txt(ax,72,645,"Grid: 4 thread blocks",15,CPU,ha="left",weight="bold")
for b in range(4):
    x=76+b*267
    box(ax,x,497,250,120,face=BG,edge=CPU,r=5)
    txt(ax,x+125,600,f"Block {b}  •  64 threads",10,FG,weight="bold")
    for w in range(2):
        yy=552-w*38
        box(ax,x+9,yy,232,30,face="#203b57",edge="#40658d",r=3)
        txt(ax,x+15,yy+15,f"W{w}",8,CPU,ha="left",weight="bold")
        for j in range(32):
            rect(ax,x+47+j%16*11.6,yy+5+(1-j//16)*11,8.5,8,CPU)
txt(ax,600,462,"Thread blocks are assigned as resources permit",12,MUT)
arrow(ax,310,445,310,419);arrow(ax,890,445,890,419)
for sm in range(2):
    x=48+sm*574
    box(ax,x,111,530,298,edge=GPU)
    txt(ax,x+265,384,f"SM {sm}  •  physical GPU hardware",14,GPU,weight="bold")
    for j in range(2):
        xx=x+19+j*251
        box(ax,xx,302,241,55,face=BG,edge=CPU,r=4)
        txt(ax,xx+120,340,f"Resident block {2*sm+j}",10,CPU,weight="bold")
        txt(ax,xx+120,317,"Warp 0       Warp 1",10,FG)
    arrow(ax,x+265,301,x+265,280)
    box(ax,x+33,236,464,42,face="#674c2e",edge=CTRL,r=4)
    txt(ax,x+265,257,"Warp schedulers issue ready instructions",11,FG,weight="bold")
    arrow(ax,x+265,235,x+265,215)
    for j in range(24):
        rect(ax,x+46+j%12*37,167+j//12*21,30,15,GPU)
    txt(ax,x+265,145,"Execution units",11,MUT)
txt(ax,600,87,"Example mapping only — the scheduler and available resources determine actual placement.",11,MUT)
txt(ax,600,62,"A warp has 32 threads; a block stays on one SM. Logical threads are not physical cores.",11,MUT)
txt(ax,48,25,"Source: NVIDIA CUDA Programming Guide, Programming Model and Hardware Multithreading.",9,MUT,ha="left")
save(fig,"cuda_execution_model")
