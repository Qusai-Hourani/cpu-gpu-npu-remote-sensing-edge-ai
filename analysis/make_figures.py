"""Draws Figures 2 to 7 and S1 to S5 from the result tables (E1 to E21 and two extra tables).

Usage: python make_figures.py EVIDENCE_FOLDER PAUSE_TABLE BATTERY_TABLE
  EVIDENCE_FOLDER  folder with the E*.csv files
  PAUSE_TABLE      results_new/t0_npu_summary.csv
  BATTERY_TABLE    results_new/t5_energy_probe_battery/blocks.csv
The figures are written as PDF files to the current folder. Needs numpy, pandas and matplotlib.
Figure 1 is a diagram drawn by hand in draw.io and is not made here.
"""
import glob, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Liberation Sans','Arial','Helvetica','DejaVu Sans'],'font.size':9,'axes.labelsize':9,'axes.titlesize':9,
    'legend.fontsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','legend.frameon':False,
    'pdf.fonttype':42,'savefig.bbox':'tight','axes.linewidth':.8,'hatch.linewidth':.8})
def panel_letter(ax,letter,dx=-.18,dy=1.02): ax.text(dx,dy,letter,transform=ax.transAxes,fontsize=10,fontweight='bold',va='bottom',ha='left')

if len(sys.argv)!=4: sys.exit(__doc__)
E={os.path.basename(f).split('_')[0]:pd.read_csv(f) for f in glob.glob(os.path.join(sys.argv[1],'E*.csv'))}

# ---- statistics: geometric mean and 95% bootstrap interval over the networks
def gm(x): return float(np.exp(np.mean(np.log(np.asarray(x,float)))))
def ciN(r,n=100000,seed=42):
    l=np.log(np.asarray(r,float)); m=l[np.random.default_rng(seed).integers(0,len(l),(n,len(l)))].mean(1); return tuple(np.exp(np.percentile(m,[2.5,97.5])))

# ---- one colour and marker for each path in every figure
ST={'ort_ov_npu':('NPU, OpenVINO','#8E1B7A','o',True),'ort_ov_npu_int8':('NPU, OpenVINO, INT8','#8E1B7A','o',False),
 'ort_cuda':('GPU, ONNX Runtime','#C2570C','^',True),'torch_cuda':('GPU, PyTorch','#D98A3A','v',True),
 'ort_ov_cpu':('CPU, OpenVINO','#1F5A96','s',True),'ort_ov_cpu_int8':('CPU, OpenVINO, INT8','#1F5A96','s',False),'torch_cpu':('CPU, PyTorch','#5F93C4','D',True)}
NM={'convnext_tiny':'ConvNeXt-Tiny','efficientnet_b0':'EfficientNet-B0','efficientnet_v2_s':'EfficientNetV2-S','mambaout_kobe':'MambaOut-Kobe','mobilenet_v2':'MobileNetV2','mobilenet_v3_large':'MobileNetV3-L','mobilenet_v3_small':'MobileNetV3-S','repvit_m0_9':'RepViT-M0.9','resnet18':'ResNet18','shufflenet_v2_x1_0':'ShuffleNetV2','shvit_s4':'SHViT-S4','starnet_s4':'StarNet-S4'}
MO=sorted(NM,key=lambda m:NM[m].lower()); D3=['EuroSAT','AID','RESISC45']
def mk(p,ms=5):
    n,c,m,f=ST[p]; return dict(color=c,marker=m,ms=ms,mfc=c if f else 'white',mec=c,mew=1.1,ls='none')
def logax(a,ticks,which='x'):
    ax_=getattr(a,which+'axis'); ax_.set_major_locator(FixedLocator(ticks)); ax_.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}')); ax_.set_minor_locator(NullLocator())

# ---- data for the figures
e5,e8,e9,e13,e16=E['E5'],E['E8'],E['E9'],E['E13'],E['E16']
R={}; T2=[]
for scr,col in (('on','median_ms'),('off','screen_off_median_ms_s02_s10')):
    for pa in (0,5,20):
        w=e5[e5.pause_target_ms==pa].pivot(index='model',columns='path',values=col)
        for o in ('torch_cpu','ort_ov_cpu','torch_cuda','ort_cuda'):
            r=w.ort_ov_npu/w[o]; c=ciN(r); R[scr,o,pa]=(gm(r),*c,r); T2.append((scr,pa,o,gm(r),*c))
T2=pd.DataFrame(T2,columns='screen pause other ratio lo hi'.split())
W0=e5[e5.pause_target_ms==0].pivot(index='model',columns='path',values='median_ms')[['torch_cpu','ort_ov_cpu','torch_cuda','ort_cuda','ort_ov_npu']]
def grp(r):
    o,u=r.operator_type,r.npu_unit
    if u=='DPU' and o in('Convolution','GroupConvolution','MatMul'): return 'conv'
    if o=='Concat' and r.share_of_active_time>.5: return 'concat'
    if o in('Gelu','HSwish','Swish','Sigmoid','HardSigmoid','Softmax'): return 'act'
    if o=='MVN': return 'norm'
    if u=='Shave' and o=='Multiply': return 'shmul'
    return 'other'
s7=E['E7'].copy(); s7['g']=s7.apply(grp,axis=1); S=s7.pivot_table(index='model',columns='g',values='share_of_active_time',aggfunc='sum').fillna(0); prof=E['E6'].set_index('model')
G=[('conv','Convolution, matrix product','#3E6FA3',''),('act','Activations (SHAVE)','#8E1B7A',''),('norm','Layer normalisation (SHAVE)','#D07FBF',''),('shmul','Multiply (SHAVE)','#EBC6E3',''),('other','Other','#C8C8C8',''),('concat','Labelled Concat, unclear','#FFFFFF','////')]
off={'efficientnet_v2_s':(-10,8,'right',0),'shvit_s4':(-7,3,'right',0),'repvit_m0_9':(7,-7,'left',0),'starnet_s4':(7,-7,'left',0),'resnet18':(0,-15,'center',0),'convnext_tiny':(38,-14,'left',1),'mambaout_kobe':(-30,22,'center',1)}
w9=e9[e9.pause_target_ms==0].pivot(index='model',columns='path',values='median_ms')
LB={0:{'resnet18':(0,-15,'center'),'efficientnet_v2_s':(-7,-3,'right'),'mambaout_kobe':(4,-16,'center'),'shvit_s4':(-4,15,'left'),'repvit_m0_9':(8,-3,'left'),'mobilenet_v2':(2,8,'right'),'mobilenet_v3_small':(8,-6,'left')},
    1:{'resnet18':(-2,-15,'left'),'efficientnet_v2_s':(-16,-36,'center'),'convnext_tiny':(-14,-56,'center'),'repvit_m0_9':(8,-3,'left'),'shufflenet_v2_x1_0':(4,9,'center'),'mobilenet_v3_small':(8,-6,'left'),'mobilenet_v2':(-2,10,'center')}}
P=pd.concat([E['E10'],E['E17'].assign(dataset='HSRS-SC')],ignore_index=True).fillna({'to_device_ms':0}); P['prep']=P.decode_ms+P.prepare_ms; P['move']=P.to_device_ms+P.output_ms
ok=P[~((P.model=='shufflenet_v2_x1_0')&(P.path=='ort_ov_npu_int8'))]  # this INT8 file gives one class for every image on the NPU
M=P[P.model!='shufflenet_v2_x1_0'].groupby(['dataset','path'])[['prep','move','inference_ms','total_ms']].mean()
Fm=ok.loc[ok.groupby(['dataset','model']).total_ms.idxmin()].pivot(index='model',columns='dataset',values='path')
o4=Fm.isin(['ort_ov_npu','ort_ov_npu_int8']).sum(axis=1).sort_values(kind='stable').index
paths=['torch_cpu','torch_cuda','ort_ov_cpu','ort_ov_npu','ort_ov_npu_int8','ort_ov_cpu_int8','ort_cuda']; SG=[('prep','#BDBDBD'),('move','#4D4D4D'),('inference_ms',None)]
SH={'ort_cuda':'GPU, ONNX','ort_ov_cpu_int8':'CPU INT8','ort_ov_npu':'NPU','ort_ov_npu_int8':'NPU INT8'}; FC={'ort_cuda':'#F3CDA8','ort_ov_cpu_int8':'#BCD3EA','ort_ov_npu':'#8E1B7A','ort_ov_npu_int8':'#D9A5CD'}
D4=[('EuroSAT','EuroSAT, 3 bands'),('AID','AID, 3 bands'),('RESISC45','RESISC45, 3 bands'),('HSRS-SC','HSRS-SC, 48 bands')]
W13=e13[e13.pause_target_ms==0].pivot(index='model',columns=['path','inputs'],values='median_of_session_medians_ms')
q14=E['E14']; f5=q14[(q14.comparison=='learn48-rgb3')&(q14.images=='folds 1-5')].set_index('model').sort_values('diff_pp'); yy=np.arange(12)+1.4
REC=dict(d=.05,lo=-.29,hi=.41)  # mean of 12 networks over five folds; the interval is a bootstrap over the 735 groups of tiles, made from the prediction files
order=['torch_cpu','ort_ov_cpu','ort_ov_cpu_int8','ort_cuda','torch_cuda','ort_ov_npu_int8','ort_ov_npu']
t0=pd.read_csv(sys.argv[2]); B0=t0[(t0.block=='B')&(t0.gap_type=='busy')]; A0=t0[(t0.block=='A')&(t0.model_dataset=='EuroSAT')]
ms=['mobilenet_v2','resnet18','repvit_m0_9','convnext_tiny']; CC=['#8E1B7A','#1F5A96','#C2570C','#4D4D4D']; MK=['o','s','^','D']
FIVE=['ort_ov_npu','ort_cuda','ort_ov_cpu','torch_cuda','torch_cpu']; acc={'ort_ov_npu':'npu_fp32_acc','ort_ov_cpu':'cpu_fp32_acc','torch_cpu':'torch_cuda_acc','torch_cuda':'torch_cuda_acc','ort_cuda':'torch_cuda_acc'}
def score(pause,wa,mode):  # combined score of accuracy and latency, Supplementary Note S4
    w=e5[e5.pause_target_ms==pause].pivot(index='model',columns='path',values='median_ms'); out=[]
    for dd in D3:
        z=e8[e8.dataset==dd].set_index('model'); T_=pd.DataFrame([(m,p,z.loc[m,acc[p]],w.loc[m,p]) for m in w.index for p in FIVE],columns=['m','p','a','l'])
        if mode=='minmax': sa=(T_.a-T_.a.min())/(T_.a.max()-T_.a.min()); sl=(T_.l.max()-T_.l)/(T_.l.max()-T_.l.min())
        else: n=len(T_); sa=(T_.a.rank()-1)/(n-1); sl=((-T_.l).rank()-1)/(n-1)
        T_['s']=wa*sa+(1-wa)*sl; out.append(T_.groupby('p').s.mean())
    return pd.concat(out,axis=1).mean(axis=1)

# ================ fig2_latency
# Shows: fig2_latency.pdf: Latency by path: dot plot of latency per network on five paths, and NPU latency divided by each other path at pauses of 0, 5 and 20 ms, display on and off. The NPU lead shrinks as the pause grows.
# Methods: fig2_latency.pdf
# 1. Each point on the left is the median latency of one network on one path, with no pause between calls and the display on.
# 2. On the right, each thin line is one network: NPU latency divided by the latency of the named path.
# 3. Thick lines are geometric means over the 12 networks; bars are 95% bootstrap intervals over the networks.
# 4. Filled circles are the run with the display on, open circles the repeat with the display off.
fig=plt.figure(figsize=(7.2,4.4)); L=fig.add_gridspec(1,1,left=.14,right=.46,top=.9,bottom=.12); Q=fig.add_gridspec(2,2,left=.575,right=.985,top=.9,bottom=.12,wspace=.1,hspace=.25)
a=fig.add_subplot(L[0]); o=W0.ort_ov_npu.sort_values(ascending=False).index
for i,m in enumerate(o): a.plot([W0.loc[m].min(),W0.loc[m].max()],[i,i],color='#E2E2E2',lw=1.4,zorder=0)
for p in ('torch_cpu','torch_cuda','ort_ov_cpu','ort_cuda','ort_ov_npu'): a.plot(W0.loc[o,p],range(12),**mk(p,5.2))
a.set_xscale('log'); a.set_xlim(.62,36); logax(a,[1,2,5,10,20]); a.set_yticks(range(12),[NM[m] for m in o]); a.tick_params(axis='y',length=0); a.set_ylim(-.6,11.6); a.set_xlabel('Latency (ms), no pause')
a.grid(axis='x',color='#EDEDED',lw=.6); a.set_axisbelow(True); B=None
G2={(s_,o_,pa):T2[(T2.screen==s_)&(T2.other==o_)&(T2.pause==pa)].iloc[0] for s_ in('on','off') for o_ in('torch_cpu','ort_ov_cpu','torch_cuda','ort_cuda') for pa in(0,5,20)}
for k,(p,t) in enumerate((('torch_cpu','÷ CPU, PyTorch'),('ort_ov_cpu','÷ CPU, OpenVINO'),('torch_cuda','÷ GPU, PyTorch'),('ort_cuda','÷ GPU, ONNX Runtime'))):
    c=fig.add_subplot(Q[k//2,k%2]); B=B or c
    c.axhline(1,color='#6B6B6B',lw=.9,ls=(0,(4,2)),zorder=1)
    c.plot([0,1,2],np.array([R['on',p,q][3].values for q in (0,5,20)]),color='#D9BFD4',lw=.7,zorder=0)
    for scr,ofs,f_ in (('off',.13,False),('on',-.07,True)):
        g=np.array([[G2[scr,p,q].ratio,G2[scr,p,q].lo,G2[scr,p,q].hi] for q in (0,5,20)],float)
        c.errorbar(np.arange(3)+ofs,g[:,0],yerr=[g[:,0]-g[:,1],g[:,2]-g[:,0]],color='#8E1B7A',lw=1.5 if f_ else 1,ls='-' if f_ else (0,(3,2)),marker='o',ms=4.6,mfc='#8E1B7A' if f_ else 'white',mew=1.1,elinewidth=1.1,zorder=3 if f_ else 2)
    c.set_yscale('log'); c.set_ylim(.085,5); logax(c,[.1,.2,.5,1,2,4],'y'); c.set_xlim(-.35,2.4); c.set_xticks([0,1,2],['0','5','20']); c.set_title(t,fontsize=9)
    if k%2: c.tick_params(labelleft=False)
    if k<2: c.tick_params(labelbottom=False)
fig.text(.78,.03,'Pause between calls (ms)',ha='center',fontsize=9); fig.text(.52,.51,'NPU latency ÷ other path',rotation=90,va='center',ha='center',fontsize=9)
h=[Line2D([],[],**mk(p,5),label=ST[p][0]) for p in ('ort_ov_npu','ort_cuda','torch_cuda','ort_ov_cpu','torch_cpu')]
fig.legend(handles=h,loc='upper left',ncol=2,bbox_to_anchor=(.02,1.09),columnspacing=1,handletextpad=.3)
h2=[Line2D([],[],color='#8E1B7A',marker='o',ms=4.6,lw=1.5,label='Mean, display on'),Line2D([],[],color='#8E1B7A',marker='o',mfc='white',ms=4.6,lw=1,ls=(0,(3,2)),label='Mean, display off'),Line2D([],[],color='#D9BFD4',lw=1,label='One network, display on'),Line2D([],[],color='#6B6B6B',lw=.9,ls=(0,(4,2)),label='Equal latency')]
fig.legend(handles=h2,loc='upper right',ncol=2,bbox_to_anchor=(1.0,1.075),columnspacing=1,handletextpad=.5)
panel_letter(a,'a',dx=-.4,dy=1.01); panel_letter(B,'b',dx=-.4,dy=1.04)
fig.savefig('fig2_latency.pdf'); plt.close(fig)

# ================ fig3_operators
# Shows: fig3_operators.pdf: Operator-level view: stacked bars of NPU active time by operator group for 12 models, and PyTorch GPU latency against the number of GPU kernels. GPU latency rises by 16 microseconds per kernel.
# Methods: fig3_operators.pdf
# 1. Operator times come from the NPU profiler with no pause between calls, summed by operator group and divided by each model's total active time.
# 2. Active time is added over units that work in parallel, so a share of it is not a share of latency.
# 3. For SHViT-S4 the profiler files most of the time under the name Concat, which may hide other operators, so it is hatched.
# 4. On the right, each point is one model on PyTorch GPU: median latency against the number of GPU kernels started per image.
# 5. The line is a least-squares fit; the point's shade is the part of the latency in which the GPU computes.
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,3.8),gridspec_kw=dict(width_ratios=[1.1,1],wspace=.24))
o=S.assign(k=S.act+S.norm+S.shmul).sort_values(['k','conv'],ascending=[True,False]).index; left=np.zeros(12)
for g_,l,c,ht in G:
    v=S.loc[o,g_].values*100; a.barh(range(12),v,left=left,color=c,hatch=ht,edgecolor='#8A8A8A' if ht else 'white',lw=.5,label=l,height=.74); left+=v
a.set_yticks(range(12),[NM[m] for m in o]); a.tick_params(axis='y',length=0); a.set_xlim(0,101); a.set_xticks([0,25,50,75,100]); a.set_xlabel('Share of NPU active time (%)'); a.set_ylim(-.6,11.6)
a.legend(loc='lower left',bbox_to_anchor=(-.36,1.03),ncol=2,columnspacing=1,handlelength=1.2,handletextpad=.4)
X_=prof.gpu_kernels; Y_=prof.gpu_latency_ms; k=np.polyfit(X_,Y_,1); xs=np.array([70,640]); b.plot(xs,np.polyval(k,xs),color='#9A9A9A',lw=1,zorder=0)
sc=b.scatter(X_,Y_,c=prof.gpu_busy_share_of_latency*100,cmap='Oranges',vmin=0,vmax=60,s=42,edgecolor='#7A3405',lw=.9,zorder=2)
for m,(dx,dy,ha,ar) in off.items(): b.annotate(NM[m],(X_[m],Y_[m]),(dx,dy),textcoords='offset points',ha=ha,fontsize=8,arrowprops=dict(arrowstyle='-',color='#8A8A8A',lw=.6,shrinkB=3) if ar else None)
b.set_xlim(0,665); b.set_ylim(0,11.4); b.set_xlabel('GPU kernels started per image'); b.set_ylabel('PyTorch GPU latency (ms)'); b.text(655,.45,f'Line: {k[0]*1000:.0f} µs per kernel',fontsize=8,color='#5A5A5A',ha='right')
cb=fig.colorbar(sc,ax=b,location='top',shrink=.75,aspect=26,pad=.04); cb.set_label('GPU computing, share of latency (%)',fontsize=8); cb.set_ticks([0,20,40,60]); cb.outline.set_visible(False)
panel_letter(a,'a',dx=-.38,dy=1.0); panel_letter(b,'b',dx=-.16)
fig.savefig('fig3_operators.pdf'); plt.close(fig)

# ================ fig4_int8
# Shows: fig4_int8.pdf: INT8 against FP32: accuracy change against latency ratio for 12 networks, NPU and CPU panels. INT8 makes 11 of 12 networks faster on the CPU; on the NPU the gain depends on the network and ShuffleNetV2 fails.
# Methods: fig4_int8.pdf
# 1. Across: latency of the INT8 file divided by its FP32 version on the same device, no pause between calls.
# 2. Up: mean change in test accuracy over EuroSAT, AID and RESISC45; thin bars run from the worst to the best dataset.
# 3. INT8 files use the final recipe: first convolution, depthwise convolutions and batch normalisations stay in floating point.
# 4. ShuffleNetV2 on the NPU gives one class for every image and is drawn at the lower edge, off scale.
LB[1]['efficientnet_v2_s']=(0,28,'center'); LB[1]['convnext_tiny']=(-14,-56,'center'); LB[1]['shufflenet_v2_x1_0']=(9,-3,'left'); LB[1]['repvit_m0_9']=(0,-79,'center')
fig,ax=plt.subplots(1,2,figsize=(7.2,3.9),sharey=True); fig.subplots_adjust(wspace=.1)
for kk,(c,dev,p) in enumerate(zip(ax,('npu','cpu'),('ort_ov_npu','ort_ov_cpu'))):
    v=e8.pivot(index='model',columns='dataset',values=f'{dev}_int8_minus_fp32_pp'); xr=w9[p+'_int8']/w9[p]
    c.axvspan(.2,1,color='#F4F4F4',zorder=0); c.axvline(1,color='#6B6B6B',lw=.9,ls=(0,(4,2)),zorder=1); c.axhline(0,color='#C9C9C9',lw=.8,zorder=1)
    for m in NM:
        if dev=='npu' and m=='shufflenet_v2_x1_0':
            c.plot(xr[m],-5.25,marker='X',ms=8,color=ST[p][1],ls='none'); c.annotate('ShuffleNetV2 fails\n(−91 points)',(xr[m],-5.25),(9,0),textcoords='offset points',fontsize=8,va='center'); continue
        c.plot([xr[m]]*2,[v.loc[m].min(),v.loc[m].max()],color=ST[p][1],lw=1,alpha=.5,zorder=2); c.plot(xr[m],v.loc[m].mean(),**mk(p,5.6),zorder=3)
        if m in LB[kk]: dx,dy,ha=LB[kk][m]; c.annotate(NM[m],(xr[m],v.loc[m].mean()),(dx,dy),textcoords='offset points',ha=ha,fontsize=8)
    c.set_xscale('log'); logax(c,[.4,.6,.8,1,1.5,2]); c.set_xlim(.31,2.35); c.set_ylim(-5.8,1.2); c.set_title({'npu':'NPU, OpenVINO','cpu':'CPU, OpenVINO'}[dev]); c.text(.325,.83,'INT8 faster',fontsize=8,color='#5A5A5A'); c.set_xlabel('Latency, INT8 ÷ FP32')
ax[0].set_ylabel('Accuracy, INT8 minus FP32 (points)'); panel_letter(ax[0],'a',dx=-.13); panel_letter(ax[1],'b',dx=-.07)
fig.savefig('fig4_int8.pdf'); plt.close(fig)

# ================ fig5_pipeline
# Shows: fig5_pipeline.pdf: Encoded image to class: stacked bars of mean time by stage for seven paths on four datasets, and a map of the fastest path per model and dataset. INT8 on the CPU is fastest in 22 of 36 RGB cases, and the NPU in none of the 48-band cases.
# Methods: fig5_pipeline.pdf
# 1. Time runs from the encoded image file, already in memory, to the predicted class; reading from disk is not included.
# 2. It is split into preparing the image, copies that are timed separately (PyTorch on the GPU) with the choice of the class, and inference (with the copies on the ONNX paths).
# 3. Bars are means over 11 models. ShuffleNetV2 is left out of the bars because its INT8 version fails on the NPU.
# 4. The map shows the path with the lowest total time for each of the 12 models; the failed ShuffleNetV2 case could not win.
# 5. The 48-band test used other process settings than the three RGB tests, so compare paths only inside one dataset.
fig=plt.figure(figsize=(7.05,5.4)); gs=fig.add_gridspec(2,4,height_ratios=[1,1.45],hspace=.55,wspace=.12)
for j,(d_,t) in enumerate(D4):
    c=fig.add_subplot(gs[0,j]); A4=c if j==0 else A4
    for i,p in enumerate(paths):
        l=0
        for g_,col in SG:
            v=M.loc[(d_,p),g_]; int8=p.endswith('int8') and g_=='inference_ms'
            c.barh(i,v,left=l,height=.72,color=(('white' if int8 else ST[p][1]) if col is None else col),edgecolor=ST[p][1] if col is None else 'none',hatch='/////' if int8 else '',lw=.8 if col is None else 0); l+=v
    c.set_title(t,fontsize=9); c.set_yticks(range(7),[ST[p][0] for p in paths] if j==0 else []); c.tick_params(axis='y',length=0); c.set_ylim(-.6,6.6); c.set_xlim(0,30 if j==3 else 15); c.set_xticks([0,10,20,30] if j==3 else [0,5,10,15])
    if j<3: c.set_xticklabels(['0','5','10','15' if j==2 else ''])
fig.text(.53,.558,'Mean time per image (ms)',ha='center',fontsize=9)
fig.legend(handles=[Patch(color='#BDBDBD',label='Decode, resize, normalise'),Patch(color='#4D4D4D',label='Separate copies, class selection'),Patch(fc='#8A8A8A',ec='#8A8A8A',label='Inference (path colour)'),Patch(fc='white',ec='#8A8A8A',hatch='/////',label='Inference, INT8')],loc='upper center',ncol=4,bbox_to_anchor=(.5,.99),columnspacing=1.2,handletextpad=.4)
b=fig.add_subplot(gs[1,:])
for j,(d_,_) in enumerate(D4):
    for i,m in enumerate(o4):
        p=Fm.loc[m,d_]; x_=j+(.12 if j==3 else 0); b.add_patch(plt.Rectangle((x_+.02,i-.44),.96,.88,fc=FC[p],ec='none')); b.text(x_+.5,i-.03,SH[p],ha='center',va='center',fontsize=8,color='white' if p=='ort_ov_npu' else 'black')
b.set_xlim(0,4.14); b.set_ylim(-.55,11.55); b.set_yticks(range(12),[NM[m] for m in o4]); b.set_xticks([.5,1.5,2.5,3.62],[t for _,t in D4]); b.xaxis.tick_top(); b.tick_params(length=0); [s_.set_visible(False) for s_ in b.spines.values()]
panel_letter(A4,'a',dx=-.95,dy=1.05); panel_letter(b,'b',dx=-.17,dy=1.03)
fig.savefig('fig5_pipeline.pdf'); plt.close(fig)

# ================ fig6_bands
# Shows: fig6_bands.pdf: 48 against 3 bands: accuracy difference per network with intervals over five folds, and latency ratio per path. The extra bands add 0.05 points on average and slow the NPU by 1.72 times.
# Methods: fig6_bands.pdf
# 1. Left: test accuracy with 48 bands (trained so that the extra bands are used) minus accuracy with 3 bands, all 1,385 images, each tested once over five folds.
# 2. Bars are 95% bootstrap intervals over the 735 groups of tiles; the interval of the mean is taken from the project record.
# 3. Right: latency with 48 bands divided by latency with 3 bands, no pause; small marks are single networks.
# 4. Large marks are geometric means with 95% bootstrap intervals over the networks; INT8 on the NPU has 11 networks.
# 5. The cross on PyTorch GPU is ResNet18, whose median was raised by a slow GPU state; it is left out of that mean.
fig,(a,b)=plt.subplots(1,2,figsize=(7.0,3.9),gridspec_kw=dict(width_ratios=[1,1.05],wspace=.68))
a.axvline(0,color='#6B6B6B',lw=.9,ls=(0,(4,2)),zorder=0)
a.errorbar(f5.diff_pp,yy,xerr=[f5.diff_pp-f5.ci95_low_pp,f5.ci95_high_pp-f5.diff_pp],fmt='o',color='#4D4D4D',ms=4.6,elinewidth=1.1)
a.errorbar([REC['d']],[0],xerr=[[REC['d']-REC['lo']],[REC['hi']-REC['d']]],fmt='D',color='black',ms=6,elinewidth=1.8); a.axhline(.7,color='#C9C9C9',lw=.7)
a.set_yticks([0,*yy],['Mean of 12',*[NM[m] for m in f5.index]]); a.tick_params(axis='y',length=0); a.set_ylim(-.7,13); a.set_xlim(-3,3.4); a.set_xticks([-2,-1,0,1,2,3]); a.set_xlabel('Accuracy, 48 minus 3 bands (points)')
b.axvline(1,color='#6B6B6B',lw=.9,ls=(0,(4,2)),zorder=0)
for i,p in enumerate(order):
    v=(W13[p]['bands48']/W13[p]['bands3']).copy()
    if p=='ort_ov_npu_int8': v=v.drop('shufflenet_v2_x1_0')
    if p=='torch_cuda': b.plot(v['resnet18'],i-.24,marker='x',ms=5,color='#7A3405',ls='none',mew=1.2); v=v.drop('resnet18')
    v=v.sort_values(); b.plot(v,i-.24+np.resize([-.07,.07],len(v)),marker='o',ms=3,color=ST[p][1],alpha=.55,ls='none',mew=0)
    lo_,hi_=ciN(v); g_=gm(v); b.errorbar([g_],[i+.16],xerr=[[g_-lo_],[hi_-g_]],elinewidth=1.4,ecolor=ST[p][1],**{**mk(p,6.4)})
b.set_xscale('log'); logax(b,[1,1.25,1.5,2,2.5]); b.set_xlim(.94,2.75); b.set_yticks(range(7),[ST[p][0] for p in order]); b.tick_params(axis='y',length=0); b.set_ylim(-.6,6.6); b.set_xlabel('Latency, 48 ÷ 3 bands, no pause'); b.grid(axis='x',color='#EDEDED',lw=.6); b.set_axisbelow(True)
fig.legend(handles=[Line2D([],[],marker='o',color='#8A8A8A',ls='none',ms=3,label='One network'),Line2D([],[],marker='x',color='#7A3405',ls='none',ms=5,label='Left out: slow GPU state')],loc='upper right',ncol=2,bbox_to_anchor=(.92,.98),columnspacing=1,handletextpad=.3)
panel_letter(a,'a',dx=-.45,dy=1.02); panel_letter(b,'b',dx=-.56,dy=1.02)
fig.savefig('fig6_bands.pdf'); plt.close(fig)

# ================ fig7_energy
# Shows: fig7_energy.pdf: Energy and speed: scatter of energy per image against images per second for seven paths, with lines of equal power; and NPU energy beside the best CPU or GPU path per model. The NPU uses least energy for all 12 models.
# Methods: fig7_energy.pdf
# 1. Energy per image and images per second are medians of three sessions, read from the finished energy run.
# 2. Energy is processor plus GPU, from the laptop's sensors, with back-to-back calls and prepared images.
# 3. Lines of equal power join points where energy per image times images per second is the same.
# 4. The INT8 NPU result of ShuffleNetV2 is left out because it gives one class for every image.
# 5. The right panel compares the NPU with the CPU or GPU path that used least energy for that model; bars show the lowest and highest session.
en=E['E20']; Emj=en.pivot(index='model',columns='path',values='mj_per_image'); lo=en.pivot(index='model',columns='path',values='mj_per_image_min'); hi=en.pivot(index='model',columns='path',values='mj_per_image_max')
oth=Emj[[c for c in Emj if 'npu' not in c]]; best=oth.idxmin(axis=1); rat=(Emj.ort_ov_npu/oth.min(axis=1)).sort_values(ascending=False)
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,4.1),gridspec_kw=dict(width_ratios=[1.15,1],wspace=.56))
x5=np.array([12,2500]); a.set_xscale('log');a.set_yscale('log'); a.set_xlim(14,2000); a.set_ylim(15,7500)
for w in (25,50,100): a.plot(x5,w*1000/x5,color='#B5B5B5',lw=.8,zorder=0); a.text(24,w*1000/24,f'{w} W',fontsize=8,color='#5A5A5A',va='center',ha='center',bbox=dict(fc='white',ec='none',pad=1.2))
for p in ('torch_cpu','ort_ov_cpu','ort_ov_cpu_int8','torch_cuda','ort_cuda','ort_ov_npu_int8','ort_ov_npu'):
    d=en[(en.path==p)&~((en.path=='ort_ov_npu_int8')&(en.model=='shufflenet_v2_x1_0'))]; a.plot(d.images_per_s,d.mj_per_image,**mk(p,4.8))
logax(a,[30,100,300,1000]); logax(a,[20,50,100,200,500,1000,2000,5000],'y'); a.set_xlabel('Images per second'); a.set_ylabel('Energy per image (mJ)')
h=[Line2D([],[],**mk(p,4.8),label=ST[p][0]) for p in ('ort_ov_npu','ort_ov_npu_int8','ort_cuda','torch_cuda','ort_ov_cpu','ort_ov_cpu_int8','torch_cpu')]
fig.legend(handles=h,loc='upper center',ncol=4,bbox_to_anchor=(.5,1.05),columnspacing=1.2,handletextpad=.3)
for i,m in enumerate(rat.index):
    q=best[m]; b.plot([Emj.ort_ov_npu[m],Emj[q][m]],[i,i],color='#C9C9C9',lw=1.6,zorder=0)
    for p in ('ort_ov_npu',q): b.plot([lo[p][m],hi[p][m]],[i,i],color=ST[p][1],lw=2.6,alpha=.45,solid_capstyle='butt',zorder=1); b.plot(Emj[p][m],i,**mk(p,5.2),zorder=2)
    b.text(1.03,i,f'{rat[m]:.2f}',transform=b.get_yaxis_transform(),va='center',fontsize=8)
b.text(1.03,11.75,'NPU ÷\nbest other',transform=b.get_yaxis_transform(),fontsize=8,va='bottom')
b.set_xscale('log'); b.set_xlim(20,760); logax(b,[25,50,100,200,500]); b.set_ylim(-.6,11.6); b.set_yticks(range(12),[NM[m] for m in rat.index]); b.tick_params(axis='y',length=0)
b.set_xlabel('Energy per image (mJ)'); b.grid(axis='x',color='#EDEDED',lw=.6); b.set_axisbelow(True)
panel_letter(a,'a',dx=-.2); panel_letter(b,'b',dx=-.5)
fig.savefig('fig7_energy.pdf'); plt.close(fig)

# ================ figS1_pause
# Shows: figS1_pause.pdf: Pause and NPU latency: line plot of latency against pause length for four models, and latency with EuroSAT or AID images decoded between calls. Latency rises with the pause in every model.
# Methods: figS1_pause.pdf
# 1. Left: images were kept in memory and the program waited a set time between calls; marks are medians of the round medians.
# 2. Right: the same EuroSAT model was timed while EuroSAT or AID images were decoded between calls.
# 3. AID files are larger and take longer to decode, so the pause between calls is longer.
# 4. Bars show the lowest and highest round.
fig,(a,b)=plt.subplots(1,2,figsize=(6.9,3.4),gridspec_kw=dict(width_ratios=[1.35,1],wspace=.42)); xs_=[0,1,2,5,10,20]
for m,c_,mm_ in zip(ms,CC,MK):
    d_=B0[B0.model==m].sort_values('gap_target_ms'); y_=d_.median_of_round_medians_ms.values
    a.errorbar(range(6),y_,yerr=[y_-d_.min_round_median_ms.values,d_.max_round_median_ms.values-y_],color=c_,marker=mm_,ms=5,lw=1.4,elinewidth=1); a.annotate(NM[m],(5,y_[-1]),(8,0),textcoords='offset points',color=c_,fontsize=8,va='center')
    u=A0[A0.model==m].set_index('image_dataset'); y2=u.loc[['EuroSAT','AID'],'median_of_round_medians_ms'].values
    b.errorbar([0,1],y2,yerr=[y2-u.loc[['EuroSAT','AID'],'min_round_median_ms'].values,u.loc[['EuroSAT','AID'],'max_round_median_ms'].values-y2],color=c_,marker=mm_,ms=5,lw=1.4,elinewidth=1)
for c in (a,b): c.set_yscale('log'); logax(c,[1,2,3,5,10],'y'); c.set_ylim(.8,17); c.grid(axis='y',color='#EDEDED',lw=.6); c.set_axisbelow(True)
a.set_xticks(range(6),xs_); a.set_xlim(-.25,5.25); a.set_xlabel('Pause between calls (ms)'); a.set_ylabel('NPU latency (ms)'); b.set_xticks([0,1],['EuroSAT\nimages','AID\nimages']); b.set_xlim(-.35,1.35); b.set_xlabel('Images decoded between calls')
panel_letter(a,'a',dx=-.13); panel_letter(b,'b',dx=-.14)
fig.savefig('figS1_pause.pdf'); plt.close(fig)

# ================ figS2_interrupt
# Shows: figS2_interrupt.pdf: GPU slowdown by CPU core: heat map of PyTorch GPU latency for 12 rounds and eight cores. The one slow core in each round is the core that handles the GPU's interrupts.
# Methods: figS2_interrupt.pdf
# 1. The main thread was fixed to one performance core at a time while MobileNetV2 ran on PyTorch GPU.
# 2. Each cell is the median latency of one step.
# 3. The outlined cell marks the core with the most interrupt work in that round, read from Windows' own counters.
e16=E['E16']; q=e16[e16.arm=='scan']; H=q.pivot(index='round',columns='main_thread_cpu',values='median_inference_ms'); ic=q.groupby('round').interrupt_cpu.first()
fig,a=plt.subplots(figsize=(4.6,4.1)); im_=a.imshow(H.values,cmap='Oranges',vmin=1.8,vmax=6.2,aspect='auto')
for i,r_ in enumerate(H.index):
    for j,cp in enumerate(H.columns):
        v=H.loc[r_,cp]; a.text(j,i,f'{v:.1f}',ha='center',va='center',fontsize=8,color='white' if v>4.4 else 'black')
    j=list(H.columns).index(ic[r_]); a.add_patch(plt.Rectangle((j-.5,i-.5),1,1,fill=False,ec='black',lw=1.8,zorder=5,clip_on=False))
a.set_xticks(range(8),H.columns); a.set_yticks(range(12),H.index); a.tick_params(length=0); a.set_xlabel('CPU core of the main thread'); a.set_ylabel('Round'); [s_.set_visible(False) for s_ in a.spines.values()]
cb=fig.colorbar(im_,ax=a,pad=.03,aspect=28); cb.set_label('PyTorch GPU latency (ms), MobileNetV2'); cb.outline.set_visible(False); cb.set_ticks([2,3,4,5,6])
fig.legend(handles=[plt.Rectangle((0,0),1,1,fill=False,ec='black',lw=1.8,label="Core with the most interrupt activity")],loc='upper center',bbox_to_anchor=(.45,.97))
fig.savefig('figS2_interrupt.pdf'); plt.close(fig)

# ================ figS3_score
# Shows: figS3_score.pdf: Deployment score against the weight of accuracy: line plot for five paths at pauses of 0 and 20 ms. The best path changes with the pause and the weight.
# Methods: figS3_score.pdf
# 1. For each dataset, accuracy and latency of all network and path pairs are scaled from 0 to 1 (lowest latency and highest accuracy get 1).
# 2. The score is the weighted mean of the two, averaged over networks and then over the three RGB datasets.
# 3. ONNX Runtime on the GPU and PyTorch on the CPU take the accuracy of PyTorch on the GPU.
fig,ax=plt.subplots(1,2,figsize=(6.9,3.2),sharey=True); fig.subplots_adjust(wspace=.08); wa_=np.linspace(0,1,11)
for c,pa in zip(ax,(0,20)):
    Z=pd.DataFrame({w:score(pa,w,'minmax') for w in wa_})
    for p in FIVE: c.plot(wa_,Z.loc[p],**{**mk(p,4.2),'ls':'-','lw':1.2})
    c.axvline(.6,color='#6B6B6B',lw=.9,ls=(0,(4,2))); c.set_title({0:'No pause',20:'20 ms pause'}[pa]); c.set_xlabel('Weight of accuracy'); c.set_xlim(-.03,1.03)
ax[0].set_ylabel('Score'); fig.legend(handles=[Line2D([],[],**{**mk(p,4.2),'ls':'-','lw':1.2},label=ST[p][0]) for p in FIVE],loc='upper center',ncol=3,bbox_to_anchor=(.5,1.12)); panel_letter(ax[0],'a',dx=-.13); panel_letter(ax[1],'b',dx=-.05)
fig.savefig('figS3_score.pdf'); plt.close(fig)

# ================ figS4_sensor
# Shows: figS4_sensor.pdf: Check of the power sensor on battery: dot plot of the power above idle seen by the battery and by the processor sensor, for one busy CPU core and for the NPU, three rounds each.
# Methods: figS4_sensor.pdf
# 1. The laptop ran on battery; each load ran for 75 seconds after settling, between idle blocks, in three rounds.
# 2. Power above idle is the mean power of the load minus the mean of the idle blocks around it.
# 3. The battery value covers the whole laptop; the processor value comes from the processor's own sensor.
bl=pd.read_csv(sys.argv[3]); q=bl[bl.load!='idle'].copy(); q['rb']=q.battery_w-q.idle_battery_w; q['rp']=q.processor_w-q.idle_processor_w; q['rc']=q.cores_w-q.idle_cores_w
o1=q[q.load=='one_core'].set_index('round'); n1=q[q.load=='ort_ov_npu'].set_index('round'); slope=o1.rb/o1.rc; own=n1.rb-n1.rc*slope; sh=(n1.rp-n1.rc)/own
fig,ax=plt.subplots(1,2,figsize=(5.6,2.9)); fig.subplots_adjust(wspace=.45)
for c,(ld,t,ym) in zip(ax,(('one_core','One busy CPU core',32),('ort_ov_npu','NPU, ConvNeXt-Tiny',9))):
    z=q[q.load==ld]
    for r in z.itertuples(): c.plot([0,1],[r.rb,r.rp],color='#C9C9C9',lw=1,zorder=0)
    c.plot([0]*3,z.rb,'o',color='#4D4D4D',ms=5.5,ls='none'); c.plot([1]*3,z.rp,'s',color='#8E1B7A' if ld!='one_core' else '#1F5A96',ms=5.5,ls='none')
    c.set_xticks([0,1],['Battery','Processor\nsensor']); c.set_xlim(-.45,1.45); c.set_ylim(0,ym); c.set_title(t); c.set_ylabel('Power above idle (W)')
panel_letter(ax[0],'a',dx=-.28); panel_letter(ax[1],'b',dx=-.25)
fig.savefig('figS4_sensor.pdf'); plt.close(fig)

# ================ figS5_accuracy
# Shows: figS5_accuracy.pdf: Accuracy differences in the first series: dot plot of CPU and NPU accuracy minus GPU accuracy for 12 networks and three datasets. All differences are at most 0.10 points.
# Methods: figS5_accuracy.pdf
# 1. Each mark is one network on one dataset in the first measurement series, June 2026.
# 2. The value is the test accuracy on the CPU or NPU path minus that on the GPU path, in percentage points.
e1=E['E1'].copy(); e1['c']=e1.test_accuracy_percent_cpu-e1.test_accuracy_percent_gpu; e1['n']=e1.test_accuracy_percent_npu-e1.test_accuracy_percent_gpu
fig,ax=plt.subplots(1,3,figsize=(6.9,3.3),sharey=True); fig.subplots_adjust(wspace=.08); oo=MO[::-1]
for c,dd in zip(ax,D3):
    z=e1[e1.dataset==dd].set_index('model').loc[oo]; c.axvline(0,color='#6B6B6B',lw=.9,ls=(0,(4,2)),zorder=0)
    c.plot(z.c,np.arange(12)+.14,**mk('torch_cpu',4.4)); c.plot(z.n,np.arange(12)-.14,**mk('ort_ov_npu',4.4)); c.set_title(dd); c.set_xlim(-.125,.125); c.set_xticks([-.1,0,.1]); c.set_ylim(-.6,11.6); c.tick_params(axis='y',length=0); c.grid(axis='x',color='#EDEDED',lw=.6); c.set_axisbelow(True)
ax[0].set_yticks(range(12),[NM[m] for m in oo]); ax[1].set_xlabel('Accuracy minus GPU accuracy (points)')
fig.legend(handles=[Line2D([],[],**mk('torch_cpu',4.4),label='CPU, PyTorch'),Line2D([],[],**mk('ort_ov_npu',4.4),label='NPU, OpenVINO')],loc='upper center',ncol=2,bbox_to_anchor=(.5,1.05))
fig.savefig('figS5_accuracy.pdf'); plt.close(fig)
