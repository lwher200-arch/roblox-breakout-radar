import bisect as b,json,math,os,statistics as s
I=os.environ.get('MAKEFUN_INPUT_DIR','/input');O=os.environ.get('MAKEFUN_OUTPUT_DIR','/output')
os.makedirs(O,exist_ok=True)
if not os.path.isdir(I):exit()
def ts(v):
 p=[(i,math.log(x)) for i,x in enumerate(v) if x>0];m=len(p)
 if m<2:return 1,math.exp(p[0][1]) if m else 0,m
 c=s.median([(p[j][1]-p[i][1])/(p[j][0]-p[i][0]) for i in range(m) for j in range(i+1,m)])
 a=s.median([y-c*x for x,y in p])
 return math.exp(c),math.exp(a+c*(len(v)-1)),m
def gs(g):
 return g*(g**30-1)/(g-1) if abs(g-1)>1e-9 else 30.
def solve(n):
 G=json.load(open(os.path.join(I,n)))['games']
 E=[g for g in G if g['visits']<25000]
 F=sorted(g['favorites']/(g['visits'] or 1) for g in E)
 S=sorted(g['avg_session_min'] for g in E);N=len(E)
 B=[g for g in G if g['visits']>=25000]
 pg=s.median([t[0] for t in (ts(g['daily_visits']) for g in B) if t[2]>=8] or [1])
 W=[sum(g['daily_visits'][i] for g in G) for i in range(len(G[0]['daily_visits']))]
 f=sum(W[:3]);dr=sum(W[-3:])/f if f else 1
 T=500000 if pg<.985 and dr<1.1 else 95000
 R=[]
 for g in E:
  v=g['daily_visits'];gr,tl,m=ts(v)
  z=[x for x in v if x>0]
  lv=min(sum(z[-3:])/len(z[-3:]),1.5*tl) if z else 0
  e=1+(m/(m+4))*(gr-1);e=1+.8*(e-1)
  q=1+.3*(b.bisect_left(F,g['favorites']/(g['visits'] or 1))/N+b.bisect_left(S,g['avg_session_min'])/N-1)
  a=1+(e-1)*q;a=min(max(a,.7),1.18,1.05+.008*m)
  pj=g['visits']+lv*gs(a)
  if pj>=T:R.append((-pj,g['id']))
 R.sort()
 return [i for _,i in R[:10]]
for n in sorted(os.listdir(I)):
 if not n.endswith('.in'):continue
 try:p=solve(n)
 except Exception:p=[]
 open(os.path.join(O,n[:-3]+'.out'),'w').write(json.dumps({'ranked':p})+'\n')
