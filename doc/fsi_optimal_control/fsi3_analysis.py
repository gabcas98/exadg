# usage: fsi3_analysis.py output/<run>/run.log
# Turek-Hron statistics of the monitor-point displacement: mean = (max+min)/2 and
# amplitude = (max-min)/2 per period, periods between upward crossings of the mid value; also writes
# the signal (t, d_x, d_y) to output/<run>/signal.dat
import sys, re
t=[];dx=[];dy=[]
for l in open(sys.argv[1]):
    if l.startswith('FSI monitor point'):
        m=re.findall(r'[-+]?\d\.\d+e[-+]\d+',l); t.append(float(m[0])); dx.append(float(m[1])); dy.append(float(m[2]))
with open(sys.argv[1].replace('run.log','signal.dat'),'w') as f:
    for a in zip(t,dx,dy): f.write('%.10e %.10e %.10e\n'%a)
def periods(T0,s):
    idx=[k for k in range(len(t)) if t[k]>=T0]; tt=[t[k] for k in idx]; ss=[s[k] for k in idx]
    m=0.5*(max(ss)+min(ss)); tz=[]
    for k in range(len(ss)-1):
        if ss[k]<m<=ss[k+1]: tz.append(tt[k]+(m-ss[k])/(ss[k+1]-ss[k])*(tt[k+1]-tt[k]))
    res=[]
    for a,b in zip(tz[:-1],tz[1:]):
        w=[ss[k] for k in range(len(tt)) if a<=tt[k]<b]; res.append((a,b-a,0.5*(max(w)+min(w)),0.5*(max(w)-min(w))))
    return res
mean=lambda v:sum(v)/len(v)
for name,s in (('d_x',dx),('d_y',dy)):
    for T0 in (4.0,5.0,6.0,6.5):
        r=periods(T0,s)
        print('%s t>=%.1f n=%2d: mean %7.3f amp %7.3f freq %.3f Hz | last period: mean %7.3f amp %7.3f freq %.3f'%(name,T0,len(r),1e3*mean([x[2] for x in r]),1e3*mean([x[3] for x in r]),1/mean([x[1] for x in r]),1e3*r[-1][2],1e3*r[-1][3],1/r[-1][1]))
print('d_y amplitude per period from t=2:'); print(' '.join('%.2f:%.2f'%(x[0],1e3*x[3]) for x in periods(2.0,dy)))
