import sys; sys.path.insert(0,'/tmp/claude-2635/-mnt-home-nghosh-lora/8d09fb9c-f2c2-4ced-817d-dfa2c250de87/scratchpad')  # scratch helper
import fitlib
from fitlib import *
def famfit(T,v,Linf,w=1.0):
    # weighted LS fit of A,q at fixed Linf (in loss space)
    def r(p): return w*(v-(Linf+np.exp(p[0])*(T/1000)**(-p[1])))/SIG
    s=least_squares(r,[np.log(max(v[0]-Linf,1e-4)),0.5],bounds=([-30,0],[5,8])); return 2*s.cost,np.exp(s.x[0]),s.x[1]
if __name__=="__main__":
 for TMIN in (1000,2000,3000):
     fitlib.TMIN=TMIN; LL=build(dec,cs); Nc=len(LL['constant'])
     print(f'--- const T>={TMIN}, Nc={Nc}; columns: Linf, chi2_const(unweighted, per-pt sigma={SIG}), chi2_lin0, chi2_cos, q_const, q_lin0, q_cos')
     for Linf in [0.0,0.15,0.25,0.30,0.31,0.32,0.33,0.335,0.34,0.343]:
         row=[]; qs=[]
         for f in ['constant','lin0','cosine']:
             T=np.array(sorted(LL[f]),float); v=np.array([LL[f][t] for t in T])
             c,A,q=famfit(T,v,Linf); row.append(c); qs.append(q)
         print('  %.3f'%Linf,' '.join('%7.2f'%x for x in row),' '.join('%5.2f'%q for q in qs))
