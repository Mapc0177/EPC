"""F1-priority selection of a threshold or a regularized correction to frozen logits."""
import hashlib

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

GRID = np.arange(-1.5, 1.501, 0.125)


def split_mask(hashes):
    return np.array([int(hashlib.sha256(('epc-r3-holdout'+h).encode()).hexdigest()[:16],16)%10<7 for h in hashes])


def metrics(y, score, threshold):
    pred=score>threshold
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(n=len(y),F1=float(f1_score(y,pred)),AP=float(average_precision_score(y,score)),
                TP=int(tp),FP=int(fp),TN=int(tn),FN=int(fn))


def correct_fit(x,b,y,reg):
    mu=x.mean(0);sd=np.maximum(x.std(0),0.01)
    z=np.clip((x-mu)/sd,-5,5)
    z=np.column_stack([z,np.ones(len(z))])
    def loss(w):
        s=b+z@w
        penalty=reg*(w@w)/2
        return np.logaddexp(0,s).sum()-y@s+penalty, z.T@(expit(s)-y)+reg*w
    f=minimize(loss,np.zeros(z.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':300})
    if not f.success:raise ValueError(f.message)
    return dict(mu=mu.tolist(),sd=sd.tolist(),w=f.x.tolist())


def predict(model,x,base,oldhead):
    name=model['name']
    if name in ('round3','threshold'):return base
    if name=='epoch7':return oldhead
    if name=='mean_with_epoch7':return (base+oldhead)/2
    h=model['head']
    z=np.clip((x-np.asarray(h['mu']))/np.asarray(h['sd']),-5,5)
    return base+z@np.asarray(h['w'][:-1])+h['w'][-1]


def select(x,base,oldhead,y,groups):
    folds=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=4102).split(x,y,groups))
    choices=[];best=None
    for i,(name,reg) in enumerate([('round3',None),('epoch7',None),('threshold',None),
                                   ('mean_with_epoch7',None),('line_evidence',80.),('line_evidence',16.)]):
        obj={'name':name}
        if reg is None:
            val=predict(obj,x,base,oldhead)
        else:
            val=np.zeros(len(y))
            for fit,hold in folds:
                obj['head']=correct_fit(x[fit],base[fit],y[fit],reg)
                val[hold]=predict(obj,x[hold],base[hold],oldhead[hold])
            obj['head']=correct_fit(x,base,y,reg)
        # oldhead is centered around the frozen epoch-7 threshold (minus one).
        grid=[0.] if name in ('round3','epoch7') else GRID
        t=max(grid,key=lambda t:(f1_score(y,val>t),-abs(t)))
        stats=metrics(y,val,t)
        obj.update(threshold=float(t),reg=reg)
        choices.append(dict(name=name,reg=reg,threshold=float(t),**stats))
        key=(stats['F1'],stats['AP'],-i)
        if best is None or key>best[0]:
            best=(key,obj)
    return best[1],choices
