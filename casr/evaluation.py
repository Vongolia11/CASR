"""One final CASR decision rule, shared across all paired datasets.

Utility(x64) = P(y64=1 | x64) - P(y128=1 | x64).
The inner CV estimates if utility sorting is safe; the outer OOF is untouched
until scoring. Independently generated 128-step answers are *candidates*, not
continuations. Budget is maximum, not mandatory. No GT at inference.
"""
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

SEED=20261123;BUDGETS=(.10,.25,.50)

def folds(y,groups,k,seed):
    y=np.asarray(y,dtype=int);groups=np.asarray(groups)
    if len(y)<8 or min(Counter(y).values())<2:raise ValueError('Cannot split: need both classes with at least two samples')
    k=min(k,min(Counter(y).values()))
    if len(np.unique(groups))==len(y):
        res=list(StratifiedKFold(n_splits=k,shuffle=True,random_state=seed).split(np.zeros(len(y)),y))
    else:
        res=list(StratifiedGroupKFold(n_splits=k,shuffle=True,random_state=seed).split(np.zeros(len(y)),y,groups))
    for tr,te in res:
        if set(groups[tr])&set(groups[te]):raise RuntimeError('Group leakage')
    return res

def train_bin(X,y):
    y=np.asarray(y,int)
    if len(set(y))==1:return ('const',float(y.mean()))
    m=make_pipeline(StandardScaler(),LogisticRegression(C=.04,solver='liblinear',max_iter=2500,random_state=SEED))
    m.fit(X,y);return ('fit',m)

def proba(m,X):
    return np.full(len(X),m[1]) if m[0]=='const' else m[1].predict_proba(X)[:,1]

def predict(X64,y64,y128,tr,te):
    m64=train_bin(X64[tr],y64[tr]);m128=train_bin(X64[tr],y128[tr])
    p64=proba(m64,X64[te]);p128=proba(m128,X64[te])
    return p64-p128,p64

def topk(score,ids,budget):
    n=int(round(len(score)*budget));order=np.lexsort((np.asarray(ids).astype(str),-np.asarray(score)))
    mask=np.zeros(len(score),dtype=bool)
    if n:mask[order[:n]]=True
    return mask

def inner_safety(d,tr,outer_index):
    yt=d['y64'][tr];gt=d['groups'][tr]
    try:inner=folds(yt,gt,3,SEED+123+outer_index)
    except ValueError:return False,{'reason':'too few initial errors to estimate utility'}
    scores=[]
    for it,iv in inner:
        ti,vi=tr[it],tr[iv]
        utility,_=predict(d['x'],d['y64'],d['y128'],ti,vi)
        selected=topk(utility,d['ids'][vi],.25)
        scores.append(float(d['gain'][vi][selected].sum())/len(vi))
    enable=np.mean(scores)>0 and sum(v>=0 for v in scores)>=2 and any(v>0 for v in scores)
    return bool(enable),{'inner_fold_net_gain_per_item':scores,'inner_mean_net_gain_per_item':float(np.mean(scores))}

def auroc(y,s):
    return float(roc_auc_score(y,s)) if len(np.unique(y))==2 else None

def evaluate(d,seed=SEED):
    y64,y128,g=d['y64'],d['y128'],d['gain'];n=len(y64)
    fs=folds(y64,d['groups'],5,seed)
    selection={b:np.zeros(n,bool) for b in BUDGETS};risky=np.zeros(n,bool)
    random_sel=np.zeros(n,bool);score=np.full(n,np.nan);risk=np.full(n,np.nan)
    fold_audit=[]
    for fold_id,(tr,te) in enumerate(fs):
        u,p=predict(d['x'],y64,y128,tr,te)
        score[te]=u;risk[te]=p
        safe,why=inner_safety(d,tr,fold_id)
        for b in BUDGETS:
            if safe:selection[b][te]=topk(u,d['ids'][te],b)
        risky[te]=topk(p,d['ids'][te],.25)
        rr=np.random.default_rng(seed+fold_id+999)
        ix=rr.choice(te,size=int(round(.25*len(te))),replace=False)
        random_sel[ix]=True
        fold_audit.append({'fold':fold_id,'n_train':len(tr),'n_test':len(te),'safety_enabled':safe,
                           'safety_training_only':why,'available_rescues_in_test':int((g[te]==1).sum()),
                           'available_harms_in_test':int((g[te]==-1).sum())})
    if not np.isfinite(score).all():raise RuntimeError('OOF scores incomplete')
    def policy(name,sw,budget):
        z=y64-g*sw.astype(int)
        return {'method':name,'budget':budget,'n':n,'selected':int(sw.sum()),
                'nonerror_rate_pct':float(100*(1-z.mean())),
                'delta_pp':float(100*np.sum(g[sw])/n),
                'rescue':int(np.sum((g==1)&sw)), 'harm':int(np.sum((g==-1)&sw)),
                'mean_policy_nfe':float(64+128*sw.mean()),
                'actual_paired_cache_nfe_per_question':192,
                'note':'Policy-equivalent NFE, not actual paired experiment GPU cost'}
    direct128=policy('Regenerate-all-128',np.ones(n,bool),1.0)
    direct_one={'method':'Direct-128','budget':1.0,'n':n,'selected':0,
                'nonerror_rate_pct':float(100*(1-y128.mean())),
                'delta_pp':float(100*(y64.sum()-y128.sum())/n),
                'rescue':int(((y64==1)&(y128==0)).sum()),
                'harm':int(((y64==0)&(y128==1)).sum()),
                'mean_policy_nfe':128.,'actual_paired_cache_nfe_per_question':192,
                'note':'Direct independent 128-step generation; NO preceding 64-step generation'}
    rows=[policy('64-step base',np.zeros(n,bool),0),direct_one,direct128,
          policy('Late-entropy-risk trigger',risky,.25),policy('Random trigger (one prespecified seed)',random_sel,.25)]
    for b in BUDGETS:rows.append(policy('CASR',selection[b],b))
    diagnostic={'dataset':d['dataset'],'n':n,'label_semantics':d['label_semantics'],
                'rescue_all':int((g==1).sum()),'harm_all':int((g==-1).sum()),
                'stable_correct':int(((y64==0)&(y128==0)).sum()),
                'stable_error':int(((y64==1)&(y128==1)).sum()),
                'oracle_candidate_gain_pp':float(100*(g==1).sum()/n),
                'late_entropy_detect_auc64':auroc(y64,d['late64']),
                'casr_risk_detector_oof_auc64':auroc(y64,risk),
                'utility_rescue_auc_among_initial_errors':auroc((g[y64==1]==1).astype(int),score[y64==1]),
                'source':d['source'],
                'paired_reference_labeled_as_hallucination_or_accuracy':d['label_semantics']}
    detail=[{'id':str(d['ids'][i]),'fold_oof_utility':float(score[i]),'risk64':float(risk[i]),
             'y64':int(y64[i]),'y128':int(y128[i]),'gain':int(g[i]),
             'CASR_25':bool(selection[.25][i]),'late_entropy64':float(d['late64'][i])} for i in range(n)]
    return rows,diagnostic,fold_audit,detail
