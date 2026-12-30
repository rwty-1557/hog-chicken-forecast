"""Rebuild all group and channel response surfaces directly from the frozen models."""
from functools import cache
import torch
from Predict.Chronos2 import QUANTILES
import warnings

from settings import DATA, RUNTIME, START, END, output_root
from checkpoints import Checkpoints, task_lock
from Execution import signature, PROPOSED
from Predict import Chronos2 as chronos
import Final_Predict
from Explainability.Attribution import CONFIG, DONORS, REFS, design, masks

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX


# ============================================
# 1. Reference span and checkpoint batch sizes
# ============================================
SPAN = CONFIG["arimax_reference_weeks"]
GROUP_BATCH = CONFIG["group_batch"]
CHANNEL_BATCH = CONFIG["channel_batch"]


def show(message):
    print(message, flush=True)


# =========================================================
# 2. ARIMAX responses on the two original prediction scales
# =========================================================
def trends(data, params, runtime, weeks, expected, market):
    """Freeze per-origin coefficients and re-filter substituted state paths."""
    order = params["order"]
    span = SPAN
    level = params["level_share"] == 1
    assert params["level_share"] in (0, 1)
    assert (params["window"] == 0 if level else params["window"] == span)
    y = data["y"] if level else data["delta"]
    scale = 1 if level else params["change_scale"]
    E = data["E"]
    values = np.empty((len(weeks), len(DONORS), 4))
    for ti, t in enumerate(weeks):
        left = 0 if level else t-span
        real_y = y[left:t]
        imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(E[left:t])
        scl = StandardScaler().fit(imp.transform(E[left:t]))

        def transform(v):
            return scl.transform(imp.transform(v))

        x0 = transform(E[left:t])
        opt_model = SARIMAX(real_y, exog=x0, order=order, trend="c" if order[1]==0 else "n", enforce_stationarity=False,
                            enforce_invertibility=False)
        k, gradmax = None, runtime["arimax_gradient_limit"]
        for method, steps, restart in runtime["arimax_fit_attempts"]:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = opt_model.fit(method=method, maxiter=steps, disp=False,
                                        **({"start_params":k} if restart and k is not None else {}))
                val = float(np.asarray(fit.forecast(1, exog=transform(E[t:t+1])))[0])
                if np.isfinite(fit.params).all():
                    k = fit.params
                if (fit.mle_retvals.get("converged", False) and np.isfinite(val) and np.isfinite(fit.llf)
                        and np.max(np.abs(fit.mle_retvals.get("gopt", [np.nan]))) <= gradmax):
                    break
            except (ValueError, np.linalg.LinAlgError):
                continue
        else:
            raise RuntimeError(f"Frozen trend refit at origin {t} failed.")
        # Validate against the base change, but return the raw ARIMAX response for attribution.
        offset = real_y[-1] if level else 0
        np.testing.assert_allclose(scale*(val-offset), expected[ti], atol=1e-9, rtol=0)
        for j, r in enumerate(DONORS):
            # For a level forecast, align the last price without changing earlier history.
            ref_y = y[r-span:r].copy()
            if level:
                ref_y += real_y[-1]-ref_y[-1]
                np.testing.assert_allclose(ref_y[-1], real_y[-1], atol=1e-12, rtol=0)
                ref_y = np.r_[real_y[:-span], ref_y]
            ref_x = transform(np.r_[E[left:t-span], E[r-span:r+1]])
            for m, (keep_y, keep_x) in enumerate(masks(2)):
                if m == 3:
                    values[ti, j, m] = val
                    continue
                yy = real_y if keep_y else ref_y
                xx = np.r_[x0, transform(E[t:t+1])] if keep_x else ref_x
                fit0 = opt_model.clone(yy, exog=xx[:-1]).filter(fit.params)
                value = float(np.asarray(fit0.forecast(1, exog=xx[-1:]))[0])
                values[ti, j, m] = value
    show(f"{market}: trend coalition replay complete")
    return values


# ====================================================
# 3. Chronos-2 responses to grouped path substitutions
# ====================================================
def rebuild(m, data, params, reference):
 # Refit the price benchmark and both residual branches before perturbation.
 d = dict(data)
 s, c, k = params['s'], params['context'], params['mask']
 levels, d['corrected'] = Final_Predict.benchmark(d, params, RUNTIME, END)
 x, _, cs = Final_Predict.branch(d, params, RUNTIME, END, d['corrected'], k)
 x0, _, ca = Final_Predict.branch(d, params, RUNTIME, END, d['corrected'], 0)
 pipe = chronos._PIPELINE
 x, x0 = x[149:], x0[149:]
 prev = d['y'][200:-1]
 b = levels[201:]
 p0 = b + ca[201:]
 bound = params['cap'] * prev
 f = p0 + np.clip(cs[201:] - ca[201:], -bound, bound)
 np.testing.assert_allclose(f[29:], reference, atol=1e-4, rtol=0)
 weeks = np.arange(230,288)
 ar = trends(d,dict(order=(1,1,1),level_share=1,window=0),RUNTIME,weeks,(b[29:]-prev[29:])/s,m)
 ar = prev[29:,None,None]+s*(ar-prev[29:,None,None])
 ar[:,:,-1] = b[29:,None]
 # Keep the no-news comparator aligned with the same replacement.
 def chunk(typ,start,end):
  zero=typ.endswith('0')
  kind=typ.rstrip('0')
  idx=[i for i in range(8) if k>>i&1]
  cov=d['A'] if zero else np.column_stack((d['A'],d['S'][:,idx]))
  @cache
  def vec(t):
     u=cov[t-c:t+1]
     with warnings.catch_warnings():
         warnings.simplefilter('ignore')
         u=np.where(np.isfinite(u),u,np.nan_to_num(np.nanmedian(u[:-1],axis=0)))
     return d['corrected'][t-c:t].astype('float32'),u.astype('float32')
  def task(t,r,h):
     tx,X=vec(t);ry,Y=vec(r)
     if kind in ('group',):
         tx=tx if h&4 else ry
         U=np.column_stack(((X if h&2 else Y)[:,:4],(X if h&1 else Y)[:,4:]))
     else:
         U=X.copy();n=4 if kind=='g2' else len(idx);l=0 if kind=='g2' else 4
         U[:,l:l+n]=np.where([h>>i&1 for i in reversed(range(n))],X[:,l:l+n],Y[:,l:l+n])
     return dict(target=tx,past_covariates={f'cov{i}':u[:-1] for i,u in enumerate(U.T)},future_covariates={f'cov{i}':u[-1:] for i,u in enumerate(U.T)})
  local=230+np.argmax(abs(d['delta'][230:]))
  cases=[]
  for t in range(start,end):
     refs=DONORS if kind=='group' else REFS
     ids=range(0,6,2) if zero else range(7)
     if kind=='g2':ids=range(15)
     if kind=='g3':ids=(design(8,False)@(1<<np.arange(7,-1,-1)))[:-1] if len(idx)==8 and t!=local else range(2**len(idx)-1)
     for r in refs:cases.extend((t,r,int(h)) for h in ids)
  rows=[]
  for i in range(0,len(cases),48):
     sub=cases[i:i+48]
     with torch.inference_mode():qs,_=pipe.predict_quantiles([task(*a) for a in sub],prediction_length=1,quantile_levels=QUANTILES,batch_size=128,cross_learning=False)
     for (t,r,h),z in zip(sub,qs,strict=True):
         lo,val,hi=[float(np.asarray(z)[0,0,QUANTILES.index(q)]) for q in (.1,.5,.9)]
         response=val
         if m=='hog':
             X=(x0 if zero else x)[t-201:t-149];E=d['corrected'][t-52:t]
             slope=lambda u,y:np.clip(u@y/max(u@u,1e-14),-1,1)
             hit=np.sign(X)==np.sign(val);a0=slope(X,E)
             if hit.sum()>=8:a0=(a0+slope(X[hit],E[hit]))/2
             response=val*a0
         rows.append((t,r,h,lo,val,hi,response))
  return {(t,r,h):response for t,r,h,lo,val,hi,response in rows}
 def part(typ):
  result={}
  for start in range(230,288,10):
   result.update(chunk(typ,start,min(start+10,288)))
  return result
 records=[];idx=[i for i in range(8) if k>>i&1];
 for kind in ('group','g2','g3'):
    z=part(kind);no=part(kind+'0') if kind!='g3' else {}
    for t in range(230,288):
        i=t-201;anchor=p0[i]-b[i]
        refs=DONORS if kind=='group' else REFS
        for h,r in enumerate(refs):
            if kind=='group':
                for l in range(4):records.append((m,d['week'][t],'ARIMAX',d['week'][r],l,ar[t-230,h,l]))
            full={'group':7,'g2':15,'g3':2**len(idx)-1}[kind]
            for mask in range(full+1):
                if mask==full:
                    response=f[i]-b[i]

                else:
                    if (t,r,mask) not in z:
                        assert kind=='g3' and m=='hog';continue
                    item=z[t,r,mask]
                    center=anchor
                    if kind=='g2':center=no[t,r,mask]
                    if kind in ['group'] and mask<6:center=no[t,r,mask&6]
                    response=center+np.clip(item-center,-bound[i],bound[i])
                records.append((m,d['week'][t],'Chronos' if kind=='group' else kind,d['week'][r],mask,response))
 return pd.DataFrame(records,columns='market date branch reference_date mask response'.split())
