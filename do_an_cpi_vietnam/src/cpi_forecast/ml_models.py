"""Học máy tương thích rolling_origin(history,h); fit lại tại từng origin."""
from functools import partial
from itertools import product
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from .ml_features import feature_row,supervised

def make_estimator(family,params):
    if family=='Ridge': return make_pipeline(StandardScaler(),Ridge(**params))
    if family=='SVR': return make_pipeline(StandardScaler(),SVR(kernel='rbf',gamma='scale',**params))
    if family=='RF': return RandomForestRegressor(n_estimators=100,random_state=42,n_jobs=1,**params)
    raise ValueError(family)

def ml_forecast(history,h,*,family,window,feature_set,params,first_month=1):
    y=np.asarray(history,float)
    # Expanding bắt đầu từ tháng đầu của lịch sử khả dụng tại điểm gốc.
    if window is None:
        window = len(y)
    if window <= 12 or len(y)<window or h<1: raise ValueError('Không đủ lịch sử hoặc h không hợp lệ')
    used=y[-window:]
    month=(first_month-1+len(y)-window)%12+1
    X,target=supervised(used,month,feature_set)
    est=make_estimator(family,params); est.fit(X,target)
    ext=list(used); out=[]
    for k in range(h):
        month=(first_month-1+len(y)+k)%12+1
        pred=float(est.predict(feature_row(ext,month,feature_set).reshape(1,-1))[0])
        ext.append(pred); out.append(pred)
    return np.array(out)

def get_ml_model(spec,first_month=1): return partial(ml_forecast,first_month=first_month,**spec)

def candidate_grid():
    grids={'Ridge':[{'alpha':a} for a in (.1,1.,10.)], 'SVR':[{'C':c,'epsilon':.1} for c in (.1,1.,10.)], 'RF':[{'max_depth':d,'min_samples_leaf':l} for d,l in product((3,5),(3,5))]}
    out={}
    for family,ps in grids.items():
        for w,f,p in product((36,60,120,None),('F1','F2'),ps):
            label = 'Expanding' if w is None else str(w)
            name=f'{family}(w={label},{f},'+','.join(f'{k}={v:g}' for k,v in p.items())+')'
            out[name]=dict(family=family,window=w,feature_set=f,params=p)
    return out
