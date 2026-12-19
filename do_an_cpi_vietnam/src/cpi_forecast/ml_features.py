"""Đặc trưng chỉ dùng thông tin trước tháng mục tiêu."""
import numpy as np
import pandas as pd
FEATURES={'F1':('lag_1','lag_2','lag_3','lag_12'), 'F2':('lag_1','lag_2','lag_3','lag_12','rolling_mean_3','rolling_mean_6','rolling_std_6','is_jan','is_feb')}
def feature_row(history, month, feature_set='F2'):
    y=np.asarray(history,float)
    if len(y)<12 or not np.isfinite(y).all(): raise ValueError('Cần 12 quan sát hữu hạn')
    x=[y[-1],y[-2],y[-3],y[-12],y[-3:].mean(),y[-6:].mean(),y[-6:].std(),float(month==1),float(month==2)]
    return np.array(x[:len(FEATURES[feature_set])])
def supervised(history, first_month=1, feature_set='F2'):
    y=np.asarray(history,float)
    if len(y)<=12: raise ValueError('Không đủ mẫu huấn luyện')
    return np.array([feature_row(y[:i],(first_month-1+i)%12+1,feature_set) for i in range(12,len(y))]),y[12:].copy()
def feature_table(series, feature_set='F2'):
    X,y=supervised(series,series.index[0].month,feature_set)
    return pd.DataFrame(X,index=series.index[12:],columns=FEATURES[feature_set]).assign(target=y)
