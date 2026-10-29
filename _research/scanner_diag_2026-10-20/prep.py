import pandas as pd,numpy as np
t=pd.read_csv('trades.csv.gz');F=pd.read_csv('entry_features.csv.gz')
t=t.merge(F,on='id',how='left')
t['d']=np.where(t.side=='LONG',1,-1)
t['dist']=(t.entry-t.initial_stop).abs()
t['risk']=t.qty*(t.dist+2*t.entry*0.0007)
t['R']=t.pnl/t.risk
t['stop_pct']=t.dist/t.entry*100
t['atr_pct']=t.atr/t.entry*100
t['pred']=np.where(t.side=='LONG',t.v_long,t.v_short)
t['pred_other']=np.where(t.side=='LONG',t.v_short,t.v_long)
t['hour']=pd.to_datetime(t.opened,unit='s').dt.hour
t['day']=pd.to_datetime(t.opened,unit='s').dt.date
t['mins']=(t.closed-t.opened)/60
t['mfe_R']=t.d*(t.best-t.entry)/t.dist
t['hard_stop']=(t.reason=='STOP')&((t.stop-t.initial_stop).abs()<=t.initial_stop.abs()*1e-6)
t['cls']=np.where(t.hard_stop,'HARD_STOP',np.where(t.R>0,'WIN','OTHER_LOSS'))
for k in ['5m_return_atr_12','15m_return_atr_12','1h_return_atr_12','1h_return_atr_24','15m_return_atr_24','5m_return_atr_72','1h_return_atr_72']:
    t['al_'+k]=t.d*t['f_'+k]
t['al_5m_flow12']=t.d*t.f_5m_flow_balance_12
t['notional_capped']=t.qty*t.entry>=99.9
t.to_csv('trades_prepped.csv.gz',index=False)
