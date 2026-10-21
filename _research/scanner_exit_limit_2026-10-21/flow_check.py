# Сверка: исполнение по записи потока Bybit (1 с) против оценки по 1m свечам Binance, и кого пропускаем
import pandas as pd,numpy as np
B=pd.read_csv('flow_fill.csv.gz');B=B[B.bybit_ok==True]
S=pd.read_csv('limit_trades_slip0.12.csv.gz').merge(B,on='id')
print('n',len(S),'медиана спреда Bybit, б.п.',S.bybit_spread_bps.median().round(2),'спред 1 тик:',(S.bybit_spread_ticks==1).mean().round(2))
rows=[]
for N,c in [(60,1),(120,2),(300,5)]:
    for mode in ['touch','strict']:
        f=S[f'bb_{mode}_{N}'].astype(bool)
        rows.append(dict(src='Bybit 1с',mode=mode,sec=N,n=len(S),fill=f.mean(),agree_with_candles=(f==S[f'{mode}_{c}']).mean(),
            R_act_filled=S.actual_R07[f].mean(),R_act_missed=S.actual_R07[~f].mean(),n_missed=(~f).sum(),
            sum_act_missed=S.actual_R07[~f].sum(),sum_act_all=S.actual_R07.sum()))
O=pd.DataFrame(rows);O.to_csv('flow_check.csv.gz',index=False);pd.set_option('display.width',250);print(O.round(3).to_string())
