# Тест A: предсказывают ли признаки потока будущую доходность 5/15/30/60 мин (сама монета и относительно других)
import pandas as pd,numpy as np,warnings;warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor
O='/home/claude/flow_edge/out/'
F=pd.read_parquet(O+'features_1m.parquet')
F['day']=pd.to_datetime(F.m-60,unit='s').dt.strftime('%m-%d')  # минута, закончившаяся в 00:00, относится к прошлому дню
FEAT=['imb1','imb5','imb15','imb60','cnt_int5','vol_int5','net15_v24','large_share15','large_imb15','ob1','ob5','ob1m','dep_chg5','spr','impact15','div15']
CTRL=['ret5','ret15','ret60']
H=[5,15,30,60]
BIG={'BTCUSDT','ETHUSDT','SOLUSDT','BNBUSDT','XRPUSDT'}
F['cost']=np.where(F.symbol.isin(BIG),7.0,12.0)  # б.п. за сторону
for h in H: F[f'xs{h}']=F[f'fwd{h}']-F.groupby('m')[f'fwd{h}'].transform('mean')
F['n_m']=F.groupby('m').symbol.transform('size');F=F[F.n_m>=10]
days=sorted(F.day.unique());TR=days[:6];TE=days[6:]
print('дни',days,'обучение',TR,'проверка',TE)
def daily_ic(df,f,tgt,xs):
    r=[]
    for d,g in df.groupby('day'):
        g=g[[f,tgt,'m']].dropna()
        if len(g)<500: continue
        if xs: a=g.groupby('m')[f].rank(pct=True)-.5;b=g.groupby('m')[tgt].rank(pct=True)-.5
        else: a=g[f].rank();b=g[tgt].rank()
        r.append((d,np.corrcoef(a,b)[0,1]))
    return pd.Series(dict(r))
rows=[]
for f in FEAT+CTRL:
    for h in H:
        for xs,tg in [(False,f'fwd{h}'),(True,f'xs{h}')]:
            s=daily_ic(F,f,tg,xs);tr=s[s.index.isin(TR)];te=s[s.index.isin(TE)]
            rows.append(dict(feature=f,h=h,target='относит.' if xs else 'своя',ic_all=s.mean(),t_all=s.mean()/s.std(ddof=1)*np.sqrt(len(s)),
                ic_train=tr.mean(),ic_test=te.mean(),t_test=te.mean()/te.std(ddof=1)*np.sqrt(len(te)),days_pos=(s>0).sum(),n_days=len(s),
                same_sign=np.sign(tr.mean())==np.sign(te.mean())))
IC=pd.DataFrame(rows);IC.to_csv(O+'testA_ic.csv.gz',index=False)
pd.set_option('display.width',250);pd.set_option('display.max_rows',300)
fl=IC[IC.feature.isin(FEAT)]
print('проверок (признак x горизонт x цель):',len(fl),' |t_all|>2:',(fl.t_all.abs()>2).sum(),' |t_test|>2 и знак совпал:',((fl.t_test.abs()>2)&fl.same_sign).sum())
print(IC.sort_values('t_all',key=abs,ascending=False).head(30).round(3).to_string())

# --- Деньги 1: относительная стратегия (лонг 3 лучших / шорт 3 худших по оценке), без перекрытия
def ls_money(df,score,h,k=3):
    r=[]
    for m,g in df[df.m%(h*60)==0].groupby('m'):
        g=g.dropna(subset=[score,f'fwd{h}'])
        if len(g)<10: continue
        g=g.sort_values(score);lo=g.head(k);hi=g.tail(k)
        for side,x in [(1,hi),(-1,lo)]:
            for _,z in x.iterrows(): r.append(dict(m=m,day=z.day,gross=side*z[f'fwd{h}'],cost=z.cost))
    return pd.DataFrame(r)
def summ(t,label):
    o=dict(label=label,n=len(t))
    if len(t)==0: return o
    for nm,c in [('gross',0),('taker',None),('maker',4.0)]:
        net=t.gross-(2*t.cost if c is None else c)
        dm=net.groupby(t.day).mean()
        o[f'{nm}_bp']=net.mean();o[f'{nm}_t_days']=dm.mean()/dm.std(ddof=1)*np.sqrt(len(dm)) if len(dm)>1 else np.nan
    o['median_gross_bp']=t.gross.median();o['win']=(t.gross>0).mean()
    return o
money=[]
# --- GBM: обучение на 6 днях, проверка на 4; плюс скользящая проверка по дням
X=FEAT+CTRL
for h in [15,60]:
    tg=f'xs{h}';D=F.dropna(subset=[tg]).copy();cl=D[tg].clip(D[tg].quantile(.01),D[tg].quantile(.99))
    D['y']=cl
    trn=D[D.day.isin(TR)];tst=D[D.day.isin(TE)].copy()
    # обучаемся только на точках, где цель не заходит в проверочный период
    trn=trn[trn.m+h*60<tst.m.min()]
    mdl=HistGradientBoostingRegressor(max_iter=200,learning_rate=0.05,max_leaf_nodes=15,min_samples_leaf=500,l2_regularization=1.0).fit(trn[X],trn.y)
    tst['gbm']=mdl.predict(tst[X])
    s=daily_ic(tst,'gbm',tg,True);print(f'GBM xs{h}: IC по дням проверки',s.round(4).to_dict(),'среднее',round(s.mean(),4))
    money.append(summ(ls_money(tst,'gbm',h),f'GBM относит. h={h} (6/4 дня)'))
    # скользящая по дням: обучение на всех прошлых днях, проверка на следующем
    wf=[]
    for i in range(3,len(days)):
        a=D[D.day.isin(days[:i])];b=D[D.day==days[i]].copy();a=a[a.m+h*60<b.m.min()]
        mm=HistGradientBoostingRegressor(max_iter=200,learning_rate=0.05,max_leaf_nodes=15,min_samples_leaf=500,l2_regularization=1.0).fit(a[X],a.y)
        b['gbm']=mm.predict(b[X]);wf.append(b)
    W=pd.concat(wf);s=daily_ic(W,'gbm',tg,True)
    print(f'GBM xs{h} скользящая: IC по дням',s.round(4).to_dict(),'среднее',round(s.mean(),4),'t',round(s.mean()/s.std(ddof=1)*np.sqrt(len(s)),2))
    money.append(summ(ls_money(W,'gbm',h),f'GBM относит. h={h} скользящая (7 дней)'))
    # контроль: только прошлая доходность (без потока)
    mdl2=HistGradientBoostingRegressor(max_iter=200,learning_rate=0.05,max_leaf_nodes=15,min_samples_leaf=500,l2_regularization=1.0).fit(trn[CTRL],trn.y)
    tst['ctrl']=mdl2.predict(tst[CTRL]);s2=daily_ic(tst,'ctrl',tg,True);print(f'  контроль (только цена) IC проверки',round(s2.mean(),4))
    money.append(summ(ls_money(tst,'ctrl',h),f'Только цена относит. h={h} (6/4 дня)'))
# --- Деньги 2: лучший одиночный признак на обучении -> порог 5 % хвостов, сделка по монете, без перекрытия
best=IC[(IC.feature.isin(FEAT))&(IC.target=='своя')].copy();best['abs_tr']=best.ic_train.abs()
for _,b in best.sort_values('abs_tr',ascending=False).head(3).iterrows():
    f,h=b.feature,int(b.h);sg=np.sign(b.ic_train)
    tr=F[F.day.isin(TR)][f].dropna();lo,hi=tr.quantile(.05),tr.quantile(.95)
    r=[]
    for s,g in F[F.day.isin(TE)].groupby('symbol'):
        g=g.sort_values('m');busy=-1
        for m,v,fw,c,d in zip(g.m.values,g[f].values,g[f'fwd{h}'].values,g.cost.values,g.day.values):
            if m<busy or np.isnan(v) or np.isnan(fw): continue
            if v>=hi or v<=lo:
                side=sg*(1 if v>=hi else -1);r.append(dict(day=d,gross=side*fw,cost=c));busy=m+h*60
    money.append(summ(pd.DataFrame(r),f'Порог по {f} (IC обуч. {b.ic_train:+.3f}) h={h}'))
M=pd.DataFrame(money);M.to_csv(O+'testA_money.csv.gz',index=False);print(M.round(3).to_string())
