# Чтение базы сканера только immutable=1: сделки с 12.10 и события решений выхода
import sqlite3,json,os,pandas as pd
DB=os.path.expanduser('~/mnt/Trading/TradeGuard/data/multi_market/state.sqlite')
c=sqlite3.connect('file:'+DB+'?immutable=1',uri=True)
T0=1791763200.0
rows=[]
for i,s,o,cl,b in c.execute('select id,symbol,opened,closed,body from trades where opened>=? and closed is not null',(T0,)):
    b=json.loads(b);ed=b.get('exit_decision') or {};v=ed.get('values_r') or {}
    rows.append(dict(id=i,symbol=s,opened=o,closed=cl,side=b['side'],entry=b['entry'],qty=b['qty'],stop=b['stop'],
        initial_stop=b['initial_stop'],target=b.get('target'),best=b.get('best'),atr=b['atr'],exit=b['exit'],reason=b['reason'],
        pnl=b['pnl'],fees=b['fees'],quality=b.get('quality'),mode=(b.get('decision') or {}).get('mode'),
        exit_mode=b.get('exit_policy_mode'),exit_action=b.get('exit_action'),dyn_trail=b.get('dynamic_trail_atr'),
        ed_action=ed.get('action'),**{'v_'+k:v.get(k) for k in ['KEEP','PROTECT','EXTEND','RIDE','CLOSE']}))
pd.DataFrame(rows).to_csv('trades.csv.gz',index=False)
ev=[]
for i,t,b in c.execute("select id,t,body from events where kind='PAPER_DYNAMIC_EXIT' and t>=?",(T0,)):
    b=json.loads(b);d=b.get('decision') or {};v=d.get('values_r') or {};bf=b.get('before') or {}
    ev.append(dict(eid=i,t=t,symbol=b['symbol'],action=d.get('action'),stop_before=bf.get('stop'),target_before=bf.get('target'),
        stop=b.get('stop'),target=b.get('target'),has_before='before' in b,**{'v_'+k:v.get(k) for k in ['KEEP','PROTECT','EXTEND','RIDE','CLOSE']}))
pd.DataFrame(ev).to_csv('exit_events.csv.gz',index=False)
print(len(rows),len(ev))
