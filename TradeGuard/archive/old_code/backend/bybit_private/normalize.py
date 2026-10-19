"""Explicit field allowlists; no raw account payload reaches the local API."""
from datetime import datetime, timezone
from math import isfinite
from .models import AccountSummary, AccountPosition, AccountPositions, ExchangeExecution, ExchangeOrder


def number(value):
    if value is None or value=='':return None
    result=float(value)
    if not isfinite(result):raise ValueError('Invalid numeric account field')
    return result


def order(row, now):
    def optional(name):return None if row.get(name) in (None,'') else row[name]
    fields={}
    for name,raw in {'order_link_id':'orderLinkId','parent_order_link_id':'parentOrderLinkId',
        'order_type':'orderType','order_status':'orderStatus','trigger_by':'triggerBy',
        'tp_trigger_by':'tpTriggerBy','sl_trigger_by':'slTriggerBy','tpsl_mode':'tpslMode',
        'stop_order_type':'stopOrderType','time_in_force':'timeInForce',
        'reject_reason':'rejectReason','cancel_type':'cancelType'}.items():fields[name]=optional(raw)
    for name,raw in {'price':'price','qty':'qty','avg_price':'avgPrice','cum_exec_qty':'cumExecQty',
        'leaves_qty':'leavesQty','trigger_price':'triggerPrice','take_profit':'takeProfit','stop_loss':'stopLoss'}.items():
        fields[name]=number(optional(raw))
    for name,raw in {'position_idx':'positionIdx','trigger_direction':'triggerDirection'}.items():
        fields[name]=int(row[raw]) if optional(raw) is not None else None
    for name,raw in {'reduce_only':'reduceOnly','close_on_trigger':'closeOnTrigger'}.items():
        value=optional(raw)
        if value is not None and type(value) is not bool:raise ValueError('Invalid order flag')
        fields[name]=value
    for name,raw in {'created_time':'createdTime','updated_time':'updatedTime'}.items():
        stamp=number(optional(raw))
        fields[name]=datetime.fromtimestamp(stamp/1000,timezone.utc) if stamp is not None else None
    side=optional('side')
    return ExchangeOrder(order_id=row['orderId'],symbol=row['symbol'],
        side={'Buy':'BUY','Sell':'SELL'}[side] if side else None,received_at=now,**fields)


def execution(row, now):
    """Identical explicit allowlist for WS and REST; never retain the raw row."""
    def optional(name):
        value=row.get(name)
        return None if value in (None,'') else value
    maker=optional('isMaker')
    if maker is not None and type(maker) is not bool:
        raise ValueError('Invalid maker flag')
    timestamp=number(optional('execTime'))
    side=optional('side')
    return ExchangeExecution(exec_id=row['execId'],symbol=row['symbol'],
        side={'Buy':'BUY','Sell':'SELL'}[side] if side else None,
        order_id=optional('orderId'),order_link_id=optional('orderLinkId'),
        exec_price=number(optional('execPrice')),exec_qty=number(optional('execQty')),
        exec_value=number(optional('execValue')),exec_fee=number(optional('execFee')),
        fee_currency=optional('feeCurrency'),is_maker=maker,exec_type=optional('execType'),
        exec_time=datetime.fromtimestamp(timestamp/1000,timezone.utc) if timestamp is not None else None,
        closed_size=number(optional('closedSize')),seq=int(row['seq']) if optional('seq') is not None else None,
        received_at=now)


def wallet(value,environment,now):
    row=next((r for r in value.get('list',[]) if r.get('accountType')=='UNIFIED'),None)
    if row is None:raise ValueError('UNIFIED wallet missing')
    names={'total_equity_usd':'totalEquity','total_wallet_balance_usd':'totalWalletBalance',
           'total_available_balance_usd':'totalAvailableBalance','total_perp_unrealized_pnl':'totalPerpUPL',
           'total_initial_margin':'totalInitialMargin','total_maintenance_margin':'totalMaintenanceMargin'}
    fields={key:number(row.get(raw)) for key,raw in names.items()}
    return AccountSummary(environment=environment,synced_at=now,
                          status='PARTIAL' if any(v is None for v in fields.values()) else 'LIVE',**fields)


def positions(rows,environment,now):
    result={}
    names={'avg_entry_price':'avgPrice','mark_price':'markPrice','position_value':'positionValue',
           'leverage':'leverage','liquidation_price':'liqPrice','unrealized_pnl':'unrealisedPnl',
           'cumulative_realized_pnl':'cumRealisedPnl','take_profit':'takeProfit','stop_loss':'stopLoss'}
    for row in rows:
        size=number(row.get('size'))
        if size is None:
            if row.get('side'):raise ValueError('Position size unavailable')
            continue
        if size==0:continue
        symbol=row['symbol']
        if not symbol.endswith('USDT'):continue
        fields={key:number(row.get(raw)) for key,raw in names.items()}
        for key in ['take_profit','stop_loss','liquidation_price','leverage']:
            if fields[key]==0:fields[key]=None
        stamp=number(row.get('updatedTime'))
        p=AccountPosition(symbol=symbol,side={'Buy':'LONG','Sell':'SHORT'}[row['side']],size=size,
                          position_idx=int(row['positionIdx']),seq=int(row['seq']) if row.get('seq') not in (None,'') else None,synced_at=now,
                          updated_at=datetime.fromtimestamp(stamp/1000,timezone.utc) if stamp else None,
                          **fields)
        # tradeMode is deprecated for UTA 2.0: do not present 0 as known cross margin.
        result[(symbol,p.position_idx,p.side)]=p
    return AccountPositions(environment=environment,status='LIVE',synced_at=now,positions=list(result.values()))
