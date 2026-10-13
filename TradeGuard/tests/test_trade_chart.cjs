const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const test=require('node:test');
const path=require('node:path');
const html=fs.readFileSync(path.join(__dirname,'../backend/multi_market/dashboard.html'),'utf8');
const script=html.split('<script>')[1].split('</script>')[0];
new vm.Script(script);
const start=script.indexOf('// TRADE_CHART_START');
const end=script.indexOf('// TRADE_CHART_PURE_END');
const c=vm.createContext({});vm.runInContext(script.slice(start,end),c);
const {tradeChartWindow:windowFor,normalizeTradeCandles:normalize,tradeChartGeometry:geometry}=c;
const p={symbol:'XUSDT',side:'LONG',opened:18030,closed:18360,entry:101,exit:102};
const raw=[[18000000,100,103,99,102],[18300000,102,104,100,103]];

test('window uses exact execution times and does not request future candles',()=>{
 const w=windowFor(p,'5m',18500);
 assert.equal(w.start,10800);assert.equal(w.end,18500);assert.equal(w.seconds,300);
 assert.equal(windowFor({...p,closed:null},'5m',18500).end,18500);
 assert.throws(()=>windowFor({...p,closed:18000},'5m',18500));
 assert.throws(()=>windowFor({...p,opened:null},'5m',18500));
 assert.throws(()=>windowFor({...p,opened:1,closed:null},'1m',300000));
});
test('normalization sorts and deduplicates without filling price gaps',()=>{
 const w={start:17000,end:20000};
 const rows=normalize([raw[1],raw[0],raw[0],null,{},[19000000,null,1,0,1],[19200000,1,0,2,1]],w);
 assert.equal(rows.length,2);assert.equal(rows[0].time,18000);assert.equal(rows[1].time,18300);
 const missing=normalize([raw[0],[19200000,102,104,100,103]],w);
 assert.equal(missing.length,2);assert.equal(missing[1].time-missing[0].time,1200);
});
test('entry and exit markers use saved fills, including prices outside candle range',()=>{
 const w={start:17000,end:20000,seconds:300},rows=normalize(raw,w);
 for(const side of ['LONG','SHORT']){
  const g=geometry(rows,{...p,side,entry:110,exit:90},w);
  assert.equal(g.markers[0].time,18030);assert.equal(g.markers[0].price,110);
  assert.equal(g.markers[1].time,18360);assert.equal(g.markers[1].price,90);
  assert(g.x(18030)>g.x(18000));assert(g.top>110&&g.bottom<90);
 }
});
test('open trade and missing exit price never invent an exit marker',()=>{
 const w={start:17000,end:20000,seconds:300},rows=normalize(raw,w);
 assert.equal(geometry(rows,{...p,closed:null,exit:null},w).markers.length,1);
 assert.equal(geometry(rows,{...p,exit:null},w).markers.length,1);
 assert.equal(geometry([],p,w),null);
});
test('zoom preserves stored fills and explicitly reports off-screen markers',()=>{
 const w={start:10000,end:22000,seconds:300},trade={...p,opened:10100,closed:21800};
 const rows=normalize([[16000000,100,103,99,102]],w);
 const g=geometry(rows,trade,w,4);
 assert.equal(g.hiddenMarkers,2);assert.equal(trade.opened,10100);assert.equal(trade.closed,21800);
});
test('Unicode Binance symbols are valid and request values remain encoded',()=>{
 assert(/^[\p{L}\p{N}]{1,35}USDT$/u.test('龙虾USDT'));
 assert(/^[\p{L}\p{N}]{1,35}USDT$/u.test('1000PEPEUSDT'));
 assert(!/^[\p{L}\p{N}]{1,35}USDT$/u.test('X&other=USDT'));
});
