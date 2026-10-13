const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const test=require('node:test');
const vm=require('node:vm');

const html=fs.readFileSync(path.join(__dirname,'../backend/multi_market/dashboard.html'),'utf8');
const script=html.split('<script>')[1].split('</script>')[0];
new vm.Script(script);

function dashboard(fetch=async()=>({ok:false,status:405})){
 const elements=new Map();
 const element=id=>{
  if(!elements.has(id))elements.set(id,{innerHTML:'',textContent:'',value:'',options:[],addEventListener(){},querySelector(){return null;}});
  return elements.get(id);
 };
 const context=vm.createContext({
  document:{getElementById:element,activeElement:null,addEventListener(){}},
  localStorage:{getItem(){return null;},setItem(){}},
  URLSearchParams,AbortSignal,fetch,tradeChartButton(){return '';}
 });
 // Exercise the actual summary/history renderers without starting network polling.
 vm.runInContext(script.slice(0,script.indexOf('async function update(){')),context);
 return {context,element};
}

const metrics={trades:6,wins:3,losses:2,breakeven:1,win_rate:.5,net_pnl:37.25,fees:1.5,average_pnl:6.2083,observed_trades:4,observed_net_pnl:36.5,gapped_trades:1,unknown_quality_trades:1};
function report(){return {
 generated_at:200000,
 totals:{...metrics,first_closed:100000,last_closed:199999},
 by_symbol:[{symbol:'BTCUSDT',...metrics}],
 by_entry_mode:[{entry_mode:'EXPLORATION',...metrics},{entry_mode:'LEARNED_ENTRY',...metrics,net_pnl:18.125}],
 last_24h:{since:113600,totals:{...metrics,trades:2,net_pnl:-2.75},by_entry_mode:[{entry_mode:'LEARNED_ENTRY',...metrics,trades:2,net_pnl:-2.75}]}
};}

test('entry source uses only the exact saved decision mode',()=>{
 const {context:c}=dashboard();
 assert.equal(c.storedEntryMode('EXPLORATION'),'EXPLORATION');
 assert.equal(c.storedEntryMode('LEARNED_ENTRY'),'LEARNED_ENTRY');
 for(const mode of [null,undefined,'','LEARNED_EXIT','exploration','FUTURE_MODE',{}])assert.equal(c.storedEntryMode(mode),'UNKNOWN');
 assert.match(c.entryModeBadge({decision:{mode:'EXPLORATION'}}),/>Исследовательские<\/span>/);
 assert.match(c.entryModeBadge({decision:{mode:'LEARNED_ENTRY'}}),/>По модели входа<\/span>/);
 for(const position of [null,{}, {side:'LONG',reason:'LEARNED_EXIT'}, {entry_mode:'LEARNED_ENTRY'}, {decision:{mode:'<script>'}}]){
  assert.match(c.entryModeBadge(position),/>Тип не сохранён<\/span>/);
  assert.doesNotMatch(c.entryModeBadge(position),/<script>/);
 }
});

test('missing mode and missing or null metrics remain unknown, not zero',()=>{
 const {context:c}=dashboard();
 const rendered=c.paperEntryModeTable([{trades:2,net_pnl:null,fees:null,average_pnl:null,observed_net_pnl:null,win_rate:null},null]);
 assert.equal((rendered.match(/>Тип не сохранён<\/th>/g)||[]).length,2);
 assert.match(rendered,/— \/ — \/ —/);
 assert.match(rendered,/<td class="">—<\/td>/);
 assert.doesNotMatch(rendered,/>0(?:%|<\/td>|<\/span>)/);
 assert.match(c.paperEntryModeTable([]),/за выбранный период пока нет/);
 assert.match(c.paperEntryModeTable(undefined),/недоступна/);
});

test('all-time and last 24-hour views use their separate API groups and retain selection',()=>{
 const {context:c,element}=dashboard();
 c.renderPaperTotals(report());
 assert.match(element('paperEntryModes').innerHTML,/>37,25<\/span>/);
 assert.match(element('paperEntryModes').innerHTML,/>18,125<\/span>/);
 assert.match(element('paperEntryModesRange').textContent,/Все сохранённые закрытия/);
 element('paperEntryModePeriod').value='last_24h';
 element('paperEntryModePeriod').onchange();
 assert.match(element('paperEntryModes').innerHTML,/>-2,75<\/span>/);
 assert.doesNotMatch(element('paperEntryModes').innerHTML,/37,25|18,125|>Исследовательские<\/th>/);
 assert.match(element('paperEntryModesRange').textContent,/за последние 24 часа/);
 assert(element('paperEntryModesRange').textContent.includes(new Date(113600000).toLocaleString('ru-RU')));
 c.renderPaperTotals(report());
 assert.match(element('paperEntryModes').innerHTML,/>-2,75<\/span>/);
 // Changing the entry period does not replace the all-time symbol summary.
 assert.match(element('paperSymbols').innerHTML,/>37,25<\/span>/);
});

test('an older payload does not substitute all-time groups for missing 24-hour data',()=>{
 const {context:c,element}=dashboard();
 const data=report();delete data.last_24h;
 c.renderPaperTotals(data);
 element('paperEntryModePeriod').value='last_24h';element('paperEntryModePeriod').onchange();
 assert.match(element('paperEntryModes').innerHTML,/недоступно.*Restart-Multi-Market\.cmd/);
 assert.doesNotMatch(element('paperEntryModes').innerHTML,/37,25/);
 delete data.by_entry_mode;
 element('paperEntryModePeriod').value='all';element('paperEntryModePeriod').onchange();
 c.renderPaperTotals(data);
 assert.match(element('paperEntryModes').innerHTML,/недоступно/);
});

test('open trades and full closed history show the saved entry source badge',()=>{
 const {context:c,element}=dashboard();
 const trade={symbol:'BTCUSDT',side:'LONG',entry:100,stop:90,target:110,decision:{mode:'EXPLORATION'},reason:'LEARNED_EXIT'};
 assert.match(c.tradeTable([trade],false,'positions'),/>Исследовательские<\/span>/);
 assert.match(c.tradeTable([{...trade,decision:null}],true,'trades'),/>Тип не сохранён<\/span>/);
 c.renderPaperHistory({offset:0,limit:50,snapshot_id:1,total:1,trades:[{...trade,decision:{mode:'LEARNED_ENTRY'},pnl:1}]});
 assert.match(element('trades').innerHTML,/>По модели входа<\/span>/);
 assert.match(element('trades').innerHTML,/ИИ решил закрыть/);
});

test('405 reports restart requirement without presenting computed or invented live statistics',async()=>{
 const {context:c,element}=dashboard();
 await c.loadPaperResults();
 assert.match(element('paperResultsStatus').textContent,/перезапуск TradeGuard/);
 assert.match(element('paperEntryModes').innerHTML,/недоступно.*Restart-Multi-Market\.cmd/);
 assert.match(element('paperEntryModesRange').textContent,/ещё не получена/);
 assert.doesNotMatch(element('paperEntryModes').innerHTML,/<table>/);
 assert.equal(element('paperHistorySymbol').disabled,true);
});
