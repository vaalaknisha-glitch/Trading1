// All new interface copy lives here. Enum values remain API data, not translated logic.
const en = {
 asOf:'Review as of',stale:'STALE — refresh exit review',
 trader:'TRADER STATE',plan:'PLAN TRADE',manager:'POSITION MANAGER',journal:'LOCAL JOURNAL',journalPnl:'Realized PnL',journalR:'Realized R',profile:'Risk profile',
 local:'Local records and decision support only. No exchange orders.',missing:'—',loading:'Loading local journal…',
 trades:'Trades today',pnl:'Realized PnL today',riskUsed:'Risk used today',streak:'Consecutive losses',cooldown:'Cooldown until',traderRisk:'Trader Risk',
 equity:'Account equity (manual USDT reference)',saveProfile:'SAVE PROFILE',profileSaved:'Risk profile saved locally.',
 direction:'Direction',long:'LONG',short:'SHORT',entry:'Planned entry',stop:'Planned stop',target:'Target 1',target2:'Target 2 (optional)',risk:'Risk %',thesis:'Original thesis',notes:'Notes',
 check:'CHECK TRADE',savePlan:'SAVE PLAN / DRAFT',recheckPlan:'RECHECK SAVED PLAN',permission:'Trade permission',riskAmount:'Risk amount USDT',notional:'Notional USDT',quantity:'Quantity',rr:'Planned RR',stopDistance:'Stop distance %',
 warnings:'Warnings',blocks:'Blocks',waiting:'Waiting for',fomo:'FOMO',revenge:'Revenge proxies',frequency:'Trading frequency',
 plans:'Saved plans',selectPlan:'Select plan',actualEntry:'Actual entry (optional)',actualQuantity:'Actual quantity (optional)',simulate:'START LOCAL SIMULATION',manual:'RECORD ALREADY OPEN EXTERNAL POSITION',
 simulated:'SIMULATION',external:'MANUAL RECORD',current:'Current R',mfe:'MFE R (observed)',mae:'MAE R (observed)',health:'Position Health',exitScore:'Exit Score',early:'Early Exit Risk',thesisState:'Thesis state',action:'Review state',
 holdReasons:'Evidence to hold',exitReasons:'Evidence to exit',reviewExit:'I WANT TO EXIT — REVIEW',protection:'Protection reference mode',suggested:'Suggested protection level',manualLevel:'Manual reference level',
 exitPrice:'Actual / simulated exit price',fraction:'Fraction of remaining quantity',exitReason:'Exit reason',recordExit:'RECORD EXIT LOCALLY',coverage:'Evidence coverage',
 noPositions:'No local active positions. Save a plan, then simulate or record a position already opened externally.',noRecords:'No journal records.',
 unknownEquity:'Set your reference equity before calculating position size. No balance is read from Bybit.',
 partial:'Suggested partial fraction',result:'Result',time:'Opened',symbol:'Symbol',recorded:'Local record saved.',
 fees:'Estimates exclude commissions, funding, slippage and exchange lot rounding. Simulations do not count toward real daily limits.',
 invalid:'Enter valid positive prices, a thesis and risk percentage.',
 profileLabels:{account_equity:'Account equity (USDT)',risk_per_trade_pct:'Maximum risk per trade %',max_daily_loss_pct:'Maximum daily loss %',max_daily_risk_pct:'Maximum daily risk used %',max_trades_per_day:'Maximum trades per day',max_consecutive_losses:'Maximum consecutive losses',cooldown_after_losses_minutes:'Cooldown after losses (minutes)',minimum_reward_risk:'Minimum reward / risk',minimum_setup_score:'Minimum Setup Score',minimum_entry_score:'Minimum Entry Score',maximum_allowed_leverage:'Leverage reference limit (informational)',allow_countertrend_trades:'Allow countertrend trades',strict_mode:'Strict mode'},
} as const;
export const phase6Text=en;
