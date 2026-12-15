// Payment-block release router. Mirrors src/mvp/router.py exactly.
// build_workflow.py injects THRESHOLDS from config.yaml and embeds this file
// in the n8n Code node; tests/test_router_parity.py runs it under node.
const THRESHOLDS = /*THRESHOLDS*/ { low_risk_max_eur: 1000, high_risk_min_eur: 25000, vendor_rework_rate_high: 0.3 } /*END*/;
const SCOPE_ACTIVITY = 'Remove Payment Block';

function num(x, dflt) {
  const v = Number(x);
  return x === null || x === undefined || x === '' || Number.isNaN(v) ? dflt : v;
}

function route(r, t = THRESHOLDS) {
  if (r.activity !== SCOPE_ACTIVITY) return { route: 'HUMAN_REVIEW', reason: 'out of MVP scope' };

  const amount = num(r.amount_eur, Infinity);
  const vrate = num(r.vendor_rework_rate, null);
  const threeWay = String(r.item_category || '').startsWith('3-way');

  if (amount >= t.high_risk_min_eur) return { route: 'HUMAN_REVIEW', reason: 'amount above high-risk threshold' };
  if (num(r.invoice_cancellations_before, 0) > 0) return { route: 'HUMAN_REVIEW', reason: 'invoice was cancelled before' };
  if (threeWay && !r.has_goods_receipt) return { route: 'HUMAN_REVIEW', reason: '3-way match without goods receipt' };
  if (vrate !== null && vrate >= t.vendor_rework_rate_high) return { route: 'HUMAN_REVIEW', reason: 'high-rework vendor' };

  const clean = num(r.price_changes_before, 0) === 0 && num(r.quantity_changes_before, 0) === 0;
  if (amount <= t.low_risk_max_eur && clean && vrate !== null) {
    return { route: 'AUTO_APPROVE', reason: 'low amount, clean history, known vendor' };
  }
  return { route: 'LLM_REVIEW', reason: 'middle band' };
}

if (typeof module !== 'undefined') module.exports = { route, THRESHOLDS };
