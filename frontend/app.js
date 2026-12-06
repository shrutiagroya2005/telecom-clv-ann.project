const API = location.protocol === "file:" ? "http://localhost:8000" : "";
const $ = id => document.getElementById(id);
const usd = n => "₹" + Math.round(n).toLocaleString("en-IN");
let SCHEMA = [];
const label = k => (SCHEMA.find(f => f.name === k) || {label: k}).label;

async function init(){
  try{
    SCHEMA = await (await fetch(API + "/api/schema")).json();
    $("f").innerHTML = SCHEMA.map(s => s.type === "select"
      ? `<label>${s.label}<select id="${s.name}">${s.options.map(o => `<option${o === s.default ? " selected" : ""}>${o}</option>`).join("")}</select></label>`
      : `<label>${s.label}<input type="number" step="any" min="0" id="${s.name}" value="${s.default}"></label>`).join("");
    const m = await (await fetch(API + "/api/metrics")).json();
    $("m").innerHTML = [["MAE", usd(m.MAE)],["Baseline MAE", usd(m.baseline_MAE)],["RMSE", usd(m.RMSE)],["R²", m.R2],
      ["Churn AUC", m.churn_AUC],["Churn accuracy", Math.round(m.churn_accuracy*100)+"%"]]
      .map(([a,b]) => `<div><dt>${a}</dt><dd>${b}</dd></div>`).join("");
    const top = Math.max(...Object.values(m.importance));
    $("imp").innerHTML = Object.entries(m.importance).sort((a,b) => b[1]-a[1]).slice(0,6).map(([k,v]) =>
      `<div><span>${label(k)}</span><i style="width:${Math.max(v/top*100,2)}%"></i><span>${v}%</span></div>`).join("");
  }catch{ $("m").textContent = "Backend not reachable. Start it with python backend/app.py."; }
}

$("go").onclick = async () => {
  const body = {}; SCHEMA.forEach(s => body[s.name] = $(s.name).value);
  try{
    const r = await fetch(API + "/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    const d = await r.json();
    if(!r.ok) throw new Error(d.error);
    $("empty").hidden = true; $("out").hidden = false;
    $("seg").textContent = d.segment + " customer";
    $("risk").textContent = `${d.risk_label} churn risk (${d.churn_probability}%)`;
    $("risk").className = "seg " + d.risk_label.toLowerCase();
    $("amt").textContent = usd(d.clv);
    $("band").textContent = `Typical error about ±${usd(d.likely_error)}. Average customer: ${usd(d.average_clv)}. Value at risk: ${usd(d.value_at_risk)}.`;
    $("act").textContent = `${d.action} Spend up to ${usd(d.max_retention_spend)} on retention.`;
    $("lev").innerHTML = d.levers.length ? d.levers.map(l => `<li><span>${l.name}</span><b>${l.clv_gain >= 0 ? "+" : "-"}${usd(Math.abs(l.clv_gain))} value, ${l.churn_drop >= 0 ? "-" : "+"}${Math.abs(l.churn_drop)} pts churn</b></li>`).join("")
      : "<li>No further changes found for this profile.</li>";
  }catch(e){ $("empty").hidden = false; $("out").hidden = true; $("empty").textContent = "Could not estimate: " + e.message; }
};

$("bgo").onclick = async () => {
  const f = $("file").files[0];
  if(!f){ $("bsum").textContent = "Choose a CSV file first."; return; }
  const fd = new FormData(); fd.append("file", f);
  try{
    const r = await fetch(API + "/api/batch",{method:"POST",body:fd});
    const d = await r.json();
    if(!r.ok) throw new Error(d.error);
    const seg = Object.entries(d.segments).map(([k,v]) => `${k}: ${v}`).join(", ");
    $("bsum").innerHTML = `<b>${d.customers}</b> customers worth <b>${usd(d.total_clv)}</b> in total. ${d.high_risk} are high risk, putting about <b>${usd(d.value_at_risk)}</b> at risk.<br>${seg}<br><button id="dl" type="button">Download scored CSV</button>`;
    $("dl").onclick = () => { const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([d.csv],{type:"text/csv"})); a.download = "scored_customers.csv"; a.click(); };
  }catch(e){ $("bsum").textContent = "Could not score: " + e.message; }
};
init();
