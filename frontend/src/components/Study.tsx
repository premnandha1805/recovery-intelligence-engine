import { useState } from 'react';
import study from '../data/study.json';

const names: Record<string, string> = {
  standard:'One reminder', no_contact:'No reminders', two_contacts:'Two reminders',
  free:'Free history', expensive:'₹10 lookup', stale:'60-day lag', outage:'20% outage', drift:'Half response',
  eligible:'Eligible gain', unrestricted:'Unrestricted gain', simple:'History rule',
  disagreement:'Disagreement', adaptive:'Adaptive timing', commit:'Day-zero commitment',
  always:'Plan with history', never:'Plan without history', always_retry:'Always retry',
};
const money = (v: number) => v.toLocaleString('en-IN', { style: 'currency', currency: 'INR' });
const measures = { lookup:'History reads', nudges:'Reminders', attempts:'Retries' } as const;

export function Study({onLegacy}: {onLegacy: () => void}) {
  const [scenario, setScenario] = useState('standard');
  const [metric, setMetric] = useState<keyof typeof measures>('lookup');
  const [pair, setPair] = useState('eligible-unrestricted');
  const options = study.intervals.filter(c => c.scenario === scenario);
  const interval = options.find(c => c.contrast === pair)!;
  const data = study.rows.filter(r => r.run === scenario).sort((a,b) => b.net-a.net);
  const [a,b] = pair.split('-');
  const max = Math.max(...data.map(r => r[metric]), 0.001);
  const spec = study.scenarios[scenario as keyof typeof study.scenarios];
  const select = 'bg-surface-container-high border border-outline-variant rounded-lg py-2 px-3 text-sm max-w-full';
  return <section className="text-sm space-y-5 min-w-0">
    <div className="flex flex-wrap items-end justify-between gap-3">
      <div>
        <p className="uppercase text-primary text-xs tracking-widest">Synthetic holdout · {data[0].invoices.toLocaleString()} invoices</p>
        <h1 className="text-2xl md:text-3xl font-semibold mt-2">When is history worth fetching?</h1>
      </div>
      <button className="text-secondary underline underline-offset-4" onClick={onLegacy}>Historical attempt comparison</button>
    </div>
    <div className="flex flex-wrap gap-2" aria-label="Scenarios">
      {Object.keys(study.scenarios).map(key =>
        <button key={key} aria-pressed={key===scenario} onClick={() => setScenario(key)}
          className={'px-3 py-2 rounded-full text-xs font-semibold '+(key===scenario?'bg-primary text-on-primary':'bg-surface-container-high hover:bg-surface-container-highest')}>
          {names[key]}
        </button>)}
    </div>
    <div className="grid md:grid-cols-2 gap-4">
      <div className="rounded-xl bg-surface-container-low p-5 space-y-3">
        <p className="text-on-surface-variant">Paired net difference per invoice</p>
        <select className={select} aria-label="Policy contrast" value={pair} onChange={e => setPair(e.target.value)}>
          {options.map(o => <option key={o.contrast} value={o.contrast}>
            {o.contrast.split('-').map(k=>names[k]).join(' minus ')}
          </option>)}
        </select>
        <p className="text-3xl font-semibold tabular-nums" aria-live="polite">{money(interval.difference)}</p>
        <p>95% bootstrap interval · {money(interval.lower)} to {money(interval.upper)}</p>
        <p className="text-on-surface-variant text-xs">{interval.lower <= 0 && interval.upper >= 0 ?
          'Inconclusive. The interval includes zero.' : 'The interval excludes zero in this simulation.'} Secondary contrasts are exploratory.</p>
      </div>
      <div className="rounded-xl bg-surface-container-low p-5 space-y-3">
        <div className="flex items-center justify-between gap-2 flex-wrap">
          <h2>Mean per invoice</h2>
          <select aria-label="Burden metric" className={select} value={metric} onChange={e => setMetric(e.target.value as keyof typeof measures)}>
            {Object.entries(measures).map(([k,v])=><option key={k} value={k}>{v}</option>)}
          </select>
        </div>
        {[a,b].map((key,i) => {
          const value=data.find(r=>r.policy===key)![metric];
          return <div key={key}>
            <div className="flex justify-between pb-1.5"><span>{names[key]}</span><span>{value.toFixed(3)}</span></div>
            <div className="bg-surface h-3 rounded-full"><div className={(i?'bg-secondary':'bg-primary')+' h-full rounded-full'} style={{width:(100*value/max)+'%'}} /></div>
          </div>;
        })}
        <p className="text-xs text-on-surface-variant">Reminder cap {spec.cap} · ₹{spec.fee} per read · {spec.outage*100}% outage probability</p>
      </div>
    </div>
    <div className="overflow-x-auto rounded-xl border border-surface-container-high">
      <table className="w-full text-right whitespace-nowrap text-xs md:text-sm tabular-nums">
        <caption className="text-left p-4 text-on-surface-variant">All policies · Mean outcomes per initially failed invoice</caption>
        <thead className="bg-surface-container-high"><tr>{['Policy','Net','Paid','Reads','Failed reads','Reminders','Retries','All fees'].map((v,i) =>
          <th key={v} className={'p-3 font-medium '+(!i?'text-left':'')}>{v}</th>)}</tr></thead>
        <tbody>{data.map(r=><tr key={r.policy} className="border-t border-surface-container-high">
          <th className={'text-left p-3 font-medium '+(r.policy===a?'text-primary':r.policy===b?'text-secondary':'')}>{names[r.policy]}</th>
          {[money(r.net),(r.paid*100).toFixed(2)+'%',r.lookup.toFixed(3),r.failed_read.toFixed(3),r.nudges.toFixed(3),r.attempts.toFixed(3),money(r.action_cost+r.lookup_fee)].map((v,i) =>
            <td className="p-3" key={i}>{v}</td>)}
        </tr>)}</tbody>
      </table>
    </div>
    <p className="text-on-surface-variant text-xs">These are fixed simulation results. Live decisions use a separate model. Eligible gain prices only permitted actions. Unrestricted gain also prices blocked actions. Both enforce the same limits before execution.</p>
  </section>;
}
