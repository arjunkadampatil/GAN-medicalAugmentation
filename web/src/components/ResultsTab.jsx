import { SETTING_NAMES, demo, fmt } from '../lib/results.js';

export default function ResultsTab({ dataset }) {
  const { rows, fid, figures, title } = demo.datasets[dataset];
  const real = rows.find((r) => r.setting === 'real');
  return (
    <div className="flex flex-col gap-6">
      <div>
        <h3 className="font-display font-bold">{title}: every setting on the same real test set</h3>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">Mean ± standard deviation over seeds. Only the training data changes between rows.</p>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full min-w-[620px] text-left text-sm" data-testid="results-table">
            <thead className="text-slate-600 dark:text-slate-400">
              <tr>
                {['Setting', 'Accuracy', 'Macro F1', 'ROC-AUC', 'ΔF1 vs real'].map((h) => <th key={h} scope="col" className="py-2 pr-3 font-semibold">{h}</th>)}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const delta = r.f1_mean - real.f1_mean;
                return (
                  <tr key={r.setting} className="border-t border-slate-200 tabular-nums dark:border-slate-800">
                    <th scope="row" className="py-2 pr-3 font-medium">{SETTING_NAMES[r.setting] ?? r.setting}</th>
                    <td className="py-2 pr-3">{fmt(r.accuracy_mean)} ± {fmt(r.accuracy_std)}</td>
                    <td className="py-2 pr-3">{fmt(r.f1_mean)} ± {fmt(r.f1_std)}</td>
                    <td className="py-2 pr-3">{fmt(r.auc_mean)} ± {fmt(r.auc_std)}</td>
                    <td className="py-2">{r.setting === 'real' ? '–' : `${delta >= 0 ? '+' : ''}${fmt(delta)}`}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <dl className="grid gap-3 sm:grid-cols-3">
        {[['FID, final generator', fid.generator_final], ['FID, early generator', fid.generator_early], ['FID, real vs real (floor)', fid.real_train_vs_real_test]].map(([k, v]) => (
          <div key={k} className="rounded-[12px] border border-slate-200 p-3 dark:border-slate-800">
            <dt className="text-xs font-semibold uppercase tracking-wide text-slate-600 dark:text-slate-400">{k}</dt>
            <dd className="font-display text-2xl font-bold tabular-nums">{v.toFixed(1)}</dd>
          </div>
        ))}
      </dl>

      <div className="grid gap-4 md:grid-cols-2">
        {figures.map((f) => (
          <figure key={f.src} className="rounded-[12px] border border-slate-200 bg-white p-2 dark:border-slate-800">
            <img src={`/${f.src}`} alt={f.caption} width={f.width} height={f.height} loading="lazy" decoding="async" className="h-auto w-full" />
            <figcaption className="mt-2 text-xs text-slate-700">{f.caption}</figcaption>
          </figure>
        ))}
      </div>
    </div>
  );
}
