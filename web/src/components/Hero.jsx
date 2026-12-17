import { DATASETS, SETTING_NAMES, fmt, keyResults, shortName } from '../lib/results.js';

const CHIPS = ['MedMNIST v2 · 28×28', 'Conditional DCGAN', 'FID · KID · memorisation check', '9 settings × 3–5 seeds', 'Runs in your browser'];

export default function Hero() {
  return (
    <section aria-labelledby="title" className="flex flex-col gap-4">
      <div className="rounded-[12px] bg-gradient-to-br from-primary-800 via-primary-600 to-accent-700 p-5 text-white sm:p-7">
        <h1 id="title" className="font-display text-2xl font-extrabold tracking-tight sm:text-4xl">Does Synthetic Data Help?</h1>
        <p className="mt-2 max-w-3xl text-sm text-primary-50 sm:text-base">
          A class-conditional DCGAN draws extra training images for two small medical datasets. Does adding them make a CNN
          classifier better? Generate scans, try to spot the fake, and compare two models yourself.
        </p>
        <ul className="mt-4 flex flex-wrap gap-2" aria-label="Highlights">
          {CHIPS.map((c) => <li key={c} className="rounded-full bg-white/15 px-3 py-1 text-xs font-medium">{c}</li>)}
        </ul>
      </div>

      <div className="card p-4 sm:p-5">
        <h2 className="font-display text-lg font-bold">Key results</h2>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full min-w-[640px] text-left text-sm">
            <thead className="text-slate-600 dark:text-slate-400">
              <tr>
                <th scope="col" className="py-2 pr-3 font-semibold">Dataset</th>
                <th scope="col" className="py-2 pr-3 font-semibold">Real-only F1 / AUC</th>
                <th scope="col" className="py-2 pr-3 font-semibold">Best GAN F1</th>
                <th scope="col" className="py-2 pr-3 font-semibold">Best GAN AUC</th>
                <th scope="col" className="py-2 pr-3 font-semibold">Flip/shift F1</th>
                <th scope="col" className="py-2 font-semibold">FID final (real floor)</th>
              </tr>
            </thead>
            <tbody>
              {DATASETS.map((d) => {
                const k = keyResults(d);
                return (
                  <tr key={d} className="border-t border-slate-200 dark:border-slate-800">
                    <th scope="row" className="py-2 pr-3 font-semibold">{shortName(d)}</th>
                    <td className="py-2 pr-3 tabular-nums">{fmt(k.realF1)} / {fmt(k.realAuc)}</td>
                    <td className="py-2 pr-3 tabular-nums">{fmt(k.bestGanF1.f1_mean)} <span className="text-slate-600 dark:text-slate-400">({SETTING_NAMES[k.bestGanF1.setting]})</span></td>
                    <td className="py-2 pr-3 tabular-nums">{fmt(k.bestGanAuc.auc_mean)} <span className="text-slate-600 dark:text-slate-400">({SETTING_NAMES[k.bestGanAuc.setting]})</span></td>
                    <td className="py-2 pr-3 tabular-nums">{fmt(k.classicalF1)}</td>
                    <td className="py-2 tabular-nums">{k.fidFinal.toFixed(1)} ({k.fidFloor.toFixed(1)})</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="mt-4 rounded-[12px] border-l-4 border-accent-500 bg-slate-50 p-3 text-sm dark:bg-slate-800/60">
          <strong>Honest finding:</strong> GAN images did <strong>not</strong> raise macro F1 on either dataset (no change was
          statistically significant). Adding +200% GAN images gave the best ROC-AUC on both, by a small margin, and plain
          flip/shift augmentation was as good or better on BreastMNIST.
        </p>
      </div>
    </section>
  );
}
