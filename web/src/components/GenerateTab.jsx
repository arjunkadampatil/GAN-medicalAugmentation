import { useState } from 'react';
import { generate } from '../lib/models.js';
import { demo } from '../lib/results.js';
import { Scan, Status } from './common.jsx';
import { errorText } from '../lib/errors.js';

export default function GenerateTab({ dataset }) {
  const classes = demo.datasets[dataset].classes;
  const [classIndex, setClassIndex] = useState(0);
  const [quality, setQuality] = useState('final');
  const [count, setCount] = useState(16);
  const [seed, setSeed] = useState(7);
  const [images, setImages] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const cls = Math.min(classIndex, classes.length - 1);

  async function run() {
    setBusy(true);
    setError('');
    try {
      const out = await generate(dataset, quality, cls, count, seed);
      setImages({ out, label: classes[cls], quality });
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex flex-col gap-4">
      <p className="text-sm text-slate-700 dark:text-slate-300">
        The generator turns random noise plus a class label into a new 28×28 scan. Compare the early checkpoint (10% of
        training) with the final one.
      </p>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div>
          <label htmlFor="gen-class" className="label">Class</label>
          <select id="gen-class" className="field" value={cls} onChange={(e) => setClassIndex(Number(e.target.value))}>
            {classes.map((c, i) => <option key={c} value={i}>{c}</option>)}
          </select>
        </div>
        <fieldset>
          <legend className="label">Generator checkpoint</legend>
          <div className="flex gap-2">
            {[['final', 'Final'], ['early', 'Early (10%)']].map(([value, text]) => (
              <label key={value} className={`btn flex-1 cursor-pointer border ${quality === value ? 'border-primary-600 bg-primary-50 text-primary-800 dark:bg-primary-800/30 dark:text-primary-100' : 'border-slate-300 dark:border-slate-700'}`}>
                <input type="radio" name="quality" value={value} checked={quality === value} onChange={() => setQuality(value)} className="sr-only" />
                {text}
              </label>
            ))}
          </div>
        </fieldset>
        <div>
          <label htmlFor="gen-count" className="label">How many images</label>
          <select id="gen-count" className="field" value={count} onChange={(e) => setCount(Number(e.target.value))}>
            {[8, 16, 24, 32].map((n) => <option key={n} value={n}>{n}</option>)}
          </select>
        </div>
        <div>
          <label htmlFor="gen-seed" className="label">Seed</label>
          <div className="flex gap-2">
            <input id="gen-seed" type="number" min={0} className="field" value={seed} onChange={(e) => setSeed(Math.max(0, Number(e.target.value) || 0))} />
            <button type="button" className="btn-secondary shrink-0" onClick={() => setSeed(Math.floor(Math.random() * 100000))} aria-label="Random seed">🎲</button>
          </div>
        </div>
      </div>
      <div>
        <button type="button" className="btn-primary w-full sm:w-auto" onClick={run} disabled={busy}>
          {busy ? 'Generating…' : 'Generate'}
        </button>
      </div>
      <Status busy={busy} error={error}>Loading the generator (about 10 MB, only the first time) and generating…</Status>
      {images && (
        <ul aria-label="Generated images" data-testid="generated" className="grid grid-cols-4 gap-2 sm:grid-cols-8">
          {images.out.map((g, i) => (
            <li key={i}><Scan gray={g} alt={`Synthetic ${images.label} image ${i + 1} (${images.quality} generator)`} /></li>
          ))}
        </ul>
      )}
    </div>
  );
}
