import { useEffect, useState } from 'react';
import { loadGray, resizeArea, sprite, spriteTile, toModelInput } from '../lib/images.js';
import { MODELS, classify } from '../lib/models.js';
import { demo } from '../lib/results.js';
import { Scan, Status } from './common.jsx';
import { errorText } from '../lib/errors.js';

export default function ClassifyTab({ dataset }) {
  const info = demo.datasets[dataset];
  const [examples, setExamples] = useState([]);
  const [image, setImage] = useState(null); // { gray, truth, source }
  const [probs, setProbs] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    let live = true;
    sprite(dataset, 'test').then((sheet) => {
      if (live) setExamples(info.test_labels.map((label, i) => ({ gray: spriteTile(sheet.gray, sheet.width, i), label })));
    }).catch((e) => live && setError(errorText(e)));
    return () => { live = false; };
  }, [dataset, info]);

  function choose(next) {
    setImage(next);
    setProbs(null);
    setError('');
  }

  async function upload(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    try {
      const { gray, width, height } = await loadGray(url);
      choose({ gray: Uint8ClampedArray.from(resizeArea(gray, width, height), Math.round), truth: null, source: file.name });
    } catch {
      setError('Could not read that file. Please choose a PNG or JPEG image.');
    } finally {
      URL.revokeObjectURL(url);
      e.target.value = '';
    }
  }

  async function run() {
    setBusy(true);
    setError('');
    try {
      setProbs(await classify(dataset, toModelInput(image.gray)));
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex flex-col gap-4">
      <p className="text-sm text-slate-700 dark:text-slate-300">
        The same image goes through two CNNs that differ <strong>only in their training data</strong>. Pick a real test
        image (never used for training) or upload your own; it is resized to 28×28 grayscale.
      </p>
      <div className="grid gap-6 lg:grid-cols-[1fr_1fr]">
        <div className="flex flex-col gap-3">
          <h3 className="font-display font-bold">1 · Choose an image</h3>
          <ul aria-label="Example test images" className="grid grid-cols-6 gap-1.5 sm:grid-cols-8">
            {examples.map((ex, i) => (
              <li key={i}>
                <button
                  type="button"
                  className={`block w-full rounded-[8px] ring-offset-2 ring-offset-white dark:ring-offset-slate-900 ${image?.source === `example ${i}` ? 'ring-2 ring-primary-600' : ''}`}
                  onClick={() => choose({ gray: ex.gray, truth: info.classes[ex.label], source: `example ${i}` })}
                  aria-label={`Test image ${i + 1}, true class ${info.classes[ex.label]}`}
                >
                  <Scan gray={ex.gray} alt="" />
                </button>
              </li>
            ))}
          </ul>
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn-secondary" disabled={!examples.length}
              onClick={() => { const i = Math.floor(Math.random() * examples.length); choose({ gray: examples[i].gray, truth: info.classes[examples[i].label], source: `example ${i}` }); }}>
              Random test image
            </button>
            <label className="btn-secondary cursor-pointer">
              Upload image
              <input type="file" accept="image/*" className="sr-only" onChange={upload} />
            </label>
          </div>
        </div>

        <div className="flex flex-col gap-3">
          <h3 className="font-display font-bold">2 · Classify</h3>
          {image ? (
            <div className="flex items-center gap-4">
              <div className="w-28 shrink-0"><Scan gray={image.gray} alt="Selected image" /></div>
              <p className="text-sm" data-testid="truth">
                {image.truth ? <>Ground truth: <strong>{image.truth}</strong></> : <>Uploaded: {image.source} (no ground truth)</>}
              </p>
            </div>
          ) : <p className="text-sm text-slate-600 dark:text-slate-400">No image selected yet.</p>}
          <button type="button" className="btn-primary" disabled={!image || busy} onClick={run}>
            {busy ? 'Classifying…' : 'Classify with both models'}
          </button>
          <Status busy={busy} error={error}>Loading the two classifiers (about 1 MB each, only the first time)…</Status>
          {probs && (
            <div className="grid gap-3 sm:grid-cols-2" data-testid="predictions">
              {MODELS.map((m, k) => {
                const top = probs[k].indexOf(Math.max(...probs[k]));
                return (
                  <div key={m.id} className="rounded-[12px] border border-slate-200 p-3 dark:border-slate-800">
                    <p className="text-xs font-semibold uppercase tracking-wide text-slate-600 dark:text-slate-400">{m.label} · {m.detail}</p>
                    <p className="mt-1 font-display text-lg font-bold">{info.classes[top]}</p>
                    <ul className="mt-2 flex flex-col gap-2">
                      {info.classes.map((c, j) => (
                        <li key={c} className="text-sm">
                          <div className="flex justify-between"><span>{c}</span><span className="tabular-nums">{(100 * probs[k][j]).toFixed(1)}%</span></div>
                          <div className="mt-1 h-2 rounded-full bg-slate-200 dark:bg-slate-700" aria-hidden="true">
                            <div className={`h-2 rounded-full ${j === top ? 'bg-primary-600' : 'bg-accent-500'}`} style={{ width: `${100 * probs[k][j]}%` }} />
                          </div>
                        </li>
                      ))}
                    </ul>
                  </div>
                );
              })}
            </div>
          )}
          <p className="text-xs text-slate-600 dark:text-slate-400">
            Both demo models use one seed (0), so their scores differ a little from the multi-seed averages in Results.
          </p>
        </div>
      </div>
    </div>
  );
}
