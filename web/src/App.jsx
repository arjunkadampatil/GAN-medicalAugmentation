import { useRef, useState } from 'react';
import Hero from './components/Hero.jsx';
import GenerateTab from './components/GenerateTab.jsx';
import SpotTab from './components/SpotTab.jsx';
import ClassifyTab from './components/ClassifyTab.jsx';
import ResultsTab from './components/ResultsTab.jsx';
import HowTab from './components/HowTab.jsx';
import ThemeToggle from './components/ThemeToggle.jsx';
import { DATASETS, demo } from './lib/results.js';

const TABS = [
  { id: 'generate', label: 'Generate', Panel: GenerateTab },
  { id: 'spot', label: 'Spot the Fake', Panel: SpotTab },
  { id: 'classify', label: 'Classify', Panel: ClassifyTab },
  { id: 'results', label: 'Results', Panel: ResultsTab },
  { id: 'how', label: 'How it works', Panel: HowTab },
];

export default function App() {
  const [dataset, setDataset] = useState(DATASETS[0]);
  const [tab, setTab] = useState(TABS[0].id);
  const tabRefs = useRef({});

  function onTabKey(e, index) {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    const next = TABS[(index + step + TABS.length) % TABS.length].id;
    setTab(next);
    tabRefs.current[next]?.focus();
  }

  return (
    <div className="mx-auto flex min-h-full max-w-6xl flex-col gap-6 px-4 py-6 sm:px-6">
      <header className="flex items-center justify-between gap-3">
        <a href="https://github.com/arjunkadampatil/GAN-medicalAugmentation" className="text-sm font-semibold text-primary-700 hover:underline dark:text-primary-300">
          GAN-medicalAugmentation on GitHub
        </a>
        <ThemeToggle />
      </header>

      <Hero />

      <main className="card flex flex-col gap-5 p-4 sm:p-6">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
          <div className="sm:w-80">
            <label htmlFor="dataset" className="label">Dataset</label>
            <select id="dataset" className="field" value={dataset} onChange={(e) => setDataset(e.target.value)}>
              {DATASETS.map((d) => <option key={d} value={d}>{demo.datasets[d].title}</option>)}
            </select>
          </div>
          <p className="text-sm text-slate-600 dark:text-slate-400">Models run in your browser (ONNX Runtime Web). Nothing is uploaded.</p>
        </div>

        <div role="tablist" aria-label="Demo sections" className="-mx-1 flex gap-1 overflow-x-auto border-b border-slate-200 px-1 dark:border-slate-800">
          {TABS.map((t, i) => (
            <button
              key={t.id}
              ref={(el) => { tabRefs.current[t.id] = el; }}
              id={`tab-${t.id}`}
              role="tab"
              aria-selected={tab === t.id}
              aria-controls={`panel-${t.id}`}
              tabIndex={tab === t.id ? 0 : -1}
              onClick={() => setTab(t.id)}
              onKeyDown={(e) => onTabKey(e, i)}
              className={`min-h-11 shrink-0 whitespace-nowrap border-b-2 px-3 text-sm font-semibold transition ${
                tab === t.id
                  ? 'border-primary-600 text-primary-700 dark:border-primary-400 dark:text-primary-300'
                  : 'border-transparent text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>

        {TABS.map(({ id, Panel }) => (
          <section key={id} id={`panel-${id}`} role="tabpanel" aria-labelledby={`tab-${id}`} hidden={tab !== id}>
            {tab === id && <Panel key={dataset} dataset={dataset} />}
          </section>
        ))}
      </main>

      <footer className="pb-2 text-center text-xs text-slate-600 dark:text-slate-400">
        Research and education demo, not a medical device · Deep Learning course project P33, Team 33, Sitare University ·
        Data: MedMNIST v2 (CC BY 4.0)
      </footer>
    </div>
  );
}
