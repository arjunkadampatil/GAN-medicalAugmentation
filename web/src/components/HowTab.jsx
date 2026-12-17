const STEPS = [
  ['Real data', 'MedMNIST official train / val / test splits. The test split is never used for training.'],
  ['Conditional DCGAN', 'Noise + class label → 28×28 image. Trained on the train split only.', true],
  ['Quality check', 'FID / KID against a real-vs-real floor, plus a nearest-neighbour memorisation test.'],
  ['Augment', 'Add +50 / 100 / 200% synthetic images (class ratio kept) or balance the classes.', true],
  ['Classify', 'Same CNN in every setting; best epoch by validation AUC; several seeds.'],
  ['Compare', 'Accuracy, macro F1, AUC and Welch t-tests on the same real test set.'],
];

export default function HowTab() {
  return (
    <div className="flex flex-col gap-6">
      <ol aria-label="Pipeline" className="flex flex-col items-stretch gap-2 lg:flex-row">
        {STEPS.map(([title, text, gan], i) => (
          <li key={title} className="flex flex-1 flex-col items-center gap-2 lg:flex-row">
            <div className={`w-full flex-1 self-stretch rounded-[12px] border p-3 text-sm ${gan ? 'border-primary-600 bg-primary-50 dark:bg-primary-800/20' : 'border-slate-200 dark:border-slate-800'}`}>
              <p className="font-display font-bold text-primary-700 dark:text-primary-300">{i + 1} · {title}</p>
              <p className="mt-1 text-slate-700 dark:text-slate-300">{text}</p>
            </div>
            {i < STEPS.length - 1 && <span aria-hidden="true" className="rotate-90 text-xl text-accent-700 lg:rotate-0 dark:text-accent-400">→</span>}
          </li>
        ))}
      </ol>

      <div className="grid gap-4 text-sm md:grid-cols-2">
        <div className="rounded-[12px] border border-slate-200 p-4 dark:border-slate-800">
          <h3 className="font-display font-bold">Generator (≈2.56 M parameters)</h3>
          <p className="mt-1 text-slate-700 dark:text-slate-300">
            z (100) + class embedding (50) → linear → 256×7×7 → transposed convs 7→14→28 → 1×28×28, tanh. Trained with
            DiffAugment-style shifts and one-sided label smoothing.
          </p>
        </div>
        <div className="rounded-[12px] border border-slate-200 p-4 dark:border-slate-800">
          <h3 className="font-display font-bold">Classifier (≈0.29 M parameters)</h3>
          <p className="mt-1 text-slate-700 dark:text-slate-300">
            Three VGG-style blocks (32→64→128 channels), global average pooling, dropout, linear. Same model and
            hyper-parameters in every setting.
          </p>
        </div>
        <div className="rounded-[12px] border border-slate-200 p-4 md:col-span-2 dark:border-slate-800">
          <h3 className="font-display font-bold">This page</h3>
          <p className="mt-1 text-slate-700 dark:text-slate-300">
            The trained PyTorch models are exported to ONNX (opset 17, float32; outputs checked against PyTorch within 1e-4)
            and run in your browser with ONNX Runtime Web (WebAssembly). Each model is downloaded only when a tab first needs it.
          </p>
        </div>
      </div>
    </div>
  );
}
