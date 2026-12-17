import { useState } from 'react';
import { answer, newGame, percent, startRound } from '../lib/game.js';
import { sprite, spriteTile } from '../lib/images.js';
import { generate } from '../lib/models.js';
import { demo } from '../lib/results.js';
import { Scan, Status } from './common.jsx';
import { errorText } from '../lib/errors.js';

export default function SpotTab({ dataset }) {
  const [game, setGame] = useState(newGame);
  const [round, setRound] = useState(null);
  const [feedback, setFeedback] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  async function next() {
    setBusy(true);
    setError('');
    setFeedback('');
    try {
      const info = demo.datasets[dataset];
      const i = Math.floor(Math.random() * info.train_labels.length);
      const label = info.train_labels[i];
      const sheet = await sprite(dataset, 'train');
      const real = spriteTile(sheet.gray, sheet.width, i);
      const [fake] = await generate(dataset, 'final', label, 1, Math.floor(Math.random() * 1e6));
      const realLeft = Math.random() < 0.5;
      setRound({ left: realLeft ? real : fake, right: realLeft ? fake : real, label: info.classes[label] });
      setGame((g) => startRound(g, realLeft));
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  }

  function pick(left) {
    const { game: g, correct } = answer(game, left);
    if (correct === null) return;
    setGame(g);
    setFeedback(correct ? 'Correct, you spotted the real scan.' : 'Fooled! That one was drawn by the GAN.');
  }

  return (
    <div className="flex flex-col gap-4">
      <p className="text-sm text-slate-700 dark:text-slate-300">
        One image is a <strong>real scan</strong> from the training set, the other was <strong>drawn by the GAN</strong>. Which is real?
      </p>
      <div className="flex flex-wrap items-center gap-3">
        <button type="button" className="btn-primary" onClick={next} disabled={busy}>{round ? 'New round' : 'Start'}</button>
        <p className="text-sm font-semibold" data-testid="score">
          Score: {game.score} / {game.rounds}{game.rounds > 0 && ` (${percent(game)}%)`}
        </p>
      </div>
      <Status busy={busy} error={error}>Loading the generator (about 10 MB, only the first time)…</Status>
      {round && (
        <>
          <p className="text-sm">Both images are labelled <strong>{round.label}</strong>.</p>
          <div className="grid max-w-xl grid-cols-2 gap-3">
            {[['left', round.left, true], ['right', round.right, false]].map(([side, gray, isLeft]) => (
              <figure key={side} className="flex flex-col gap-2">
                <Scan gray={gray} alt={`${side === 'left' ? 'Left' : 'Right'} image`} />
                <button type="button" className="btn-secondary" disabled={game.answered} onClick={() => pick(isLeft)}>
                  {side === 'left' ? 'Left' : 'Right'} is real
                </button>
              </figure>
            ))}
          </div>
          <p aria-live="polite" className="text-sm font-medium" data-testid="feedback">
            {feedback}{feedback && ' Around 50% over many rounds means the GAN fools you as often as a coin flip.'}
          </p>
        </>
      )}
    </div>
  );
}
