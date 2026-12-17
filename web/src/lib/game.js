export const newGame = () => ({ score: 0, rounds: 0, realLeft: null, answered: true });

export const startRound = (game, realLeft) => ({ ...game, realLeft, answered: false });

export function answer(game, pickedLeft) {
  if (game.answered) return { game, correct: null };
  const correct = pickedLeft === game.realLeft;
  return {
    game: { ...game, answered: true, rounds: game.rounds + 1, score: game.score + (correct ? 1 : 0) },
    correct,
  };
}

export const percent = (game) => (game.rounds ? Math.round((100 * game.score) / game.rounds) : 0);
