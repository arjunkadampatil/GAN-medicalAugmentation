import demo from '../data/demo.json';

export { demo };
export const DATASETS = Object.keys(demo.datasets);

export const SETTING_NAMES = {
  real: 'Real only (0%)',
  classical: 'Real + flip/shift',
  gan_final_50: '+50% GAN (final)',
  gan_final_100: '+100% GAN (final)',
  gan_final_200: '+200% GAN (final)',
  gan_early_50: '+50% GAN (early)',
  gan_early_100: '+100% GAN (early)',
  gan_early_200: '+200% GAN (early)',
  gan_final_balance: 'GAN class balancing',
};

export const shortName = (dataset) => demo.datasets[dataset].title.split(' ·')[0];

// Headline numbers per dataset, computed from the committed results
export function keyResults(dataset) {
  const { rows, fid } = demo.datasets[dataset];
  const by = Object.fromEntries(rows.map((r) => [r.setting, r]));
  const gan = rows.filter((r) => r.setting.startsWith('gan_'));
  const best = (key) => gan.reduce((a, b) => (b[key] > a[key] ? b : a));
  return {
    realF1: by.real.f1_mean,
    realAuc: by.real.auc_mean,
    bestGanF1: best('f1_mean'),
    bestGanAuc: best('auc_mean'),
    classicalF1: by.classical.f1_mean,
    fidFinal: fid.generator_final,
    fidFloor: fid.real_train_vs_real_test,
  };
}

export const fmt = (x, digits = 3) => x.toFixed(digits);
