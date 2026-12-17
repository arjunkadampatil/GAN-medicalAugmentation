import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import App from './App.jsx';

vi.mock('./lib/models.js', () => ({
  MODELS: [{ id: 'real', label: 'Model A', detail: 'real images only' }, { id: 'gan_final_100', label: 'Model B', detail: 'real + 100% GAN images' }],
  generate: vi.fn(async (_d, _q, _c, n) => Array.from({ length: n }, () => new Uint8ClampedArray(784))),
  classify: vi.fn(),
}));
vi.mock('./lib/images.js', async (importOriginal) => ({
  ...(await importOriginal()),
  grayToDataUrl: () => 'data:image/png;base64,',
  sprite: () => new Promise(() => {}),
}));

describe('App', () => {
  it('shows the key results for both datasets and the honest finding', () => {
    render(<App />);
    expect(screen.getByRole('heading', { name: 'Does Synthetic Data Help?' })).toBeInTheDocument();
    expect(screen.getByRole('rowheader', { name: 'BreastMNIST' })).toBeInTheDocument();
    expect(screen.getByRole('rowheader', { name: 'PneumoniaMNIST' })).toBeInTheDocument();
    expect(screen.getByText(/Honest finding/)).toBeInTheDocument();
  });

  it('generates the requested number of images', async () => {
    render(<App />);
    await userEvent.selectOptions(screen.getByLabelText('How many images'), '8');
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }));
    expect(await screen.findAllByRole('img', { name: /Synthetic malignant image/ })).toHaveLength(8);
  });

  it('switches tabs with the arrow keys', async () => {
    render(<App />);
    screen.getByRole('tab', { name: 'Generate' }).focus();
    await userEvent.keyboard('{ArrowLeft}');
    expect(screen.getByRole('tab', { name: 'How it works' })).toHaveAttribute('aria-selected', 'true');
    expect(screen.getByRole('list', { name: 'Pipeline' })).toBeVisible();
    await userEvent.keyboard('{ArrowRight}');
    expect(screen.getByRole('tab', { name: 'Generate' })).toHaveFocus();
  });

  it('shows the results table of the selected dataset', async () => {
    render(<App />);
    await userEvent.selectOptions(screen.getByLabelText('Dataset'), 'pneumoniamnist');
    await userEvent.click(screen.getByRole('tab', { name: 'Results' }));
    expect(screen.getByRole('heading', { name: /PneumoniaMNIST/ })).toBeInTheDocument();
    expect(within(screen.getByTestId('results-table')).getAllByRole('row')).toHaveLength(1 + 7);
  });
});
