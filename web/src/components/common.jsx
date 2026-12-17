import { useMemo } from 'react';
import { grayToDataUrl } from '../lib/images.js';

export function Scan({ gray, alt, className = '' }) {
  const src = useMemo(() => grayToDataUrl(gray), [gray]);
  return <img src={src} alt={alt} width={28} height={28} className={`pixelated aspect-square w-full rounded-[8px] bg-slate-900 ${className}`} />;
}

export function Status({ busy, error, children }) {
  if (error) return <p role="alert" className="text-sm text-red-700 dark:text-red-400">{error}</p>;
  return <p role="status" aria-live="polite" className="min-h-5 text-sm text-slate-600 dark:text-slate-400">{busy ? children : ''}</p>;
}

