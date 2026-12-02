"""Rebuild the compact, track-disjoint public-text prior used by the SatNav scan adapter."""
from pathlib import Path

import numpy as np

from experiments.route_distribution_probe import text_bank
from navcore.io import digest


def cluster(records, count=24):
    rows = np.asarray([d + a for d, a in records], dtype=float)
    legs = len(records[0][0])
    scale = np.asarray([100.] * legs + [90.] * (legs - 1))
    samples = rows / scale
    centers = [samples[np.argmin(np.sum((samples - np.median(samples, axis=0))**2, axis=1))]]
    for _ in range(min(count, len(np.unique(samples, axis=0))) - 1):
        dist = np.min(np.sum((samples[:, None] - np.asarray(centers))**2, axis=2), axis=1)
        centers.append(samples[np.argmax(dist)])
    centers = np.asarray(centers)
    for _ in range(40):
        labels = np.argmin(np.sum((samples[:, None] - centers)**2, axis=2), axis=1)
        updated = np.array([samples[labels == i].mean(axis=0) for i in np.unique(labels)])
        if updated.shape == centers.shape and np.allclose(updated, centers):
            break
        centers = updated
    labels = np.argmin(np.sum((samples[:, None] - centers)**2, axis=2), axis=1)
    return sorted([(int(np.sum(labels == i)), *np.round(center*scale, 2).tolist())
                   for i, center in enumerate(centers) if np.any(labels == i)], reverse=True)


if __name__ == '__main__':
    bank = text_bank()
    path = Path(__file__).resolve().parents[1] / 'SatNav/route_text_prior.py'
    lines = ['"""Generic public training instruction numerals, quantized by experiments.quantize_route_text."""',
             '', 'TRAINING_BANK_SHA256 = ' + repr(digest(bank)), '',
             '# Each row contains its track count, forward distances in meters, then unsigned turns in degrees.',
             'ROUTE_SCRIPTS = {']
    for legs in sorted(bank, key=int):
        lines.append(f'    {legs}: (')
        lines.extend('        ' + repr(row) + ',' for row in cluster(bank[legs]))
        lines.append('    ),')
    lines.append('}')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
