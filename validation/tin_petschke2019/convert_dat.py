"""Convert a DDRS4PALS/DQuickLTFit-style .dat spectrum (1 or 2 columns: [channel,] counts)
into the fitPALSpectra input format (4-line header + counts).

Usage: python3 -I convert_dat.py <in.dat> <out.txt> <title> <dt_ns> <fwhm_guess_ns>
Prints a short summary (channels, total counts, peak channel, background estimate).
"""
import sys
import numpy as np

src, dst, title, dt, fwhm = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])

rows = []
with open(src, encoding='utf-8', errors='replace') as f:
    for line in f:
        parts = line.replace(',', ' ').split()
        if not parts:
            continue
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            continue          # skip any text header line
        rows.append(vals)
ncol = {len(r) for r in rows}
if ncol == {1}:
    counts = np.array([r[0] for r in rows])
elif ncol == {2}:
    counts = np.array([r[1] for r in rows])
else:
    raise SystemExit(f'unexpected column layout: {sorted(ncol)}')
if not np.allclose(counts, np.round(counts)):
    raise SystemExit('counts are not integers')
counts = counts.astype(np.int64)

with open(dst, 'w', encoding='utf-8') as f:
    f.write(f'{title}\n{dt}\n2\n{fwhm}\n')
    for i in range(0, len(counts), 10):
        f.write('\t' + '\t'.join(str(c) for c in counts[i:i + 10]) + '\t\n')

pk = int(np.argmax(counts))
pre = counts[max(0, pk - 300):max(1, pk - 100)]
print(f'channels={len(counts)} total={counts.sum()} peak_channel(1-based)={pk + 1} peak_counts={counts[pk]} '
      f'pre-peak mean={pre.mean():.2f} last-500 mean={counts[-500:].mean():.2f}')
