"""Write the tin spectra (Petschke et al. 2019) in the 4-line-header text format used for Table 1
(title, channel width in ns, key value 2, FWHM guess in ns, then 10 counts per line), with Windows
line endings, and print a summary. Usage: python3 -I make_lt10_inputs.py <mmc2 dir> <out dir>"""
import sys
from pathlib import Path
import numpy as np

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
levels = ["500k", "1000k", "1500k", "2000k", "2500k", "2800k"]
jobs = [("ED1", f"specExp_{l}.dat", f"Sn_exp_{l}") for l in levels] + \
       [("SD1", f"specSim_{l}_simu.dat", f"Sn_sim_{l}") for l in levels]
print(f"{'file':18s} {'channels':>8s} {'total':>9s} {'in ROI':>9s} {'peak (from 0)':>13s} {'peak (from 1)':>13s} {'bg/ch':>6s}")
for sub, name, title in jobs:
    rows = []
    for line in open(src / sub / name, encoding="latin-1"):
        parts = line.split()
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            continue
        if len(vals) == 2:
            rows.append(vals)
    ch = np.array([r[0] for r in rows], dtype=int)
    counts = np.array([r[1] for r in rows], dtype=np.int64)
    assert np.array_equal(ch, np.arange(len(ch))), name   # channel column runs 0, 1, 2, ...
    with open(out / f"{title}.txt", "w", encoding="ascii", newline="\r\n") as f:
        f.write(f"{title}\n0.005\n2\n0.205\n")
        for i in range(0, len(counts), 10):
            f.write("\t" + "\t".join(str(c) for c in counts[i:i + 10]) + "\t\n")
    pk = int(np.argmax(counts))
    bg = counts[9000:9481].mean()
    print(f"{title + '.txt':18s} {len(counts):8d} {counts.sum():9d} {counts[329:9481].sum():9d} {pk:13d} {pk + 1:13d} {bg:6.2f}")
