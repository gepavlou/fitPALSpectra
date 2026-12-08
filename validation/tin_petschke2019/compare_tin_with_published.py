"""Compare fitPALSpectra batch fits with Petschke et al., Data in Brief 22 (2019) 16-29.

Usage: python3 -I compare_published.py <tin_fits.csv>
Published values: Table 8 (measured, DQuickLTFit), Table 11 (simulated, DQuickLTFit),
Table 10 (generator inputs). Lifetimes in ps.
"""
import csv
import sys

LEVELS = ["500k", "1000k", "1500k", "2000k", "2500k", "2800k"]
# (value, sigma): tau1, I1, tau2, I2, tau3, I3
T8 = {
    "500k": [(196.9, 3.8), (0.862, 0.029), (423, 22), (0.1337, 0.0029), (3904, 559), (0.00470, 0.00040)],
    "1000k": [(197.0, 2.7), (0.864, 0.019), (429, 15), (0.1312, 0.0019), (4535, 414), (0.00520, 0.00030)],
    "1500k": [(194.3, 2.7), (0.842, 0.020), (405, 13), (0.1530, 0.0024), (3658, 270), (0.00530, 0.00030)],
    "2000k": [(194.6, 2.4), (0.837, 0.019), (399, 11), (0.1570, 0.0023), (3269, 202), (0.00570, 0.00020)],
    "2500k": [(192.6, 2.5), (0.8236, 0.0191), (387, 10), (0.1706, 0.0026), (3053, 170), (0.00580, 0.00020)],
    "2800k": [(191.9, 2.4), (0.8192, 0.0182), (384.9, 9.5), (0.1750, 0.0026), (3062, 158), (0.00580, 0.00020)],
}
T11 = {
    "500k": [(194.6, 2.8), (0.836, 0.028), (395, 18), (0.1607, 0.0036), (2954, 528), (0.0036, 0.0003)],
    "1000k": [(192.4, 2.0), (0.824, 0.020), (388, 12), (0.1713, 0.0028), (2858, 259), (0.0046, 0.0003)],
    "1500k": [(192.7, 1.7), (0.824, 0.016), (387.5, 9.3), (0.1715, 0.0023), (3083, 207), (0.0049, 0.0003)],
    "2000k": [(192.3, 1.4), (0.820, 0.014), (385.1, 8.0), (0.1751, 0.0021), (3096, 175), (0.0049, 0.0003)],
    "2500k": [(191.5, 1.3), (0.815, 0.013), (381.1, 7.1), (0.1804, 0.0020), (3022, 151), (0.0050, 0.0003)],
    "2800k": [(190.3, 1.3), (0.804, 0.013), (374.0, 7.6), (0.1907, 0.0021), (2883, 133), (0.0052, 0.0003)],
}
T10 = [192, 0.82, 385, 0.175, 3050, 0.005]
NAMES = ["tau1", "I1", "tau2", "I2", "tau3", "I3"]
SCALE = [1e3, 1, 1e3, 1, 1e3, 1]          # ns -> ps for lifetimes

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
get = {(r["kind"], r["level"], r["statistic"]): r for r in rows}


def ours(kind, level, stat):
    r = get[(kind, level, stat)]
    return [(float(r[k]) * s, float(r["d" + k]) * s) for k, s in zip(NAMES, SCALE)], r


print("=== Measured spectra: fitPALSpectra (chi2, data weights, as DQuickLTFit) minus Table 8, in units of Table 8 sigma ===")
worst = 0
for lv in LEVELS:
    o, _ = ours("exp", lv, "neyman")
    z = [(ov - pv) / ps for (ov, _), (pv, ps) in zip(o, T8[lv])]
    worst = max(worst, max(abs(x) for x in z))
    print(f"  {lv:>5s}: " + "  ".join(f"{n}={x:+.2f}" for n, x in zip(NAMES, z)))
print(f"  largest |difference| = {worst:.2f} published sigma")

print("\n=== Measured: values across count levels (same sample and setup, so they should agree) ===")
print("| Counts | τ3 Table 8 | τ3 chi2 | τ3 Poisson | I3 Table 8 | I3 chi2 | I3 Poisson | BG data | BG chi2 | BG Poisson | red. stat chi2 / Poisson |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for lv in LEVELS:
    on, rn = ours("exp", lv, "neyman")
    op, rp = ours("exp", lv, "poisson")
    print(f"| {lv} | {T8[lv][4][0]:.0f} ± {T8[lv][4][1]:.0f} | {on[4][0]:.0f} ± {on[4][1]:.0f} | {op[4][0]:.0f} ± {op[4][1]:.0f} "
          f"| {T8[lv][5][0]:.4f} | {on[5][0]:.4f} | {op[5][0]:.4f} | {float(rn['bg_data_mean']):.2f} | {float(rn['BG']):.2f} "
          f"| {float(rp['BG']):.2f} | {float(rn['stat_red']):.2f} / {float(rp['stat_red']):.2f} |")

print("\n=== Simulated spectra (known inputs): background and long-lived component ===")
print("| Counts | BG data | BG chi2 | BG Poisson | I3 input | I3 DQuickLTFit | I3 chi2 | I3 Poisson | τ3 input | τ3 DQuickLTFit | τ3 chi2 | τ3 Poisson | red. stat chi2 / Poisson |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for lv in LEVELS:
    on, rn = ours("sim", lv, "neyman")
    op, rp = ours("sim", lv, "poisson")
    print(f"| {lv} | {float(rn['bg_data_mean']):.2f} | {float(rn['BG']):.2f} | {float(rp['BG']):.2f} | {T10[5]} "
          f"| {T11[lv][5][0]:.4f} | {on[5][0]:.4f} ± {on[5][1]:.4f} | {op[5][0]:.4f} ± {op[5][1]:.4f} | {T10[4]} "
          f"| {T11[lv][4][0]:.0f} | {on[4][0]:.0f} ± {on[4][1]:.0f} | {op[4][0]:.0f} ± {op[4][1]:.0f} "
          f"| {float(rn['stat_red']):.2f} / {float(rp['stat_red']):.2f} |")

print("\n=== Simulated: deviation from generator input, in units of each fit's own sigma ===")
for stat in ("neyman", "poisson"):
    allz = []
    for lv in LEVELS:
        o, _ = ours("sim", lv, stat)
        z = [(ov - t) / os_ for (ov, os_), t in zip(o, T10)]
        allz += z
        print(f"  {stat:7s} {lv:>5s}: " + "  ".join(f"{n}={x:+.2f}" for n, x in zip(NAMES, z)))
    print(f"  {stat}: max |z| = {max(abs(x) for x in allz):.2f}; mean z(I3) = "
          f"{sum(allz[5::6]) / 6:+.2f}; mean z(tau1) = {sum(allz[0::6]) / 6:+.2f}")
print("\n  DQuickLTFit (Table 11) deviation from input, in its own sigma:")
for lv in LEVELS:
    z = [(pv - t) / ps for (pv, ps), t in zip(T11[lv], T10)]
    print(f"  table11 {lv:>5s}: " + "  ".join(f"{n}={x:+.2f}" for n, x in zip(NAMES, z)))
