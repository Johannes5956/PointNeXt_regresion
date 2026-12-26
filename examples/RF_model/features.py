# Fra punktsky til én række tal pr. litra. Lavet af Claude 25/12.
# Det er de mål, man normalt bruger til at anslå vedmasse fra LiDAR uden deep learning: højdefordeling, dækning og
# tæthed i kronelaget, suppleret med de øvrige værdier, PointNeXt-modellerne får (intensitet, returer, farve).
# Tabelhøjde, kommune og areal er ikke med: de gives heller ikke direkte til PointNeXt-modellerne.
import numpy as np

KRONE = 2.0   # m over laveste punkt; punkter herunder regnes som jord og bundvegetation
PERCENTILER = [10, 25, 50, 75, 90, 95, 99]
LAG = [2, 5, 10, 15, 20, 25, np.inf]   # højdelag (m)
FARVER = ['roed', 'groen', 'blaa']


def _lagnavn(a, b):
    return f'andel_{a}_{b}m' if np.isfinite(b) else f'andel_over_{a}m'


GRUPPER = {
    'Højde': ['h_middel', 'h_spredning'] + [f'h_p{p}' for p in PERCENTILER]
             + ['h_maks', 'kronetop_middel', 'kronetop_spredning'],
    'Dækning og tæthed': ['kronedaekning', 'andel_krone', 'kronepunkter_pr_m2']
                         + [_lagnavn(a, b) for a, b in zip(LAG[:-1], LAG[1:])],
    'Intensitet': ['int_middel', 'int_spredning'],
    'Returer': ['returnummer_middel', 'antal_returer_middel'],
    'Farve (rgb)': [f'{f}_{m}' for f in FARVER for m in ('middel', 'spredning')],
}


def litra_features(pos, x):
    """pos: [N, 3] i meter (z = højde). x: [N, 6] = rgb, intensitet, returnummer, antal returer (fra ForestRegression)."""
    z = pos[:, 2]
    i_krone = z > KRONE
    if not i_krone.any():   # litra helt uden træer: brug alle punkter, så der stadig er tal
        i_krone = np.ones(len(z), bool)
    h, k = z[i_krone], x[i_krone]

    # højeste punkt i hver 1 x 1 m celle
    celle = np.floor(pos[:, :2]).astype(np.int64)
    _, nr = np.unique(celle[:, 0] * (celle[:, 1].max() + 1) + celle[:, 1], return_inverse=True)
    top = np.zeros(nr.max() + 1)
    np.maximum.at(top, nr, z)
    kronetop = top[top > KRONE] if (top > KRONE).any() else top

    f = {'h_middel': h.mean(), 'h_spredning': h.std(), 'h_maks': h.max(),
         'kronetop_middel': kronetop.mean(), 'kronetop_spredning': kronetop.std(),
         'kronedaekning': (top > KRONE).mean(),
         'andel_krone': (z > KRONE).mean(),
         'kronepunkter_pr_m2': (z > KRONE).sum() / len(top),
         'int_middel': k[:, 3].mean(), 'int_spredning': k[:, 3].std(),
         'returnummer_middel': k[:, 4].mean(), 'antal_returer_middel': k[:, 5].mean()}
    f.update({f'h_p{p}': v for p, v in zip(PERCENTILER, np.percentile(h, PERCENTILER))})
    f.update({_lagnavn(a, b): ((z > a) & (z <= b)).mean() for a, b in zip(LAG[:-1], LAG[1:])})
    for i, farve in enumerate(FARVER):
        f[f'{farve}_middel'], f[f'{farve}_spredning'] = k[:, i].mean(), k[:, i].std()
    return {navn: float(v) for navn, v in f.items()}
