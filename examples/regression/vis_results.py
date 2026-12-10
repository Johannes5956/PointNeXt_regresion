#!/usr/bin/env python
# coding: utf-8
# ÆNDRET af Claude 10/12: Johannes' kopi af examples/segmentation/vis_results.py.
# Originalen åbner S3DIS-.obj-filer fra en visualization-mappe og viser dem i 3D (vis_multi_points).
# Til regression laver filen i stedet rapportfigurer og en nøgletalstabel ud fra en kørsel i log/regresion/.
# Loggen bliver som før. Figurerne kommer oveni, i <run-mappe>/figurer/.
#
# Kør fra forkens rod:   python examples/regression/vis_results.py                 (nyeste kørsel)
#                        python examples/regression/vis_results.py --run log/regresion/<kørsel>
# main.py kalder også lav_figurer(cfg.run_dir) automatisk til sidst.
import __init__  # som i originalen
import os, re, glob, json, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # gemmer kun filer, åbner ingen vinduer
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# --------------------------------
FARVE = {'aarhus': '#257de0', 'holstebro': '#ec4647'}   # Aarhus blå, Holstebro rød (Johannes' regel)
NAVN = {'aarhus': 'Aarhus', 'holstebro': 'Holstebro'}
TRAIN_FARVE, VAL_FARVE, INK, MUT = '#3a3a3a', '#e08a00', '#1b1b1b', '#6b6b6b'
DPI = 300
MAX_PUNKTER_VIS = 40000   # punktsky-figuren tynder til højst så mange punkter pr. litra
# --------------------------------

plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#9a9a9a', 'axes.labelcolor': INK,
                     'xtick.color': MUT, 'ytick.color': MUT, 'axes.titleweight': 'bold',
                     'axes.titlesize': 11, 'axes.titlelocation': 'left'})


def _stil(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    ax.grid(True, color='#e6e6e6', lw=0.8)
    ax.set_axisbelow(True)


def _hele_epoker(ax):
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def _noegletal(sand, pred):
    sand, pred = np.asarray(sand, float), np.asarray(pred, float)
    n = len(sand)
    if n == 0:
        return dict(n=0, rmse=np.nan, mae=np.nan, bias=np.nan, r2=np.nan, rel_rmse=np.nan)
    fejl = pred - sand
    var = ((sand - sand.mean()) ** 2).sum()
    return dict(n=n, rmse=float(np.sqrt((fejl ** 2).mean())), mae=float(np.abs(fejl).mean()),
                bias=float(fejl.mean()), r2=float(1 - (fejl ** 2).sum() / var) if n > 1 and var > 0 else np.nan,
                rel_rmse=float(100 * np.sqrt((fejl ** 2).mean()) / sand.mean()))


def _epoker(run_dir):
    """Tal pr. epoke. Først fra tensorboard-filen (har også train-loss), ellers fra .log-filen."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        ev = glob.glob(os.path.join(run_dir, 'events.out.tfevents.*'))
        acc = EventAccumulator(max(ev, key=os.path.getmtime)).Reload()
        d = {}
        for tag in ['train_loss', 'train_rmse', 'val_rmse', 'val_r2', 'lr']:
            if tag in acc.Tags()['scalars']:
                for e in acc.Scalars(tag):
                    d.setdefault(e.step, {})[tag] = e.value
        if d:
            return pd.DataFrame.from_dict(d, orient='index').sort_index().rename_axis('epoke').reset_index()
    except Exception:
        pass
    rk = []
    for log in glob.glob(os.path.join(run_dir, '*.log')):
        for linje in open(log, encoding='utf-8', errors='ignore'):
            m = re.search(r'Epoch (\d+) LR ([\d.e-]+) train_rmse ([\d.]+), val_rmse ([\d.]+), val_r2 ([-\d.]+)', linje)
            if m:
                rk.append(dict(epoke=int(m[1]), lr=float(m[2]), train_rmse=float(m[3]),
                               val_rmse=float(m[4]), val_r2=float(m[5])))
    return pd.DataFrame(rk)


def fig_laeringskurve(ep, ud):
    har_loss = 'train_loss' in ep
    fig, axs = plt.subplots(1, 2 if har_loss else 1, figsize=(10 if har_loss else 5.5, 3.8),
                            constrained_layout=True, squeeze=False)
    axs = axs[0]
    if har_loss:
        ax = axs[0]
        ax.plot(ep.epoke, ep.train_loss, color=TRAIN_FARVE, lw=2, marker='o', ms=3)
        ax.set_title('Træningstab (MSE på standardiseret vedmasse)')
        ax.set_xlabel('Epoke'); ax.set_ylabel('Tab (enhedsløs)')
        _stil(ax); _hele_epoker(ax)
    ax = axs[-1]
    ax.plot(ep.epoke, ep.train_rmse, color=TRAIN_FARVE, lw=2, marker='o', ms=3, label='Train')
    ax.plot(ep.epoke, ep.val_rmse, color=VAL_FARVE, lw=2, marker='o', ms=3, label='Validering')
    b = ep.loc[ep.val_rmse.idxmin()]
    ax.scatter([b.epoke], [b.val_rmse], s=90, facecolor='none', edgecolor=VAL_FARVE, lw=1.5, zorder=5)
    hoejre = b.epoke > (ep.epoke.min() + ep.epoke.max()) / 2  # teksten til venstre, hvis punktet er i højre halvdel
    ax.annotate(f'Bedste model: epoke {int(b.epoke)}\nval-RMSE {b.val_rmse:.0f} m³/ha', (b.epoke, b.val_rmse),
                xytext=(-10 if hoejre else 10, -34), textcoords='offset points', fontsize=9, color=INK,
                ha='right' if hoejre else 'left')
    ax.set_title('Fejl pr. epoke (RMSE)')
    ax.set_xlabel('Epoke'); ax.set_ylabel('RMSE (m³/ha)')
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    _stil(ax); _hele_epoker(ax)
    fig.savefig(os.path.join(ud, '01_laeringskurve.png'), dpi=DPI, facecolor='white')
    plt.close(fig)


def fig_forudsagt_mod_sand(df, ud, titel):
    fig, ax = plt.subplots(figsize=(5.6, 5.4), constrained_layout=True)
    hi = float(max(df.sand.max(), df.forudsagt.max())) * 1.08
    ax.plot([0, hi], [0, hi], color=MUT, lw=1, ls='--', zorder=1)
    ax.text(hi * 0.97, hi * 0.93, '1:1', color=MUT, ha='right', fontsize=9)
    for k, g in df.groupby('kommune'):
        ax.scatter(g.sand, g.forudsagt, s=36, color=FARVE.get(k, '#777'), edgecolor='white', lw=0.8,
                   label=f'{NAVN.get(k, k)} (n={len(g)})', zorder=3)
    s = _noegletal(df.sand, df.forudsagt)
    ax.text(0.03, 0.97, f"RMSE {s['rmse']:.1f} m³/ha ({s['rel_rmse']:.0f} %)\nMAE {s['mae']:.1f} m³/ha\n"
                        f"Bias {s['bias']:+.1f} m³/ha\nR² {s['r2']:.2f}",
            transform=ax.transAxes, va='top', fontsize=9.5, color=INK,
            bbox=dict(fc='white', ec='#d0d0d0', boxstyle='round,pad=0.4'))
    ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_aspect('equal')
    ax.set_xlabel('Sand vedmasse (m³/ha)'); ax.set_ylabel('Forudsagt vedmasse (m³/ha)')
    ax.set_title(f'Forudsagt mod sand vedmasse, {titel}')
    ax.legend(frameon=False, loc='lower right')
    _stil(ax)
    fig.savefig(os.path.join(ud, '02_forudsagt_mod_sand.png'), dpi=DPI, facecolor='white')
    plt.close(fig)


def fig_residualer(df, ud, titel):
    df = df.assign(rest=df.forudsagt - df.sand)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), constrained_layout=True, gridspec_kw={'width_ratios': [1.6, 1]})
    ax = axs[0]
    ax.axhline(0, color=MUT, lw=1, ls='--')
    for k, g in df.groupby('kommune'):
        ax.scatter(g.sand, g.rest, s=32, color=FARVE.get(k, '#777'), edgecolor='white', lw=0.8, label=NAVN.get(k, k))
    ax.set_xlabel('Sand vedmasse (m³/ha)'); ax.set_ylabel('Forudsagt − sand (m³/ha)')
    ax.set_title('Fejl pr. litra (over 0 = overvurderet)')
    ax.legend(frameon=False)
    _stil(ax)
    ax = axs[1]
    m = float(np.abs(df.rest).max()) * 1.05 or 1.0
    bins = np.linspace(-m, m, 13)
    grp = [(k, g.rest.values) for k, g in df.groupby('kommune')]
    ax.hist([v for _, v in grp], bins=bins, stacked=True, color=[FARVE.get(k, '#777') for k, _ in grp],
            edgecolor='white', lw=1.2, label=[NAVN.get(k, k) for k, _ in grp])
    ax.axvline(0, color=MUT, lw=1, ls='--')
    ax.set_xlabel('Forudsagt − sand (m³/ha)'); ax.set_ylabel('Antal litra')
    ax.set_title('Fordeling af fejl')
    _stil(ax)
    fig.suptitle(f'Residualer, {titel}', x=0.01, ha='left', fontweight='bold', fontsize=12)
    fig.savefig(os.path.join(ud, '03_residualer.png'), dpi=DPI, facecolor='white')
    plt.close(fig)


def fig_punktskyer(df, raw_dir, ud):
    df = df.assign(abs_fejl=(df.forudsagt - df.sand).abs()).sort_values('abs_fejl').reset_index(drop=True)
    valg = {0: 'Mindste fejl', len(df) // 2: 'Typisk fejl (median)', len(df) - 1: 'Største fejl'}
    valg = {i: t for i, t in valg.items() if os.path.exists(os.path.join(raw_dir, df.fil[i] + '.npy'))}
    if not valg:
        return False
    fig, axs = plt.subplots(2, len(valg), figsize=(4.6 * len(valg), 8.2), constrained_layout=True, squeeze=False,
                            gridspec_kw={'height_ratios': [1.6, 1]})
    rng = np.random.default_rng(0)
    for j, (i, t) in enumerate(valg.items()):
        r = df.loc[i]
        p = np.load(os.path.join(raw_dir, r.fil + '.npy'))[:, :3]
        if len(p) > MAX_PUNKTER_VIS:
            p = p[rng.choice(len(p), MAX_PUNKTER_VIS, replace=False)]
        p = p[np.argsort(p[:, 2])]  # høje punkter tegnes øverst
        top, side = axs[0, j], axs[1, j]
        sc = top.scatter(p[:, 0], p[:, 1], c=p[:, 2], s=0.4, cmap='viridis', vmin=0, rasterized=True)
        top.set_aspect('equal'); top.set_xticks([]); top.set_yticks([])
        top.set_title(f"{t}: {r.bevoksning_id.split('|')[-1]} ({NAVN.get(r.kommune, r.kommune)})\n"
                      f"Sand {r.sand:.0f} m³/ha\nForudsagt {r.forudsagt:.0f} m³/ha", fontsize=10)
        for s in top.spines.values():
            s.set_visible(False)
        akse = int(np.ptp(p[:, 1]) > np.ptp(p[:, 0]))  # sidebillede langs litraets længste retning
        side.scatter(p[:, akse] - p[:, akse].min(), p[:, 2], c=p[:, 2], s=0.4, cmap='viridis', vmin=0, rasterized=True)
        side.set_xlabel('Afstand langs litraet (m)'); side.set_ylabel('Højde over terræn (m)')
        _stil(side)
    fig.colorbar(sc, ax=axs[1, :].tolist(), orientation='horizontal', shrink=0.6, aspect=40,
                 label='Højde over terræn (m)')
    fig.suptitle('Punktskyer for udvalgte test-litra: set oppefra (øverst) og fra siden (nederst)',
                 x=0.01, ha='left', fontweight='bold', fontsize=12)
    fig.savefig(os.path.join(ud, '04_punktskyer.png'), dpi=DPI, facecolor='white')
    plt.close(fig)
    return True


def gem_noegletal(df, ep, run_dir, ud, titel):
    rk = [dict(gruppe=f'{titel}, alle', **_noegletal(df.sand, df.forudsagt))]
    for k, g in df.groupby('kommune'):
        rk.append(dict(gruppe=f'{titel}, {NAVN.get(k, k)}', **_noegletal(g.sand, g.forudsagt)))
    t = pd.DataFrame(rk)
    t.to_csv(os.path.join(ud, 'noegletal.csv'), index=False, float_format='%.3f')
    md = ['# Nøgletal', '', f'Kørsel: `{os.path.basename(os.path.normpath(run_dir))}`', '',
          '| Gruppe | n | RMSE (m³/ha) | Relativ RMSE | MAE (m³/ha) | Bias (m³/ha) | R² |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for r in t.itertuples():
        md.append(f'| {r.gruppe} | {r.n} | {r.rmse:.1f} | {r.rel_rmse:.0f} % | {r.mae:.1f} | {r.bias:+.1f} | '
                  + ('–' if np.isnan(r.r2) else f'{r.r2:.2f}') + ' |')
    md += ['', 'Bias = gennemsnit af (forudsagt − sand). Positiv bias = modellen overvurderer. '
               'Relativ RMSE = RMSE / gennemsnitlig sand vedmasse.']
    if len(ep):
        b = ep.loc[ep.val_rmse.idxmin()]
        md += ['', f'Bedste model: epoke {int(b.epoke)} af {int(ep.epoke.max())}, val-RMSE {b.val_rmse:.1f} m³/ha.']
    std = os.path.join(run_dir, 'vedmasse_standardisering.json')
    if os.path.exists(std):
        s = json.load(open(std, encoding='utf-8'))
        md += [f"Standardisering (fra {s['n_train']} train-litra): middel {s['middel_m3ha']:.1f}, "
               f"spredning {s['spredning_m3ha']:.1f} m³/ha."]
    open(os.path.join(ud, 'noegletal.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n')


def lav_figurer(run_dir, data_root=None):
    """Laver <run_dir>/figurer/ med PNG-figurer (300 dpi) og noegletal.csv/.md. Returnerer mappen."""
    ud = os.path.join(run_dir, 'figurer')
    os.makedirs(ud, exist_ok=True)
    ep = _epoker(run_dir)
    if len(ep):
        ep.to_csv(os.path.join(ud, 'epoker.csv'), index=False, float_format='%.4f')
        fig_laeringskurve(ep, ud)
    navn = os.path.basename(os.path.normpath(run_dir))
    csvs = [c for c in (os.path.join(run_dir, navn + '.csv'), os.path.join(run_dir, navn + '_test.csv'))
            if os.path.exists(c)]
    if not csvs:
        print(f'Ingen forudsigelser (csv) i {run_dir}; laver kun læringskurven.')
        return ud
    df = pd.read_csv(csvs[0]).rename(columns={'sand_vedmasse_m3ha': 'sand', 'forudsagt_vedmasse_m3ha': 'forudsagt'})
    df['kommune'] = df.bevoksning_id.astype(str).str.split('|').str[0]
    titel = f'test-litra (n={len(df)})'
    fig_forudsagt_mod_sand(df, ud, titel)
    fig_residualer(df, ud, titel)
    gem_noegletal(df, ep, run_dir, ud, 'Test')
    if data_root is None:
        cfg_fil = os.path.join(run_dir, 'cfg.yaml')
        if os.path.exists(cfg_fil):
            # cfg.yaml er gemt som EasyConfig-objekt, så yaml.safe_load kan ikke læse den; data_root findes med søgning
            m = re.search(r'^\s*data_root:\s*(\S+)', open(cfg_fil, encoding='utf-8').read(), re.M)
            data_root = m[1].strip('\'"') if m else None
    if data_root and not fig_punktskyer(df, os.path.join(data_root, 'raw'), ud):
        print(f'Fandt ikke punktskyerne i {data_root}/raw; springer 04_punktskyer.png over.')
    print(f'Figurer og nøgletal gemt i {ud}')
    return ud


if __name__ == '__main__':
    ap = argparse.ArgumentParser('Rapportfigurer for en regressionskørsel')
    ap.add_argument('--run', default=None, help='kørselsmappe; standard er nyeste i log/regresion')
    ap.add_argument('--data_root', default=None, help='standard: data_root fra kørslens cfg.yaml')
    a = ap.parse_args()
    run = a.run or max(glob.glob(os.path.join('log', 'regresion', '*', '')), key=os.path.getmtime)
    lav_figurer(run, a.data_root)
