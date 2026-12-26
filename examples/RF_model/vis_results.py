# Figurer og nøgletal til random forest-modellen. Lavet af Claude 25/12.
# Figur 02, 03 og 04 og nøgletallene laves af funktioner kopieret uændret fra
# examples/regression_segmenteringmodel/vis_results.py, så de ligner de andre modellers og regnes ens.
# Kaldes af main.py. I data/figurer/RF/hoejdefilter_<x>m/:
#   01_valg_af_model.png/.csv            train- og val-RMSE for hver min_samples_leaf (i stedet for læringskurven)
#   02, 03a, 03b, 04a-c, noegletal       som de andre modeller
#   05_vigtighed.png/.csv                hvilke slags features modellen bruger
# I data/figurer/RF/: sammenligning.md/.csv og 06_sammenligning_<x>m.png (random forest mod de andre modeller)
import glob, json, os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # gemmer kun filer, åbner ingen vinduer
import matplotlib.pyplot as plt

FARVE = {'aarhus': '#257de0', 'holstebro': '#ec4647'}   # Aarhus blå, Holstebro rød (Johannes' regel)
NAVN = {'aarhus': 'Aarhus', 'holstebro': 'Holstebro'}
TRAIN_FARVE, VAL_FARVE, INK, MUT = '#3a3a3a', '#e08a00', '#1b1b1b', '#6b6b6b'
DPI = 300
MAX_PUNKTER_VIS = 40000   # punktsky-figuren tynder til højst så mange punkter pr. litra

plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#9a9a9a', 'axes.labelcolor': INK,
                     'xtick.color': MUT, 'ytick.color': MUT, 'axes.titleweight': 'bold',
                     'axes.titlesize': 11, 'axes.titlelocation': 'left'})


# ---------- kopieret uændret fra segmenteringsmodellens vis_results.py ----------
def _stil(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    ax.grid(True, color='#e6e6e6', lw=0.8)
    ax.set_axisbelow(True)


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


def _gem(fig, ud, navn):
    """NY af Claude 11/12: gemmer én figur (300 dpi) og lukker den."""
    fig.savefig(os.path.join(ud, navn), dpi=DPI, facecolor='white')
    plt.close(fig)


def fig_forudsagt_mod_sand(df, ud, titel):
    # ÆNDRET af Claude 11/12 (Johannes: "en graf der viser sand vedmasse med en streg, og hvor alle gæt er"):
    # samme stil som højdefilter-figuren i k10: åbne cirkler, sort 1:1-streg, gråt bånd = ± RMSE, ens akser fra 0.
    # (før: fyldte prikker, stiplet grå 1:1-linje, intet bånd)
    s = _noegletal(df.sand, df.forudsagt)
    fig, ax = plt.subplots(figsize=(6.4, 6.4), constrained_layout=True)
    hi = float(max(df.sand.max(), df.forudsagt.max(), 0)) * 1.08
    lo = min(0.0, float(df.forudsagt.min()) * 1.08)  # negative gæt skal også kunne ses
    x = np.array([lo, hi])
    ax.fill_between(x, x - s['rmse'], x + s['rmse'], color='#e6e6e6', lw=0, zorder=0,
                    label=f"± RMSE ({s['rmse']:.0f} m³/ha)")
    ax.plot(x, x, color='black', lw=1.2, zorder=1, label='1:1 (gæt = sand)')
    for k, g in df.groupby('kommune'):
        ax.scatter(g.sand, g.forudsagt, s=30, facecolor='none', edgecolor=FARVE.get(k, '#777'), lw=1.2,
                   label=f'{NAVN.get(k, k)} (n={len(g)})', zorder=3)
    ax.text(0.97, 0.03, f"RMSE {s['rmse']:.1f} m³/ha ({s['rel_rmse']:.0f} %)\nMAE {s['mae']:.1f} m³/ha\n"
                        f"Bias {s['bias']:+.1f} m³/ha\nR² {s['r2']:.2f}",
            transform=ax.transAxes, va='bottom', ha='right', fontsize=9.5, color=INK,
            bbox=dict(fc='white', ec='#d0d0d0', boxstyle='round,pad=0.4'))
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
    ax.set_xlabel('Sand vedmasse (m³/ha)'); ax.set_ylabel('Forudsagt vedmasse (m³/ha)')
    ax.set_title(f'Forudsagt mod sand vedmasse, {titel}')
    ax.legend(frameon=False, loc='upper left', fontsize=9)
    _stil(ax)
    fig.savefig(os.path.join(ud, '02_forudsagt_mod_sand.png'), dpi=DPI, facecolor='white')
    plt.close(fig)


def fig_residualer(df, ud, titel):
    # ÆNDRET af Claude 11/12 (Johannes: én graf pr. figur): 03_residualer.png (2 paneler) er delt i
    # 03a_residualer.png (fejl pr. litra) og 03b_fejlfordeling.png (histogram).
    df = df.assign(rest=df.forudsagt - df.sand)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    ax.axhline(0, color='black', lw=1.2)
    for k, g in df.groupby('kommune'):
        ax.scatter(g.sand, g.rest, s=30, facecolor='none', edgecolor=FARVE.get(k, '#777'), lw=1.2,
                   label=f'{NAVN.get(k, k)} (n={len(g)})')
    ax.set_xlabel('Sand vedmasse (m³/ha)'); ax.set_ylabel('Forudsagt − sand (m³/ha)')
    ax.set_title(f'Fejl pr. litra, {titel} (over 0 = overvurderet)')
    ax.legend(frameon=False)
    _stil(ax)
    _gem(fig, ud, '03a_residualer.png')
    fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    m = float(np.abs(df.rest).max()) * 1.05 or 1.0
    bins = np.linspace(-m, m, 13)
    grp = [(k, g.rest.values) for k, g in df.groupby('kommune')]
    ax.hist([v for _, v in grp], bins=bins, stacked=True, color=[FARVE.get(k, '#777') for k, _ in grp],
            edgecolor='white', lw=1.2, label=[NAVN.get(k, k) for k, _ in grp])
    ax.axvline(0, color='black', lw=1.2)
    ax.set_xlabel('Forudsagt − sand (m³/ha)'); ax.set_ylabel('Antal litra')
    ax.set_title(f'Fordeling af fejl, {titel}')
    ax.legend(frameon=False)
    _stil(ax)
    _gem(fig, ud, '03b_fejlfordeling.png')


def fig_punktskyer(df, raw_dir, ud):
    # ÆNDRET af Claude 11/12 (Johannes: én graf pr. figur): 04_punktskyer.png (2 x 3 paneler) er delt i én fil pr.
    # litra og visning: 04a-c_<mindste|median|stoerste>_oppefra.png og ..._fra_siden.png.
    df = df.assign(abs_fejl=(df.forudsagt - df.sand).abs()).sort_values('abs_fejl').reset_index(drop=True)
    valg = {0: ('a', 'mindste', 'Mindste fejl'), len(df) // 2: ('b', 'median', 'Typisk fejl (median)'),
            len(df) - 1: ('c', 'stoerste', 'Største fejl')}
    valg = {i: t for i, t in valg.items() if os.path.exists(os.path.join(raw_dir, df.fil[i] + '.npy'))}
    if not valg:
        return False
    rng = np.random.default_rng(0)
    for i, (bogstav, fil, t) in valg.items():
        r = df.loc[i]
        p = np.load(os.path.join(raw_dir, r.fil + '.npy'))[:, :3]
        if len(p) > MAX_PUNKTER_VIS:
            p = p[rng.choice(len(p), MAX_PUNKTER_VIS, replace=False)]
        p = p[np.argsort(p[:, 2])]  # høje punkter tegnes øverst
        hvem = (f"{t}: {r.bevoksning_id.split('|')[-1]} ({NAVN.get(r.kommune, r.kommune)}), "
                f"sand {r.sand:.0f}, forudsagt {r.forudsagt:.0f} m³/ha")
        fig, ax = plt.subplots(figsize=(6, 6), constrained_layout=True)
        sc = ax.scatter(p[:, 0], p[:, 1], c=p[:, 2], s=0.4, cmap='viridis', vmin=0, rasterized=True)
        ax.set_aspect('equal'); ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
        ax.set_title(f'Set oppefra\n{hvem}', fontsize=10)
        fig.colorbar(sc, ax=ax, shrink=0.7, label='Højde over terræn (m)')
        _gem(fig, ud, f'04{bogstav}_{fil}_oppefra.png')
        fig, ax = plt.subplots(figsize=(7, 3.6), constrained_layout=True)
        akse = int(np.ptp(p[:, 1]) > np.ptp(p[:, 0]))  # sidebillede langs litraets længste retning
        sc = ax.scatter(p[:, akse] - p[:, akse].min(), p[:, 2], c=p[:, 2], s=0.4, cmap='viridis', vmin=0,
                        rasterized=True)
        ax.set_xlabel('Afstand langs litraet (m)'); ax.set_ylabel('Højde over terræn (m)')
        ax.set_title(f'Set fra siden\n{hvem}', fontsize=10)
        _stil(ax)
        _gem(fig, ud, f'04{bogstav}_{fil}_fra_siden.png')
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


# ---------- kun til random forest ----------
def fig_valg_af_model(forsoeg, valgt, ud):
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    x = np.arange(len(forsoeg))
    ax.plot(x, forsoeg.train_rmse, color=TRAIN_FARVE, lw=2, marker='o', ms=4, label='Train')
    ax.plot(x, forsoeg.val_rmse, color=VAL_FARVE, lw=2, marker='o', ms=4, label='Validering')
    i = forsoeg.min_samples_leaf.tolist().index(valgt)
    ax.scatter([i], [forsoeg.val_rmse[i]], s=110, facecolor='none', edgecolor=VAL_FARVE, lw=1.5, zorder=5,
               label=f'Valgt: {valgt} (val-RMSE {forsoeg.val_rmse[i]:.0f} m³/ha)')
    ax.set_xticks(x, forsoeg.min_samples_leaf)
    ax.set_xlabel('Mindste antal litra i et blad (min_samples_leaf)'); ax.set_ylabel('RMSE (m³/ha)')
    ax.set_title('Valg af model')
    ax.set_ylim(0, forsoeg[['train_rmse', 'val_rmse']].to_numpy().max() * 1.4)
    ax.legend(frameon=False, loc='upper left')
    _stil(ax)
    _gem(fig, ud, '01_valg_af_model.png')


def fig_vigtighed(vigtighed, ud):
    v = vigtighed.sort_values()
    fig, ax = plt.subplots(figsize=(6.4, 3.4), constrained_layout=True)
    ax.barh(v.index, v.values, color=MUT, height=0.6)
    ax.axvline(0, color='black', lw=1.2)
    ax.set_xlabel('Stigning i val-RMSE, når gruppen blandes (m³/ha)')
    ax.set_title('Hvad modellen bruger')
    _stil(ax)
    _gem(fig, ud, '05_vigtighed.png')


def lav_figurer(test, forsoeg, valgt, vigtighed, ud, raw_dir):
    """test: fil, bevoksning_id, kommune, sand, forudsagt. Gemmer alle figurer og tabeller for én model i ud."""
    titel = f'test-litra (n={len(test)})'
    forsoeg.to_csv(os.path.join(ud, '01_valg_af_model.csv'), index=False, float_format='%.3f')
    vigtighed.to_csv(os.path.join(ud, '05_vigtighed.csv'), float_format='%.3f')
    fig_valg_af_model(forsoeg, valgt, ud)
    fig_forudsagt_mod_sand(test, ud, titel)
    fig_residualer(test, ud, titel)
    fig_punktskyer(test, raw_dir, ud)
    fig_vigtighed(vigtighed, ud)
    gem_noegletal(test, [], ud, ud, 'Test')


def _andre_koersler(mapper):
    """Alle kørsler af de andre modeller, der har en test-csv."""
    for mappe in mapper:
        for run in sorted(glob.glob(os.path.join(mappe, '*', ''))):
            navn = os.path.basename(os.path.normpath(run))
            csvs = [c for c in (os.path.join(run, navn + '.csv'), os.path.join(run, navn + '_test.csv')) if os.path.exists(c)]
            if not csvs:
                continue
            # cfg.yaml er gemt som EasyConfig-objekter, så værdierne findes med søgning
            cfg_fil = os.path.join(run, 'cfg.yaml')
            t = open(cfg_fil, encoding='utf-8').read() if os.path.exists(cfg_fil) else ''
            hent = lambda n: (re.search(rf'^\s*{n}:\s*(\S+)', t, re.M) or [None, '-'])[1]
            dato = re.search(r'-(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)', navn)
            df = pd.read_csv(csvs[0]).rename(columns={'sand_vedmasse_m3ha': 'sand', 'forudsagt_vedmasse_m3ha': 'forudsagt'})
            yield dict(model='Klassifikation' if 'class' in os.path.basename(mappe) else 'Segmentering',
                       startet=f'{int(dato[3])}/{int(dato[2])} kl. {dato[4]}.{dato[5]}' if dato else navn,
                       voxel=hent('voxel_size').replace('null', 'ingen'), lr=hent('lr')), df


def lav_sammenligning(resultater, mapper, ud):
    """resultater: {højdefilter: (test-litra, train-gennemsnit)}. En kørsel tages kun med, når dens test-litra er
    præcis de samme som random forest-modellens; ellers kan tallene ikke sammenlignes direkte."""
    andre = list(_andre_koersler(mapper))
    raekker = []
    for afvig, (test, train_middel) in resultater.items():
        litra = set(test.fil)
        r = [dict(model='Gæt på train-gennemsnittet', startet='-', voxel='-', lr='-',
                  **_noegletal(test.sand, np.full(len(test), train_middel))),
             dict(model='Random forest', startet='-', voxel='-', lr='-', **_noegletal(test.sand, test.forudsagt))]
        r += [dict(**info, **_noegletal(df.sand, df.forudsagt)) for info, df in andre if set(df.fil) == litra]
        r = [dict(hoejdefilter_m=afvig, **x) for x in sorted(r, key=lambda x: x['rmse'])]
        raekker += r
        fig_sammenligning(r, afvig, len(test), ud)
    t = pd.DataFrame(raekker)
    t.to_csv(os.path.join(ud, 'sammenligning.csv'), index=False, float_format='%.3f')
    md = ['# Random forest mod de andre modeller', '',
          'Alle tal er på test-litra. Kun kørsler med præcis de samme test-litra som random forest er med.']
    for afvig, g in t.groupby('hoejdefilter_m', sort=False):
        md += ['', f'## Højdefilter {afvig:g} m ({g.n.iloc[0]} test-litra)', '',
               '| Model | Startet | Voxel (m) | Learning rate | RMSE (m³/ha) | MAE (m³/ha) | Bias (m³/ha) | R² |',
               '|---|---|---:|---:|---:|---:|---:|---:|']
        for x in g.itertuples():
            f = '**' if x.model == 'Random forest' else ''
            md.append(f'| {f}{x.model}{f} | {x.startet} | {x.voxel} | {x.lr} | {x.rmse:.1f} | {x.mae:.1f} | {x.bias:+.1f} | {x.r2:.2f} |')
    open(os.path.join(ud, 'sammenligning.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n')


def fig_sammenligning(r, afvig, n, ud):
    navne = [x['model'] + (f"\n{x['startet']}, lr {x['lr']}" if x['startet'] != '-' else '') for x in r][::-1]
    rmse = [x['rmse'] for x in r][::-1]
    fig, ax = plt.subplots(figsize=(7, 1.2 + 0.55 * len(r)), constrained_layout=True)
    ax.barh(range(len(r)), rmse, height=0.65,
            color=[VAL_FARVE if x['model'] == 'Random forest' else '#b5b5b5' for x in r][::-1])
    for i, v in enumerate(rmse):
        ax.text(v, i, f' {v:.0f}', va='center', fontsize=9, color=INK)
    ax.set_yticks(range(len(r)), navne)
    ax.set_xlabel('RMSE på test (m³/ha), lavere er bedre')
    ax.set_title(f'Højdefilter {afvig} m, {n} test-litra')
    _stil(ax)
    _gem(fig, ud, f'06_sammenligning_{afvig}m.png')
