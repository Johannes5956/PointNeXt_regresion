# NY af Claude 16/12 (Johannes: klassifikationsmodellen skal også have en vis_results.py, output i data/figurer/class):
# Kopi 1:1 af examples/regression_segmenteringmodel/vis_results.py (16/12). Kun linjer markeret "KLASSIFIKATION 16/12" er ændret:
#   output i data/figurer/class/<kørsel>/, kørsler i log/regresion_klassifikation/, test med cfgs/regresion_klassifikation/,
#   forklaringsfigur 6 (punkt -> litra) er slået fra, fordi klassifikationsmodellen ikke giver et tal pr. punkt.
# Kør fra forkens rod:  C:\Users\johan\miniconda3\envs\pointnext\python.exe examples/regression_classificationmodel/vis_results.py
#!/usr/bin/env python
# coding: utf-8
# ÆNDRET af Claude 10/12: Johannes' kopi af examples/segmentation/vis_results.py.
# Originalen åbner S3DIS-.obj-filer fra en visualization-mappe og viser dem i 3D (vis_multi_points).
# Til regression laver filen i stedet rapportfigurer og en nøgletalstabel ud fra en kørsel i log/regresion/.
# Loggen bliver som før. Figurerne kommer oveni, i data/figurer/<kørsel>/ (ÆNDRET 11/12, var <run-mappe>/figurer/).
#
# Kør fra forkens rod:   python examples/regression_segmenteringmodel/vis_results.py                 (nyeste kørsel)
#                        python examples/regression_segmenteringmodel/vis_results.py --run log/regresion/<kørsel>
# main.py kalder også lav_figurer(cfg.run_dir) automatisk til sidst.
#
# NY af Claude 11/12 (Johannes: "én py jeg bare kan køre efter hvert run, så jeg får alle mine grafer og figurer"):
#   Kør i conda-miljøet pointnext fra forkens rod (nyeste kørsel i log/regresion, også en afbrudt):
#       C:\Users\johan\miniconda3\envs\pointnext\python.exe examples/regression_segmenteringmodel/vis_results.py
#   ÆNDRET 11/12 (Johannes): output i forkens data/figurer/ (data/ er gitignored), ikke i log-mappen:
#     data/figurer/<kørsel>/            kørslens figurer og tabeller (nedenfor)
#     data/figurer/data/                forklaringsfigur 1-2 (højdefilter, voxel); afhænger kun af data + config
#   Laver i data/figurer/<kørsel>/:
#     01a/01b (tab, RMSE) + epoker.csv/.md         altid; én graf pr. PNG (ÆNDRET 11/12) (også når kørslen er stoppet før tid)
#     02, 03a/b, 04a-c + noegletal.csv/.md         når der er en test-csv (<kørsel>.csv eller <kørsel>_test.csv)
#     forklaring/03-06                              k10-forklaringsfigurerne for netop denne kørsel (kørslens cfg.yaml)
#   --test        mangler test-csv'en (afbrudt kørsel), køres bedste checkpoint først på test med main.py mode=test
#   --dele 3 4 6  kun disse forklaringsfigurer;  --uden_forklaring  springer dem over
#   NY 15/12: indstillinger.md (vigtigste værdier) + indstillinger.yaml (alle) fra kørslens cfg.yaml, altid
#   Forklaringsfigurerne kommer fra SPLM3_projekt/src/kontrol/k10_forklaring.py (ingen dobbeltkode);
#   stien kan ændres med miljøvariablen SPLM3_PROJEKT.
import __init__  # som i originalen
import os, re, glob, json, argparse
import sys, shutil, subprocess  # NY af Claude 11/12 (--test og forklaringsfigurer)
from pathlib import Path  # NY af Claude 11/12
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
FORK = Path(__file__).resolve().parents[2]   # NY af Claude 11/12: forkens rod
FIGURER = FORK / 'data' / 'figurer' / 'class'   # KLASSIFIKATION 16/12 (data/figurer, Johannes): klassifikationsmodellens egen mappe
SPLM3 = Path(os.environ.get('SPLM3_PROJEKT', r'C:/project/SPLM3/kode/main/SPLM3_projekt'))  # NY 11/12: hvor k10 ligger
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
        d = {}
        # ÆNDRET af Claude 16/12 (pause og fortsæt: hver start laver sin egen tensorboard-fil): alle filer læses,
        # ældste først, så senere tal vinder (var: kun den nyeste fil, max(ev, key=os.path.getmtime))
        for fil in sorted(ev, key=os.path.getmtime):
            acc = EventAccumulator(fil).Reload()
            for tag in ['train_loss', 'train_rmse', 'val_rmse', 'val_mae', 'val_r2', 'lr']:  # ÆNDRET 11/12: + val_mae
                if tag in acc.Tags()['scalars']:
                    for e in acc.Scalars(tag):
                        d.setdefault(e.step, {})[tag] = e.value
        if d:
            return pd.DataFrame.from_dict(d, orient='index').sort_index().rename_axis('epoke').reset_index()
    except Exception:
        pass
    rk, mae = [], {}
    for log in glob.glob(os.path.join(run_dir, '*.log')):
        for linje in open(log, encoding='utf-8', errors='ignore'):
            m = re.search(r'Epoch (\d+) LR ([\d.e-]+) train_rmse ([\d.]+), val_rmse ([\d.]+), val_r2 ([-\d.]+)', linje)
            if m:
                rk.append(dict(epoke=int(m[1]), lr=float(m[2]), train_rmse=float(m[3]),
                               val_rmse=float(m[4]), val_r2=float(m[5])))
            m = re.search(r'better ckpt @E(\d+), val_rmse [\d.]+ val_mae ([\d.]+)', linje)  # NY 11/12: val_mae står
            if m:                                                                          # kun når den er bedre
                mae[int(m[1])] = float(m[2])
    ep = pd.DataFrame(rk)
    if len(ep) and mae:
        ep['val_mae'] = ep.epoke.map(mae)  # NY 11/12 (tom for epoker, der ikke var bedst indtil da)
    return ep


def _koersel_info(run_dir):
    """NY af Claude 11/12: tabsfunktion og planlagt antal epoker fra kørslens cfg.yaml (læses med søgning)."""
    info = dict(tab='tab', epoker=None)
    cfg_fil = os.path.join(run_dir, 'cfg.yaml')
    if os.path.exists(cfg_fil):
        t = open(cfg_fil, encoding='utf-8').read()
        m = re.search(r'criterion_args:\s*\n\s*NAME:\s*(\w+)', t)
        info['tab'] = m[1] if m else 'tab'
        m = re.search(r'^\s*epochs:\s*(\d+)', t, re.M)
        info['epoker'] = int(m[1]) if m else None
    return info


def gem_epoker(ep, ud, info):
    """NY af Claude 11/12: tabel pr. epoke (epoker.csv + epoker.md), bedste epoke markeret."""
    ep.to_csv(os.path.join(ud, 'epoker.csv'), index=False, float_format='%.4f')
    b = int(ep.loc[ep.val_rmse.idxmin(), 'epoke'])
    md = ['# Tal pr. epoke', '']
    if info['epoker'] and ep.epoke.max() < info['epoker']:
        md += [f"Kørslen nåede {int(ep.epoke.max())} af {info['epoker']} planlagte epoker.", '']
    kol = [('epoke', 'Epoke', '{:.0f}'), ('lr', 'LR', '{:.6f}'), ('train_loss', f"Train-tab ({info['tab']})", '{:.4f}'),
           ('train_rmse', 'Train RMSE', '{:.1f}'), ('val_rmse', 'Val RMSE', '{:.1f}'), ('val_mae', 'Val MAE', '{:.1f}'),
           ('val_r2', 'Val R²', '{:.3f}')]
    kol = [k for k in kol if k[0] in ep]
    md += ['| ' + ' | '.join(k[1] for k in kol) + ' |', '|' + '---:|' * len(kol)]
    for _, r in ep.iterrows():
        cel = ['–' if pd.isna(r[k]) else f.format(r[k]) for k, _, f in kol]
        if int(r.epoke) == b:
            cel = [f'**{c}**' for c in cel]
        md.append('| ' + ' | '.join(cel) + ' |')
    md += ['', f'Fed = bedste epoke (lavest val-RMSE), det er den, der gemmes som ckpt_best. RMSE og MAE i m³/ha.']
    if 'val_mae' in ep and ep.val_mae.isna().any():
        md += ['Val MAE står kun i loggen for epoker, der var de bedste indtil da (– = ikke logget).']
    open(os.path.join(ud, 'epoker.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n')


def _gem(fig, ud, navn):
    """NY af Claude 11/12: gemmer én figur (300 dpi) og lukker den."""
    fig.savefig(os.path.join(ud, navn), dpi=DPI, facecolor='white')
    plt.close(fig)


def _afbrudt_note(ax, ep, info):
    if info['epoker'] and ep.epoke.max() < info['epoker']:  # afbrudt kørsel: ekstra linje under titlen
        ax.set_title(ax.get_title(loc="left") + f"\nKørslen nåede {int(ep.epoke.max())} af {info['epoker']} epoker",
                     fontsize=10)


def fig_laeringskurve(ep, ud, info=None):
    # ÆNDRET af Claude 11/12 (Johannes: én graf pr. figur): 01_laeringskurve.png (2 paneler) er delt i
    # 01a_traeningstab.png og 01b_rmse.png. Tabsnavnet læses fra kørslens cfg.yaml (før fast "MSE").
    info = info or dict(tab='tab', epoker=None)
    if 'train_loss' in ep:
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
        ax.plot(ep.epoke, ep.train_loss, color=TRAIN_FARVE, lw=2, marker='o', ms=3)
        ax.set_title(f"Træningstab ({info['tab']} på standardiseret vedmasse)")
        ax.set_xlabel('Epoke'); ax.set_ylabel('Tab (enhedsløs)')
        _stil(ax); _hele_epoker(ax); _afbrudt_note(ax, ep, info)
        _gem(fig, ud, '01a_traeningstab.png')
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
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
    _stil(ax); _hele_epoker(ax); _afbrudt_note(ax, ep, info)
    _gem(fig, ud, '01b_rmse.png')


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


KORT = 'log/vt'  # NY 11/12: kort midlertidig kørselsmappe til --test (se koer_test)


def test_kommando(run_dir):
    """NY af Claude 11/12: main.py mode=test på kørslens bedste checkpoint.
    ÆNDRET 11/12: stier med / (main.py finder task_name med args.cfg.split('/')[-2]), og checkpointet ligger i
    den korte mappe KORT (se koer_test)."""
    navn = os.path.basename(os.path.normpath(run_dir))
    ckpt = os.path.join(run_dir, 'checkpoint', f'{navn}_ckpt_best.pth')
    kort_ckpt = f'{KORT}/checkpoint/vt_ckpt_best.pth'
    # ÆNDRET af Claude 16/12 (Johannes omdøbte examples/regression -> examples/regression_segmenteringmodel):
    # main.py findes nu ved siden af denne fil (var fast 'examples/regression/main.py')
    main_py = Path(__file__).resolve().parent.relative_to(FORK).as_posix() + '/main.py'
    return [sys.executable, main_py, '--cfg', 'cfgs/regresion_klassifikation/pointnext-s.yaml',  # KLASSIFIKATION 16/12 (cfgs/regresion/)
            'mode=test', '--pretrained_path', kort_ckpt], ckpt


def koer_test(run_dir):
    """NY af Claude 11/12: kører test-sættet, når kørslen ikke selv nåede det (fx stoppet før tid).
    I mode=test navngiver main.py loggen <kørselsmappe>/<kørselsnavn><dato-id>.log; med de lange kørselsnavne
    bliver stien over Windows' grænse på 260 tegn (FileNotFoundError i setup_logger_dist). Derfor kopieres
    bedste checkpoint til den korte mappe log/vt/checkpoint/, testen køres der, og vt_test.csv + loggen flyttes
    bagefter ind i kørslen som <kørsel>_test.csv og <kørsel>_test.log. main.py er ikke ændret.
    Bruger den NUVÆRENDE cfgs/regresion/pointnext-s.yaml (skal passe til kørslens model)."""
    kmd, ckpt = test_kommando(run_dir)
    if not os.path.exists(ckpt):
        print(f'Intet bedste checkpoint ({ckpt}); kan ikke køre test.')
        return False
    navn = os.path.basename(os.path.normpath(run_dir))
    kort = FORK / KORT
    shutil.rmtree(kort, ignore_errors=True)
    (kort / 'checkpoint').mkdir(parents=True)
    shutil.copy(ckpt, kort / 'checkpoint' / 'vt_ckpt_best.pth')
    print('Kører test:', ' '.join(kmd))
    ok = subprocess.run(kmd, cwd=str(FORK)).returncode == 0
    csv = kort / 'vt_test.csv'
    if ok and csv.exists():
        shutil.copy(csv, os.path.join(run_dir, f'{navn}_test.csv'))
        logs = sorted(kort.glob('*.log'), key=os.path.getmtime)
        if logs:
            shutil.copy(logs[-1], os.path.join(run_dir, f'{navn}_test.log'))
        shutil.rmtree(kort, ignore_errors=True)
    else:
        ok = False
        print(f'\n*** Testen fejlede (se fejlen ovenfor; mappen {kort} er gemt til fejlsøgning); '
              f'der laves ingen test-figurer. ***\n')
    return ok


def lav_forklaring(run_dir, dele=None):
    """NY af Claude 11/12: k10-forklaringsfigurerne (SPLM3_projekt/src/kontrol/k10_forklaring.py) for denne kørsel,
    del 1-2 i data/figurer/data/, del 3-6 i data/figurer/<kørsel>/forklaring/. Bruger kørslens cfg.yaml (loop, voxel, lag, features) og dens checkpoint (del 6)."""
    dele = dele or [1, 2, 3, 4, 5]  # KLASSIFIKATION 16/12 ([1..6]): del 6 viser tal pr. punkt, som BaseCls ikke har
    if not (SPLM3 / 'src' / 'kontrol' / 'k10_forklaring.py').exists():
        print(f'Fandt ikke k10_forklaring.py i {SPLM3} (sæt SPLM3_PROJEKT); springer forklaringsfigurerne over.')
        return
    if str(SPLM3) not in sys.path:
        sys.path.insert(0, str(SPLM3))
    from src.kontrol import k10_forklaring as k10
    run_dir = os.path.abspath(run_dir)
    cfg = k10.laes_koersel_cfg(os.path.join(run_dir, 'cfg.yaml'))
    common = cfg['dataset']['common']
    data_ud = FIGURER / 'data'
    koersel_ud = FIGURER / os.path.basename(run_dir) / 'forklaring'
    k10.FORK = FORK
    k10.KOERSEL_CFG = os.path.join(run_dir, 'cfg.yaml')
    k10.PRED_KOERSEL = os.path.basename(run_dir)
    if common.get('max_hoejde_afvig') is not None:
        k10.MAX_HOEJDE_AFVIG = float(common['max_hoejde_afvig'])
    if common.get('voxel_size'):
        k10.VOXEL_CONFIG = float(common['voxel_size'])
    funk = {1: k10.del1_hoejdefilter, 2: k10.del2_voxel, 3: k10.del3_loop, 4: k10.del4_lag,
            5: k10.del5_features, 6: k10.del6_punkt_til_litra}
    with matplotlib.rc_context():
        matplotlib.rcdefaults()  # k10's egen stil, ikke denne fils
        for n in dele:
            print(f'--- forklaring del {n}')
            k10.UD = data_ud if n in (1, 2) else koersel_ud
            k10.UD.mkdir(parents=True, exist_ok=True)
            try:
                funk[n]()
            except Exception as e:  # noqa: BLE001  en del, der fejler, stopper ikke de andre
                print(f'Del {n} sprunget over: {type(e).__name__}: {e}')


# NY af Claude 15/12 (Johannes: "jeg vil gerne gemme modellens settings ... en ekstra fil hvad de tingene i min yaml står på")
VIGTIGE = [  # (sti i cfg, navn i tabellen)
    ('dataset.common.voxel_size', 'Voxelstørrelse (m)'), ('dataset.common.max_hoejde_afvig', 'Højdefilter, maks. afvigelse (m)'),
    ('dataset.common.hoejde_maal', 'Højdefilter målt på'), ('dataset.common.max_punkter', 'Maks. rå punkter pr. litra'),
    ('dataset.train.loop', 'Loop (gange hver litra pr. epoke)'), ('epochs', 'Epoker (planlagt)'),
    ('batch_size', 'Batch size'), ('lr', 'Learning rate'), ('min_lr', 'Min. learning rate'), ('sched', 'LR-skema'),
    ('optimizer.NAME', 'Optimizer'), ('optimizer.weight_decay', 'Weight decay'), ('criterion_args.NAME', 'Tabsfunktion'),
    ('feature_keys', 'Features'), ('model.encoder_args.in_channels', 'Input-kanaler'),
    ('model.encoder_args.radius', 'Radius, første lag (m)'), ('model.encoder_args.nsample', 'Naboer pr. punkt (nsample)'),
    ('model.encoder_args.width', 'Bredde (width)'), ('model.encoder_args.norm_args.norm', 'Normalisering, encoder'),
    ('model.cls_args.norm_args.norm', 'Normalisering, hoved'), ('datatransforms.train', 'Augmentering, train'),
    ('seed', 'Seed')]


def _laes_cfg(cfg_fil):
    """cfg.yaml er gemt som EasyConfig-objekter (!!python/object/new); de læses her som almindelige dicts."""
    import yaml
    class L(yaml.SafeLoader):
        pass
    def easy(loader, suffix, node):
        d = loader.construct_mapping(node, deep=True)
        return d.get('dictitems', d)
    L.add_multi_constructor('tag:yaml.org,2002:python/object/new:', easy)
    return yaml.load(open(cfg_fil, encoding='utf-8'), Loader=L)


def gem_indstillinger(run_dir, ud):
    """NY af Claude 15/12: indstillinger.md (de vigtigste værdier som tabel) + indstillinger.yaml (alle værdier,
    almindelig yaml) i figurmappen, læst fra kørslens egen cfg.yaml (= det kørslen faktisk brugte)."""
    import yaml
    cfg_fil = os.path.join(run_dir, 'cfg.yaml')
    if not os.path.exists(cfg_fil):
        print(f'Ingen cfg.yaml i {run_dir}; springer indstillinger over.')
        return
    try:
        cfg = _laes_cfg(cfg_fil)
    except Exception as e:
        print(f'Kunne ikke læse {cfg_fil} ({e}); kopierer den i stedet.')
        shutil.copy(cfg_fil, os.path.join(ud, 'indstillinger.yaml'))
        return
    with open(os.path.join(ud, 'indstillinger.yaml'), 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=True, default_flow_style=False)
    def hent(sti):
        v = cfg
        for k in sti.split('.'):
            if not isinstance(v, dict) or k not in v:
                return '–'
            v = v[k]
        return ', '.join(map(str, v)) if isinstance(v, list) else ('–' if v is None else str(v))
    md = ['# Indstillinger', '', f'Kørsel: `{os.path.basename(os.path.normpath(run_dir))}`', '',
          'Læst fra kørslens cfg.yaml (det kørslen faktisk brugte). Alle værdier står i indstillinger.yaml.', '',
          '| Indstilling | Værdi | Nøgle i yaml |', '|---|---|---|']
    md += [f'| {navn} | {hent(sti)} | `{sti}` |' for sti, navn in VIGTIGE]
    open(os.path.join(ud, 'indstillinger.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n')


def lav_figurer(run_dir, data_root=None, forklaring=False, dele=None):
    """Laver data/figurer/<kørsel>/ med PNG-figurer (300 dpi) og noegletal.csv/.md. Returnerer mappen.
    ÆNDRET af Claude 11/12: + epoker.md, afbrudte kørsler, forklaring=True laver også k10-figurerne
    (main.py kalder stadig lav_figurer(run_dir, data_root), dvs. uden forklaring)."""
    ud = str(FIGURER / os.path.basename(os.path.normpath(run_dir)))  # ÆNDRET 11/12 (var: os.path.join(run_dir, 'figurer'))
    os.makedirs(ud, exist_ok=True)
    gem_indstillinger(run_dir, ud)  # NY af Claude 15/12: indstillinger.md + .yaml
    ep = _epoker(run_dir)
    info = _koersel_info(run_dir)
    if len(ep):
        gem_epoker(ep, ud, info)  # ÆNDRET 11/12 (var: ep.to_csv(... 'epoker.csv' ...))
        fig_laeringskurve(ep, ud, info)
    if forklaring:  # NY 11/12
        lav_forklaring(run_dir, dele)
    navn = os.path.basename(os.path.normpath(run_dir))
    csvs = [c for c in (os.path.join(run_dir, navn + '.csv'), os.path.join(run_dir, navn + '_test.csv'))
            if os.path.exists(c)]
    if not csvs:
        kmd, _ = test_kommando(run_dir)  # ÆNDRET 11/12: fortæller hvordan test-figurerne laves
        print(f'Ingen test-csv i {run_dir}; laver kun læringskurven og epoketabellen.\n'
              f'Test-figurerne: kør igen med --test')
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
        print(f'Fandt ikke punktskyerne i {data_root}/raw; springer punktsky-figurerne (04) over.')
    print(f'Figurer og nøgletal gemt i {ud}')
    return ud


if __name__ == '__main__':
    ap = argparse.ArgumentParser('Rapportfigurer for en regressionskørsel')
    ap.add_argument('--run', default=None, help='kørselsmappe; standard er nyeste i log/regresion_klassifikation')  # KLASSIFIKATION 16/12
    ap.add_argument('--data_root', default=None, help='standard: data_root fra kørslens cfg.yaml')
    # NY af Claude 11/12
    ap.add_argument('--test', action='store_true', help='mangler test-csv: kør bedste checkpoint på test først')
    ap.add_argument('--uden_forklaring', action='store_true', help='spring k10-forklaringsfigurerne over')
    ap.add_argument('--dele', type=int, nargs='+', default=None, help='kun disse forklaringsfigurer (1-5)')  # KLASSIFIKATION 16/12 (1-6)
    a = ap.parse_args()
    run = a.run or max(glob.glob(os.path.join('log', 'regresion_klassifikation', '*', '')), key=os.path.getmtime)  # KLASSIFIKATION 16/12 ('regresion')
    print(f'Kørsel: {run}')
    navn = os.path.basename(os.path.normpath(run))
    if a.test and not any(os.path.exists(os.path.join(run, navn + e)) for e in ('.csv', '_test.csv')):
        koer_test(run)
    lav_figurer(run, a.data_root, forklaring=not a.uden_forklaring, dele=a.dele)
