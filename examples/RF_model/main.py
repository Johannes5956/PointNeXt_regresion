# Random forest som simpel sammenligningsmodel til PointNeXt-modellerne. Lavet af Claude 25/12.
#
# Kør fra forkens rod (conda-miljøet pointnext, bruger kun CPU):
#     python examples/RF_model/main.py
# Alle indstillinger står i examples/RF_model/default.yaml.
#
# 1. Litra læses med ForestRegression (dataset/forest/forest.py) som i de andre modeller: samme filtre, samme låste
#    split, samme voxel og samme 7 værdier pr. punkt (rgb, intensitet, returnummer, antal returer, højde).
# 2. En random forest kan ikke læse en punktsky, så hver litra laves om til én række tal (se features.py).
# 3. Modellen trænes på train. min_samples_leaf vælges på val, og test bruges kun én gang til sidst.
# 4. Vedmasse (m³/ha) pr. test-litra, nøgletal og figurer gemmes i data/figurer/RF/hoejdefilter_<x>m/.
import __init__  # lægger forkens rod på sys.path, som i de andre modeller
import argparse
import os
import shutil
import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from tqdm import tqdm

from dataset import ForestRegression
from features import GRUPPER, litra_features
from vis_results import _noegletal, lav_figurer, lav_sammenligning

HER = os.path.dirname(os.path.abspath(__file__))
FORK = os.path.abspath(os.path.join(HER, '..', '..'))


def laes_split(split, afvig, cfg):
    """Én række pr. litra: fil, bevoksning_id, kommune, sand vedmasse og alle features."""
    d = cfg['dataset']
    data = ForestRegression(data_root=d['data_root'], max_hoejde_afvig=afvig, hoejde_maal=d['hoejde_maal'],
                            max_punkter=d['max_punkter'], voxel_size=d['voxel_size'], split=split)
    np.random.seed(cfg['seed'])   # voxelize vælger et tilfældigt punkt pr. voxel
    raekker = []
    for i in tqdm(range(len(data)), desc=f'Features {split}, højdefilter {afvig} m'):
        litra = data[i]
        raekker.append({'fil': data.data_list[i], 'bevoksning_id': data.litra[i], 'kommune': data.kommune[i],
                        'split': split, 'sand': float(litra['y'][0]), **litra_features(litra['pos'], litra['x'])})
    return pd.DataFrame(raekker)


def traen(train, val, kolonner, cfg):
    """Træner én random forest pr. værdi af min_samples_leaf og returnerer den med lavest val-RMSE."""
    m = cfg['model']
    bedste, bedste_rmse, forsoeg = None, np.inf, []
    for blad in m['min_samples_leaf']:
        rf = RandomForestRegressor(n_estimators=m['n_estimators'], max_features=m['max_features'],
                                   min_samples_leaf=blad, n_jobs=m['n_jobs'], random_state=cfg['seed'])
        rf.fit(train[kolonner], train.sand)
        t = _noegletal(train.sand, rf.predict(train[kolonner]))
        v = _noegletal(val.sand, rf.predict(val[kolonner]))
        forsoeg.append({'min_samples_leaf': blad, 'train_rmse': t['rmse'], 'val_rmse': v['rmse'],
                        'val_mae': v['mae'], 'val_r2': v['r2']})
        print(f"  min_samples_leaf {blad}: train RMSE {t['rmse']:.1f}, val RMSE {v['rmse']:.1f}, val R2 {v['r2']:.3f}")
        if v['rmse'] < bedste_rmse:
            bedste, bedste_rmse = rf, v['rmse']
    return bedste, pd.DataFrame(forsoeg)


def gruppe_vigtighed(rf, val, kolonner, seed, gentagelser=20):
    """Hvor meget val-RMSE stiger, når alle features i en gruppe blandes mellem litraene. Der blandes gruppevis,
    fordi fx højdepercentilerne ligner hinanden så meget, at de hver for sig ser uvigtige ud."""
    rng = np.random.default_rng(seed)
    start = _noegletal(val.sand, rf.predict(val[kolonner]))['rmse']
    ud = {}
    for gruppe, navne in GRUPPER.items():
        stigning = []
        for _ in range(gentagelser):
            blandet = val[kolonner].copy()
            blandet[navne] = val[navne].to_numpy()[rng.permutation(len(val))]
            stigning.append(_noegletal(val.sand, rf.predict(blandet))['rmse'] - start)
        ud[gruppe] = np.mean(stigning)
    return pd.Series(ud, name='stigning_i_val_rmse').rename_axis('gruppe')


def koer(afvig, cfg, cfg_fil):
    """Hele forløbet for ét højdefilter. Returnerer test-litra med sand og forudsagt vedmasse + train-gennemsnittet."""
    ud = os.path.join(cfg['resultater'], f'hoejdefilter_{afvig}m')
    os.makedirs(ud, exist_ok=True)
    train, val, test = (laes_split(s, afvig, cfg) for s in ('train', 'val', 'test'))
    kolonner = [k for navne in GRUPPER.values() for k in navne]
    print(f'Højdefilter {afvig} m: {len(train)} train, {len(val)} val, {len(test)} test, {len(kolonner)} features')

    rf, forsoeg = traen(train, val, kolonner, cfg)
    test['forudsagt'] = rf.predict(test[kolonner])
    s = _noegletal(test.sand, test.forudsagt)
    print(f"  TEST: RMSE {s['rmse']:.1f}, MAE {s['mae']:.1f}, R2 {s['r2']:.3f} (min_samples_leaf {rf.min_samples_leaf})")

    shutil.copy(cfg_fil, os.path.join(ud, 'indstillinger.yaml'))
    pd.concat([train, val, test.drop(columns='forudsagt')]).to_csv(os.path.join(ud, 'features.csv'), index=False)
    # samme kolonner som de andre modellers test-csv
    test.rename(columns={'sand': 'sand_vedmasse_m3ha', 'forudsagt': 'forudsagt_vedmasse_m3ha'})[
        ['fil', 'bevoksning_id', 'sand_vedmasse_m3ha', 'forudsagt_vedmasse_m3ha']].to_csv(
        os.path.join(ud, 'test_forudsigelser.csv'), index=False, float_format='%.3f')
    joblib.dump(rf, os.path.join(ud, 'model.joblib'))
    vigtighed = gruppe_vigtighed(rf, val, kolonner, cfg['seed'])
    lav_figurer(test, forsoeg, rf.min_samples_leaf, vigtighed, ud, os.path.join(cfg['dataset']['data_root'], 'raw'))
    return test, train.sand.mean()


if __name__ == '__main__':
    ap = argparse.ArgumentParser('Random forest: vedmasse pr. litra')
    ap.add_argument('--cfg', default=os.path.join(HER, 'default.yaml'))
    cfg_fil = os.path.abspath(ap.parse_args().cfg)
    os.chdir(FORK)   # stierne i yaml-filen er fra forkens rod
    with open(cfg_fil, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    resultater = {afvig: koer(afvig, cfg, cfg_fil) for afvig in cfg['dataset']['max_hoejde_afvig']}
    lav_sammenligning(resultater, cfg['sammenlign_med'], cfg['resultater'])
    print(f"Færdig. Resultater i {os.path.abspath(cfg['resultater'])}")
