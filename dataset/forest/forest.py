# Kopi af openpoints/dataset/s3dis/s3dis.py (PointNeXt), tilpasset vedmasse pr. litra. Flyttet 10/12 fra examples/regression/forest_dataset.py.
# Alle ændringer er markeret med  # ÆNDRET  eller  # NY  (Claude 10/12). Resten er uændret fra S3DIS.
#
# Data (laves af SPLM3_projekt/src/pipeline/s10_til_pointnext.py), som S3DIS' data/S3DIS/s3disfull/raw/:
#     data/lidar/lidarraa/raw/<litra>.npy   én fil pr. litra, float32 [N, 10]:
#                                           x, y, z (z = højde over terræn), r, g, b,
#                                           intensity, return_number, number_of_returns, classification
#     data/lidar/lidarraa/labels.csv        én række pr. litra: fil, bevoksning_id, kommune, vedmasse_m3ha, split,
#                                           n_punkter (rå), hoejde_tabel_m, lidar_max_m, afvig_max_m,
#                                           lidar_kronetop_m, afvig_kronetop_m (NY 15/12, fra s10)
#                                           (split er låst i SPLM3_projekt/01configs/split_pointnext.csv)
import os
import pickle
import logging
import numpy as np
from tqdm import tqdm
import torch
from torch.utils.data import Dataset
from openpoints.dataset.data_util import crop_pc, voxelize   # ÆNDRET: absolut import (filen ligger ikke i openpoints)
from openpoints.dataset.build import DATASETS                # ÆNDRET: absolut import
import pandas as pd                                           # NY: læser labels.csv


@DATASETS.register_module()
class ForestRegression(Dataset):                              # ÆNDRET: var S3DIS
    classes = ['vedmasse']                                    # ÆNDRET: ét tal pr. litra i stedet for 13 klasser
    num_classes = 1                                           # ÆNDRET: var 13
    gravity_dim = 2
    """Vedmasse (m³/ha) pr. litra. Indlæses og voxeliseres som S3DIS.
    Args (som S3DIS, undtagen test_area; split står i labels.csv):
        data_root (str, optional): Defaults to 'data/lidar/lidarraa'.
        max_hoejde_afvig (float): NY. Kun litra med |LiDAR-højde - tabelhøjde| < denne værdi (m). None = alle.
        hoejde_maal (str): NY af Claude 15/12. Hvilken LiDAR-højde max_hoejde_afvig bruger: 'max' (højeste punkt, som før)
            eller 'kronetop' (gennemsnit af højeste punkt i hver 1 x 1 m celle over 2 m; kolonnen afvig_kronetop_m fra s10).
        max_punkter (int): NY. Kun litra med højst så mange rå punkter (før voxel). None = alle.
        udtynd_andel (float): NY af Claude 17/12 (klassifikationsmodellen, Johannes: "behold 75 %"). Andel af punkterne, der
            beholdes, trukket tilfældigt fra HELE litraen efter evt. voxel. Train: nye punkter hver gang litraen ses.
            Val/test: de samme punkter hver gang (fast seed). None = ingen udtynding (som før; segmenteringsmodellen er uændret).
        voxel_size, voxel_max, split, transform, loop, presample, variable, shuffle: som S3DIS.
    """
    def __init__(self,
                 data_root: str = 'data/lidar/lidarraa',      # ÆNDRET: var data/S3DIS/s3disfull
                 max_hoejde_afvig=None,                       # NY: erstatter test_area; vælger hvilke litra
                 hoejde_maal='max',                           # NY af Claude 15/12: 'max' eller 'kronetop'
                 max_punkter=None,                            # NY
                 udtynd_andel=None,                           # NY af Claude 17/12: andel tilfældige punkter, der beholdes (None = alle)
                 voxel_size: float = 0.04,
                 voxel_max=None,
                 split: str = 'train',
                 transform=None,
                 loop: int = 1,
                 presample: bool = False,
                 variable: bool = False,
                 shuffle: bool = True,
                 **kwargs,                                    # NY: S3DIS-nøgler fra default.yaml (fx test_area) ignoreres
                 ):

        super().__init__()
        self.split, self.voxel_size, self.transform, self.voxel_max, self.loop = \
            split, voxel_size, transform, voxel_max, loop
        self.presample = presample
        self.variable = variable
        self.shuffle = shuffle
        self.udtynd_andel = udtynd_andel   # NY af Claude 17/12

        raw_root = os.path.join(data_root, 'raw')
        self.raw_root = raw_root
        # ÆNDRET: S3DIS tager filnavne med 'Area_' og bruger test_area som val/test.
        # Her læses litraene og deres (låste) split fra labels.csv.
        labels = pd.read_csv(os.path.join(data_root, 'labels.csv')).sort_values('fil').reset_index(drop=True)
        if max_hoejde_afvig is not None:                                         # NY
            # labels = labels[~(labels['afvig_max_m'].abs() >= max_hoejde_afvig)]  # ÆNDRET af Claude 15/12: kolonnen vælges med hoejde_maal
            labels = labels[~(labels[f'afvig_{hoejde_maal}_m'].abs() >= max_hoejde_afvig)]
        if max_punkter is not None:                                              # NY
            labels = labels[labels['n_punkter'] <= max_punkter]
        labels_train = labels[labels['split'] == 'train']                       # NY af Claude 10/12: til intensitets-normalisering
        labels = labels[labels['split'] == split]
        self.data_list = labels['fil'].tolist()
        self.targets = labels['vedmasse_m3ha'].to_numpy(np.float32)    # NY: målet pr. litra
        self.litra = labels['bevoksning_id'].tolist()                    # NY: til at finde litraen igen
        self.kommune = labels['kommune'].tolist()                        # NY af Claude 10/12: intensitet normaliseres pr. kommune

        # ÆNDRET af Claude 10/12: S3DIS bruger én mappe 'processed'. Her får mappen navn efter de indstillinger,
        # der ændrer indholdet, fx processed_afvig2.5_pkt400000_vox1.0_rgb-int-rn-nr. Findes den ikke, laves den; findes den, genbruges den.
        # Så kan man skifte frem og tilbage i yaml-filen uden at slette noget.
        # ÆNDRET af Claude 10/12 kl. 18: endelsen _rgb-int-rn-nr er ny (featurene er ændret), så gamle cache-filer med kun rgb ikke genbruges.
        processed_root = os.path.join(
            data_root, f'processed_afvig{max_hoejde_afvig}'
                       f'{"" if hoejde_maal == "max" else "_" + hoejde_maal}'  # NY af Claude 15/12: egen cache for kronetop; 'max' beholder de gamle mapper
                       f'_pkt{max_punkter}_vox{voxel_size}_rgb-int-rn-nr'
                       f'{"" if udtynd_andel is None else f"_andel{udtynd_andel}"}')   # NY af Claude 17/12: egen cache pr. andel; None beholder de gamle mapper
        # NY af Claude 10/12: middel og spredning af intensitet pr. kommune (kun train-litra), gemt i processed-mappen
        self.int_stats = self._intensitet_stats(labels_train, raw_root, processed_root)
        filename = os.path.join(
            processed_root, f'forest_{split}_{str(voxel_max)}.pkl')
        if presample and not os.path.exists(filename):
            np.random.seed(0)
            self.data = []
            for j, item in enumerate(tqdm(self.data_list, desc=f'Loading Forest {split} split')):   # ÆNDRET: tekst; ÆNDRET af Claude 10/12 kl. 18: enumerate (j bruges til kommune)
                data_path = os.path.join(raw_root, item + '.npy')
                cdata = np.load(data_path).astype(np.float32)
                cdata[:, :3] -= np.min(cdata[:, :3], 0)
                # ÆNDRET af Claude 10/12 kl. 18 (feat = cdata[:, 3:6], kun rgb): 6 features, se _features
                coord, feat = cdata[:, 0:3], self._features(cdata, self.kommune[j])
                if voxel_size:
                    uniq_idx = voxelize(coord, voxel_size)
                    coord, feat = coord[uniq_idx], feat[uniq_idx]
                if udtynd_andel is not None:   # NY af Claude 17/12: faste punkter til val (np.random.seed(0) ovenfor)
                    keep = np.random.choice(len(coord), max(1, int(len(coord) * udtynd_andel)), replace=False)
                    coord, feat = coord[keep], feat[keep]
                cdata = np.hstack((coord, feat))
                self.data.append(cdata)
            npoints = np.array([len(data) for data in self.data])
            logging.info('split: %s, median npoints %.1f, avg num points %.1f, std %.1f' % (
                self.split, np.median(npoints), np.average(npoints), np.std(npoints)))
            os.makedirs(processed_root, exist_ok=True)
            with open(filename, 'wb') as f:
                pickle.dump(self.data, f)
                print(f"{filename} saved successfully")
        elif presample:
            with open(filename, 'rb') as f:
                self.data = pickle.load(f)
                print(f"{filename} load successfully")
        self.data_idx = np.arange(len(self.data_list))
        assert len(self.data_idx) > 0
        logging.info(f"\nTotally {len(self.data_idx)} samples in {split} set")

    def __getitem__(self, idx):
        data_idx = self.data_idx[idx % len(self.data_idx)]
        if self.presample:
            coord, feat = np.split(self.data[data_idx], [3], axis=1)    # ÆNDRET: ingen label-kolonne (feat har 6 kolonner)
        else:
            data_path = os.path.join(
                self.raw_root, self.data_list[data_idx] + '.npy')
            cdata = np.load(data_path).astype(np.float32)
            cdata[:, :3] -= np.min(cdata[:, :3], 0)
            # ÆNDRET af Claude 10/12 kl. 18 (feat = cdata[:, 3:6], kun rgb): 6 features, se _features
            coord, feat = cdata[:, :3], self._features(cdata, self.kommune[data_idx])
            dummy = np.zeros((len(coord), 1), dtype=np.float32)        # NY: crop_pc kræver en label pr. punkt
            coord, feat, _ = crop_pc(
                coord, feat, dummy, self.split, self.voxel_size, self.voxel_max,
                downsample=not self.presample, variable=self.variable, shuffle=self.shuffle)
            if self.udtynd_andel is not None:   # NY af Claude 17/12: tilfældig andel af hele litraen
                rng = np.random if self.split == 'train' else np.random.default_rng(int(data_idx))   # train: nye hver gang; test: faste
                keep = rng.choice(len(coord), max(1, int(len(coord) * self.udtynd_andel)), replace=False)
                coord, feat = coord[keep], feat[keep]
        label = self.targets[data_idx:data_idx + 1]                      # ÆNDRET: vedmasse for litraen, form (1,)
        # ÆNDRET af Claude 10/12 kl. 18: slutningen er igen som S3DIS (før: ModelNet-slutning med x = pos (+ heights)).
        # x = rgb, intensitet, returnummer, antal returer (6). heights lægges til som i S3DIS -> 7 kanaler med feature_keys x,heights.
        data = {'pos': coord, 'x': feat, 'y': label}
        # pre-process.
        if self.transform is not None:
            data = self.transform(data)

        if 'heights' not in data.keys():
            data['heights'] = torch.from_numpy(coord[:, self.gravity_dim:self.gravity_dim+1].astype(np.float32))
        return data

    # NY af Claude 10/12 kl. 18: features pr. punkt ud fra en .npy-fil (kolonner x, y, z, r, g, b, intensity,
    # return_number, number_of_returns, classification). rgb skal stå først, fordi Chromatic-trinene kun ændrer x[:, :3].
    # classification bruges ikke.
    def _features(self, cdata, kommune):
        # ÆNDRET af Claude 10/12 kl. 23 (self.int_stats[kommune]): mangler kommunen i train, bruges tallene for alle train-litra samlet
        if kommune not in self.int_stats:
            logging.warning(f'Ingen train-litra fra {kommune}: intensitet normaliseres med tallene for alle train-litra')
        middel, spredning = self.int_stats.get(kommune, self.int_stats['_alle'])
        intensitet = (cdata[:, 6:7] - middel) / spredning   # normaliseret pr. kommune (Aarhus og Holstebro er forskellige flyvninger)
        return np.hstack((cdata[:, 3:6], intensitet, cdata[:, 7:9])).astype(np.float32)

    # NY af Claude 10/12 kl. 18: middel og spredning af intensitet pr. kommune, beregnet på train-litra.
    # Gemmes i processed-mappen; findes filen, genbruges den.
    @staticmethod
    def _intensitet_stats(labels_train, raw_root, processed_root):
        sti = os.path.join(processed_root, 'intensitet_pr_kommune.csv')
        if os.path.exists(sti):
            tabel = pd.read_csv(sti)
        else:
            raekker = []
            for kommune, gruppe in labels_train.groupby('kommune'):
                s, s2, n = 0., 0., 0
                for fil in tqdm(gruppe['fil'], desc=f'Intensitet {kommune}'):
                    i = np.load(os.path.join(raw_root, fil + '.npy'), mmap_mode='r')[:, 6].astype(np.float64)
                    s, s2, n = s + i.sum(), s2 + (i ** 2).sum(), n + len(i)
                middel = s / n
                spredning = max(np.sqrt(max(s2 / n - middel ** 2, 0.)), 1e-6)
                raekker.append({'kommune': kommune, 'middel': middel, 'spredning': spredning, 'n_punkter': n})
            tabel = pd.DataFrame(raekker)
            os.makedirs(processed_root, exist_ok=True)
            tabel.to_csv(sti, index=False)
        logging.info(f'Intensitet pr. kommune (train):\n{tabel}')
        stats = {r.kommune: (r.middel, r.spredning) for r in tabel.itertuples()}
        # NY af Claude 10/12 kl. 23: samlet middel og spredning for alle train-litra (bruges, hvis en kommune mangler i train)
        n = tabel['n_punkter'].sum()
        middel = (tabel['n_punkter'] * tabel['middel']).sum() / n
        varians = (tabel['n_punkter'] * (tabel['spredning'] ** 2 + tabel['middel'] ** 2)).sum() / n - middel ** 2
        stats['_alle'] = (middel, max(np.sqrt(max(varians, 0.)), 1e-6))
        return stats

    def __len__(self):
        return len(self.data_idx) * self.loop
