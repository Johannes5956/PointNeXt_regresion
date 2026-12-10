# Kopi af openpoints/dataset/s3dis/s3dis.py (PointNeXt), tilpasset vedmasse pr. litra.
# Alle ændringer er markeret med  # ÆNDRET  eller  # NY  (Claude 10/12). Resten er uændret fra S3DIS.
#
# Data (laves af SPLM3_projekt/src/pipeline/s10_til_pointnext.py), som S3DIS' data/S3DIS/s3disfull/raw/:
#     data/lidar/lidarraa/raw/<litra>.npy   én fil pr. litra, float32 [N, 10]:
#                                           x, y, z (z = højde over terræn), r, g, b,
#                                           intensity, return_number, number_of_returns, classification
#     data/lidar/lidarraa/labels.csv        én række pr. litra: fil, bevoksning_id, kommune, vedmasse_m3ha, split,
#                                           n_punkter (rå), hoejde_tabel_m, lidar_max_m, afvig_max_m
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
        max_hoejde_afvig (float): NY. Kun litra med |højeste LiDAR-punkt - tabelhøjde| < denne værdi (m). None = alle.
        max_punkter (int): NY. Kun litra med højst så mange rå punkter (før voxel). None = alle.
        voxel_size, voxel_max, split, transform, loop, presample, variable, shuffle: som S3DIS.
    """
    def __init__(self,
                 data_root: str = 'data/lidar/lidarraa',      # ÆNDRET: var data/S3DIS/s3disfull
                 max_hoejde_afvig=None,                       # NY: erstatter test_area; vælger hvilke litra
                 max_punkter=None,                            # NY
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

        raw_root = os.path.join(data_root, 'raw')
        self.raw_root = raw_root
        # ÆNDRET: S3DIS tager filnavne med 'Area_' og bruger test_area som val/test.
        # Her læses litraene og deres (låste) split fra labels.csv.
        labels = pd.read_csv(os.path.join(data_root, 'labels.csv')).sort_values('fil').reset_index(drop=True)
        if max_hoejde_afvig is not None:                                         # NY
            labels = labels[~(labels['afvig_max_m'].abs() >= max_hoejde_afvig)]
        if max_punkter is not None:                                              # NY
            labels = labels[labels['n_punkter'] <= max_punkter]
        labels = labels[labels['split'] == split]
        self.data_list = labels['fil'].tolist()
        self.targets = labels['vedmasse_m3ha'].to_numpy(np.float32)    # NY: målet pr. litra
        self.litra = labels['bevoksning_id'].tolist()                    # NY: til at finde litraen igen

        processed_root = os.path.join(data_root, 'processed')
        filename = os.path.join(
            processed_root,
            f'forest_{split}_{voxel_size:.3f}_{str(voxel_max)}_afvig{max_hoejde_afvig}_maks{max_punkter}.pkl')   # ÆNDRET: navn
        if presample and not os.path.exists(filename):
            np.random.seed(0)
            self.data = []
            for item in tqdm(self.data_list, desc=f'Loading Forest {split} split'):   # ÆNDRET: tekst
                data_path = os.path.join(raw_root, item + '.npy')
                cdata = np.load(data_path).astype(np.float32)
                cdata[:, :3] -= np.min(cdata[:, :3], 0)
                if voxel_size:
                    coord, feat = cdata[:, 0:3], cdata[:, 3:6]           # ÆNDRET: ingen label-kolonne pr. punkt
                    uniq_idx = voxelize(coord, voxel_size)
                    coord, feat = coord[uniq_idx], feat[uniq_idx]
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
            coord, feat = np.split(self.data[data_idx], [3], axis=1)    # ÆNDRET: ingen label-kolonne
        else:
            data_path = os.path.join(
                self.raw_root, self.data_list[data_idx] + '.npy')
            cdata = np.load(data_path).astype(np.float32)
            cdata[:, :3] -= np.min(cdata[:, :3], 0)
            coord, feat = cdata[:, :3], cdata[:, 3:6]
            dummy = np.zeros((len(coord), 1), dtype=np.float32)        # NY: crop_pc kræver en label pr. punkt
            coord, feat, _ = crop_pc(
                coord, feat, dummy, self.split, self.voxel_size, self.voxel_max,
                downsample=not self.presample, variable=self.variable, shuffle=self.shuffle)
        label = self.targets[data_idx:data_idx + 1]                      # ÆNDRET: vedmasse for litraen, form (1,)
        data = {'pos': coord, 'y': label}                                # ÆNDRET: som ModelNet (classification)
        # pre-process.
        if self.transform is not None:
            data = self.transform(data)

        # ÆNDRET: slutningen er som ModelNet40Ply2048 (classification): x = pos (+ heights)
        if 'heights' in data.keys():
            data['x'] = torch.cat((data['pos'], data['heights']), dim=1)
        else:
            data['x'] = data['pos']
        return data

    def __len__(self):
        return len(self.data_idx) * self.loop
