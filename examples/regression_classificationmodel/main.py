# NY af Claude 16/12 (Johannes: klassifikationsmodel, svar A = regression med klassifikationsarkitektur):
# Kopi 1:1 af examples/regression_segmenteringmodel/main.py (16/12), så data, loss, standardisering, metrics, csv,
# fortsaet_fra og figurer er PRÆCIS som i segmenteringsmodellen. Eneste forskel er modellen (se cfgs/regresion_klassifikation/
# pointnext-s.yaml: BaseCls = encoder + global max-pooling + ClsHead med 1 output i stedet for BaseSeg + median over punkter).
# Kun linjerne markeret "KLASSIFIKATION 16/12" er ændret i forhold til segmenteringsmodellens main.py.
# Johannes' kopi af examples/classification/main.py (som lå her før) står udkommenteret nederst i filen.
# Kør fra forkens rod:  python examples/regression_classificationmodel/main.py --cfg cfgs/regresion_klassifikation/pointnext-s.yaml
"""
(Distributed) training script for scene segmentation
This file currently supports training and testing on S3DIS
If more than 1 GPU is provided, will launch multi processing distributed training by default
if you only wana use 1 GPU, set `CUDA_VISIBLE_DEVICES` accordingly
"""
import __init__
import dataset  # NY af Claude 10/12 (punkt 1): registrerer ForestRegression (dataset/forest/forest.py), så NAME i yaml kan findes
import argparse, yaml, os, logging, numpy as np, csv, wandb, glob
import shutil  # NY af Claude 10/12: til kopi af cfg (erstatter 'cp')
import json  # NY af Claude 10/12 (standardisering): gemmer middel/spredning i run-mappen
from tqdm import tqdm
import torch, torch.nn as nn
from torch import distributed as dist, multiprocessing as mp
from torch.utils.tensorboard import SummaryWriter
# from torch_scatter import scatter  # ÆNDRET af Claude 10/12: torch-scatter kan ikke bygges med torch 2.11 på Windows.
# NY af Claude 10/12: ren torch-udgave af torch_scatter.scatter (kun dim=0, som her). Bruges kun i S3DIS' validate_sphere/test,
# som regressionen ikke kalder; står her, så de funktioner stadig virker.
def scatter(src, index, dim=0, reduce='mean'):
    assert dim == 0
    shape = (int(index.max()) + 1,) + tuple(src.shape[1:])
    idx = index.view(-1, *([1] * (src.dim() - 1))).expand_as(src)
    return torch.zeros(shape, dtype=src.dtype, device=src.device).scatter_reduce(0, idx, src, reduce=reduce, include_self=False)
from openpoints.utils import set_random_seed, save_checkpoint, load_checkpoint, resume_checkpoint, setup_logger_dist, \
    cal_model_parm_nums, Wandb, generate_exp_directory, resume_exp_directory, EasyConfig, dist_utils, find_free_port, load_checkpoint_inv
from openpoints.utils import AverageMeter, ConfusionMatrix, get_mious
from openpoints.dataset import build_dataloader_from_cfg, get_features_by_keys, get_class_weights
from openpoints.dataset.data_util import voxelize
from openpoints.dataset.semantic_kitti.semantickitti import load_label_kitti, load_pc_kitti, remap_lut_read, remap_lut_write, get_semantickitti_file_list
from openpoints.transforms import build_transforms_from_cfg
from openpoints.optim import build_optimizer_from_cfg
from openpoints.scheduler import build_scheduler_from_cfg
from openpoints.loss import build_criterion_from_cfg
from openpoints.models import build_model_from_cfg
from openpoints.loss.build import LOSS  # NY af Claude 10/12 (punkt 1)


# NY af Claude 10/12 (punkt 1): MSE-tab til regression. Bygges af build_criterion_from_cfg (criterion_args: NAME: MSELoss).
# weight (sættes i main) og label_smoothing (fra yaml) sendes med af openpoints, men bruges ikke ved MSE.
@LOSS.register_module(force=True)
class MSELoss(nn.MSELoss):
    def __init__(self, weight=None, label_smoothing=None, **kwargs):
        super().__init__()


# NY af Claude 11/12 (SmoothL1): SmoothL1-tab (criterion_args: NAME: SmoothL1Loss). Regnes på standardiseret vedmasse (z).
# Fejl under beta (1 spredning ≈ 120 m³/ha) straffes kvadratisk som MSE, større fejl kun lineært,
# så litra med forkerte tabelværdier trækker mindre i modellen. weight/label_smoothing bruges ikke.
@LOSS.register_module(force=True)
class SmoothL1Loss(nn.SmoothL1Loss):
    def __init__(self, weight=None, label_smoothing=None, beta=1.0, **kwargs):
        super().__init__(beta=beta)


# NY af Claude 10/12 (punkt 2/3): MSE, RMSE, MAE og R² ud fra alle litra i en epoke (erstatter ConfusionMatrix/miou).
# NY af Claude 10/12 (standardisering): modellen lærer z = (vedmasse - middel) / spredning i stedet for m³/ha.
# Middel og spredning regnes KUN fra train-litra og gemmes i run-mappen og i checkpointet,
# så val/test (og senere vis_results) kan regne tilbage: vedmasse = z * spredning + middel.
def vedmasse_standardisering(cfg, train_targets=None):
    if train_targets is not None:
        t = np.asarray(train_targets, dtype=np.float64)
        cfg.target_mean, cfg.target_std = float(t.mean()), float(t.std())
        with open(os.path.join(cfg.run_dir, 'vedmasse_standardisering.json'), 'w', encoding='UTF8') as f:
            json.dump({'middel_m3ha': cfg.target_mean, 'spredning_m3ha': cfg.target_std, 'n_train': int(len(t))}, f, indent=2)
    else:  # val/test-mode: tallene hentes fra det checkpoint, modellen blev trænet med
        ckpt = torch.load(cfg.pretrained_path, map_location='cpu', weights_only=False)
        cfg.target_mean, cfg.target_std = float(ckpt['target_mean']), float(ckpt['target_std'])
    logging.info(f'Vedmasse standardiseres: middel {cfg.target_mean:.2f}, spredning {cfg.target_std:.2f} m3/ha (fra train)')


# NY af Claude 16/12 (Johannes: "kan man gøre så at jeg kan pause den og fortsætte den igen senere?"):
# fortsaet_fra i yaml (default.yaml) = stien til en kørselsmappe i log/regresion/ (KLASSIFIKATION 16/12: her log/regresion_klassifikation/). Så skriver kørslen videre i den mappe
# (samme log, samme checkpoint-navne) og starter fra epoken efter den sidst gemte (ckpt_latest gemmes efter hver epoke).
# Bruges i stedet for openpoints' mode=resume, som kræver kommandolinje-argumenter, starter bedste val forfra
# og laver et nyt, langt lognavn (Windows' grænse på 260 tegn).
def fortsaet_exp_directory(cfg, mappe):
    mappe = os.path.normpath(mappe)
    cfg.run_name = os.path.basename(mappe)
    cfg.run_dir = cfg.exp_dir = cfg.log_dir = mappe
    cfg.ckpt_dir = os.path.join(mappe, 'checkpoint')
    cfg.log_path = os.path.join(mappe, cfg.run_name + '.log')  # samme log; der skrives videre i bunden
    latest = os.path.join(cfg.ckpt_dir, f'{cfg.run_name}_ckpt_latest.pth')
    if not os.path.exists(latest):
        raise FileNotFoundError(f'fortsaet_fra: fandt ikke {latest}')
    start = os.path.join(mappe, 'cfg_start.yaml')  # den oprindelige cfg.yaml gemmes én gang, før den overskrives
    if os.path.exists(os.path.join(mappe, 'cfg.yaml')) and not os.path.exists(start):
        shutil.copy(os.path.join(mappe, 'cfg.yaml'), start)


def fortsaet_checkpoint(cfg, model, optimizer, scheduler):
    """Indlæser ckpt_latest (model, optimizer, LR-skema, epoke) og ckpt_best (bedste val og dens epoke).
    Standardiseringen (middel/spredning) tages fra checkpointet, så modellen bliver på den skala, den er trænet på."""
    latest = os.path.join(cfg.ckpt_dir, f'{cfg.run_name}_ckpt_latest.pth')
    ck = torch.load(latest, map_location='cpu', weights_only=False)
    (model.module if hasattr(model, 'module') else model).load_state_dict(ck['model'])
    optimizer.load_state_dict(ck['optimizer'])
    scheduler.load_state_dict(ck['scheduler'])
    cfg.start_epoch = cfg.epoch = int(ck['epoch']) + 1
    cfg.target_mean, cfg.target_std = float(ck['target_mean']), float(ck['target_std'])
    with open(os.path.join(cfg.run_dir, 'vedmasse_standardisering.json'), 'w', encoding='UTF8') as f:
        json.dump({'middel_m3ha': cfg.target_mean, 'spredning_m3ha': cfg.target_std, 'n_train': None,
                   'note': 'fra checkpointet (fortsat kørsel)'}, f, indent=2)
    best_val, best_epoch = float(ck.get('best_val', float('inf'))), 0
    best = os.path.join(cfg.ckpt_dir, f'{cfg.run_name}_ckpt_best.pth')
    if os.path.exists(best):
        best_epoch = int(torch.load(best, map_location='cpu', weights_only=False)['epoch'])
    logging.info(f'FORTSÆTTER {cfg.run_dir} fra epoke {cfg.start_epoch} (sidst gemt: epoke {ck["epoch"]}); '
                 f'bedste val rmse indtil nu {best_val:.2f} (epoke {best_epoch}); '
                 f'standardisering fra checkpoint: middel {cfg.target_mean:.2f}, spredning {cfg.target_std:.2f}')
    return best_val, best_epoch


def regression_metrics(preds, targets):
    preds, targets = torch.cat(preds).float(), torch.cat(targets).float()
    err = preds - targets
    mse = (err ** 2).mean().item()
    rmse = mse ** 0.5
    mae = err.abs().mean().item()
    var = ((targets - targets.mean()) ** 2).mean().item()
    r2 = 1. - mse / var if var > 0 else float('nan')
    return mse, rmse, mae, r2
import warnings

warnings.simplefilter(action='ignore', category=FutureWarning)


def write_to_csv(oa, macc, miou, ious, best_epoch, cfg, write_header=True, area=5):
    ious_table = [f'{item:.2f}' for item in ious]
    header = ['method', 'Area', 'OA', 'mACC', 'mIoU'] + cfg.classes + ['best_epoch', 'log_path', 'wandb link']
    data = [cfg.cfg_basename, str(area), f'{oa:.2f}', f'{macc:.2f}',
            f'{miou:.2f}'] + ious_table + [str(best_epoch), cfg.run_dir,
                                           wandb.run.get_url() if cfg.wandb.use_wandb else '-']
    with open(cfg.csv_path, 'a', encoding='UTF8', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(header)
        writer.writerow(data)
        f.close()


def generate_data_list(cfg):
    if 's3dis' in cfg.dataset.common.NAME.lower():
        raw_root = os.path.join(cfg.dataset.common.data_root, 'raw')
        data_list = sorted(os.listdir(raw_root))
        data_list = [os.path.join(raw_root, item) for item in data_list if
                     'Area_{}'.format(cfg.dataset.common.test_area) in item]
    elif 'scannet' in cfg.dataset.common.NAME.lower():
        data_list = glob.glob(os.path.join(cfg.dataset.common.data_root, cfg.dataset.test.split, "*.pth"))
    elif 'semantickitti' in cfg.dataset.common.NAME.lower():
        if cfg.dataset.test.split == 'val':
            split_no = 1
        else:
            split_no = 2
        data_list = get_semantickitti_file_list(os.path.join(cfg.dataset.common.data_root, 'sequences'),
                                                str(cfg.dataset.test.test_id + 11))[split_no]
    else:
        raise Exception('dataset not supported yet'.format(args.data_name))
    return data_list


def load_data(data_path, cfg):
    label, feat = None, None
    if 's3dis' in cfg.dataset.common.NAME.lower():
        data = np.load(data_path)  # xyzrgbl, N*7
        coord, feat, label = data[:, :3], data[:, 3:6], data[:, 6]
        feat = np.clip(feat / 255., 0, 1).astype(np.float32)
    elif 'scannet' in cfg.dataset.common.NAME.lower():
        data = torch.load(data_path)  # xyzrgbl, N*7
        coord, feat = data[0], data[1]
        if cfg.dataset.test.split != 'test':
           label = data[2]
        else:
            label = None
        feat = np.clip((feat + 1) / 2., 0, 1).astype(np.float32)
    elif 'semantickitti' in cfg.dataset.common.NAME.lower():
        coord = load_pc_kitti(data_path[0])
        if cfg.dataset.test.split != 'test':
            label = load_label_kitti(data_path[1], remap_lut_read)
    coord -= coord.min(0)

    idx_points = []
    voxel_idx, reverse_idx_part,reverse_idx_sort = None, None, None
    voxel_size = cfg.dataset.common.get('voxel_size', None)

    if voxel_size is not None:
        # idx_sort: original point indicies sorted by voxel NO.
        # voxel_idx: Voxel NO. for the sorted points
        idx_sort, voxel_idx, count = voxelize(coord, voxel_size, mode=1)
        if cfg.get('test_mode', 'multi_voxel') == 'nearest_neighbor':
            idx_select = np.cumsum(np.insert(count, 0, 0)[0:-1]) + np.random.randint(0, count.max(), count.size) % count
            idx_part = idx_sort[idx_select]
            npoints_subcloud = voxel_idx.max()+1
            idx_shuffle = np.random.permutation(npoints_subcloud)
            idx_part = idx_part[idx_shuffle] # idx_part: randomly sampled points of a voxel
            reverse_idx_part = np.argsort(idx_shuffle, axis=0) # revevers idx_part to sorted
            idx_points.append(idx_part)
            reverse_idx_sort = np.argsort(idx_sort, axis=0)
        else:
            for i in range(count.max()):
                idx_select = np.cumsum(np.insert(count, 0, 0)[0:-1]) + i % count
                idx_part = idx_sort[idx_select]
                np.random.shuffle(idx_part)
                idx_points.append(idx_part)
    else:
        idx_points.append(np.arange(label.shape[0]))
    return coord, feat, label, idx_points, voxel_idx, reverse_idx_part, reverse_idx_sort


def main(gpu, cfg):
    if cfg.distributed:
        if cfg.mp:
            cfg.rank = gpu
        dist.init_process_group(backend=cfg.dist_backend,
                                init_method=cfg.dist_url,
                                world_size=cfg.world_size,
                                rank=cfg.rank)
        dist.barrier()

    # logger
    setup_logger_dist(cfg.log_path, cfg.rank, name=cfg.dataset.common.NAME)
    if cfg.rank == 0:
        Wandb.launch(cfg, cfg.wandb.use_wandb)
        writer = SummaryWriter(log_dir=cfg.run_dir) if cfg.is_training else None
    else:
        writer = None
    set_random_seed(cfg.seed + cfg.rank, deterministic=cfg.deterministic)
    torch.backends.cudnn.enabled = True
    logging.info(cfg)

    if cfg.model.get('in_channels', None) is None:
        cfg.model.in_channels = cfg.model.encoder_args.in_channels
    model = build_model_from_cfg(cfg.model).to(cfg.rank)
    model_size = cal_model_parm_nums(model)
    logging.info(model)
    logging.info('Number of params: %.4f M' % (model_size / 1e6))

    if cfg.sync_bn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        logging.info('Using Synchronized BatchNorm ...')
    if cfg.distributed:
        torch.cuda.set_device(gpu)
        model = nn.parallel.DistributedDataParallel(model.cuda(), device_ids=[cfg.rank], output_device=cfg.rank)
        logging.info('Using Distributed Data parallel ...')

    # optimizer & scheduler
    optimizer = build_optimizer_from_cfg(model, lr=cfg.lr, **cfg.optimizer)
    scheduler = build_scheduler_from_cfg(cfg, optimizer)

    # build dataset
    val_loader = build_dataloader_from_cfg(cfg.get('val_batch_size', cfg.batch_size),
                                           cfg.dataset,
                                           cfg.dataloader,
                                           datatransforms_cfg=cfg.datatransforms,
                                           split='val',
                                           distributed=cfg.distributed
                                           )
    logging.info(f"length of validation dataset: {len(val_loader.dataset)}")
    # NY af Claude 10/12 (punkt 5): test-splittet bygges ligesom val_loader (S3DIS læser i stedet rå Area_-filer i test())
    test_loader = build_dataloader_from_cfg(cfg.get('val_batch_size', cfg.batch_size),
                                            cfg.dataset,
                                            cfg.dataloader,
                                            datatransforms_cfg=cfg.datatransforms,
                                            split='test',
                                            distributed=cfg.distributed
                                            )
    logging.info(f"length of test dataset: {len(test_loader.dataset)}")
    num_classes = val_loader.dataset.num_classes if hasattr(val_loader.dataset, 'num_classes') else None
    if num_classes is not None:
        assert cfg.num_classes == num_classes
    logging.info(f"number of classes of the dataset: {num_classes}")
    cfg.classes = val_loader.dataset.classes if hasattr(val_loader.dataset, 'classes') else np.arange(num_classes)
    cfg.cmap = np.array(val_loader.dataset.cmap) if hasattr(val_loader.dataset, 'cmap') else None
    validate_fn = validate if 'sphere' not in cfg.dataset.common.NAME.lower() else validate_sphere

    # optionally resume from a checkpoint
    model_module = model.module if hasattr(model, 'module') else model
    if cfg.pretrained_path is not None:
        if cfg.mode == 'resume':
            resume_checkpoint(cfg, model, optimizer, scheduler, pretrained_path=cfg.pretrained_path)
        else:
            if cfg.mode in ['val', 'test']:  # NY af Claude 10/12 (standardisering)
                vedmasse_standardisering(cfg)  # NY af Claude 10/12 (standardisering): middel/spredning fra checkpointet
            if cfg.mode == 'val':
                best_epoch, best_val = load_checkpoint(model, pretrained_path=cfg.pretrained_path)
                # ÆNDRET af Claude 10/12 (punkt 5) (val_miou, val_macc, val_oa, val_ious, val_accs = validate_fn(..., epoch=epoch) + log af oa/macc/miou)
                val_mse, val_rmse, val_mae, val_r2 = validate_fn(model, val_loader, cfg, num_votes=1)
                logging.info(f'Best ckpt @E{best_epoch},  val_mse {val_mse:.2f}, val_rmse {val_rmse:.2f}, '
                             f'val_mae {val_mae:.2f}, val_r2 {val_r2:.3f}')
                return val_rmse
            elif cfg.mode == 'test':
                best_epoch, best_val = load_checkpoint(model, pretrained_path=cfg.pretrained_path)
                # ÆNDRET af Claude 10/12 (punkt 5) (generate_data_list + test() + write_to_csv; kræver S3DIS Area_-filer)
                test_mse, test_rmse, test_mae, test_r2, test_preds, test_targets = \
                    validate(model, test_loader, cfg, return_preds=True)
                logging.info(f'Best ckpt @E{best_epoch},  test_mse {test_mse:.2f}, test_rmse {test_rmse:.2f}, '
                             f'test_mae {test_mae:.2f}, test_r2 {test_r2:.3f}')
                cfg.csv_path = os.path.join(cfg.run_dir, cfg.run_name + '_test.csv')
                write_predictions_csv(test_loader.dataset, test_preds, test_targets, cfg.csv_path)  # NY (punkt 6)
                return test_rmse

            elif 'encoder' in cfg.mode:
                if 'inv' in cfg.mode:
                    logging.info(f'Finetuning from {cfg.pretrained_path}')
                    load_checkpoint_inv(model.encoder, cfg.pretrained_path)
                else:
                    logging.info(f'Finetuning from {cfg.pretrained_path}')
                    load_checkpoint(model_module.encoder, cfg.pretrained_path, cfg.get('pretrained_module', None))

            else:
                logging.info(f'Finetuning from {cfg.pretrained_path}')
                load_checkpoint(model, cfg.pretrained_path, cfg.get('pretrained_module', None))
    else:
        logging.info('Training from scratch')

    if 'freeze_blocks' in cfg.mode:
        for p in model_module.encoder.blocks.parameters():
            p.requires_grad = False

    train_loader = build_dataloader_from_cfg(cfg.batch_size,
                                             cfg.dataset,
                                             cfg.dataloader,
                                             datatransforms_cfg=cfg.datatransforms,
                                             split='train',
                                             distributed=cfg.distributed,
                                             )
    logging.info(f"length of training dataset: {len(train_loader.dataset)}")
    vedmasse_standardisering(cfg, train_loader.dataset.targets)  # NY af Claude 10/12 (standardisering): kun train-litra

    cfg.criterion_args.weight = None
    if cfg.get('cls_weighed_loss', False):
        if hasattr(train_loader.dataset, 'num_per_class'):
            cfg.criterion_args.weight = get_class_weights(train_loader.dataset.num_per_class, normalize=True)
        else:
            logging.info('`num_per_class` attribute is not founded in dataset')
    criterion = build_criterion_from_cfg(cfg.criterion_args).cuda()

    # ===> start training
    if cfg.use_amp:
        scaler = torch.cuda.amp.GradScaler()
    else:
        scaler = None

    # ÆNDRET af Claude 10/12 (punkt 4) (val_miou, val_macc, val_oa, val_ious, val_accs = 0., 0., 0., [], [])
    val_mse, val_rmse, val_mae, val_r2 = 0., 0., 0., 0.
    # ÆNDRET af Claude 10/12 (punkt 4) (best_val, macc_when_best, oa_when_best, ious_when_best, best_epoch = 0., 0., 0., [], 0)
    # lavere RMSE er bedre, derfor starter best_val uendeligt højt
    best_val, mae_when_best, r2_when_best, best_epoch = float('inf'), 0., 0., 0
    total_iter = 0
    if cfg.get('fortsaet_fra', None) and cfg.mode == 'train':  # NY af Claude 16/12 (pause og fortsæt)
        best_val, best_epoch = fortsaet_checkpoint(cfg, model, optimizer, scheduler)
        mae_when_best, r2_when_best = float('nan'), float('nan')  # står i loggen fra før pausen
        total_iter = (cfg.start_epoch - 1) * len(train_loader)
    for epoch in range(cfg.start_epoch, cfg.epochs + 1):
        if cfg.distributed:
            train_loader.sampler.set_epoch(epoch)
        if hasattr(train_loader.dataset, 'epoch'):  # some dataset sets the dataset length as a fixed steps.
            train_loader.dataset.epoch = epoch - 1
        # ÆNDRET af Claude 10/12 (punkt 4) (train_loss, train_miou, train_macc, train_oa, _, _, total_iter =)
        train_loss, train_rmse, train_mae, train_r2, total_iter = \
            train_one_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, epoch, total_iter, cfg)

        is_best = False
        if epoch % cfg.val_freq == 0:
            # ÆNDRET af Claude 10/12 (punkt 4) (val_miou, ... = validate_fn(...); if val_miou > best_val; macc/oa/ious_when_best)
            val_mse, val_rmse, val_mae, val_r2 = validate_fn(model, val_loader, cfg, epoch=epoch, total_iter=total_iter)
            if val_rmse < best_val:
                is_best = True
                best_val = val_rmse
                mae_when_best = val_mae
                r2_when_best = val_r2
                best_epoch = epoch
                logging.info(
                    f'Find a better ckpt @E{epoch}, val_rmse {val_rmse:.2f} val_mae {mae_when_best:.2f}, val_r2 {r2_when_best:.3f}')

        lr = optimizer.param_groups[0]['lr']
        # ÆNDRET af Claude 10/12 (punkt 4) (miou/macc/oa i log og tensorboard -> MSE/RMSE/MAE/R²)
        logging.info(f'Epoch {epoch} LR {lr:.6f} '
                     f'train_rmse {train_rmse:.2f}, val_rmse {val_rmse:.2f}, val_r2 {val_r2:.3f}, best val rmse {best_val:.2f}')
        if writer is not None:
            writer.add_scalar('best_val', best_val, epoch)
            writer.add_scalar('val_mse', val_mse, epoch)
            writer.add_scalar('val_rmse', val_rmse, epoch)
            writer.add_scalar('val_mae', val_mae, epoch)
            writer.add_scalar('val_r2', val_r2, epoch)
            writer.add_scalar('mae_when_best', mae_when_best, epoch)
            writer.add_scalar('r2_when_best', r2_when_best, epoch)
            writer.add_scalar('train_loss', train_loss, epoch)
            writer.add_scalar('train_rmse', train_rmse, epoch)
            writer.add_scalar('train_mae', train_mae, epoch)
            writer.add_scalar('train_r2', train_r2, epoch)
            writer.add_scalar('lr', lr, epoch)

        if cfg.sched_on_epoch:
            scheduler.step(epoch)
        if cfg.rank == 0:
            save_checkpoint(cfg, model, epoch, optimizer, scheduler,
                            # ÆNDRET af Claude 10/12 (standardisering) ({'best_val': best_val}): + middel/spredning
                            additioanl_dict={'best_val': best_val,
                                             'target_mean': cfg.target_mean, 'target_std': cfg.target_std},
                            is_best=is_best
                            )
            is_best = False
    # do not save file to wandb to save wandb space
    # if writer is not None:
    #     Wandb.add_file(os.path.join(cfg.ckpt_dir, f'{cfg.run_name}_ckpt_best.pth'))
    # Wandb.add_file(os.path.join(cfg.ckpt_dir, f'{cfg.logname}_ckpt_latest.pth'))

    # validate
    # ÆNDRET af Claude 10/12 (punkt 4) (val_oa/val_macc/val_miou/iou per cls)
    logging.info(
        f'Best ckpt @E{best_epoch},  val_rmse {best_val:.2f}, val_mae {mae_when_best:.2f}, val_r2 {r2_when_best:.3f}')

    if cfg.world_size < 2:  # do not support multi gpu testing
        # test
        load_checkpoint(model, pretrained_path=os.path.join(cfg.ckpt_dir, f'{cfg.run_name}_ckpt_best.pth'))
        cfg.csv_path = os.path.join(cfg.run_dir, cfg.run_name + f'.csv')
        # ÆNDRET af Claude 10/12 (punkt 5): S3DIS kører her validate_sphere eller generate_data_list + test() (kræver Area_-filer),
        # logger test_oa/test_macc/test_miou og kalder write_to_csv. Nu: validate på test-splittet (test_loader).
        test_mse, test_rmse, test_mae, test_r2, test_preds, test_targets = \
            validate(model, test_loader, cfg, epoch=epoch, return_preds=True)
        logging.info(
            f'Best ckpt @E{best_epoch},  test_mse {test_mse:.2f}, test_rmse {test_rmse:.2f}, '
            f'test_mae {test_mae:.2f}, test_r2 {test_r2:.3f}')
        if writer is not None:
            writer.add_scalar('test_mse', test_mse, epoch)
            writer.add_scalar('test_rmse', test_rmse, epoch)
            writer.add_scalar('test_mae', test_mae, epoch)
            writer.add_scalar('test_r2', test_r2, epoch)
        write_predictions_csv(test_loader.dataset, test_preds, test_targets, cfg.csv_path)  # NY af Claude 10/12 (punkt 6)
        logging.info(f'save results in {cfg.csv_path}')
        # NY af Claude 11/12 (figurer): rapportfigurer og nøgletal i <run-mappe>/figurer/ (loggen bliver som før).
        # Fejler figurerne, stopper kørslen ikke; de kan laves bagefter med python examples/regression/vis_results.py
        try:
            if writer is not None:
                writer.flush()  # så tensorboard-filen har alle epoker, når figurerne læser den
            from vis_results import lav_figurer
            lav_figurer(cfg.run_dir, cfg.dataset.common.data_root)
        except Exception as e:
            logging.warning(f'Figurerne kunne ikke laves: {e}')
        if cfg.use_voting:
            load_checkpoint(model, pretrained_path=os.path.join(cfg.ckpt_dir, f'{cfg.run_name}_ckpt_best.pth'))
            set_random_seed(cfg.seed)
            val_miou, val_macc, val_oa, val_ious, val_accs = validate_fn(model, val_loader, cfg, num_votes=20,
                                                                         data_transform=data_transform, epoch=epoch)
            if writer is not None:
                writer.add_scalar('val_miou20', val_miou, cfg.epochs + 50)

            ious_table = [f'{item:.2f}' for item in val_ious]
            data = [cfg.cfg_basename, 'True', f'{val_oa:.2f}', f'{val_macc:.2f}', f'{val_miou:.2f}'] + ious_table + [
                str(best_epoch), cfg.run_dir]
            with open(cfg.csv_path, 'w', encoding='UT8') as f:
                writer = csv.writer(f)
                writer.writerow(data)
    else:
        logging.warning('Testing using multiple GPUs is not allowed for now. Running testing after this training is required.')
    if writer is not None:
        writer.close()
    # dist.destroy_process_group() # comment this line due to https://github.com/guochengqian/PointNeXt/issues/95
    wandb.finish(exit_code=True)


def train_one_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, epoch, total_iter, cfg):
    loss_meter = AverageMeter()
    # cm = ConfusionMatrix(num_classes=cfg.num_classes, ignore_index=cfg.ignore_index)  # ÆNDRET af Claude 10/12 (punkt 2): ingen klasser
    preds, targets = [], []  # NY af Claude 10/12 (punkt 2): forudsagt og sand vedmasse pr. litra
    model.train()  # set model to training mode
    pbar = tqdm(enumerate(train_loader), total=train_loader.__len__())
    num_iter = 0
    for idx, data in pbar:
        keys = data.keys() if callable(data.keys) else data.keys
        for key in keys:
            data[key] = data[key].cuda(non_blocking=True)
        num_iter += 1
        target = data['y'].squeeze(-1).float()  # ÆNDRET af Claude 10/12 (punkt 2) (data['y'].squeeze(-1)): vedmasse, ét tal pr. litra [B]
        """ debug
        from openpoints.dataset import vis_points
        vis_points(data['pos'].cpu().numpy()[0], labels=data['y'].cpu().numpy()[0])
        vis_points(data['pos'].cpu().numpy()[0], data['x'][0, :3, :].transpose(1, 0))
        end of debug """
        data['x'] = get_features_by_keys(data, cfg.feature_keys)
        data['epoch'] = epoch
        total_iter += 1 
        data['iter'] = total_iter 
        with torch.cuda.amp.autocast(enabled=cfg.use_amp):
            logits = model(data)
            # logits = logits.mean(dim=-1).squeeze(-1)  # NY af Claude 10/12 (punkt 2): gennemsnit over punkterne [B, 1, N] -> [B]
            # logits = logits.median(dim=-1).values.squeeze(-1)  # (segmenteringsmodellen) median over punkterne [B, 1, N] -> [B]
            logits = logits.squeeze(-1)  # KLASSIFIKATION 16/12 (median over punkter): BaseCls giver allerede ét tal pr. litra [B, 1] -> [B]
            target_z = (target - cfg.target_mean) / cfg.target_std  # NY af Claude 10/12 (standardisering): målet i z
            # ÆNDRET af Claude 10/12 (standardisering) (criterion(logits, target)): loss regnes på z
            loss = criterion(logits, target_z) if 'mask' not in cfg.criterion_args.NAME.lower() \
                else criterion(logits, target_z, data['mask'])

        if cfg.use_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        # optimize
        if num_iter == cfg.step_per_update:
            if cfg.get('grad_norm_clip') is not None and cfg.grad_norm_clip > 0.:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_norm_clip, norm_type=2)
            num_iter = 0

            if cfg.use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            optimizer.zero_grad()
            if not cfg.sched_on_epoch:
                scheduler.step(epoch)
            # mem = torch.cuda.max_memory_allocated() / 1024. / 1024.
            # print(f"Memory after backward is {mem}")
            
        # update confusion matrix
        # cm.update(logits.argmax(dim=1), target)  # ÆNDRET af Claude 10/12 (punkt 2): ingen argmax/klasser
        # ÆNDRET af Claude 10/12 (standardisering) (logits.detach().float()): tilbage til m³/ha før metrics
        preds.append(logits.detach().float() * cfg.target_std + cfg.target_mean)  # NY af Claude 10/12 (punkt 2)
        targets.append(target.detach())          # NY af Claude 10/12 (punkt 2)
        loss_meter.update(loss.item())

        if idx % cfg.print_freq:
            pbar.set_description(f"Train Epoch [{epoch}/{cfg.epochs}] "
                                 f"Loss {loss_meter.val:.3f}")  # ÆNDRET af Claude 10/12 (punkt 2) (Acc {cm.overall_accuray:.2f} fjernet)
    # ÆNDRET af Claude 10/12 (punkt 2) (miou, macc, oa, ious, accs = cm.all_metrics(); return loss_meter.avg, miou, macc, oa, ious, accs, total_iter)
    mse, rmse, mae, r2 = regression_metrics(preds, targets)
    return loss_meter.avg, rmse, mae, r2, total_iter


@torch.no_grad()
def validate(model, val_loader, cfg, num_votes=1, data_transform=None, epoch=-1, total_iter=-1,
             return_preds=False):  # ÆNDRET af Claude 10/12 (punkt 6): return_preds (til csv over test-litra)
    model.eval()  # set model to eval mode
    # cm = ConfusionMatrix(num_classes=cfg.num_classes, ignore_index=cfg.ignore_index)  # ÆNDRET af Claude 10/12 (punkt 3)
    preds, targets = [], []  # NY af Claude 10/12 (punkt 3)
    pbar = tqdm(enumerate(val_loader), total=val_loader.__len__(), desc='Val')
    for idx, data in pbar:
        keys = data.keys() if callable(data.keys) else data.keys
        for key in keys:
            data[key] = data[key].cuda(non_blocking=True)
        target = data['y'].squeeze(-1).float()  # ÆNDRET af Claude 10/12 (punkt 3) (data['y'].squeeze(-1))
        data['x'] = get_features_by_keys(data, cfg.feature_keys)
        data['epoch'] = epoch
        data['iter'] = total_iter 
        logits = model(data)
        # logits = logits.mean(dim=-1).squeeze(-1)  # NY af Claude 10/12 (punkt 3): gennemsnit over punkterne [B, 1, N] -> [B]
        # logits = logits.median(dim=-1).values.squeeze(-1)  # (segmenteringsmodellen) median over punkterne
        logits = logits.squeeze(-1)  # KLASSIFIKATION 16/12 (median over punkter): samme som i train_one_epoch, [B, 1] -> [B]
        # ÆNDRET af Claude 10/12 (punkt 3): S3DIS opdaterer her ConfusionMatrix med logits.argmax (evt. med mask)
        # ÆNDRET af Claude 10/12 (standardisering) (logits.float()): tilbage til m³/ha før metrics og csv
        preds.append(logits.float() * cfg.target_std + cfg.target_mean)
        targets.append(target)

        """visualization in debug mode
        from openpoints.dataset.vis3d import vis_points, vis_multi_points
        coord = data['pos'].cpu().numpy()[0]
        pred = logits.argmax(dim=1)[0].cpu().numpy()
        label = target[0].cpu().numpy()
        if cfg.ignore_index is not None:
            if (label == cfg.ignore_index).sum() > 0:
                pred[label == cfg.ignore_index] = cfg.num_classes
                label[label == cfg.ignore_index] = cfg.num_classes
        vis_multi_points([coord, coord], labels=[label, pred])
        """
        # tp, union, count = cm.tp, cm.union, cm.count
        # if cfg.distributed:
        #     dist.all_reduce(tp), dist.all_reduce(union), dist.all_reduce(count)
        # miou, macc, oa, ious, accs = get_mious(tp, union, count)
        # with np.printoptions(precision=2, suppress=True):
        #     logging.info(f'{idx}-th cloud,  test_oa , test_macc, test_miou: {oa:.2f} {macc:.2f} {miou:.2f}, '
        #                 f'\niou per cls is: {ious}')

    # ÆNDRET af Claude 10/12 (punkt 3) (tp, union, count = cm...; dist.all_reduce; get_mious; return miou, macc, oa, ious, accs)
    # NB: samler ikke på tværs af flere GPU'er (S3DIS' all_reduce) - vi kører på én GPU
    mse, rmse, mae, r2 = regression_metrics(preds, targets)
    if return_preds:
        return mse, rmse, mae, r2, torch.cat(preds).cpu().numpy(), torch.cat(targets).cpu().numpy()
    return mse, rmse, mae, r2


# NY af Claude 10/12 (punkt 6): csv med sand og forudsagt vedmasse pr. test-litra (til scatter-figuren).
# Rækkefølgen passer, fordi val/test-loaderen ikke blander (kun train blandes).
def write_predictions_csv(dataset, preds, targets, csv_path):
    n = len(preds)
    filer = list(getattr(dataset, 'data_list', [''] * n))[:n]
    litra = list(getattr(dataset, 'litra', [''] * n))[:n]
    with open(csv_path, 'w', encoding='UTF8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['fil', 'bevoksning_id', 'sand_vedmasse_m3ha', 'forudsagt_vedmasse_m3ha'])
        for i in range(n):
            w.writerow([filer[i], litra[i], f'{targets[i]:.3f}', f'{preds[i]:.3f}'])


@torch.no_grad()
def validate_sphere(model, val_loader, cfg, num_votes=1, data_transform=None, epoch=-1, total_iter=-1):
    """
    validation for sphere sampled input points with mask.
    in this case, between different batches, there are overlapped points.
    thus, one point can be evaluated multiple times.
    In this validate_mask, we will avg the logits.
    """
    model.eval()  # set model to eval mode
    cm = ConfusionMatrix(num_classes=cfg.num_classes, ignore_index=cfg.ignore_index)
    if cfg.get('visualize', False):
        from openpoints.dataset.vis3d import write_obj
        cfg.vis_dir = os.path.join(cfg.run_dir, 'visualization')
        os.makedirs(cfg.vis_dir, exist_ok=True)
        cfg.cmap = cfg.cmap.astype(np.float32) / 255.

    pbar = tqdm(enumerate(val_loader), total=val_loader.__len__())
    all_logits, idx_points = [], []
    for idx, data in pbar:
        for key in data.keys():
            data[key] = data[key].cuda(non_blocking=True)
        data['x'] = get_features_by_keys(data, cfg.feature_keys)
        data['epoch'] = epoch
        data['iter'] = total_iter 
        logits = model(data)
        all_logits.append(logits)
        idx_points.append(data['input_inds'])
    all_logits = torch.cat(all_logits, dim=0).transpose(1, 2).reshape(-1, cfg.num_classes)
    idx_points = torch.cat(idx_points, dim=0).flatten()

    if cfg.distributed:
        dist.all_reduce(all_logits), dist.all_reduce(idx_points)

    # average overlapped predictions to subsampled points
    all_logits = scatter(all_logits, idx_points, dim=0, reduce='mean')

    # now, project the original points to the subsampled points
    # these two targets would be very similar but not the same
    # val_points_targets = all_targets[val_points_projections]
    # torch.allclose(val_points_labels, val_points_targets)
    all_logits = all_logits.argmax(dim=1)
    val_points_labels = torch.from_numpy(val_loader.dataset.clouds_points_labels[0]).squeeze(-1).to(all_logits.device)
    val_points_projections = torch.from_numpy(val_loader.dataset.projections[0]).to(all_logits.device).long()
    val_points_preds = all_logits[val_points_projections]

    del all_logits, idx_points
    torch.cuda.empty_cache()

    cm.update(val_points_preds, val_points_labels)
    miou, macc, oa, ious, accs = cm.all_metrics()

    if cfg.get('visualize', False):
        dataset_name = cfg.dataset.common.NAME.lower()
        coord = val_loader.dataset.clouds_points[0]
        colors = val_loader.dataset.clouds_points_colors[0].astype(np.float32)
        gt = val_points_labels.cpu().numpy().squeeze()
        pred = val_points_preds.cpu().numpy().squeeze()
        gt = cfg.cmap[gt, :]
        pred = cfg.cmap[pred, :]
        # output pred labels
        # save per room
        rooms = val_loader.dataset.clouds_rooms[0]

        for idx in tqdm(range(len(rooms)-1), desc='save visualization'):
            start_idx, end_idx = rooms[idx], rooms[idx+1]
            write_obj(coord[start_idx:end_idx], colors[start_idx:end_idx],
                        os.path.join(cfg.vis_dir, f'input-{dataset_name}-{idx}.obj'))
            # output ground truth labels
            write_obj(coord[start_idx:end_idx], gt[start_idx:end_idx],
                        os.path.join(cfg.vis_dir, f'gt-{dataset_name}-{idx}.obj'))
            # output pred labels
            write_obj(coord[start_idx:end_idx], pred[start_idx:end_idx],
                        os.path.join(cfg.vis_dir, f'{cfg.cfg_basename}-{dataset_name}-{idx}.obj'))
    return miou, macc, oa, ious, accs


# TODO: multi gpu support. Warp to a dataloader.
@torch.no_grad()
def test(model, data_list, cfg, num_votes=1):
    """using a part of original point cloud as input to save memory.
    Args:
        model (_type_): _description_
        test_loader (_type_): _description_
        cfg (_type_): _description_
        num_votes (int, optional): _description_. Defaults to 1.
    Returns:
        _type_: _description_
    """
    model.eval()  # set model to eval mode
    all_cm = ConfusionMatrix(num_classes=cfg.num_classes, ignore_index=cfg.ignore_index)
    set_random_seed(0)
    cfg.visualize = cfg.get('visualize', False)
    if cfg.visualize:
        from openpoints.dataset.vis3d import write_obj
        cfg.vis_dir = os.path.join(cfg.run_dir, 'visualization')
        os.makedirs(cfg.vis_dir, exist_ok=True)
        cfg.cmap = cfg.cmap.astype(np.float32) / 255.

    # data
    trans_split = 'val' if cfg.datatransforms.get('test', None) is None else 'test'
    pipe_transform = build_transforms_from_cfg(trans_split, cfg.datatransforms)

    dataset_name = cfg.dataset.common.NAME.lower()
    len_data = len(data_list)

    cfg.save_path = cfg.get('save_path', f'results/{cfg.task_name}/{cfg.dataset.test.split}/{cfg.cfg_basename}')
    if 'semantickitti' in cfg.dataset.common.NAME.lower():
        cfg.save_path = os.path.join(cfg.save_path, str(cfg.dataset.test.test_id + 11), 'predictions')
    os.makedirs(cfg.save_path, exist_ok=True)

    gravity_dim = cfg.datatransforms.kwargs.gravity_dim
    nearest_neighbor = cfg.get('test_mode', 'multi_voxel') == 'nearest_neighbor'
    for cloud_idx, data_path in enumerate(data_list):
        logging.info(f'Test [{cloud_idx}]/[{len_data}] cloud')
        cm = ConfusionMatrix(num_classes=cfg.num_classes, ignore_index=cfg.ignore_index)
        all_logits = []
        coord, feat, label, idx_points, voxel_idx, reverse_idx_part, reverse_idx  = load_data(data_path, cfg)
        if label is not None:
            label = torch.from_numpy(label.astype(np.int).squeeze()).cuda(non_blocking=True)

        len_part = len(idx_points)
        nearest_neighbor = len_part == 1
        pbar = tqdm(range(len(idx_points)))
        for idx_subcloud in pbar:
            pbar.set_description(f"Test on {cloud_idx}-th cloud [{idx_subcloud}]/[{len_part}]]")
            if not (nearest_neighbor and idx_subcloud>0):
                idx_part = idx_points[idx_subcloud]
                coord_part = coord[idx_part]
                coord_part -= coord_part.min(0)

                feat_part =  feat[idx_part] if feat is not None else None
                data = {'pos': coord_part}
                if feat_part is not None:
                    data['x'] = feat_part
                if pipe_transform is not None:
                    data = pipe_transform(data)
                if 'heights' in cfg.feature_keys and 'heights' not in data.keys():
                    if 'semantickitti' in cfg.dataset.common.NAME.lower():
                        data['heights'] = torch.from_numpy((coord_part[:, gravity_dim:gravity_dim + 1] - coord_part[:, gravity_dim:gravity_dim + 1].min()).astype(np.float32)).unsqueeze(0)
                    else:
                        data['heights'] = torch.from_numpy(coord_part[:, gravity_dim:gravity_dim + 1].astype(np.float32)).unsqueeze(0)
                if not cfg.dataset.common.get('variable', False):
                    if 'x' in data.keys():
                        data['x'] = data['x'].unsqueeze(0)
                    data['pos'] = data['pos'].unsqueeze(0)
                else:
                    data['o'] = torch.IntTensor([len(coord)])
                    data['batch'] = torch.LongTensor([0] * len(coord))

                for key in data.keys():
                    data[key] = data[key].cuda(non_blocking=True)
                data['x'] = get_features_by_keys(data, cfg.feature_keys)
                logits = model(data)
                """visualization in debug mode. !!! visulization is not correct, should remove ignored idx.
                from openpoints.dataset.vis3d import vis_points, vis_multi_points
                vis_multi_points([coord, coord_part], labels=[label.cpu().numpy(), logits.argmax(dim=1).squeeze().cpu().numpy()])
                """

            all_logits.append(logits)
        all_logits = torch.cat(all_logits, dim=0)
        if not cfg.dataset.common.get('variable', False):
            all_logits = all_logits.transpose(1, 2).reshape(-1, cfg.num_classes)

        if not nearest_neighbor:
            # average merge overlapped multi voxels logits to original point set
            idx_points = torch.from_numpy(np.hstack(idx_points)).cuda(non_blocking=True)
            all_logits = scatter(all_logits, idx_points, dim=0, reduce='mean')
        else:
            # interpolate logits by nearest neighbor
            all_logits = all_logits[reverse_idx_part][voxel_idx][reverse_idx]
        pred = all_logits.argmax(dim=1)
        if label is not None:
            cm.update(pred, label)
        """visualization in debug mode
        from openpoints.dataset.vis3d import vis_points, vis_multi_points
        vis_multi_points([coord, coord], labels=[label.cpu().numpy(), all_logits.argmax(dim=1).squeeze().cpu().numpy()])
        """
        if cfg.visualize:
            gt = label.cpu().numpy().squeeze() if label is not None else None
            pred = pred.cpu().numpy().squeeze()
            gt = cfg.cmap[gt, :] if gt is not None else None
            pred = cfg.cmap[pred, :]
            # output pred labels
            if 's3dis' in dataset_name:
                file_name = f'{dataset_name}-Area{cfg.dataset.common.test_area}-{cloud_idx}'
            else:
                file_name = f'{dataset_name}-{cloud_idx}'

            write_obj(coord, feat,
                      os.path.join(cfg.vis_dir, f'input-{file_name}.obj'))
            # output ground truth labels
            if gt is not None:
                write_obj(coord, gt,
                        os.path.join(cfg.vis_dir, f'gt-{file_name}.obj'))
            # output pred labels
            write_obj(coord, pred,
                      os.path.join(cfg.vis_dir, f'{cfg.cfg_basename}-{file_name}.obj'))

        if cfg.get('save_pred', False):
            if 'semantickitti' in cfg.dataset.common.NAME.lower():
                pred = pred + 1
                pred = pred.cpu().numpy().squeeze()
                pred = pred.astype(np.uint32)
                upper_half = pred >> 16  # get upper half for instances
                lower_half = pred & 0xFFFF  # get lower half for semantics (lower_half.shape) (100k+, )
                lower_half = remap_lut_write[lower_half]  # do the remapping of semantics
                pred = (upper_half << 16) + lower_half  # reconstruct full label
                pred = pred.astype(np.uint32)
                frame_id = data_path[0].split('/')[-1][:-4]
                store_path = os.path.join(cfg.save_path, frame_id + '.label')
                pred.tofile(store_path)
            elif 'scannet' in cfg.dataset.common.NAME.lower():
                pred = pred.cpu().numpy().squeeze()
                label_int_mapping={0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8, 8: 9, 9: 10, 10: 11, 11: 12, 12: 14, 13: 16, 14: 24, 15: 28, 16: 33, 17: 34, 18: 36, 19: 39}
                pred=np.vectorize(label_int_mapping.get)(pred)
                save_file_name=data_path.split('/')[-1].split('_')
                save_file_name=save_file_name[0]+'_'+save_file_name[1]+'.txt'
                save_file_name=os.path.join(cfg.save_path,save_file_name)
                np.savetxt(save_file_name, pred, fmt="%d")

        if label is not None:
            tp, union, count = cm.tp, cm.union, cm.count
            miou, macc, oa, ious, accs = get_mious(tp, union, count)
            with np.printoptions(precision=2, suppress=True):
                logging.info(
                    f'[{cloud_idx}]/[{len_data}] cloud,  test_oa , test_macc, test_miou: {oa:.2f} {macc:.2f} {miou:.2f}, '
                    f'\niou per cls is: {ious}')
            all_cm.value += cm.value

    if 'scannet' in cfg.dataset.common.NAME.lower():
        logging.info(f" Please select and zip all the files (DON'T INCLUDE THE FOLDER) in {cfg.save_path} and submit it to"
                     f" Scannet Benchmark https://kaldir.vc.in.tum.de/scannet_benchmark/. ")

    if label is not None:
        tp, union, count = all_cm.tp, all_cm.union, all_cm.count
        if cfg.distributed:
            dist.all_reduce(tp), dist.all_reduce(union), dist.all_reduce(count)
        miou, macc, oa, ious, accs = get_mious(tp, union, count)
        return miou, macc, oa, ious, accs, all_cm
    else:
        return None, None, None, None, None, None


if __name__ == "__main__":
    parser = argparse.ArgumentParser('Scene segmentation training/testing')
    parser.add_argument('--cfg', type=str, required=True, help='config file')
    parser.add_argument('--profile', action='store_true', default=False, help='set to True to profile speed')
    args, opts = parser.parse_known_args()
    cfg = EasyConfig()
    cfg.load(args.cfg, recursive=True)
    cfg.update(opts)  # overwrite the default arguments in yml

    if cfg.seed is None:
        cfg.seed = np.random.randint(1, 10000)

    # init distributed env first, since logger depends on the dist info.
    cfg.rank, cfg.world_size, cfg.distributed, cfg.mp = dist_utils.get_dist_info(cfg)
    cfg.sync_bn = cfg.world_size > 1

    # init log dir
    cfg.task_name = args.cfg.split('.')[-2].split('/')[-2]  # task/dataset name, \eg s3dis, modelnet40_cls
    cfg.cfg_basename = args.cfg.split('.')[-2].split('/')[-1]  # cfg_basename, \eg pointnext-xl
    tags = [
        cfg.task_name,  # task name (the folder of name under ./cfgs
        cfg.mode,
        cfg.cfg_basename,  # cfg file name
        f'ngpus{cfg.world_size}',
    ]
    opt_list = [] # for checking experiment configs from logging file
    for i, opt in enumerate(opts):
        if 'rank' not in opt and 'dir' not in opt and 'root' not in opt and 'pretrain' not in opt and 'path' not in opt and 'wandb' not in opt and '/' not in opt:
            opt_list.append(opt)
    cfg.root_dir = os.path.join(cfg.root_dir, cfg.task_name)
    cfg.opts = '-'.join(opt_list)

    cfg.is_training = cfg.mode not in ['test', 'testing', 'val', 'eval', 'evaluation']
    if cfg.get('fortsaet_fra', None) and cfg.mode == 'train':  # NY af Claude 16/12 (pause og fortsæt, se fortsaet_exp_directory)
        fortsaet_exp_directory(cfg, cfg.fortsaet_fra)
        cfg.wandb.tags = tags
    elif cfg.mode in ['resume', 'val', 'test']:  # ÆNDRET af Claude 16/12 (if -> elif)
        resume_exp_directory(cfg, pretrained_path=cfg.pretrained_path)
        cfg.wandb.tags = [cfg.mode]
    else:
        generate_exp_directory(cfg, tags, additional_id=os.environ.get('MASTER_PORT', None))
        cfg.wandb.tags = tags
    os.environ["JOB_LOG_DIR"] = cfg.log_dir
    cfg_path = os.path.join(cfg.run_dir, "cfg.yaml")
    with open(cfg_path, 'w') as f:
        yaml.dump(cfg, f, indent=2)
        # os.system('cp %s %s' % (args.cfg, cfg.run_dir))  # ÆNDRET af Claude 10/12: 'cp' findes ikke på Windows
        shutil.copy(args.cfg, cfg.run_dir)  # NY af Claude 10/12: samme kopi af yaml'en ind i kørselsmappen, virker på Windows
    cfg.cfg_path = cfg_path

    # wandb config
    cfg.wandb.name = cfg.run_name

    # multi processing.
    if cfg.mp:
        port = find_free_port()
        cfg.dist_url = f"tcp://localhost:{port}"
        print('using mp spawn for distributed training')
        mp.spawn(main, nprocs=cfg.world_size, args=(cfg,))
    else:
        main(0, cfg)


# ---------------------------------------------------------------------------------------------
# KLASSIFIKATION 16/12: Johannes' kopi af examples/classification/main.py (lå her før), gemt udkommenteret:
# import __init__
# import os, argparse, yaml, numpy as np
# from torch import multiprocessing as mp
# from examples.classification.train import main as train
# from examples.classification.pretrain import main as pretrain
# from openpoints.utils import EasyConfig, dist_utils, find_free_port, generate_exp_directory, resume_exp_directory, Wandb
#
#
# if __name__ == "__main__":
#     parser = argparse.ArgumentParser('S3DIS scene segmentation training')
#     parser.add_argument('--cfg', type=str, required=True, help='config file')
#     parser.add_argument('--profile', action='store_true', default=False, help='set to True to profile speed')
#     args, opts = parser.parse_known_args()
#     cfg = EasyConfig()
#     cfg.load(args.cfg, recursive=True)
#     cfg.update(opts)
#     if cfg.seed is None:
#         cfg.seed = np.random.randint(1, 10000)
#
#     # init distributed env first, since logger depends on the dist info.
#     cfg.rank, cfg.world_size, cfg.distributed, cfg.mp = dist_utils.get_dist_info(cfg)
#     cfg.sync_bn = cfg.world_size > 1
#
#     # init log dir
#     cfg.task_name = args.cfg.split('.')[-2].split('/')[-2]
#     cfg.exp_name = args.cfg.split('.')[-2].split('/')[-1]
#     tags = [
#         cfg.task_name,  # task name (the folder of name under ./cfgs
#         cfg.mode,
#         cfg.exp_name,  # cfg file name
#         f'ngpus{cfg.world_size}',
#         f'seed{cfg.seed}',
#     ]
#     opt_list = [] # for checking experiment configs from logging file
#     for i, opt in enumerate(opts):
#         if 'rank' not in opt and 'dir' not in opt and 'root' not in opt and 'pretrain' not in opt and 'path' not in opt and 'wandb' not in opt and '/' not in opt:
#             opt_list.append(opt)
#     cfg.root_dir = os.path.join(cfg.root_dir, cfg.task_name)
#     cfg.opts = '-'.join(opt_list)
#
#     if cfg.mode in ['resume', 'val', 'test']:
#         resume_exp_directory(cfg, pretrained_path=cfg.pretrained_path)
#         cfg.wandb.tags = [cfg.mode]
#     else:  # resume from the existing ckpt and reuse the folder.
#         generate_exp_directory(cfg, tags, additional_id=os.environ.get('MASTER_PORT', None))
#         cfg.wandb.tags = tags
#     os.environ["JOB_LOG_DIR"] = cfg.log_dir
#     cfg_path = os.path.join(cfg.run_dir, "cfg.yaml")
#     with open(cfg_path, 'w') as f:
#         yaml.dump(cfg, f, indent=2)
#         os.system('cp %s %s' % (args.cfg, cfg.run_dir))
#     cfg.cfg_path = cfg_path
#     cfg.wandb.name = cfg.run_name
#
#     if cfg.mode == 'pretrain':
#         main = pretrain
#     else:
#         main = train
#
#     # multi processing.
#     if cfg.mp:
#         port = find_free_port()
#         cfg.dist_url = f"tcp://localhost:{port}"
#         print('using mp spawn for distributed training')
#         mp.spawn(main, nprocs=cfg.world_size, args=(cfg, args.profile))
#     else:
#         main(0, cfg, profile=args.profile)
