import os
import ssl
import time
import argparse
import gc
import numpy as np
import torch
import torch.nn.functional as F
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision.utils import save_image as imwrite
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from model_ZID import ZID_Net
from dataset_ZID import DehazeDataset_ZID
from CR import ContrastLoss
from Model_util import Lap_Pyramid_Conv
from make import getTxt
ssl._create_default_https_context = ssl._create_unverified_context


def pad_to_factor_reflect(x, factor=8):
    """与 test_ZID.py 一致：验证阶段 pad/crop 口径。"""
    h, w = x.shape[2], x.shape[3]
    h_pad = ((h + factor - 1) // factor) * factor
    w_pad = ((w + factor - 1) // factor) * factor
    padh = h_pad - h
    padw = w_pad - w
    if padh == 0 and padw == 0:
        return x, h, w
    x = F.pad(x, (0, padw, 0, padh), mode='reflect')
    return x, h, w


LAMBDA_L1 = 1.0           
LAMBDA_CONTRAST = 0.1   
LAMBDA_DIFF = 0.35


parser = argparse.ArgumentParser(description='ZID-Net Dehazing Network')
parser.add_argument('-learning_rate', help='Set the learning rate (Adam, also used as cosine base)', default=1e-4, type=float)
parser.add_argument('--eta_min', type=float, default=1e-6, help='Min lr for CosineAnnealingLR')
parser.add_argument(
    '--warmup_epochs',
    type=int,
    default=0,
    help='Linear LR warmup epochs at start (0=off). Ignored when resuming (start_epoch>0).',
)
parser.add_argument('-train_batch_size', help='Set the training batch size', default=4, type=int)
parser.add_argument('-train_epoch', help='Set the training epoch', default=60000, type=int)
parser.add_argument("--type", default=5, type=int, help="choose a type 0-11")
parser.add_argument('--train_dir', type=str, default='D:/Dehaze/UME-NET/UME-Net-train/datasets_train/Outdoor/train/')
parser.add_argument('--train_name', type=str, default='hazy,clean')
parser.add_argument('--test_dir', type=str, default='D:/Dehaze/UME-NET/UME-Net-train/datasets_test/Outdoor/test/')
parser.add_argument('--test_name', type=str, default='hazy,clean')
parser.add_argument('--model_save_dir', type=str, default='./output_result_ZID')
parser.add_argument('--log_dir', type=str, default=None)
parser.add_argument('--gpus', default='0', type=str)
parser.add_argument('-test_batch_size', help='Set the testing batch size', default=1, type=int)
parser.add_argument('--use_bn', action='store_true', help='if bs>8 please use bn')
parser.add_argument('--restart', action='store_true', help='')
parser.add_argument('--num', type=str, default='9999999', help='')
parser.add_argument('--sep', type=int, default='50', help='')
parser.add_argument('--save_psnr', action='store_true', help='')
parser.add_argument('--seps', action='store_true', help='')
parser.add_argument('--warmup', type=int, default=1000, help='warmup epochs without adv/contrast')
parser.add_argument('--adv_w', type=float, default=0.2, help='adversarial loss weight after warmup')
parser.add_argument('--contrast_w', type=float, default=0.1, help='contrastive loss weight after warmup')
parser.add_argument('--tv_w', type=float, default=1.0, help='TV regularization weight for T ')
parser.add_argument('--stage1_epochs', type=int, default=1000, help='stage 1: epochs without adversarial loss')
parser.add_argument('--stage1_contrast_w', type=float, default=0.1, help='contrastive loss weight in stage 1')
parser.add_argument('--stage2_adv_w', type=float, default=0.03, help='adversarial loss weight in stage 2')
parser.add_argument('--diffusion_steps', type=int, default=1000, help='number of diffusion timesteps')
parser.add_argument(
    '--t_sampling_mode',
    type=str,
    default='segmented',
    choices=['uniform', 'segmented', 'adaptive', 'hybrid'],
    help='uniform / segmented (manual ratios+bounds) / adaptive (|hazy-clean|) / hybrid (mix both).',
)
parser.add_argument(
    '--t_segment_ratios',
    type=str,
    default='0.7,0.2,0.1',
    help='Segment sampling ratios for low,mid,high t (comma-separated, e.g. 0.7,0.2,0.1).',
)
parser.add_argument(
    '--t_segment_bounds',
    type=str,
    default='0.4,0.7',
    help='Two normalized boundaries for low/mid/high segments (e.g. 0.4,0.7). '
         'In adaptive mode, the first value is also the min t-cap anchor (light haze -> smaller t).',
)
parser.add_argument(
    '--t_adaptive_strength',
    type=float,
    default=1.0,
    help='Adaptive / hybrid: in [0,1]. How much residue strength expands per-sample max timestep '
         '(0 = always cap at low segment; 1 = heavy-in-batch can use full [0,T)).',
)
parser.add_argument(
    '--t_hybrid_manual_ratio',
    type=float,
    default=0.5,
    help='hybrid mode only: fraction of each batch using manual segmented sampling; rest uses adaptive. '
         '0 = same as adaptive, 1 = same as segmented.',
)
parser.add_argument(
    '--align_resume_scheduler',
    action='store_true',
    help='If resuming from checkpoint, align CosineAnnealingLR with start_epoch (avoids LR restart). '
         'Default (off): reset cosine schedule from scratch after load, same as original script.',
)
parser.add_argument('--aux_loss_weight', type=float, default=None,
                    help='Weight for auxiliary diffusion loss (default: LAMBDA_DIFF)')
args = parser.parse_args()


def _parse_float_list(raw, expected_len, arg_name):
    values = [v.strip() for v in raw.split(',') if v.strip() != '']
    if len(values) != expected_len:
        raise ValueError(f'{arg_name} expects {expected_len} values, got {len(values)}: {raw}')
    try:
        return [float(v) for v in values]
    except ValueError as exc:
        raise ValueError(f'{arg_name} contains non-float values: {raw}') from exc


def _sample_timestep_segmented(batch_size, diffusion_steps, device, segment_ratios, segment_bounds):
    low_end = max(1, int(diffusion_steps * segment_bounds[0]))
    mid_end = max(low_end + 1, int(diffusion_steps * segment_bounds[1]))
    mid_end = min(mid_end, diffusion_steps - 1)

    segments = [
        (0, low_end),
        (low_end, mid_end),
        (mid_end, diffusion_steps),
    ]
    probs = torch.tensor(segment_ratios, device=device, dtype=torch.float)
    probs = probs / probs.sum()
    seg_ids = torch.multinomial(probs, batch_size, replacement=True)
    t_step = torch.empty(batch_size, device=device, dtype=torch.long)

    for seg_idx, (start, end) in enumerate(segments):
        mask = seg_ids == seg_idx
        count = int(mask.sum().item())
        if count <= 0:
            continue
        if end <= start:
            end = min(start + 1, diffusion_steps)
        t_step[mask] = torch.randint(start, end, (count,), device=device, dtype=torch.long)
    return t_step


def _sample_timestep_adaptive(
    batch_size,
    diffusion_steps,
    device,
    segment_ratios,
    segment_bounds,
    haze_residue,
    adaptive_strength,
):
    if haze_residue is None:
        raise ValueError('adaptive sampling requires haze_residue.')
    low_end = max(1, int(diffusion_steps * segment_bounds[0]))
    s = haze_residue.detach().abs().mean(dim=(1, 2, 3))
    span = (s.max() - s.min()).item()
    if batch_size <= 1 or span < 1e-8:
        return _sample_timestep_segmented(
            batch_size, diffusion_steps, device, segment_ratios, segment_bounds
        )
    s_norm = (s - s.min()) / (span + 1e-8)
    strength = max(0.0, min(1.0, float(adaptive_strength)))
    t_upper = low_end + strength * s_norm * (diffusion_steps - low_end)
    t_upper = t_upper.clamp(float(low_end), float(diffusion_steps))
    u = torch.rand(batch_size, device=device)
    t_step = (u * t_upper).long().clamp(0, diffusion_steps - 1)
    return t_step


def sample_timestep(
    batch_size,
    diffusion_steps,
    device,
    mode,
    segment_ratios,
    segment_bounds,
    haze_residue=None,
    adaptive_strength=1.0,
    hybrid_manual_ratio=0.5,
):
    if mode == 'uniform':
        return torch.randint(0, diffusion_steps, (batch_size,), device=device, dtype=torch.long)

    if mode == 'segmented':
        return _sample_timestep_segmented(
            batch_size, diffusion_steps, device, segment_ratios, segment_bounds
        )

    if mode == 'adaptive':
        return _sample_timestep_adaptive(
            batch_size,
            diffusion_steps,
            device,
            segment_ratios,
            segment_bounds,
            haze_residue,
            adaptive_strength,
        )

    if mode == 'hybrid':
        manual_ratio = max(0.0, min(1.0, float(hybrid_manual_ratio)))
        t_seg = _sample_timestep_segmented(
            batch_size, diffusion_steps, device, segment_ratios, segment_bounds
        )
        t_ada = _sample_timestep_adaptive(
            batch_size,
            diffusion_steps,
            device,
            segment_ratios,
            segment_bounds,
            haze_residue,
            adaptive_strength,
        )
        if manual_ratio <= 0.0:
            return t_ada
        if manual_ratio >= 1.0:
            return t_seg
        pick_manual = torch.rand(batch_size, device=device) < manual_ratio
        return torch.where(pick_manual, t_seg, t_ada)

    raise ValueError(f'Unknown t_sampling_mode: {mode}')


t_segment_ratios = _parse_float_list(args.t_segment_ratios, expected_len=3, arg_name='--t_segment_ratios')
t_segment_bounds = _parse_float_list(args.t_segment_bounds, expected_len=2, arg_name='--t_segment_bounds')
if any(r < 0 for r in t_segment_ratios) or sum(t_segment_ratios) <= 0:
    raise ValueError('--t_segment_ratios must be non-negative and not all zero.')
if not (0.0 < t_segment_bounds[0] < t_segment_bounds[1] < 1.0):
    raise ValueError('--t_segment_bounds must satisfy 0 < b1 < b2 < 1.')

t_adaptive_strength = max(0.0, min(1.0, float(args.t_adaptive_strength)))
t_hybrid_manual_ratio = max(0.0, min(1.0, float(args.t_hybrid_manual_ratio)))

script_dir = os.path.dirname(os.path.abspath(__file__))
learning_rate = args.learning_rate
train_batch_size = args.train_batch_size
train_epoch = args.train_epoch
start_epoch = 0
sep = args.sep
tag = 'else'
if args.type == 0:
    args.train_dir = os.path.join(script_dir, 'datasets_train', 'Remote_Thin')
    args.train_name = 'hazy,clean'
    args.test_dir = os.path.join(script_dir, 'datasets_test', 'Remote_Thin')
    args.test_name = 'hazy,clean'
    tag = 'Remote_Thin'
elif args.type == 1:
    args.train_dir = os.path.join(script_dir, 'datasets_train', 'Remote_Moderate')
    args.train_name = 'hazy,clean'
    args.test_dir = os.path.join(script_dir, 'datasets_test', 'Remote_Moderate')
    args.test_name = 'hazy,clean'
    tag = 'Remote_Moderate'
elif args.type == 2:
    args.train_dir = os.path.join(script_dir, 'datasets_train', 'Remote_Thick')
    args.train_name = 'hazy,clean'
    args.test_dir = os.path.join(script_dir, 'datasets_test', 'Remote_Thick')
    args.test_name = 'hazy,clean'
    tag = 'Remote_Thick'
elif args.type == 3:
    args.train_dir = os.path.join(script_dir, 'datasets_train', 'Real-Thin')
    args.train_name = 'hazy,clean'
    args.test_dir = os.path.join(script_dir, 'datasets_test', 'Real-Thin')
    args.test_name = 'hazy,clean'
    tag = 'Real-Thin'
elif args.type == 4:
    args.train_dir = os.path.join(script_dir, 'datasets_train', 'Real-Dense')
    args.train_name = 'hazy,clean'
    args.test_dir = os.path.join(script_dir, 'datasets_test', 'Real-Dense')
    args.test_name = 'hazy,clean'
    tag = 'Real-Dense'
elif args.type == 5:
    args.train_dir = os.path.join(script_dir, 'datasets_train', 'NYU')
    args.train_name = 'hazy,clean'
    args.test_dir = os.path.join(script_dir, 'datasets_test', 'NYU')
    args.test_name = 'hazy,clean'
    tag = 'NYU'
elif args.type == 6:
    args.train_dir = os.path.join(script_dir, 'datasets_train', 'OTS')
    args.train_name = 'hazy,clean'
    args.test_dir = os.path.join(script_dir, 'datasets_test', 'OTS')
    args.test_name = 'hazy,clean'
    tag = 'OTS'
elif args.type == 7:
    args.train_dir = os.path.join(script_dir, 'datasets_train', 'O-HAZY')
    args.train_name = 'hazy,clean'
    args.test_dir = os.path.join(script_dir, 'datasets_test', 'O-HAZY')
    args.test_name = 'hazy,clean'
    tag = 'O-HAZY'
if __name__ == '__main__':
    print('We are training datasets: ', tag)
    getTxt(args.train_dir, args.train_name, args.test_dir, args.test_name)
    test_image_name = args.test_name.split(',')[0] if ',' in args.test_name else args.test_name
    if args.model_save_dir == './output_result_ZID':
        args.model_save_dir = os.path.join('./output_result_ZID', f'{tag}_{test_image_name}')
    print(f'模型保存路径: {args.model_save_dir}')
    predict_result_dir = os.path.join(args.model_save_dir, 'predict_result')
    test_batch_size = args.test_batch_size
    if not os.path.exists(args.model_save_dir):
        os.makedirs(args.model_save_dir)
    if not os.path.exists(predict_result_dir):
        os.makedirs(predict_result_dir)
    device_ids = [int(i) for i in list(filter(str.isdigit, args.gpus))]
    print('use gpus ->', args.gpus)
    device = torch.device("cuda:{}".format(device_ids[0]) if torch.cuda.is_available() else "cpu")
    if args.t_sampling_mode == 'segmented':
        print(
            f"t sampling: segmented, ratios(low/mid/high)={t_segment_ratios}, "
            f"bounds={t_segment_bounds}"
        )
    elif args.t_sampling_mode == 'adaptive':
        print(
            f"t sampling: adaptive (|residue| batch-relative -> per-sample t cap), "
            f"strength={t_adaptive_strength}, low_anchor={t_segment_bounds[0]}, "
            f"flat-batch fallback=segmented ratios={t_segment_ratios}"
        )
    elif args.t_sampling_mode == 'hybrid':
        print(
            f"t sampling: hybrid, manual_ratio={t_hybrid_manual_ratio} "
            f"(segmented ratios={t_segment_ratios}, bounds={t_segment_bounds}; "
            f"adaptive strength={t_adaptive_strength})"
        )
    else:
        print('t sampling: uniform')
    aux_loss_w = args.aux_loss_weight if args.aux_loss_weight is not None else LAMBDA_DIFF
    print(f'Aux head: zipph, aux_loss_weight: {aux_loss_w}')
    print('Initializing ZID-Net...')
    model = ZID_Net(in_channels=3, out_channels=3, base_channels=32)
    print('ZID-Net parameters:', sum(param.numel() for param in model.parameters()))
    criterionP = torch.nn.L1Loss()
    criterionC = ContrastLoss(device=device, ablation=False)
    optimizer_T = torch.optim.Adam(
        [{'params': model.parameters(), 'lr': args.learning_rate}],
    )
    print(f'Optimizer Adam lr={args.learning_rate:.2e}, eta_min={args.eta_min:.2e} (cosine)')
    model.to(device)
    criterionP.to(device)
    diffusion_steps = args.diffusion_steps
    betas = torch.linspace(1e-4, 2e-2, diffusion_steps, device=device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
    dataset = DehazeDataset_ZID(args.train_dir, args.train_name, is_train=True, tag=tag)
    print('trainDataset len: ', len(dataset))
    train_loader = DataLoader(dataset=dataset, batch_size=train_batch_size, shuffle=True, pin_memory=True, drop_last=True,
                              num_workers=4)
    test_dataset = DehazeDataset_ZID(args.test_dir, args.test_name, is_train=False, tag=tag)
    print('testDataset len: ', len(test_dataset))
    test_loader = DataLoader(dataset=test_dataset, batch_size=test_batch_size, shuffle=False, num_workers=4,
                             pin_memory=True)
    print(f'Training on {tag} dataset with 4 workers')
    laplace = Lap_Pyramid_Conv(num_high=1, device=device, color_high_freq=True).to(device)
    writer = SummaryWriter(os.path.join(args.model_save_dir, 'tensorboard'))
    if args.restart:
        pkl_list = [i for i in os.listdir(args.model_save_dir) if '.pkl' in i]
        if len(pkl_list) > 0:
            num = sorted([int(i.split('.')[0].split('_')[1]) for i in pkl_list])[-1]
            name = [i for i in pkl_list if 'epoch_' + str(num) + '_' in i][0]
            model.load_state_dict(
                torch.load(os.path.join(args.model_save_dir, name),
                           map_location="cuda:{}".format(device_ids[0])))
            print('--- {} epoch weight loaded ---'.format(num))
            start_epoch = int(num) + 1
        else:
            print('--- no weight found for restart ---')
    elif args.num != '9999999':
        pkl_list = [i for i in os.listdir(args.model_save_dir) if '.pkl' in i]
        name = [i for i in pkl_list if 'epoch_' + str(args.num) + '_' in i]
        if len(name) > 0:
            name = name[0]
            model.load_state_dict(
                torch.load(os.path.join(args.model_save_dir, name),
                           map_location="cuda:{}".format(device_ids[0])))
            print('--- {} epoch weight loaded ---'.format(args.num))
            start_epoch = int(args.num) + 1
        else:
            print('--- specified weight {} not found ---'.format(args.num))
    else:
        print('--- no weight loaded ---')

    # LR schedule:
    # - Fresh run: optional LinearLR warmup + CosineAnnealingLR.
    # - Resume (start_epoch>0): cosine only (warmup skipped), align optional.
    if start_epoch > 0:
        if args.align_resume_scheduler:
            sched_last = start_epoch - 1
            for group in optimizer_T.param_groups:
                group.setdefault('initial_lr', group['lr'])
            print(f'--- Align resume scheduler: start_epoch={start_epoch}, last_epoch={sched_last} ---')
        else:
            sched_last = -1
            print('--- LR scheduler reset (cosine from scratch, last_epoch=-1), same as original resume. ---')
        scheduler_T = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer_T, T_max=args.train_epoch, eta_min=args.eta_min, last_epoch=sched_last
        )
    elif args.warmup_epochs > 0:
        wu = min(args.warmup_epochs, max(0, args.train_epoch - 1))
        if wu <= 0:
            scheduler_T = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer_T, T_max=args.train_epoch, eta_min=args.eta_min, last_epoch=-1
            )
            print('--- warmup_epochs capped to 0: using cosine only ---')
        else:
            warmup_lr = torch.optim.lr_scheduler.LinearLR(
                optimizer_T, start_factor=0.01, end_factor=1.0, total_iters=wu
            )
            cosine_tmax = max(1, args.train_epoch - wu)
            cosine_lr = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer_T, T_max=cosine_tmax, eta_min=args.eta_min
            )
            scheduler_T = torch.optim.lr_scheduler.SequentialLR(
                optimizer_T, schedulers=[warmup_lr, cosine_lr], milestones=[wu]
            )
            print(
                f'--- LR: Linear warmup {wu} epochs (0.01x -> 1.0x base), then Cosine T_max={cosine_tmax}, eta_min={args.eta_min} ---'
            )
    else:
        scheduler_T = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer_T, T_max=args.train_epoch, eta_min=args.eta_min, last_epoch=-1
        )
        print('--- LR: Cosine only (no warmup) ---')

    if start_epoch > 0:
        print(f'--- Current lr after scheduler init: {scheduler_T.get_last_lr()[0]:.2e} ---')
        print('--- Note: optimizer state is not loaded; Adam moments are reset. ---')
    else:
        print(f'--- Initial lr: {scheduler_T.get_last_lr()[0]:.2e} ---')

    iteration = 0
    best_epoch_psnr = 0
    best_epoch_ssim = 0
    pl = []
    sl = []
    best_psnr = 0
    best_psnr_ssim = 0
    best_ssim = 0
    best_ssim_psnr = 0
    print()
    start_time = time.time()
    for epoch in range(start_epoch, train_epoch):
        if epoch == 0:
            weight_config = f"统一损失权重 (L1:{LAMBDA_L1}, Contrast:{LAMBDA_CONTRAST}, Diff:{LAMBDA_DIFF})"
            print(f"\n=== 开始训练: 使用 L1 + Contrast + DiffusionNoise 组合损失 ===")
            print(f"=== 数据集类型 {args.type} ({tag}): {weight_config} ===")
        model.train()
        with tqdm(total=len(train_loader)) as t:
            for (hazy, clean, hazy_high_freq, _) in train_loader:
                iteration += 1
                hazy = hazy.to(device)
                clean = clean.to(device)
                hazy_high_freq = hazy_high_freq.to(device)
                I_h = laplace.pyramid_decom_color(hazy_high_freq)
                haze_residue = hazy - clean
                t_step = sample_timestep(
                    batch_size=hazy.size(0),
                    diffusion_steps=diffusion_steps,
                    device=device,
                    mode=args.t_sampling_mode,
                    segment_ratios=t_segment_ratios,
                    segment_bounds=t_segment_bounds,
                    haze_residue=haze_residue,
                    adaptive_strength=t_adaptive_strength,
                    hybrid_manual_ratio=t_hybrid_manual_ratio,
                )
                noise = torch.randn_like(haze_residue)
                sqrt_alpha_t = sqrt_alphas_cumprod[t_step].view(-1, 1, 1, 1)
                sqrt_one_minus_t = sqrt_one_minus_alphas_cumprod[t_step].view(-1, 1, 1, 1)
                noisy_haze = sqrt_alpha_t * haze_residue + sqrt_one_minus_t * noise
                optimizer_T.zero_grad()
                J_E, aux_output = model(hazy, I_h, t_step=t_step, noisy_haze=noisy_haze)
                if iteration % 20 == 0:
                    with torch.no_grad():
                        ch_mean = J_E.detach().mean(dim=[0, 2, 3]).tolist()
                        ch_std = J_E.detach().std(dim=[0, 2, 3]).tolist()
                    print("J_E channel mean/std:", [round(m, 4) for m in ch_mean], [round(s, 4) for s in ch_std])
                loss_L1 = criterionP(J_E, clean)
                noisy_haze_img = torch.clamp(clean + noisy_haze, 0.0, 1.0)
                loss_contrast = criterionC(J_E, clean, hazy, noisy_haze_img)
                loss_aux = criterionP(aux_output, noise) if aux_output is not None else torch.tensor(0.0, device=device)
                total_loss_G = (
                    LAMBDA_L1 * loss_L1 +
                    LAMBDA_CONTRAST * loss_contrast +
                    aux_loss_w * loss_aux
                )
                total_loss_G.backward()
                optimizer_T.step()
                t.set_description(
                    "Epoch[{}] | G_loss: {:.4f} | L1: {:.4f} | Contrast: {:.4f} | Aux: {:.4f}".format(
                        epoch, total_loss_G.item(), loss_L1.item(), loss_contrast.item(), loss_aux.item()))
                t.update(1)
                writer.add_scalars('training', {'G_loss': total_loss_G.item()},
                                   iteration)
                writer.add_scalars('training_losses', {'L1_loss': loss_L1.item(),
                                                        'Contrast_loss': loss_contrast.item(), 'Aux_loss': loss_aux.item()},
                                   iteration)
        scheduler_T.step()
        if args.seps:
            torch.save(model.state_dict(),
                       os.path.join(args.model_save_dir,
                                    'epoch_' + str(epoch) + '_' + '.pkl'))
            continue
        if epoch % sep == 0:
            with torch.no_grad():
                psnr_list = []
                ssim_list = []
                model.eval()
                for (hazy, clean, hazy_high_freq, name) in tqdm(test_loader):
                    hazy = hazy.to(device)
                    clean = clean.to(device)
                    hazy_high_freq = hazy_high_freq.to(device)
                    I_h = laplace.pyramid_decom_color(hazy_high_freq)
                    hazy_padded, h, w = pad_to_factor_reflect(hazy, factor=8)
                    I_h_padded, _, _ = pad_to_factor_reflect(I_h, factor=8)
                    J_E_padded, _ = model(hazy_padded, I_h_padded)
                    J_E = J_E_padded.data[:, :, :h, :w]
                    if J_E.shape != clean.shape:
                        clean = F.interpolate(clean, size=J_E.shape[2:], mode='bilinear', align_corners=False)
                    save_name = os.path.splitext(name[0])[0] + '.png'
                    output_img_path = os.path.join(predict_result_dir, save_name)
                    imwrite(J_E, output_img_path, normalize=True, value_range=(0, 1))
                    pred_np = torch.clamp(J_E, 0, 1).squeeze(0).detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)
                    gt_np = torch.clamp(clean, 0, 1).squeeze(0).detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)
                    psnr_list.append(peak_signal_noise_ratio(gt_np, pred_np, data_range=1.0))
                    ssim_list.append(structural_similarity(gt_np, pred_np, channel_axis=2, data_range=1.0))
                avr_psnr = sum(psnr_list) / len(psnr_list)
                avr_ssim = sum(ssim_list) / len(ssim_list)
                pl.append(avr_psnr)
                sl.append(avr_ssim)
                if avr_psnr >= best_psnr:
                    best_psnr = avr_psnr
                    best_epoch_psnr = epoch
                    best_psnr_ssim = avr_ssim
                if avr_ssim >= best_ssim:
                    best_ssim = avr_ssim
                    best_epoch_ssim = epoch
                    best_ssim_psnr = avr_psnr
                print(epoch, 'dehazed', avr_psnr, avr_ssim)
                print('Best PSNR epoch: {}, PSNR: {:.4f}, SSIM: {:.4f}'.format(best_epoch_psnr, best_psnr, best_psnr_ssim))
                print('Best SSIM epoch: {}, PSNR: {:.4f}, SSIM: {:.4f}'.format(best_epoch_ssim, best_ssim_psnr, best_ssim))
                print()
                writer.add_scalars('testing', {'testing psnr': avr_psnr,
                                               'testing ssim': avr_ssim
                                               }, epoch)
                torch.save(model.state_dict(),
                           os.path.join(args.model_save_dir,
                                        'epoch_' + str(epoch) + '_' + str(round(avr_psnr, 2)) + '_' + str(
                                        round(avr_ssim, 3)) + '.pkl'))
            # Release GPU memory after each full test phase.
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if epoch % 2000 == 0:
            pass
    writer.close()
