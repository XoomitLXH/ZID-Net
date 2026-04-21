import argparse
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as f
from torch.utils.data import DataLoader
from torchvision.utils import save_image as imwrite
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from model_ZID import ZID_Net
from dataset_ZID import DehazeDataset_ZID
from Model_util import Lap_Pyramid_Conv
from make import getTxt

try:
    from thop import profile
    HAS_THOP = True
except ImportError:
    HAS_THOP = False


def pad_to_factor_reflect(x, factor=8):
    h, w = x.shape[2], x.shape[3]
    h_pad = ((h + factor - 1) // factor) * factor
    w_pad = ((w + factor - 1) // factor) * factor
    padh = h_pad - h
    padw = w_pad - w
    if padh == 0 and padw == 0:
        return x, h, w
    x = f.pad(x, (0, padw, 0, padh), mode='reflect')
    return x, h, w


def report_inference_metrics(model, device, laplace, test_loader, num_timing_runs=100, warmup_runs=10):
    """Compute and print: Params (M), GFLOPs, Inference time (ms)."""
    model.eval()
    # Get one batch for input shape
    batch = next(iter(test_loader))
    hazy, _, hazy_high_freq, _ = batch
    hazy = hazy.to(device)
    hazy_high_freq = hazy_high_freq.to(device)
    I_h = laplace.pyramid_decom_color(hazy_high_freq)
    hazy_padded, _, _ = pad_to_factor_reflect(hazy, factor=8)
    I_h_padded, _, _ = pad_to_factor_reflect(I_h, factor=8)

    # 1) Params (M)
    total_params = sum(p.numel() for p in model.parameters())
    params_M = total_params / 1e6

    # 2) GFLOPs (only model forward, no laplace)
    gflops_val = None
    if HAS_THOP:
        with torch.no_grad():
            flops, _ = profile(model, inputs=(hazy_padded, I_h_padded), verbose=False)
        gflops_val = flops / 1e9

    # 3) Inference time (ms), model forward only
    if device.type == "cuda":
        torch.cuda.synchronize()
    for _ in range(warmup_runs):
        with torch.no_grad():
            _ = model(hazy_padded, I_h_padded)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(num_timing_runs):
        with torch.no_grad():
            _ = model(hazy_padded, I_h_padded)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - start
    time_ms = (elapsed_s / num_timing_runs) * 1000.0

    lines = [
        "",
        "========== Inference Metrics ==========",
        f"Parameters:        {params_M:.2f} M",
        f"FLOPs:            {gflops_val:.2f} GFLOPs" if gflops_val is not None else "FLOPs:            N/A (install thop)",
        f"Runtime:          {time_ms:.2f} ms",
        f"(Resolution:      {hazy_padded.shape[2]}x{hazy_padded.shape[3]}, batch=1)",
        "=======================================",
    ]
    for line in lines:
        print(line)
    return {"params_M": params_M, "gflops": gflops_val, "time_ms": time_ms}


def main(args):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    tag = 'default'
    if args.type == 999:
        try:
            tag = os.path.basename(os.path.normpath(args.test_dir))
        except Exception:
            tag = 'gui_test'
    elif args.type == 0:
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
    if os.path.isfile(args.model_save_dir):
        model_dir = os.path.dirname(args.model_save_dir)
        model_file = os.path.basename(args.model_save_dir)
        if not hasattr(args, 'predict_result_root_dir'):
            args.predict_result_root_dir = os.path.join(model_dir, tag)
    else:
        model_dir = args.model_save_dir
        model_file = None
        if not hasattr(args, 'predict_result_root_dir'):
            args.predict_result_root_dir = os.path.join(args.model_save_dir, tag)
    predict_img_dir = os.path.join(args.predict_result_root_dir, 'predict')
    test_batch_size = args.test_batch_size
    if not os.path.isfile(args.model_save_dir) and not os.path.exists(args.model_save_dir):
        os.makedirs(args.model_save_dir)
    if not os.path.exists(args.predict_result_root_dir):
        os.makedirs(args.predict_result_root_dir)
    if not os.path.exists(predict_img_dir):
        os.makedirs(predict_img_dir)
    device_ids = [int(i) for i in list(filter(str.isdigit, args.gpus))]
    print('use gpus ->', args.gpus)
    device = torch.device("cuda:{}".format(device_ids[0]) if torch.cuda.is_available() else "cpu")
    print('Initializing ZID-Net for testing...')
    model = ZID_Net(in_channels=3, out_channels=3, base_channels=32)
    print('ZID-Net parameters:', sum(param.numel() for param in model.parameters()))
    model = model.to(device)
    model.eval()
    laplace = Lap_Pyramid_Conv(num_high=1, device=device, color_high_freq=True).to(device)
    print('We are testing datasets: ', tag)
    getTxt(None, None, args.test_dir, args.test_name)
    test_dataset = DehazeDataset_ZID(args.test_dir, args.test_name, is_train=False, tag=tag)
    test_loader = DataLoader(dataset=test_dataset, batch_size=test_batch_size, shuffle=False, num_workers=0, pin_memory=True)
    def load_best_model(model_save_dir):
        pkl_list = [i for i in os.listdir(model_save_dir) if '.pkl' in i]
        if not pkl_list:
            print(f"No model weights found in {model_save_dir}")
            return None
        best_psnr = -1.0
        best_model_name = None
        for pkl_file in pkl_list:
            try:
                parts = pkl_file.split('_')
                current_psnr = float(parts[2])
                if current_psnr > best_psnr:
                    best_psnr = current_psnr
                    best_model_name = pkl_file
            except Exception as e:
                print(f"Error parsing pkl file name {pkl_file}: {e}")
                continue
        return best_model_name
    if model_file:
        model_path = args.model_save_dir
        if os.path.exists(model_path):
            model.load_state_dict(torch.load(model_path, map_location=device))
            print(f'--- Model {model_file} loaded ---')
        else:
            print(f'--- Model file {model_path} not found ---')
            exit()
    elif args.num == 'best':
        model_name = load_best_model(model_dir)
        if model_name:
            model_path = os.path.join(model_dir, model_name)
            model.load_state_dict(torch.load(model_path, map_location=device))
            print(f'--- Best model {model_name} loaded ---')
        else:
            print('--- No best model found to load ---')
            exit()
    elif args.num != '9999999':
        pkl_list = [i for i in os.listdir(model_dir) if '.pkl' in i]
        name_candidates = [i for i in pkl_list if 'epoch_' + str(args.num) + '_' in i]
        if len(name_candidates) > 0:
            model_path = os.path.join(model_dir, name_candidates[0])
            model.load_state_dict(
                torch.load(model_path,
                           map_location=device))
            print('--- {} epoch weight loaded ---'.format(args.num))
        else:
            print('--- Specified weight {} not found ---'.format(args.num))
            exit()
    else:
        print('--- No weight specified, exiting ---')
        exit()

    # Inference metrics: Params (M), GFLOPs, Runtime (ms)
    metrics = report_inference_metrics(model, device, laplace, test_loader)

    test_txt = open(os.path.join(args.predict_result_root_dir, 'result.txt'), 'w+')
    gflops_str = f"{metrics['gflops']:.2f} GFLOPs" if metrics.get('gflops') is not None else "N/A (install thop)"
    test_txt.writelines([
        "========== Inference Metrics ==========\n",
        f"Parameters: {metrics['params_M']:.2f} M\n",
        f"FLOPs:      {gflops_str}\n",
        f"Runtime:    {metrics['time_ms']:.2f} ms\n",
        "=======================================\n\n",
    ])
    with torch.no_grad():
        psnr_list = []
        ssim_list = []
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
                clean = f.interpolate(clean, size=J_E.shape[2:], mode='bilinear', align_corners=False)
            save_name = os.path.splitext(name[0])[0] + '.png'
            imwrite(J_E, os.path.join(predict_img_dir, save_name), normalize=True, value_range=(0, 1))
            pred_np = torch.clamp(J_E, 0, 1).squeeze(0).detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)
            gt_np = torch.clamp(clean, 0, 1).squeeze(0).detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)
            current_psnr = peak_signal_noise_ratio(gt_np, pred_np, data_range=1.0)
            current_ssim = structural_similarity(gt_np, pred_np, channel_axis=2, data_range=1.0)
            psnr_list.append(current_psnr)
            ssim_list.append(current_ssim)
            print(f'{name[0]} ->\tpsnr: {current_psnr:.4f}\tssim: {current_ssim:.4f}')
            test_txt.writelines(f'{name[0]} ->\tpsnr: {current_psnr:.4f}\tssim: {current_ssim:.4f}\n')
        avr_psnr = sum(psnr_list) / len(psnr_list)
        avr_ssim = sum(ssim_list) / len(ssim_list)
        test_txt.writelines(f'{tag} datasets ==>>\tpsnr: {avr_psnr:.4f}\tssim: {avr_ssim:.4f}\n')
        print(f'\nFinal Average for {tag} datasets: PSNR: {avr_psnr:.4f}, SSIM: {avr_ssim:.4f}')
    test_txt.close()
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ZID-Net Testing')
    parser.add_argument('--data_dir', type=str, default='')
    parser.add_argument('--model_save_dir', type=str, default='./output_result_ZID', help='Model save directory or specific model file path')
    parser.add_argument('--log_dir', type=str, default=None)
    parser.add_argument('--gpus', default='0', type=str)
    parser.add_argument('--test_dataset', type=str, default='')
    parser.add_argument('-test_batch_size', help='Set the testing batch size', default=1, type=int)
    parser.add_argument('--test_dir', type=str, default='D:/Dehaze/UME-NET/UME-Net-train/datasets_test/Outdoor/test/')
    parser.add_argument('--test_name', type=str, default='hazy,clean')
    parser.add_argument('--num', type=str, default='best', help='Specific epoch to load, or \'best\' for latest best')
    parser.add_argument('--use_bn', action='store_true', help='if bs>8 please use bn')
    parser.add_argument("--type", default=5, type=int, help="choose a type 0-11")
    args = parser.parse_args()
    main(args)
