import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import os
import cv2
import numpy as np
from PIL import Image, ImageTk
import threading
import re
from pathlib import Path
import json
from datetime import datetime
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import torch
import torch.nn.functional as F
from math import log10
import colorsys

class PSNRSSIMTester:
    def __init__(self, root):
        self.root = root
        self.root.title("PSNR、SSIM和色差测试工具")
        self.root.geometry("800x600")
        
        # 变量
        self.input_folder = tk.StringVar()
        self.output_folder = tk.StringVar()
        self.folder_name = tk.StringVar(value="test_results")
        
        # 结果存储
        self.results = []
        self.current_image_index = 0
        
        self.setup_ui()
        
    def setup_ui(self):
        # 主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 配置网格权重
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        
        # 标题
        title_label = ttk.Label(main_frame, text="PSNR、SSIM和色差图像质量测试工具", 
                               font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # 输入文件夹选择
        ttk.Label(main_frame, text="输入文件夹:").grid(row=1, column=0, sticky=tk.W, pady=5)
        ttk.Entry(main_frame, textvariable=self.input_folder, width=50).grid(row=1, column=1, sticky=(tk.W, tk.E), padx=(5, 5), pady=5)
        ttk.Button(main_frame, text="浏览", command=self.select_input_folder).grid(row=1, column=2, pady=5)
        
        # 输出文件夹选择
        ttk.Label(main_frame, text="输出文件夹:").grid(row=2, column=0, sticky=tk.W, pady=5)
        ttk.Entry(main_frame, textvariable=self.output_folder, width=50).grid(row=2, column=1, sticky=(tk.W, tk.E), padx=(5, 5), pady=5)
        ttk.Button(main_frame, text="浏览", command=self.select_output_folder).grid(row=2, column=2, pady=5)
        
        # 文件夹命名
        ttk.Label(main_frame, text="结果文件夹名:").grid(row=3, column=0, sticky=tk.W, pady=5)
        ttk.Entry(main_frame, textvariable=self.folder_name, width=50).grid(row=3, column=1, sticky=(tk.W, tk.E), padx=(5, 5), pady=5)
        
        # 测试模式选择
        ttk.Label(main_frame, text="测试模式:").grid(row=4, column=0, sticky=tk.W, pady=5)
        self.test_mode = tk.StringVar(value="single_folder")
        mode_frame = ttk.Frame(main_frame)
        mode_frame.grid(row=4, column=1, sticky=(tk.W, tk.E), padx=(5, 5), pady=5)
        ttk.Radiobutton(mode_frame, text="单文件夹（预测图vs真值图）", 
                       variable=self.test_mode, value="single_folder").pack(anchor=tk.W)
        ttk.Radiobutton(mode_frame, text="双文件夹（预测图文件夹 vs 真值图文件夹）", 
                       variable=self.test_mode, value="dual_folder").pack(anchor=tk.W)
        
        # 真值文件夹选择（双文件夹模式）
        self.gt_folder = tk.StringVar()
        ttk.Label(main_frame, text="真值文件夹:").grid(row=5, column=0, sticky=tk.W, pady=5)
        self.gt_entry = ttk.Entry(main_frame, textvariable=self.gt_folder, width=50)
        self.gt_entry.grid(row=5, column=1, sticky=(tk.W, tk.E), padx=(5, 5), pady=5)
        self.gt_button = ttk.Button(main_frame, text="浏览", command=self.select_gt_folder)
        self.gt_button.grid(row=5, column=2, pady=5)
        
        # 初始隐藏真值文件夹选择
        self.toggle_gt_folder_visibility()
        self.test_mode.trace('w', lambda *args: self.toggle_gt_folder_visibility())
        
        # 开始测试按钮
        self.start_button = ttk.Button(main_frame, text="开始测试", command=self.start_test)
        self.start_button.grid(row=6, column=0, columnspan=3, pady=20)
        
        # 进度条
        self.progress = ttk.Progressbar(main_frame, mode='indeterminate')
        self.progress.grid(row=7, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        
        # 结果显示区域
        result_frame = ttk.LabelFrame(main_frame, text="测试结果", padding="5")
        result_frame.grid(row=8, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), pady=10)
        result_frame.columnconfigure(0, weight=1)
        result_frame.rowconfigure(0, weight=1)
        
        # 创建Treeview显示结果
        columns = ('文件名', 'PSNR', 'SSIM', 'ΔE*ab', 'ΔE*00')
        self.result_tree = ttk.Treeview(result_frame, columns=columns, show='headings', height=10)
        
        for col in columns:
            self.result_tree.heading(col, text=col)
            self.result_tree.column(col, width=150)
        
        # 滚动条
        scrollbar = ttk.Scrollbar(result_frame, orient=tk.VERTICAL, command=self.result_tree.yview)
        self.result_tree.configure(yscrollcommand=scrollbar.set)
        
        self.result_tree.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        
        # 统计信息
        self.stats_label = ttk.Label(result_frame, text="", font=("Arial", 10, "bold"))
        self.stats_label.grid(row=1, column=0, columnspan=2, pady=5)
        
        # 配置主框架的行权重
        main_frame.rowconfigure(8, weight=1)
        
    def toggle_gt_folder_visibility(self):
        """切换真值文件夹选择的可见性"""
        if self.test_mode.get() == "dual_folder":
            self.gt_entry.grid()
            self.gt_button.grid()
        else:
            self.gt_entry.grid_remove()
            self.gt_button.grid_remove()
    
    def select_input_folder(self):
        folder = filedialog.askdirectory(title="选择输入文件夹")
        if folder:
            self.input_folder.set(folder)
    
    def select_output_folder(self):
        folder = filedialog.askdirectory(title="选择输出文件夹")
        if folder:
            self.output_folder.set(folder)
    
    def select_gt_folder(self):
        folder = filedialog.askdirectory(title="选择真值文件夹")
        if folder:
            self.gt_folder.set(folder)
    
    def calculate_psnr(self, img1, img2):
        """计算PSNR"""
        try:
            # 确保图像是numpy数组
            if isinstance(img1, Image.Image):
                img1 = np.array(img1)
            if isinstance(img2, Image.Image):
                img2 = np.array(img2)
            
            # 转换为float32并归一化到[0,1]
            img1 = img1.astype(np.float32) / 255.0
            img2 = img2.astype(np.float32) / 255.0
            
            # Keep the PSNR calculation consistent with the saved-image evaluation path.
            return psnr(img2, img1, data_range=1.0)
        except Exception as e:
            print(f"PSNR计算错误: {e}")
            return 0.0
    
    def calculate_ssim(self, img1, img2):
        """计算SSIM"""
        try:
            # 确保图像是numpy数组
            if isinstance(img1, Image.Image):
                img1 = np.array(img1)
            if isinstance(img2, Image.Image):
                img2 = np.array(img2)
            
            # 转换为float32并归一化到[0,1]
            img1 = img1.astype(np.float32) / 255.0
            img2 = img2.astype(np.float32) / 255.0
            
            # 如果是灰度图
            if len(img1.shape) == 2:
                return ssim(img1, img2, data_range=1.0)
            # 如果是彩色图
            elif len(img1.shape) == 3:
                return ssim(img1, img2, data_range=1.0, channel_axis=2)
            else:
                return 0.0
        except Exception as e:
            print(f"SSIM计算错误: {e}")
            return 0.0
    
    def rgb_to_lab(self, rgb):
        """RGB转LAB颜色空间"""
        try:
            # 归一化RGB到[0,1]
            rgb = rgb.astype(np.float32) / 255.0
            
            # 确保RGB值在有效范围内
            rgb = np.clip(rgb, 0.0, 1.0)
            
            # 转换为XYZ颜色空间
            def rgb_to_xyz(rgb):
                # 应用sRGB到线性RGB的转换
                def srgb_to_linear(c):
                    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
                
                r, g, b = srgb_to_linear(rgb[..., 0]), srgb_to_linear(rgb[..., 1]), srgb_to_linear(rgb[..., 2])
                
                # 转换为XYZ
                x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
                y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
                z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b
                
                return np.stack([x, y, z], axis=-1)
            
            # 转换为LAB
            def xyz_to_lab(xyz):
                # 使用D65标准光源
                xn, yn, zn = 0.95047, 1.00000, 1.08883
                
                x, y, z = xyz[..., 0] / xn, xyz[..., 1] / yn, xyz[..., 2] / zn
                
                # 避免除零
                x = np.maximum(x, 1e-6)
                y = np.maximum(y, 1e-6)
                z = np.maximum(z, 1e-6)
                
                def f(t):
                    delta = 6.0 / 29.0
                    return np.where(t > delta**3, t**(1/3), t / (3 * delta**2) + 4/29)
                
                fx, fy, fz = f(x), f(y), f(z)
                
                L = 116 * fy - 16
                a = 500 * (fx - fy)
                b = 200 * (fy - fz)
                
                return np.stack([L, a, b], axis=-1)
            
            xyz = rgb_to_xyz(rgb)
            lab = xyz_to_lab(xyz)
            
            # 检查并处理异常值
            lab = np.nan_to_num(lab, nan=0.0, posinf=0.0, neginf=0.0)
            
            return lab
            
        except Exception as e:
            print(f"RGB到LAB转换错误: {e}")
            # 返回默认的LAB值
            return np.zeros_like(rgb)
    
    def calculate_delta_e_ab(self, img1, img2):
        """计算ΔE*ab色差"""
        try:
            # 确保图像是numpy数组
            if isinstance(img1, Image.Image):
                img1 = np.array(img1)
            if isinstance(img2, Image.Image):
                img2 = np.array(img2)
            
            # 转换为LAB颜色空间
            lab1 = self.rgb_to_lab(img1)
            lab2 = self.rgb_to_lab(img2)
            
            # 计算ΔE*ab
            delta_L = lab1[..., 0] - lab2[..., 0]
            delta_a = lab1[..., 1] - lab2[..., 1]
            delta_b = lab1[..., 2] - lab2[..., 2]
            
            delta_e = np.sqrt(delta_L**2 + delta_a**2 + delta_b**2)
            
            return np.mean(delta_e)
        except Exception as e:
            print(f"ΔE*ab计算错误: {e}")
            return 0.0
    
    def calculate_delta_e_00(self, img1, img2):
        """计算ΔE*00色差 (CIEDE2000)"""
        try:
            # 确保图像是numpy数组
            if isinstance(img1, Image.Image):
                img1 = np.array(img1)
            if isinstance(img2, Image.Image):
                img2 = np.array(img2)
            
            # 转换为LAB颜色空间
            lab1 = self.rgb_to_lab(img1)
            lab2 = self.rgb_to_lab(img2)
            
            # 简化的CIEDE2000计算（完整版本较复杂）
            L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
            L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
            
            # 计算C*和h
            C1 = np.sqrt(a1**2 + b1**2)
            C2 = np.sqrt(a2**2 + b2**2)
            C_avg = (C1 + C2) / 2
            
            # 避免除零错误
            C_avg = np.maximum(C_avg, 1e-6)
            
            # 简化的权重计算
            SL = 1 + (0.015 * (L1 - 50)**2) / np.sqrt(20 + (L1 - 50)**2)
            SC = 1 + 0.045 * C_avg
            SH = 1 + 0.015 * C_avg
            
            # 计算加权差值
            delta_L = (L1 - L2) / SL
            delta_C = (C1 - C2) / SC
            
            # 计算色相差异，避免负数开方
            delta_a = a1 - a2
            delta_b = b1 - b2
            delta_C_squared = (C1 - C2)**2
            
            # 计算色相差异的平方
            delta_H_squared = delta_a**2 + delta_b**2 - delta_C_squared
            # 确保不为负数
            delta_H_squared = np.maximum(delta_H_squared, 0)
            delta_H = np.sqrt(delta_H_squared) / SH
            
            # 计算ΔE*00
            delta_E = np.sqrt(delta_L**2 + delta_C**2 + delta_H**2)
            
            # 检查并处理NaN值
            delta_E = np.nan_to_num(delta_E, nan=0.0, posinf=0.0, neginf=0.0)
            
            result = np.mean(delta_E)
            
            # 如果结果仍然是NaN，返回ΔE*ab作为备选
            if np.isnan(result) or np.isinf(result):
                return self.calculate_delta_e_ab(img1, img2)
            
            return result
            
        except Exception as e:
            print(f"ΔE*00计算错误: {e}")
            # 如果出错，返回ΔE*ab作为备选
            try:
                return self.calculate_delta_e_ab(img1, img2)
            except:
                return 0.0
    
    def load_image(self, image_path):
        """加载图像"""
        try:
            # 尝试用PIL加载
            img = Image.open(image_path)
            # 转换为RGB模式
            if img.mode != 'RGB':
                img = img.convert('RGB')
            return img
        except Exception as e:
            print(f"图像加载失败 {image_path}: {e}")
            return None
    
    @staticmethod
    def _extract_numeric_prefix(filename: str):
        """提取文件名中的数字前缀"""
        match = re.match(r'(\d+)', filename)
        return match.group(1) if match else None

    @staticmethod
    def _prefix_token(filename: str):
        """Prefix extraction rule used for loose prediction/GT name matching."""
        if "_" in filename:
            return filename.split("_")[0]
        if "-" in filename:
            return filename.split("-")[0]
        return filename
    
    def get_image_pairs_single_folder(self, input_folder):
        """单文件夹模式：获取预测图和真值图对"""
        image_pairs = []
        input_path = Path(input_folder)
        
        # 查找所有图像文件
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        image_files = [f for f in input_path.iterdir() 
                      if f.suffix.lower() in image_extensions]
        prefix_map = {}
        for img_file in image_files:
            prefix = self._extract_numeric_prefix(img_file.stem)
            if prefix:
                prefix_map.setdefault(prefix, []).append(img_file)
        
        for img_file in image_files:
            # 尝试找到对应的真值图
            # 常见的命名模式
            possible_gt_names = [
                img_file.stem.replace('_pred', '').replace('_dehazed', '').replace('_output', '') + img_file.suffix,
                img_file.stem.replace('_hazy', '_clean') + img_file.suffix,
                img_file.stem.replace('_hazy', '_gt') + img_file.suffix,
                img_file.stem + '_gt' + img_file.suffix,
                img_file.stem + '_clean' + img_file.suffix,
            ]
            
            gt_file = None
            for gt_name in possible_gt_names:
                gt_path = input_path / gt_name
                if gt_path.exists():
                    gt_file = gt_path
                    break
            
            if not gt_file:
                prefix = self._extract_numeric_prefix(img_file.stem)
                if prefix:
                    candidates = [f for f in prefix_map.get(prefix, []) if f != img_file]
                    if candidates:
                        gt_file = candidates[0]
            
            if gt_file:
                image_pairs.append((img_file, gt_file))
        
        return image_pairs
    
    def get_image_pairs_dual_folder(self, pred_folder, gt_folder):
        """双文件夹模式：获取预测图和真值图对"""
        image_pairs = []
        pred_path = Path(pred_folder)
        gt_path = Path(gt_folder)
        strict_same_name = False  # 默认允许前缀匹配（同名前缀即可）
        # 查找预测和真值文件夹中的所有图像
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        pred_files = sorted([f for f in pred_path.iterdir()
                            if f.suffix.lower() in image_extensions], key=lambda p: p.name)
        gt_files = [f for f in gt_path.iterdir()
                    if f.suffix.lower() in image_extensions]
        gt_name_set = {g.name for g in gt_files}
        
        # 构建真值图前缀映射（与 fuse_eval 一致）
        gt_prefix_map = {}
        for gt_file in gt_files:
            prefix = self._prefix_token(gt_file.stem)
            if prefix:
                gt_prefix_map.setdefault(prefix, []).append(gt_file)
        
        for pred_file in pred_files:
            # 尝试找到对应的真值图
            gt_file = gt_path / pred_file.name
            if gt_file.exists():
                image_pairs.append((pred_file, gt_file))
                continue

            if strict_same_name:
                # 严格模式下：非同名直接跳过，避免配错导致指标漂移
                continue
            else:
                # 尝试其他可能的命名
                possible_gt_names = [
                    pred_file.stem.replace('_pred', '').replace('_dehazed', '').replace('_output', '') + pred_file.suffix,
                    pred_file.stem.replace('_hazy', '_clean') + pred_file.suffix,
                    pred_file.stem.replace('_hazy', '_gt') + pred_file.suffix,
                    pred_file.stem.replace('_hazy', '_GT') + pred_file.suffix,
                    pred_file.stem.replace('_hazy', '') + pred_file.suffix,
                    pred_file.name.replace('hazy', 'clean'),
                    pred_file.name.replace('hazy', 'GT'),
                    pred_file.name.replace('rain-', 'norain-'),
                ]
                
                for gt_name in possible_gt_names:
                    if gt_name in gt_name_set:
                        image_pairs.append((pred_file, gt_path / gt_name))
                        break
                else:
                    prefix = self._prefix_token(pred_file.stem)
                    if prefix and prefix in gt_prefix_map and gt_prefix_map[prefix]:
                        image_pairs.append((pred_file, sorted(gt_prefix_map[prefix], key=lambda p: p.name)[0]))
        
        return image_pairs
    
    def start_test(self):
        """开始测试"""
        # 验证输入
        if not self.input_folder.get():
            messagebox.showerror("错误", "请选择输入文件夹")
            return
        
        if not self.output_folder.get():
            messagebox.showerror("错误", "请选择输出文件夹")
            return
        
        if self.test_mode.get() == "dual_folder" and not self.gt_folder.get():
            messagebox.showerror("错误", "请选择真值文件夹")
            return
        
        if not self.folder_name.get():
            messagebox.showerror("错误", "请输入结果文件夹名")
            return
        
        # 在新线程中运行测试
        self.start_button.config(state='disabled')
        self.progress.start()
        
        thread = threading.Thread(target=self.run_test)
        thread.daemon = True
        thread.start()
    
    def run_test(self):
        """运行测试"""
        try:
            # 获取图像对
            if self.test_mode.get() == "single_folder":
                image_pairs = self.get_image_pairs_single_folder(self.input_folder.get())
            else:
                image_pairs = self.get_image_pairs_dual_folder(self.input_folder.get(), self.gt_folder.get())
            
            if not image_pairs:
                self.root.after(0, lambda: messagebox.showwarning("警告", "未找到匹配的图像对"))
                return
            
            # 清空之前的结果
            self.results = []
            self.root.after(0, lambda: self.clear_results())
            
            # 创建输出目录
            output_dir = Path(self.output_folder.get()) / self.folder_name.get()
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # 处理每对图像
            total_pairs = len(image_pairs)
            psnr_values = []
            ssim_values = []
            delta_e_ab_values = []
            delta_e_00_values = []
            
            for i, (pred_path, gt_path) in enumerate(image_pairs):
                # 加载图像
                pred_img = self.load_image(pred_path)
                gt_img = self.load_image(gt_path)
                
                if pred_img is None or gt_img is None:
                    continue
                
                # 调整图像尺寸使其一致
                if pred_img.size != gt_img.size:
                    gt_img = gt_img.resize(pred_img.size, Image.Resampling.BILINEAR)
                
                # 计算指标
                psnr_val = self.calculate_psnr(pred_img, gt_img)
                ssim_val = self.calculate_ssim(pred_img, gt_img)
                delta_e_ab_val = self.calculate_delta_e_ab(pred_img, gt_img)
                delta_e_00_val = self.calculate_delta_e_00(pred_img, gt_img)
                
                # 存储结果
                result = {
                    'filename': pred_path.name,
                    'psnr': psnr_val,
                    'ssim': ssim_val,
                    'delta_e_ab': delta_e_ab_val,
                    'delta_e_00': delta_e_00_val,
                    'pred_path': str(pred_path),
                    'gt_path': str(gt_path)
                }
                self.results.append(result)
                psnr_values.append(psnr_val)
                ssim_values.append(ssim_val)
                delta_e_ab_values.append(delta_e_ab_val)
                delta_e_00_values.append(delta_e_00_val)
                
                # 更新UI
                self.root.after(0, lambda r=result: self.add_result_to_tree(r))
                
                # 更新进度
                progress = (i + 1) / total_pairs * 100
                self.root.after(0, lambda p=progress: self.update_progress(p))
            
            # 计算统计信息
            if psnr_values and ssim_values:
                avg_psnr = np.mean(psnr_values)
                avg_ssim = np.mean(ssim_values)
                avg_delta_e_ab = np.mean(delta_e_ab_values)
                avg_delta_e_00 = np.mean(delta_e_00_values)
                std_psnr = np.std(psnr_values)
                std_ssim = np.std(ssim_values)
                std_delta_e_ab = np.std(delta_e_ab_values)
                std_delta_e_00 = np.std(delta_e_00_values)
                
                stats_text = f"平均PSNR: {avg_psnr:.4f}±{std_psnr:.4f} dB, 平均SSIM: {avg_ssim:.4f}±{std_ssim:.4f}, 平均ΔE*ab: {avg_delta_e_ab:.4f}±{std_delta_e_ab:.4f}, 平均ΔE*00: {avg_delta_e_00:.4f}±{std_delta_e_00:.4f}"
                self.root.after(0, lambda: self.stats_label.config(text=stats_text))
                
                # 保存结果到文件
                self.save_results(output_dir, avg_psnr, avg_ssim, std_psnr, std_ssim, avg_delta_e_ab, avg_delta_e_00, std_delta_e_ab, std_delta_e_00)
                
                self.root.after(0, lambda: messagebox.showinfo("完成", 
                    f"测试完成！\n处理了 {len(self.results)} 对图像\n"
                    f"平均PSNR: {avg_psnr:.4f} dB\n"
                    f"平均SSIM: {avg_ssim:.4f}\n"
                    f"平均ΔE*ab: {avg_delta_e_ab:.4f}\n"
                    f"平均ΔE*00: {avg_delta_e_00:.4f}\n"
                    f"结果已保存到: {output_dir}"))
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("错误", f"测试过程中出现错误: {str(e)}"))
        finally:
            self.root.after(0, self.test_finished)
    
    def clear_results(self):
        """清空结果树"""
        for item in self.result_tree.get_children():
            self.result_tree.delete(item)
        self.stats_label.config(text="")
    
    def add_result_to_tree(self, result):
        """添加结果到树视图"""
        self.result_tree.insert('', 'end', values=(
            result['filename'],
            f"{result['psnr']:.4f}",
            f"{result['ssim']:.4f}",
            f"{result['delta_e_ab']:.4f}",
            f"{result['delta_e_00']:.4f}"
        ))
    
    def update_progress(self, progress):
        """更新进度条"""
        self.progress.config(mode='determinate', value=progress)
    
    def save_results(self, output_dir, avg_psnr, avg_ssim, std_psnr, std_ssim, avg_delta_e_ab, avg_delta_e_00, std_delta_e_ab, std_delta_e_00):
        """保存结果到文件"""
        try:
            # 保存详细结果到JSON（转换numpy类型为Python原生类型）
            results_data = {
                'timestamp': datetime.now().isoformat(),
                'test_mode': self.test_mode.get(),
                'input_folder': self.input_folder.get(),
                'output_folder': self.output_folder.get(),
                'gt_folder': self.gt_folder.get() if self.test_mode.get() == "dual_folder" else None,
                'total_images': len(self.results),
                'statistics': {
                    'avg_psnr': float(avg_psnr),
                    'avg_ssim': float(avg_ssim),
                    'avg_delta_e_ab': float(avg_delta_e_ab),
                    'avg_delta_e_00': float(avg_delta_e_00),
                    'std_psnr': float(std_psnr),
                    'std_ssim': float(std_ssim),
                    'std_delta_e_ab': float(std_delta_e_ab),
                    'std_delta_e_00': float(std_delta_e_00)
                },
                'individual_results': [
                    {
                        'filename': r['filename'],
                        'psnr': float(r['psnr']),
                        'ssim': float(r['ssim']),
                        'delta_e_ab': float(r['delta_e_ab']),
                        'delta_e_00': float(r['delta_e_00']),
                        'pred_path': r['pred_path'],
                        'gt_path': r['gt_path']
                    } for r in self.results
                ]
            }
            
            json_file = output_dir / 'test_results.json'
            with open(json_file, 'w', encoding='utf-8') as f:
                json.dump(results_data, f, indent=2, ensure_ascii=False)
            
            # 保存CSV格式结果
            csv_file = output_dir / 'test_results.csv'
            with open(csv_file, 'w', encoding='utf-8') as f:
                f.write("文件名,PSNR,SSIM,ΔE*ab,ΔE*00,预测图路径,真值图路径\n")
                for result in self.results:
                    f.write(f"{result['filename']},{result['psnr']:.6f},{result['ssim']:.6f},"
                           f"{result['delta_e_ab']:.6f},{result['delta_e_00']:.6f},"
                           f"{result['pred_path']},{result['gt_path']}\n")
            
            # 保存统计摘要txt文件
            summary_file = output_dir / 'summary.txt'
            with open(summary_file, 'w', encoding='utf-8') as f:
                f.write("PSNR、SSIM和色差测试结果摘要\n")
                f.write("=" * 50 + "\n")
                f.write(f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"测试模式: {self.test_mode.get()}\n")
                f.write(f"输入文件夹: {self.input_folder.get()}\n")
                f.write(f"输出文件夹: {self.output_folder.get()}\n")
                if self.test_mode.get() == "dual_folder":
                    f.write(f"真值文件夹: {self.gt_folder.get()}\n")
                f.write(f"总图像对数: {len(self.results)}\n")
                f.write(f"平均PSNR: {avg_psnr:.6f} ± {std_psnr:.6f} dB\n")
                f.write(f"平均SSIM: {avg_ssim:.6f} ± {std_ssim:.6f}\n")
                f.write(f"平均ΔE*ab: {avg_delta_e_ab:.6f} ± {std_delta_e_ab:.6f}\n")
                f.write(f"平均ΔE*00: {avg_delta_e_00:.6f} ± {std_delta_e_00:.6f}\n")
                f.write("\n详细结果:\n")
                f.write("-" * 50 + "\n")
                for i, result in enumerate(self.results, 1):
                    f.write(f"{i:3d}. {result['filename']:<30} PSNR: {result['psnr']:8.4f} SSIM: {result['ssim']:8.4f} ΔE*ab: {result['delta_e_ab']:8.4f} ΔE*00: {result['delta_e_00']:8.4f}\n")
                f.write("\n详细结果请查看 test_results.csv 文件\n")
            
            # 绘制并保存图像
            self.plot_results(output_dir, avg_psnr, avg_ssim, std_psnr, std_ssim, avg_delta_e_ab, avg_delta_e_00, std_delta_e_ab, std_delta_e_00)
            
        except Exception as e:
            print(f"保存结果时出错: {e}")
    
    def plot_results(self, output_dir, avg_psnr, avg_ssim, std_psnr, std_ssim, avg_delta_e_ab, avg_delta_e_00, std_delta_e_ab, std_delta_e_00):
        """绘制结果图像"""
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.use('Agg')  # 使用非交互式后端
            
            # 设置中文字体
            plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
            
            # 提取数据
            psnr_values = [r['psnr'] for r in self.results]
            ssim_values = [r['ssim'] for r in self.results]
            delta_e_ab_values = [r['delta_e_ab'] for r in self.results]
            delta_e_00_values = [r['delta_e_00'] for r in self.results]
            filenames = [r['filename'] for r in self.results]
            
            # 创建子图
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.suptitle('PSNR、SSIM和色差测试结果分析', fontsize=16, fontweight='bold')
            
            # 1. PSNR分布直方图
            axes[0, 0].hist(psnr_values, bins=20, alpha=0.7, color='blue', edgecolor='black')
            axes[0, 0].axvline(avg_psnr, color='red', linestyle='--', linewidth=2, 
                             label=f'平均值: {avg_psnr:.4f} dB')
            axes[0, 0].set_title('PSNR分布直方图', fontsize=12, fontweight='bold')
            axes[0, 0].set_xlabel('PSNR (dB)')
            axes[0, 0].set_ylabel('频次')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            # 2. SSIM分布直方图
            axes[0, 1].hist(ssim_values, bins=20, alpha=0.7, color='green', edgecolor='black')
            axes[0, 1].axvline(avg_ssim, color='red', linestyle='--', linewidth=2,
                             label=f'平均值: {avg_ssim:.4f}')
            axes[0, 1].set_title('SSIM分布直方图', fontsize=12, fontweight='bold')
            axes[0, 1].set_xlabel('SSIM')
            axes[0, 1].set_ylabel('频次')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
            
            # 3. ΔE*ab分布直方图
            axes[0, 2].hist(delta_e_ab_values, bins=20, alpha=0.7, color='orange', edgecolor='black')
            axes[0, 2].axvline(avg_delta_e_ab, color='red', linestyle='--', linewidth=2,
                             label=f'平均值: {avg_delta_e_ab:.4f}')
            axes[0, 2].set_title('ΔE*ab分布直方图', fontsize=12, fontweight='bold')
            axes[0, 2].set_xlabel('ΔE*ab')
            axes[0, 2].set_ylabel('频次')
            axes[0, 2].legend()
            axes[0, 2].grid(True, alpha=0.3)
            
            # 4. ΔE*00分布直方图
            axes[1, 0].hist(delta_e_00_values, bins=20, alpha=0.7, color='purple', edgecolor='black')
            axes[1, 0].axvline(avg_delta_e_00, color='red', linestyle='--', linewidth=2,
                             label=f'平均值: {avg_delta_e_00:.4f}')
            axes[1, 0].set_title('ΔE*00分布直方图', fontsize=12, fontweight='bold')
            axes[1, 0].set_xlabel('ΔE*00')
            axes[1, 0].set_ylabel('频次')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            
            # 5. PSNR vs SSIM散点图
            scatter = axes[1, 1].scatter(psnr_values, ssim_values, alpha=0.6, c=range(len(psnr_values)), 
                                       cmap='viridis', s=50)
            axes[1, 1].set_title('PSNR vs SSIM散点图', fontsize=12, fontweight='bold')
            axes[1, 1].set_xlabel('PSNR (dB)')
            axes[1, 1].set_ylabel('SSIM')
            axes[1, 1].grid(True, alpha=0.3)
            plt.colorbar(scatter, ax=axes[1, 1], label='图像序号')
            
            # 添加平均值线
            axes[1, 1].axhline(avg_ssim, color='red', linestyle='--', alpha=0.7)
            axes[1, 1].axvline(avg_psnr, color='red', linestyle='--', alpha=0.7)
            
            # 6. 统计信息柱状图
            metrics = ['平均PSNR', '平均SSIM', '平均ΔE*ab', '平均ΔE*00']
            values = [avg_psnr, avg_ssim * 100, avg_delta_e_ab, avg_delta_e_00]  # SSIM乘以100以便显示
            colors = ['skyblue', 'lightgreen', 'orange', 'purple']
            
            bars = axes[1, 2].bar(metrics, values, color=colors, alpha=0.7, edgecolor='black')
            axes[1, 2].set_title('平均指标对比', fontsize=12, fontweight='bold')
            axes[1, 2].set_ylabel('数值')
            axes[1, 2].grid(True, alpha=0.3, axis='y')
            
            # 在柱状图上添加数值标签
            for bar, value in zip(bars, values):
                height = bar.get_height()
                if metrics[values.index(value)] == '平均SSIM':
                    axes[1, 2].text(bar.get_x() + bar.get_width()/2., height + max(values)*0.01,
                                   f'{value/100:.4f}', ha='center', va='bottom', fontweight='bold')
                else:
                    axes[1, 2].text(bar.get_x() + bar.get_width()/2., height + max(values)*0.01,
                                   f'{value:.4f}', ha='center', va='bottom', fontweight='bold')
            
            # 调整布局
            plt.tight_layout()
            
            # 保存图像
            plot_file = output_dir / 'test_analysis.png'
            plt.savefig(plot_file, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            
            print(f"分析图像已保存到: {plot_file}")
            
            # 创建详细的统计报告图
            self.create_detailed_report(output_dir, psnr_values, ssim_values, filenames, avg_psnr, avg_ssim, std_psnr, std_ssim)
            
        except ImportError:
            print("matplotlib未安装，跳过图像生成")
        except Exception as e:
            print(f"绘制图像时出错: {e}")
    
    def create_detailed_report(self, output_dir, psnr_values, ssim_values, filenames, avg_psnr, avg_ssim, std_psnr, std_ssim):
        """创建详细的统计报告图"""
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.use('Agg')
            
            # 创建大图
            fig, axes = plt.subplots(3, 1, figsize=(16, 18))
            fig.suptitle('PSNR和SSIM详细测试报告', fontsize=18, fontweight='bold')
            
            # 1. 按文件名的指标变化图
            x_pos = range(len(filenames))
            axes[0].plot(x_pos, psnr_values, 'o-', color='blue', linewidth=2, markersize=6, label='PSNR')
            axes[0].axhline(avg_psnr, color='red', linestyle='--', alpha=0.7, label=f'平均PSNR: {avg_psnr:.4f}')
            axes[0].fill_between(x_pos, avg_psnr - std_psnr, avg_psnr + std_psnr, alpha=0.2, color='red')
            axes[0].set_title('各图像PSNR值变化', fontsize=14, fontweight='bold')
            axes[0].set_xlabel('图像序号')
            axes[0].set_ylabel('PSNR (dB)')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # 2. SSIM变化图
            axes[1].plot(x_pos, ssim_values, 'o-', color='green', linewidth=2, markersize=6, label='SSIM')
            axes[1].axhline(avg_ssim, color='red', linestyle='--', alpha=0.7, label=f'平均SSIM: {avg_ssim:.4f}')
            axes[1].fill_between(x_pos, avg_ssim - std_ssim, avg_ssim + std_ssim, alpha=0.2, color='red')
            axes[1].set_title('各图像SSIM值变化', fontsize=14, fontweight='bold')
            axes[1].set_xlabel('图像序号')
            axes[1].set_ylabel('SSIM')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            # 3. 综合统计信息
            axes[2].axis('off')
            
            # 创建统计信息文本
            stats_text = f"""
测试统计摘要
{'='*50}

基本信息:
• 测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
• 测试模式: {self.test_mode.get()}
• 总图像对数: {len(self.results)}

PSNR统计:
• 平均值: {avg_psnr:.6f} dB
• 标准差: {std_psnr:.6f} dB
• 最大值: {max(psnr_values):.6f} dB
• 最小值: {min(psnr_values):.6f} dB
• 中位数: {np.median(psnr_values):.6f} dB

SSIM统计:
• 平均值: {avg_ssim:.6f}
• 标准差: {std_ssim:.6f}
• 最大值: {max(ssim_values):.6f}
• 最小值: {min(ssim_values):.6f}
• 中位数: {np.median(ssim_values):.6f}

质量评估:
• PSNR > 30 dB: {sum(1 for p in psnr_values if p > 30)} 张 ({sum(1 for p in psnr_values if p > 30)/len(psnr_values)*100:.1f}%)
• SSIM > 0.8: {sum(1 for s in ssim_values if s > 0.8)} 张 ({sum(1 for s in ssim_values if s > 0.8)/len(ssim_values)*100:.1f}%)
• 优秀图像 (PSNR>30 & SSIM>0.8): {sum(1 for p, s in zip(psnr_values, ssim_values) if p > 30 and s > 0.8)} 张
            """
            
            axes[2].text(0.05, 0.95, stats_text, transform=axes[2].transAxes, fontsize=11,
                        verticalalignment='top', fontfamily='monospace',
                        bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
            
            plt.tight_layout()
            
            # 保存详细报告
            report_file = output_dir / 'detailed_report.png'
            plt.savefig(report_file, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            
            print(f"详细报告已保存到: {report_file}")
            
        except Exception as e:
            print(f"创建详细报告时出错: {e}")
    
    def test_finished(self):
        """测试完成后的清理工作"""
        self.progress.stop()
        self.progress.config(mode='indeterminate')
        self.start_button.config(state='normal')

def main():
    root = tk.Tk()
    app = PSNRSSIMTester(root)
    root.mainloop()

if __name__ == "__main__":
    main()
