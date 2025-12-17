#参考Learning from History: Task-agnostic Model Contrastive Learning for Image Restoration


import copy
import torch

import torch.nn.functional as F
import numpy as np
import sys
import tqdm
import os

import math
import matplotlib.pyplot as plt
from .enhanced_networks import enhanced_skip 
from .networks import fcn
from .SSIM import SSIM
import scipy.io as sio
import xlwt
from torch import optim
import torch.nn.utils as nutils
from scipy.signal import convolve2d

from .contrastive_loss import *

sys.path.append('../')
from .util import evaluation_image, get_noise, move2cpu, calculate_psnr, save_final_kernel_png, tensor2im01, calculate_parameters
from .kernel_generate import gen_kernel_random_oof, gen_kernel_random, gen_kernel_random_motion, make_gradient_filter, ekp_kernel_generator


os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

sys.path.append('../../')
# from FKP.network import KernelPrior

from torch.utils.tensorboard import SummaryWriter

'''
# ------------------------------------------
# models of DIPFKP, etc.
# ------------------------------------------
'''

class DIPFKP:
    '''
    # ------------------------------------------
    # (1) create model, loss and optimizer
    # ------------------------------------------
    '''

    def estimate_variance(self, padding_mode="reflect"):
        self.noise2 = (self.lr - self.blur_and_downsample.data)**2
        self.noise2_mean = self.noise2.mean()
        if self.conf.noise_estimator == 'niid':
            noise2_pad = F.pad(input=self.noise2, mode = padding_mode, pad = ((self.args.window_variance - 1) //2, )*4)
            self.lambda_p = F.conv2d(input = noise2_pad,
                                     weight = self.var_filter.expand(self.lr.shape[1], -1, -1, -1),
                                     groups= self.lr.shape[1])
        elif self.conf.noise_estimator == 'iid':
            self.lambda_p = torch.ones_like(self.lr) * self.noise2.mean()

        elif self.conf.noise_estimator == 'no-noise':
            self.lambda_p = torch.ones_like(self.lr)

        else:
            sys.exit('Please input corrected noise estimation methods: iid or niid!')

    def calculate_grad_abs(self, padding_mode="reflect"):
        hr_pad = F.pad(input = self.im_HR_est, mode = padding_mode, pad = (1, ) * 4)
        out = F.conv3d(input = hr_pad.expand(self.grad_filters.shape[0], -1, -1, -1).unsqueeze(0),
                       weight = self.grad_filters.unsqueeze(1).unsqueeze(1),
                       stride = 1, groups = self.grad_filters.shape[0])

        return torch.abs(out.squeeze(0))

    def initialize_K(self):

        # E Kernel Prior
        l1 = 1 / (self.sf * 1.00)
        self.kernel_code = torch.tensor([[l1,  0.0],
                                         [0.0, l1]], dtype=torch.float32).cuda()
        self.kernel_code.requires_grad = True
        self.optimizer_kernel = optim.Adam(params=[self.kernel_code,], lr=5e-3)

    def MCMC_sampling(self):

        # random Gaussian kernel
        if self.conf.kernel_type == 'Gaussian':
            kernel_random = gen_kernel_random(self.k_size, self.sf, self.min_var, self.max_var, 0, self.conf.kernel_x,
                                              self.conf.kernel_y)

        elif self.conf.model == 'oof':
            kernel_random = gen_kernel_random_oof(self.k_size, self.sf, self.min_var, self.max_var, 0, self.conf.kernel_x,
                                              self.conf.kernel_y)

        # # random linear motion kernel
        #elif self.conf.model == 'MLMC-motion':
        #     lens = int((min(self.sf * 4 + 3, 21)) / 4)
        #     kernel_random = gen_kernel_random_motion(self.k_size, self.sf, lens, noise_level=0)
        
        # # random motion kernel
        #elif self.conf.model == 'MLMC-random-motion':
        #     num = len(os.listdir(self.conf.motion_blur_path)) // 2
        #     random_num = int(np.random.rand() * num)
        #     kernel_random = sio.loadmat(os.path.join(self.conf.motion_blur_path,
        #                                              "MotionKernel_{}_{}".format(random_num, self.conf.jj)))[
        #         'Kernel']

        self.kernel_random = torch.from_numpy(kernel_random).type(torch.FloatTensor).to(
            torch.device('cuda')).unsqueeze(0).unsqueeze(0)



# ######################################以下为对比学习核采样#######################################

    def compute_kernel_similarity(self, kernel1, kernel2, features1=None, features2=None):
        """计算两个核的相似度 - 综合多种度量"""
        # 1. 相关系数
        corr = np.corrcoef(kernel1.flatten(), kernel2.flatten())[0, 1]
        corr_sim = abs(corr)
        
        # 2. 结构相似度 (简化版SSIM)
        mu1, mu2 = np.mean(kernel1), np.mean(kernel2)
        sigma1, sigma2 = np.std(kernel1), np.std(kernel2)
        sigma12 = np.mean((kernel1 - mu1) * (kernel2 - mu2))
        
        c1, c2 = 0.01**2, 0.03**2
        ssim = ((2*mu1*mu2 + c1) * (2*sigma12 + c2)) / ((mu1**2 + mu2**2 + c1) * (sigma1**2 + sigma2**2 + c2))
        ssim_sim = abs(ssim)
        
        # 3. 特征相似度（如果提供）
        if features1 is not None and features2 is not None:
            # 归一化特征
            feat1_norm = features1 / (np.linalg.norm(features1) + 1e-8)
            feat2_norm = features2 / (np.linalg.norm(features2) + 1e-8)
            feature_sim = np.dot(feat1_norm, feat2_norm)
        else:
            feature_sim = corr_sim  # 退化为相关系数
        
        # 综合相似度
        similarity = 0.5 * corr_sim + 0.2 * feature_sim  + 0.3 * ssim_sim
        return similarity
    
    def compute_kernel_features(self, kernel):
        """提取核的特征描述子 - 增强版"""
        features = []
        
        # 1. 基本统计特征
        features.extend([
            np.mean(kernel),
            np.std(kernel),
            np.max(kernel),
            np.min(kernel),
            np.sum(kernel**2),  # 能量
        ])
        
        # 2. 空间分布特征
        h, w = kernel.shape
        y_indices, x_indices = np.mgrid[0:h, 0:w]
        total_mass = np.sum(kernel) + 1e-8
        
        # 重心
        centroid_y = np.sum(y_indices * kernel) / total_mass
        centroid_x = np.sum(x_indices * kernel) / total_mass
        features.extend([centroid_y / h, centroid_x / w])  # 归一化
        
        # 惯性矩（衡量分布的紧凑程度）
        inertia_y = np.sum((y_indices - centroid_y)**2 * kernel) / total_mass
        inertia_x = np.sum((x_indices - centroid_x)**2 * kernel) / total_mass
        features.extend([inertia_y / h**2, inertia_x / w**2])  # 归一化
        
        # 3. 方向性特征（简化版）
        gy, gx = np.gradient(kernel)
        orientation = np.arctan2(np.sum(gy), np.sum(gx))
        magnitude = np.sqrt(np.sum(gy**2 + gx**2))
        features.extend([np.sin(orientation), np.cos(orientation), magnitude / (h*w)])
        
        return np.array(features)
    
    def evaluate_kernel_contrastive_score(self, candidate_kernel, candidate_features):
        """评估候选核的对比学习评分 - 增强版"""
        if len(self.kernel_history) == 0:
            return 0  # 第一个核直接接受
        
        # 动态调整比较窗口大小
        window_size = min(self.similarity_window, len(self.kernel_history))
        recent_kernels = self.kernel_history[-window_size:]
        recent_features = self.kernel_features_history[-window_size:]
        
        # 计算与历史核的相似度
        similarities = []
        for i, (hist_kernel, hist_features) in enumerate(zip(recent_kernels, recent_features)):
            sim = self.compute_kernel_similarity(
                candidate_kernel, hist_kernel, 
                candidate_features, hist_features
            )
            similarities.append(sim)
        
        # 多目标评分
        avg_sim = np.mean(similarities)
        min_sim = np.min(similarities) if similarities else 0
        max_sim = np.max(similarities) if similarities else 0
        
        # 1. 平均相似度接近目标
        avg_score = -abs(avg_sim - self.target_similarity)
        
        # 2. 确保不太相似（避免重复）
        if max_sim > self.max_similarity:
            similarity_penalty = -10 * (max_sim - self.max_similarity)
        else:
            similarity_penalty = 0
        
        # 3. 确保不太不同（保持合理性）
        if min_sim < self.min_similarity:
            diversity_penalty = -5 * (self.min_similarity - min_sim)
        else:
            diversity_penalty = 0
        
        # 综合评分
        total_score = avg_score + similarity_penalty + diversity_penalty
        
        return total_score, {'avg': avg_sim, 'min': min_sim, 'max': max_sim}
    
    def MCMC_sampling(self):
        """修改后的MCMC采样方法 - 支持对比学习"""
        
        if self.conf.kernel_type == 'Gaussian':
            if len(self.kernel_history) == 0:
                # 第一个核或不使用对比学习时，直接随机生成
                kernel_random = gen_kernel_random(
                    self.k_size, self.sf, self.min_var, self.max_var, 0, 
                    self.conf.kernel_x, self.conf.kernel_y
                )
                kernel_features = self.compute_kernel_features(kernel_random)
            else:
                # 自适应调整候选数量
                if self.adaptive_candidates:
                    # 训练初期使用较少候选，后期增加
                    progress = min(len(self.kernel_history) / 100, 1.0)
                    max_candidates = int(20 + 30 * progress)  # 20-50
                else:
                    max_candidates = 50
                
                # 使用对比学习采样
                best_kernel = None
                best_features = None
                best_score = -np.inf
                best_stats = None
                
                # 早停机制：如果找到足够好的核就提前结束
                early_stop_threshold = -0.05  # 可调
                
                for i in range(max_candidates):
                    candidate = gen_kernel_random(
                        self.k_size, self.sf, self.min_var, self.max_var, 0,
                        self.conf.kernel_x, self.conf.kernel_y
                    )
                    candidate_features = self.compute_kernel_features(candidate)
                    
                    score, stats = self.evaluate_kernel_contrastive_score(candidate, candidate_features)
                    
                    if score > best_score:
                        best_score = score
                        best_kernel = candidate
                        best_features = candidate_features
                        best_stats = stats
                        
                        # 早停检查
                        if score > early_stop_threshold:
                            break
                
                kernel_random = best_kernel
                kernel_features = best_features
                
                # 可选：打印统计信息用于调试
                #if hasattr(self, 'iteration') and self.iteration % 100 == 0:
                #    print(f"Contrastive sampling stats: avg={best_stats['avg']:.3f}, "
                #          f"min={best_stats['min']:.3f}, max={best_stats['max']:.3f}, "
                #          f"candidates_used={i+1}")
            
            # 转换为torch tensor（注意归一化）
            kernel_normalized = kernel_random / (np.sum(kernel_random) + 1e-8)
            self.kernel_random = torch.tensor(
                kernel_normalized, dtype=torch.float32
            ).unsqueeze(0).unsqueeze(0).cuda()
            
            # 更新核历史和特征历史
            self.update_kernel_history(kernel_random, kernel_features)
    
    def update_kernel_history(self, kernel, features):
        """更新核历史和特征历史"""
        self.kernel_history.append(kernel.copy())
        self.kernel_features_history.append(features.copy())
        
        # 限制历史大小
        if len(self.kernel_history) > self.max_history_size:
            self.kernel_history.pop(0)
            self.kernel_features_history.pop(0)
    
    def reset_kernel_history(self):#未调用
        """重置核历史（可在新epoch开始时调用）"""
        self.kernel_history = []
        self.kernel_features_history = []
    
    def update_contrastive_params(self, epoch=None):
        """动态更新对比学习参数（可选）"""
        if epoch is not None:
            # 示例：随训练进程调整目标相似度
            # 早期鼓励多样性，后期允许更相似
            progress = min(epoch / 100, 1.0)
            self.target_similarity = 0.2 + 0.2 * progress  # 0.2 -> 0.4
            self.min_similarity = 0.1 + 0.1 * progress     # 0.1 -> 0.2

# ######################################以上为对比学习核采样


    def MLMC_warm_up(self):
        if (self.conf.model == 'HAC-MoE'): # and iteration == 0
            log_str = 'Number of parameters in Generator-x: {:.2f}K'
            print(log_str.format(calculate_parameters(self.net_dip) / 1000))
            log_str = 'Number of parameters in Generator-k: {:.2f}K'
            print(log_str.format(calculate_parameters(self.net_kp) / 1000))

            for i in range(self.conf.kernel_first_iteration):
                kernel = self.net_kp(self.kernel_code).view(1, 1, self.kernel_size, self.kernel_size)

                self.MCMC_sampling()

                lossk = self.mse(self.kernel_random, kernel)

                # lossk = self.KLloss(kernel, kernel_random) + self.conf.jj_kl * self.KLloss(kernel_random, kernel)
                lossk.backward(retain_graph=True)
                lossk.detach()

                self.optimizer_kp.step()
                self.optimizer_kp.zero_grad()


    def print_and_output_setting(self):
        # print setting
        self.wb = xlwt.Workbook()  # 一个实例
        self.sheet = self.wb.add_sheet("Sheet1")  # 工作簿名称
        self.sheet.write(0, 1, "image PSNR")
        self.sheet.write(0, 2, "RE loss")
        self.sheet.write(0, 3, "kernel PSNR")
        for i in range(1, 1000):
            self.sheet.write(i, 0, str(i))  # 不设置格式
            self.wb.save(os.path.abspath(os.path.join(self.conf.output_dir_path, self.conf.img_name + '.xls')))  # 最后一定要保存，否则无效

        fold = self.conf.output_dir_path
        # fold = '../data/log_MLMC/Tensorboard'
        # TB_model = self.conf.model + self.conf.model_num
        self.writer_model = SummaryWriter(log_dir=fold, flush_secs=20)

    def print_and_output(self, sr, kernel, kernel_gt, loss_x, i_p):
        save_final_kernel_png(move2cpu(kernel.squeeze()), self.conf, self.conf.kernel_gt,
                              (self.iteration * self.conf.I_loop_x + i_p))
        plt.imsave(os.path.join(self.conf.output_dir_path,
                                '{}_{}.png'.format(self.conf.img_name, (self.iteration * self.conf.I_loop_x + i_p))),
                   tensor2im01(sr), vmin=0, vmax=1., dpi=1)

        image_psnr, image_ssim = evaluation_image(self.hr, sr, self.sf)
        kernel_np = move2cpu(kernel.squeeze())
        kernel_psnr = calculate_psnr(kernel_gt, kernel_np, is_kernel=True)

        if self.conf.IF_print == True:
            print('\n Iter {}, loss: {}, PSNR: {}, SSIM: {}'.format(self.iteration, loss_x.data, image_psnr,
                                                                    image_ssim))

        self.writer_model.add_scalar('Image_PSNR/' + self.conf.img_name, image_psnr,
                                     (self.iteration * self.conf.I_loop_x + i_p))
        self.writer_model.add_scalar('RE_loss/' + self.conf.img_name, loss_x.data,
                                     (self.iteration * self.conf.I_loop_x + i_p))
        self.writer_model.add_scalar('Kernel_PSNR/' + self.conf.img_name, kernel_psnr,
                                     (self.iteration * self.conf.I_loop_x + i_p))

        black_style = xlwt.easyxf("font:colour_index black;") # set style

        self.sheet.write((self.iteration * self.conf.I_loop_x + i_p) + 1, 1, '%.2f' % image_psnr, black_style)
        self.wb.save(self.conf.output_dir_path + "/" + self.conf.img_name + '.xls')
        self.sheet.write((self.iteration * self.conf.I_loop_x + i_p) + 1, 2, '%.2f' % loss_x.data, black_style)
        self.wb.save(self.conf.output_dir_path + "/" + self.conf.img_name + '.xls')
        self.sheet.write((self.iteration * self.conf.I_loop_x + i_p) + 1, 3, '%.2f' % kernel_psnr, black_style)
        self.wb.save(self.conf.output_dir_path + "/" + self.conf.img_name + '.xls')

    def __init__(self, conf, lr, hr, device=torch.device('cuda')):

        # Acquire configuration
        self.conf = conf
        self.lr = lr
        self.sf = conf.sf
        self.hr = hr
        self.kernel_size = min(conf.sf * 4 + 3, 21)
        self.min_var = 0.175 * self.sf + self.conf.var_min_add
        self.max_var = min(2.5 * self.sf, 10) + self.conf.var_max_add
        self.k_size = np.array(
            [min(self.sf * 4 + 3, 21),
             min(self.sf * 4 + 3, 21)])  # 11x11, 15x15, 19x19, 21x21 for x2, x3, x4, x8

        # DIP model
        _, C, H, W = self.lr.size()
        self.input_dip = get_noise(C, 'noise', (H * self.sf, W * self.sf)).to(device).detach()
        self.lr_scaled = F.interpolate(self.lr, size=[H * self.sf, W * self.sf], mode='bicubic', align_corners=False)
        # self.input_dip = self.lr_scaled
        self.input_dip.requires_grad = False
        self.net_dip = enhanced_skip(C, 3,
                            num_channels_down=[128, 128, 128, 128, 128],
                            num_channels_up=[128, 128, 128, 128, 128],
                            num_channels_skip=[16, 16, 16, 16, 16],
                            upsample_mode='bilinear',
                            need_sigmoid=True, need_bias=True, pad='reflection', act_fun='LeakyReLU')
        self.net_dip = self.net_dip.to(device)
        self.optimizer_dip = torch.optim.Adam([{'params': self.net_dip.parameters()}], lr=conf.dip_lr)

        ########对比核生成 gpt给的#######
        self.kernel_history = []
        self.kernel_features_history = []

        # 对比学习核采样参数
        self.adaptive_candidates = True
        self.use_contrastive_sampling = True

        # 候选数量相关
        self.min_candidates = 20 
        self.max_candidates = 50 

        # 相似度控制参数
        self.min_similarity  = 0.3 #0.3  30.97/0.7671 x3  0.2放弃
        self.max_similarity  = 0.8 #0.8  30.97/0.7671 x3  0.6放弃
        self.target_similarity = 0.3

         # 历史管理
        self.similarity_window = 20
        self.max_history_size = 200


        ##############################################################添加负样本生成器##############################################################
        self.net_dip_history = copy.deepcopy(self.net_dip)
        self.history_update_interval = 50  # 论文中的K参数，每K步更新一次历史模型 原文1000
        self.neg_sample_weight = 0.1  # 对比损失权重λ
        self.history_weight = 0.1  #负样本生成器更新权重self.net_dip_history
        self.update_counter = 0
        



        # fc layers as kernel prior, accroding to Double-DIP/Selfdeblur, set lr = 1e-4
        if conf.model == 'HAC-MoE':
            n_k = 200
            self.kernel_code = get_noise(n_k, 'noise', (1, 1)).detach().squeeze().to(device)
            self.kernel_code.requires_grad = False
            self.net_kp = fcn(n_k, self.kernel_size ** 2).to(device)
            self.optimizer_kp = torch.optim.Adam([{'params': self.net_kp.parameters()}], lr=conf.MLMC_kp_lr) #  1e-4

        # loss setting
        self.ssimloss = SSIM().to(device)
        self.mse = torch.nn.MSELoss().to(device)
        self.KLloss = torch.nn.KLDivLoss(reduction='mean').to(device)
        self.L1Loss = torch.nn.L1Loss()
        self.CLIPLoss = CLIPPerceptualLoss()


        print('*' * 60 + '\nSTARTED {} on: {}...'.format(conf.model, conf.input_image_path))

        # noise prior
        self.grad_filters = make_gradient_filter()
        # self.make_gradient_filter()
        self.num_pixels = self.lr.numel()
        self.lambda_p = torch.ones_like(self.lr, requires_grad=False) * (0.01 ** 2)
        self.noise2_mean = 1


    def _test_iteration(self, sr, kernel, kernel_gt, loss_x, i_p):
        """
        Perform testing at current iteration - save results and metrics
        """
        # Save current kernel and SR image
        save_final_kernel_png(move2cpu(kernel.squeeze()), self.conf, self.conf.kernel_gt,
                              (self.iteration * self.conf.I_loop_x + i_p))
        plt.imsave(os.path.join(self.conf.output_dir_path,
                                'test_{}_{}.png'.format(self.conf.img_name, (self.iteration * self.conf.I_loop_x + i_p))),
                   tensor2im01(sr), vmin=0, vmax=1., dpi=1)

        # Calculate metrics
        image_psnr, image_ssim = evaluation_image(self.hr, sr, self.sf)
        kernel_np = move2cpu(kernel.squeeze())
        kernel_psnr = calculate_psnr(kernel_gt, kernel_np, is_kernel=True)

        # Print test results
        print('\n TEST - Iter {} (total {}), loss: {:.4f}, PSNR: {:.2f}, SSIM: {:.4f}, Kernel PSNR: {:.2f}'.format(
            self.iteration, (self.iteration * self.conf.I_loop_x + i_p), 
            loss_x.data, image_psnr, image_ssim, kernel_psnr))

        # Log to tensorboard
        self.writer_model.add_scalar('Test/Image_PSNR', image_psnr, (self.iteration * self.conf.I_loop_x + i_p))
        self.writer_model.add_scalar('Test/RE_loss', loss_x.data, (self.iteration * self.conf.I_loop_x + i_p))
        self.writer_model.add_scalar('Test/Kernel_PSNR', kernel_psnr, (self.iteration * self.conf.I_loop_x + i_p))
        self.writer_model.add_scalar('Test/Image_SSIM', image_ssim, (self.iteration * self.conf.I_loop_x + i_p))

        return image_psnr, image_ssim, kernel_psnr

    '''
    # ---------------------
    # (2) training
    # ---------------------
    '''
    def update_history_model(self): #ema更新负样本生成器参数
        """每K步更新历史模型参数"""
        for param_q, param_h in zip(self.net_dip.parameters(), self.net_dip_history.parameters()):
            param_h.data = param_h.data.clone() * self.history_weight + (1-self.history_weight) * param_q.data
        #print("History model updated at iteration", self.update_counter)

    def update_history_model(self, current_loss):
        
        # 损失范围映射到权重范围
        # 损失范围 [0.0001, 0.01]，映射到权重范围 [0.8, 0.95]
        loss_min, loss_max = 0.000001, 0.01
        weight_min, weight_max = 0.8, 0.99
        
        # 限制损失在预期范围内
        clamped_loss = max(loss_min, min(loss_max, current_loss))
        
        # 线性映射：损失越高，权重越低
        normalized_loss = (clamped_loss - loss_min) / (loss_max - loss_min)
        self.history_weight = weight_max - normalized_loss * (weight_max - weight_min)
        
        # 标准EMA更新
        for param_q, param_h in zip(self.net_dip.parameters(), self.net_dip_history.parameters()):
            param_h.data = param_h.data.clone() * self.history_weight + (1-self.history_weight) * param_q.data
        
        # 调试输出
        if hasattr(self, 'update_counter') and self.update_counter % 100 == 0:
            print(f"[Iter {self.update_counter}] Loss: {current_loss:.6f} → α: {self.history_weight:.4f}")


    

######################################## meta-learning ###############################

##################################################################################################


    def train(self):

        self.print_and_output_setting()

        _, C, H, W = self.lr.size()

        path = os.path.join(self.conf.input_dir, self.conf.filename).replace('lr_x', 'gt_k_x').replace('.png', '.mat')
        if self.conf.real == False:
            kernel_gt = sio.loadmat(path)['Kernel']
        else:
            kernel_gt = np.zeros([self.kernel_size, self.kernel_size])

        self.MLMC_warm_up()

        #for self.iteration in tqdm.tqdm(range(self.conf.max_iters), ncols=60):

        pbar = tqdm.tqdm(range(self.conf.max_iters), ncols=60) #进入主循环
        for self.iteration in pbar:

            lr = self.lr
            
            #添加学习率warmup,仅用于图像重建器
            #if self.iteration < 50:
            #    lr = self.lr * 5
            #elif self.iteration > 150:
            #    lr = self.lr * 0.2
            #else:
            #    lr = self.lr

            if self.conf.model == 'HAC-MoE':
                # zero loss and gradient
                self.kernel_code.requires_grad = False
                self.optimizer_kp.zero_grad()
                # compute SR image
                sr = self.net_dip(self.input_dip)     #self.net_dip: Unet
                sr_pad = F.pad(sr, mode='circular',
                               pad=(self.kernel_size // 2, self.kernel_size // 2, self.kernel_size // 2,
                                    self.kernel_size // 2))
                # initial loss
                k_losses = torch.zeros(self.conf.D_loop)
                k_loss_probability = torch.zeros(self.conf.D_loop)
                k_loss_weights = torch.zeros(self.conf.D_loop)
                x_losses = torch.zeros(self.conf.D_loop)

                for k_p in range(self.conf.D_loop):
                    kernel = self.net_kp(self.kernel_code).view(1, 1, self.kernel_size, self.kernel_size)
                    self.MCMC_sampling()
                    k_losses[k_p] = self.mse(self.kernel_random, kernel)
                    # k_losses[k_p] = self.KLloss(kernel, kernel_random) + self.conf.jj_kl * self.KLloss(kernel_random, kernel)
                    out_x = F.conv2d(sr_pad, self.kernel_random.expand(3, -1, -1, -1).clone().detach(), groups=3)
                    out_x = out_x[:, :, 0::self.sf, 0::self.sf]

                    if self.conf.degra_type == "inpainting" or self.conf.degra_type == "dark":
                        out_x = out_x * self.conf.degra_matrix
                    x_losses[k_p] = self.mse(out_x, self.lr)

                sum_exp_x_losses = 1e-5
                lossk = 0
                for i in range(self.conf.D_loop):
                    # sum_exp_x_losses += math.exp(x_losses[i])
                    sum_exp_x_losses += (x_losses[i]-min(x_losses))

                for i in range(self.conf.D_loop):
                    k_loss_probability[i] = (x_losses[i]-min(x_losses))/sum_exp_x_losses
                    k_loss_weights[i] = (-(1 - k_loss_probability[i])**2) * torch.log(k_loss_probability[i]+1e-3)
                    # k_loss_weights[i] = k_loss_probability[i]
                    lossk += k_loss_weights[i].clone().detach() * k_losses[i]

                if self.conf.D_loop != 0:
                    lossk.backward(retain_graph=True)
                    lossk.detach()
                    self.optimizer_kp.step()

                ac_loss_k = 0
                for i_p in range(self.conf.I_loop_x):

                    # for p in self.net_kp.parameters(): p.requires_grad = False
                    # for p in self.net_dip.parameters(): p.requires_grad = True
                    # zero gradient
                    self.optimizer_dip.zero_grad()
                    self.optimizer_kp.zero_grad()

                    # generate kernel and image
                    kernel = self.net_kp(self.kernel_code).view(1, 1, self.kernel_size, self.kernel_size)
                    sr = self.net_dip(self.input_dip)

                    

                    # compute data prior
                    sr_pad = F.pad(sr, mode='circular',
                                   pad=(self.kernel_size // 2, self.kernel_size // 2, self.kernel_size // 2,
                                        self.kernel_size // 2))
                    out_x = F.conv2d(sr_pad, kernel.expand(3, -1, -1, -1).clone().detach(), groups=3)
                    out_x = out_x[:, :, 0::self.sf, 0::self.sf]

                    if self.conf.degra_type == "inpainting" or self.conf.degra_type == "dark":
                        out_x = out_x * self.conf.degra_matrix

                    # adding image disturbance
                    disturb = np.random.normal(0, np.random.uniform(0, self.conf.Image_disturbance), out_x.shape)
                    disturb_tc = torch.from_numpy(disturb).type(torch.FloatTensor).to(
                        torch.device('cuda'))

                    
                    #对比损失
                    contrastive_loss,input_feature,sr_feature = self.CLIPLoss(self.net_dip_history(self.input_dip),sr)


                    # first use SSIM because it helps the model converge faster
                    if self.iteration <= 80:  #80 for FKPDIP
                        loss_x = 1 - self.ssimloss(out_x, lr + disturb_tc) + 0.1*contrastive_loss
                    else:
                        loss_x = self.mse(out_x, lr + disturb_tc)  + 0.4*contrastive_loss

                    self.im_HR_est = sr
                    grad_loss = self.conf.grad_loss_lr * self.noise2_mean * 0.20 * torch.pow(
                        self.calculate_grad_abs() + 1e-8, 0.67).sum() / self.num_pixels

                    #loss_x_update = loss_x + 1*grad_loss
                    if self.sf == 2:#添加gradloss选择
                        iter_grad_loss = 300 #120 29.41
                    if self.sf == 3:
                        iter_grad_loss = 120 
                    if self.sf == 4:
                        iter_grad_loss = 120 


                    if self.iteration == 0:
                        print(iter_grad_loss)
                    
                    if self.iteration <= iter_grad_loss: #2x 300 3x 250 4x 200 
                        loss_x_update = loss_x + grad_loss
                    else:
                        loss_x_update = loss_x #+ grad_loss



                    loss_x_update.backward(retain_graph=True)
                    loss_x_update.detach()

                    self.optimizer_dip.step()

                    out_k = F.conv2d(sr_pad.clone().detach(), kernel.expand(3, -1, -1, -1), groups=3)
                    out_k = out_k[:, :, 0::self.sf, 0::self.sf]

                    if self.conf.degra_type == "inpainting" or self.conf.degra_type == "dark":
                        out_k = out_k * self.conf.degra_matrix


                    if self.iteration <= 80:  #80 for FKPDIP
                        loss_k = 1 - self.ssimloss(out_k, self.lr)
                    else:
                        loss_k = self.mse(out_k, self.lr)

                    ac_loss_k = ac_loss_k + loss_k
                    # loss_k.backward(retain_graph=True)
                    # loss_k.detach()
                    # self.optimizer_kp.step()

                    pbar.set_postfix(loss='{:.5f}'.format(ac_loss_k))#展示loss值

                    loss = ac_loss_k#供更新权重使用

                    # update
                    if (self.iteration * self.conf.I_loop_x + i_p + 1) % (self.conf.I_loop_k) == 0:
                        # for p in self.net_kp.parameters(): p.requires_grad = True
                        # for p in self.net_dip.parameters(): p.requires_grad = False
                        ac_loss_k.backward(retain_graph=True)
                        self.optimizer_kp.step()
                        ac_loss_k = 0

                    # print and output
                    if (((self.iteration * self.conf.I_loop_x + i_p) + 1) % self.conf.Print_iteration == 0 or (
                            (self.iteration * self.conf.I_loop_x + i_p) + 1) == 1):
                        self.print_and_output(sr, kernel, kernel_gt, loss_x, i_p)

                    self.update_counter += 1  #按self.history_update_interval ema更新负样本生成器
                    if self.update_counter % self.history_update_interval == 0:
                        self.update_history_model(loss)
                    

                    # TEST EVERY 10 ITERATIONS
                    #if ((self.iteration * self.conf.I_loop_x + i_p) + 1) % 10 == 0:
                    #    self._test_iteration(sr, kernel, kernel_gt, loss_x, i_p)


        kernel = move2cpu(kernel.squeeze())

        save_final_kernel_png(kernel, self.conf, self.conf.kernel_gt)


        psnr = evaluation_image(self.hr, sr, self.sf)
        print("psnr={:.3f}".format(psnr[0]))
        pbar.set_postfix(loss='{:.3f}'.format(psnr[0]))

        if self.conf.verbose:
            print('{} estimation complete! (see --{}-- folder)\n'.format(self.conf.model,
                                                                         self.conf.output_dir_path) + '*' * 60 + '\n\n')

        return kernel, sr   # sr, self.lagd_y


class SphericalOptimizer(torch.optim.Optimizer):
    ''' spherical optimizer, optimizer on the sphere of the latent space'''

    def __init__(self, kernel_size, optimizer, params, **kwargs):
        self.opt = optimizer(params, **kwargs)
        self.params = params
        with torch.no_grad():
            # in practice, setting the radii as kernel_size-1 is slightly better
            self.radii = {param: torch.ones([1, 1, 1]).to(param.device) * (kernel_size - 1) for param in params}

    @torch.no_grad()
    def step(self, closure=None):
        loss = self.opt.step(closure)
        for param in self.params:
            param.data.div_((param.pow(2).sum(tuple(range(2, param.ndim)), keepdim=True) + 1e-9).sqrt())
            param.mul_(self.radii[param])

        return loss
