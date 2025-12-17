
import torch
import torch.nn as nn
import torchvision.models as models

class VGGPerceptualLoss(nn.Module): #自己写的，不分层
    def __init__(self):
        super(VGGPerceptualLoss, self).__init__()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 加载预训练的VGG16
        vgg = models.vgg16(pretrained=False).to(device)
        vgg.load_state_dict(torch.load("/home/apulis-dev/userdata/The 4th manuscript/pretranin_model/vgg16-397923af.pth", map_location=device))
        # 仅保留特征提取部分，去掉分类器
        self.vgg_features = vgg.features.eval().to(device)
        
        # 冻结参数
        for param in self.vgg_features.parameters():
            param.requires_grad = False

        self.l1_loss = nn.L1Loss()

            
    def forward(self, x, y):
        """
        x, y: 输入图像，假设已归一化到[0,1]
        """
        # 处理灰度图输入
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        if y.shape[1] == 1:
            y = y.repeat(1, 3, 1, 1)

        # VGG的归一化处理
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1) #针对灰度图是否还需要归一化？
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        
        x = (x - mean) / std
        y = (y - mean) / std
        
        # 初始化损失
        loss = 0.0

        x = self.vgg_features(x)
        y = self.vgg_features(y)
    
        return self.l1_loss(x,y)

class VGGPerceptualLoss_layer(nn.Module): #chatgpt写的，分层计算loss
    def __init__(self):
        super(VGGPerceptualLoss_layer, self).__init__()
        # 加载预训练的VGG16（使用新API）
        #vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        vgg = models.vgg16(pretrained=False).to(device)
        vgg.load_state_dict(torch.load("/home/apulis-dev/userdata/The 4th manuscript/pretranin_model/vgg16-397923af.pth", map_location=device))

        # 提取特定层用于计算感知损失
        self.layer_names = ['3', '8', '15', '22']
        self.vgg_layers = nn.ModuleDict({
            name: nn.Sequential(*list(vgg.features.children())[:int(name)+1]) 
            for name in self.layer_names
        })
        
        # 冻结参数
        for layer in self.vgg_layers.values():
            for param in layer.parameters():
                param.requires_grad = False

        self.l1_loss = nn.L1Loss()
            
    def forward(self, x, y):
        """
        x, y: 输入图像，假设已归一化到[0,1]
        """
        # 处理灰度图输入
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        if y.shape[1] == 1:
            y = y.repeat(1, 3, 1, 1)
            
        # VGG的归一化处理
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        
        x = (x - mean) / std
        y = (y - mean) / std
        
        # 初始化损失
        loss = 0.0
        
        # 在多个层计算特征损失
        for name, layer in self.vgg_layers.items():
            x_feat = layer(x)
            y_feat = layer(y)
            loss += self.l1_loss(x_feat, y_feat)
            
        return loss





import torch
import torch.nn as nn
import clip

class CLIPPerceptualLoss(nn.Module): 
    def __init__(self):
        super(CLIPPerceptualLoss, self).__init__()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 加载预训练的CLIP模型
        self.clip_model, _ = clip.load('ViT-B/32', device)
        self.clip_model.eval()
        
        # 冻结参数
        for param in self.clip_model.parameters():
            param.requires_grad = False

        self.l1_loss = nn.L1Loss()
        self.device = device

    def forward(self, x, y):
        """
        x, y: 输入图像，假设已归一化到[0,1]
        """
        # 处理灰度图输入
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        if y.shape[1] == 1:
            y = y.repeat(1, 3, 1, 1)

        # CLIP的归一化处理
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=x.device).view(1, 3, 1, 1)
        
        x = (x - mean) / std
        y = (y - mean) / std
        
        # 调整尺寸到CLIP期望的224x224
        x = torch.nn.functional.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        y = torch.nn.functional.interpolate(y, size=(224, 224), mode='bilinear', align_corners=False)

        # 使用CLIP提取图像特征
        with torch.no_grad():
            x_features = self.clip_model.encode_image(x)
            y_features = self.clip_model.encode_image(y)
    
        return self.l1_loss(x_features, y_features),x_features,y_features