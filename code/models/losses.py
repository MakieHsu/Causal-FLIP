import torch
import torch.nn as nn
import torch.nn.functional as F
from math import exp
import torchvision.models as models

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
    return gauss/gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window

class SSIM(nn.Module):
    def __init__(self, window_size=11, size_average=True):
        super(SSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = create_window(window_size, self.channel)

    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()

        if channel == self.channel and self.window.data.type() == img1.data.type():
            window = self.window
        else:
            window = create_window(self.window_size, channel)

            if img1.is_cuda:
                window = window.cuda(img1.get_device())
            window = window.type_as(img1)

            self.window = window
            self.channel = channel

        return self._ssim(img1, img2, window, self.window_size, channel, self.size_average)

    def _ssim(self, img1, img2, window, window_size, channel, size_average=True):
        mu1 = F.conv2d(img1, window, padding=window_size//2, groups=channel)
        mu2 = F.conv2d(img2, window, padding=window_size//2, groups=channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1*mu2

        sigma1_sq = F.conv2d(img1*img1, window, padding=window_size//2, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(img2*img2, window, padding=window_size//2, groups=channel) - mu2_sq
        sigma12 = F.conv2d(img1*img2, window, padding=window_size//2, groups=channel) - mu1_mu2

        C1 = 0.01**2
        C2 = 0.03**2

        ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2))/((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))

        if size_average:
            return ssim_map.mean()
        else:
            return ssim_map.mean(1).mean(1).mean(1)

class VGGPerceptualLoss(nn.Module):
    def __init__(self, resize=True):
        super(VGGPerceptualLoss, self).__init__()
        blocks = []
        try:
            # Try loading pretrained weights
            vgg = models.vgg16(weights='IMAGENET1K_V1').features
        except:
            # Fallback or strict fail
            vgg = models.vgg16(pretrained=True).features

        blocks.append(vgg[:4].eval())
        blocks.append(vgg[4:9].eval())
        blocks.append(vgg[9:16].eval())
        blocks.append(vgg[16:23].eval())
        for bl in blocks:
            for p in bl.parameters():
                p.requires_grad = False
        self.blocks = nn.ModuleList(blocks)
        self.transform = torch.nn.functional.interpolate
        self.resize = resize
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, input, target):
        if input.shape[1] != 3:
            input = input.repeat(1, 3, 1, 1)
            target = target.repeat(1, 3, 1, 1)
        input = (input-self.mean) / self.std
        target = (target-self.mean) / self.std
        if self.resize:
            input = self.transform(input, mode='bilinear', size=(224, 224), align_corners=False)
            target = self.transform(target, mode='bilinear', size=(224, 224), align_corners=False)
        loss = 0.0
        x = input
        y = target
        for block in self.blocks:
            x = block(x)
            y = block(y)
            loss += F.l1_loss(x, y)
        return loss

class CLUB(nn.Module):
    """
    CLUB: Contrastive Log-ratio Upper Bound
    Estimates the upper bound of Mutual Information I(X; Y) to be minimized for disentanglement.
    """
    def __init__(self, x_dim, y_dim, hidden_size=256):
        super(CLUB, self).__init__()
        self.p_mu = nn.Sequential(
            nn.Linear(x_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, y_dim)
        )
        self.p_logvar = nn.Sequential(
            nn.Linear(x_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, y_dim),
            nn.Tanh()
        )

    def get_mu_logvar(self, x_samples):
        if x_samples.dim() > 2:
            x_samples = F.adaptive_avg_pool2d(x_samples, 1).flatten(1)
        mu = self.p_mu(x_samples)
        logvar = self.p_logvar(x_samples)
        return mu, logvar

    def loglikeli(self, x_samples, y_samples):
        if y_samples.dim() > 2:
            y_samples = F.adaptive_avg_pool2d(y_samples, 1).flatten(1)
        mu, logvar = self.get_mu_logvar(x_samples)
        return -0.5 * (logvar + (y_samples - mu)**2 / logvar.exp()).sum(dim=1)

    def forward(self, x_samples, y_samples):
        """
        Returns the CLUB MI bound (to minimize I(X;Y)).
        """
        if y_samples.dim() > 2:
            y_samples = F.adaptive_avg_pool2d(y_samples, 1).flatten(1)

        mu, logvar = self.get_mu_logvar(x_samples)

        # log q(y_i | x_i)
        positive = -0.5 * (logvar + (y_samples - mu)**2 / logvar.exp())
        positive = positive.sum(dim=1) # [B]

        # log q(y_j | x_i)
        # shape of mu: [B, D], shape of y: [B, D]
        mu_unsqueeze = mu.unsqueeze(1) # [B, 1, D]
        logvar_unsqueeze = logvar.unsqueeze(1) # [B, 1, D]
        y_unsqueeze = y_samples.unsqueeze(0) # [1, B, D]

        negative = -0.5 * (logvar_unsqueeze + (y_unsqueeze - mu_unsqueeze)**2 / logvar_unsqueeze.exp())
        negative = negative.sum(dim=2) # [B, B]

        return (positive.mean() - negative.mean())

    def learning_loss(self, x_samples, y_samples):
        """
        Loss to train the CLUB estimator network itself (maximize log-likelihood).
        """
        return -self.loglikeli(x_samples, y_samples).mean()
