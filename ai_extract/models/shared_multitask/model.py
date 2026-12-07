import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class RescaleTanh(nn.Module):
    def forward(self, x):
        return (x + 1) / 2

class SpectrumMultiTaskCNN(nn.Module):
    def extract_subprofiles(self, img, regions):
        profiles = []
        for start_frac, end_frac in regions:
            start_idx = int(start_frac * img.size(-1))
            end_idx = int(end_frac * img.size(-1))
            sub_img = img[:, self.profile_height_start:self.profile_height_end:self.profile_bin, start_idx:end_idx]
#            print(self.profile_height_start, self.profile_height_end, self.profile_bin, np.shape(sub_img))
            profile = sub_img.sum(dim=2).view(img.size(0), -1)
#            print(np.shape(profile))
            profile_mean, profile_std = profile.mean(), profile.std()
            if profile_std < 1e-6:
                profile_std = 1.0
            norm_profile = (profile - profile_mean) / profile_std
            profiles.append(norm_profile)
        return torch.cat(profiles, dim=1)

    def __init__(self, shared_dim=4, image_dim=4, out_dim=32):
        super(SpectrumMultiTaskCNN, self).__init__()
        pool_height = 5
        pool_width = 6
        self.cnn = nn.Sequential(
            nn.Conv2d(8, 4, kernel_size=(3, 7), padding=(1, 3)),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            
            nn.Conv2d(4, 8, kernel_size=(3, 7), padding=(1, 3)),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),

            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),

#            nn.Conv2d(32, 64, kernel_size=3, padding=1),
#            nn.BatchNorm2d(64),
#            nn.ReLU(),

            nn.AdaptiveAvgPool2d((pool_height, pool_width))
        )
        self.flatten = nn.Flatten()
        self.profile_height_start = 30
        self.profile_height_end = 130
        self.profile_bin = 2
        self.profile_regions = [(0.15, 0.25), (0.45, 0.55), (0.75, 0.85)]
        self.image_x = 1200
        self.image_y = 160
        
        dummy_input = torch.zeros(1, 8, self.image_y, self.image_x)
        cnn_output = self.cnn(dummy_input)
        cnn_dim = cnn_output.view(1, -1).shape[1]

        num_profile_bins = (self.profile_height_end - self.profile_height_start) // self.profile_bin
        profile_dim = len(self.profile_regions) * num_profile_bins

#        print(cnn_dim, profile_dim, out_dim)
        self.fc_base = nn.Sequential(
            nn.Linear(cnn_dim + 2 * profile_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(p=0.3)
        )
        self.feature_proj_center = nn.Linear(out_dim, out_dim)
        self.feature_proj_width = nn.Linear(out_dim, out_dim)
        self.feature_proj_trace = nn.Linear(out_dim, out_dim)
        self.feature_proj_background = nn.Linear(out_dim, out_dim)

        self.center_head_blue = nn.Sequential(
            nn.Linear(out_dim, 1), nn.Tanh(), RescaleTanh()
        )
        self.center_head_red = nn.Sequential(
            nn.Linear(out_dim, 1), nn.Tanh(), RescaleTanh()
        )

        self.trace_head_blue = nn.Sequential(
            nn.Linear(out_dim, 10), nn.Tanh(), RescaleTanh()
        )
        self.trace_head_red = nn.Sequential(
            nn.Linear(out_dim, 10), nn.Tanh(), RescaleTanh()
        )

        self.background_head = nn.Sequential(
            nn.Linear(out_dim, 4), nn.Tanh(), RescaleTanh()
        )
        self.width_head = nn.Sequential(
            nn.Linear(out_dim, 2), nn.Tanh(), RescaleTanh()
        )
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('tanh'))
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        batch_size = x.size(0)


        regions = self.profile_regions
#        print(np.shape(x))
        profile_blue = self.extract_subprofiles(x[:, 0, :, :], regions)  # blue = channels 0-3
        profile_red = self.extract_subprofiles(x[:, 4, :, :], regions)   # red = channels 4-7

        x = self.cnn(x)
        x = self.flatten(x)

        # Concatenate with profiles
        joint_features = torch.cat([x, profile_blue, profile_red], dim=1)  # [batch_size, N]
#        print(np.shape(x), np.shape(profile_blue), np.shape(profile_red))
#        print(np.shape(joint_features))
        x = self.fc_base(joint_features)            # → [batch_size, out_dim]

        x_center = self.feature_proj_center(x)
        x_width = self.feature_proj_width(x)
        x_trace = self.feature_proj_trace(x)
        x_background = self.feature_proj_background(x)

        center_blue = self.center_head_blue(x_center)
        center_red = self.center_head_red(x_center)

        trace_blue = self.trace_head_blue(x_trace)
        trace_red = self.trace_head_red(x_trace)

        background = self.background_head(x_background)
        width = self.width_head(x_width)

        return profile_blue, profile_red, center_blue, center_red, width, trace_blue, trace_red, background
