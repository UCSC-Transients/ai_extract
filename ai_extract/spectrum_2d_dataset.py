"""
Canonical 2D spectrograph image dataset (blue + red arms, derived channels).

Used by Stage 1/3 training and evaluations. Prefer importing from this module
instead of duplicating logic under models/*/spectrum_dataset.py.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd
import torch
from astropy.io import fits
from scipy.ndimage import median_filter, sobel
from torch.utils.data import Dataset

from ai_extract.utils.flat_profile import column_sky_subtract
from ai_extract.utils.paths import resolve_data_path


class Spectrum2DDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        root_dir: str,
        return_blue_red_and_truth: bool = False,
        diagnostic_dir: Optional[str] = None,
        truth_center_column: Optional[str] = None,
    ):
        """
        Parameters
        ----------
        csv_path : str
            CSV with at least blue_image, red_image; optionally blue_truth, red_truth.
        root_dir : str
            Directory containing FITS and truth files (paths in CSV are relative to this).
        return_blue_red_and_truth : bool
            If True, append 1D truth flux tensors when blue_truth/red_truth columns exist.
        diagnostic_dir : str or None
            If set, write intermediate FITS maps for debugging.
        truth_center_column : str or None
            If set, append a scalar center tensor from this column as the last return value
            (Stage 3 supervision). When False / None and return_blue_red_and_truth, returns
            the 6-tuple without center; when not return_blue_red_and_truth, returns (blue, red)
            or (blue, red, center) if truth_center_column is set.
        """
        self.root_dir = root_dir
        self.labels = pd.read_csv(csv_path)
        self.return_blue_red_and_truth = return_blue_red_and_truth
        self.diagnostic_dir = diagnostic_dir
        self.truth_center_column = truth_center_column

    def __len__(self):
        return len(self.labels)

    def load_fits(self, filename):
        path = resolve_data_path(self.root_dir, filename)
        return fits.getdata(path).astype(np.float32)

    def compute_edge_map(self, img):
        dx = sobel(img, axis=1)
        dy = sobel(img, axis=0)
        return np.hypot(dx, dy)

    def compute_spatial_profile_map(self, img):
        profile = np.sum(img, axis=1, keepdims=True)
        profile = (profile - np.median(profile)) / (np.std(profile) + 1e-6)
        return np.tile(profile, (1, img.shape[1]))

    def compute_second_order_edge(self, edge_map):
        dx2 = sobel(edge_map, axis=1)
        dy2 = sobel(edge_map, axis=0)
        return np.hypot(dx2, dy2)

    def compute_smoothed_image(self, img, size=5):
        return median_filter(img, size=size)

    def normalize(self, img):
        return img - np.median(img)

    def normalize_stack(self, img_stack):
        norm_stack = []
        for channel in img_stack:
            norm_channel = (channel - np.median(channel)) / (np.std(channel) + 1e-6)
            norm_stack.append(norm_channel)
        return np.stack(norm_stack, axis=0)

    def __getitem__(self, idx):
        row = self.labels.iloc[idx]

        center_val = None
        if self.truth_center_column is not None:
            center_val = torch.tensor(float(row[self.truth_center_column]), dtype=torch.float32)

        blue_img = self.load_fits(row["blue_image"])
        red_img = self.load_fits(row["red_image"])

        blue_edge = self.compute_edge_map(blue_img)
        red_edge = self.compute_edge_map(red_img)
        blue_edge2 = self.compute_second_order_edge(blue_edge)
        red_edge2 = self.compute_second_order_edge(red_edge)
        blue_profile = self.compute_spatial_profile_map(blue_img)
        red_profile = self.compute_spatial_profile_map(red_img)
        blue_smooth = self.compute_smoothed_image(blue_img)
        red_smooth = self.compute_smoothed_image(red_img)
        blue_profile_1d = np.sum(blue_img, axis=1).astype(np.float32)
        red_profile_1d = np.sum(red_img, axis=1).astype(np.float32)

        if self.diagnostic_dir:
            basename = os.path.splitext(os.path.basename(row["blue_image"]))[0]

            def save_fits(data, name):
                fits.writeto(
                    os.path.join(self.diagnostic_dir, f"{basename}_{name}.fits"),
                    data,
                    overwrite=True,
                )

            save_fits(blue_img, "blue_orig")
            save_fits(blue_edge, "blue_edge")
            save_fits(blue_edge2, "blue_edge2")
            save_fits(blue_profile, "blue_profile")
            save_fits(blue_smooth, "blue_smooth")
            save_fits(red_img, "red_orig")
            save_fits(red_edge, "red_edge")
            save_fits(red_edge2, "red_edge2")
            save_fits(red_profile, "red_profile")
            save_fits(red_smooth, "red_smooth")

        blue_sci = column_sky_subtract(blue_img.astype(np.float64))
        red_sci = column_sky_subtract(red_img.astype(np.float64))
        blue_stack = np.stack([blue_sci, blue_edge, blue_edge2, blue_smooth], axis=0)
        red_stack = np.stack([red_sci, red_edge, red_edge2, red_smooth], axis=0)

        blue_tensor = torch.tensor(self.normalize(blue_stack), dtype=torch.float32)
        red_tensor = torch.tensor(self.normalize(red_stack), dtype=torch.float32)

        if self.return_blue_red_and_truth:
            blue_wave_flux = np.loadtxt(resolve_data_path(self.root_dir, row["blue_truth"]))
            red_wave_flux = np.loadtxt(resolve_data_path(self.root_dir, row["red_truth"]))
            blue_truth = torch.from_numpy(blue_wave_flux[:, 1].astype(np.float32))
            red_truth = torch.from_numpy(red_wave_flux[:, 1].astype(np.float32))
            out = (
                blue_tensor,
                red_tensor,
                torch.tensor(blue_profile_1d),
                torch.tensor(red_profile_1d),
                blue_truth.clone().detach(),
                red_truth.clone().detach(),
            )
            if center_val is not None:
                out = out + (center_val,)
            return out

        if center_val is not None:
            return blue_tensor, red_tensor, center_val
        return blue_tensor, red_tensor
