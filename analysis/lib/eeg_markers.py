import mne

import numpy as np

from nice.markers import (
    PowerSpectralDensity,
    PowerSpectralDensityEstimator,
    PowerSpectralDensitySummary,
    PermutationEntropy,
    KolmogorovComplexity,
    SymbolicMutualInformation,
)
from nice import Markers

from scipy.stats import trim_mean


def trim_mean90(a, axis=0):  # noqa
    return trim_mean(a, proportiontocut=0.05, axis=axis)


def entropy(a, axis=0):  # noqa
    return -np.nansum(a * np.log(a), axis=axis) / np.log(a.shape[axis])


def get_markers():
    """Helper function to define all markers"""
    psds_params = dict(n_fft=4096, n_overlap=400, n_jobs=1, nperseg=512)

    tmin = -5
    tmax = 0

    base_psd = PowerSpectralDensityEstimator(
        psd_method="welch",
        tmin=tmin,
        tmax=tmax,
        fmin=1.0,
        fmax=45.0,
        psd_params=psds_params,
        comment="default",
    )

    m_list = [
        PowerSpectralDensity(
            estimator=base_psd, fmin=1.0, fmax=4.0, normalize=False, comment="delta"
        ),
        PowerSpectralDensity(
            estimator=base_psd, fmin=1.0, fmax=4.0, normalize=True, comment="deltan"
        ),
        PowerSpectralDensity(
            estimator=base_psd, fmin=4.0, fmax=8.0, normalize=False, comment="theta"
        ),
        PowerSpectralDensity(
            estimator=base_psd, fmin=4.0, fmax=8.0, normalize=True, comment="thetan"
        ),
        PowerSpectralDensity(
            estimator=base_psd, fmin=8.0, fmax=12.0, normalize=False, comment="alpha"
        ),
        PowerSpectralDensity(
            estimator=base_psd, fmin=8.0, fmax=12.0, normalize=True, comment="alphan"
        ),
        PowerSpectralDensity(
            estimator=base_psd, fmin=12.0, fmax=30.0, normalize=False, comment="beta"
        ),
        PowerSpectralDensity(
            estimator=base_psd, fmin=12.0, fmax=30.0, normalize=True, comment="betan"
        ),
        PowerSpectralDensity(
            estimator=base_psd, fmin=30.0, fmax=45.0, normalize=False, comment="gamma"
        ),
        PowerSpectralDensity(
            estimator=base_psd, fmin=30.0, fmax=45.0, normalize=True, comment="gamman"
        ),
        PowerSpectralDensity(
            estimator=base_psd,
            fmin=1.0,
            fmax=45.0,
            normalize=True,
            comment="summary_se",
        ),
        PowerSpectralDensitySummary(
            estimator=base_psd,
            fmin=1.0,
            fmax=45.0,
            percentile=0.5,
            comment="summary_msf",
        ),
        PowerSpectralDensitySummary(
            estimator=base_psd,
            fmin=1.0,
            fmax=45.0,
            percentile=0.9,
            comment="summary_sef90",
        ),
        PowerSpectralDensitySummary(
            estimator=base_psd,
            fmin=1.0,
            fmax=45.0,
            percentile=0.95,
            comment="summary_sef95",
        ),
        PermutationEntropy(
            tmin=tmin,
            tmax=tmax,
            tau=32,
            backend="c",
            comment="delta",
        ),
        PermutationEntropy(
            tmin=tmin,
            tmax=tmax,
            tau=16,
            backend="c",
            comment="theta",
        ),
        PermutationEntropy(
            tmin=tmin,
            tmax=tmax,
            tau=8,
            backend="c",
            comment="alpha",
        ),
        PermutationEntropy(
            tmin=tmin,
            tmax=tmax,
            tau=4,
            backend="c",
            comment="beta",
        ),
        PermutationEntropy(
            tmin=tmin,
            tmax=tmax,
            tau=2,
            backend="c",
            comment="gamma",
        ),
        KolmogorovComplexity(
            tmin=tmin, tmax=tmax, backend="openmp", method_params={"nthreads": "auto"}
        ),
        # WSMI Theta (500/3/16 ~ <10.41 Hz)
        SymbolicMutualInformation(
            tmin=tmin,
            tmax=tmax,
            method="weighted",
            tau=16,
            backend="openmp",
            method_params={"nthreads": "auto"},
            comment="theta_weighted",
        ),
        # SMI Theta (500/3/16 ~ <10.41 Hz)
        SymbolicMutualInformation(
            tmin=tmin,
            tmax=tmax,
            method="default",
            tau=16,
            backend="openmp",
            method_params={"nthreads": "auto"},
            comment="theta",
        ),
        # WSMI Alpha (500/3/8 ~ <20.83 Hz)
        SymbolicMutualInformation(
            tmin=tmin,
            tmax=tmax,
            method="weighted",
            tau=8,
            backend="openmp",
            method_params={"nthreads": "auto"},
            comment="alpha_weighted",
        ),
        # SMI Alpha (500/3/8 ~ <20.83 Hz)
        SymbolicMutualInformation(
            tmin=tmin,
            tmax=tmax,
            method="default",
            tau=8,
            backend="openmp",
            method_params={"nthreads": "auto"},
            comment="alpha",
        ),
        # WSMI Alpha (500/3/32 ~ <5.2 Hz)
        SymbolicMutualInformation(
            tmin=tmin,
            tmax=tmax,
            method="weighted",
            tau=32,
            backend="openmp",
            method_params={"nthreads": "auto"},
            comment="delta_weighted",
        ),
        # SMI Alpha (500/3/32 ~ <5.2 Hz)
        SymbolicMutualInformation(
            tmin=tmin,
            tmax=tmax,
            method="default",
            tau=32,
            backend="openmp",
            method_params={"nthreads": "auto"},
            comment="delta",
        ),
    ]
    mc = Markers(m_list)

    return mc


def get_reductions():
    channels_fun = np.mean
    epochs_fun = trim_mean90
    reduction_params = {}

    reduction_params["PowerSpectralDensity"] = {
        "reduction_func": [
            {"axis": "frequency", "function": np.sum},
            {"axis": "channels", "function": channels_fun},
            {"axis": "epochs", "function": epochs_fun},
        ],
        "picks": {"epochs": None, "channels": None},
    }

    reduction_params["PowerSpectralDensity/summary_se"] = {
        "reduction_func": [
            {"axis": "frequency", "function": entropy},
            {"axis": "channels", "function": channels_fun},
            {"axis": "epochs", "function": np.mean},
        ],
        "picks": {"epochs": None, "channels": None},
    }

    reduction_params["PowerSpectralDensitySummary"] = {
        "reduction_func": [
            {"axis": "channels", "function": channels_fun},
            {"axis": "epochs", "function": epochs_fun},
        ],
        "picks": {"epochs": None, "channels": None},
    }

    reduction_params["PermutationEntropy"] = {
        "reduction_func": [
            {"axis": "channels", "function": channels_fun},
            {"axis": "epochs", "function": epochs_fun},
        ],
        "picks": {"epochs": None, "channels": None},
    }

    reduction_params["SymbolicMutualInformation"] = {
        "reduction_func": [
            {"axis": "channels_y", "function": np.median},
            {"axis": "channels", "function": channels_fun},
            {"axis": "epochs", "function": epochs_fun},
        ],
        "picks": {"epochs": None, "channels_y": None, "channels": None},
    }

    reduction_params["KolmogorovComplexity"] = {
        "reduction_func": [
            {"axis": "channels", "function": channels_fun},
            {"axis": "epochs", "function": epochs_fun},
        ],
        "picks": {"epochs": None, "channels": None},
    }

    return reduction_params
