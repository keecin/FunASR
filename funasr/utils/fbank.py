# Copyright (c) community contributors.
# A minimal fbank backend that lets FunASR run without torchaudio.
#
# torchaudio has no wheel matching the torch build on Ascend NPU (aarch64)
# servers, where torch is a Huawei-forked nightly (e.g. 2.14.0a0) whose version
# number is out of step with upstream PyTorch releases. This module forwards to
# torchaudio.compliance.kaldi.fbank when torchaudio is present and otherwise
# falls back to kaldi-native-fbank -- a standalone C++ Kaldi fbank
# implementation with no torch dependency that ships manylinux aarch64 wheels.
#
# torchaudio.compliance.kaldi.fbank is only used on the CPU for feature
# extraction. The fallback mirrors its signature so call sites only need to
# change a single import line:
#
#     from funasr.utils import fbank as kaldi
#
# Not a full drop-in: the fallback supports single-channel waveforms and the
# FbankOptions exposed by kaldi-native-fbank. torchaudio-only options such as
# ``subtract_mean``, ``min_duration``, VTLN warping or an explicit
# ``blackman_coeff`` are rejected with a clear error rather than silently
# ignored, and multi-channel waveforms without an explicit ``channel`` are
# rejected (kaldi-native-fbank is single-channel).
import os
import math
import torch
import numpy as np

try:
    import torchaudio.compliance.kaldi as _torchaudio_kaldi

    _HAS_TORCHAUDIO = True
except Exception:  # noqa: BLE001 -- torchaudio is optional here
    _HAS_TORCHAUDIO = False

_knf = None
if not _HAS_TORCHAUDIO:
    try:
        import kaldi_native_fbank as _knf
    except Exception:  # noqa: BLE001 -- reported lazily on first use
        _knf = None


def _knf_missing_error():
    return ImportError(
        "torchaudio is not installed and neither is the kaldi-native-fbank "
        "fallback backend. FunASR needs one fbank backend for feature "
        "extraction. Install either torchaudio (matching your torch version) "
        "or kaldi-native-fbank, e.g. `pip install kaldi-native-fbank` (or "
        "`pip install funasr[knf]`)."
    )


def _fbank_knf(
    waveform: torch.Tensor,
    blackman_coeff: float = 0.42,
    channel: int = -1,
    dither: float = 0.0,
    energy_floor: float = 1.0,
    frame_length: float = 25.0,
    frame_shift: float = 10.0,
    high_freq: float = 0.0,
    htk_compat: bool = False,
    low_freq: float = 20.0,
    min_duration: float = 0.0,
    num_mel_bins: int = 23,
    preemphasis_coefficient: float = 0.97,
    raw_energy: bool = True,
    remove_dc_offset: bool = True,
    round_to_power_of_two: bool = True,
    sample_frequency: float = 16000.0,
    snip_edges: bool = True,
    subtract_mean: bool = False,
    use_energy: bool = False,
    use_log_fbank: bool = True,
    use_power: bool = True,
    vtln_high: float = -500.0,
    vtln_low: float = 100.0,
    vtln_warp: float = 1.0,
    window_type: str = "povey",
) -> torch.Tensor:
    """kaldi-native-fbank implementation of ``torchaudio.compliance.kaldi.fbank``."""
    if _knf is None:
        raise _knf_missing_error()

    # torchaudio options the kaldi-native-fbank fallback does not implement.
    # Reject them explicitly instead of silently dropping them.
    unsupported = {}
    if blackman_coeff != 0.42:
        unsupported["blackman_coeff"] = blackman_coeff
    if min_duration != 0.0:
        unsupported["min_duration"] = min_duration
    if subtract_mean:
        unsupported["subtract_mean"] = subtract_mean
    if vtln_warp != 1.0:
        unsupported["vtln_warp"] = vtln_warp
    if vtln_low != 100.0:
        unsupported["vtln_low"] = vtln_low
    if vtln_high != -500.0:
        unsupported["vtln_high"] = vtln_high
    if unsupported:
        raise NotImplementedError(
            "The kaldi-native-fbank fallback does not support these "
            f"torchaudio fbank options: {sorted(unsupported)}. Install "
            "torchaudio to use them, or drop these options."
        )

    # Channel / waveform-shape handling, mirroring torchaudio semantics for the
    # single-channel case kaldi-native-fbank supports.
    if waveform.dim() == 2:
        if channel >= 0:
            waveform = waveform[channel]
        elif waveform.size(0) == 1:
            waveform = waveform[0]
        else:
            raise NotImplementedError(
                "The kaldi-native-fbank fallback extracts features from a "
                "single channel only. Pass `channel` to select one channel, or "
                "reduce the waveform to mono before calling fbank()."
            )
    elif waveform.dim() == 1:
        if channel > 0:
            raise ValueError(
                f"Invalid channel {channel} for a 1-D waveform; use channel=-1 or 0."
            )
    else:
        raise ValueError("waveform must be a 1-D or 2-D tensor")

    opts = _knf.FbankOptions()
    opts.frame_opts.samp_freq = float(sample_frequency)
    opts.frame_opts.frame_length_ms = float(frame_length)
    opts.frame_opts.frame_shift_ms = float(frame_shift)
    opts.frame_opts.dither = float(dither)
    opts.frame_opts.snip_edges = bool(snip_edges)
    opts.frame_opts.window_type = str(window_type)
    opts.frame_opts.preemph_coeff = float(preemphasis_coefficient)
    opts.frame_opts.remove_dc_offset = bool(remove_dc_offset)
    opts.frame_opts.round_to_power_of_two = bool(round_to_power_of_two)
    opts.mel_opts.num_bins = int(num_mel_bins)
    opts.mel_opts.low_freq = float(low_freq)
    opts.mel_opts.high_freq = float(high_freq)
    opts.energy_floor = float(energy_floor)
    opts.raw_energy = bool(raw_energy)
    opts.use_energy = bool(use_energy)
    opts.use_log_fbank = bool(use_log_fbank)
    opts.use_power = bool(use_power)
    opts.htk_compat = bool(htk_compat)

    fb = _knf.OnlineFbank(opts)
    wav = waveform.detach().cpu().numpy().reshape(-1).astype(np.float32)
    fb.accept_waveform(int(sample_frequency), wav)
    fb.input_finished()
    n = fb.num_frames_ready
    if n == 0:
        return torch.zeros((0, int(num_mel_bins)), dtype=torch.float32)
    frames = np.stack([fb.get_frame(i) for i in range(n)])
    return torch.from_numpy(frames)


def _torch_feature_window(window_type, window_size, blackman_coeff, device, dtype):
    if window_type == "povey":
        return torch.hann_window(window_size, periodic=False, device=device, dtype=dtype).pow(0.85)
    if window_type == "hanning":
        return torch.hann_window(window_size, periodic=False, device=device, dtype=dtype)
    if window_type == "hamming":
        return torch.hamming_window(window_size, periodic=False, alpha=0.54, beta=0.46, device=device, dtype=dtype)
    if window_type == "rectangular":
        return torch.ones(window_size, device=device, dtype=dtype)
    if window_type == "blackman":
        a = 2 * math.pi / (window_size - 1)
        x = torch.arange(window_size, device=device, dtype=dtype)
        return (blackman_coeff - 0.5 * torch.cos(a * x) + (0.5 - blackman_coeff) * torch.cos(2 * a * x)).to(dtype)
    raise NotImplementedError("torch fbank backend: unsupported window_type " + str(window_type))


def _torch_mel_banks(num_bins, padded_window_size, sample_freq, low_freq, high_freq, device, dtype):
    num_fft_bins = padded_window_size // 2
    nyquist = 0.5 * sample_freq
    if high_freq <= 0.0:
        high_freq += nyquist
    fft_bin_width = sample_freq / padded_window_size
    mel_low = 1127.0 * math.log(1.0 + low_freq / 700.0)
    mel_high = 1127.0 * math.log(1.0 + high_freq / 700.0)
    delta = (mel_high - mel_low) / (num_bins + 1)
    b = torch.arange(num_bins, device=device, dtype=torch.float32).unsqueeze(1)
    left = mel_low + b * delta
    center = mel_low + (b + 1.0) * delta
    right = mel_low + (b + 2.0) * delta
    mel = 1127.0 * (1.0 + (fft_bin_width * torch.arange(num_fft_bins, device=device, dtype=torch.float32)) / 700.0).log()
    mel = mel.unsqueeze(0)
    up = (mel - left) / (center - left)
    down = (right - mel) / (right - center)
    return torch.clamp(torch.minimum(up, down), min=0.0).to(dtype)


def _fbank_torch(
    waveform: torch.Tensor,
    blackman_coeff: float = 0.42,
    channel: int = -1,
    dither: float = 0.0,
    energy_floor: float = 1.0,
    frame_length: float = 25.0,
    frame_shift: float = 10.0,
    high_freq: float = 0.0,
    htk_compat: bool = False,
    low_freq: float = 20.0,
    min_duration: float = 0.0,
    num_mel_bins: int = 23,
    preemphasis_coefficient: float = 0.97,
    raw_energy: bool = True,
    remove_dc_offset: bool = True,
    round_to_power_of_two: bool = True,
    sample_frequency: float = 16000.0,
    snip_edges: bool = True,
    subtract_mean: bool = False,
    use_energy: bool = False,
    use_log_fbank: bool = True,
    use_power: bool = True,
    vtln_high: float = -500.0,
    vtln_low: float = 100.0,
    vtln_warp: float = 1.0,
    window_type: str = "povey",
) -> torch.Tensor:
    """Pure-torch Kaldi-compatible fbank that runs on the input tensor's device.

    Mirrors ``torchaudio.compliance.kaldi.fbank`` for the common (default)
    options but replaces ``fft.abs()`` with ``real^2 + imag^2`` so it runs on
    accelerators (e.g. Ascend NPU via torch_npu) that lack complex-abs. Only
    default single-channel options are supported; other options raise so callers
    can fall back to torchaudio / kaldi-native-fbank.
    """
    if subtract_mean or use_energy or min_duration != 0.0 or vtln_warp != 1.0 or channel not in (-1, 0):
        raise NotImplementedError(
            "torch fbank backend supports default single-channel options only "
            "(subtract_mean/use_energy/min_duration/vtln/channel not supported)."
        )
    device = waveform.device
    dtype = waveform.dtype
    w = waveform
    if w.dim() == 2:
        if channel >= 0:
            w = w[channel]
        elif w.size(0) == 1:
            w = w[0]
        else:
            raise NotImplementedError("torch fbank backend supports single-channel waveform only.")
    elif w.dim() != 1:
        raise ValueError("waveform must be a 1-D or 2-D tensor")

    window_shift = int(sample_frequency * frame_shift * 0.001)
    window_size = int(sample_frequency * frame_length * 0.001)
    if round_to_power_of_two:
        padded = 1 << int(math.ceil(math.log2(window_size)))
    else:
        padded = window_size

    num_samples = w.numel()
    if snip_edges:
        if num_samples < window_size:
            return torch.zeros((0, int(num_mel_bins)), device=device, dtype=dtype)
        m = 1 + (num_samples - window_size) // window_shift
        frames = w.as_strided((m, window_size), (window_shift * w.stride(0), w.stride(0)))
    else:
        raise NotImplementedError("torch fbank backend currently supports snip_edges=True only.")

    if dither != 0.0:
        frames = frames + torch.randn(frames.shape, device=device, dtype=dtype) * dither
    if remove_dc_offset:
        frames = frames - frames.mean(dim=1, keepdim=True)
    if preemphasis_coefficient != 0.0:
        pad = torch.nn.functional.pad(frames.unsqueeze(0), (1, 0), mode="replicate").squeeze(0)
        frames = frames - preemphasis_coefficient * pad[:, :-1]
    win = _torch_feature_window(window_type, window_size, blackman_coeff, device, frames.dtype).unsqueeze(0)
    frames = frames * win
    if padded != window_size:
        frames = torch.nn.functional.pad(frames.unsqueeze(0), (0, padded - window_size)).squeeze(0)

    fft = torch.fft.rfft(frames)  # complex -> avoid abs()
    spec = fft.real.pow(2.0) + fft.imag.pow(2.0)
    if not use_power:
        spec = spec.sqrt()

    mel_banks = _torch_mel_banks(int(num_mel_bins), padded, sample_frequency, low_freq, high_freq, device, frames.dtype)
    mel_banks = torch.nn.functional.pad(mel_banks, (0, 1), mode="constant", value=0)
    mel = torch.mm(spec, mel_banks.t())
    if use_log_fbank:
        eps = torch.finfo(frames.dtype).eps
        mel = torch.max(mel, torch.tensor(eps, device=device, dtype=frames.dtype)).log()
    return mel


def fbank(waveform: torch.Tensor, **kwargs) -> torch.Tensor:
    """Drop-in replacement for :func:`torchaudio.compliance.kaldi.fbank`.

    Backend priority: ``FUNASR_FBANK_BACKEND`` env ("torch" -> pure torch /
    device-aware, NPU-friendly; "knf" -> kaldi-native-fbank; default: torchaudio
    if installed else kaldi-native-fbank).

    Note on ``FUNASR_FBANK_BACKEND=torch``: it is a **global** switch applied to
    every caller (including speaker/other frontends). The pure-torch backend
    implements the default single-channel Kaldi options only; it raises
    ``NotImplementedError`` for ``use_energy``, ``subtract_mean``,
    ``snip_edges=False``, VTLN, multi-channel input, or non-default
    ``min_duration``/``blackman_coeff``. Use the default backend for models that
    rely on those options.
    """
    backend = os.environ.get("FUNASR_FBANK_BACKEND", "").strip().lower()
    if backend in ("torch", "npu", "torch_npu"):
        return _fbank_torch(waveform, **kwargs)
    if backend in ("knf", "kaldi_native_fbank"):
        return _fbank_knf(waveform, **kwargs)
    if _HAS_TORCHAUDIO:
        return _torchaudio_kaldi.fbank(waveform, **kwargs)
    return _fbank_knf(waveform, **kwargs)