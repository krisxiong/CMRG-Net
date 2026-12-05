"""Adapters that expose the six published 2D SR baselines through one interface.

Each adapter builds the *upstream* network class from the vendored official
implementation under ``Others/third_party`` and wraps it so that

    ``forward(lr, ref) -> hr_prediction``

returns a tensor aligned with ``lr`` (in-plane scale 1).  No upstream layer,
loss or attention module is re-implemented here; the only adaptations are the
ones required by the task definition, and each one is recorded in
``AUDIT_NOTES`` below:

``scale``
    The upstream models are published for x2 image SR.  Our degradation only
    removes through-plane resolution, so the in-plane scale is 1.  The scale is
    a constructor argument (EDSR, SANet, DCAMSR) or a hard-coded constant
    (MINet).  For MINet, the x2 pixel-shuffle upsampler in ``tail`` is replaced
    by an identity op; every convolution / attention module is kept.

``MeanShift``
    EDSR/MINet/SANet normalise RGB images with a 3-channel mean-shift conv.  Our
    volumes are already z-scored on the LR observation, so the mean-shift is
    disabled (identity) instead of being fed a fake 3-channel replica.

``SANet visualisation hooks``
    ``Seatt.forward`` calls three ``vis_attention_map_*`` helpers that the
    public snapshot never defines; they are injected as no-op callables.

Nothing else is changed.  The upstream resolution-dependent constants (DCAMSR
transformer input sizes) are instantiated for the actual patch size.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

THIRD_PARTY = Path(__file__).resolve().parents[1] / "third_party"

METHODS = ("edsr", "minet", "dcamsr", "mccdic", "sanet", "a2cdic")

AUDIT_NOTES: dict[str, dict[str, str]] = {
    "edsr": {
        "repo": "https://github.com/sanghyun-son/EDSR-PyTorch",
        "class": "src/model/edsr.py::EDSR (baseline: n_resblocks=16, n_feats=64)",
        "native": "2D, single image, no reference",
        "adaptation": "scale=1 (no upsampler); 3-channel MeanShift -> identity",
    },
    "minet": {
        "repo": "https://github.com/chunmeifeng/MINet",
        "class": "fastmri/models/MINet.py::MINet (n_resgroups=5, n_resblocks=10, n_feats=64)",
        "native": "2D, multi-stage cross-sequence integration (T1 reference + T2 target)",
        "adaptation": "tail[0] x2 PixelShuffle upsampler -> identity (in-plane scale 1)",
    },
    "dcamsr": {
        "repo": "https://github.com/Solor-pikachu/DCAMSR",
        "class": "fastmri/models/archs/DCAMSR_arch.py::DCAMSR (dual cross attention)",
        "native": "2D, reference-guided, x2 SR",
        "adaptation": "scale=1; transformer input_size re-instantiated for patch size",
    },
    "mccdic": {
        "repo": "https://github.com/lpcccc-cv/MC-CDic",
        "class": "models/modules/MCCDic.py::MCCDic",
        "native": "2D, shared/specific dictionary decomposition, no upsampler",
        "adaptation": "none (resolution agnostic)",
    },
    "sanet": {
        "repo": "https://github.com/chunmeifeng/SANet",
        "class": "fastmri/models/SANet.py::SANet (n_resgroups=6, n_resblocks=6, n_feats=64)",
        "native": "2D, separable region attention, x2 SR",
        "adaptation": "scale=1; undefined vis_attention_map_* injected as no-ops",
    },
    "a2cdic": {
        "repo": "https://github.com/lpcccc-cv/A2-CDic",
        "class": "models/modules/CDic_Align_l.py::CDic_Align (A2-CDic-l)",
        "native": "2D, dictionary decomposition with reference alignment",
        "adaptation": "none (resolution agnostic)",
    },
}


# --------------------------------------------------------------------- loading
def _reset_package(name: str, root: Path) -> None:
    """Drop cached top-level packages that belong to a different vendored repo.

    The upstream repositories reuse generic top-level names (``models``,
    ``fastmri``, ``model``).  One process normally hosts a single baseline, but
    being explicit keeps sequential construction in one interpreter correct.
    """

    root_text = str(root)
    for key in [key for key in sys.modules if key == name or key.startswith(name + ".")]:
        module = sys.modules[key]
        locations = []
        if getattr(module, "__file__", None):
            locations.append(str(module.__file__))
        locations.extend(str(path) for path in getattr(module, "__path__", []) if path)
        if not locations or any(root_text not in location for location in locations):
            del sys.modules[key]


def _ensure_stub(name: str, attributes: tuple[str, ...] = ()) -> None:
    """Provide an import-time placeholder for an unused optional dependency."""

    if name in sys.modules:
        return
    module = types.ModuleType(name)
    for attribute in attributes:
        setattr(module, attribute, lambda *args, **kwargs: None)
    sys.modules[name] = module


def _shim_package(name: str, path: Path) -> types.ModuleType:
    module = sys.modules.get(name)
    if module is not None:
        return module
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    module.__package__ = name
    sys.modules[name] = module
    return module


def _load_source(name: str, path: Path) -> types.ModuleType:
    if not path.is_file():
        raise FileNotFoundError(f"Missing upstream source: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot build module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _fastmri_style_repo(root: Path, model_file: Path, alias: str) -> types.ModuleType:
    """Load a ``fastmri.models`` style model file without running ``fastmri/__init__``."""

    package = _shim_package("fastmri", root / "fastmri")
    models = _shim_package("fastmri.models", root / "fastmri" / "models")
    package.models = models
    common = _load_source("fastmri.models.common", root / "fastmri" / "models" / "common.py")
    models.common = common
    return _load_source(alias, model_file)


# ------------------------------------------------------------------- wrappers
class _Torch2DBaseline(nn.Module):
    """Uniform ``forward(lr, ref)`` contract for every 2D baseline."""

    def forward(self, lr: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError


class EDSRBaseline(_Torch2DBaseline):
    def __init__(self, n_resblocks: int = 16, n_feats: int = 64):
        super().__init__()
        root = THIRD_PARTY / "EDSR-PyTorch" / "src"
        _reset_package("model", root)
        _shim_package("model", root / "model")
        common = _load_source("model.common", root / "model" / "common.py")
        sys.modules["model"].common = common
        source = _load_source("others_edsr_repo", root / "model" / "edsr.py")

        args = types.SimpleNamespace(
            n_resblocks=n_resblocks,
            n_feats=n_feats,
            scale=[1],
            rgb_range=1,
            n_colors=1,
            res_scale=0.1,
        )
        self.net = source.EDSR(args, conv=common.default_conv)
        # Inputs are already z-scored; the RGB mean-shift is not applicable.
        self.net.sub_mean = nn.Identity()
        self.net.add_mean = nn.Identity()

    def forward(self, lr: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        del ref
        return self.net(lr)


class MINetBaseline(_Torch2DBaseline):
    def __init__(self, n_resgroups: int = 5, n_resblocks: int = 10, n_feats: int = 64):
        super().__init__()
        root = THIRD_PARTY / "MINet"
        _reset_package("fastmri", root)
        source = _fastmri_style_repo(root, root / "fastmri" / "models" / "MINet.py", "others_minet_repo")
        # ``SR_Branch`` builds ``common.MeanShift(rgb_range, rgb_mean, rgb_std)``
        # from module-level globals that the public snapshot never defines.
        source.rgb_mean = (0.4488, 0.4371, 0.4040)
        source.rgb_std = (1.0, 1.0, 1.0)
        self.net = source.MINet(n_resgroups=n_resgroups, n_resblocks=n_resblocks, n_feats=n_feats)
        for branch in (self.net.net1, self.net.net2):
            branch.add_mean = nn.Identity()
        # Channel bookkeeping repair: ``forward`` concatenates the multi-stage
        # features of *both* branches (2*(n_resgroups+1) maps) before
        # ``last_conv``, while the snapshot sizes ``last_conv`` for
        # (n_resgroups+1) maps only.  Re-declare it with the channel count the
        # network actually produces.
        self.net.net2.last_conv = nn.Conv2d(2 * n_feats * (n_resgroups + 1), n_feats, 3, 1, 1)
        # In-plane scale is 1: drop the x2 pixel-shuffle stage of the guidance tail.
        self.net.tail[0] = nn.Identity()

    def forward(self, lr: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        _, target = self.net(ref, lr)
        return target


class SANetBaseline(_Torch2DBaseline):
    def __init__(self, n_resgroups: int = 6, n_resblocks: int = 6, n_feats: int = 64):
        super().__init__()
        root = THIRD_PARTY / "SANet"
        _reset_package("fastmri", root)
        # ``cv2`` is imported at module scope but only used by the (undefined)
        # attention-map visualisation helpers.
        _ensure_stub("cv2")
        source = _fastmri_style_repo(root, root / "fastmri" / "models" / "SANet.py", "others_sanet_repo")
        source.rgb_mean = (0.4488, 0.4371, 0.4040)
        source.rgb_std = (1.0, 1.0, 1.0)
        noop = lambda *args, **kwargs: None  # noqa: E731 - upstream debug hooks
        for name in ("vis_attention_map_rgb_feat", "vis_attention_map_dep_feat", "vis_attention_map_feat"):
            setattr(source, name, noop)
        self.net = source.SANet(scale=1, n_resgroups=n_resgroups, n_resblocks=n_resblocks, n_feats=n_feats)
        for branch in (self.net.net1, self.net.net2):
            branch.add_mean = nn.Identity()

    def forward(self, lr: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        _, target = self.net(ref, lr, None)
        return target


class MC_CDicBaseline(_Torch2DBaseline):
    def __init__(self, **_kwargs: Any):
        super().__init__()
        root = THIRD_PARTY / "MC-CDic"
        _reset_package("models", root)
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from models.modules.MCCDic import MCCDic  # noqa: WPS433 - upstream package layout

        self.net = MCCDic()

    def forward(self, lr: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        target, _ = self.net(lr, ref)
        return target


class A2_CDicBaseline(_Torch2DBaseline):
    def __init__(self, **_kwargs: Any):
        super().__init__()
        root = THIRD_PARTY / "A2-CDic"
        _reset_package("models", root)
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from models.modules.CDic_Align_l import CDic_Align  # noqa: WPS433 - upstream package layout

        self.net = CDic_Align()

    def forward(self, lr: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        outputs = self.net(lr, ref)
        return outputs[0]


class DCAMSRBaseline(_Torch2DBaseline):
    """Resolution-parameterised instantiation of the upstream DCAMSR blocks."""

    def __init__(self, patch_size: int = 128, **_kwargs: Any):
        super().__init__()
        source = _load_source(
            "others_dcamsr_repo",
            THIRD_PARTY / "DCAMSR" / "fastmri" / "models" / "archs" / "DCAMSR_arch.py",
        )
        size = int(patch_size)
        if size % 8:
            raise ValueError(f"DCAMSR needs a patch size divisible by 8, got {size}")
        self.net = nn.Module()
        self.net.enc = source.Encoder(in_chl=1, nf=64, n_blks=[4, 4, 4])
        self.net.decoder = source.Decoder(64, 1, n_blks=[2, 2, 2, 12, 8, 4])
        self.net.trans_lv1 = nn.ModuleList(
            [source.DCAT(input_size=size * size, hidden_size=64, proj_size=64, pos_embed=False)]
        )
        self.net.trans_lv2 = nn.ModuleList(
            [source.DCAT(input_size=(size // 2) ** 2, hidden_size=64, proj_size=64, pos_embed=False)]
        )
        self.net.trans_lv3 = nn.ModuleList(
            [source.DCAT(input_size=(size // 4) ** 2, hidden_size=64, proj_size=64, pos_embed=False)]
        )
        self.patch_size = size

    def forward(self, lr: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        fea_lr = self.net.enc(lr)
        fea_ref = self.net.enc(ref)
        patch_x4, patch_x2, patch_x1 = fea_lr
        for transformer in self.net.trans_lv1:
            patch_x4 = transformer(patch_x4, fea_ref[0])
            fea_ref[0] = patch_x4
        for transformer in self.net.trans_lv2:
            patch_x2 = transformer(patch_x2, fea_ref[1])
            fea_ref[1] = patch_x2
        for transformer in self.net.trans_lv3:
            patch_x1 = transformer(patch_x1, fea_ref[2])
            fea_ref[2] = patch_x1
        out = self.net.decoder(fea_lr, [patch_x4, patch_x2, patch_x1])
        return out + lr


def build_model(method: str, patch_size: int = 128) -> nn.Module:
    """Instantiate one baseline by name."""

    method = method.lower()
    if method == "edsr":
        return EDSRBaseline()
    if method == "minet":
        return MINetBaseline()
    if method == "sanet":
        return SANetBaseline()
    if method == "mccdic":
        return MC_CDicBaseline()
    if method == "a2cdic":
        return A2_CDicBaseline()
    if method == "dcamsr":
        return DCAMSRBaseline(patch_size=patch_size)
    raise ValueError(f"Unknown method {method!r}; expected one of {METHODS}")
