import sys
from pathlib import Path

import torch
import wandb

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
_STYLEGAN_MARK = "stylegan2-ada-pytorch"


def _prefer_project_metrics() -> None:
    """Ensure ``import metrics.*`` resolves to this repo, not StyleGAN2-ADA.

    ``stylegan2-ada-pytorch`` ships a regular ``metrics`` package. When that
    directory is earlier on ``sys.path`` (or already cached in ``sys.modules``),
    imports such as ``metrics.distance_metrics`` / ``metrics.accuracy`` fail.
    """
    # Temporarily drop StyleGAN from path while resolving project metrics.
    stylegan_paths = [
        path
        for path in sys.path
        if _STYLEGAN_MARK in path.replace("\\", "/")
    ]
    for path in stylegan_paths:
        sys.path.remove(path)

    if _PROJECT_ROOT in sys.path:
        sys.path.remove(_PROJECT_ROOT)
    sys.path.insert(0, _PROJECT_ROOT)

    metrics_mod = sys.modules.get("metrics")
    metrics_file = getattr(metrics_mod, "__file__", "") or ""
    if _STYLEGAN_MARK in metrics_file.replace("\\", "/"):
        for key in [
            name
            for name in list(sys.modules)
            if name == "metrics" or name.startswith("metrics.")
        ]:
            del sys.modules[key]

    return stylegan_paths


_stylegan_paths = _prefer_project_metrics()

from metrics.distance_metrics import DistanceEvaluation
from models.classifier import Classifier
from utils.training_config_parser import TrainingConfigParser

# Restore StyleGAN paths (after project metrics is already cached).
for _path in _stylegan_paths:
    if _path not in sys.path:
        sys.path.append(_path)


def load_model(run_path,
               model_path=None,
               config=None,
               architecture=None,
               num_classes=None,
               replace=True):

    # Get file path at wandb if not set
    if model_path is None:
        api = wandb.Api(timeout=60)
        run = api.run(run_path)
        model_path = run.config["model_path"]
        architecture = run.config['Architecture']

    # Create model
    if num_classes is None:
        num_classes = run.config["Num_classes"]

    if config:
        model = config.create_model()
    elif architecture is None:
        architecture = model_path.split('/')[-1].split('_')[0]

    model = Classifier(num_classes, in_channels=3, architecture=architecture)

    # Load weights from wandb
    file_model = wandb.restore(model_path,
                               run_path=run_path,
                               root='./weights',
                               replace=replace)

    # Change keys from compiled model weights
    weights = torch.load(file_model.name,
                         map_location='cpu')['model_state_dict']
    weights = {k.replace('_orig_mod.', ''): v for k, v in weights.items()}

    model.load_state_dict(weights)
    model.wandb_name = run.name

    return model


def load_config(run_path, config_name):
    config_file = wandb.restore(config_name,
                                run_path=run_path,
                                root='./configs',
                                replace=True)
    with open(config_file.name, "r") as config:
        config = TrainingConfigParser(config)
    return config
