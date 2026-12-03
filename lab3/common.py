"""Спільні визначення ЛР3: константи, дані, перетворення, модель, режими, навчання й оцінка.

Усі фіксовані налаштування з умови зібрано тут, щоб команди train.py і analyze.py
використовували ті самі значення й записували їх у журнали запусків.
"""
from __future__ import annotations

import csv
import hashlib
import math
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights

# --------------------------------------------------------------------------- шляхи
LAB_DIR = Path(__file__).resolve().parent
SPLIT_CSV = LAB_DIR / "split.csv"
RUNS_DIR = LAB_DIR / "runs"
FIG_DIR = LAB_DIR / "figures"
RESULTS_DIR = LAB_DIR / "results"
MODEL_PATH = LAB_DIR / "lab3_model.pt"
README = LAB_DIR / "README.md"

# --------------------------------------------------------------------------- дані
CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
PARTS = ["train", "validation", "test"]
TRAIN_PER_CLASS = 200
N_TRAIN = TRAIN_PER_CLASS * len(CLASSES)  # 1200

IMG_SIZE = 160
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# --------------------------------------------------------------------------- навчання
EPOCHS = 8
TRAIN_BATCH = 32
EVAL_BATCH = 64
WEIGHT_DECAY = 1e-4
LR_HEAD = 3e-3
LR_BACKBONE = 3e-4
SEEDS = {"scratch": [1], "frozen": [1, 2, 3], "unfreeze": [1, 2, 3]}
RUN_ORDER = [("scratch", 1), ("frozen", 1), ("frozen", 2), ("frozen", 3),
             ("unfreeze", 1), ("unfreeze", 2), ("unfreeze", 3)]
TOP_MODULES = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc"]

# Режими: які модулі навчаються, групи оптимізатора, які модулі в eval() під час навчання.
REGIMES = {
    "scratch": {
        "weights": None,
        "trainable": "all",
        "groups": [("all", LR_HEAD)],
        "eval_modules": [],
        "expected_trainable": 11_179_590,
    },
    "frozen": {
        "weights": "IMAGENET1K_V1",
        "trainable": ["fc"],
        "groups": [("fc", LR_HEAD)],
        "eval_modules": ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"],
        "expected_trainable": 3_078,
    },
    "unfreeze": {
        "weights": "IMAGENET1K_V1",
        "trainable": ["layer4", "fc"],
        "groups": [("fc", LR_HEAD), ("layer4", LR_BACKBONE)],
        "eval_modules": ["conv1", "bn1", "layer1", "layer2", "layer3"],
        "expected_trainable": 8_396_806,
    },
}
TOTAL_PARAMS = 11_179_590

# Контрольна таблиця поділу з умови: (кількість, сума числових імен файлів).
EXPECTED_SPLIT = {
    "buildings": {"train": (200, 1_996_761), "validation": (218, 4_837_323), "test": (219, 4_837_559)},
    "forest":    {"train": (200, 2_032_625), "validation": (237, 5_276_962), "test": (237, 5_291_326)},
    "glacier":   {"train": (200, 2_183_923), "validation": (276, 6_135_652), "test": (277, 6_157_250)},
    "mountain":  {"train": (200, 1_950_345), "validation": (262, 5_789_535), "test": (263, 5_849_765)},
    "sea":       {"train": (200, 1_987_613), "validation": (255, 5_655_068), "test": (255, 5_668_011)},
    "street":    {"train": (200, 1_841_817), "validation": (250, 5_541_845), "test": (251, 5_547_533)},
}


# =========================================================================== утиліти
def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_info() -> dict:
    """Хеш коміту й ознака незакомічених змін (None, якщо git недоступний)."""
    def run(args):
        return subprocess.run(args, cwd=LAB_DIR, capture_output=True, text=True, check=True).stdout.strip()
    try:
        commit = run(["git", "rev-parse", "HEAD"])
        dirty = bool(run(["git", "status", "--porcelain", "--", "."]))
        return {"commit": commit, "dirty": dirty}
    except Exception:  # noqa: BLE001 - немає git або репозиторію
        return {"commit": None, "dirty": None}


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return f"cuda: {torch.cuda.get_device_name(device)}"
    if device.type == "mps":
        return "mps: Apple Silicon"
    return f"cpu: {platform.processor() or platform.machine()}"


def env_info(device: torch.device) -> dict:
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "device": device_name(device),
        "platform": platform.platform(),
    }


def n_params(params) -> int:
    return int(sum(p.numel() for p in params))


# =========================================================================== дані
def image_path(data_root: Path, part: str, label: str, file: str) -> Path:
    sub = "seg_train/seg_train" if part == "train" else "seg_test/seg_test"
    return Path(data_root) / sub / label / file


def read_split(path: Path = SPLIT_CSV) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def split_rows(part: str, path: Path = SPLIT_CSV) -> list[dict]:
    return [r for r in read_split(path) if r["part"] == part]


def train_transform():
    return transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


TRANSFORMS_DESC = {
    "train": [
        {"name": "RandomResizedCrop", "size": IMG_SIZE, "scale": [0.7, 1.0],
         "ratio": [3 / 4, 4 / 3], "interpolation": "bilinear", "antialias": True},
        {"name": "RandomHorizontalFlip", "p": 0.5},
        {"name": "ToTensor"},
        {"name": "Normalize", "mean": list(MEAN), "std": list(STD)},
    ],
    "validation_test": [
        {"name": "Resize", "size": [IMG_SIZE, IMG_SIZE], "interpolation": "bilinear", "antialias": True},
        {"name": "ToTensor"},
        {"name": "Normalize", "mean": list(MEAN), "std": list(STD)},
    ],
    "test_time_augmentation": False,
}

# Кеш декодованих RGB-зображень: декодування JPEG не залежить від зерна,
# тож кешування не змінює випадковості аугментацій, лише прискорює епохи.
_IMAGE_CACHE: dict[str, Image.Image] = {}


def load_rgb(path: Path) -> Image.Image:
    key = str(path)
    img = _IMAGE_CACHE.get(key)
    if img is None:
        with Image.open(path) as im:
            img = im.convert("RGB")
        _IMAGE_CACHE[key] = img
    return img


class SplitDataset(Dataset):
    """Частина набору, визначена лише рядками split.csv (порядок - як у файлі)."""

    def __init__(self, data_root: Path, part: str, transform):
        self.rows = split_rows(part)
        if not self.rows:
            raise RuntimeError(f"У split.csv немає рядків частини {part!r}")
        self.paths = [image_path(data_root, part, r["label"], r["file"]) for r in self.rows]
        self.targets = [CLASS_TO_IDX[r["label"]] for r in self.rows]
        self.files = [r["file"] for r in self.rows]
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.transform(load_rgb(self.paths[i])), self.targets[i]


def train_loader(data_root: Path) -> DataLoader:
    # Без власного generator/sampler: перемішування бере випадковість з глобального
    # генератора PyTorch, засіяного torch.manual_seed(seed) на кроці 1.
    return DataLoader(SplitDataset(data_root, "train", train_transform()),
                      batch_size=TRAIN_BATCH, shuffle=True, drop_last=False, num_workers=0)


def eval_loader(data_root: Path, part: str) -> DataLoader:
    return DataLoader(SplitDataset(data_root, part, eval_transform()),
                      batch_size=EVAL_BATCH, shuffle=False, num_workers=0)


# =========================================================================== модель
def _weights(regime: str):
    w = REGIMES[regime]["weights"]
    return None if w is None else ResNet18_Weights[w]


def build_model(regime: str, seed: int, device: torch.device):
    """Кроки 1-5 з розділу «Модель і режими». Повертає (model, optimizer)."""
    cfg = REGIMES[regime]
    # 1. зерна
    torch.manual_seed(seed)
    np.random.seed(seed)
    # 2. архітектура й ваги
    model = torchvision.models.resnet18(weights=_weights(regime))
    # 3. нова голова зі стандартною ініціалізацією
    model.fc = nn.Linear(512, len(CLASSES))
    # 4. що навчається
    if cfg["trainable"] != "all":
        for p in model.parameters():
            p.requires_grad = False
        for name in cfg["trainable"]:
            for p in getattr(model, name).parameters():
                p.requires_grad = True
    # 5. пристрій і оптимізатор
    model.to(device)
    groups = []
    for name, lr in cfg["groups"]:
        params = list(model.parameters()) if name == "all" else list(getattr(model, name).parameters())
        params = [p for p in params if p.requires_grad]
        groups.append({"params": params, "lr": lr, "name": name})
    optimizer = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)
    return model, optimizer


def set_train_mode(model: nn.Module, regime: str) -> None:
    """model.train(), після чого заморожені модулі - у eval() (BN не оновлює статистики)."""
    model.train()
    for name in REGIMES[regime]["eval_modules"]:
        getattr(model, name).eval()


def optimizer_desc() -> dict:
    d = torch.optim.AdamW([torch.zeros(1, requires_grad=True)], weight_decay=WEIGHT_DECAY).defaults
    out = {}
    for k, v in d.items():
        if k == "lr":
            continue
        out[k] = list(v) if isinstance(v, tuple) else (v if isinstance(v, (int, float, bool, str, type(None))) else str(v))
    out["name"] = "torch.optim.AdamW"
    return out


def config_dict(regime: str, seed: int) -> dict:
    cfg = REGIMES[regime]
    return {
        "seed": seed,
        "regime": regime,
        "classes": CLASSES,
        "img_size": IMG_SIZE,
        "transforms": TRANSFORMS_DESC,
        "model": {
            "arch": "torchvision.models.resnet18",
            "weights": None if cfg["weights"] is None else f"ResNet18_Weights.{cfg['weights']}",
            "fc": "torch.nn.Linear(512, 6), стандартна ініціалізація",
            "trainable_modules": cfg["trainable"],
            "eval_modules_during_training": cfg["eval_modules"],
            "batchnorm": {"momentum": 0.1, "eps": 1e-5},
            "total_params": TOTAL_PARAMS,
            "trainable_params": cfg["expected_trainable"],
        },
        "optimizer": {**optimizer_desc(),
                      "weight_decay": WEIGHT_DECAY,
                      "param_groups": [{"modules": n, "lr": lr} for n, lr in cfg["groups"]]},
        "loss": "torch.nn.CrossEntropyLoss() (reduction='mean', label_smoothing=0.0)",
        "training": {
            "epochs": EPOCHS,
            "steps_per_epoch": math.ceil(N_TRAIN / TRAIN_BATCH),
            "total_steps": EPOCHS * math.ceil(N_TRAIN / TRAIN_BATCH),
            "train_loader": {"batch_size": TRAIN_BATCH, "shuffle": True, "drop_last": False,
                             "num_workers": 0, "generator": None, "sampler": None},
            "eval_loader": {"batch_size": EVAL_BATCH, "shuffle": False, "num_workers": 0},
            "dtype": "float32",
            "lr_schedule": None, "grad_clipping": None, "mixed_precision": False,
            "label_smoothing": 0.0, "class_weights": None, "early_stopping": False,
            "checkpoint_selection": "ваги після 8-ї епохи",
        },
        "metric": "macro-F1 (sklearn.metrics.f1_score, average='macro')",
    }


# =========================================================================== навчання й оцінка
def train_one_epoch(model, optimizer, loader, regime, device) -> float:
    set_train_mode(model, regime)
    criterion = nn.CrossEntropyLoss()
    total, seen = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * x.size(0)  # втрата пакета до кроку оптимізатора
        seen += x.size(0)
    return total / seen


@torch.no_grad()
def predict_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, targets = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).float().cpu())
        targets.append(y)
    return torch.cat(logits).numpy(), torch.cat(targets).numpy()


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro", labels=list(range(len(CLASSES)))))


# =========================================================================== README
def replace_block(text: str, name: str, content: str) -> str:
    """Замінює вміст між маркерами <!-- BEGIN:name --> і <!-- END:name -->."""
    begin, end = f"<!-- BEGIN:{name} -->", f"<!-- END:{name} -->"
    i, j = text.find(begin), text.find(end)
    if i < 0 or j < 0:
        raise KeyError(f"У README немає маркерів {name}")
    return text[: i + len(begin)] + "\n" + content.strip("\n") + "\n" + text[j:]


def update_readme(blocks: dict[str, str], src: Path) -> None:
    """Пише кожен блок у src (results/*.md) і вставляє його в README між маркерами."""
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_text("\n\n".join(blocks.values()) + "\n", encoding="utf-8")
    if README.exists():
        text = README.read_text(encoding="utf-8")
        for name, content in blocks.items():
            text = replace_block(text, name, content)
        README.write_text(text, encoding="utf-8")


def fmt(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}"
