# continual_clip/datasets/ppe_hf.py
import importlib
from torch.utils.data import Dataset

# class names + prompts (same as before)
CLASSNAMES = ["no PPE violation", "PPE violation"]
PROMPT_TEMPLATES = [
    "a photo of {c} on a construction site",
    "a construction scene with {c}",
    "a worker on a building site with {c}",
    "an image from a construction area showing {c}",
    "site safety status: {c}",
    "construction workers with {c}",
    "hard hats, vests, and PPE compliance status: {c}",
    "construction safety inspection photo showing {c}",
    "a jobsite image with {c}",
    "workers performing tasks at a site, {c}",
]

class PPEDatasetHF(Dataset):
    """
    Read a HF dataset saved with `save_to_disk(...)`, directly from Arrow.
    Expects columns: 'image' (HF Image feature), 'label' (0/1). Optional: 'image_caption', 'rule_*_violation'.
    """
    def __init__(self, dataset_dir: str, split: str, transforms=None, task_id: int = 0):
        # Import Hugging Face datasets safely (avoid local name clashes)
        hfds = importlib.import_module("datasets")
        self.transforms = transforms
        self.task_id = task_id

        # Load split and ensure images decode to PIL
        dsdict = hfds.load_from_disk(dataset_dir)
        if split not in dsdict:
            raise ValueError(f"Split '{split}' not found in dataset at {dataset_dir}")
        ds = dsdict[split]

        # Make sure 'image' is decoded as PIL.Image
        try:
            from datasets import Image as HFImage
            ds = ds.cast_column("image", HFImage())
        except Exception:
            pass

        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx: int):
        item = self.ds[idx]
        img = item["image"]            # PIL.Image
        label = int(item["label"])     # 0 or 1
        if self.transforms is not None:
            img = self.transforms(img)
        # repo expects (image, label, task_id)
        return img, label, self.task_id


def build_ppe_hf(dataset_dir: str, transforms, task_id_train: int = 0):
    """
    Returns (train_dataset, test_dataset, classnames, prompt_templates)
    so the scenario builder can use it just like the built-in datasets.
    """
    train_ds = PPEDatasetHF(dataset_dir, "train", transforms=transforms, task_id=task_id_train)
    test_ds  = PPEDatasetHF(dataset_dir, "test",  transforms=transforms, task_id=task_id_train)
    return train_ds, test_ds, CLASSNAMES, PROMPT_TEMPLATES
