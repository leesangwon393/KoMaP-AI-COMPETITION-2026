"""Strict-load released weights and export native-resolution D4 probabilities."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from metrics import PALETTE, evaluate_folder


def _load_release_checkpoint(path, model_name, record, config):
    if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
        raise ValueError(f'{model_name} checkpoint SHA256 mismatch')
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint['epoch'] != record['epoch']:
        raise ValueError(f'{model_name} checkpoint epoch mismatch')
    if checkpoint['config'] != config:
        raise ValueError(f'{model_name} checkpoint config mismatch')
    return checkpoint['model']


def _predict_probabilities(model, image, model_name, config, device):
    with torch.inference_mode():
        if model_name == 'model3':
            from komap_phase.evaluation import predict_image

            train = config['train']
            prediction = predict_image(
                model,
                image,
                train['patch'],
                train['target'],
                train['stride'],
                device,
                config['evaluation']['batch_size'],
                d4=True,
            )
            return prediction.cpu().numpy()

        from tiling import predict

        return predict(model, image, device, tta=True)[1].numpy()


def run_inference(model_name, build_model):
    """Export a released model's original-resolution probabilities and masks.

    Each model is run in its own process because its frozen imports differ.
    """
    if model_name not in ('model1', 'model2', 'model3'):
        raise ValueError(f'Unknown model: {model_name}')
    package = Path(__file__).resolve().parents[1]
    settings = json.loads((package / 'resources/settings.json').read_text())
    config = json.loads((package / 'resources' / model_name / 'config.json').read_text())
    data = (package / settings['data_root']).resolve()
    split = settings['split']
    if split not in ('valid', 'test'):
        raise ValueError(f'Unsupported split: {split}')
    files = sorted((data / split / 'images').glob('*.png'))
    expected_count = 20 if split == 'valid' else 10
    if len(files) != expected_count:
        raise ValueError(f'Expected {expected_count} {split} images, found {len(files)}')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = model_name != 'model3'
    torch.backends.cudnn.benchmark = False
    checkpoint_path = package / 'run/checkpoints' / model_name / 'best.pt'
    record = json.loads((package / 'resources/checkpoints.json').read_text())[model_name]
    state_dict = _load_release_checkpoint(checkpoint_path, model_name, record, config)
    model = build_model()
    model.load_state_dict(state_dict, strict=True)
    device = settings['device']
    model.to(device).eval()
    del state_dict
    output = package / 'run/inference' / model_name / split
    probabilities_dir = output / 'probabilities'
    masks_dir = output / 'masks'
    probabilities_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(exist_ok=True)
    begun = time.perf_counter()
    for i, path in enumerate(files, start=1):
        with Image.open(path) as source:
            image = np.array(source.convert('L'))
        probabilities = _predict_probabilities(model, image, model_name, config, device)
        if probabilities.shape != (4, *image.shape):
            raise ValueError(f'Probability shape mismatch: {path.name}')
        if probabilities.dtype != np.float32 or not np.isfinite(probabilities).all():
            raise ValueError(f'Invalid probability dtype or values: {path.name}')
        if not np.allclose(probabilities.sum(0), 1, atol=3e-6):
            raise ValueError(f'Probability sum mismatch: {path.name}')
        np.savez_compressed(
            probabilities_dir / f'{path.stem}.npz',
            probabilities=probabilities,
            image_filename=np.array(path.name),
            image_sha256=np.array(hashlib.sha256(path.read_bytes()).hexdigest()),
            class_ids=np.arange(4),
        )
        mask_name = path.name.replace('_image', '_mask')
        Image.fromarray(PALETTE[probabilities.argmax(0)]).save(masks_dir / mask_name)
        print(model_name, split, i, len(files), flush=True)
    result = {
        'model': model_name,
        'split': split,
        'epoch': record['epoch'],
        'd4': True,
        'seconds': time.perf_counter() - begun,
        'checkpoint_sha256': record['sha256'],
        'device': device,
    }
    if split == 'valid':
        result['metrics'] = evaluate_folder(masks_dir, data / 'valid/masks')
    (output / 'metrics.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
