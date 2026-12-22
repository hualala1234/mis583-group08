"""訓練FLIP。"""


def run(state):
    import config as cfg
    import gc
    import hashlib
    import json
    import matplotlib.pyplot as plt
    import pandas as pd
    import re
    import shutil
    import string
    import torch
    import torch.nn.functional as F
    from mis583_runtime import (
        CACHE_DIR,
        CLIP_COMMIT,
        DatasetIterator_FLIP,
        FLIP,
        FLIP_CKPT_DIR,
        PROCESSED_DATA_DIR,
        VICTOR_COMMIT,
        clip,
        nltk,
        set_seed,
        timm,
        torchvision,
    )
    from FLIP import img_models_params, txt_models_params
    from IPython.display import display
    from functools import partial
    from itertools import combinations
    from nltk.stem.porter import PorterStemmer
    from torch.utils.data import DataLoader, Subset
    from torchvision import transforms
    from tqdm.auto import tqdm
    from unittest.mock import patch

    DEVICE = state.DEVICE

    LOCAL_POLYVORE_DIR = state.LOCAL_POLYVORE_DIR
    MISFIT_CACHE_KEY = state.MISFIT_CACHE_KEY

    SPLITS = state.SPLITS

    VICTOR_DATA_PATH = state.VICTOR_DATA_PATH
    atomic_write = state.atomic_write
    clean_item_ids = state.clean_item_ids

    read_json = state.read_json

    # 建立 FLIP 訓練資料
    IMAGE_MODEL = 'vit_base_patch32_224'
    TEXT_MODEL = 'CLIP_Transformer'
    EMB_DIM = 512
    FLIP_EPOCHS = cfg.FLIP_EPOCHS
    FLIP_BATCH_SIZE = cfg.FLIP_BATCH_SIZE
    FLIP_LR = cfg.FLIP_LR
    FLIP_SEED = cfg.SEED
    FLIP_DATA_DIR = PROCESSED_DATA_DIR / 'flip' / MISFIT_CACHE_KEY / 'official_text_v1'
    FLIP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    metadata_dict = read_json(LOCAL_POLYVORE_DIR / 'polyvore_item_metadata.json')
    categories = pd.read_csv(
        LOCAL_POLYVORE_DIR / 'categories.csv',
        header=None,
        names=['category_id', 'category', 'high_level']
    )
    category_map = categories.set_index('category_id')['category'].to_dict()
    punctuation = string.punctuation
    stopwords = nltk.corpus.stopwords.words('english')
    porter_stemmer = PorterStemmer()

    def preprocess_text(text):
        punctuationfree = ''.join((i for i in text if i not in punctuation and (not i.isdigit())))
        tokens = re.split('W+', punctuationfree)
        remove_stopwords = [i.lower() for i in tokens if i not in stopwords]
        stem_text = [porter_stemmer.stem(word) for word in remove_stopwords]
        return ' '.join(stem_text)

    def fetch_item_text(item_id):
        item = metadata_dict[item_id]
        title = item['title']
        url_name = item['url_name']
        item_text = title if title else url_name
        return preprocess_text(item_text)

    flip_dfs = {}
    flip_statistics = []
    for split in SPLITS:
        filename = f'FLIP_disjoint_{split}.pkl'
        save_path = FLIP_DATA_DIR / filename
        if save_path.exists():
            df = pd.read_pickle(save_path)
            print(f'[SKIP] {split}: Loaded cached data.')
        else:
            records = []
            for item_id in tqdm(sorted(clean_item_ids[split]), desc=f'Prepare FLIP {split}'):
                item = metadata_dict[item_id]
                category_id = item['category_id']
                records.append({
                    'item_id': item_id,
                    'category_id': category_id,
                    'category_name': category_map[int(category_id)],
                    'text': preprocess_text(fetch_item_text(item_id))
                })
            df = pd.DataFrame(records)
            temp_path = save_path.with_suffix('.pkl.tmp')
            df.to_pickle(temp_path)
            temp_path.replace(save_path)
            print(f'[SAVED] {split}: {len(df)} items.')
        assert df['item_id'].is_unique
        assert set(df['item_id']) == clean_item_ids[split]
        local_path = LOCAL_POLYVORE_DIR / 'misfits' / filename
        shutil.copy2(save_path, local_path)
        flip_dfs[split] = df
        flip_statistics.append({
            'split': split,
            'unique_items': len(df),
            'unique_categories': df['category_id'].nunique(),
            'empty_text': df['text'].str.strip().eq('').sum()
        })

    for split_a, split_b in combinations(SPLITS, 2):
        assert not set(flip_dfs[split_a]['item_id']) & set(flip_dfs[split_b]['item_id'])

    flip_statistics_df = pd.DataFrame(flip_statistics)
    display(flip_statistics_df)
    flip_statistics_df.to_csv(FLIP_DATA_DIR / 'flip_statistics.csv', index=False)
    print('\n========== FLIP Training Samples ==========')
    display(flip_dfs['train'].head(10))

    # FLIP 模型初始化
    IMG_SIZE = img_models_params[IMAGE_MODEL]['img_shape']
    flip_transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    CLIP_CACHE_DIR = CACHE_DIR / 'clip'
    CLIP_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def build_flip_model(extract_features=False):
        cached_clip_load = partial(clip.load, download_root=str(CLIP_CACHE_DIR))
        with patch.object(clip, 'load', cached_clip_load):
            model = FLIP(
                img_models_params=img_models_params,
                txt_models_params=txt_models_params,
                emb_dim=EMB_DIM,
                device=DEVICE,
                choose_image_encoder=IMAGE_MODEL,
                choose_text_encoder=TEXT_MODEL,
                extract_features=extract_features
            )
        return model.to(DEVICE)



    set_seed(FLIP_SEED)

    # FLIP 模型訓練
    NUM_WORKERS = 2
    EARLY_STOP_EPOCHS = 10
    flip_config = {
        'victor_commit': VICTOR_COMMIT,
        'clip_commit': CLIP_COMMIT,
        'data_version': MISFIT_CACHE_KEY,
        'image_model': IMAGE_MODEL,
        'text_model': TEXT_MODEL,
        'emb_dim': EMB_DIM,
        'epochs': FLIP_EPOCHS,
        'batch_size': FLIP_BATCH_SIZE,
        'learning_rate': FLIP_LR,
        'seed': FLIP_SEED,
        'optimizer': 'AdamW',
        'weight_decay': 0.001,
        'scheduler': 'StepLR',
        'step_size': 10,
        'gamma': 0.1,
        'early_stop_epochs': EARLY_STOP_EPOCHS,
        'torch': str(torch.__version__),
        'timm': timm.__version__,
        'torchvision': torchvision.__version__,
        'training_version': 'resume_v1'
    }
    FLIP_RUN_ID = hashlib.sha256(json.dumps(flip_config, sort_keys=True).encode()).hexdigest()[:16]
    FLIP_RUN_DIR = FLIP_CKPT_DIR / FLIP_RUN_ID
    FLIP_RUN_DIR.mkdir(parents=True, exist_ok=True)
    FLIP_BEST_PATH = FLIP_RUN_DIR / 'best.pt'
    FLIP_HISTORY_PATH = FLIP_RUN_DIR / 'history.csv'
    atomic_write(FLIP_RUN_DIR / 'config.json', json.dumps(flip_config, indent=4))
    print('FLIP Run ID:', FLIP_RUN_ID)
    print('Checkpoint directory:', FLIP_RUN_DIR)
    IMG_SIZE = img_models_params[IMAGE_MODEL]['img_shape']
    flip_transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    CLIP_CACHE_DIR = CACHE_DIR / 'clip'
    CLIP_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def build_flip_dataset(split, return_ids=False):
        return DatasetIterator_FLIP(
            input_data=flip_dfs[split],
            data_path=VICTOR_DATA_PATH,
            transform=flip_transform,
            tokenizer=clip.tokenize,
            choose_text_model=TEXT_MODEL,
            return_ids=return_ids
        )

    def flip_loss(model, images, texts):
        logits_i, logits_t = model(images, texts)
        targets = torch.arange(len(images), device=images.device)
        loss_i = F.cross_entropy(logits_i, targets)
        loss_t = F.cross_entropy(logits_t, targets)
        return (loss_i + loss_t) / 2

    def atomic_torch_save(obj, path):
        temp_path = path.with_suffix('.pt.tmp')
        torch.save(obj, temp_path)
        temp_path.replace(path)

    def save_flip_history(history):
        atomic_write(FLIP_HISTORY_PATH, pd.DataFrame(history).to_csv(index=False))

    def fit_flip():
        assert torch.cuda.is_available(), 'GPU is required.'
        set_seed(FLIP_SEED)
        gc.collect()
        torch.cuda.empty_cache()
        train_dataset = build_flip_dataset('train')
        valid_dataset = build_flip_dataset('valid')
        batches_per_epoch = (len(train_dataset) + FLIP_BATCH_SIZE - 1) // FLIP_BATCH_SIZE
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=FLIP_BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            generator=torch.Generator().manual_seed(FLIP_SEED)
        )
        model = build_flip_model()
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=FLIP_LR,
            betas=(0.9, 0.999),
            eps=1e-08,
            weight_decay=0.001
        )
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
        running_loss = 0.0
        history = []
        best_loss = float('inf')
        best_epoch = -1
        no_improvement = 0
        for epoch in range(FLIP_EPOCHS):
            model.train()
            model.text_encoder.__self__.eval()
            running_loss = 0.0
            generator = torch.Generator().manual_seed(FLIP_SEED + epoch)
            indices = torch.randperm(len(train_dataset), generator=generator).tolist()
            train_subset = Subset(train_dataset, indices)
            train_loader = DataLoader(
                train_subset,
                batch_size=FLIP_BATCH_SIZE,
                shuffle=False,
                num_workers=NUM_WORKERS,
                pin_memory=True,
                generator=torch.Generator().manual_seed(FLIP_SEED + epoch)
            )
            progress = tqdm(
                train_loader,
                total=batches_per_epoch,
                initial=0,
                desc=f'Epoch {epoch + 1}/{FLIP_EPOCHS}'
            )
            epoch_lr = optimizer.param_groups[0]['lr']
            for batch_idx, (images, texts) in enumerate(progress):
                images = images.to(DEVICE, non_blocking=True)
                texts = texts.to(DEVICE, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = flip_loss(model, images, texts)
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Non-finite loss at epoch {epoch + 1}, batch {batch_idx + 1}')
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                completed_batches = batch_idx + 1
                if completed_batches % 20 == 0:
                    progress.set_postfix(loss=f'{running_loss / completed_batches:.4f}')
            train_loss = running_loss / batches_per_epoch
            model.eval()
            val_running_loss = 0.0
            with torch.no_grad():
                for images, texts in tqdm(valid_loader, desc='Validation'):
                    images = images.to(DEVICE, non_blocking=True)
                    texts = texts.to(DEVICE, non_blocking=True)
                    loss = flip_loss(model, images, texts)
                    if not torch.isfinite(loss):
                        raise RuntimeError('Non-finite validation loss.')
                    val_running_loss += loss.item()
            val_loss = val_running_loss / len(valid_loader)
            history.append({
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'learning_rate': epoch_lr
            })
            print(f'Epoch {epoch + 1}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}')
            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch
                no_improvement = 0
                atomic_torch_save(
                    {
                        'config': flip_config,
                        'epoch': epoch,
                        'val_loss': val_loss,
                        'model_state_dict': model.state_dict()
                    },
                    FLIP_BEST_PATH
                )
                print('[BEST] Best model updated.')
            else:
                no_improvement += 1
            early_stop = no_improvement > EARLY_STOP_EPOCHS
            if not early_stop:
                scheduler.step()

            save_flip_history(history)
            if early_stop:
                print('[STOP] Early stopping triggered.')
                break
        print('\n========== FLIP Training Completed ==========')
        print('Best epoch:', best_epoch + 1)
        print('Best validation loss:', best_loss)
        print('Best checkpoint:', FLIP_BEST_PATH)
        return pd.DataFrame(history)

    done = FLIP_RUN_DIR / 'completed'
    if done.exists() and (FLIP_BEST_PATH).exists() and (FLIP_RUN_DIR / 'history.csv').exists():
        flip_history_df = pd.read_csv(FLIP_RUN_DIR / 'history.csv')
    else:
        flip_history_df = fit_flip()
        done.touch()
    gc.collect()
    torch.cuda.empty_cache()
    display(flip_history_df)

    flip_history_df = pd.read_csv(FLIP_HISTORY_PATH)
    best_row = flip_history_df.loc[flip_history_df['val_loss'].idxmin()]
    plt.figure(figsize=(10, 5))
    plt.plot(flip_history_df['epoch'], flip_history_df['train_loss'], marker='o', label='Training Loss')
    plt.plot(flip_history_df['epoch'], flip_history_df['val_loss'], marker='o', label='Validation Loss')
    plt.axvline(best_row['epoch'], linestyle='--', color='gray', label=f"Best Epoch: {int(best_row['epoch'])}")
    plt.xlabel('Epoch')
    plt.ylabel('Contrastive Loss')
    plt.title('FLIP Training History')

    # FLIP 訓練結果
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FLIP_RUN_DIR / 'training_curve.png', dpi=200, bbox_inches='tight')
    plt.close()
    print('Best Epoch:', int(best_row['epoch']))
    print('Best Validation Loss:', best_row['val_loss'])
    FLIP_RUN_DIR = FLIP_CKPT_DIR / FLIP_RUN_ID
    FLIP_BEST_PATH = FLIP_RUN_DIR / 'best.pt'
    assert FLIP_BEST_PATH.is_file(), 'Best checkpoint not found.'
    EXTRACT_BATCH_SIZE = 64
    SHARD_SIZE = 2048
    EXTRACT_WORKERS = 0
    IMAGE_MODEL = 'vit_base_patch32_224'
    TEXT_MODEL = 'CLIP_Transformer'
    EMB_DIM = 512
    CLIP_CACHE_DIR = CACHE_DIR / 'clip'
    flip_transform = transforms.Compose([
        transforms.Resize(img_models_params[IMAGE_MODEL]['img_shape']),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    state.CLIP_CACHE_DIR = CLIP_CACHE_DIR
    state.EMB_DIM = EMB_DIM
    state.EXTRACT_BATCH_SIZE = EXTRACT_BATCH_SIZE
    state.EXTRACT_WORKERS = EXTRACT_WORKERS
    state.FLIP_BEST_PATH = FLIP_BEST_PATH
    state.FLIP_DATA_DIR = FLIP_DATA_DIR
    state.FLIP_RUN_ID = FLIP_RUN_ID
    state.IMAGE_MODEL = IMAGE_MODEL
    state.SHARD_SIZE = SHARD_SIZE
    state.TEXT_MODEL = TEXT_MODEL
    state.atomic_torch_save = atomic_torch_save
    state.flip_dfs = flip_dfs
    state.flip_transform = flip_transform
