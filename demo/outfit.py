"""處理穿搭圖片與文字。"""


def run(state):
    from torch.utils.data import DataLoader
    from PIL import Image
    from PIL import ImageOps
    from pathlib import Path
    from nltk.stem.porter import PorterStemmer
    import clip
    import io
    import json
    import nltk
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import re
    import shutil
    import string
    import torch
    import uuid

    DEMO_DEVICE = state.DEMO_DEVICE
    DEMO_FLIP_RUN_ID = state.DEMO_FLIP_RUN_ID
    DEMO_LOCAL_DIR = state.DEMO_LOCAL_DIR
    DEMO_MAX_ITEMS = state.DEMO_MAX_ITEMS
    DEMO_RUN_DIR = state.DEMO_RUN_DIR
    DEMO_RUN_ID = state.DEMO_RUN_ID
    DEMO_TEXT_MODEL = state.DEMO_TEXT_MODEL
    DatasetIterator_FLIP = state.DatasetIterator_FLIP
    demo_catalog = state.demo_catalog
    demo_catalog_feature_lookup = state.demo_catalog_feature_lookup
    demo_catalog_lookup = state.demo_catalog_lookup
    demo_categories = state.demo_categories
    demo_cosine_similarity = state.demo_cosine_similarity
    demo_feature_index = state.demo_feature_index
    demo_flip_model = state.demo_flip_model
    demo_image_transform = state.demo_image_transform
    demo_pl_model = state.demo_pl_model
    display = state.display
    figure_numbers = state.figure_numbers
    get_demo_catalog_image = state.get_demo_catalog_image
    uploaded = state.uploaded

    # Custom Outfit Input and Feature Extraction
    DEMO_INPUT_DIR = DEMO_LOCAL_DIR / 'custom_outfits'
    DEMO_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    demo_stopwords = set(nltk.corpus.stopwords.words('english'))
    demo_porter_stemmer = PorterStemmer()

    def demo_preprocess_text(text):
        punctuationfree = ''.join((char for char in str(text) if char not in string.punctuation and (not char.isdigit())))
        tokens = re.split('W+', punctuationfree)
        remove_stopwords = [token.lower() for token in tokens if token not in demo_stopwords]
        stem_text = [demo_porter_stemmer.stem(word) for word in remove_stopwords]
        return ' '.join(stem_text)

    def demo_prepare_custom_text(description):
        description = str(description).strip()
        if not description:
            raise ValueError('單品英文描述不可為空。')
        processed_text = demo_preprocess_text(demo_preprocess_text(description)).strip()
        if not processed_text:
            raise ValueError('文字前處理後為空。')
        clip.tokenize([processed_text], truncate=False)
        return processed_text

    def demo_open_image(image_input):
        if isinstance(image_input, Image.Image):
            image = image_input.copy()
        elif isinstance(image_input, bytes):
            with Image.open(io.BytesIO(image_input)) as source:
                image = source.copy()
        else:
            with Image.open(image_input) as source:
                image = source.copy()
        image = ImageOps.exif_transpose(image)
        if 'A' in image.getbands() or 'transparency' in image.info:
            rgba = image.convert('RGBA')
            background = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
            image = Image.alpha_composite(background, rgba)
        return image.convert('RGB')

    def prepare_demo_outfit(items):
        n_items = len(items)
        if not 2 <= n_items <= DEMO_MAX_ITEMS:
            raise ValueError(f'穿搭必須包含 2～{DEMO_MAX_ITEMS} 件單品。')
        outfit_id = f'demo_{uuid.uuid4().hex[:12]}'
        outfit_dir = DEMO_INPUT_DIR / outfit_id
        image_dir = outfit_dir / 'images'
        image_dir.mkdir(parents=True, exist_ok=False)
        records = []
        dataset_records = []
        for i, item in enumerate(items, start=1):
            slot = f'S{i}'
            item_id = str(900000000000 + i)
            assert item_id not in demo_feature_index
            image_path = image_dir / f'{item_id}.jpg'
            source_item_id = item.get('source_item_id')
            if source_item_id is not None:
                source_item_id = str(source_item_id)
                assert source_item_id in demo_catalog_lookup
                metadata = demo_catalog_lookup[source_item_id]
                category_name = str(metadata['category_name'])
                category_id = int(metadata['category_id'])
                processed_text = str(metadata['text'])
                description = processed_text
                original_image = get_demo_catalog_image(source_item_id)
                shutil.copy2(original_image, image_path)
                input_source = 'catalog'
            else:
                category_name = str(item['category_name']).strip()
                assert category_name in demo_categories, f'Unknown category: {category_name}'
                description = str(item['description']).strip()
                processed_text = demo_prepare_custom_text(description)
                category_rows = demo_catalog[demo_catalog['category_name'].astype(str).eq(category_name)]
                category_id = int(category_rows.iloc[0]['category_id'])
                image = demo_open_image(item['image'])
                image.save(image_path, format='JPEG', quality=95)
                input_source = 'upload'
            records.append({
                'slot': slot,
                'item_id': item_id,
                'source_item_id': source_item_id,
                'input_source': input_source,
                'category_name': category_name,
                'category_id': category_id,
                'description': description,
                'processed_text': processed_text,
                'image_path': str(image_path)
            })
            dataset_records.append({
                'item_id': item_id,
                'category_id': category_id,
                'category_name': category_name,
                'text': processed_text
            })
        dataset_df = pd.DataFrame(dataset_records)
        assert dataset_df['item_id'].is_unique
        return {
            'outfit_id': outfit_id,
            'outfit_dir': outfit_dir,
            'image_dir': image_dir,
            'records': records,
            'dataset_df': dataset_df,
            'n_items': n_items
        }


    @torch.inference_mode()
    def extract_demo_outfit_features(outfit):
        dataset = DatasetIterator_FLIP(
            input_data=outfit['dataset_df'],
            data_path=str(outfit['outfit_dir']) + '/',
            transform=demo_image_transform,
            tokenizer=clip.tokenize,
            choose_text_model=DEMO_TEXT_MODEL,
            return_ids=True
        )
        loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
        demo_flip_model.eval()
        visual_features = []
        text_features = []
        returned_ids = []
        for images, texts, item_ids in loader:
            images = images.to(DEMO_DEVICE)
            texts = texts.to(DEMO_DEVICE)
            vf, tf = demo_flip_model(images, texts)
            visual_features.append(vf.float().cpu().numpy())
            text_features.append(tf.float().cpu().numpy())
            returned_ids.extend(map(str, item_ids))
        vf = np.concatenate(visual_features, axis=0).astype(np.float32)
        tf = np.concatenate(text_features, axis=0).astype(np.float32)
        features = np.concatenate([vf, tf], axis=1)
        expected_ids = outfit['dataset_df']['item_id'].astype(str).tolist()
        assert returned_ids == expected_ids
        assert vf.shape == (outfit['n_items'], 512)
        assert tf.shape == (outfit['n_items'], 512)
        assert features.shape == (outfit['n_items'], 1024)
        assert np.isfinite(features).all()
        outfit['visual_features'] = vf
        outfit['text_features'] = tf
        outfit['features'] = features
        return outfit

    def build_demo_outfit(items):
        outfit = prepare_demo_outfit(items)
        outfit = extract_demo_outfit_features(outfit)
        return outfit

    def display_demo_outfit(outfit, title='Input Outfit'):
        records = outfit['records']
        n_items = len(records)
        n_cols = min(n_items, 5)
        n_rows = (n_items + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3.5), squeeze=False)
        for ax in axes.flat:
            ax.axis('off')
        for ax, record in zip(axes.flat, records):
            with Image.open(record['image_path']) as image:
                ax.imshow(image)
            ax.set_title(f"{record['slot']}\n{record['category_name']}", fontsize=12)
        fig.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        fig.savefig(DEMO_RUN_DIR / f"figure_{next(figure_numbers):02d}.png", bbox_inches="tight")
        plt.close(fig)

    def save_demo_outfit_snapshot(outfit):
        outfit_dir = Path(outfit['outfit_dir'])
        np.savez_compressed(
            outfit_dir / 'features.npz',
            visual_features=outfit['visual_features'],
            text_features=outfit['text_features'],
            features=outfit['features']
        )
        snapshot = {
            'outfit_id': outfit['outfit_id'],
            'n_items': outfit['n_items'],
            'feature_shape': list(outfit['features'].shape),
            'records': outfit['records'],
            'flip_run_id': DEMO_FLIP_RUN_ID,
            'demo_run_id': DEMO_RUN_ID
        }
        (outfit_dir / 'manifest.json').write_text(
            json.dumps(snapshot, indent=2, ensure_ascii=False),
            encoding='utf-8'
        )

    INPUT_MODE = 'local' if state.images else 'catalog_example'
    assert INPUT_MODE in ['catalog_example', 'local']
    demo_input_items = []
    if INPUT_MODE == 'catalog_example':
        EXAMPLE_SEED = 43
        EXAMPLE_CATEGORIES = ['bag', 'heels', 'top', 'skirt']
        rng = np.random.default_rng(EXAMPLE_SEED)
        example_item_ids = []
        for category in EXAMPLE_CATEGORIES:
            eligible_ids = [
                item_id for item_id,
                record in demo_catalog_lookup.items() if record['category_name'] == category and item_id in demo_catalog_feature_lookup and (item_id not in example_item_ids)
            ]
            assert len(eligible_ids) > 0, f'No catalog items found: {category}'
            selected_id = str(rng.choice(eligible_ids))
            example_item_ids.append(selected_id)
            demo_input_items.append({'source_item_id': selected_id})
        print('\n========== Random Catalog Example ==========')
        for i, item_id in enumerate(example_item_ids, start=1):
            record = demo_catalog_lookup[item_id]
            print(f"S{i}: {item_id} | {record['category_name']}")
    else:
        print(f'圖片數量：2～{DEMO_MAX_ITEMS} 張')
        assert 2 <= len(uploaded) <= DEMO_MAX_ITEMS
        print('\n========== Available Categories ==========')
        print(', '.join(demo_categories))
        for i, (filename, image_bytes) in enumerate(uploaded.items(), start=1):
            image = demo_open_image(image_bytes)
            preview = image.copy()
            preview.thumbnail((250, 250))
            print(f'\nS{i}: {filename}')
            display(preview)
            while True:
                category_name = input('請輸入商品類別（英文）：').strip()
                if category_name in demo_categories:
                    break
                print('類別不存在，請從上方類別中選擇。')
            while True:
                description = input('請輸入單品英文描述：').strip()
                try:
                    demo_prepare_custom_text(description)
                    break
                except Exception as error:
                    print('描述無效：', error)
            demo_input_items.append({
                'image': image_bytes,
                'category_name': category_name,
                'description': description
            })

    demo_current_outfit = build_demo_outfit(demo_input_items)
    demo_outfit_records = demo_current_outfit['records']
    demo_outfit_features = demo_current_outfit['features']
    demo_outfit_vf = demo_current_outfit['visual_features']
    demo_outfit_tf = demo_current_outfit['text_features']
    if INPUT_MODE == 'catalog_example':
        consistency_results = []
        for i, record in enumerate(demo_outfit_records):
            source_item_id = record['source_item_id']
            original_feature = demo_catalog_feature_lookup[source_item_id]
            new_feature = demo_outfit_features[i]
            visual_cosine = demo_cosine_similarity(original_feature[:512], new_feature[:512])
            text_cosine = demo_cosine_similarity(original_feature[512:], new_feature[512:])
            consistency_results.append({
                'slot': record['slot'],
                'source_item_id': source_item_id,
                'visual_cosine': visual_cosine,
                'text_cosine': text_cosine,
                'max_absolute_difference': float(np.abs(original_feature - new_feature).max())
            })
        demo_consistency_df = pd.DataFrame(consistency_results)
        print('\n========== Feature Consistency ==========')
        display(demo_consistency_df)
        assert (demo_consistency_df['visual_cosine'] >= 0.999).all()
        assert (demo_consistency_df['text_cosine'] >= 0.999).all()

    demo_input_df = pd.DataFrame(demo_outfit_records)
    print('\n========== Input Outfit ==========')
    display(demo_input_df[['slot', 'category_name', 'description', 'processed_text', 'input_source']])
    display_demo_outfit(demo_current_outfit, title='Input Outfit')
    save_demo_outfit_snapshot(demo_current_outfit)
    print('\n========== Outfit Feature Summary ==========')
    print('Input mode:', INPUT_MODE)
    print('Outfit ID:', demo_current_outfit['outfit_id'])
    print('Number of items:', len(demo_outfit_records))
    print('Visual feature shape:', demo_outfit_vf.shape)
    print('Text feature shape:', demo_outfit_tf.shape)
    print('Combined feature shape:', demo_outfit_features.shape)
    print('Feature dtype:', demo_outfit_features.dtype)
    print('All features finite:', np.isfinite(demo_outfit_features).all())
    print('Output:', demo_current_outfit['outfit_dir'])
    assert demo_pl_model.use_relation
    assert DEMO_MAX_ITEMS == 19

    state.demo_current_outfit = demo_current_outfit
    state.display_demo_outfit = display_demo_outfit
