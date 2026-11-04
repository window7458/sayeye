import argparse
from huggingface_hub import snapshot_download

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='models/surface');args=parser.parse_args()
    print(snapshot_download('facebook/mask2former-swin-large-mapillary-vistas-semantic',
        revision='4772b6bf101d91f2534c106dc524d906aeb3c68a',local_dir=args.out,
        allow_patterns=['config.json','preprocessor_config.json','model.safetensors']))
