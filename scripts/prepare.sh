#!/bin/bash
set -euo pipefail
source scripts/env.sh
if [[ -L data || -L weights || -L data/SUIM ]]; then
    echo "Shared inputs detected. Prepare datasets only in a fresh standalone work directory." >&2
    exit 1
fi
mkdir -p data weights/dinov2 results runs logs
download() {
    if [[ ! -e "$2" ]]; then
        curl -fLsS --retry 4 -C - -o "$2.part" "$1"
        mv "$2.part" "$2"
    fi
}
download https://www.kaggle.com/api/v1/datasets/download/ashish2001/semantic-segmentation-of-underwater-imagery-suim data/suim.zip
download https://www.kaggle.com/api/v1/datasets/download/abedhossain/ruod-himu data/ruod.zip
download https://www.kaggle.com/api/v1/datasets/download/wxli408/usod10k data/usod.zip
download https://download.pytorch.org/models/vgg16-397923af.pth weights/vgg16.pth
download https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth weights/detector.pth
download https://compressai.s3.amazonaws.com/models/v1/mbt2018-mean-1-e522738d.pth.tar weights/mbt.pth.tar
for name in config.json model.safetensors; do
    download "https://huggingface.co/facebook/dinov2-base/resolve/f9e44c814b77203eaa57a6bdbbd535f21ede1415/$name" "weights/dinov2/$name"
done
sha256sum -c scripts/inputs.sha256
sha256sum -c scripts/dinov2.sha256
python - <<'PY'
import torch
s=torch.load('weights/vgg16.pth',map_location='cpu',weights_only=True)
torch.save({k.split('.',1)[1]:v for k,v in s.items() if k.startswith('features.') and int(k.split('.')[1])<=15},'weights/vgg.pt')
PY
python -m zipfile -e data/suim.zip data/SUIM
python scripts/check_splits.py
python scripts/datasets.py ruod
python scripts/datasets.py usod
python -m hpe.protocol
python scripts/check_sources.py --make
python scripts/check_sources.py
python -m hpe.data
python -m hpe.prepare
python scripts/native.py
python -m zipfile -e native.zip native
bash scripts/build.sh
python -m unittest discover -s tests -v
