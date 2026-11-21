# Aster — Document Corner Detection

## 安裝

```bash
cd Aster
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```


## 訓練

GPU
```bash
python -m aster train
```
CPU

```bash
python -m aster train --set train.device=cpu
```

## 評估

```bash
python -m aster evaluate --model weights/Aster.pt --data data/real_test --vis export/preview
```

