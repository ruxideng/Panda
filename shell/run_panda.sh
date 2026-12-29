cd ../src || exit

gpu=0

style=${1:-Panda}  # 'Panda' for baseline + Panda, 'default' for baseline only
tta_mode='standard'

datasets=('CIFAR10C' 'CIFAR100C' 'ImageNetC5K')
models=('ViT-B/32' 'ViT-B/32' 'ViT-B/16')
algos=('CLIP' 'Tent' 'ETA' 'SAR' 'DeYO' 'DMN' 'BAT')
seeds=(0)  # we use (0 1 2 3 4) in the paper

for i in {0..2}; do
  for algo in "${algos[@]}"; do
    for seed in "${seeds[@]}"; do
      CUDA_VISIBLE_DEVICES=${gpu} python main.py \
        --dataset "${datasets[i]}" \
        --model "${models[i]}" \
        --algo "${algo}" \
        --style "${style}" \
        --tta_mode "${tta_mode}" \
        --batch_size 100 \
        --seed "${seed}" \
        --cuda \
        --save_to "../log/${datasets[i]}_${style}/${algo}.csv"
    done
  done
done
