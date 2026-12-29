cd ../src || exit

gpu=0

datasets=('CIFAR10C' 'CIFAR100C' 'ImageNetC5K')
models=('ViT-B/32' 'ViT-B/32' 'ViT-B/16')

for i in {0..2}; do
  CUDA_VISIBLE_DEVICES=${gpu} python cache_emb.py \
    --dataset "${datasets[i]}" \
    --model "${models[i]}" \
    --num_workers 8 \
    --cuda
done
