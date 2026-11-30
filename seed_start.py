for seed in 7 8 9 10 11; do
  python train_rainbow.py --seed "$seed" --output "runs/rainbow_s$seed"
done