import argparse
import torch
from rainbow_agent import RainbowNetwork
from train_rainbow import evaluate_rainbow

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a Rainbow checkpoint.")
    parser.add_argument("checkpoint", help="Path to checkpoint.pt")
    parser.add_argument("--seeds-start", type=int, default=200000)
    parser.add_argument("--seeds-end", type=int, default=200500)
    args = parser.parse_args()

    torch.set_num_threads(1)
    model = RainbowNetwork(in_channels=6)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.eval()

    scores = evaluate_rainbow(model, range(args.seeds_start, args.seeds_end), frame_stack=2)
    print(f"Episodes: {len(scores)}")
    print(f"Mean return: {scores.mean():.2f}/100")
    print(f"Wins: {(scores == 100).sum()}/{len(scores)}")
