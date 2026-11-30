import torch
from PIL import Image
from rainbow_agent import RainbowNetwork
from train_rainbow import make_env

model = RainbowNetwork(in_channels=6) # или 12, если frame_stack=4
model.load_state_dict(torch.load("runs/rainbow_s7/checkpoint.pt", map_location="cpu", weights_only=True))
model.eval()

env = make_env(frame_stack=2)
obs, _ = env.reset(seed=200000)
frames = [Image.fromarray(env.unwrapped.render()).resize((480, 240), Image.NEAREST)]

while True:
    with torch.no_grad():
        q = (model(torch.as_tensor(obs[None])) * model.support).sum(dim=2)
        action = q.argmax(dim=1).item()
    obs, _, term, trunc, _ = env.step(action)
    frames.append(Image.fromarray(env.unwrapped.render()).resize((480, 240), Image.NEAREST))
    if term or trunc:
        break

frames[0].save("gameplay.gif", save_all=True, append_images=frames[1:], duration=150, loop=0)
print(f"Сохранено {len(frames)} кадров в gameplay.gif")