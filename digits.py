"""
draw_digit.py

Pygame app that:
- Loads mnist_ann.pth
- Lets you draw white strokes on a black canvas
- Preprocesses the drawing to 28x28 grayscale and normalizes exactly like MNIST:
    - scale to [0,1] then normalize (x - 0.5) / 0.5
- Predicts with the saved ANN and displays predicted digit in the window

Usage: python draw_digit.py
Keys:
 - Hold left mouse button and draw.
 - Release mouse to get a prediction (auto-predict on release).
 - Press 'c' to clear.
 - Press ESC or close window to quit.
"""

import os
from typing import Tuple

import pygame
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

MODEL_PATH = "mnist_ann.pth"


class MNIST_ANN(nn.Module):
    """Same model definition as training so we can load state_dict."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        return self.net(x)


def load_model(path: str, device: torch.device):
    """Load the trained model."""
    model = MNIST_ANN().to(device)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}. Train the model first with main.py")
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def surface_to_image(surface: pygame.Surface, size: Tuple[int, int] = (28, 28)) -> Image.Image:
    """Convert a pygame surface to a 28x28 grayscale PIL image."""
    arr = pygame.surfarray.array3d(surface)
    arr = np.transpose(arr, (1, 0, 2))
    img = Image.fromarray(arr.astype('uint8'), 'RGB').convert('L')
    img = img.resize(size, Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.ANTIALIAS)
    return img


def preprocess_pil(img: Image.Image) -> torch.Tensor:
    """Convert 28x28 grayscale image to normalized tensor for model."""
    arr = np.array(img).astype(np.float32)
    arr = arr / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # [1,1,28,28]
    tensor = (tensor - 0.5) / 0.5
    return tensor


def predict_from_surface(model, device, surface) -> Tuple[int, float]:
    """Run inference on the drawn surface."""
    pil = surface_to_image(surface, size=(28, 28))
    tensor = preprocess_pil(pil).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
        pred = int(np.argmax(probs))
        conf = float(probs[pred])
    return pred, conf


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    model = load_model(MODEL_PATH, device)

    pygame.init()
    screen_w, screen_h = 400, 500
    canvas_rect = pygame.Rect(20, 20, 360, 360)
    screen = pygame.display.set_mode((screen_w, screen_h))
    pygame.display.set_caption("Draw a Digit - MNIST Predictor")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 36)
    small_font = pygame.font.SysFont(None, 24)

    canvas = pygame.Surface((canvas_rect.w, canvas_rect.h))
    canvas.fill((0, 0, 0))

    drawing = False
    last_pos = None
    stroke_radius = 12

    prediction = None
    pred_conf = 0.0

    instructions = [
        "Hold left mouse button and draw (white on black).",
        "Release mouse button to predict.",
        "Press 'c' to clear, ESC to quit."
    ]

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    return
                elif event.key == pygame.K_c:
                    canvas.fill((0, 0, 0))
                    prediction = None
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1 and canvas_rect.collidepoint(event.pos):
                    drawing = True
                    x, y = event.pos[0] - canvas_rect.left, event.pos[1] - canvas_rect.top
                    last_pos = (x, y)
                    pygame.draw.circle(canvas, (255, 255, 255), last_pos, stroke_radius)
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1 and drawing:
                    drawing = False
                    try:
                        prediction, pred_conf = predict_from_surface(model, device, canvas)
                    except Exception as e:
                        print("Prediction error:", e)
            elif event.type == pygame.MOUSEMOTION:
                if drawing and canvas_rect.collidepoint(event.pos):
                    x, y = event.pos[0] - canvas_rect.left, event.pos[1] - canvas_rect.top
                    if last_pos is not None:
                        pygame.draw.line(canvas, (255, 255, 255), last_pos, (x, y), stroke_radius * 2)
                    last_pos = (x, y)

        # Draw UI
        screen.fill((30, 30, 30))
        pygame.draw.rect(screen, (200, 200, 200), canvas_rect, 2)
        screen.blit(canvas, (canvas_rect.left, canvas_rect.top))

        label_y = canvas_rect.bottom + 20
        if prediction is not None:
            text = font.render(f"Prediction: {prediction}  ({pred_conf * 100:.1f}%)", True, (0, 255, 0))
            screen.blit(text, (20, label_y))
        else:
            text = font.render("Prediction: -", True, (200, 200, 200))
            screen.blit(text, (20, label_y))

        # Show 28x28 preview
        preview_img = surface_to_image(canvas, size=(28, 28))
        preview_arr = np.array(preview_img)
        preview_rgb = np.stack([preview_arr] * 3, axis=-1).astype(np.uint8)
        preview_rgb = np.repeat(np.repeat(preview_rgb, 3, axis=0), 3, axis=1)
        preview_surface = pygame.surfarray.make_surface(np.transpose(preview_rgb, (1, 0, 2)))
        screen.blit(preview_surface, (screen_w - 100, canvas_rect.top))

        for i, ins in enumerate(instructions):
            ins_s = small_font.render(ins, True, (220, 220, 220))
            screen.blit(ins_s, (20, label_y + 50 + i * 22))

        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()
