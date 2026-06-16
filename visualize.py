import random
import pygame
import torch
from config import WALL_MIN, WALL_MAX, GRAVITY, DT, RESTITUTION, HIDDEN_SIZE, CONTEXT_STEPS, PREDICT_STEPS
from model import PhysicsModel

WIDTH, HEIGHT = 700, 700
SCALE         = WIDTH / (WALL_MAX - WALL_MIN)
WALL_RANGE    = WALL_MAX - WALL_MIN
TRAIL_LEN     = 200


def to_screen(x, y):
    return int((x - WALL_MIN) * SCALE), int(HEIGHT - (y - WALL_MIN) * SCALE)


def euler_step(x, y, vx, vy):
    vy += GRAVITY * DT
    x_new = x + vx * DT
    if x_new < WALL_MIN:   vx = -vx * RESTITUTION; x = WALL_MIN
    elif x_new > WALL_MAX: vx = -vx * RESTITUTION; x = WALL_MAX
    else:                  x = x_new
    y_new = y + vy * DT
    if y_new < WALL_MIN:   vy = -vy * RESTITUTION; y = WALL_MIN
    elif y_new > WALL_MAX: vy = -vy * RESTITUTION; y = WALL_MAX
    else:                  y = y_new
    return x, y, vx, vy


def norm(x, y):
    return [(x - WALL_MIN) / WALL_RANGE,
            (y - WALL_MIN) / WALL_RANGE]


def denorm(xn, yn):
    return xn * WALL_RANGE + WALL_MIN, yn * WALL_RANGE + WALL_MIN


def draw_trail(screen, trail, color):
    for i in range(1, len(trail)):
        a = i / len(trail)
        c = (int(color[0]*a), int(color[1]*a), int(color[2]*a))
        pygame.draw.line(screen, c, to_screen(*trail[i-1]), to_screen(*trail[i]), 2)


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Physics Dream")
    clock  = pygame.time.Clock()
    font   = pygame.font.SysFont(None, 28)

    model = PhysicsModel(HIDDEN_SIZE)
    model.load_state_dict(torch.load("weights.pth", weights_only=True))
    model.eval()

    real_state       = None
    dream_ctx        = []   # rolling window of CONTEXT_STEPS norm (x,y) frames
    dream_predictions = []  # remaining batch predictions to play back
    real_trail       = []
    dream_trail      = []

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                sx, sy = event.pos
                x0 = max(WALL_MIN, min(WALL_MAX, sx / SCALE + WALL_MIN))
                y0 = max(WALL_MIN + 1.0, min(WALL_MAX, (HEIGHT - sy) / SCALE + WALL_MIN))
                vx = random.uniform(-10.0, 10.0)
                vy = random.uniform(-5.0,   5.0)
                real_state        = [x0, y0, vx, vy]
                dream_ctx         = [norm(x0, y0)]
                dream_predictions = []
                real_trail        = [(x0, y0)]
                dream_trail       = [(x0, y0)]

        if real_state:
            real_state = list(euler_step(*real_state))
            real_trail.append(tuple(real_state[:2]))
            if len(real_trail) > TRAIL_LEN:
                real_trail.pop(0)

            # bootstrap: feed real positions until we have enough context
            if len(dream_ctx) < CONTEXT_STEPS:
                dream_ctx.append(norm(real_state[0], real_state[1]))
            else:
                if not dream_predictions:
                    inp = torch.tensor([dream_ctx], dtype=torch.float32)
                    with torch.no_grad():
                        preds = model(inp).squeeze(0).tolist()  # (PREDICT_STEPS, 2)
                    dream_predictions = preds

                xn, yn = dream_predictions.pop(0)
                x_pred, y_pred = denorm(xn, yn)
                dream_ctx = (dream_ctx + [[xn, yn]])[-CONTEXT_STEPS:]
                dream_trail.append((x_pred, y_pred))
                if len(dream_trail) > TRAIL_LEN:
                    dream_trail.pop(0)

        screen.fill((15, 15, 15))
        if len(real_trail) > 1:
            draw_trail(screen, real_trail,  (255, 140,   0))
        if len(dream_trail) > 1:
            draw_trail(screen, dream_trail, ( 80, 140, 255))
        if real_trail:
            pygame.draw.circle(screen, (255, 140,   0), to_screen(*real_trail[-1]),  8)
        if dream_trail:
            pygame.draw.circle(screen, ( 80, 140, 255), to_screen(*dream_trail[-1]), 8)

        if not real_state:
            label = "Click to place"
        elif len(dream_ctx) < CONTEXT_STEPS:
            label = f"Collecting context... {len(dream_ctx)}/{CONTEXT_STEPS}"
        else:
            label = "orange=real  blue=dream"
        screen.blit(font.render(label, True, (120, 120, 120)), (10, 10))

        pygame.display.flip()
        clock.tick(30)

    pygame.quit()


if __name__ == "__main__":
    main()
