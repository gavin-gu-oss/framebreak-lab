"""Resolution-relative studio and phone frame surfaces; BGR colour for OpenCV."""
import cv2
import numpy as np


def frame_surface(width, height, style):
    scale = min(width, height)
    phone = style == "phone"
    px = width * (.075 if phone else .105)
    py = height * (.085 if phone else .115)
    radius = scale * (.102 if phone else .014)
    y, x = np.ogrid[:height, :width]
    # Signed distance to rounded aperture; positive values are outside the opening.
    qx = np.abs(x.astype("f") + .5 - width / 2) - (width / 2 - px - radius)
    qy = np.abs(y.astype("f") + .5 - height / 2) - (height / 2 - py - radius)
    d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - radius
    cover = np.rint(np.clip(d + .5, 0, 1) * 255).astype("uint8")
    lip = scale * (.008 if phone else .018)
    # Light from top left. Opposing faces pick up different amounts of light.
    dy, dx = np.gradient(d)
    facing = (dx + dy) * .60
    light = (1 - x / width * .48 - y / height * .52).astype("f")
    bevel = np.clip(1 - d / lip, 0, 1)
    glint = np.exp(-((d - lip) / max(.75, scale * .0017)) ** 2)
    if phone:
        base = 25 + 21 * light + (55 + 35 * facing) * bevel + 60 * glint
        outer = np.exp(-((d - .026 * scale) / (.0018 * scale)) ** 2)
        base += 28 * outer
        tint = (1.06, 1.02, .99)
    else:
        base = 137 + 55 * light + (-48 + 35 * facing) * bevel + 23 * glint
        tint = (.91, .97, 1.04)
    color = np.stack([np.clip(base * k, 0, 255).astype("uint8") for k in tint], axis=-1)
    return cover, color


def projected_shadow(alpha, width, height, strength, direction=(.75, 1.), distance=1., softness=1.):
    """A contact component and a wider cast shadow fall down/right on the frame."""
    sw, sh = max(2, width // 4), max(2, height // 4)
    a = cv2.resize(alpha, (sw, sh), interpolation=cv2.INTER_AREA).astype("f") / (65535 if alpha.dtype == np.uint16 else 255)
    span = min(sw, sh)
    dark = np.zeros_like(a)
    for offset, blur, density in ((.006, .003, .31), (.030, .012, .38)):
        move = np.float32([[1, 0, offset * span * direction[0] * distance], [0, 1, offset * span * direction[1] * distance]])
        shifted = cv2.warpAffine(a, move, (sw, sh))
        dark += density * cv2.GaussianBlur(shifted, (0, 0), max(.5, span * blur * softness))
    return cv2.resize(dark * strength, (width, height), interpolation=cv2.INTER_LINEAR)
