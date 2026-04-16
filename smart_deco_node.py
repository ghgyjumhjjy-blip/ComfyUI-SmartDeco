import torch
import numpy as np


class SmartDecoPlacement:
    """
    智能装饰物摆放节点 — Smart Decoration Placement

    在人像照片（竖版 4:3，约 733×1040）上自动摆放三个透明底装饰元素，
    利用人脸 mask 做避让，保证装饰物不遮挡面部，且布局错落有致。

    摆放规则
    --------
    ● 爱心 A（右倾·较大）：放在画面 **左侧**，作为主体装饰
    ● 爱心 B（左倾·较小）：放在画面 **右侧**，与 A 之间保持明显的上下错位
    ● 线条（向右放射状）：
      - 人物偏左 → 线条放在人物 **右侧**，保持原方向
      - 人物偏右 → 线条 **水平翻转** 后放在人物 **左侧**
    ● 三个元素之间互不重叠，并与人脸保持安全距离
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_image": ("IMAGE",),
                "heart_a_image": ("IMAGE",),
                "heart_a_mask": ("MASK",),
                "heart_b_image": ("IMAGE",),
                "heart_b_mask": ("MASK",),
                "lines_image": ("IMAGE",),
                "lines_mask": ("MASK",),
                "face_mask": ("MASK",),
            },
            "optional": {
                "face_avoid_margin": ("INT", {
                    "default": 50,
                    "min": 0,
                    "max": 300,
                    "step": 5,
                    "tooltip": "人脸周围的避让安全距离 (px)",
                }),
                "element_spacing": ("INT", {
                    "default": 20,
                    "min": 0,
                    "max": 150,
                    "step": 5,
                    "tooltip": "装饰元素之间的最小间距 (px)",
                }),
                "vertical_offset_min": ("INT", {
                    "default": 120,
                    "min": 30,
                    "max": 500,
                    "step": 10,
                    "tooltip": "爱心 A 与爱心 B 中心点的最小垂直距离 (px)",
                }),
                "randomness": ("FLOAT", {
                    "default": 0.15,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "位置随机抖动幅度 (0 = 确定性, 1 = 最大随机)",
                }),
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 0xFFFFFFFFFFFFFFFF,
                }),
                "invert_deco_masks": ("BOOLEAN", {
                    "default": True,
                    "tooltip": (
                        "装饰物 mask 是否反转。ComfyUI Load Image 默认 "
                        "mask 中 1=透明/0=不透明，勾选此项会自动反转为 "
                        "alpha（1=不透明）以便合成"
                    ),
                }),
                "invert_face_mask": ("BOOLEAN", {
                    "default": False,
                    "tooltip": (
                        "人脸 mask 是否反转。大多数分割节点输出 1=人脸区域，"
                        "无需反转；若你的 mask 是 1=背景 则勾选此项"
                    ),
                }),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("composited_image",)
    FUNCTION = "composite"
    CATEGORY = "image/composite"

    # ================================================================== #
    #                           主入口                                    #
    # ================================================================== #

    def composite(
        self,
        base_image,
        heart_a_image,
        heart_a_mask,
        heart_b_image,
        heart_b_mask,
        lines_image,
        lines_mask,
        face_mask,
        face_avoid_margin=50,
        element_spacing=20,
        vertical_offset_min=120,
        randomness=0.15,
        seed=0,
        invert_deco_masks=True,
        invert_face_mask=False,
    ):
        ha_rgb, ha_alpha = self._prep_element(
            heart_a_image, heart_a_mask, invert_deco_masks
        )
        hb_rgb, hb_alpha = self._prep_element(
            heart_b_image, heart_b_mask, invert_deco_masks
        )
        ln_rgb, ln_alpha = self._prep_element(
            lines_image, lines_mask, invert_deco_masks
        )

        batch_size = base_image.shape[0]
        results = []

        for idx in range(batch_size):
            rng = np.random.default_rng(seed + idx)
            canvas = base_image[idx].cpu().numpy().copy()
            if canvas.ndim == 3 and canvas.shape[2] > 3:
                canvas = canvas[:, :, :3]
            img_h, img_w = canvas.shape[:2]

            # ---- 人脸分析 ----
            fi = min(idx, face_mask.shape[0] - 1)
            face_np = self._prep_face_mask(
                face_mask, fi, img_h, img_w, invert_face_mask
            )
            face_bbox = self._mask_bbox(face_np)
            face_cx, face_cy = self._mask_center(face_np, face_bbox)
            avoid = self._dilate_mask(face_np, face_avoid_margin)
            person_on_left = face_cx < img_w * 0.5

            # ---- 放置爱心 A（左侧·主体） ----
            ha_zone = self._heart_a_zone(img_w, img_h)
            ha_x, ha_y = self._find_position(
                ha_alpha, avoid, ha_zone, img_w, img_h, rng, randomness
            )
            avoid = self._stamp_avoid(
                avoid, ha_alpha, ha_x, ha_y, element_spacing
            )
            ha_cy = ha_y + ha_alpha.shape[0] / 2.0

            # ---- 放置爱心 B（右侧·次要·与 A 错位） ----
            hb_zone = self._heart_b_zone(
                img_w, img_h, ha_cy, hb_alpha.shape[0], vertical_offset_min
            )
            hb_x, hb_y = self._find_position(
                hb_alpha, avoid, hb_zone, img_w, img_h, rng, randomness
            )
            avoid = self._stamp_avoid(
                avoid, hb_alpha, hb_x, hb_y, element_spacing
            )
            hb_cy = hb_y + hb_alpha.shape[0] / 2.0

            # ---- 放置线条（人物对侧·自动翻转） ----
            cur_ln_rgb = ln_rgb.copy()
            cur_ln_alpha = ln_alpha.copy()
            if not person_on_left:
                cur_ln_rgb = np.flip(cur_ln_rgb, axis=1).copy()
                cur_ln_alpha = np.flip(cur_ln_alpha, axis=1).copy()

            ln_zone = self._lines_zone(
                img_w, img_h, person_on_left,
                ha_cy, hb_cy, cur_ln_alpha.shape[0],
            )
            ln_x, ln_y = self._find_position(
                cur_ln_alpha, avoid, ln_zone, img_w, img_h, rng, randomness
            )

            # ---- 合成到画布 ----
            canvas = self._blend(canvas, ha_rgb, ha_alpha, ha_x, ha_y)
            canvas = self._blend(canvas, hb_rgb, hb_alpha, hb_x, hb_y)
            canvas = self._blend(canvas, cur_ln_rgb, cur_ln_alpha, ln_x, ln_y)

            results.append(
                torch.from_numpy(np.clip(canvas, 0.0, 1.0)).float()
            )

            print(
                f"[SmartDeco] batch#{idx}  "
                f"HeartA=({ha_x},{ha_y})  HeartB=({hb_x},{hb_y})  "
                f"Lines=({ln_x},{ln_y})  "
                f"person={'LEFT' if person_on_left else 'RIGHT'}"
            )

        return (torch.stack(results, dim=0),)

    # ================================================================== #
    #                        摆放区域定义                                  #
    # ================================================================== #

    @staticmethod
    def _heart_a_zone(w, h):
        """爱心 A 偏好区域：画面左侧、中上部"""
        return dict(
            x_min=0,
            x_max=int(w * 0.48),
            y_min=int(h * 0.02),
            y_max=int(h * 0.58),
            ideal_x=int(w * 0.06),
            ideal_y=int(h * 0.13),
        )

    @staticmethod
    def _heart_b_zone(w, h, ha_cy, hb_h, v_offset):
        """爱心 B 偏好区域：画面右侧，与 A 保持上下错位"""
        if ha_cy < h * 0.45:
            y_min = max(0, int(ha_cy + v_offset - hb_h / 2))
            y_max = int(h * 0.85)
            ideal_y = min(int(ha_cy + v_offset * 1.3), y_max - hb_h)
        else:
            y_min = int(h * 0.02)
            y_max = max(y_min + hb_h + 1, int(ha_cy - v_offset + hb_h / 2))
            ideal_y = max(0, int(ha_cy - v_offset * 1.3 - hb_h / 2))
        return dict(
            x_min=int(w * 0.50),
            x_max=w,
            y_min=y_min,
            y_max=y_max,
            ideal_x=int(w * 0.68),
            ideal_y=max(0, ideal_y),
        )

    @staticmethod
    def _lines_zone(w, h, person_left, ha_cy, hb_cy, ln_h):
        """线条偏好区域：人物对侧，垂直位置尽量远离两颗爱心"""
        candidates = np.linspace(h * 0.02, h * 0.55, 30)
        best_y = float(
            max(
                candidates,
                key=lambda y: min(
                    abs(y + ln_h / 2 - ha_cy),
                    abs(y + ln_h / 2 - hb_cy),
                ),
            )
        )
        if person_left:
            return dict(
                x_min=int(w * 0.48),
                x_max=w,
                y_min=int(h * 0.02),
                y_max=int(h * 0.62),
                ideal_x=int(w * 0.65),
                ideal_y=int(best_y),
            )
        return dict(
            x_min=0,
            x_max=int(w * 0.52),
            y_min=int(h * 0.02),
            y_max=int(h * 0.62),
            ideal_x=int(w * 0.12),
            ideal_y=int(best_y),
        )

    # ================================================================== #
    #              基于卷积的最优位置搜索引擎                               #
    # ================================================================== #

    def _find_position(self, alpha, avoid, zone, iw, ih, rng, rand_k):
        """
        用 conv2d 一次性计算所有候选位置与 avoid_map 的重叠量，
        结合偏好区域与理想点距离来评分，选出最佳摆放位置。
        """
        dh, dw = alpha.shape

        # 卷积计算每个位置的遮挡重叠量
        avoid_t = torch.from_numpy(avoid).float().unsqueeze(0).unsqueeze(0)
        kern = torch.from_numpy(alpha).float().unsqueeze(0).unsqueeze(0)
        overlap = torch.nn.functional.conv2d(avoid_t, kern).squeeze().numpy()
        oh, ow = overlap.shape

        deco_area = max(float(np.sum(alpha)), 1.0)
        score = (overlap / deco_area) * 5000.0  # 重叠惩罚

        # 与理想位置的归一化距离
        xs = np.arange(ow, dtype=np.float32)
        ys = np.arange(oh, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        ix = float(zone.get("ideal_x", (zone["x_min"] + zone["x_max"]) / 2))
        iy = float(zone.get("ideal_y", (zone["y_min"] + zone["y_max"]) / 2))
        dist = np.sqrt(
            ((gx - ix) / max(iw, 1)) ** 2 + ((gy - iy) / max(ih, 1)) ** 2
        )
        score += dist * 200.0

        # 偏好区域之外施加惩罚
        xl = max(0, zone["x_min"])
        xr = min(ow, max(xl + 1, zone["x_max"] - dw + 1))
        yt = max(0, zone["y_min"])
        yb = min(oh, max(yt + 1, zone["y_max"] - dh + 1))
        zone_penalty = np.full_like(score, 800.0)
        zone_penalty[yt:yb, xl:xr] = 0.0
        score += zone_penalty

        # 边缘安全距离
        em = 5
        if oh > 2 * em and ow > 2 * em:
            score[:em, :] += 400.0
            score[-em:, :] += 400.0
            score[:, :em] += 400.0
            score[:, -em:] += 400.0

        # 随机抖动
        if rand_k > 0:
            score += rng.random(score.shape).astype(np.float32) * rand_k * 300.0

        best = int(np.argmin(score))
        by, bx = np.unravel_index(best, score.shape)
        return int(bx), int(by)

    # ================================================================== #
    #                   Mask / 张量辅助方法                                #
    # ================================================================== #

    @staticmethod
    def _prep_element(img_t, mask_t, invert_mask):
        """将 IMAGE + MASK 张量转为 numpy，并处理 mask 反转。"""
        rgb = img_t[0].cpu().numpy()
        if rgb.ndim == 3 and rgb.shape[2] > 3:
            rgb = rgb[:, :, :3]
        if mask_t.dim() >= 3:
            m = mask_t[0].cpu().numpy()
        else:
            m = mask_t.cpu().numpy()
        if invert_mask:
            m = 1.0 - m
        h, w = rgb.shape[:2]
        if m.shape[0] != h or m.shape[1] != w:
            from PIL import Image as PILImage

            m_pil = PILImage.fromarray((m * 255).astype(np.uint8))
            m = (
                np.array(m_pil.resize((w, h), PILImage.LANCZOS)).astype(
                    np.float32
                )
                / 255.0
            )
        return rgb, np.clip(m, 0.0, 1.0)

    @staticmethod
    def _prep_face_mask(mask_t, batch_idx, th, tw, invert):
        """将人脸 mask 张量转为二值 numpy 数组。"""
        if mask_t.dim() == 2:
            m = mask_t.cpu().numpy()
        else:
            m = mask_t[batch_idx].cpu().numpy()
        if invert:
            m = 1.0 - m
        if m.shape[0] != th or m.shape[1] != tw:
            from PIL import Image as PILImage

            m_pil = PILImage.fromarray((m * 255).astype(np.uint8))
            m = (
                np.array(m_pil.resize((tw, th), PILImage.NEAREST)).astype(
                    np.float32
                )
                / 255.0
            )
        return (m > 0.3).astype(np.float32)

    @staticmethod
    def _mask_bbox(mask):
        """返回 mask 非零区域的 (x_min, y_min, x_max, y_max)。"""
        rows = np.any(mask > 0.5, axis=1)
        cols = np.any(mask > 0.5, axis=0)
        if not rows.any() or not cols.any():
            h, w = mask.shape
            return (w // 4, h // 4, 3 * w // 4, 3 * h // 4)
        rr = np.where(rows)[0]
        cc = np.where(cols)[0]
        return (int(cc[0]), int(rr[0]), int(cc[-1]), int(rr[-1]))

    @staticmethod
    def _mask_center(mask, bbox):
        """返回 mask 质心 (cx, cy)。"""
        ys, xs = np.where(mask > 0.5)
        if len(xs) == 0:
            return (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2
        return int(np.mean(xs)), int(np.mean(ys))

    @staticmethod
    def _dilate_mask(mask, radius):
        """使用 max_pool2d 膨胀二值 mask。"""
        if radius <= 0:
            return mask.copy()
        t = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0)
        t = torch.nn.functional.pad(
            t, [radius, radius, radius, radius], mode="constant", value=0
        )
        t = torch.nn.functional.max_pool2d(t, 2 * radius + 1, stride=1)
        return t.squeeze().numpy()

    # ================================================================== #
    #                    合成 / Avoid Map 更新                             #
    # ================================================================== #

    @staticmethod
    def _stamp_avoid(avoid, alpha, x, y, spacing):
        """将已放置的装饰写入 avoid map，并按 spacing 膨胀。"""
        h, w = avoid.shape
        dh, dw = alpha.shape
        stamp = np.zeros((h, w), dtype=np.float32)

        y1 = max(0, y)
        y2 = min(h, y + dh)
        x1 = max(0, x)
        x2 = min(w, x + dw)
        sy = max(0, -y)
        sx = max(0, -x)
        ey = sy + (y2 - y1)
        ex = sx + (x2 - x1)

        stamp[y1:y2, x1:x2] = alpha[sy:ey, sx:ex]

        if spacing > 0:
            t = torch.from_numpy(stamp).float().unsqueeze(0).unsqueeze(0)
            t = torch.nn.functional.pad(
                t,
                [spacing, spacing, spacing, spacing],
                mode="constant",
                value=0,
            )
            t = torch.nn.functional.max_pool2d(
                t, 2 * spacing + 1, stride=1
            )
            stamp = t.squeeze().numpy()

        return np.maximum(avoid, stamp)

    @staticmethod
    def _blend(canvas, fg, alpha, x, y):
        """Alpha 混合：将前景贴到画布指定位置。"""
        h, w = canvas.shape[:2]
        dh, dw = fg.shape[:2]
        c_ch = canvas.shape[2] if canvas.ndim == 3 else 3

        if fg.ndim == 3 and fg.shape[2] > c_ch:
            fg = fg[:, :, :c_ch]
        if canvas.ndim == 3 and canvas.shape[2] > 3:
            canvas = canvas[:, :, :3]

        y1 = max(0, y)
        y2 = min(h, y + dh)
        x1 = max(0, x)
        x2 = min(w, x + dw)
        sy = max(0, -y)
        sx = max(0, -x)
        ey = sy + (y2 - y1)
        ex = sx + (x2 - x1)

        a = alpha[sy:ey, sx:ex, np.newaxis]
        canvas[y1:y2, x1:x2] = (
            canvas[y1:y2, x1:x2] * (1.0 - a) + fg[sy:ey, sx:ex] * a
        )
        return canvas
