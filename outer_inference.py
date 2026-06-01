# outer_inference.py
import torch
from outer_model import OuterNet
from outer_utils import map_to_original, crop_with_padding


class OuterLoop:
    def __init__(self, weight_path, device='cpu'):
        self.model = OuterNet().to(device)
        self.model.load_state_dict(torch.load(weight_path, map_location=device))
        self.model.eval()
        self.device = device

    def run(self, img_big):
        """
        img_big: [1,1,H,W]
        返回:
            patch: [1,1,128,128]
            (crop_cx, crop_cy, crop_size)
        """
        import torch.nn.functional as F

        img_small = F.interpolate(
            img_big,
            size=(128, 128),
            mode='bilinear',
            align_corners=False
        )

        with torch.no_grad():
            heatmap, scale_map = self.model(img_small.to(self.device))

        heat = heatmap[0, 0]
        scale = scale_map[0, 0]

        idx = torch.argmax(heat)
        u = idx // 128
        v = idx % 128

        # 训练时 scale 做过 /128，这里乘回来
        s = scale[u, v].item() * 128.0

        H = img_big.shape[-1]
        crop_cx, crop_cy, crop_size = map_to_original(v.item(), u.item(), s, H)

        patch = crop_with_padding(img_big, crop_cx, crop_cy, crop_size)

        return patch, (crop_cx, crop_cy, crop_size)

    def run_with_debug(self, img_big):
        """
        调试版接口，不影响原有 run()。
        返回:
            patch: [1,1,128,128]
            (crop_cx, crop_cy, crop_size)
            debug: dict
                {
                    "img_small": [1,1,128,128],
                    "heatmap": [128,128],
                    "scale_map": [128,128],
                    "u": int,
                    "v": int,
                    "s_small": float,
                }
        """
        import torch.nn.functional as F

        img_small = F.interpolate(
            img_big,
            size=(128, 128),
            mode='bilinear',
            align_corners=False
        )

        with torch.no_grad():
            heatmap, scale_map = self.model(img_small.to(self.device))

        heat = heatmap[0, 0]
        scale = scale_map[0, 0]

        idx = torch.argmax(heat)
        u = (idx // 128).item()
        v = (idx % 128).item()

        s_small = scale[u, v].item() * 128.0

        H = img_big.shape[-1]
        crop_cx, crop_cy, crop_size = map_to_original(v, u, s_small, H)

        patch = crop_with_padding(img_big, crop_cx, crop_cy, crop_size)

        debug = {
            "img_small": img_small.detach().cpu(),
            "heatmap": heat.detach().cpu(),
            "scale_map": scale.detach().cpu(),
            "u": u,
            "v": v,
            "s_small": s_small,
        }

        return patch, (crop_cx, crop_cy, crop_size), debug