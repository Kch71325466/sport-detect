"""生成桌面程序多尺寸图标 desktop/app.ico。"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw


def generate_icon(out_path: Path) -> Path:
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # 深色圆角底板 + 蓝绿外框
    draw.rounded_rectangle((12, 12, size - 12, size - 12), radius=54, fill=(15, 23, 42, 255),
                           outline=(59, 130, 246, 255), width=8)

    # 极简运动姿态骨骼图标（绿色关节 + 蓝色连线）
    head = (128, 66)
    neck = (128, 96)
    l_sh, r_sh = (96, 102), (160, 102)
    l_el, r_el = (64, 78), (192, 78)
    hip = (128, 148)
    l_kn, r_kn = (94, 178), (162, 178)
    l_an, r_an = (86, 214), (170, 214)

    lines = [
        (neck, hip), (l_sh, r_sh), (l_sh, l_el), (r_sh, r_el),
        (hip, l_kn), (l_kn, l_an), (hip, r_kn), (r_kn, r_an),
    ]
    for a, b in lines:
        draw.line([a, b], fill=(96, 165, 250, 255), width=12)

    draw.ellipse((head[0] - 18, head[1] - 18, head[0] + 18, head[1] + 18), fill=(34, 197, 94, 255))
    for pt in (l_sh, r_sh, l_el, r_el, hip, l_kn, r_kn, l_an, r_an):
        draw.ellipse((pt[0] - 9, pt[1] - 9, pt[0] + 9, pt[1] + 9), fill=(34, 197, 94, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    return out_path


if __name__ == "__main__":
    p = Path(__file__).resolve().parent / "app.ico"
    generate_icon(p)
    print(f"Generated {p} ({p.stat().st_size} bytes)")
