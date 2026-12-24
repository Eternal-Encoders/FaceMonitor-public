"""Plot measured rates and p95 age for three 20-channel trials."""
import json
from pathlib import Path
import sys


def chart(root):
    paths = sorted(root.glob("*/assessment.json"))
    reports = [json.loads(p.read_text()) for p in paths]
    if len(reports) != 3 or any(len(r["channels"]) != 20 for r in reports):
        raise ValueError("Нужны три полных повтора с 20 каналами.")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="820" viewBox="0 0 1360 820">',
           '<rect width="100%" height="100%" fill="#1d2027"/>',
           '<g fill="#f3f5fa" font-family="Arial, sans-serif">']
    colors = ["#54d4ba", "#f2bc62", "#93abff"]

    def text(x, y, value, size=17, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{value}</text>')

    text(55, 53, "Как меняются частота и возраст кадра по каналам", 31)
    for i, color in enumerate(colors):
        x = 70 + i*160
        svg.append(f'<circle cx="{x}" cy="93" r="6" fill="{color}"/>')
        text(x+16, 99, f"Повтор {i+1}")
    text(640, 99, "Пунктиром показаны внутренние пороги испытания")
    for mode, title, top, threshold in [
        ("fps", "Результаты анализа в секунду", 170, 4.75),
        ("age", "Возраст кадра от генератора до клиента, p95 в мс", 490, 500)]:
        text(55, top-23, title, 22)
        digits = 6 if mode == "fps" else 3
        def value(row):
            return row["fps"] if mode == "fps" else row["age_ms"]["p95"]
        scale = max(threshold, max(value(row) for r in reports for row in r["channels"])) * 1.10
        y = top + 208 - 208*threshold/scale
        svg.append(f'<path d="M108 {y} H1300" stroke="#f59b98" stroke-width="2" stroke-dasharray="7 6"/>')
        text(95, y+6, str(threshold).replace(".", ","), anchor="end")
        text(95, top+213, "0", anchor="end")
        for camera in range(20):
            x = 130+60*camera
            svg.append(f'<path d="M{x} {top} v208" stroke="#404650"/>')
            text(x, top+234, camera+1, anchor="middle")
            for repeat, report in enumerate(reports):
                raw = value(report["channels"][camera])
                cy = top + 208 - 208*raw/scale
                label = f"{raw:.{digits}f}".replace(".", ",")
                svg.append(f'<circle cx="{x+(repeat-1)*13}" cy="{cy}" r="5.6" fill="{colors[repeat]}">'
                           f'<title>Канал {camera+1}, повтор {repeat+1} · {label}</title></circle>')
        worst = min(r["min_fps"] for r in reports) if mode == "fps" else max(r["max_p95_ms"] for r in reports)
        text(1290, top-23, f"Худший результат {worst:.{digits}f}".replace(".", ","), 19, "end")
    text(55, 785, "Номер канала · Для канала 1 исключены только секунды плановой паузы. Восстановление входит в расчёт.")
    svg.append("</g></svg>")
    (root/"channels.svg").write_text("\n".join(svg), encoding="utf-8")


if __name__ == "__main__":
    chart(Path(sys.argv[1]))
