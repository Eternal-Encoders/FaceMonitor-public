"""Plot row-normalized FER confusion matrices, retaining the eighth output."""
from pathlib import Path
import json
import sys

NAMES = ["Злость", "Презрение", "Отвращение", "Страх", "Радость", "Нейтральное", "Грусть", "Удивление"]


def chart(root):
    metrics = json.loads((root / "metrics.json").read_text())
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="800" viewBox="0 0 1440 800">',
             '<rect width="100%" height="100%" fill="#1d2027"/>',
             '<g font-family="Arial, sans-serif" fill="#fafafa">']

    def label(x, y, text, size=17, anchor="start"):
        lines.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{text}</text>')

    label(45, 59, "Как модели классифицируют выражения на FER2013", 36)
    label(45, 100, f'{metrics["total"]} фрагментов лиц 48 × 48 · доли внутри истинного класса, % · ответы CPU и DirectML совпали', 22)
    for k, model in enumerate(("afew", "vgaf")):
        x = 40 + k*710
        report = metrics["models"][model+"_cpu"]["expressions"]
        assert metrics["agreement"][model]["equal"] == metrics["total"]
        label(x, 164, f'{model.upper()}   {report["accuracy"]*100:.2f} %'.replace(".", ","), 27)
        label(x, 215, "Эталон ↓", 18)
        for j in range(8):
            label(x+177+j*63, 215, str(j+1), 18, "middle")
        y = 228
        for i, row in enumerate(report["confusion"]):
            if not sum(row):
                continue
            label(x, y+31, NAMES[i])
            for j, count in enumerate(row[:8]):
                value = count/sum(row)
                color = "#128368" if i==j else "#ac5537"
                left = x+147+j*63
                lines.append(f'<rect x="{left}" y="{y}" width="60" height="48" rx="4" fill="{color}" fill-opacity="{0.08+0.9*value**0.5}"/>')
                label(left+30, y+31, f"{100*value:.1f}".replace(".",","), 17,"middle")
            y += 52
    label(45, 647, "Столбцы показывают прогноз модели", 22)
    for i, name in enumerate(NAMES):
        label(45+340*(i%4), 693+34*(i//4), f"{i+1}   {name}", 19)
    label(45, 775, "У эталона нет класса «Презрение». Все такие ответы засчитаны как ошибки. Детекция и трекинг в этом опыте отключены.", 18)
    lines.append('</g></svg>')
    (root/"confusion.svg").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    chart(Path(sys.argv[1]))
