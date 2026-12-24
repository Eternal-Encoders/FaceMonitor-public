"""Generate a per-camera CSV and an SVG chart from a browser run."""
import csv
import json
import sys
from pathlib import Path


def summarize(path: Path):
    run = json.loads(path.read_text(encoding="utf-8"))
    sample = run["samples"][-1]
    seconds = sample["ms"] / 1000
    values = sample["frames"]
    if seconds <= 0 or len(values) != 20 or any(type(n) is not int or n < 0 for n in values):
        raise ValueError("Expected 20 non-negative counters over a positive time interval")
    with path.with_name("channels.csv").open("w", encoding="utf-8", newline="") as out:
        rows = csv.writer(out)
        rows.writerow(["camera", "seconds", "received_analyzed", "events_per_second"])
        for i, count in enumerate(values, 1):
            rows.writerow([i, seconds, count, count / seconds])
    # Plot integer counts at the end of the observation window.
    lo, hi = min(values), max(values)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="350" viewBox="0 0 1060 350">',
           '<rect width="100%" height="100%" fill="#191c24"/>',
           '<g fill="#f3f5fa" font-family="Arial, sans-serif" font-size="18">',
           '<text x="35" y="46" font-size="27">События анализа, полученные браузером</text>',
           f'<text x="35" y="80">20 имитаторов MJPEG без лиц · {seconds:.3f} с · от {lo/seconds:.5f} до {hi/seconds:.5f} события/с</text>']
    for n in sorted(set(values)):
        y = 245 - 120 * (n - lo) / max(hi - lo, 1)
        svg.append(f'<path d="M92 {y} H1026" stroke="#525869"/><text x="36" y="{y+6}">{n}</text>')
        for i, count in enumerate(values, 1):
            if count == n:
                x = 102 + 48 * (i - 1)
                svg.append(f'<circle cx="{x}" cy="{y}" r="8" fill="#67dcca"/>')
                svg.append(f'<text x="{x}" y="286" text-anchor="middle">{i}</text>')
    svg.append('<text x="35" y="326">Номер источника</text></g></svg>')
    path.with_name("channels.svg").write_text("\n".join(svg), encoding="utf-8")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
