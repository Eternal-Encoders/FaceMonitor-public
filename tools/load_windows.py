"""Разбить длительные повторы на пятиминутные интервалы после tools.assess --acceptance."""
import argparse
import csv
from pathlib import Path

from tools.assess import CAMERAS, DATA_ERRORS, PROTOCOL, check_protocol, read_json
from tools.load import NS, stats


MINUTES = 5
STEP = MINUTES * 60 * NS
WINDOWS = range(PROTOCOL["seconds"] * NS // STEP)


def channel_windows(folder, channel, start, end, fault):
    number = channel["camera"]
    pause, resume = (fault["pause_ns"], fault["resume_ns"]) if number == 1 else (end, end)
    ages = [[] for _ in WINDOWS]
    gaps = [0 for _ in WINDOWS]
    last = start
    total = 0
    with (folder / f"camera-{number:02}.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["type"] != "live_frame" or row["analyzed"] != "1":
                continue
            now = int(row["client_ns"])
            if not start <= now < end:
                continue
            i = (now - start) // STEP
            # Весь разрыв относим к окну получения следующего результата, включая кадры во время паузы.
            gaps[i] = max(gaps[i], now - last)
            last = now
            total += 1
            if not pause <= now < resume:
                ages[i].append((now - int(row["emit_ns"])) / 1e6)
    gaps[-1] = max(gaps[-1], end - last)

    durations = []
    for i in WINDOWS:
        left = start + i * STEP
        excluded = max(0, min(left + STEP, resume) - max(left, pause))
        durations.append(STEP - excluded)
    if (total != channel["total"] or sum(durations) != end - start - (resume - pause)
            or sum(map(len, ages)) * NS / sum(durations) != channel["fps"]
            or max(gaps) / 1e6 != channel["gap_ms"]):
        raise ValueError(f"{folder.name}, камера №{number} — журнал расходится с assessment.json")
    for i in WINDOWS:
        yield dict(camera=number, excluded_ns=STEP - durations[i], fps=len(ages[i]) * NS / durations[i],
                   p95=stats(ages[i])["p95"] if ages[i] else None, gap_ms=gaps[i] / 1e6)


def trial_windows(folder):
    cfg = read_json(folder / "result.json")["config"]
    fault = read_json(folder / "fault.json")
    check_protocol(folder, cfg, fault)
    report = read_json(folder / "assessment.json")
    channels = report["channels"]
    if report["mode"] != "acceptance_trial" or sorted(c["camera"] for c in channels) != sorted(CAMERAS):
        raise ValueError(f"{folder.name} — нужна сводка приёмки по всем 20 каналам")
    start, end = cfg["start_ns"], cfg["end_ns"]
    cpu = [[] for _ in WINDOWS]
    with (folder / "resources.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            now = int(row["client_ns"])
            if start <= now < end and row["cpu_pct"]:
                cpu[(now - start) // STEP].append(float(row["cpu_pct"]))

    windows = [[] for _ in WINDOWS]
    for channel in channels:
        for i, metrics in enumerate(channel_windows(folder, channel, start, end, fault)):
            windows[i].append(metrics)
    for i, rows in enumerate(windows):
        system = stats(cpu[i])
        slow = min(r["fps"] for r in rows)
        p95 = [r["p95"] for r in rows if r["p95"] is not None]
        oldest = max(p95, default=None)
        gap = max(r["gap_ms"] for r in rows)

        def cameras(key, value):
            return " ".join(str(r["camera"]) for r in rows if value is not None and r[key] == value)

        yield dict(trial=folder.name, from_min=i * MINUTES, to_min=(i + 1) * MINUTES,
                   excluded_s_01=sum(r["excluded_ns"] for r in rows) / NS,
                   min_fps=slow, min_fps_cameras=cameras("fps", slow),
                   below_4_75_fps=sum(r["fps"] < 4.75 for r in rows),
                   max_p95_ms=oldest, max_p95_cameras=cameras("p95", oldest),
                   above_500_ms=sum(age > 500 for age in p95), missing_p95=len(rows) - len(p95),
                   max_gap_ms=gap, max_gap_cameras=cameras("gap_ms", gap),
                   cpu_samples=len(cpu[i]), cpu_p50_pct=system["p50"] if system else None,
                   cpu_p95_pct=system["p95"] if system else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", type=Path, help="Каталог трёх длительных повторов")
    root = parser.parse_args().series
    try:
        trials = sorted(path.parent for path in root.glob("*/assessment.json"))
        if len(trials) != 3:
            raise ValueError("Нужны три полных повтора после tools.assess --acceptance")
        rows = [row for folder in trials for row in trial_windows(folder)]
        output = root / "windows.csv"
        with output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    except DATA_ERRORS as exc:
        parser.error(f"Ошибка расчёта по интервалам — {exc}")
    below = sum(row["below_4_75_fps"] > 0 for row in rows)
    above = sum(row["above_500_ms"] > 0 for row in rows)
    print(f"{output} — из {len(rows)} интервалов в {below} минимум ниже 4,75 события/с, "
          f"в {above} максимум измеренного p95 выше 500 мс.")


if __name__ == "__main__":
    main()
