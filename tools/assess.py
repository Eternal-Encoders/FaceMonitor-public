"""Пересчитать результаты пилота или проверить три повтора по протоколу 20 источников."""
import argparse
import csv
import json
from pathlib import Path

from backend.runtime import CATALOG, detector_weight
from tools.load import NS, STAGE_COLUMNS, STAGES, check_profile, pinned_inputs, providers_for, stats


CAMERAS = set(range(1, 21))
PROTOCOL = dict(warmup=120, seconds=1800, channels=20, fps=5, limit_preview=False)
# Скрипт серии опрашивает часы каждые 250 мс. Разрешаем погрешность в два шага.
FAULT_TOLERANCE = NS // 2
DATA_ERRORS = (OSError, ValueError, TypeError, KeyError, csv.Error, OverflowError)


def read_json(path):
    if not path.is_file():
        raise ValueError(f"Отсутствует {path.name}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"Некорректный JSON в {path.name}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Ожидался объект в {path.name}")
    return data


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def evaluate(file, begin, end, fault, *, acceptance=False):
    pause = fault.get("pause_ns", end)
    resume = fault.get("resume_ns", end)
    if not begin <= pause <= resume <= end or resume - pause >= end - begin:
        raise ValueError("Некорректные границы окна или паузы")
    first = None
    age = []
    latency = []
    stages = {name: [] for name in STAGE_COLUMNS}
    faces = total = invalid = reconnects = planned = replaced = gaps = 0
    errors = changes = 0
    prev_connection = last_tick = last_replaced = None
    previous_ns = None
    last_frame = begin
    gap = 0
    with file.open(newline="") as stream:
        for row in csv.DictReader(stream):
            now = int(row["client_ns"])
            if acceptance:
                if previous_ns is None and not begin - PROTOCOL["warmup"] * NS <= now < begin:
                    raise ValueError("Нет событий в окне прогрева")
                if (previous_ns is not None and now < previous_ns) or now >= end:
                    raise ValueError("Нарушена последовательность времени в журнале")
                previous_ns = now
            if row["type"] == "error":
                errors += 1
            if not begin <= now < end:
                continue
            if row["type"] == "reconnecting":
                if pause <= now < resume and not planned:
                    planned = 1
                else:
                    reconnects += 1
            if row["type"] != "live_frame":
                continue
            # После сообщения об обрыве старое подключение уже не может выдавать кадры.
            connection = int(row["connection"])
            if acceptance and planned and (now < resume or (not changes and connection == prev_connection)):
                invalid += 1
            tick = int(row["tick"])
            skipped = int(row.get("superseded") or 0)
            if prev_connection == connection:
                if tick <= last_tick or skipped < last_replaced:
                    raise ValueError("Повтор кадра, обратный ход тактов или счётчика замен")
                replaced += skipped - last_replaced
                gaps += max(0, tick-last_tick-1)
            elif prev_connection is not None:
                changes += 1
                if acceptance and (not planned or now < resume):
                    invalid += 1
            prev_connection, last_tick, last_replaced = connection, tick, skipped
            if acceptance and row["analyzed"] not in ("0", "1"):
                raise ValueError("Неверный признак анализа кадра")
            if row["analyzed"] != "1":
                continue
            total += 1
            gap = max(gap, now-last_frame)
            last_frame = now
            sent = int(row["emit_ns"])
            received = int(row["received_ns"] or 0)
            if not 0 < sent <= received <= now:
                invalid += 1
            if pause <= now < resume:
                continue
            if sent >= resume and first is None:
                first = now
            faces += int(row["faces"])
            age.append((now-sent)/1e6)
            latency.append((now-received)/1e6)
            if STAGE_COLUMNS[0] in row:
                values = [int(row[name]) for name in STAGE_COLUMNS]
                if (min(values) < 0 or sum(values[:len(STAGES)]) != now - received
                        or values[-2] > values[2] or values[-1] > values[4]):
                    raise ValueError("Длительности этапов расходятся с метками времени")
                for name, value in zip(STAGE_COLUMNS, values):
                    stages[name].append(value / 1e6)
    gap = max(gap, end-last_frame)
    age_ms = stats(age)
    fps = len(age)*NS/(end-begin-(resume-pause))
    profile = {name.removesuffix("_ns"): stats(values) for name, values in stages.items() if values}
    return dict(fps=fps, full_fps=total*NS/(end-begin), total=total, faces_outside_pause=faces,
                stages_ms=profile,
                age_ms=age_ms, latency_ms=stats(latency), invalid=invalid, gap_ms=gap/1e6,
                planned=planned, unexpected=reconnects, superseded=replaced, tick_gaps=gaps,
                error_events=errors, connection_changes=changes,
                recovery_ms=(first-resume)/1e6 if first else None,
                passed=bool(fps >= 4.75 and age_ms and age_ms["p95"] <= 500 and not invalid
                            and not errors and not reconnects and (not fault or (first and planned))
                            and (not acceptance or changes == planned)))


def check_stand(folder, cfg, result):
    server_path = folder.parent / "server.json"
    server = read_json(server_path) if server_path.exists() else {}
    stand = cfg.get("stand")
    version = server.get("probe_version", 1)
    if type(version) is not int or version not in (1, 2, 3):
        raise ValueError("Неизвестная версия стенда")
    if version < 3 and cfg["model"] not in ("afew", "vgaf"):
        raise ValueError("Для новой модели требуется стенд с проверкой профиля")
    # У первых серий не было автоматического снимка. Сохраняем пересчёт этих журналов.
    if not stand and not cfg.get("check_stand") and version == 1:
        return
    if not isinstance(stand, dict) or stand != result.get("stand_after") or stand.get("server") != server:
        raise ValueError("Не совпадают снимки стенда до и после опыта или настройки сервера")
    if version == 3 or "profile" in stand:
        saved = read_json(folder / "config.json")
        if saved != cfg:
            raise ValueError("config.json расходится с result.json")
        for snapshot in (saved["stand"], stand, result["stand_after"]):
            check_profile(cfg["model"], cfg["device"], snapshot.get("profile"))
    providers = providers_for(cfg["device"], server)
    if (stand["provider"] not in providers or stand["model_file"] != CATALOG[cfg["model"]]
            or stand["detector_file"] != detector_weight(cfg["model"])):
        raise ValueError("Провайдер или файлы весов расходятся с выбранной моделью")
    for path, digest in pinned_inputs(cfg["model"]).items():
        if stand["sha256"][path.name] != digest:
            raise ValueError(f"В снимке стенда отличается SHA-256 файла {path.name}")
    for path in ("backend/video.py", "tools/load.py"):
        digest = stand["sha256"][path]
        if not isinstance(digest, str) or len(digest) != 64 or len(bytes.fromhex(digest)) != 32:
            raise ValueError(f"В снимке стенда нет корректной суммы SHA-256 для {path}")


def check_protocol(folder, cfg, fault):
    if read_json(folder / "config.json") != cfg:
        raise ValueError("config.json расходится с result.json")
    for key, expected in PROTOCOL.items():
        if type(cfg.get(key)) is not type(expected) or cfg[key] != expected:
            raise ValueError(f"Для приёмки требуется {key}={expected}")
    if cfg["model"] not in CATALOG or cfg["device"] not in ("cpu", "gpu") or not cfg["host"]:
        raise ValueError("Не определена модель, устройство или система")
    begin, end = cfg["start_ns"], cfg["end_ns"]
    if type(begin) is not int or type(end) is not int or end-begin != PROTOCOL["seconds"] * NS:
        raise ValueError("По меткам времени окно наблюдения должно составлять 1800 с")
    pause, resume = fault["pause_ns"], fault["resume_ns"]
    if type(pause) is not int or type(resume) is not int or (
            abs(pause - (begin + end) // 2) > FAULT_TOLERANCE or abs(resume - pause - 5 * NS) > FAULT_TOLERANCE):
        raise ValueError("В fault.json требуется пауза 5 с с начала второй половины опыта, допуск ±0,5 с")

    # Клиент записывает ресурсы с прогрева до первого замера после окончания опыта.
    with (folder / "resources.csv").open(newline="") as stream:
        times = [int(row["client_ns"]) for row in csv.DictReader(stream)
                 if row["cpu_pct"] and row["ram_used_mib"]]
    if not times or not begin - cfg["warmup"] * NS <= times[0] < begin or times[-1] < end or not any(
            begin <= t < end for t in times):
        raise ValueError("В resources.csv нет замеров за прогрев, наблюдение или окончание опыта")
    expected_files = {f"camera-{n:02}.csv" for n in CAMERAS}
    actual_files = {p.name for p in folder.glob("camera-*.csv") if p.is_file()}
    if expected_files != actual_files:
        raise ValueError(f"Расхождение в составе журналов камер {sorted(expected_files ^ actual_files)}")


def assess(folder, *, acceptance=False):
    result = read_json(folder / "result.json")
    cfg = result["config"]
    check_stand(folder, cfg, result)
    fault_file = folder / "fault.json"
    fault = read_json(fault_file) if acceptance or fault_file.exists() else {}
    channels = result["channels"]
    ids = [channel["camera"] for channel in channels]
    if not ids or any(type(n) is not int or n not in CAMERAS for n in ids) or len(set(ids)) != len(ids):
        raise ValueError("Ожидались уникальные номера камер от 1 до 20")
    if acceptance:
        if set(ids) != CAMERAS:
            raise ValueError(f"Нет результатов камер {sorted(CAMERAS - set(ids))}")
        check_protocol(folder, cfg, fault)
    evaluated = []
    errors = []
    for channel in sorted(channels, key=lambda x: x["camera"]):
        n = channel["camera"]
        try:
            row = evaluate(folder / f"camera-{n:02}.csv", cfg["start_ns"], cfg["end_ns"],
                           fault if n == 1 else {}, acceptance=acceptance)
        except DATA_ERRORS as exc:
            raise ValueError(f"Камера №{n}, ошибка журнала {exc}") from exc
        events = channel.get("events", {})
        if (cfg.get("stand") and cfg["stand"]["server"]["profile"] and row["total"] and not row["stages_ms"]):
            raise ValueError(f"Камера №{n}, в журнале нет времени этапов анализа")
        if (row["total"] != channel["frames"] or channel["failure"] is not None
                or channel["missing_stamps"] != 0 or row["error_events"] or not isinstance(events, dict)
                or events.get("error", 0) != 0 or (acceptance and (
                    events.get("analyzed", 0) != row["total"]
                    or events.get("reconnecting", 0) != row["planned"] + row["unexpected"]))):
            row["passed"] = False
            errors.append(f"Камера №{n}, ошибка подписки, сообщения, меток времени или счётчика кадров")
        elif not row["passed"]:
            errors.append(f"Камера №{n} не прошла отбор, см. показатели в assessment.json")
        evaluated.append(dict(camera=n, **row))
    worst = min(evaluated, key=lambda x: x["fps"])
    max_age = max((x["age_ms"]["p95"] for x in evaluated if x["age_ms"]), default=None)
    summary = dict(mode="acceptance_trial" if acceptance else "pilot", errors=errors,
                   channels=evaluated, worst=worst["camera"], min_fps=worst["fps"], max_p95_ms=max_age,
                   unexpected=sum(x["unexpected"] for x in evaluated),
                   strict_5fps_channels=sum(x["fps"] >= 5 for x in evaluated),
                   passed_channels=sum(x["passed"] for x in evaluated),
                   passed=len(evaluated)==20 and all(x["passed"] for x in evaluated))
    save_json(folder / "assessment.json", summary)
    return cfg, {k: v for k, v in summary.items() if k != "channels"}


def assess_series(root, *, acceptance=False):
    if not root.is_dir():
        raise ValueError(f"Нет каталога серии {root}")
    trials = []
    errors = []
    if acceptance:
        folders = sorted(p for p in root.iterdir() if p.is_dir())
        if len(folders) != 3:
            errors.append(f"Для приёмки нужны три повтора, найдено {len(folders)}")
        try:
            server = read_json(root / "server.json")
            if (type(server.get("opencv_threads")) is not int or server["opencv_threads"] < 1
                    or type(server.get("batch_dml")) is not bool):
                errors.append("В server.json нужны число потоков OpenCV и флаг batch_dml")
        except DATA_ERRORS as exc:
            errors.append(str(exc))
    else:
        folders = sorted(p.parent for p in root.glob("*/result.json"))
        if not folders:
            errors.append("Нет результатов пилотных запусков")
    reference = None
    windows = []
    for folder in folders:
        try:
            cfg, summary = assess(folder, acceptance=acceptance)
        except DATA_ERRORS as exc:
            errors.append(f"{folder.name} — неполные или ошибочные данные. {exc}")
            trials.append(dict(folder=folder.name, passed=False, errors=[str(exc)]))
            continue
        trials.append(dict(folder=folder.name, **summary))
        if acceptance:
            identity = (cfg["model"], cfg["device"], cfg["host"], cfg.get("stand"))
            if reference is None:
                reference = identity
            elif identity != reference:
                errors.append(f"{folder.name} — модель, устройство, стенд или хеши отличаются от первого повтора")
            windows.append((cfg["start_ns"] - cfg["warmup"] * NS, cfg["end_ns"]))
            errors.extend(f"{folder.name} — {error}" for error in summary["errors"])
        print(f"{folder} — прошли отбор {summary['passed_channels']}/20, "
              f"достигли 5 FPS {summary['strict_5fps_channels']}/20, "
              f"минимум {summary['min_fps']:.3f}, худший p95 {summary['max_p95_ms']} мс")

    if acceptance:
        windows.sort()
        if any(start < prev_end for (_, prev_end), (start, _) in zip(windows, windows[1:])):
            errors.append("Временные окна повторов с учётом прогрева пересекаются")
        report = dict(passed=not errors and all(t["passed"] for t in trials), trials=trials, errors=errors,
                      passed_channels=sum(t.get("passed_channels", 0) for t in trials),
                      strict_5fps_channels=sum(t.get("strict_5fps_channels", 0) for t in trials))
        save_json(root / "acceptance.json", report)
        print(f"{root} — приёмка " + ("пройдена" if report["passed"] else "не пройдена"))
    for error in errors:
        print(f"{root} — {error}")
    return report["passed"] if acceptance else not errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acceptance", action="store_true", help="Проверить приёмку по трём длительным повторам")
    parser.add_argument("series", type=Path, nargs="+")
    args = parser.parse_args(argv)
    success = True
    for root in args.series:
        try:
            if not assess_series(root, acceptance=args.acceptance):
                success = False
        except DATA_ERRORS as exc:
            print(f"{root} — ошибка проверки серии. {exc}")
            success = False
    return int(not success)


if __name__ == "__main__":
    raise SystemExit(main())
