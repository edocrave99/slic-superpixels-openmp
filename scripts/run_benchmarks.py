#!/usr/bin/env python3
"""Lancia il programma slic molte volte e registra i tempi (un file CSV per ogni esperimento).

Esempi:
    python scripts/run_benchmarks.py --estimate --experiments scaling      # stima della durata, senza misurare
    python scripts/run_benchmarks.py --experiments scaling                 # misure con le ripetizioni del file di configurazione
    python scripts/run_benchmarks.py --experiments scaling --reps 20       # stesso esperimento con 20 ripetizioni

Metodo (come da traccia del corso):
  - ogni esecuzione è un processo nuovo; il tempo è quello misurato dal programma stesso (senza caricare il file);
  - le prime esecuzioni di ogni configurazione (riscaldamento) si scartano;
  - le configurazioni si ALTERNANO a ogni ripetizione, in ordine casuale riproducibile, così la temperatura
    e la frequenza del processore pesano allo stesso modo su tutte;
  - il checksum delle etichette di ogni esecuzione viene confrontato con quello della versione sequenziale.
"""

# Lettura degli argomenti da riga di comando.
import argparse
# Scrittura dei file CSV.
import csv
# Prodotto cartesiano: tutte le combinazioni di più liste di valori.
import itertools
# Scrittura di informazioni in JSON.
import json
import math
import re
# Variabili d'ambiente e identificativo del processo.
import os
# Ordine casuale riproducibile delle configurazioni.
import random
# Ricerca di programmi nel PATH (caffeinate).
import shutil
# Esecuzione del programma slic.
import subprocess
# Informazioni sull'interprete (sistema operativo).
import sys
# Misura dei tempi di esecuzione dello script.
import time
# Data e ora.
from datetime import datetime
# Percorsi di file.
from pathlib import Path

import common


def expand_images(spec, image_dir):
    """Elenco delle immagini di un esperimento: una lista di nomi, oppure "glob:<schema>" per un insieme di file."""
    if isinstance(spec, str) and spec.startswith("glob:"):
        files = sorted(Path(image_dir).glob(spec[5:]))
        return [str(f.relative_to(image_dir)) for f in files]
    return list(spec)


def resolve_threads(spec, cores, classes):
    """Traduce la specifica dei thread: "auto" (elenco completo), "cores" (tutti i core) o una lista di numeri."""
    if spec == "auto":
        return common.thread_list(cores, classes)
    if spec == "cores":
        return [cores]
    if spec == "one_and_cores":
        return sorted({1, cores})
    return [int(t) for t in spec]


def make_configs(exp, defaults, cores, classes, image_dir):
    """Tutte le configurazioni di un esperimento: per ogni immagine e parametro, una sequenziale più le OpenMP."""
    images = expand_images(exp["images"], image_dir)
    if not images:
        raise SystemExit("Nessuna immagine trovata per l'esperimento (controlla 'images' nel file di configurazione).")
    threads = resolve_threads(exp.get("threads", "cores"), cores, classes)
    schedules = exp.get("schedules", ["static"])
    chunks = exp.get("chunks", [0])
    tiles = exp.get("tiles", [0])
    ks = exp.get("K", [defaults["K"]])
    ms = exp.get("m", [defaults["m"]])
    its = exp.get("iterations", [defaults["iterations"]])
    configs = []
    for image in images:
        for k, m, it in itertools.product(ks, ms, its):
            # Riferimento sequenziale per questa immagine e questi parametri (serve per lo speedup).
            configs.append(dict(image=image, version="seq", threads=1, schedule="none", chunk=0, tile=0,
                                K=k, m=m, iterations=it))
            # Versioni OpenMP: tutte le combinazioni di thread, scheduling, chunk e tile.
            for t, s, c, tl in itertools.product(threads, schedules, chunks, tiles):
                # Evita configurazioni di scheduling ridondanti.
                if s in ("dynamic", "guided") and c == 0:
                    continue
                # Lo scheduling auto non richiede un chunk esplicito.
                if s == "auto" and c != 0:
                    continue
                configs.append(dict(image=image, version="omp", threads=t, schedule=s, chunk=c, tile=tl,
                                    K=k, m=m, iterations=it))
    # Layout e SIMD sono fattori indipendenti, variati nello stesso esperimento.
    layouts = exp.get("layout_executables")
    if layouts:
        return [
            dict(c, layout=layout, vectorization=mode,
                 executable=str(common.ROOT / path))
            for layout, modes in layouts.items()
            for mode, path in modes.items()
            for c in configs
        ]

    executables = exp.get("executables")

    if executables:
        return [
            dict(c, layout="SOA", vectorization=mode,
                executable=str(common.ROOT / path))
            for mode, path in executables.items()
            for c in configs
        ]

    return [dict(c, layout="SOA", vectorization="EXPLICIT") for c in configs]


def build_command(exe, image_path, cfg):
    """Riga di comando del programma per una configurazione."""
    exe = cfg.get("executable", exe)
    cmd = [str(exe), str(image_path), str(cfg["K"]), str(cfg["m"]), str(cfg["iterations"])]
    if cfg["version"] == "omp":
        cmd += ["--version", "omp", "--threads", str(cfg["threads"]), "--schedule", cfg["schedule"],
                "--chunk", str(cfg["chunk"]), "--tile", str(cfg["tile"])]
    cmd.append("--csv")
    return cmd


def run_once(cmd, header):
    """Esegue il programma una volta e restituisce la riga CSV letta come dizionario {colonna: valore}."""
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("Il programma è terminato con errore (%d): %s\n%s" % (proc.returncode, " ".join(cmd), proc.stderr))
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if len(lines) != 1:
        raise RuntimeError("Attesa esattamente una riga CSV: %s" % lines)
    values = next(csv.reader(lines))
    if len(values) != len(header):
        raise RuntimeError("Riga CSV inattesa (%d campi invece di %d): %s" % (len(values), len(header), lines))
    return dict(zip(header, values))


def validate_row(row, cfg):
    """Controlla i parametri effettivi e i tempi prima di registrare una misura."""
    expected = {"version": cfg["version"], "threads": cfg["threads"], "K": cfg["K"],
                "iterations": cfg["iterations"], "schedule": cfg["schedule"]}
    for key, value in expected.items():
        if str(value) != row[key]:
            raise RuntimeError("CSV non coerente: %s atteso %r, trovato %r" % (key, value, row[key]))
    if not math.isclose(float(row["m"]), float(cfg["m"]), rel_tol=1e-7):
        raise RuntimeError("CSV: compattezza m diversa da quella richiesta")
    tile = (cfg["tile"] or int(row["S"])) if cfg["version"] == "omp" else 0
    if int(row["tile"]) != tile or (cfg["chunk"] > 0 and int(row["chunk"]) != cfg["chunk"]):
        raise RuntimeError("CSV: tile o chunk diverso da quello richiesto")
    if (int(row["width"]) <= 0 or int(row["height"]) <= 0 or
            int(row["pixels"]) != int(row["width"]) * int(row["height"]) or
            int(row["clusters"]) <= 0 or int(row["S"]) <= 0):
        raise RuntimeError("CSV: geometria o numero di cluster non valido")
    for field in ("t_lab", "t_init", "t_assign", "t_update", "t_conn", "t_slic", "cpu_lab", "cpu_slic"):
        value = float(row[field])
        if not math.isfinite(value) or value < 0:
            raise RuntimeError("CSV: tempo non valido in " + field)
    if float(row["t_slic"]) <= 0 or not re.fullmatch(r"[0-9a-f]{16}", row["checksum"]):
        raise RuntimeError("CSV: tempo SLIC nullo o checksum non valido")


def start_caffeinate():
    """Su macOS impedisce al Mac di addormentarsi mentre lo script è in esecuzione."""
    if sys.platform == "darwin" and shutil.which("caffeinate"):
        return subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    return None


def fmt_time(seconds):
    """Formatta una durata in secondi come mm:ss oppure hh:mm:ss."""
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return "%d:%02d:%02d" % (h, m, s) if h else "%02d:%02d" % (m, s)


def estimate(name, configs, exe, image_dir, reps, warmup, header):
    """Esegue UNA volta ogni configurazione e stima la durata totale dell'esperimento."""
    total = 0.0
    per_run = []
    for cfg in configs:
        cmd = build_command(exe, Path(image_dir) / cfg["image"], cfg)
        t0 = time.perf_counter()
        row = run_once(cmd, header)
        validate_row(row, cfg)
        per_run.append(time.perf_counter() - t0)
    total = sum(per_run) * (reps + warmup)
    print("[%s] %d configurazioni x (%d riscaldamento + %d ripetizioni) = %d esecuzioni; durata di un giro %s; "
          "STIMA TOTALE %s" % (name, len(configs), warmup, reps, len(configs) * (reps + warmup),
                               fmt_time(sum(per_run)), fmt_time(total)))
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(common.ROOT / "scripts" / "benchmark_config.json"),
                        help="file di configurazione degli esperimenti")
    parser.add_argument("--experiments", nargs="+", required=True, help="nomi degli esperimenti da eseguire")
    parser.add_argument("--reps", type=int, help="numero di ripetizioni (sostituisce quello del file di configurazione)")
    parser.add_argument("--warmup", type=int, help="esecuzioni di riscaldamento scartate, per ogni configurazione")
    parser.add_argument("--exe", help="percorso del programma slic (predefinito: quello del file di configurazione)")
    parser.add_argument("--estimate", action="store_true", help="stima la durata senza registrare misure")
    parser.add_argument("--keep-going", action="store_true",
                        help="diagnostica: continua in caso di checksum errato, ma conserva solo il file .partial")
    parser.add_argument("--no-caffeinate", action="store_true", help="non impedire al Mac di addormentarsi")
    parser.add_argument("--out", default=str(common.ROOT / "results"), help="cartella dei risultati")
    args = parser.parse_args()

    cfg = common.load_config(args.config)
    exe = Path(args.exe) if args.exe else common.ROOT / cfg["executable"]
    if not exe.is_absolute():
        exe = common.ROOT / exe
    image_dir = common.ROOT / cfg.get("image_dir", "images")
    warmup = args.warmup if args.warmup is not None else cfg.get("warmup", 2)
    if warmup < 0 or (args.reps is not None and args.reps <= 0):
        parser.error("reps deve essere positivo e warmup non negativo")
    if len(set(args.experiments)) != len(args.experiments):
        parser.error("ogni esperimento va indicato una sola volta")
    cores, classes = common.detect_cores()
    print("Macchina: %d core fisici (per tipo: %s); thread 'auto': %s" %
          (cores, classes or "n.d.", common.thread_list(cores, classes)))

    # Costruisce le configurazioni degli esperimenti scelti.
    selected = []
    for name in args.experiments:
        if name not in cfg["experiments"]:
            raise SystemExit("Esperimento sconosciuto: %s (disponibili: %s)" % (name, ", ".join(cfg["experiments"])))
        exp = cfg["experiments"][name]
        if args.exe and (exp.get("executables") or exp.get("layout_executables")):
            raise SystemExit(
                "--exe non compatibile con esperimenti a più eseguibili"
            )
        reps = args.reps if args.reps is not None else exp.get("repetitions", 30)
        if reps <= 0:
            raise SystemExit("Numero di ripetizioni non valido: " + name)
        configs = make_configs(exp, cfg["defaults"], cores, classes, image_dir)
        if args.exe:
            # Una build esplicita deve comunque essere verificabile dalla cache CMake.
            settings = common.build_info(exe)["configurazione_cmake"]
            for c in configs:
                c["layout"] = settings.get("SLIC_LAYOUT", "unknown")
                c["vectorization"] = settings.get("SLIC_VECTORIZATION", "unknown")
        if not configs or len({json.dumps(c, sort_keys=True) for c in configs}) != len(configs):
            raise SystemExit("Configurazioni vuote o duplicate: " + name)
        for c in configs:
            if not (image_dir / c["image"]).is_file():
                raise SystemExit("Immagine non trovata: " + str(image_dir / c["image"]))
            if c["threads"] <= 0:
                raise SystemExit("Numero di thread non positivo: " + str(c))
        selected.append((name, exp, configs, reps))

    # Un riferimento sequenziale comune per tutti i confronti di correttezza.
    # Verifica TUTTE le build (anche vectorization e gli esperimenti ordinari).
    exe = exe.resolve()
    variants = {(str(Path(c.get("executable", exe)).resolve()), c["layout"], c["vectorization"])
                for _, _, configs, _ in selected for c in configs}
    used_exes = sorted({path for path, _, _ in variants})
    all_exes = list(dict.fromkeys([str(exe), *used_exes]))
    builds = {}
    header = None
    required = {"version", "threads", "schedule", "chunk", "tile", "K", "m", "iterations",
                "width", "height", "pixels", "clusters", "S", "t_lab", "t_init", "t_assign",
                "t_update", "t_conn", "t_slic", "cpu_lab", "cpu_slic", "checksum"}
    for path in all_exes:
        if not Path(path).is_file() or not os.access(path, os.X_OK):
            raise SystemExit("Programma non trovato o non eseguibile: " + path)
        builds[path] = common.build_info(path)
        settings = builds[path]["configurazione_cmake"]
        if settings.get("CMAKE_BUILD_TYPE") != "Release" or settings.get("SANITIZE") != "":
            raise SystemExit("Per i benchmark serve una build Release senza sanitizer: " + path)
        if settings.get("SLIC_LAYOUT") not in ("SOA", "AOS") or settings.get("SLIC_VECTORIZATION") not in ("OFF", "AUTO", "EXPLICIT"):
            raise SystemExit("Layout/SIMD non identificabili nella cache CMake: " + path)
        current_header = subprocess.run([path, "--csv-header"], capture_output=True,
                                        text=True, check=True).stdout.strip().split(",")
        if set(current_header) != required or len(current_header) != len(required):
            raise SystemExit("Formato CSV non aggiornato; ricompilare " + path)
        if header is None:
            header = current_header
        elif header != current_header:
            raise SystemExit("Intestazioni CSV incompatibili tra gli eseguibili")
    for path, layout, mode in sorted(variants):
        settings = builds[path]["configurazione_cmake"]
        if settings["SLIC_LAYOUT"] != layout or settings["SLIC_VECTORIZATION"] != mode:
            raise SystemExit("Build non coerente: %s (attesi %s/%s, trovati %s/%s)" %
                             (path, layout, mode, settings["SLIC_LAYOUT"], settings["SLIC_VECTORIZATION"]))
    if not args.exe and (builds[str(exe)]["configurazione_cmake"]["SLIC_LAYOUT"],
                         builds[str(exe)]["configurazione_cmake"]["SLIC_VECTORIZATION"]) != ("SOA", "EXPLICIT"):
        raise SystemExit("L'eseguibile predefinito deve essere SoA/EXPLICIT")

    # Modalità stima: esegue un giro per ogni esperimento e si ferma.
    if args.estimate:
        grand = 0.0
        for name, exp, configs, reps in selected:
            grand += estimate(name, configs, exe, image_dir, reps, warmup, header)
        print("STIMA COMPLESSIVA: %s (approssimativa; escluso il calcolo dei riferimenti sequenziali)" % fmt_time(grand))
        return

    # Cartelle e informazioni sul sistema, salvate insieme ai dati.
    session = datetime.now().strftime("%Y%m%d-%H%M%S")
    raw_dir = Path(args.out) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    info = common.system_info(used_exes[0])
    info["eseguibili"] = used_exes
    info["eseguibile_riferimento"] = str(exe)
    info["compilazioni"] = list(builds.values())
    # Impronta dei file effettivamente utilizzati: riproducibilità anche per mosaici grandi.
    input_files = sorted({c["image"] for _, _, configs, _ in selected for c in configs})
    info["immagini"] = [{"file": name, "bytes": (image_dir / name).stat().st_size,
                         "sha256": common.file_sha256(image_dir / name)} for name in input_files]
    manifest = image_dir / "bench" / "bench_manifest.json"
    if manifest.is_file():
        info["manifest_mosaico"] = common.load_config(manifest)
    info["configurazione"] = cfg
    info["ripetizioni"] = {
        name: reps for name, exp, configs, reps in selected
    }
    info.update({"sessione": session, "esperimenti": args.experiments, "riscaldamento": warmup,
                 "seed": cfg.get("seed", 0)})
    (raw_dir / ("system_%s.json" % session)).write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    caff = None if args.no_caffeinate else start_caffeinate()
    rnd = random.Random(cfg.get("seed", 0))
    reference = {}   # checksum di riferimento per (immagine, K, m, iterazioni)
    try:
        for name, exp, configs, reps in selected:
            out_path = raw_dir / ("%s_%s.csv" % (name, session))
            partial_path = out_path.with_suffix(".csv.partial")
            columns = [
                "experiment", "session", "image",
                "rep", "order", "timestamp",
                "layout", "vectorization", "executable",
                "requested_chunk", "requested_tile", "checksum_ok"
            ] + header
            print("\n[%s] %d configurazioni, %d ripetizioni (+%d di riscaldamento) -> %s" %
                  (name, len(configs), reps, warmup, out_path))

            # Calcola i checksum sequenziali di riferimento.
            print("  Calcolo dei checksum di riferimento sequenziali...")

            for c in configs:
                key = (c["image"], c["K"], c["m"], c["iterations"])

                if key not in reference:
                    seq_cfg = dict(c, version="seq", executable=exe)

                    seq_row = run_once(
                        build_command(
                            exe, image_dir / c["image"], seq_cfg
                        ),
                        header
                    )

                    validate_row(seq_row, dict(seq_cfg, threads=1, schedule="none", chunk=0, tile=0))
                    reference[key] = seq_row["checksum"]
            t_start = time.perf_counter()
            invalid = False
            with open(partial_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
                writer.writeheader()
                # Ciclo esterno: le ripetizioni (da -warmup a reps-1; i numeri negativi sono il riscaldamento).
                for rep in range(-warmup, reps):
                    order = configs[:]
                    rnd.shuffle(order)          # configurazioni alternate, in ordine casuale riproducibile
                    for idx, c in enumerate(order):
                        row = run_once(build_command(exe, image_dir / c["image"], c), header)
                        validate_row(row, c)
                        # Controllo di correttezza: stesse etichette della versione sequenziale.
                        key = (c["image"], c["K"], c["m"], c["iterations"])
                        ref = reference[key]
                        checksum_ok = row["checksum"] == ref
                        if not checksum_ok:
                            invalid = True
                            message = "ERRORE: checksum diverso (%s invece di %s) per %s\nConfigurazione: %s" % (row["checksum"], ref, key, c)
                            if not args.keep_going:
                                raise SystemExit(message)
                            print(message, file=sys.stderr)
                        if rep >= 0:
                            record = {
                                "experiment": name,
                                "session": session,
                                "image": c["image"],
                                "rep": rep,
                                "order": idx,
                                "timestamp": datetime.now().isoformat(timespec="seconds"),
                                "requested_chunk": c["chunk"],
                                "requested_tile": c["tile"],
                                "checksum_ok": int(checksum_ok)
                            }

                            record["layout"] = c["layout"]
                            record["vectorization"] = c["vectorization"]
                            record["executable"] = str(c.get("executable", exe))

                            record.update(row)
                            writer.writerow(record)
                            f.flush()

                    done = rep + warmup + 1
                    total_rounds = reps + warmup
                    elapsed = time.perf_counter() - t_start
                    eta = elapsed / done * (total_rounds - done)
                    label = "riscaldamento" if rep < 0 else "ripetizione %d/%d" % (rep + 1, reps)
                    print("  [%s] %s - trascorsi %s, restano circa %s" % (name, label, fmt_time(elapsed), fmt_time(eta)),
                          flush=True)
            # Non pubblica né sostituisce dati validi se anche una sola misura è errata.
            if invalid:
                raise SystemExit("Esperimento non valido: lasciato il CSV diagnostico .partial")
            # Rende disponibili i nuovi risultati completati.
            partial_path.replace(out_path)
            # Elimina i risultati precedenti dello stesso esperimento.
            for old_path in raw_dir.glob(f"{name}_????????-??????.csv"):
                if old_path != out_path:
                    old_path.unlink()
        print("\nFatto. Dati grezzi in %s. Poi: python scripts/analyze.py" % raw_dir)
    except KeyboardInterrupt:
        print("\nInterrotto: i dati raccolti finora restano nei file in %s" % raw_dir)
        raise SystemExit(130)
    finally:
        if caff is not None:
            caff.terminate()


if __name__ == "__main__":
    main()
