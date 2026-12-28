"""Funzioni condivise dagli script di benchmark (compatibile con Python 3.9)."""

# Modulo per leggere i file di configurazione in formato JSON.
import json
import hashlib
# Variabili d'ambiente e numero di processori.
import os
# Informazioni sul sistema operativo.
import platform
# Esecuzione di comandi esterni (sysctl, git, il programma slic...).
import subprocess
# Informazioni sull'interprete Python.
import sys
# Data e ora.
from datetime import datetime
# Percorsi di file e cartelle in modo portabile.
from pathlib import Path

# Cartella principale del progetto (quella che contiene scripts/, src/, images/, ...).
ROOT = Path(__file__).resolve().parent.parent


def run_text(cmd):
    """Esegue un comando e restituisce l'output come testo; stringa vuota se il comando fallisce."""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


def detect_cores():
    """Restituisce (core fisici, lista dei core per tipo).

    Su Apple Silicon i core hanno prestazioni diverse: sysctl li divide per "livello"
    (livello 0 = i più potenti). Su altri sistemi la lista dei tipi è vuota.
    """
    classes = []
    cores = 0
    if sys.platform == "darwin":
        # Core fisici totali.
        value = run_text(["sysctl", "-n", "hw.physicalcpu"])
        cores = int(value) if value.isdigit() else 0
        # Core per ogni livello di prestazioni (se un livello non esiste, sysctl fallisce e lo si salta).
        for level in range(3):
            value = run_text(["sysctl", "-n", "hw.perflevel%d.physicalcpu" % level])
            if value.isdigit() and int(value) > 0:
                classes.append(int(value))
    if cores < 1:
        # Riserva: core logici visti da Python (oppure 4 se non è possibile saperlo).
        cores = os.cpu_count() or 4
    return cores, classes


def thread_list(cores, classes):
    """Numeri di thread da provare: stessa regola dei test di CMake.

    Potenze di 2 fino al doppio dei core fisici, più i core fisici, il loro doppio
    e (su Apple Silicon) il numero di core di ogni tipo.
    """
    max_threads = 2 * cores
    values = {1, cores, max_threads}
    t = 2
    while t <= max_threads:
        values.add(t)
        t *= 2
    values.update(classes)
    return sorted(values)


def load_config(path):
    """Legge il file di configurazione JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def file_sha256(path):
    """Impronta dei file in streaming, senza caricare grandi immagini in RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def system_info(exe_path):
    """Raccoglie le informazioni sulla macchina da salvare insieme ai risultati (per il report)."""
    cores, classes = detect_cores()
    info = {
        "data": datetime.now().isoformat(timespec="seconds"),
        "sistema": platform.platform(),
        "python": sys.version.split()[0],
        "core_fisici": cores,
        "core_per_tipo": classes,
        "eseguibile": str(exe_path),
    }
    if sys.platform == "darwin":
        info["chip"] = run_text(["sysctl", "-n", "machdep.cpu.brand_string"])
        info["macos"] = run_text(["sw_vers", "-productVersion"])
        mem = run_text(["sysctl", "-n", "hw.memsize"])
        info["memoria_GB"] = round(int(mem) / 2**30, 1) if mem.isdigit() else None
        # Prima riga di "pmset -g batt": dice se il Mac è alimentato dalla rete o dalla batteria.
        batt = run_text(["pmset", "-g", "batt"])
        info["alimentazione"] = batt.splitlines()[0] if batt else ""
        info["pmset"] = run_text(["pmset", "-g", "custom"])
        cache_keys = ["hw.cachelinesize", "hw.l1icachesize", "hw.l1dcachesize",
                      "hw.l2cachesize", "hw.l3cachesize"]
        for level in range(len(classes)):
            cache_keys.extend("hw.perflevel%d.%s" % (level, name) for name in
                              ("name", "l1icachesize", "l1dcachesize", "l2cachesize", "cpusperl2"))
        info["cache_sysctl"] = {key: value for key in cache_keys
                                if (value := run_text(["sysctl", "-n", key]))}
    info["core_logici"] = os.cpu_count()
    if sys.platform.startswith("linux"):
        info["lscpu"] = run_text(["lscpu"])
    # Versione del codice: commit di Git (con un asterisco se ci sono modifiche non salvate).
    commit = run_text(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    if commit:
        dirty = run_text(["git", "-C", str(ROOT), "status", "--porcelain"])
        info["commit"] = commit + ("*" if dirty else "")
    # Variabili d'ambiente di OpenMP, se impostate: influenzano le misure.
    info["variabili_OMP"] = {k: v for k, v in os.environ.items() if k.startswith(("OMP_", "KMP_", "GOMP_"))}
    return info

def build_info(exe_path):
    """Raccoglie le informazioni di compilazione dell'eseguibile."""
    exe = (ROOT / Path(exe_path)).resolve()
    cache = exe.parent / "CMakeCache.txt"

    wanted = {
        "CMAKE_BUILD_TYPE",
        "CMAKE_CXX_COMPILER",
        "CMAKE_CXX_FLAGS",
        "CMAKE_CXX_FLAGS_RELEASE",
        "SLIC_VECTORIZATION",
        "SLIC_LAYOUT",
        "SANITIZE",
        "OpenMP_CXX_FLAGS",
        "OpenMP_CXX_LIB_NAMES",
        "OpenMP_libomp_LIBRARY",
        "OpenMP_libgomp_LIBRARY",
        "OpenMP_CXX_VERSION"
    }

    settings = {}

    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.startswith(("#", "//")) or "=" not in line:
                continue

            key_type, value = line.split("=", 1)
            key = key_type.split(":", 1)[0]

            if key in wanted:
                settings[key] = value

    compiler = settings.get("CMAKE_CXX_COMPILER")
    flags_file = exe.parent / "CMakeFiles" / "slic.dir" / "flags.make"

    return {
        "eseguibile": str(exe),
        "sha256": file_sha256(exe) if exe.is_file() else None,
        "configurazione_cmake": settings,
        "versione_compilatore": (
            run_text([compiler, "--version"]) if compiler else None
        ),
        "flags_make": (
            flags_file.read_text(encoding="utf-8")
            if flags_file.exists() else None
        )
    }
