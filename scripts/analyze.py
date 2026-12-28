#!/usr/bin/env python3
"""Calcola statistiche, speedup ed efficienza dai CSV grezzi e disegna tabelle e grafici.

Esempi:
    python scripts/analyze.py                       # usa, per ogni esperimento, il file di misure più recente
    python scripts/analyze.py results/raw/scaling_*.csv --metric t_slic

Metrica predefinita: t_total = conversione Lab + SLIC (I/O escluso). Lo speedup è
    mediana(tempo sequenziale) / mediana(tempo OpenMP)
sulla stessa immagine, con gli stessi parametri e la stessa modalità SIMD; l'intervallo al 95% si ottiene con il bootstrap
(si ricampionano i turni appaiati con reinserimento e si ricalcolano le mediane);
efficienza = speedup / thread. Il tempo CPU è riportato separatamente.
Per l'esperimento vectorization, confronto SIMD = tempo mediano OFF (o AUTO)
diviso per quello della modalità analizzata, a parità di thread e parametri.
"""

# Lettura degli argomenti da riga di comando.
import argparse
# Ricerca di file con caratteri jolly.
import glob
# Percorsi di file.
from pathlib import Path

# Calcolo numerico (mediane, percentili, bootstrap).
import numpy as np
# Tabelle di dati.
import pandas as pd
# Grafici: backend senza finestra, perché i grafici vengono solo salvati su file.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common

# Colonne che identificano una configurazione.
KEYS = ["experiment", "image", "version", "threads", "schedule", "chunk", "tile", "K", "m", "iterations",
        "requested_chunk", "requested_tile", "layout", "vectorization"]
# Fasi di cui si riporta la mediana (per vedere dove va il tempo).
PHASES = ["t_lab", "t_init", "t_assign", "t_update", "t_conn"]
PHASE_LABELS = {"t_lab": "conversione Lab", "t_init": "inizializzazione", "t_assign": "assegnamento",
                "t_update": "aggiornamento", "t_conn": "connettività"}


def find_inputs(args, raw_dir):
    """File di misure da analizzare: quelli indicati, oppure il più recente per ogni esperimento."""
    if args.inputs:
        return [Path(p) for pattern in args.inputs for p in sorted(glob.glob(pattern))]
    latest = {}
    for p in sorted(raw_dir.glob("*.csv")):     # l'ordine alfabetico coincide con l'ordine cronologico
        latest[p.stem.rsplit("_", 1)[0]] = p    # nome esperimento = parte prima dell'ultimo "_"
    return list(latest.values())


def bootstrap_median_ci(values, n_boot, rng):
    """Intervallo di confidenza al 95% della mediana (bootstrap)."""
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    meds = np.median(values[idx], axis=1)
    return np.percentile(meds, [2.5, 97.5])


def bootstrap_speedup_ci(seq, par, n_boot, rng):
    """Bootstrap appaiato: stesso indice di ripetizione per numeratore e denominatore."""
    if len(seq) != len(par):
        raise ValueError("Serie di misure non appaiate")
    if np.any(seq <= 0) or np.any(par <= 0):
        raise ValueError("Speedup non definito: tempo nullo")
    idx = rng.integers(0, len(seq), size=(n_boot, len(seq)))
    return np.percentile(np.median(seq[idx], axis=1) / np.median(par[idx], axis=1), [2.5, 97.5])


def validate_data(df):
    """Impedisce di fondere sessioni o ripetizioni incomplete e checksum errati."""
    if "checksum_ok" in df and not df["checksum_ok"].dropna().eq(1).all():
        raise SystemExit("CSV con checksum non valido: non analizzare risultati errati.")
    for column in ("t_lab", "t_init", "t_assign", "t_update", "t_conn", "t_slic", "t_total"):
        x = df[column].to_numpy(dtype=float)
        if not np.isfinite(x).all() or (x < 0).any():
            raise SystemExit("Tempi non validi: " + column)
    if (df["t_slic"] <= 0).any():
        raise SystemExit("Tempo SLIC nullo.")
    if df[KEYS + ["rep"]].isna().any().any():
        raise SystemExit("Colonne identificative incomplete.")
    if df.duplicated(KEYS + ["rep"]).any():
        raise SystemExit("Ripetizioni duplicate: evitare più file dello stesso esperimento nella stessa analisi.")
    if "checksum" in df:
        by_input = ["experiment", "image", "K", "m", "iterations"]
        if (df.groupby(by_input)["checksum"].nunique() != 1).any():
            raise SystemExit("Checksum discordanti tra configurazioni.")
    for exp, d in df.groupby("experiment"):
        if "session" in d and d["session"].nunique() != 1:
            raise SystemExit("Sessioni diverse per " + exp + ": analizzarle separatamente.")
        if "cpu_total" in d and d["cpu_total"].notna().any() and d["cpu_total"].isna().any():
            raise SystemExit("Tempi CPU mancanti per alcune misure: " + exp)
        rep_ids = tuple(sorted(d["rep"].unique()))
        if rep_ids != tuple(range(len(rep_ids))):
            raise SystemExit("Ripetizioni non consecutive: " + exp)
        for _, g in d.groupby(KEYS):
            if tuple(sorted(g["rep"])) != rep_ids:
                raise SystemExit("Ripetizioni incomplete: " + exp)


def validate_provenance(files):
    """Controlla i metadati delle sessioni, quando disponibili accanto ai CSV."""
    metadata = {}
    for path in files:
        session = path.stem.rsplit("_", 1)[-1]
        system = path.parent / ("system_%s.json" % session)
        if system.is_file() and system not in metadata:
            metadata[system] = common.load_config(system)
    commits = {info.get("commit") for info in metadata.values() if info.get("commit")}
    if len(commits) > 1:
        raise SystemExit("I risultati appartengono a commit diversi: usare cartelle di analisi separate.")
    if any(commit.endswith("*") for commit in commits):
        print("ATTENZIONE: almeno una sessione è stata eseguita con modifiche non committate.")
    # Stesso percorso di input o eseguibile deve avere lo stesso contenuto.
    fingerprints = {}
    for info in metadata.values():
        for kind, entries, key in (("immagine", info.get("immagini", []), "file"),
                                   ("eseguibile", info.get("compilazioni", []), "eseguibile")):
            for entry in entries:
                if not entry.get("sha256"):
                    continue
                tag = (kind, entry[key])
                if tag in fingerprints and fingerprints[tag] != entry["sha256"]:
                    raise SystemExit("File diverso tra sessioni: %s %s" % tag)
                fingerprints[tag] = entry["sha256"]


def summarize(df, metric, n_boot, rng):
    """Una riga per configurazione: tempi, speedup multicore e, se richiesto, SIMD."""
    # Il riferimento sequenziale deve avere la stessa modalità di vettorizzazione.
    base_keys = ["experiment", "image", "K", "m", "iterations", "layout", "vectorization"]
    # Ordinamento per ripetizione: indispensabile per il bootstrap appaiato.
    seq_vals = {key: g.sort_values("rep")[metric].to_numpy()
                for key, g in df[df["version"] == "seq"].groupby(base_keys)}
    groups = {key: g.sort_values("rep") for key, g in df.groupby(KEYS)}
    rows = []
    for key, g in groups.items():
        rec = dict(zip(KEYS, key))
        v = g[metric].to_numpy()
        rec["metric"] = metric
        rec["pixels"] = int(g["pixels"].iloc[0])
        rec["n"] = len(v)
        rec["median"] = float(np.median(v))
        rec["mean"] = float(v.mean())
        rec["std"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        rec["min"], rec["max"] = float(v.min()), float(v.max())
        rec["median_lo"], rec["median_hi"] = bootstrap_median_ci(v, n_boot, rng)
        for ph in PHASES:
            rec[ph] = float(g[ph].median())
        # Tempo CPU assoluto: non va confuso con il wall-clock speedup.
        if {"cpu_lab", "cpu_slic", "cpu_total"}.issubset(g.columns) and g["cpu_total"].notna().all():
            for column in ("cpu_lab", "cpu_slic", "cpu_total"):
                cpu = g[column].to_numpy(dtype=float)
                rec[column] = float(np.median(cpu))
                rec[column + "_mean"] = float(cpu.mean())
                rec[column + "_std"] = float(cpu.std(ddof=1)) if len(cpu) > 1 else 0.0
                rec[column + "_min"], rec[column + "_max"] = float(cpu.min()), float(cpu.max())
                rec[column + "_lo"], rec[column + "_hi"] = bootstrap_median_ci(cpu, n_boot, rng)
            rec["cpu_wall_ratio"] = float(np.median(g["cpu_total"] / g["t_total"]))
            rec["cpu_slic_wall_ratio"] = float(np.median(g["cpu_slic"] / g["t_slic"]))
        base = seq_vals.get(tuple(rec[k] for k in base_keys))
        if base is not None and len(base) > 0:
            if rec["version"] == "seq":
                # Una configurazione confrontata con se stessa ha speedup esattamente 1.
                rec["speedup"] = rec["speedup_lo"] = rec["speedup_hi"] = 1.0
            else:
                rec["speedup"] = float(np.median(base) / rec["median"])
                rec["speedup_lo"], rec["speedup_hi"] = bootstrap_speedup_ci(base, v, n_boot, rng)
            rec["efficiency"] = rec["speedup"] / rec["threads"]

        if rec["experiment"] == "vectorization":
            # A parità di immagine, versione, thread, parametri e scheduling,
            # cambia SOLO la modalità di vettorizzazione (ultima colonna di KEYS).
            assign = g["t_assign"].to_numpy()
            rec["t_assign_lo"], rec["t_assign_hi"] = bootstrap_median_ci(assign, n_boot, rng)
            for mode in ("OFF", "AUTO"):
                ref = groups.get(key[:-1] + (mode,))
                if ref is None:
                    continue
                for field, column in (("metric", metric), ("assign", "t_assign")):
                    name = "simd_%s_%s" % (mode.lower(), field)
                    if rec["vectorization"] == mode:
                        rec[name] = rec[name + "_lo"] = rec[name + "_hi"] = 1.0
                    else:
                        reference_values = ref[column].to_numpy()
                        values = g[column].to_numpy()
                        rec[name] = float(np.median(reference_values) / np.median(values))
                        rec[name + "_lo"], rec[name + "_hi"] = bootstrap_speedup_ci(
                            reference_values, values, n_boot, rng
                        )
        if rec["experiment"] == "layout":
            # Confronto a parità di tutti i parametri, incluso SIMD.
            # SoA vs AoS = mediana AoS / mediana SoA; >1 favorisce SoA.
            ref = groups.get(key[:-2] + ("AOS", key[-1]))
            for field, column in (("metric", metric), ("assign", "t_assign"), ("lab", "t_lab")):
                values = g[column].to_numpy()
                if field != "metric":
                    rec[column + "_lo"], rec[column + "_hi"] = bootstrap_median_ci(values, n_boot, rng)
                name = "layout_vs_aos_" + field
                if ref is None:
                    continue
                if rec["layout"] == "AOS":
                    rec[name] = rec[name + "_lo"] = rec[name + "_hi"] = 1.0
                else:
                    reference_values = ref[column].to_numpy()
                    rec[name] = float(np.median(reference_values) / np.median(values))
                    rec[name + "_lo"], rec[name + "_hi"] = bootstrap_speedup_ci(
                        reference_values, values, n_boot, rng
                    )
        rows.append(rec)
    return pd.DataFrame(rows)


def to_markdown(s):
    """Tabella in formato Markdown con le colonne principali."""
    cols = ["image", "layout", "vectorization", "version", "threads", "schedule", "chunk richiesto", "chunk", "tile richiesto", "tile", "K", "n", "mediana [s]",
            "IC 95% mediana", "dev.std [s]", "min [s]", "max [s]", "speedup", "IC 95% speedup", "efficienza"]
    has_cpu = "cpu_total" in s.columns
    if has_cpu:
        cols += ["CPU Lab [s]", "CPU SLIC [s]", "CPU totale [s]", "CPU/wall totale"]
    is_simd = "simd_off_metric" in s.columns
    if is_simd:
        cols += ["assegnamento [s]", "speedup vs OFF (totale)", "vs AUTO (totale)",
                 "vs OFF (assegn.)", "vs AUTO (assegn.)"]
    is_layout = "layout_vs_aos_metric" in s.columns
    if is_layout:
        cols += ["assegnamento [s]", "Lab [s]", "vs AoS (assegn.)", "vs AoS (Lab)",
                 "vs AoS (metrica)", "IC 95% vs AoS (metrica)"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in s.iterrows():
        has = pd.notna(r.get("speedup"))
        cells = [r["image"], r["layout"], r["vectorization"], r["version"], int(r["threads"]), r["schedule"], int(r["requested_chunk"]), int(r["chunk"]), int(r["requested_tile"]), int(r["tile"]),
                 int(r["K"]), int(r["n"]), "%.4f" % r["median"], "%.4f-%.4f" % (r["median_lo"], r["median_hi"]),
                 "%.4f" % r["std"], "%.4f" % r["min"], "%.4f" % r["max"],
                 ("%.2f" % r["speedup"]) if has else "-",
                 ("%.2f-%.2f" % (r["speedup_lo"], r["speedup_hi"])) if has else "-",
                 ("%.2f" % r["efficiency"]) if has else "-"]
        if has_cpu:
            cells += ["%.4f" % r.get(name, np.nan) for name in
                      ("cpu_lab", "cpu_slic", "cpu_total", "cpu_wall_ratio")]
        if is_simd:
            cells.append("%.4f" % r["t_assign"])
            for name in ("simd_off_metric", "simd_auto_metric", "simd_off_assign", "simd_auto_assign"):
                cells.append("%.2f" % r[name] if pd.notna(r.get(name)) else "-")
        if is_layout:
            cells += ["%.4f" % r["t_assign"], "%.4f" % r["t_lab"]]
            for name in ("layout_vs_aos_assign", "layout_vs_aos_lab", "layout_vs_aos_metric"):
                cells.append("%.2f" % r[name] if pd.notna(r.get(name)) else "-")
            cells.append("%.2f-%.2f" % (r["layout_vs_aos_metric_lo"], r["layout_vs_aos_metric_hi"])
                         if pd.notna(r.get("layout_vs_aos_metric")) else "-")
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    return "\n".join(lines) + "\n"


def short(image):
    """Nome breve di un'immagine per le legende."""
    return Path(image).stem


# ---------------------------------------------------------------- grafici ----

def fig_scaling(s, figdir, exp, metric):
    """Speedup, efficienza e ripartizione del tempo al variare dei thread."""
    omp = s[s["version"] == "omp"]
    threads = sorted(omp["threads"].unique())
    # 1) speedup contro thread, con intervallo di confidenza e retta ideale.
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for image, g in omp.groupby("image"):
        g = g.sort_values("threads")
        err = [np.maximum(0, g["speedup"] - g["speedup_lo"]), np.maximum(0, g["speedup_hi"] - g["speedup"])]
        ax.errorbar(g["threads"], g["speedup"], yerr=err, marker="o", capsize=3, label=short(image))
    ax.plot([min(threads), max(threads)], [min(threads), max(threads)], "k--", lw=0.8, label="ideale")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(threads)
    ax.set_xticklabels([str(t) for t in threads], rotation=60)
    lo = int(np.floor(np.log2(min(1.0, omp["speedup_lo"].min()))))
    hi = int(np.ceil(np.log2(max(max(threads), omp["speedup_hi"].max()))))
    ticks = [2.0 ** i for i in range(lo, hi + 1)]
    ax.set_yticks(ticks)
    ax.set_yticklabels(["%g" % tick for tick in ticks])
    ax.set_xlabel("thread")
    ax.set_ylabel("speedup (mediana sequenziale / mediana OpenMP)")
    ax.set_title("Strong scaling (%s)" % metric)
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figdir / ("%s_speedup.png" % exp), dpi=150)
    plt.close(fig)
    # 2) efficienza.
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for image, g in omp.groupby("image"):
        g = g.sort_values("threads")
        ax.plot(g["threads"], g["efficiency"], marker="o", label=short(image))
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(threads)
    ax.set_xticklabels([str(t) for t in threads], rotation=60)
    ax.set_xlabel("thread")
    ax.set_ylabel("efficienza (speedup / thread)")
    ax.set_title("Efficienza parallela")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figdir / ("%s_efficienza.png" % exp), dpi=150)
    plt.close(fig)
    # CPU time: lavoro complessivo del processo, non latenza né numero di thread.
    if "cpu_total" in omp and omp["cpu_total"].notna().all():
        cpu_col = "cpu_slic" if metric == "t_slic" else "cpu_total"
        ratio_col = "cpu_slic_wall_ratio" if metric == "t_slic" else "cpu_wall_ratio"
        fig, axs = plt.subplots(1, 2, figsize=(9.5, 4))
        for image, g in omp.groupby("image"):
            g = g.sort_values("threads")
            axs[0].plot(g["threads"], g[cpu_col], marker="o", label=short(image))
            axs[1].plot(g["threads"], g[ratio_col], marker="o", label=short(image))
        for ax, title, ylabel in zip(axs, ("Tempo CPU del processo", "CPU / wall time"),
                                    ("CPU [s]", "core equivalenti medi")):
            ax.set_xscale("log", base=2)
            ax.set_xticks(threads, [str(t) for t in threads], rotation=60)
            ax.set_xlabel("thread")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(figdir / ("%s_cpu.png" % exp), dpi=150)
        plt.close(fig)
    # 3) ripartizione del tempo tra le fasi, per l'immagine più grande: mostra la parte seriale (legge di Amdahl).
    biggest = omp.loc[omp["pixels"].idxmax(), "image"]   # l'immagine con più pixel (non l'ultima in ordine alfabetico)
    sub = s[(s["image"] == biggest) & ((s["version"] == "seq") | (s["schedule"] == "static"))]
    sub = pd.concat([sub[sub["version"] == "seq"], sub[sub["version"] == "omp"].sort_values("threads")])
    labels = ["seq"] + [str(int(t)) for t in sub[sub["version"] == "omp"]["threads"]]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    bottom = np.zeros(len(sub))
    for ph in PHASES:
        vals = sub[ph].to_numpy()
        ax.bar(labels, vals, bottom=bottom, label=PHASE_LABELS[ph])
        bottom += vals
    ax.set_xlabel("thread")
    ax.set_ylabel("tempo [s] (mediane delle fasi)")
    ax.set_title("Dove va il tempo: %s" % short(biggest))
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))   # legenda fuori dal grafico: non copre le barre
    fig.tight_layout()
    fig.savefig(figdir / ("%s_fasi.png" % exp), dpi=150)
    plt.close(fig)


def fig_schedule(s, figdir, exp):
    """Speedup per scheduling e chunk (barre raggruppate)."""
    omp = s[s["version"] == "omp"]
    for image, g in omp.groupby("image"):
        chunks = sorted(g["requested_chunk"].unique())
        schedules = sorted(g["schedule"].unique())
        width = 0.8 / len(schedules)
        fig, ax = plt.subplots(figsize=(7, 4.3))
        for i, sch in enumerate(schedules):
            gs = g[g["schedule"] == sch].set_index("requested_chunk").reindex(chunks)
            x = np.arange(len(chunks)) + i * width
            err = [np.maximum(0, (gs["speedup"] - gs["speedup_lo"]).to_numpy()),
                   np.maximum(0, (gs["speedup_hi"] - gs["speedup"]).to_numpy())]
            ax.bar(x, gs["speedup"], width, yerr=err, capsize=2, label=sch)
        ax.set_xticks(np.arange(len(chunks)) + width * (len(schedules) - 1) / 2)
        ax.set_xticklabels(["predef." if c == 0 else str(int(c)) for c in chunks])
        ax.set_xlabel("chunk")
        ax.set_ylabel("speedup")
        ax.set_title("Scheduling e chunk: %s (%d thread)" % (short(image), int(g["threads"].iloc[0])))
        ax.grid(alpha=0.3, axis="y")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figdir / ("%s_%s.png" % (exp, short(image))), dpi=150)
        plt.close(fig)


def fig_line(s, figdir, exp, xcol, xlabel, title, logx=True):
    """Speedup contro un parametro (dimensione dei tile, K, ...), una curva per immagine."""
    omp = s[s["version"] == "omp"]
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    for image, g in omp.groupby("image"):
        g = g.sort_values(xcol)
        err = [np.maximum(0, g["speedup"] - g["speedup_lo"]), np.maximum(0, g["speedup_hi"] - g["speedup"])]
        ax.errorbar(g[xcol], g["speedup"], yerr=err, marker="o", capsize=3, label=short(image))
    if logx:
        ax.set_xscale("log", base=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("speedup")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figdir / ("%s_speedup.png" % exp), dpi=150)
    plt.close(fig)


def fig_dataset(s, figdir, exp):
    """Distribuzione dello speedup su molte immagini diverse."""
    omp = s[s["version"] == "omp"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    axs[0].hist(omp["speedup"], bins=min(20, max(3, len(omp) // 2)), color="#4c72b0")
    axs[0].axvline(omp["speedup"].median(), color="k", ls="--", label="mediana %.2f" % omp["speedup"].median())
    axs[0].set_xlabel("speedup")
    axs[0].set_ylabel("numero di immagini")
    axs[0].legend()
    axs[1].boxplot(omp["speedup"])
    axs[1].set_ylabel("speedup")
    axs[1].set_xticklabels(["%d immagini" % len(omp)])
    fig.suptitle("Speedup su immagini diverse (%d thread)" % int(omp["threads"].iloc[0]))
    fig.tight_layout()
    fig.savefig(figdir / ("%s_speedup.png" % exp), dpi=150)
    plt.close(fig)


def fig_vectorization(s, figdir, exp, metric):
    """Tempi assoluti e accelerazione SIMD rispetto a OFF, a parità di thread."""
    omp = s[s["version"] == "omp"]
    colors = {"OFF": "#8796a5", "AUTO": "#477ab5", "EXPLICIT": "#16877a"}
    metric_label = "SLIC" if metric == "t_slic" else "Lab + SLIC"
    # Se si provano più parametri, ogni combinazione ha un grafico separato.
    fixed = ["image", "K", "m", "iterations", "schedule", "chunk", "tile"]
    for (image, k, m, it, sched, chunk, tile), g in omp.groupby(fixed):
        threads = sorted(g["threads"].unique())
        modes = [mode for mode in ("OFF", "AUTO", "EXPLICIT")
                 if mode in g["vectorization"].values]
        if not modes or "simd_off_metric" not in g.columns:
            continue
        x = np.arange(len(threads))
        width = 0.78 / len(modes)
        fig, axs = plt.subplots(2, 2, figsize=(9.5, 6.8))
        panels = [
            (axs[0, 0], "t_assign", "Assegnamento", "Tempo [ms]", 1000),
            (axs[0, 1], "median", metric_label, "Tempo [ms]", 1000),
            (axs[1, 0], "simd_off_assign", "Assegnamento", "Speedup vs OFF", 1),
            (axs[1, 1], "simd_off_metric", metric_label, "Speedup vs OFF", 1),
        ]
        for ax, field, title, ylabel, factor in panels:
            for j, mode in enumerate(modes):
                h = g[g["vectorization"] == mode].set_index("threads").reindex(threads)
                y = h[field].to_numpy(dtype=float) * factor
                lo = h[field + "_lo"].to_numpy(dtype=float) * factor
                hi = h[field + "_hi"].to_numpy(dtype=float) * factor
                offset = (j - (len(modes) - 1) / 2) * width
                err = [np.maximum(0, y - lo), np.maximum(0, hi - y)]
                ax.bar(x + offset, y, width, yerr=err, capsize=3,
                       label=mode, color=colors[mode])
            ax.set_title(title)
            ax.set_xticks(x, [str(t) for t in threads])
            ax.set_xlabel("Thread OpenMP")
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", alpha=0.25)
            ax.set_axisbelow(True)
            if factor == 1:
                ax.axhline(1.0, color="black", ls="--", lw=0.8)
        n_min = int(g["n"].min())
        warning = " — prova preliminare (IC non affidabili)" if n_min < 5 else ""
        fig.suptitle("Vettorizzazione: %s | K=%d, m=%g, %d iterazioni | n≥%d%s"
                     % (short(image), k, m, it, n_min, warning), fontsize=11)
        handles, labels = axs[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3)
        fig.tight_layout(rect=(0, 0, 1, 0.87))
        # Il suffisso impedisce sovrascritture quando cambiano i parametri.
        filename = "%s_%s_K%d_m%g_it%d_%s_c%d_tile%d.png" % (
            exp, short(image), k, m, it, sched, chunk, tile
        )
        fig.savefig(figdir / filename, dpi=150)
        plt.close(fig)



def fig_layout(s, figdir, exp, metric):
    """Tempi AoS/SoA a parità di SIMD, parametri algoritmici e numero di thread."""
    omp = s[s["version"] == "omp"]
    fixed = ["image", "K", "m", "iterations", "schedule", "chunk", "tile", "vectorization"]
    for (image, k, m, it, sched, chunk, tile, mode), g in omp.groupby(fixed):
        threads = sorted(g["threads"].unique())
        if set(g["layout"]) != {"AOS", "SOA"}:
            continue
        x = np.arange(len(threads))
        width = 0.35
        fig, axs = plt.subplots(1, 3, figsize=(10.5, 4.2))
        metric_label = "SLIC" if metric == "t_slic" else "Lab + SLIC"
        for ax, field, title in zip(axs, ("t_lab", "t_assign", "median"), ("Conversione Lab", "Assegnamento", metric_label)):
            for j, layout in enumerate(("AOS", "SOA")):
                h = g[g["layout"] == layout].set_index("threads").reindex(threads)
                y = h[field].to_numpy(dtype=float) * 1000
                lo = h[field + "_lo"].to_numpy(dtype=float) * 1000
                hi = h[field + "_hi"].to_numpy(dtype=float) * 1000
                err = [np.maximum(0, y - lo), np.maximum(0, hi - y)]
                ax.bar(x + (j - 0.5) * width, y, width, yerr=err, capsize=3,
                       label=layout, color=("#597b9d", "#16877a")[j])
            ax.set_title(title)
            ax.set_xticks(x, [str(t) for t in threads])
            ax.set_xlabel("Thread OpenMP")
            ax.set_ylabel("Tempo [ms]")
            ax.grid(axis="y", alpha=0.25)
            ax.set_axisbelow(True)
        n_min = int(g["n"].min())
        warning = " — prova preliminare" if n_min < 5 else ""
        fig.suptitle("Layout Lab: %s | SIMD %s | K=%d, m=%g, %d iterazioni | n≥%d%s"
                     % (short(image), mode, k, m, it, n_min, warning), fontsize=11)
        handles, labels = axs[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2)
        fig.tight_layout(rect=(0, 0, 1, 0.86))
        filename = "%s_%s_%s_K%d_m%g_it%d_%s_c%d_tile%d.png" % (
            exp, short(image), mode, k, m, it, sched, chunk, tile
        )
        fig.savefig(figdir / filename, dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="*", help="file CSV grezzi (predefinito: il più recente per ogni esperimento)")
    parser.add_argument("--metric", default="t_total", choices=["t_total", "t_slic"],
                        help="tempo da analizzare: t_total = Lab + SLIC (predefinito), t_slic = solo SLIC")
    parser.add_argument("--out", default=str(common.ROOT / "results"), help="cartella dei risultati")
    parser.add_argument("--metric-subdir", action="store_true",
                        help="separa t_total e t_slic in sottocartelle di summary/ e figures/")
    parser.add_argument("--bootstrap", type=int, default=2000, help="ricampionamenti per gli intervalli di confidenza")
    parser.add_argument("--seed", type=int, default=1, help="seme del generatore casuale (risultati riproducibili)")
    args = parser.parse_args()

    out = Path(args.out)
    files = find_inputs(args, out / "raw")
    if not files:
        raise SystemExit("Nessun file di misure trovato in %s: lancia prima scripts/run_benchmarks.py" % (out / "raw"))
    summary_dir, figdir = out / "summary", out / "figures"
    if args.metric_subdir:
        summary_dir, figdir = summary_dir / args.metric, figdir / args.metric
    validate_provenance(files)
    summary_dir.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)
    if args.bootstrap <= 0:
        parser.error("--bootstrap deve essere positivo")
    rng = np.random.default_rng(args.seed)

    # Legge e unisce i file. Il checksum va letto come testo: un valore come "12e4..." sarebbe preso per un numero.
    df = pd.concat([pd.read_csv(p, dtype={"checksum": str}) for p in files], ignore_index=True)
    # Compatibilità con i CSV generati prima dell'introduzione delle modalità SIMD.
    if "vectorization" not in df:
        df["vectorization"] = "default"
    else:
        df["vectorization"] = df["vectorization"].fillna("default")
    # I CSV storici del progetto sono tutti SoA.
    if "layout" not in df:
        df["layout"] = "SOA"
    else:
        df["layout"] = df["layout"].fillna("SOA")
    # I CSV storici riportavano solo chunk e tile effettivi.
    for field in ("chunk", "tile"):
        requested = "requested_" + field
        df[requested] = df[requested].fillna(df[field]) if requested in df else df[field]
    df["t_total"] = df["t_lab"] + df["t_slic"]
    if {"cpu_lab", "cpu_slic"}.issubset(df.columns):
        for field in ("cpu_lab", "cpu_slic"):
            x = df[field].dropna().to_numpy(dtype=float)
            if not np.isfinite(x).all() or (x < 0).any():
                raise SystemExit("Tempi CPU non validi: " + field)
        df["cpu_total"] = df["cpu_lab"] + df["cpu_slic"]
    validate_data(df)
    print("Letti %d file, %d misure. Metrica: %s" % (len(files), len(df), args.metric))

    for exp, d in df.groupby("experiment"):
        s = summarize(d, args.metric, args.bootstrap, rng)
        s.to_csv(summary_dir / ("%s.csv" % exp), index=False)
        (summary_dir / ("%s.md" % exp)).write_text(to_markdown(s), encoding="utf-8")
        if "speedup" in s and s["speedup"].notna().any():
            if exp == "scaling":
                fig_scaling(s, figdir, exp, args.metric)
            elif exp == "schedule":
                fig_schedule(s, figdir, exp)
            elif exp == "tile":
                fig_line(s, figdir, exp, "tile", "lato del tile [pixel]", "Dimensione dei tile")
            elif exp == "kscan":
                fig_line(s, figdir, exp, "K", "K (superpixel richiesti)", "Effetto di K sullo speedup")
            elif exp == "dataset":
                fig_dataset(s, figdir, exp)
            elif exp == "vectorization":
                fig_vectorization(s, figdir, exp, args.metric)
            elif exp == "layout":
                fig_layout(s, figdir, exp, args.metric)
        # Riepilogo a console: la configurazione migliore per ogni immagine.
        omp = s[s["version"] == "omp"]
        print("\n[%s] %d configurazioni, %d misure ciascuna (minimo)" % (exp, len(s), s["n"].min()))
        if s["n"].min() < 5:
            print("  ATTENZIONE: meno di 5 misure per almeno una configurazione; risultati preliminari.")
        for image, g in omp.groupby("image"):
            # Il confronto SIMD deve fissare i thread, non scegliere il massimo speedup multicore.
            if exp == "vectorization":
                for _, r in g[g["vectorization"] == "EXPLICIT"].sort_values("threads").iterrows():
                    print("  %-18s %2d thread | EXPLICIT vs OFF: assegnamento %.2fx, %s %.2fx | vs AUTO: assegnamento %.2fx, %s %.2fx" %
                          (short(image), r["threads"], r.get("simd_off_assign", np.nan), args.metric,
                           r.get("simd_off_metric", np.nan), r.get("simd_auto_assign", np.nan),
                           args.metric, r.get("simd_auto_metric", np.nan)))
                continue
            if exp == "layout":
                for _, r in g[g["layout"] == "SOA"].sort_values(["vectorization", "threads"]).iterrows():
                    print("  %-18s %2d thread | SIMD %s | SoA vs AoS: Lab %.2fx, assegnamento %.2fx, %s %.2fx (IC %.2f-%.2f)" %
                          (short(image), r["threads"], r["vectorization"], r.get("layout_vs_aos_lab", np.nan),
                           r.get("layout_vs_aos_assign", np.nan), args.metric, r.get("layout_vs_aos_metric", np.nan),
                           r.get("layout_vs_aos_metric_lo", np.nan), r.get("layout_vs_aos_metric_hi", np.nan)))
                continue
            if "speedup" not in g or not g["speedup"].notna().any():
                continue
            best = g.loc[g["speedup"].idxmax()]
            print("  %-22s migliore: %d thread, %s chunk %d, tile %d -> speedup %.2f (IC %.2f-%.2f), tempo %.3f s" %
                  (short(image), best["threads"], best["schedule"], best["chunk"], best["tile"], best["speedup"],
                   best["speedup_lo"], best["speedup_hi"], best["median"]))
    print("\nTabelle in %s, grafici in %s" % (summary_dir, figdir))


if __name__ == "__main__":
    main()
