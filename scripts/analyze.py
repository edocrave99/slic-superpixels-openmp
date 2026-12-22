#!/usr/bin/env python3
"""Calcola statistiche, speedup ed efficienza dai CSV grezzi e disegna tabelle e grafici.

Esempi:
    python scripts/analyze.py                       # usa, per ogni esperimento, il file di misure più recente
    python scripts/analyze.py results/raw/scaling_*.csv --metric t_slic

Metrica predefinita: t_total = conversione Lab + SLIC (I/O escluso). Lo speedup è
    mediana(tempo sequenziale) / mediana(tempo OpenMP)
sulla stessa immagine e con gli stessi parametri; l'intervallo al 95% si ottiene con il bootstrap
(si ricampionano con reinserimento le misure e si ricalcolano le mediane); efficienza = speedup / thread.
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
KEYS = ["experiment", "image", "version", "threads", "schedule", "chunk", "tile", "K", "m", "iterations"]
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
    """Intervallo di confidenza al 95% dello speedup: si ricampionano entrambe le serie di tempi."""
    s = np.median(seq[rng.integers(0, len(seq), size=(n_boot, len(seq)))], axis=1)
    p = np.median(par[rng.integers(0, len(par), size=(n_boot, len(par)))], axis=1)
    return np.percentile(s / p, [2.5, 97.5])


def summarize(df, metric, n_boot, rng):
    """Una riga per configurazione: statistiche del tempo, mediane delle fasi, speedup ed efficienza."""
    # Serie di tempi sequenziali, una per (esperimento, immagine, K, m, iterazioni).
    base_keys = ["experiment", "image", "K", "m", "iterations"]
    seq_vals = {key: g[metric].to_numpy() for key, g in df[df["version"] == "seq"].groupby(base_keys)}
    rows = []
    for key, g in df.groupby(KEYS):
        rec = dict(zip(KEYS, key))
        v = g[metric].to_numpy()
        rec["pixels"] = int(g["pixels"].iloc[0])
        rec["n"] = len(v)
        rec["median"] = float(np.median(v))
        rec["mean"] = float(v.mean())
        rec["std"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        rec["min"], rec["max"] = float(v.min()), float(v.max())
        rec["median_lo"], rec["median_hi"] = bootstrap_median_ci(v, n_boot, rng)
        for ph in PHASES:
            rec[ph] = float(g[ph].median())
        base = seq_vals.get((rec["experiment"], rec["image"], rec["K"], rec["m"], rec["iterations"]))
        if base is not None and len(base) > 0:
            rec["speedup"] = float(np.median(base) / rec["median"])
            rec["speedup_lo"], rec["speedup_hi"] = bootstrap_speedup_ci(base, v, n_boot, rng)
            rec["efficiency"] = rec["speedup"] / rec["threads"]
        rows.append(rec)
    return pd.DataFrame(rows)


def to_markdown(s):
    """Tabella in formato Markdown con le colonne principali."""
    cols = ["image", "version", "threads", "schedule", "chunk", "tile", "K", "n", "mediana [s]",
            "IC 95% mediana", "dev.std [s]", "min [s]", "max [s]", "speedup", "IC 95% speedup", "efficienza"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in s.iterrows():
        has = pd.notna(r.get("speedup"))
        cells = [r["image"], r["version"], int(r["threads"]), r["schedule"], int(r["chunk"]), int(r["tile"]),
                 int(r["K"]), int(r["n"]), "%.4f" % r["median"], "%.4f-%.4f" % (r["median_lo"], r["median_hi"]),
                 "%.4f" % r["std"], "%.4f" % r["min"], "%.4f" % r["max"],
                 ("%.2f" % r["speedup"]) if has else "-",
                 ("%.2f-%.2f" % (r["speedup_lo"], r["speedup_hi"])) if has else "-",
                 ("%.2f" % r["efficiency"]) if has else "-"]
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
        err = [g["speedup"] - g["speedup_lo"], g["speedup_hi"] - g["speedup"]]
        ax.errorbar(g["threads"], g["speedup"], yerr=err, marker="o", capsize=3, label=short(image))
    ax.plot([min(threads), max(threads)], [min(threads), max(threads)], "k--", lw=0.8, label="ideale")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(threads)
    ax.set_xticklabels([str(t) for t in threads], rotation=60)
    ax.set_yticks([2 ** i for i in range(0, int(np.ceil(np.log2(max(threads)))) + 1)])
    ax.set_yticklabels([str(2 ** i) for i in range(0, int(np.ceil(np.log2(max(threads)))) + 1)])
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
        chunks = sorted(g["chunk"].unique())
        schedules = sorted(g["schedule"].unique())
        width = 0.8 / len(schedules)
        fig, ax = plt.subplots(figsize=(7, 4.3))
        for i, sch in enumerate(schedules):
            gs = g[g["schedule"] == sch].set_index("chunk").reindex(chunks)
            x = np.arange(len(chunks)) + i * width
            err = [(gs["speedup"] - gs["speedup_lo"]).to_numpy(), (gs["speedup_hi"] - gs["speedup"]).to_numpy()]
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
        err = [g["speedup"] - g["speedup_lo"], g["speedup_hi"] - g["speedup"]]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="*", help="file CSV grezzi (predefinito: il più recente per ogni esperimento)")
    parser.add_argument("--metric", default="t_total", choices=["t_total", "t_slic"],
                        help="tempo da analizzare: t_total = Lab + SLIC (predefinito), t_slic = solo SLIC")
    parser.add_argument("--out", default=str(common.ROOT / "results"), help="cartella dei risultati")
    parser.add_argument("--bootstrap", type=int, default=2000, help="ricampionamenti per gli intervalli di confidenza")
    parser.add_argument("--seed", type=int, default=1, help="seme del generatore casuale (risultati riproducibili)")
    args = parser.parse_args()

    out = Path(args.out)
    files = find_inputs(args, out / "raw")
    if not files:
        raise SystemExit("Nessun file di misure trovato in %s: lancia prima scripts/run_benchmarks.py" % (out / "raw"))
    (out / "summary").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # Legge e unisce i file. Il checksum va letto come testo: un valore come "12e4..." sarebbe preso per un numero.
    df = pd.concat([pd.read_csv(p, dtype={"checksum": str}) for p in files], ignore_index=True)
    df["t_total"] = df["t_lab"] + df["t_slic"]
    print("Letti %d file, %d misure. Metrica: %s" % (len(files), len(df), args.metric))

    for exp, d in df.groupby("experiment"):
        s = summarize(d, args.metric, args.bootstrap, rng)
        s.to_csv(out / "summary" / ("%s.csv" % exp), index=False)
        (out / "summary" / ("%s.md" % exp)).write_text(to_markdown(s), encoding="utf-8")
        figdir = out / "figures"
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
        # Riepilogo a console: la configurazione migliore per ogni immagine.
        omp = s[s["version"] == "omp"]
        print("\n[%s] %d configurazioni, %d misure ciascuna (minimo)" % (exp, len(s), s["n"].min()))
        for image, g in omp.groupby("image"):
            best = g.loc[g["speedup"].idxmax()]
            print("  %-22s migliore: %d thread, %s chunk %d, tile %d -> speedup %.2f (IC %.2f-%.2f), tempo %.3f s" %
                  (short(image), best["threads"], best["schedule"], best["chunk"], best["tile"], best["speedup"],
                   best["speedup_lo"], best["speedup_hi"], best["median"]))
    print("\nTabelle in %s, grafici in %s" % (out / "summary", out / "figures"))


if __name__ == "__main__":
    main()
