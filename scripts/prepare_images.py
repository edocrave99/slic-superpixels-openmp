#!/usr/bin/env python3
"""Prepara le immagini quadrate per le misure di scalabilità (images/bench/bench_<lato>.png).

Modo consigliato: MOSAICO del dataset BSDS500. Le immagini del dataset sono piccole (481 x 321), quindi
per ottenere immagini grandi se ne affiancano molte, ciascuna alla sua risoluzione originale (la traccia
ammette di "replicare o sintetizzare versioni più grandi"). Il contenuto resta quello di foto reali e,
a differenza di un ingrandimento, ha i dettagli della risoluzione nativa.

    python scripts/prepare_images.py --mosaic images/bsds500 --sizes 512 1024 2048 4096

Ogni immagine è il ritaglio in alto a sinistra (lato x lato) dello stesso mosaico: quindi la più piccola
è contenuta nella più grande. L'ordine delle immagini è casuale ma riproducibile (--seed).

Modo alternativo: una sola foto ritagliata a quadrato e ridimensionata.

    python scripts/prepare_images.py --source foto.jpg --sizes 512 1024 2048 4096
"""

# Lettura degli argomenti da riga di comando.
import argparse
# Conteggio delle dimensioni più frequenti tra le immagini del dataset.
import collections
# Scrittura del manifest in JSON.
import json
# Parametri e arrotondamenti.
import math
# Ordine casuale riproducibile.
import random
# Percorsi di file.
from pathlib import Path

# Pillow: libreria per leggere e scrivere immagini.
from PIL import Image

import common


def save(img, out_dir, size, fmt):
    """Salva l'immagine come bench_<lato>.<formato> e restituisce il nome del file."""
    name = "bench_%d.%s" % (size, fmt)
    if fmt == "png":
        img.save(out_dir / name)
    else:
        img.save(out_dir / name, quality=95)
    return name


def build_mosaic(folder, sizes, seed):
    """Costruisce il mosaico più grande e ne restituisce (immagine, elenco dei file usati, dimensione della cella)."""
    files = sorted(list(Path(folder).glob("*.jpg")) + list(Path(folder).glob("*.png")))
    if not files:
        raise SystemExit("Nessuna immagine trovata in %s" % folder)
    # Dimensione di ogni immagine: si legge solo l'intestazione del file, quindi è veloce.
    dims = {}
    for f in files:
        with Image.open(f) as img:
            dims[f] = img.size
    # Si usa la dimensione più frequente (per BSDS500 è 481 x 321): così le celle del mosaico sono uguali.
    cell, _ = collections.Counter(dims.values()).most_common(1)[0]
    usable = [f for f in files if dims[f] == cell]
    print("Immagini nel dataset: %d; dimensione più frequente: %d x %d (%d immagini)" %
          (len(files), cell[0], cell[1], len(usable)))
    # Ordine casuale riproducibile.
    random.Random(seed).shuffle(usable)
    big = max(sizes)
    cols, rows = math.ceil(big / cell[0]), math.ceil(big / cell[1])
    needed = cols * rows
    if needed > len(usable):
        print("ATTENZIONE: servono %d immagini per il mosaico %d x %d ma ce ne sono %d: alcune vengono ripetute."
              % (needed, big, big, len(usable)))
    # Alloca soltanto la superficie richiesta: PIL ritaglia le celle ai bordi.
    canvas = Image.new("RGB", (big, big))
    used = []
    for idx in range(needed):
        f = usable[idx % len(usable)]
        used.append(f.name)
        with Image.open(f) as img:
            canvas.paste(img.convert("RGB"), ((idx % cols) * cell[0], (idx // cols) * cell[1]))
    print("Mosaico: %d x %d celle (%d immagini) -> %d x %d pixel" %
          (cols, rows, needed, canvas.size[0], canvas.size[1]))
    return canvas, used, cell


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--mosaic", help="cartella con le immagini del dataset (per esempio images/bsds500)")
    group.add_argument("--source", help="una sola immagine di partenza")
    parser.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 2048, 4096],
                        help="lati (in pixel) delle immagini quadrate da creare")
    parser.add_argument("--out", default=str(common.ROOT / "images" / "bench"), help="cartella di destinazione")
    parser.add_argument("--format", choices=["png", "jpg"], default="png",
                        help="formato di uscita (png: senza perdita, jpg: più leggero)")
    parser.add_argument("--seed", type=int, default=1, help="seme dell'ordine casuale delle immagini del mosaico")
    args = parser.parse_args()
    if any(size <= 0 for size in args.sizes) or len(set(args.sizes)) != len(args.sizes):
        parser.error("--sizes deve contenere interi positivi e distinti")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    manifest = {"ridimensionamento": "nessuno (mosaico)" if args.mosaic else "Lanczos"}

    if args.mosaic:
        canvas, used, cell = build_mosaic(args.mosaic, args.sizes, args.seed)
        for size in sorted(args.sizes):
            # Ritaglio in alto a sinistra: contenuto alla risoluzione originale del dataset.
            # Evita una seconda allocazione dell'immagine più grande.
            img = canvas if size == max(args.sizes) else canvas.crop((0, 0, size, size))
            name = save(img, out_dir, size, args.format)
            files.append({"file": name, "lato": size, "pixel": size * size})
            print("  %-16s %5d x %-5d (%d pixel)" % (name, size, size, size * size))
        manifest.update({"tipo": "mosaico", "cartella_dataset": str(args.mosaic), "seme": args.seed,
                         "cella": list(cell), "immagini_usate_in_ordine": used})
    else:
        src_path = Path(args.source)
        with Image.open(src_path) as source:
            img = source.convert("RGB")
        w, h = img.size
        print("Sorgente: %s (%d x %d pixel)" % (src_path, w, h))
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        square = img.crop((left, top, left + side, top + side))
        for size in args.sizes:
            note = "ingrandita (interpolata)" if size > side else "ridotta" if size < side else "invariata"
            resized = square if size == side else square.resize((size, size), Image.LANCZOS)
            name = save(resized, out_dir, size, args.format)
            files.append({"file": name, "lato": size, "pixel": size * size, "operazione": note})
            print("  %-16s %5d x %-5d (%d pixel) %s" % (name, size, size, size * size, note))
        manifest.update({"tipo": "singola immagine", "sorgente": str(src_path),
                         "sha256_sorgente": common.file_sha256(src_path),
                         "dimensioni_sorgente": [w, h], "ritaglio_quadrato": side})

    for entry in files:
        entry["sha256"] = common.file_sha256(out_dir / entry["file"])
    manifest["file"] = files
    (out_dir / "bench_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Manifest scritto in %s" % (out_dir / "bench_manifest.json"))


if __name__ == "__main__":
    main()
