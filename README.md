# SLIC Superpixels OpenMP

Progetto mid-term del corso di **Parallel Programming** — Edoardo Cravegni.

Implementazione in C++17 dell'algoritmo SLIC (*Simple Linear Iterative Clustering*) per la segmentazione di immagini in superpixel. Il programma dispone di una versione sequenziale e di una versione parallela su CPU con OpenMP.

## Contenuto della repository

```text
slic-superpixels-openmp/
├── src/                     # Codice sorgente C++ e visualizzatore
│   ├── main.cpp             # Interfaccia a riga di comando
│   ├── slic.cpp             # Versione sequenziale
│   └── slic_omp.cpp         # Versione OpenMP
├── third_party/             # Librerie per la gestione delle immagini
├── scripts/                 # Preparazione, benchmark e analisi
├── tests/                   # Test di correttezza e regressione
├── CMakeLists.txt           # Configurazione della compilazione
├── CMakePresets.json        # Profili di compilazione e test
├── requirements.txt         # Dipendenze Python
└── README.md
```

Le directory `build/`, `images/` (dataset e immagini generate) e `results/` vengono utilizzate localmente.

## Predisposizione dell'ambiente di sviluppo

Sono necessari Git, un compilatore C++17, OpenMP e CMake (≥ 3.21). Python 3 è necessario solo per gli script; SDL2 è facoltativa e abilita la visualizzazione in finestra.

Su macOS con Apple Silicon e Homebrew, dopo aver installato i Command Line Tools di Xcode:

```bash
brew install cmake libomp python
brew install sdl2  # facoltativo
```

Su Linux (Debian/Ubuntu), per utilizzare GCC:

```bash
sudo apt update
sudo apt install git cmake g++ python3 python3-venv
sudo apt install libsdl2-dev  # facoltativo
```

Clonare la repository:

```bash
git clone https://github.com/edocrave99/slic-superpixels-openmp.git
cd slic-superpixels-openmp
```

## Compilazione

```bash
cmake --preset release -DSLIC_LAYOUT=SOA -DSLIC_VECTORIZATION=EXPLICIT
cmake --build --preset release --parallel
```

L'eseguibile generato è `build/release/slic` e comprende entrambe le versioni dell'algoritmo.

## Utilizzo

È possibile utilizzare una propria immagine senza scaricare il dataset. La sintassi è:

```text
./build/release/slic <immagine> [K=1000] [m=10] [iterazioni=10] [opzioni]
```

L'immagine può essere indicata tramite percorso assoluto o relativo, oppure tramite il nome di un file presente in `images/`, `images/bsds500/` o `images/bench/`.

### Esempi di esecuzione

Sostituire `immagine.jpg` con il percorso o il nome della propria immagine.

```bash
# Versione sequenziale
./build/release/slic immagine.jpg 1000 10 10 --version seq

# Versione OpenMP con 4 thread
./build/release/slic immagine.jpg 1000 10 10 --version omp --threads 4

# Confronto con il risultato sequenziale
./build/release/slic immagine.jpg --version omp --threads 4 --verify

# Salvataggio dei risultati
./build/release/slic immagine.jpg --version omp --threads 4 --save out_slic

# Visualizzazione in finestra (richiede SDL2)
./build/release/slic immagine.jpg --show
```

Il salvataggio produce `out_slic_boundaries.png` (contorni dei superpixel) e `out_slic_mean.png` (colori medi delle regioni). Nella finestra usare i tasti 1–3 o le frecce per cambiare vista ed Esc per chiuderla.

Per tutti i parametri e le opzioni disponibili, consultare la [tabella di riferimento dei comandi](#tabella-di-riferimento-dei-comandi).

## Benchmark

### Preparazione delle immagini

Configurare l'ambiente Python dalla directory principale del progetto:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Scaricare il dataset [BSDS500](https://www.kaggle.com/datasets/balraj98/berkeley-segmentation-dataset-500-bsds500) e riunire le 500 foto JPEG originali delle partizioni train, val e test in `images/bsds500/`.

Generare le immagini per prove rapide:

```bash
python3 scripts/prepare_images.py --mosaic images/bsds500 --sizes 1024 2048 4096 --seed 1
```

Per riprodurre le immagini della campagna definitiva, generare invece tutte le risoluzioni insieme, usando le stesse sorgenti:

```bash
python3 scripts/prepare_images.py --mosaic images/bsds500 \
  --sizes 1024 2048 4096 8192 16384 --seed 1
```

Le immagini sono salvate in `images/bench/`. Le risoluzioni maggiori richiedono molta RAM e tempo di esecuzione.

### Prova rapida

Con la build Release già compilata e le immagini fino a 4096 disponibili:

```bash
python3 scripts/run_benchmarks.py --experiments scaling \
  --exe build/release/slic --reps 1 --warmup 0 --out results/smoke
python3 scripts/analyze.py --out results/smoke --metric t_slic
```

### Compilazione delle varianti sperimentali

Per gli esperimenti `vectorization` e `layout`, compilare le sei combinazioni di `SLIC_LAYOUT` (`SOA`, `AOS`) e `SLIC_VECTORIZATION` (`OFF`, `AUTO`, `EXPLICIT`):

```bash
for layout in soa aos; do
  for mode in off auto explicit; do
    dir="build/layout-${layout}-${mode}"
    cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release -DSANITIZE="" \
      -DSLIC_LAYOUT="$(printf '%s' "$layout" | tr '[:lower:]' '[:upper:]')" \
      -DSLIC_VECTORIZATION="$(printf '%s' "$mode" | tr '[:lower:]' '[:upper:]')" || exit 1
    cmake --build "$dir" --parallel || exit 1
  done
done
```

### Esecuzione degli esperimenti e analisi

Il file `scripts/benchmark_config.json` definisce le immagini, i parametri e le ripetizioni dei singoli esperimenti. Dopo aver compilato le varianti:

```bash
python3 scripts/run_benchmarks.py \
  --experiments scaling schedule tile kscan dataset vectorization layout \
  --out results/benchmarks
python3 scripts/analyze.py --out results/benchmarks --metric t_slic --metric-subdir
```

Usare `--reps N` per modificare le ripetizioni e `--estimate` per stimarne la durata prima di avviare la campagna (esegue comunque un giro di prova).

Per riprodurre le campagne del report, se sono disponibili i rispettivi file JSON:

```bash
python3 scripts/run_benchmarks.py --config scripts/benchmark_config_final.json \
  --experiments scaling schedule tile kscan dataset vectorization layout \
  --reps 25 --out results/final

python3 scripts/run_benchmarks.py --config scripts/benchmark_config_confirmation.json \
  --experiments confirmation --reps 10 --out results/confirmation
```

Per analizzare queste campagne, sostituire `results/benchmarks` nel comando di analisi con la directory corrispondente.

L'analisi può essere eseguita anche con `--metric t_total`. I risultati grezzi, le tabelle e i grafici si trovano rispettivamente nelle sottocartelle `raw/`, `summary/` e `figures/` della directory di output. Una nuova esecuzione completata sostituisce i risultati grezzi precedenti dello stesso esperimento nella stessa directory: usare directory differenti per conservare più campagne.

## Verifica e test

Per eseguire i test della build Release (anche senza dataset):

```bash
ctest --preset release -j 1
```

Per una verifica con AddressSanitizer e UndefinedBehaviorSanitizer:

```bash
cmake --preset asan-ubsan
cmake --build --preset asan-ubsan --parallel
ctest --preset asan-ubsan -j 1
```

Per i test Python degli script (ambiente virtuale attivo):

```bash
python3 -m unittest discover -s tests -p test_benchmarks.py
```

Usare le build Release senza sanitizer per i benchmark. Le build con ThreadSanitizer e OpenMP richiedono un ambiente adeguato (Clang, libomp e Archer su Linux).

## Tabella di riferimento dei comandi

Le tabelle riportano i comandi e le opzioni del progetto. I valori tra `< >` sono da sostituire; le parentesi quadre indicano argomenti facoltativi.

### Eseguibile `slic`

| Argomento / opzione | Descrizione | Valore predefinito |
|---|---|---|
| `<immagine>` | Percorso o nome dell'immagine da segmentare (obbligatorio, salvo `--csv-header`) | — |
| `K` | Numero desiderato di superpixel (intero positivo, non superiore al numero di pixel) | `1000` |
| `m` | Compattezza dei superpixel (valore finito e positivo) | `10` |
| `iterazioni` | Numero di iterazioni (intero positivo) | `10` |
| `--version seq\|omp` | Seleziona la versione sequenziale o OpenMP | `seq` |
| `--threads N` | Numero di thread; `0` usa il massimo del runtime | `0` |
| `--schedule static\|dynamic\|guided\|auto` | Politica di scheduling OpenMP | `static` |
| `--chunk N` | Dimensione del chunk; `0` usa quella predefinita del runtime | `0` |
| `--tile N` | Lato dei tile in pixel; `0` usa il passo S della griglia | `0` |
| `--verify` | Confronta il risultato OpenMP con quello sequenziale | Disattivato |
| `--show` | Mostra la segmentazione in una finestra SDL2 | Disattivato |
| `--save <prefisso>` | Salva `<prefisso>_boundaries.png` e `<prefisso>_mean.png` | Disattivato |
| `--csv` | Stampa una riga CSV con parametri, tempi e checksum | Disattivato |
| `--csv-header` | Stampa solo l'intestazione CSV ed esce, senza richiedere un'immagine | Disattivato |

Le opzioni `--threads`, `--schedule`, `--chunk`, `--tile` e `--verify` riguardano la versione OpenMP. `--csv` non è combinabile con `--verify`, `--show` o `--save`. Per visualizzare la sintassi direttamente nel terminale, eseguire `./build/release/slic` senza argomenti.

### Preparazione delle immagini – `python3 scripts/prepare_images.py`

| Opzione | Descrizione | Valore predefinito |
|---|---|---|
| `--mosaic <directory>` | Genera immagini a mosaico dalle fotografie della directory | — |
| `--source <immagine>` | Genera immagini ridimensionando un'unica immagine di partenza | — |
| `--sizes N [N ...]` | Lati in pixel delle immagini quadrate da generare | `512 1024 2048 4096` |
| `--out <directory>` | Directory di destinazione | `images/bench/` |
| `--format png\|jpg` | Formato delle immagini generate | `png` |
| `--seed N` | Seme per l'ordine delle immagini del mosaico | `1` |
| `-h` / `--help` | Mostra la guida dello script | — |

Specificare esattamente una delle opzioni `--mosaic` e `--source`.

### Esecuzione dei benchmark – `python3 scripts/run_benchmarks.py`

| Opzione | Descrizione | Valore predefinito |
|---|---|---|
| `--config <file.json>` | File di configurazione della campagna | `scripts/benchmark_config.json` |
| `--experiments <nome> [<nome> ...]` | Uno o più esperimenti da eseguire; obbligatorio | — |
| `--reps N` | Ripetizioni misurate per configurazione (N > 0) | Dal file JSON, in assenza `30` |
| `--warmup N` | Esecuzioni di riscaldamento da scartare (N ≥ 0) | Dal file JSON, in assenza `2` |
| `--exe <percorso>` | Eseguibile alternativo (non per esperimenti che confrontano più build) | Dal file JSON |
| `--estimate` | Stima la durata eseguendo un giro di prova, senza salvare misure | Disattivato |
| `--keep-going` | Prosegue a fini diagnostici se un checksum differisce dal riferimento; conserva solo un CSV `.partial` | Disattivato |
| `--no-caffeinate` | Non impedisce la sospensione automatica del Mac | Disattivato |
| `--out <directory>` | Directory di destinazione dei risultati | `results/` |
| `-h` / `--help` | Mostra la guida dello script | — |

#### Esperimenti disponibili

| Nome per `--experiments` | Descrizione |
|---|---|
| `scaling` | Confronto al variare del numero di thread e della risoluzione |
| `schedule` | Confronto delle politiche di scheduling e delle dimensioni dei chunk |
| `tile` | Confronto delle dimensioni dei tile |
| `kscan` | Confronto al variare di K, il numero desiderato di superpixel |
| `dataset` | Confronto sequenziale/OpenMP sulle immagini del dataset |
| `vectorization` | Confronto delle modalità SIMD: OFF, AUTO, EXPLICIT |
| `layout` | Confronto dei layout SoA e AoS con le modalità SIMD |
| `confirmation` | Confronto delle configurazioni combinate selezionate (richiede il profilo di conferma) |

### Analisi dei risultati – `python3 scripts/analyze.py`

| Argomento / opzione | Descrizione | Valore predefinito |
|---|---|---|
| `[file.csv ...]` | File CSV da analizzare; accetta anche pattern glob | CSV più recente di ogni esperimento in `raw/` |
| `--metric t_slic\|t_total` | Solo SLIC oppure conversione Lab + SLIC | `t_total` |
| `--out <directory>` | Directory dei risultati | `results/` |
| `--metric-subdir` | Separa tabelle e grafici per metrica | Disattivato |
| `--bootstrap N` | Numero di ricampionamenti per gli intervalli di confidenza | `2000` |
| `--seed N` | Seme per rendere riproducibili i ricampionamenti | `1` |
| `-h` / `--help` | Mostra la guida dello script | — |

### Compilazione e test

| Comando | Descrizione |
|---|---|
| `cmake --list-presets` | Elenca i profili di configurazione disponibili |
| `cmake --preset <profilo>` | Configura la build usando il profilo selezionato |
| `cmake --build --preset <profilo> --parallel` | Compila il profilo in parallelo |
| `cmake -S . -B <directory> [opzioni]` | Configura una build personalizzata |
| `cmake --build <directory> --parallel [N]` | Compila la build (facoltativamente con N processi di compilazione) |
| `ctest --preset <profilo> -j 1` | Esegue i test del profilo uno alla volta |
| `ctest --test-dir <directory> -j 1 --output-on-failure` | Esegue i test di una build personalizzata, mostrando gli errori |
| `ctest --test-dir <directory> -N` | Elenca i test senza eseguirli |
| `ctest --test-dir <directory> -L <etichetta> --output-on-failure` | Esegue solo i test dell'etichetta indicata |
| `ctest --test-dir <directory> -R <regexp> --output-on-failure` | Esegue solo i test il cui nome corrisponde all'espressione regolare |
| `python3 -m unittest discover -s tests -p test_benchmarks.py` | Esegue i test Python degli script |

| Profilo CMake | Descrizione |
|---|---|
| `release` | Build ottimizzata per l'utilizzo e le misure |
| `asan-ubsan` | Build di verifica con AddressSanitizer e UndefinedBehaviorSanitizer |
| `tsan-clang` | Build di verifica con ThreadSanitizer; da usare su Linux con Clang, libomp e Archer |

| Opzione di configurazione CMake | Valori ammessi / descrizione |
|---|---|
| `-DCMAKE_BUILD_TYPE=<tipo>` | `Release` per le misure o `Debug` per la verifica |
| `-DSLIC_LAYOUT=<layout>` | `SOA` (predefinito) oppure `AOS` |
| `-DSLIC_VECTORIZATION=<modalità>` | `OFF` (vettorizzazione disabilitata), `AUTO` (automatica), `EXPLICIT` (automatica + direttiva SIMD, predefinito) |
| `-DSANITIZE=<valore>` | Stringa vuota (nessun sanitizer, predefinito), `address`, `undefined`, `address,undefined` oppure `thread` |
| `-DSLIC_TEST_IMAGE=<percorso>` | Immagine utilizzata nei test; vuoto = selezione automatica |
| `-DSLIC_CORES=N` | Numero di core fisici usato per configurare i test; `0` = rilevamento automatico |
| `-DARCHER_LIBRARY=<percorso>` | Percorso di `libarcher.so` per TSan su Linux; normalmente ricercata automaticamente |

Le principali etichette CTest sono `baseline`, `scaling`, `schedule`, `tile`, `params`, `dataset`, `edge_cases`, `invalid_params`, `runtime` e `assignment`.

Le scelte algoritmiche, le tecniche di parallelizzazione e l'analisi delle prestazioni sono trattate nel report del progetto.
