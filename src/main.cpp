// ============================================================================
// main.cpp  -  PROGRAMMA PRINCIPALE
//
// Legge gli argomenti da riga di comando, carica un'immagine, esegue SLIC nella
// versione scelta (sequenziale o OpenMP), stampa tempi e statistiche e, a
// richiesta, verifica il risultato contro la versione sequenziale (--verify),
// mostra le immagini in una finestra (--show) oppure le salva su file (--save).
// ============================================================================

// stb_image.h è una libreria "single header" per leggere immagini (JPG, PNG, ...).
// Definire STB_IMAGE_IMPLEMENTATION PRIMA di includerla dice di inserire qui anche il
// codice delle funzioni (e non solo le dichiarazioni). Va fatto in un solo file .cpp.
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
// Stessa cosa per stb_image_write.h, la libreria che scrive i PNG.
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

// Funzioni di OpenMP: omp_set_num_threads, omp_set_schedule, omp_get_max_threads, ...
#include <omp.h>

// std::all_of: verifica che tutte le etichette siano valide.
#include <algorithm>
// std::isfinite: verifica che la compattezza sia un numero finito.
#include <cmath>
// Orologio per misurare i tempi.
#include <chrono>
// Tempo CPU del processo (somma del lavoro dei thread, in ambiente POSIX).
#include <ctime>
// printf e fprintf per stampare a video.
#include <cstdio>
// Conversioni numeriche con controllo di formato e intervallo.
#include <cstdlib>
#include <cerrno>
#include <cctype>
#include <limits>
// std::ifstream: serve solo per controllare se un file esiste.
#include <fstream>
// std::string per percorsi e opzioni.
#include <string>
// std::vector per i buffer delle immagini e per la lista degli argomenti.
#include <vector>

// La nostra interfaccia SLIC.
#include "slic.hpp"
// Il visualizzatore a finestra.
#include "viewer.hpp"

// Funzioni di supporto private a questo file.
namespace {

// Vero se il file esiste e si può aprire in lettura.
bool fileExists(const std::string& path) {
    std::ifstream f(path);
    return f.good();
}

// Trova il file dell'immagine: prima come è stato scritto; se non esiste, lo cerca nella cartella
// "images" del progetto (il suo percorso è inserito da CMake in SLIC_IMAGE_DIR) e nelle sue
// sottocartelle del dataset (bsds500) e delle immagini per le misure (bench).
// Così basta scrivere "100007.jpg" invece del percorso completo.
std::string resolveImagePath(const std::string& arg) {
    // 1) il percorso così com'è (assoluto, oppure relativo alla cartella di lavoro).
    if (fileExists(arg)) return arg;
#ifdef SLIC_IMAGE_DIR
    // 2) lo stesso nome nella cartella images del progetto e nelle sottocartelle, in quest'ordine.
    const char* subDirs[] = {"", "bsds500/", "bench/"};
    for (const char* sub : subDirs) {
        const std::string candidate = std::string(SLIC_IMAGE_DIR) + "/" + sub + arg;
        if (fileExists(candidate)) return candidate;
    }
#endif
    // Non trovato: restituisce l'argomento originale, e sarà il caricamento a segnalare l'errore.
    return arg;
}

// Non accetta conversioni parziali (es. "15abc") o valori fuori intervallo.
bool parseInt(const std::string& input, int& out) {
    if (input.empty() || std::isspace(static_cast<unsigned char>(input.front()))) return false;
    char* end = nullptr;
    errno = 0;
    const long value = std::strtol(input.c_str(), &end, 10);
    if (errno == ERANGE || end == input.c_str() || *end != '\0' ||
        value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max())
        return false;
    out = static_cast<int>(value);
    return true;
}

bool parseFloat(const std::string& input, float& out) {
    if (input.empty() || std::isspace(static_cast<unsigned char>(input.front()))) return false;
    char* end = nullptr;
    errno = 0;
    const float value = std::strtof(input.c_str(), &end);
    if (errno == ERANGE || end == input.c_str() || *end != '\0' || !std::isfinite(value))
        return false;
    out = value;
    return true;
}

// Stampa come si usa il programma.
void printUsage(const char* prog) {
    std::fprintf(stderr,
                 "Uso: %s <immagine> [K=1000] [m=10] [iterazioni=10] [opzioni]\n"
                 "  <immagine>          percorso del file, oppure solo il nome di un file in images/ (anche in images/bsds500/ o images/bench/)\n"
                 "Opzioni generali:\n"
                 "  --version seq|omp   versione dell'algoritmo: sequenziale (predefinita) o OpenMP\n"
                 "  --show              mostra i risultati in una finestra (tasti 1-3 o frecce, Esc per chiudere)\n"
                 "  --save <prefisso>   salva i risultati in <prefisso>_boundaries.png e <prefisso>_mean.png\n"
                 "Opzioni della versione OpenMP:\n"
                 "  --threads N         numero di thread (predefinito: quelli della macchina)\n"
                 "  --schedule S        static (predefinito), dynamic, guided oppure auto\n"
                 "  --chunk N           dimensione del chunk dello scheduling (0 = predefinita)\n"
                 "  --tile N            lato dei tile in pixel per l'assegnamento (0 = passo S della griglia)\n"
                 "  --verify            esegue anche la versione sequenziale e confronta i risultati\n"
                 "Misure:\n"
                 "  --csv               stampa SOLO una riga CSV con parametri, tempi e checksum (per gli script di benchmark)\n"
                 "  --csv-header        stampa l'intestazione delle colonne del formato CSV ed esce\n",
                 prog);
}

// Durata CPU di un intervallo. std::clock può fallire: in quel caso non
// registriamo un tempo inventato o una misura incompleta.
double cpuSeconds(std::clock_t start, std::clock_t end) {
    if (start == static_cast<std::clock_t>(-1) ||
        end == static_cast<std::clock_t>(-1) || end < start)
        return -1.0;
    return (static_cast<double>(end) - static_cast<double>(start)) / CLOCKS_PER_SEC;
}

// Intestazione del formato CSV (opzione --csv): una riga per esecuzione, pensata per essere letta da uno script.
// I tempi sono in secondi. t_lab = conversione in Lab; t_slic = tutto SLIC; gli altri sono le fasi di SLIC.
const char* kCsvHeader =
    "version,threads,schedule,chunk,tile,K,m,iterations,width,height,pixels,clusters,S,"
    "t_lab,t_init,t_assign,t_update,t_conn,t_slic,cpu_lab,cpu_slic,checksum";

// Nome testuale di uno scheduling OpenMP.
const char* scheduleName(omp_sched_t kind) {
    return kind == omp_sched_static ? "static"
           : kind == omp_sched_dynamic ? "dynamic"
           : kind == omp_sched_guided ? "guided" : "auto";
}

} // fine del blocco con funzioni private

// Punto d'ingresso del programma. argc = numero di argomenti, argv = i testi degli argomenti
// (argv[0] è il nome del programma).
int main(int argc, char** argv) {
    // Argomenti "posizionali" (senza --): immagine, K, m, iterazioni, nell'ordine.
    std::vector<std::string> pos;
    // Opzioni generali: finestra, prefisso per salvare i file (vuoto = non salvare), versione.
    bool show = false;
    std::string savePrefix;
    std::string version = "seq";
    // Opzioni della versione OpenMP (0 = valore predefinito).
    int threads = 0, chunk = 0, tile = 0;
    // Nome dello scheduling richiesto (vuoto = static) e richiesta di verifica.
    std::string schedName;
    bool verify = false;
    // Modalità per gli script di misura: una sola riga CSV in uscita; oppure solo l'intestazione del CSV.
    bool csv = false, csvHeader = false;

    // Scorre gli argomenti, saltando argv[0] (il nome del programma).
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        // Funzione locale che legge il valore dell'opzione corrente (il testo successivo).
        // Se manca, stampa un errore ed esce.
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "L'opzione %s richiede un valore.\n", a.c_str());
                printUsage(argv[0]);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--show") {
            // Opzione senza valore.
            show = true;
        } else if (a == "--verify") {
            verify = true;
        } else if (a == "--csv") {
            csv = true;
        } else if (a == "--csv-header") {
            csvHeader = true;
        } else if (a == "--save") {
            savePrefix = value();
        } else if (a == "--version") {
            version = value();
        } else if (a == "--threads") {
            if (!parseInt(value(), threads) || threads < 0) {
                std::fprintf(stderr, "Valore non valido per %s: atteso un intero non negativo.\n", a.c_str());
                return 1;
            }
        } else if (a == "--schedule") {
            schedName = value();
        } else if (a == "--chunk") {
            if (!parseInt(value(), chunk) || chunk < 0) {
                std::fprintf(stderr, "Valore non valido per %s: atteso un intero non negativo.\n", a.c_str());
                return 1;
            }
        } else if (a == "--tile") {
            if (!parseInt(value(), tile) || tile < 0) {
                std::fprintf(stderr, "Valore non valido per %s: atteso un intero non negativo.\n", a.c_str());
                return 1;
            }
        } else if (a.rfind("--", 0) == 0) {
            // Qualsiasi altro argomento che inizia con "--" è un'opzione sconosciuta.
            std::fprintf(stderr, "Opzione sconosciuta: %s\n", a.c_str());
            printUsage(argv[0]);
            return 1;
        } else {
            // Argomento posizionale.
            pos.push_back(a);
        }
    }
    // --csv-header: stampa i nomi delle colonne ed esce, senza bisogno di un'immagine.
    if (csvHeader) {
        std::printf("%s\n", kCsvHeader);
        return 0;
    }
    // Serve almeno il percorso dell'immagine; più di quattro argomenti posizionali sono troppi.
    if (pos.empty() || pos.size() > 4) {
        printUsage(argv[0]);
        // Un valore di uscita diverso da 0 segnala un errore.
        return 1;
    }
    // Controlli sui valori delle opzioni.
    if (version != "seq" && version != "omp") {
        std::fprintf(stderr, "Versione non valida: %s (usa seq oppure omp)\n", version.c_str());
        return 1;
    }
    if (!schedName.empty() && schedName != "static" && schedName != "dynamic" && schedName != "guided" &&
        schedName != "auto") {
        std::fprintf(stderr, "Scheduling non valido: %s (usa static, dynamic, guided o auto)\n", schedName.c_str());
        return 1;
    }
    // In modalità --csv l'uscita deve essere una sola riga: niente verifica, finestra o salvataggio.
    if (csv && (verify || show || !savePrefix.empty())) {
        std::fprintf(stderr, "--csv non si può combinare con --verify, --show o --save.\n");
        return 1;
    }
    // Le opzioni OpenMP non hanno effetto sulla versione sequenziale: lo segnaliamo.
    if (version == "seq" && (threads > 0 || !schedName.empty() || chunk > 0 || tile > 0 || verify)) {
        std::fprintf(stderr, "Nota: --threads, --schedule, --chunk, --tile e --verify valgono solo con --version omp.\n");
    }

    // Parametri con i valori predefiniti definiti in slic.hpp.
    SlicParams p;
    // Se presenti, gli argomenti posizionali successivi sovrascrivono K, m e il numero di iterazioni.
    // Validazione di formato, intervallo e segno dei parametri SLIC.
    if ((pos.size() > 1 && !parseInt(pos[1], p.K)) ||
        (pos.size() > 2 && !parseFloat(pos[2], p.m)) ||
        (pos.size() > 3 && !parseInt(pos[3], p.iterations)) ||
        p.K <= 0 || p.iterations <= 0 || p.m <= 0.0f) {
        std::fprintf(stderr,
            "Parametri non validi: K e iterazioni devono essere interi positivi, m finito e positivo.\n");
        return 1;
    }

    // Configurazione di OpenMP (solo per la versione parallela).
    OmpParams op;
    op.tile = tile;
    int requestedThreads = 1;
    if (version == "omp") {
        // Numero di thread: se non specificato resta quello predefinito della macchina.
        // Il runtime non deve ridurre dinamicamente il team durante un benchmark.
        omp_set_dynamic(0);
        if (threads > 0) omp_set_num_threads(threads);
        requestedThreads = threads > 0 ? threads : omp_get_max_threads();
        // Scheduling: lo si imposta sempre in modo esplicito (static se non richiesto), così il
        // comportamento è lo stesso con ogni compilatore (il predefinito di GCC e Clang è diverso).
        omp_sched_t kind = omp_sched_static;
        if (schedName == "dynamic") kind = omp_sched_dynamic;
        else if (schedName == "guided") kind = omp_sched_guided;
        else if (schedName == "auto") kind = omp_sched_auto;
        // Chunk 0 = lascia scegliere la dimensione predefinita al runtime.
        omp_set_schedule(kind, chunk);
    }

    // Trova il file (come scritto, oppure nella cartella images del progetto).
    const std::string path = resolveImagePath(pos[0]);

    // Carica l'immagine come RGB a 8 bit con 3 canali, qualunque sia il formato del file.
    // w, h = larghezza e altezza; channels = canali originali del file (qui non ci serve).
    int w = 0, h = 0, channels = 0;
    // L'ultimo argomento (3) obbliga stb a restituire sempre 3 canali (R,G,B).
    uint8_t* data = stbi_load(path.c_str(), &w, &h, &channels, 3);
    // Se il caricamento fallisce stb restituisce un puntatore nullo.
    if (!data) {
        std::fprintf(stderr, "Impossibile leggere %s: %s\n", path.c_str(), stbi_failure_reason());
        return 1;
    }
    // K non può superare il numero di pixel dell'immagine.
    const size_t N = static_cast<size_t>(w) * h;
    // Alcuni contatori e le etichette della libreria sono interi con segno.
    if (w <= 0 || h <= 0 || N > static_cast<size_t>(std::numeric_limits<int>::max() - 1)) {
        std::fprintf(stderr, "Dimensioni dell'immagine non supportate.\n");
        stbi_image_free(data);
        return 1;
    }
    if (static_cast<size_t>(p.K) > N) {
        std::fprintf(stderr,
            "K non può superare il numero di pixel dell'immagine.\n");
        stbi_image_free(data);
        return 1;
    }

    // Limite conservativo: S >= 1 e d_xy non supera la diagonale.
    // Lascia margine affinché D resti finita anche nel recupero globale dei pixel.
    const double diagonal = std::max(1.0, std::hypot(double(w), double(h)));
    if (static_cast<double>(p.m) * diagonal > std::numeric_limits<float>::max() / 4.0) {
        std::fprintf(stderr, "Parametri non validi: m troppo grande per la distanza in float.\n");
        stbi_image_free(data);
        return 1;
    }

    // Riepilogo dei parametri usati (non in modalità --csv).
    if (!csv) std::printf("Immagine %s (%dx%d, %zu pixel), K=%d, m=%.1f, iterazioni=%d\n", path.c_str(), w, h, N, p.K, p.m,
                p.iterations);

    // Alias dell'orologio monotono.
    using Clock = std::chrono::steady_clock;
    // Misura la conversione in spazio Lab, con la versione scelta.
    auto cpu0 = std::clock();
    auto t0 = Clock::now();
    int labThreads = 1;
    ImageLab lab = (version == "omp") ? rgbToLabOmp(data, w, h, &labThreads) : rgbToLab(data, w, h);
    const double tLab = std::chrono::duration<double>(Clock::now() - t0).count();
    const double cpuLab = cpuSeconds(cpu0, std::clock());

    // Misura tutto SLIC (senza la conversione e senza la visualizzazione o il salvataggio).
    cpu0 = std::clock();
    t0 = Clock::now();
    SlicResult res = (version == "omp") ? slicOmp(lab, p, op) : slicSequential(lab, p);
    const double tSlic = std::chrono::duration<double>(Clock::now() - t0).count();
    const double cpuSlic = cpuSeconds(cpu0, std::clock());
    if (cpuLab < 0.0 || cpuSlic < 0.0) {
        std::fprintf(stderr, "Impossibile misurare il tempo CPU del processo.\n");
        stbi_image_free(data);
        return 1;
    }

    // Rifiuta misure con team diversi da quello richiesto, ad esempio per OMP_THREAD_LIMIT.
    // I numeri sono osservati dentro le regioni parallele, non dedotti da omp_get_max_threads().
    if (version == "omp" && (labThreads != requestedThreads ||
        res.minThreadsUsed != requestedThreads || res.maxThreadsUsed != requestedThreads)) {
        std::fprintf(stderr,
            "Numero di thread OpenMP non corrispondente: richiesti %d, Lab %d, SLIC min %d max %d.\n",
            requestedThreads, labThreads, res.minThreadsUsed, res.maxThreadsUsed);
        stbi_image_free(data);
        return 1;
    }

    // Verifica della validità delle etichette prodotte (fuori dalla parte cronometrata).
    const bool labelsValid =
        res.numClusters > 0 &&
        res.labels.size() == N &&
        std::all_of(res.labels.begin(), res.labels.end(),
            [&](int label) {
                return label >= 0 && label < res.numClusters;
            });

    if (!labelsValid) {
        std::fprintf(stderr,
            "Errore: la segmentazione contiene etichette non valide.\n");
        stbi_image_free(data);
        return 2;
    }

    // Modalità --csv: una sola riga con parametri effettivi, tempi e checksum, poi si termina.
    if (csv) {
        // Parametri effettivi: per la versione sequenziale 1 thread e nessuno scheduling.
        int csvThreads = 1, csvChunk = 0, csvTile = 0;
        const char* csvSched = "none";
        if (version == "omp") {
            omp_sched_t kind;
            omp_get_schedule(&kind, &csvChunk);
            csvSched = scheduleName(kind);
            csvThreads = res.maxThreadsUsed;
            csvTile = op.tile > 0 ? op.tile : res.S;
        }
        std::printf("%s,%d,%s,%d,%d,%d,%.9g,%d,%d,%d,%zu,%d,%d,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%016llx\n", version.c_str(),
                    csvThreads, csvSched, csvChunk, csvTile, p.K, p.m, res.iterationsRun, w, h, N, res.numClusters,
                    res.S, tLab, res.t.init_s, res.t.assign_s, res.t.update_s, res.t.connectivity_s, tSlic, cpuLab, cpuSlic,
                    static_cast<unsigned long long>(labelsChecksum(res)));
        stbi_image_free(data);
        return 0;
    }

    // Stampa la versione eseguita e, per OpenMP, i parametri effettivi.
    if (version == "omp") {
        // Legge dal runtime lo scheduling in uso e lo traduce in testo.
        omp_sched_t kind;
        int ch = 0;
        omp_get_schedule(&kind, &ch);
        const char* kindName = scheduleName(kind);
        std::printf("Versione: omp | thread: %d | schedule: %s (chunk %d) | tile: %d\n", res.maxThreadsUsed,
                    kindName, ch, op.tile > 0 ? op.tile : res.S);
    } else {
        std::printf("Versione: seq\n");
    }
    // Il layout è noto a tempo di compilazione; non modifica l'intestazione CSV.
#ifdef SLIC_LAYOUT_AOS
    std::printf("Layout pixel Lab: AoS\n");
#else
    std::printf("Layout pixel Lab: SoA\n");
#endif
    // Stampa il passo della griglia e il numero di superpixel ottenuti.
    std::printf("Passo griglia S=%d, superpixel: %d\n", res.S, res.numClusters);
    // Il residuo descrive lo spostamento dei centri (non è necessariamente monotono).
    std::printf("Residuo E per iterazione:");
    for (double e : res.residual) std::printf(" %.1f", e);
    std::printf("\n");
    std::printf("Pixel recuperati per iterazione:");
    for (size_t n : res.recoveredPixels) std::printf(" %zu", n);
    std::printf("\n");
    // Stampa i tempi di ogni fase.
    std::printf("Tempi [s]: conversione Lab %.4f | SLIC totale %.4f (init %.4f, assegnamento %.4f, update %.4f, connettivita' %.4f)\n",
                tLab, tSlic, res.t.init_s, res.t.assign_s, res.t.update_s, res.t.connectivity_s);
    std::printf("Tempo CPU del processo [s]: conversione Lab %.4f | SLIC %.4f | totale %.4f\n",
                cpuLab, cpuSlic, cpuLab + cpuSlic);
    // Statistiche di connettività: fuori dalla parte cronometrata.
    const ConnectivityStats cs = connectivityStats(res);

    // Ogni superpixel deve essere una sola componente connessa.
    if (p.enforceConnectivity && cs.components != cs.labelsUsed) {
        std::fprintf(stderr,
            "Errore: la segmentazione contiene superpixel disconnessi.\n");
        stbi_image_free(data);
        return 2;
    }
    // Se componenti connesse e etichette usate coincidono, ogni superpixel è in un solo pezzo.
    std::printf("Componenti connesse: %d, etichette usate: %d%s\n", cs.components, cs.labelsUsed,
                cs.components == cs.labelsUsed ? " (tutti i superpixel sono connessi)" : " (ci sono superpixel non connessi)");
    // Checksum delle etichette, in esadecimale a 16 cifre: serve per confrontare le versioni.
    std::printf("Checksum etichette: %016llx\n", static_cast<unsigned long long>(labelsChecksum(res)));

    // Codice di uscita del programma: 0 = tutto bene. La verifica lo porta a 2 se il risultato è diverso,
    // così uno strumento esterno (ctest, uno script) si accorge del fallimento.
    int exitCode = 0;

    // Verifica contro la versione sequenziale (solo per la versione OpenMP).
    if (verify && version == "omp") {
        // Converte di nuovo in Lab con la versione sequenziale e confronta i tre piani, valore per valore.
        ImageLab labRef = rgbToLab(data, w, h);
#ifdef SLIC_LAYOUT_AOS
        const bool labEqual = labRef.pixels == lab.pixels;
#else
        const bool labEqual = labRef.L == lab.L && labRef.a == lab.a && labRef.b == lab.b;
#endif
        // Esegue SLIC sequenziale sullo stesso input e ne misura il tempo.
        t0 = Clock::now();
        SlicResult ref = slicSequential(labRef, p);
        const double tRef = std::chrono::duration<double>(Clock::now() - t0).count();
        // Conta i pixel con etichetta diversa e confronta numero di superpixel e residui.
        size_t diff = 0;
        for (size_t i = 0; i < ref.labels.size(); ++i)
            if (ref.labels[i] != res.labels[i]) ++diff;
        const bool sameResidual = ref.residual == res.residual;
        const bool sameRecovery = ref.recoveredPixels == res.recoveredPixels;
        const bool ok = labEqual && diff == 0 && ref.numClusters == res.numClusters &&
                        sameResidual && sameRecovery;
        std::printf("Verifica: conversione Lab %s | etichette diverse: %zu su %zu | residui %s | recuperi %s -> %s\n",
                    labEqual ? "identica" : "DIVERSA", diff, ref.labels.size(), sameResidual ? "identici" : "DIVERSI",
                    sameRecovery ? "identici" : "DIVERSI",
                    ok ? "OK, risultato identico alla versione sequenziale" : "ATTENZIONE: risultato diverso");
        std::printf("Tempo SLIC: sequenziale %.4f s, OpenMP %.4f s, speedup %.2f (una sola misura: indicativo)\n", tRef,
                    tSlic, tRef / tSlic);
        // Risultato diverso dalla sequenziale: l'esecuzione termina con un errore.
        if (!ok) exitCode = 2;
    }

    // Output: costruito solo se serve (finestra o salvataggio) e fuori dalla regione cronometrata.
    if (show || !savePrefix.empty()) {
        // Copia l'immagine originale (3 byte per pixel) e vi disegna sopra i confini.
        std::vector<uint8_t> boundaries(data, data + static_cast<size_t>(3) * w * h);
        drawBoundaries(boundaries, res);
        // Immagine "a mosaico": ogni superpixel con il suo colore medio.
        std::vector<uint8_t> mean = meanColorImage(data, res);

        // Salvataggio su file, solo se è stato chiesto con --save.
        if (!savePrefix.empty()) {
            // L'ultimo argomento di stbi_write_png è la lunghezza di una riga in byte (w * 3).
            stbi_write_png((savePrefix + "_boundaries.png").c_str(), w, h, 3, boundaries.data(), w * 3);
            stbi_write_png((savePrefix + "_mean.png").c_str(), w, h, 3, mean.data(), w * 3);
            std::printf("Salvati: %s_boundaries.png e %s_mean.png\n", savePrefix.c_str(), savePrefix.c_str());
        }
        // Finestra, solo se è stata chiesta con --show.
        if (show) {
            // Le tre immagini tra cui si può scegliere nella finestra.
            std::vector<ViewImage> views = {
                {"Immagine originale", data},
                {"Contorni dei superpixel", boundaries.data()},
                {"Colori medi dei superpixel", mean.data()},
            };
            // Parte mostrando i contorni (indice 1). Il programma resta qui finché la finestra non viene chiusa.
            showImages(views, w, h, 1);
        }
    }

    // Libera la memoria allocata da stb per l'immagine.
    stbi_image_free(data);
    // 0 = esecuzione terminata correttamente; 2 = la verifica ha trovato differenze.
    return exitCode;
}
