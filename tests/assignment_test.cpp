// Regressione per i pixel che restavano a -1 quando i centri si spostavano.
// Il test disattiva la connettività: non deve poter nascondere un errore nel clustering.
#include "slic.hpp"

#include <algorithm>
#include <cstdio>
#include <omp.h>
#include <vector>

namespace {
bool valid(const SlicResult& r, size_t n) {
    return r.numClusters > 0 && r.labels.size() == n &&
           r.recoveredPixels.size() == static_cast<size_t>(r.iterationsRun) &&
           r.residual.size() == static_cast<size_t>(r.iterationsRun) &&
           std::all_of(r.labels.begin(), r.labels.end(), [&](int k) {
               return k >= 0 && k < r.numClusters;
           });
}
}

int main() {
    // Mosaico sintetico fisso di celle 13x13, ritagliato a 53x61.
    // Con K=6 e m=10 la versione originale lasciava pixel senza etichetta.
    constexpr int W = 53, H = 61;
    constexpr size_t N = W * H;
    constexpr uint8_t colors[25][3] = {
        {255,72,135}, {136,173,176}, {166,177,94}, {4,182,51}, {25,166,228},
        {61,34,78}, {190,213,119}, {114,155,244}, {57,6,42}, {172,198,17},
        {101,102,157}, {243,80,131}, {61,148,64}, {107,208,204}, {149,85,245},
        {3,58,109}, {28,89,112}, {208,52,133}, {178,132,196}, {16,112,186},
        {218,113,122}, {250,192,5}, {1,91,165}, {28,224,247}, {188,39,230},
    };
    std::vector<uint8_t> rgb(3 * N);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const size_t i = static_cast<size_t>(y) * W + x;
            const auto& color = colors[(y / 13) * 5 + x / 13];
            std::copy_n(color, 3, rgb.data() + 3 * i);
        }

    const ImageLab lab = rgbToLab(rgb.data(), W, H);
    omp_set_dynamic(0);
    SlicParams p;
    p.K = 6;
    p.m = 10.0f;
    p.enforceConnectivity = false;

    bool recoveryTriggered = false;
    int checks = 0;
    // Controlla ogni prefisso delle dieci iterazioni: quindi non solo l'ultima.
    for (int iterations = 1; iterations <= 10; ++iterations) {
        p.iterations = iterations;
        const auto ref = slicSequential(lab, p);
        if (!valid(ref, N)) {
            std::fprintf(stderr, "Etichette sequenziali non valide a iterazione %d\n", iterations);
            return 1;
        }
        recoveryTriggered |= std::any_of(ref.recoveredPixels.begin(), ref.recoveredPixels.end(),
                                         [](size_t n) { return n != 0; });
        for (int threads : {1, 2, 4}) {
            omp_set_num_threads(threads);
            for (auto sched : {omp_sched_static, omp_sched_dynamic, omp_sched_guided, omp_sched_auto}) {
                omp_set_schedule(sched, 1);
                for (int tile : {0, 7, 128}) {
                    OmpParams op;
                    op.tile = tile;
                    const auto par = slicOmp(lab, p, op);
                    if (!valid(par, N) || par.labels != ref.labels || par.residual != ref.residual ||
                        par.recoveredPixels != ref.recoveredPixels || par.numClusters != ref.numClusters ||
                        par.iterationsRun != ref.iterationsRun ||
                        par.minThreadsUsed != threads || par.maxThreadsUsed != threads) {
                        std::fprintf(stderr,
                                     "Regressione: it=%d thread=%d schedule=%d tile=%d\n",
                                     iterations, threads, static_cast<int>(sched), tile);
                        return 1;
                    }
                    ++checks;
                }
            }
        }
        if (iterations == 10) {
            std::printf("Pixel recuperati per iterazione:");
            for (size_t n : ref.recoveredPixels) std::printf(" %zu", n);
            std::printf("\n");
        }
    }
    if (!recoveryTriggered) {
        std::fprintf(stderr, "Il caso di regressione non ha esercitato il recupero dei pixel\n");
        return 1;
    }

    // Con la connettività attiva verifica anche la validità della segmentazione finale.
    p.enforceConnectivity = true;
    const auto ref = slicSequential(lab, p);
    const auto par = slicOmp(lab, p, OmpParams{});
    const auto stats = connectivityStats(par);
    if (!valid(ref, N) || !valid(par, N) || par.labels != ref.labels ||
        par.residual != ref.residual || par.recoveredPixels != ref.recoveredPixels ||
        stats.components != stats.labelsUsed) {
        std::fprintf(stderr, "Segmentazione finale non valida\n");
        return 1;
    }
    std::printf("OK: %d confronti prima della connettivita' + controllo finale\n", checks);
    return 0;
}
