# Versione minima di CMake richiesta per leggere questo file (3.21 serve anche per i preset).
cmake_minimum_required(VERSION 3.21)
# Nome del progetto e linguaggio usato (solo C++).
project(slic_openmp LANGUAGES CXX)

# Standard C++ da usare: C++17 (serve per std::clamp).
set(CMAKE_CXX_STANDARD 17)
# Se il compilatore non supporta C++17 la configurazione fallisce, invece di ripiegare su uno standard più vecchio.
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Se non è stato scelto un profilo (Debug/Release), usa Release (ottimizzato).
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ----------------------------------------------------------------------------
# SANITIZER (come nelle slide del corso). Vuoto = nessun sanitizer: è la build per le MISURE.
# Una build separata (cartella diversa) per ogni strumento, ad esempio:
#   cmake -S . -B build-tsan -DSANITIZE=thread
#   cmake -S . -B build-asan -DSANITIZE=address,undefined
# thread non si può combinare con address; undefined si combina con address.
# ----------------------------------------------------------------------------
set(SANITIZE "" CACHE STRING "Sanitizer da attivare: thread | address | undefined | address,undefined (vuoto = nessuno)")
# Elenco dei valori proposti dagli strumenti grafici (cmake-gui, ccmake).
set_property(CACHE SANITIZE PROPERTY STRINGS "" thread address undefined "address,undefined")
# Se è stato scelto un sanitizer...
if(SANITIZE)
  # ...il valore deve essere uno di quelli ammessi, altrimenti la configurazione si ferma.
  if(NOT SANITIZE MATCHES "^(thread|address|undefined|address,undefined)$")
    message(FATAL_ERROR "SANITIZE=${SANITIZE} non valido: usa thread, address, undefined oppure address,undefined")
  endif()
  # Opzioni di compilazione: -g (file e riga nei report), -O1 (velocità tollerabile; sostituisce
  # il -O3 della Release), -fno-omit-frame-pointer (permette di ricostruire le chiamate).
  add_compile_options(-fsanitize=${SANITIZE} -g -O1 -fno-omit-frame-pointer)
  # Il flag va dato anche al linker: se manca, il programma si costruisce, gira e non segnala nulla.
  add_link_options(-fsanitize=${SANITIZE})
  # Avviso: queste build servono a verificare la correttezza, non a misurare i tempi.
  message(STATUS "Sanitizer attivo: ${SANITIZE} (build per la verifica: NON usarla per le misure)")
  # TSan con OpenMP: serve clang con libomp e Archer, altrimenti ci sono falsi positivi.
  if(SANITIZE STREQUAL "thread")
    if(APPLE)
      message(WARNING "TSan + OpenMP su macOS: il libomp di Homebrew non ha Archer, quindi ci saranno falsi positivi. Controlla il codice OpenMP su Linux (VM, container, macchina del laboratorio).")
    elseif(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
      message(WARNING "TSan + OpenMP con ${CMAKE_CXX_COMPILER_ID}: libgomp non ha Archer, quindi ci saranno falsi positivi. Usa clang++ (preset tsan-clang).")
    endif()
  endif()
endif()

# Su Mac con chip Apple, Homebrew installa le librerie in /opt/homebrew: lo aggiungiamo ai
# percorsi di ricerca, così CMake trova SDL2 senza altre opzioni.
if(APPLE AND EXISTS /opt/homebrew)
  list(APPEND CMAKE_PREFIX_PATH /opt/homebrew)
endif()
# Sempre su Mac: se libomp (keg-only di Homebrew) è installata e l'utente non ha già indicato
# OpenMP_ROOT, lo impostiamo noi. Così i preset funzionano senza opzioni extra.
if(APPLE AND NOT DEFINED OpenMP_ROOT AND EXISTS /opt/homebrew/opt/libomp)
  set(OpenMP_ROOT /opt/homebrew/opt/libomp)
endif()

# Cerca OpenMP nel sistema; REQUIRED = errore se non lo trova.
find_package(OpenMP REQUIRED)
# Cerca SDL2 (libreria per la finestra). QUIET = niente errore se manca: è opzionale.
find_package(SDL2 QUIET)

# Crea l'eseguibile "slic" a partire dai file sorgente .cpp (gli header non vanno elencati).
add_executable(slic src/main.cpp src/slic.cpp src/slic_omp.cpp src/viewer.cpp)
# Cartella in cui il compilatore cerca gli header del progetto (PRIVATE = vale solo per questo eseguibile).
target_include_directories(slic PRIVATE src)
# Cartella delle librerie esterne; SYSTEM fa sì che i warning di stb vengano ignorati.
target_include_directories(slic SYSTEM PRIVATE third_party)
# Collega OpenMP all'eseguibile (aggiunge flag di compilazione e librerie).
target_link_libraries(slic PRIVATE OpenMP::OpenMP_CXX)

# Percorso assoluto della cartella images/ del progetto, passato al programma come costante:
# così si può scrivere solo il nome del file invece del percorso completo.
target_compile_definitions(slic PRIVATE SLIC_IMAGE_DIR="${CMAKE_SOURCE_DIR}/images")

# Visualizzazione a finestra: si abilita solo se SDL2 è stata trovata.
if(SDL2_FOUND)
  # Con le versioni recenti di SDL2 esiste il target SDL2::SDL2, che porta con sé include e librerie.
  if(TARGET SDL2::SDL2)
    target_link_libraries(slic PRIVATE SDL2::SDL2)
  else()
    # Versioni più vecchie: si usano le variabili classiche.
    target_include_directories(slic PRIVATE ${SDL2_INCLUDE_DIRS})
    target_link_libraries(slic PRIVATE ${SDL2_LIBRARIES})
  endif()
  # Questa definizione fa compilare in viewer.cpp la versione con la finestra.
  target_compile_definitions(slic PRIVATE SLIC_HAS_VIEWER)
  message(STATUS "SDL2 trovata: l'opzione --show e' disponibile")
else()
  message(STATUS "SDL2 non trovata: --show non sara' disponibile (brew install sdl2)")
endif()

# Opzioni di compilazione comuni a tutte le build:
#   -g                     informazioni di debug, utili a profiler e sanitizer
#   -Wall -Wextra          più avvisi del compilatore
#   -fno-omit-frame-pointer mantiene il frame pointer, così i profiler ricostruiscono le chiamate
#   -fno-math-errno        sqrt non imposta errno: permette di vettorizzarla
target_compile_options(slic PRIVATE -g -Wall -Wextra -fno-omit-frame-pointer -fno-math-errno)
# -O3 (ottimizzazione massima, con vettorizzazione automatica) solo senza sanitizer:
# con un sanitizer si usa il -O1 impostato sopra.
if(NOT SANITIZE)
  target_compile_options(slic PRIVATE -O3)
endif()

# Modalità di vettorizzazione
set(SLIC_VECTORIZATION "EXPLICIT" CACHE STRING
        "Vectorization mode: OFF, AUTO, EXPLICIT")

set_property(CACHE SLIC_VECTORIZATION PROPERTY STRINGS
        OFF AUTO EXPLICIT)

if(SLIC_VECTORIZATION STREQUAL "EXPLICIT")
  target_compile_definitions(slic PRIVATE SLIC_EXPLICIT_SIMD)

elseif(SLIC_VECTORIZATION STREQUAL "OFF")
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(slic PRIVATE
            -fno-vectorize -fno-slp-vectorize)

  elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(slic PRIVATE
            -fno-tree-loop-vectorize -fno-tree-slp-vectorize)

  else()
    message(FATAL_ERROR "Unsupported compiler")
  endif()

elseif(NOT SLIC_VECTORIZATION STREQUAL "AUTO")
  message(FATAL_ERROR "Invalid vectorization mode")
endif()

message(STATUS "SLIC vectorization: ${SLIC_VECTORIZATION}")

# Layout dei soli pixel Lab; i centri rimangono SoA in entrambe le versioni.
set(SLIC_LAYOUT "SOA" CACHE STRING "Pixel layout: SOA, AOS")
set_property(CACHE SLIC_LAYOUT PROPERTY STRINGS SOA AOS)
if(SLIC_LAYOUT STREQUAL "AOS")
  target_compile_definitions(slic PRIVATE SLIC_LAYOUT_AOS)
elseif(NOT SLIC_LAYOUT STREQUAL "SOA")
  message(FATAL_ERROR "SLIC_LAYOUT=${SLIC_LAYOUT} non valido: usa SOA oppure AOS")
endif()
message(STATUS "SLIC pixel layout: ${SLIC_LAYOUT}")

# ----------------------------------------------------------------------------
# TEST (ctest). Ogni test lancia il programma: se termina con un codice diverso da 0 il test
# fallisce. Quindi fallisce anche se un sanitizer segnala un problema (exit code 66 per TSan,
# 1 per ASan) o se --verify trova differenze rispetto alla versione sequenziale (exit code 2).
#
# I test NON misurano i tempi: verificano che OGNI configurazione che useremo negli esperimenti
# del report (thread, scheduling, chunk, tile, parametri) dia lo stesso risultato della sequenziale.
# Si generano da soli, e il numero di thread dipende dai core della macchina.
# ----------------------------------------------------------------------------
# Attiva il supporto a ctest.
enable_testing()

# ---------------- immagini dei test: dataset BSDS500 ----------------
# Tutte le immagini del dataset (images/bsds500/*.jpg), in ordine alfabetico. CONFIGURE_DEPENDS fa riconfigurare
# CMake da solo se si aggiungono o tolgono file.
file(GLOB SLIC_DATASET_FILES RELATIVE "${CMAKE_SOURCE_DIR}/images" CONFIGURE_DEPENDS
     "${CMAKE_SOURCE_DIR}/images/bsds500/*.jpg")
list(SORT SLIC_DATASET_FILES)
list(LENGTH SLIC_DATASET_FILES SLIC_DATASET_COUNT)

# Immagine usata dai test, assoluta o relativa a images/. Vuoto = prima del dataset,
# oppure immagine sintetica generata nella build se il dataset non è disponibile.
# Si può cambiare senza modificare questo file:
#   cmake --preset asan-ubsan -DSLIC_TEST_IMAGE=bsds500/100007.jpg
set(SLIC_TEST_IMAGE "" CACHE STRING "Immagine dei test (assoluta o relativa a images/); vuoto = selezione automatica")
if(SLIC_TEST_IMAGE)
  # Scelta esplicita dell'utente.
  set(SLIC_TEST_IMAGE_USED "${SLIC_TEST_IMAGE}")
elseif(SLIC_DATASET_COUNT GREATER 0)
  # Scelta automatica: la prima immagine del dataset.
  list(GET SLIC_DATASET_FILES 0 SLIC_TEST_IMAGE_USED)
else()
  # Dopo un clone il dataset può non esserci. Genera un PPM deterministico nella build:
  # 96x96 pixel, abbastanza anche per il test K=5000, con due regioni di colore diverse.
  set(SLIC_TEST_IMAGE_USED "${CMAKE_CURRENT_BINARY_DIR}/test_image.ppm")
  string(REPEAT "xYz" 48 SLIC_TEST_ROW_LEFT)
  string(REPEAT "Zyx" 48 SLIC_TEST_ROW_RIGHT)
  string(REPEAT "${SLIC_TEST_ROW_LEFT}${SLIC_TEST_ROW_RIGHT}" 96 SLIC_TEST_PIXELS)
  file(WRITE "${SLIC_TEST_IMAGE_USED}" "P6\n96 96\n255\n${SLIC_TEST_PIXELS}")
  message(STATUS "Dataset BSDS500 non trovato: generata un'immagine sintetica per i test.")
endif()
# Un percorso esplicito può essere assoluto o relativo a images/.
if(NOT IS_ABSOLUTE "${SLIC_TEST_IMAGE_USED}")
  set(SLIC_TEST_IMAGE_USED "${CMAKE_SOURCE_DIR}/images/${SLIC_TEST_IMAGE_USED}")
endif()
message(STATUS "Test: immagine ${SLIC_TEST_IMAGE_USED} (immagini del dataset trovate: ${SLIC_DATASET_COUNT})")
if(NOT EXISTS "${SLIC_TEST_IMAGE_USED}")
  message(FATAL_ERROR "L'immagine dei test ${SLIC_TEST_IMAGE_USED} non esiste.")
endif()

# ---------------- numero di core della macchina ----------------
# Core fisici: 0 = rilevati automaticamente. Si può forzare (-DSLIC_CORES=15) per simulare un'altra macchina.
set(SLIC_CORES 0 CACHE STRING "Core fisici della macchina (0 = rilevati automaticamente)")
# Numero di core di ciascun tipo (solo Apple Silicon, ad esempio 5 e 10): servono per scegliere i thread.
set(SLIC_CORE_CLASSES "")
# Se il numero di core non è stato imposto a mano, lo si rileva.
if(SLIC_CORES LESS 1)
  set(SLIC_DETECTED 0)
  if(APPLE)
    # Su macOS si chiede direttamente al sistema: core fisici totali...
    execute_process(COMMAND sysctl -n hw.physicalcpu OUTPUT_VARIABLE SLIC_DETECTED RESULT_VARIABLE SLIC_RC
                    ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT SLIC_RC EQUAL 0)
      set(SLIC_DETECTED 0)
    endif()
    # ...e quanti ce ne sono per ogni livello di prestazioni (livello 0 = i più potenti).
    foreach(LEVEL 0 1 2)
      execute_process(COMMAND sysctl -n hw.perflevel${LEVEL}.physicalcpu OUTPUT_VARIABLE SLIC_LEVEL_CORES
                      RESULT_VARIABLE SLIC_RC ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
      if(SLIC_RC EQUAL 0 AND SLIC_LEVEL_CORES GREATER 0)
        list(APPEND SLIC_CORE_CLASSES ${SLIC_LEVEL_CORES})
      endif()
    endforeach()
  endif()
  # Altrimenti (o se sysctl non ha risposto) si usa la richiesta generica di CMake: core fisici...
  if(NOT SLIC_DETECTED OR SLIC_DETECTED LESS 1)
    cmake_host_system_information(RESULT SLIC_DETECTED QUERY NUMBER_OF_PHYSICAL_CORES)
  endif()
  # ...poi core logici...
  if(NOT SLIC_DETECTED OR SLIC_DETECTED LESS 1)
    cmake_host_system_information(RESULT SLIC_DETECTED QUERY NUMBER_OF_LOGICAL_CORES)
  endif()
  # ...e in ultima istanza un valore di riserva.
  if(NOT SLIC_DETECTED OR SLIC_DETECTED LESS 1)
    set(SLIC_DETECTED 4)
  endif()
  set(SLIC_CORES ${SLIC_DETECTED})
endif()

# ---------------- elenco dei numeri di thread ----------------
# Potenze di 2 (1, 2, 4, 8, ...) fino al doppio dei core fisici, come chiede la traccia.
math(EXPR SLIC_MAX_THREADS "2 * ${SLIC_CORES}")
set(SLIC_THREAD_LIST 1)
set(SLIC_T 2)
while(SLIC_T LESS_EQUAL SLIC_MAX_THREADS)
  list(APPEND SLIC_THREAD_LIST ${SLIC_T})
  math(EXPR SLIC_T "${SLIC_T} * 2")
endwhile()
# In più: tutti i core fisici, il doppio (più thread dei core) e, su Apple Silicon, il numero di core
# di ogni tipo (ad esempio 5 e 10): sono i punti in cui ci aspettiamo cambi di comportamento.
list(APPEND SLIC_THREAD_LIST ${SLIC_CORES} ${SLIC_MAX_THREADS} ${SLIC_CORE_CLASSES})
# Toglie i doppioni e ordina in modo numerico.
list(REMOVE_DUPLICATES SLIC_THREAD_LIST)
list(SORT SLIC_THREAD_LIST COMPARE NATURAL)
message(STATUS "Test: ${SLIC_CORES} core fisici, thread provati: ${SLIC_THREAD_LIST}")

# ---------------- definizione dei test ----------------
# Argomenti di base: immagine, K, m, iterazioni.
set(SLIC_BASE "${SLIC_TEST_IMAGE_USED}" 1000 10 10)
# Funzione che crea un test OpenMP: nome, etichetta (per lanciare gruppi di test con ctest -L) e
# argomenti del programma; aggiunge sempre --version omp e --verify.
function(slic_add_omp_test name label)
  # ${ARGN} = tutti gli argomenti dopo "name" e "label".
  add_test(NAME ${name} COMMAND slic ${ARGN} --version omp --verify)
  # Etichetta del gruppo e tempo massimo (secondi) prima di considerare il test bloccato.
  set_tests_properties(${name} PROPERTIES LABELS "${label}" TIMEOUT 300)
endfunction()

# Versione sequenziale da sola (riferimento).
add_test(NAME seq COMMAND slic ${SLIC_BASE})
set_tests_properties(seq PROPERTIES LABELS "baseline" TIMEOUT 300)

# Modalità --csv (usata dagli script di benchmark): deve terminare senza errori.
add_test(NAME csv_output COMMAND slic ${SLIC_BASE} --version omp --threads 2 --csv)
set_tests_properties(csv_output PROPERTIES LABELS "baseline" TIMEOUT 300)

# Esperimento "numero di thread" (strong scaling): un test per ogni numero di thread dell'elenco.
foreach(T IN LISTS SLIC_THREAD_LIST)
  slic_add_omp_test(scaling_t${T} scaling ${SLIC_BASE} --threads ${T})
endforeach()

# Esperimento "scheduling e chunk": static, dynamic e guided con vari chunk (0 = predefinito), a tutti i core.
foreach(S static dynamic guided)
  foreach(C 0 1 4 16 64)
    slic_add_omp_test(sched_${S}_c${C} schedule ${SLIC_BASE} --threads ${SLIC_CORES} --schedule ${S} --chunk ${C})
  endforeach()
endforeach()
# Scheduling lasciato scegliere al runtime.
slic_add_omp_test(sched_auto schedule ${SLIC_BASE} --threads ${SLIC_CORES} --schedule auto)

# Esperimento "dimensione dei tile" (0 = passo S della griglia); 33 non divide l'immagine: tile di bordo più piccoli.
foreach(TL 8 16 33 64 128 0 2147483647)
  slic_add_omp_test(tile_${TL} tile ${SLIC_BASE} --threads ${SLIC_CORES} --tile ${TL})
endforeach()

# Parametri dell'algoritmo: pochi e molti superpixel, compattezza bassa e alta, poche e molte iterazioni.
slic_add_omp_test(param_K100 params ${SLIC_TEST_IMAGE_USED} 100 10 10 --threads ${SLIC_CORES})
slic_add_omp_test(param_K5000 params ${SLIC_TEST_IMAGE_USED} 5000 10 10 --threads ${SLIC_CORES})
slic_add_omp_test(param_m1 params ${SLIC_TEST_IMAGE_USED} 1000 1 10 --threads ${SLIC_CORES})
slic_add_omp_test(param_m20 params ${SLIC_TEST_IMAGE_USED} 1000 20 10 --threads ${SLIC_CORES})
slic_add_omp_test(param_it1 params ${SLIC_TEST_IMAGE_USED} 1000 10 1 --threads ${SLIC_CORES})
slic_add_omp_test(param_it30 params ${SLIC_TEST_IMAGE_USED} 1000 10 30 --threads ${SLIC_CORES})

# Esperimento "immagini diverse": fino a 8 immagini del dataset equidistanti nell'elenco (scelta fissa e riproducibile),
# a tutti i core. Serve a controllare che la versione OpenMP dia lo stesso risultato su contenuti diversi.
if(SLIC_DATASET_COUNT GREATER 0)
  set(SLIC_PICK_COUNT 8)
  if(SLIC_DATASET_COUNT LESS SLIC_PICK_COUNT)
    set(SLIC_PICK_COUNT ${SLIC_DATASET_COUNT})
  endif()
  math(EXPR SLIC_PICK_STEP "${SLIC_DATASET_COUNT} / ${SLIC_PICK_COUNT}")
  math(EXPR SLIC_PICK_LAST "${SLIC_PICK_COUNT} - 1")
  foreach(N RANGE ${SLIC_PICK_LAST})
    math(EXPR SLIC_PICK_INDEX "${N} * ${SLIC_PICK_STEP}")
    list(GET SLIC_DATASET_FILES ${SLIC_PICK_INDEX} SLIC_PICK_IMAGE)
    slic_add_omp_test(dataset_${N} dataset ${SLIC_PICK_IMAGE} 1000 10 10 --threads ${SLIC_CORES})
  endforeach()
endif()

# ---------------- test sui casi limite ----------------

set(SLIC_EDGE_DIR "${CMAKE_CURRENT_BINARY_DIR}/edge_cases")
file(MAKE_DIRECTORY "${SLIC_EDGE_DIR}")

# Genera un'immagine RGB uniforme e registra il relativo test.
function(slic_add_edge_test name width height K)
  math(EXPR pixel_count "${width} * ${height}")

  # Ogni carattere 'x' corrisponde al valore RGB 120.
  string(REPEAT "xxx" ${pixel_count} pixel_data)

  set(image "${SLIC_EDGE_DIR}/${name}.ppm")

  file(WRITE "${image}"
          "P6\n${width} ${height}\n255\n${pixel_data}")

  slic_add_omp_test(
          edge_${name} edge_cases
          "${image}" ${K} 10 10 --threads 4
  )
endfunction()

slic_add_edge_test(single_pixel 1 1 1)
slic_add_edge_test(horizontal 128 1 4)
slic_add_edge_test(vertical 1 128 4)
slic_add_edge_test(uniform 64 64 16)
slic_add_edge_test(odd_size 17 19 20)

# ---------------- test sui parametri non validi ----------------

function(slic_add_invalid_test name K M IT expected)
  add_test(
          NAME invalid_${name}
          COMMAND "${CMAKE_COMMAND}"
          "-DEXE=$<TARGET_FILE:slic>"
          "-DIMAGE=${SLIC_EDGE_DIR}/uniform.ppm"
          "-DK=${K}"
          "-DM=${M}"
          "-DIT=${IT}"
          "-DEXPECTED=${expected}"
          "-DEXTRA_ARGS=${ARGN}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/expect_error.cmake"
  )

  set_tests_properties(
          invalid_${name}
          PROPERTIES LABELS "invalid_params" TIMEOUT 30
  )
endfunction()

slic_add_invalid_test(K_zero 0 10 10 "Parametri non validi")
slic_add_invalid_test(m_negative 16 -5 10 "Parametri non validi")
slic_add_invalid_test(m_nan 16 nan 10 "Parametri non validi")
slic_add_invalid_test(it_zero 16 10 0 "Parametri non validi")
slic_add_invalid_test(K_too_large 4097 10 10 "K non può superare")
# Stringhe parzialmente numeriche, overflow, valori non finiti ed opzioni OpenMP errate.
slic_add_invalid_test(K_suffix 16abc 10 10 "Parametri non validi")
slic_add_invalid_test(K_overflow 2147483648 10 10 "Parametri non validi")
slic_add_invalid_test(m_suffix 16 10abc 10 "Parametri non validi")
slic_add_invalid_test(m_inf 16 inf 10 "Parametri non validi")
slic_add_invalid_test(m_overflow 16 1e100 10 "Parametri non validi")
slic_add_invalid_test(m_distance_overflow 16 1e38 10 "m troppo grande")
slic_add_invalid_test(it_suffix 16 10 10abc "Parametri non validi")
slic_add_invalid_test(it_overflow 16 10 2147483648 "Parametri non validi")
slic_add_invalid_test(threads_text 16 10 10 "Valore non valido per --threads" --version omp --threads abc)
slic_add_invalid_test(threads_overflow 16 10 10 "Valore non valido per --threads" --version omp --threads 2147483648)
slic_add_invalid_test(chunk_negative 16 10 10 "Valore non valido per --chunk" --version omp --chunk -1)
slic_add_invalid_test(chunk_suffix 16 10 10 "Valore non valido per --chunk" --version omp --chunk 4abc)
slic_add_invalid_test(tile_negative 16 10 10 "Valore non valido per --tile" --version omp --tile -1)
slic_add_invalid_test(tile_overflow 16 10 10 "Valore non valido per --tile" --version omp --tile 2147483648)

# OMP_DYNAMIC non deve ridurre il team; OMP_THREAD_LIMIT invece è un limite effettivo.
# cmake -E env mantiene anche le variabili dei sanitizer impostate più avanti.
add_test(NAME omp_dynamic_disabled
         COMMAND "${CMAKE_COMMAND}" -E env OMP_DYNAMIC=TRUE
         $<TARGET_FILE:slic> "${SLIC_EDGE_DIR}/uniform.ppm" 16 10 2 --version omp --threads 4 --verify)
add_test(NAME omp_thread_limit
         COMMAND "${CMAKE_COMMAND}" -E env OMP_THREAD_LIMIT=2
         "${CMAKE_COMMAND}" "-DEXE=$<TARGET_FILE:slic>"
         "-DIMAGE=${SLIC_EDGE_DIR}/uniform.ppm" -DK=16 -DM=10 -DIT=2
         "-DEXTRA_ARGS=--version;omp;--threads;4;--csv"
         "-DEXPECTED=Numero di thread OpenMP non corrispondente"
         -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/expect_error.cmake")
set_tests_properties(omp_dynamic_disabled omp_thread_limit PROPERTIES LABELS "runtime" TIMEOUT 30)


# ---------------- regressione: pixel scoperti prima della connettività ----------------
# Esegue direttamente l'API SLIC con la connettività disattivata, senza immagini esterne.
# Conserva le stesse definizioni e opzioni di compilazione dell'eseguibile principale.
add_executable(slic_assignment_test tests/assignment_test.cpp src/slic.cpp src/slic_omp.cpp)
target_include_directories(slic_assignment_test PRIVATE src)
target_link_libraries(slic_assignment_test PRIVATE OpenMP::OpenMP_CXX)
target_compile_definitions(slic_assignment_test PRIVATE "$<TARGET_PROPERTY:slic,COMPILE_DEFINITIONS>")
target_compile_options(slic_assignment_test PRIVATE "$<TARGET_PROPERTY:slic,COMPILE_OPTIONS>")
add_test(NAME assignment_regression COMMAND slic_assignment_test)
set_tests_properties(assignment_regression PROPERTIES LABELS "edge_cases;assignment" TIMEOUT 300)

# ---------------- ambiente dei test con i sanitizer ----------------
if(SANITIZE)
  # UBSan di norma segnala e continua (exit code 0): con halt_on_error=1 si ferma con un errore.
  set(SLIC_TEST_ENV "UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
  # TSan: si ferma al primo problema.
  if(SANITIZE STREQUAL "thread")
    set(SLIC_TSAN_OPTIONS "halt_on_error=1")
    # Archer (parte di LLVM) dice a TSan dove OpenMP si sincronizza: serve clang con libomp, su Linux.
    set(ARCHER_LIBRARY "" CACHE FILEPATH "Percorso di libarcher.so (solo TSan con clang su Linux)")
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
      # Se il percorso non è stato dato, lo cerca nelle installazioni di LLVM (si prende la più recente).
      if(NOT ARCHER_LIBRARY)
        file(GLOB SLIC_ARCHER_FOUND /usr/lib/llvm-*/lib/libarcher.so)
        if(SLIC_ARCHER_FOUND)
          list(SORT SLIC_ARCHER_FOUND)
          list(GET SLIC_ARCHER_FOUND -1 SLIC_ARCHER_BEST)
          set(ARCHER_LIBRARY "${SLIC_ARCHER_BEST}")
        endif()
      endif()
      if(ARCHER_LIBRARY)
        # OMP_TOOL_LIBRARIES carica Archer; ignore_noninstrumented_modules=1 è richiesto da Archer.
        list(APPEND SLIC_TEST_ENV "OMP_TOOL_LIBRARIES=${ARCHER_LIBRARY}")
        set(SLIC_TSAN_OPTIONS "${SLIC_TSAN_OPTIONS}:ignore_noninstrumented_modules=1")
        message(STATUS "TSan: Archer trovata in ${ARCHER_LIBRARY}")
      else()
        message(WARNING "libarcher.so non trovata (Linux: pacchetti clang e libomp-dev): TSan darà falsi positivi con OpenMP. Si può indicare con -DARCHER_LIBRARY=<percorso>.")
      endif()
    endif()
    list(APPEND SLIC_TEST_ENV "TSAN_OPTIONS=${SLIC_TSAN_OPTIONS}")
  endif()
  # Applica l'ambiente a TUTTI i test definiti sopra: si legge l'elenco dalla cartella, quindi un test
  # nuovo lo riceve da solo (non c'è più un elenco da tenere aggiornato a mano).
  get_property(SLIC_ALL_TESTS DIRECTORY PROPERTY TESTS)
  set_tests_properties(${SLIC_ALL_TESTS} PROPERTIES ENVIRONMENT "${SLIC_TEST_ENV}")
endif()
