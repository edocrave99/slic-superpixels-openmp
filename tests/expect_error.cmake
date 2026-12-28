execute_process(
        COMMAND "${EXE}" "${IMAGE}" "${K}" "${M}" "${IT}" ${EXTRA_ARGS}
        RESULT_VARIABLE status
        ERROR_VARIABLE error
)

if(NOT "${status}" STREQUAL "1")
    message(FATAL_ERROR
            "Codice di uscita inatteso: ${status}")
endif()

string(FIND "${error}" "${EXPECTED}" found)

if(found EQUAL -1 OR error MATCHES "Sanitizer|runtime error:")
    message(FATAL_ERROR
            "Messaggio di errore inatteso: ${error}")
endif()