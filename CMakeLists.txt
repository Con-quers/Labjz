cmake_minimum_required(VERSION 3.16)
project(Labjz VERSION 1.2 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
# Keep the baseline kernel in its own translation unit, even in Release.
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)
if(MSVC)
    add_compile_options(/W4 /fp:precise)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -ffp-contract=off)
endif()

add_library(csr STATIC src/sequential.c src/csr_input.c)
target_include_directories(csr PUBLIC include)
if(UNIX)
    target_link_libraries(csr PUBLIC m)
endif()

find_package(OpenMP REQUIRED COMPONENTS C)
add_library(csr_openmp STATIC src/spmv_omp.c src/spmv_balance.c)
target_include_directories(csr_openmp PUBLIC include)
target_link_libraries(csr_openmp PUBLIC OpenMP::OpenMP_C)

add_executable(spmv_bench src/benchmark.c)
target_link_libraries(spmv_bench PRIVATE csr csr_openmp)

include(CTest)
if(BUILD_TESTING)
    foreach(component IN ITEMS kernel input)
        add_executable(test_${component} test/test_${component}.c)
        target_link_libraries(test_${component} PRIVATE csr)
        add_test(NAME ${component} COMMAND test_${component})
    endforeach()
    foreach(matrix IN ITEMS arc130 cavity02)
        add_test(NAME ${matrix} COMMAND spmv_bench
            --matrix "${CMAKE_CURRENT_SOURCE_DIR}/data/${matrix}.mtx"
            --repeat 100 --samples 3)
    endforeach()
    add_test(NAME generated COMMAND spmv_bench --size 1024 --per-row 16 --seed 0 --csv)
    add_test(NAME empty_rows COMMAND spmv_bench --size 512 --per-row 0 --repeat 100)
    add_test(NAME invalid_width COMMAND spmv_bench --size 4 --per-row 5)
    add_test(NAME invalid_repeat COMMAND spmv_bench --repeat 0)
    add_test(NAME conflicting_input COMMAND spmv_bench
        --matrix "${CMAKE_CURRENT_SOURCE_DIR}/data/arc130.mtx" --seed 2)
    add_test(NAME overflow COMMAND spmv_bench --size 1000000 --per-row 1000000)
    set_tests_properties(invalid_width invalid_repeat conflicting_input overflow
        PROPERTIES WILL_FAIL TRUE)

    add_executable(test_openmp test/test_openmp.c)
    target_link_libraries(test_openmp PRIVATE csr csr_openmp)
    add_test(NAME openmp_rows COMMAND test_openmp)
    add_test(NAME openmp_one COMMAND spmv_bench --threads 1 --size 1024 --csv)
    set_tests_properties(openmp_one PROPERTIES PASS_REGULAR_EXPRESSION ",openmp,1")
    add_test(NAME openmp_empty COMMAND spmv_bench --size 13 --per-row 0 --threads 4)
    foreach(matrix IN ITEMS arc130 cavity02)
        add_test(NAME openmp_${matrix} COMMAND spmv_bench
            --matrix "${CMAKE_CURRENT_SOURCE_DIR}/data/${matrix}.mtx" --threads 4)
    endforeach()
    add_test(NAME invalid_threads COMMAND spmv_bench --threads 0)
    add_test(NAME excessive_threads COMMAND spmv_bench --threads 257)
    add_test(NAME limited_team COMMAND spmv_bench --threads 4 --size 256 --csv)
    set_tests_properties(limited_team PROPERTIES ENVIRONMENT "OMP_THREAD_LIMIT=2")
    set_tests_properties(invalid_threads excessive_threads limited_team PROPERTIES WILL_FAIL TRUE)

    add_executable(test_balance test/test_balance.c)
    target_link_libraries(test_balance PRIVATE csr csr_openmp)
    add_test(NAME balance_kernels COMMAND test_balance)
    add_test(NAME dynamic_clustered COMMAND spmv_bench --threads 4 --schedule dynamic
        --chunk 7 --pattern clustered --size 512 --per-row 16 --csv)
    set_tests_properties(dynamic_clustered PROPERTIES PASS_REGULAR_EXPRESSION ",clustered,dynamic,7,")
    add_test(NAME nnz_shuffled COMMAND spmv_bench --threads 4 --schedule nnz
        --pattern shuffled --size 1024 --per-row 64 --csv)
    set_tests_properties(nnz_shuffled PROPERTIES PASS_REGULAR_EXPRESSION ",shuffled,nnz,0,")
    add_test(NAME nnz_empty COMMAND spmv_bench --threads 4 --schedule nnz --size 3 --per-row 0)
    foreach(policy IN ITEMS nnz dynamic)
        add_test(NAME file_${policy} COMMAND spmv_bench --threads 4 --schedule ${policy}
            --matrix "${CMAKE_CURRENT_SOURCE_DIR}/data/cavity02.mtx")
    endforeach()
    add_test(NAME nnz_limited_team COMMAND spmv_bench --threads 4 --schedule nnz --size 128)
    set_tests_properties(nnz_limited_team PROPERTIES ENVIRONMENT "OMP_THREAD_LIMIT=2")
    add_test(NAME bad_schedule COMMAND spmv_bench --threads 4 --schedule random)
    add_test(NAME no_team COMMAND spmv_bench --schedule nnz)
    add_test(NAME bad_pattern COMMAND spmv_bench --pattern clustered --size 512 --per-row 3)
    add_test(NAME file_pattern COMMAND spmv_bench --pattern shuffled
        --matrix "${CMAKE_CURRENT_SOURCE_DIR}/data/arc130.mtx")
    add_test(NAME bad_chunk COMMAND spmv_bench --threads 4 --schedule dynamic --chunk 0)
    add_test(NAME unused_chunk COMMAND spmv_bench --threads 4 --schedule nnz --chunk 16)
    set_tests_properties(nnz_limited_team bad_schedule no_team bad_pattern file_pattern
        bad_chunk unused_chunk PROPERTIES WILL_FAIL TRUE)
endif()
