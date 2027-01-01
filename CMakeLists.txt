cmake_minimum_required(VERSION 3.16)
project(Labjz VERSION 2.0 LANGUAGES C)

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
add_library(csr_openmp STATIC src/spmv_omp.c src/spmv_balance.c src/spmv_simd.c)
target_include_directories(csr_openmp PUBLIC include)
target_link_libraries(csr_openmp PUBLIC OpenMP::OpenMP_C)

add_executable(spmv_bench src/benchmark.c)
target_link_libraries(spmv_bench PRIVATE csr csr_openmp)

add_executable(roof_bench src/roof_bench.c)
target_link_libraries(roof_bench PRIVATE OpenMP::OpenMP_C)
if(UNIX)
    target_link_libraries(roof_bench PRIVATE m)
endif()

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

    add_executable(test_simd test/test_simd.c)
    target_link_libraries(test_simd PRIVATE csr csr_openmp)
    add_test(NAME simd_kernels COMMAND test_simd)
    foreach(variant IN ITEMS scalar32 scalar16 avx2_32 avx2_16)
        add_test(NAME variant_${variant} COMMAND spmv_bench --size 1024 --per-row 23
            --variant ${variant} --threads 4 --csv)
        set_tests_properties(variant_${variant} PROPERTIES PASS_REGULAR_EXPRESSION ",${variant},")
    endforeach()
    add_test(NAME packed_file COMMAND spmv_bench --variant avx2_16 --threads 4
        --matrix "${CMAKE_CURRENT_SOURCE_DIR}/data/arc130.mtx")
    add_test(NAME vector_shuffled COMMAND spmv_bench --variant avx2_32 --threads 4
        --pattern shuffled --size 1024 --per-row 16)
    set_tests_properties(variant_avx2_32 variant_avx2_16 packed_file vector_shuffled
        PROPERTIES SKIP_REGULAR_EXPRESSION "AVX2 is not supported")
    add_test(NAME packed_empty COMMAND spmv_bench --threads 4 --size 3 --per-row 0 --variant scalar16)
    add_test(NAME packed_limit COMMAND spmv_bench --threads 4 --variant scalar16 --size 65536 --per-row 4)
    add_test(NAME packed_too_wide COMMAND spmv_bench --threads 4 --variant scalar16 --size 65537)
    add_test(NAME invalid_variant COMMAND spmv_bench --threads 2 --variant bad)
    add_test(NAME variant_no_team COMMAND spmv_bench --variant scalar32)
    add_test(NAME variant_dynamic COMMAND spmv_bench --threads 4 --variant scalar16 --schedule dynamic)
    add_test(NAME variant_limited COMMAND spmv_bench --threads 4 --variant scalar16 --size 256)
    set_tests_properties(variant_limited PROPERTIES ENVIRONMENT "OMP_THREAD_LIMIT=2")
    set_tests_properties(packed_too_wide invalid_variant variant_no_team variant_dynamic
        variant_limited PROPERTIES WILL_FAIL TRUE)
    foreach(variant IN ITEMS avx2_32 avx2_16)
        add_test(NAME nnz_${variant} COMMAND spmv_bench --threads 4 --schedule nnz
            --variant ${variant} --pattern clustered --size 1024 --per-row 16 --csv)
        set_tests_properties(nnz_${variant} PROPERTIES SKIP_REGULAR_EXPRESSION "AVX2 is not supported"
            PASS_REGULAR_EXPRESSION ",clustered,nnz,0,")
    endforeach()
    add_test(NAME nnz_vector_empty COMMAND spmv_bench --threads 4 --schedule nnz
        --variant avx2_16 --size 3 --per-row 0)
    add_test(NAME nnz_vector_file COMMAND spmv_bench --threads 4 --schedule nnz
        --variant avx2_32 --matrix "${CMAKE_CURRENT_SOURCE_DIR}/data/cavity02.mtx")
    add_test(NAME nnz_vector_limited COMMAND spmv_bench --threads 4 --schedule nnz
        --variant avx2_32 --size 512)
    set_tests_properties(nnz_vector_empty nnz_vector_file nnz_vector_limited
        PROPERTIES SKIP_REGULAR_EXPRESSION "AVX2 is not supported")
    set_tests_properties(nnz_vector_limited PROPERTIES ENVIRONMENT "OMP_THREAD_LIMIT=2" WILL_FAIL TRUE)
    add_test(NAME roof_triad COMMAND roof_bench --mode triad --elements 65537
        --threads 2 --warmup 1 --samples 2 --csv)
    set_tests_properties(roof_triad PROPERTIES PASS_REGULAR_EXPRESSION ",786444,131074,")
    foreach(iter IN ITEMS 20001 20000)
        add_test(NAME compute_${iter} COMMAND roof_bench --mode compute --iterations ${iter}
            --threads 2 --warmup 1 --samples 2 --csv)
        set_tests_properties(compute_${iter} PROPERTIES SKIP_REGULAR_EXPRESSION "AVX2 is not supported")
    endforeach()
    add_test(NAME roof_bad_mode COMMAND roof_bench --mode none)
    add_test(NAME roof_crossed COMMAND roof_bench --mode compute --elements 32)
    add_test(NAME roof_zero COMMAND roof_bench --mode triad --samples 0)
    add_test(NAME roof_limited COMMAND roof_bench --mode triad --threads 4 --elements 65537)
    set_tests_properties(roof_limited PROPERTIES ENVIRONMENT "OMP_THREAD_LIMIT=2")
    set_tests_properties(roof_bad_mode roof_crossed roof_zero roof_limited PROPERTIES WILL_FAIL TRUE)
endif()
