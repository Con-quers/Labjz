cmake_minimum_required(VERSION 3.16)
project(Labjz VERSION 1.0 LANGUAGES C)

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

add_executable(spmv_bench src/benchmark.c)
target_link_libraries(spmv_bench PRIVATE csr)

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
endif()
