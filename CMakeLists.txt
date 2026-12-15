cmake_minimum_required(VERSION 4.2.0)

project(cdl
    VERSION 0.1.0
    LANGUAGES C CXX
)

set(CMAKE_C_STANDARD 23)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_BUILD_TYPE Debug)

include(CTest)

if (BUILD_TESTING)
    add_subdirectory(tests)
endif()

add_library(cdl
    src/dataset.c
    src/tensor.c
    src/tensor_math.c
    src/aux_tensor.c
    src/aux_tensor_ops.c
    src/aux_tensor_helpers.c
    src/backward_pass.c
    src/modules.c
    src/rand.cpp
    src/rand.c
    src/helpers.c
)

add_compile_options(-fsanitize=address -fno-omit-frame-pointer -O0)
add_link_options(-fsanitize=address)

target_link_libraries(cdl PUBLIC m)
target_include_directories(cdl PUBLIC include)

add_executable(mnist_model
    playground/mnist_model.c
)

add_executable(linear_model
    playground/linear_model.c
)

add_executable(basic_module_api
    playground/basic_module_api.c
)

add_executable(random_test
    playground/random_test.c
)

add_executable(sanitize_check
    playground/sanitize_check.c
)


include(CheckLanguage)
check_language(CUDA)

if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    message(STATUS "Found CUDA compiler: ${CMAKE_CUDA_COMPILER}")

    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(cdl PRIVATE CUDA::cudart)

    set_target_properties(cdl PROPERTIES
        CUDA_ARCHITECTURES all
    )
else()
    message(STATUS "CUDA compiler not found. The project will build without CUDA support.")
endif()

target_link_libraries(mnist_model PUBLIC cdl)
target_link_libraries(basic_module_api PUBLIC cdl)
target_link_libraries(random_test PUBLIC cdl)
target_link_libraries(linear_model PUBLIC cdl)
