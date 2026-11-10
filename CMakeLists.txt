
cmake_minimum_required(VERSION 3.25)

project(cdl
    VERSION 0.1.0
    LANGUAGES C
)

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Werror -fsanitize=address")
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(cdl
    src/dataset.c
    src/tensor.c
    src/tensor_math.c
    src/aux_tensor.c
)

target_include_directories(cdl PUBLIC include)

add_executable(mnist_test
    playground/mnist_test.c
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

target_link_libraries(mnist_test PUBLIC cdl m)
