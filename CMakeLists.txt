
cmake_minimum_required(VERSION 3.25)

project(cdl
    VERSION 0.1.0
    LANGUAGES C
)

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Werror -fsanitize=address")
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(cdl
    src/cdl.c
)

target_include_directories(cdl PUBLIC include)

add_executable(play
    playground/main.c
)

target_link_libraries(play PUBLIC cdl)
