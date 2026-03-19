cmake_minimum_required(VERSION 3.16)
project(vf_hnsw CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")

add_library(vfhnsw src/builder.cpp src/standard.cpp src/vf_search.cpp)
target_include_directories(vfhnsw PUBLIC src/)

add_executable(demo demo/demo.cpp)
target_link_libraries(demo vfhnsw)
