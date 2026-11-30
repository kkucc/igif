cmake_minimum_required(VERSION 3.26)
project(igif LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86)
endif()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/$<CONFIG>)

if(MSVC)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W4> $<$<COMPILE_LANGUAGE:CXX>:/permissive->
                      $<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()

add_library(gifenc STATIC src/encoder/gif.cpp)

add_executable(igif
  src/app/main.cpp
  src/app/loader.cpp
  src/app/palette.cpp
  src/cuda/pipeline.cu)
target_link_libraries(igif PRIVATE gifenc)

add_executable(gif_roundtrip_test src/tests/gif_roundtrip_test.cpp)
target_link_libraries(gif_roundtrip_test PRIVATE gifenc)
