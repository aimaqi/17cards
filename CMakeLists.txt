cmake_minimum_required(VERSION 3.18)
project(ddz_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
  OUTPUT_VARIABLE pybind11_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE pybind11_rc
)
if(NOT pybind11_rc EQUAL 0)
  message(FATAL_ERROR "Failed to locate pybind11 CMake directory via ${Python3_EXECUTABLE}")
endif()
find_package(pybind11 CONFIG REQUIRED)

find_package(Threads REQUIRED)

pybind11_add_module(_ddz_cpp MODULE
  cpp/cards.cc
  cpp/moves.cc
  cpp/auction.cc
  cpp/score.cc
  cpp/table.cc
  cpp/env_pool.cc
  cpp/bindings.cc
)
target_link_libraries(_ddz_cpp PRIVATE Threads::Threads)

target_include_directories(_ddz_cpp PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/cpp")
target_compile_options(_ddz_cpp PRIVATE
  -O3
  -Wall
  -Wextra
  -Wno-unused-parameter
  -march=native
)
set_target_properties(_ddz_cpp PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/ddz"
)

pybind11_add_module(_ddz_search_cpp MODULE
  cpp/cards.cc
  cpp/moves.cc
  cpp/auction.cc
  cpp/score.cc
  cpp/table.cc
  cpp/belief_dp.cc
  cpp/alphabeta.cc
  cpp/hand_plan.cc
  cpp/closing.cc
  cpp/batched_rollout.cc
  cpp/search_bindings.cc
)
target_link_libraries(_ddz_search_cpp PRIVATE Threads::Threads)
target_include_directories(_ddz_search_cpp PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/cpp")
target_compile_options(_ddz_search_cpp PRIVATE
  -O3
  -Wall
  -Wextra
  -Wno-unused-parameter
  -march=native
)
set_target_properties(_ddz_search_cpp PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/ddz"
)
