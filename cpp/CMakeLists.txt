# C++ MPPI core (L-10fa, L-10fb). CPU only; no CUDA needed.
#   cmake -S experiments/latent-mpc/cpp -B experiments/latent-mpc/cpp/build \
#         -Dpybind11_DIR="$(python3 -m pybind11 --cmakedir)" -DCMAKE_BUILD_TYPE=Release
#   cmake --build experiments/latent-mpc/cpp/build -j
# The module lands in cpp/build/, where latmpc/plan/cpp.py also looks.
cmake_minimum_required(VERSION 3.18)
project(latmpc_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(latmpc_core STATIC src/mppi.cpp src/nominal.cpp)
target_include_directories(latmpc_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(latmpc_core PRIVATE -fno-fast-math)

# source hash (scheme of source_hash.py): sha256 over "relpath\n" + contents + "\n", files sorted by relpath
file(GLOB LATMPC_HASH_SRC RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp)
file(GLOB_RECURSE LATMPC_HASH_HDR RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/include/*.hpp)
set(LATMPC_HASH_FILES ${LATMPC_HASH_SRC} ${LATMPC_HASH_HDR})
list(SORT LATMPC_HASH_FILES)
set(LATMPC_HASH_BUF "")
foreach(f IN LISTS LATMPC_HASH_FILES)
  file(READ ${CMAKE_CURRENT_SOURCE_DIR}/${f} LATMPC_HASH_TXT)
  string(APPEND LATMPC_HASH_BUF "${f}\n${LATMPC_HASH_TXT}\n")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${f})
endforeach()
string(SHA256 LATMPC_SOURCE_HASH "${LATMPC_HASH_BUF}")

find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(latmpc_cpp src/bindings.cpp)
target_link_libraries(latmpc_cpp PRIVATE latmpc_core)
target_compile_definitions(latmpc_cpp PRIVATE LATMPC_SOURCE_HASH="${LATMPC_SOURCE_HASH}")
