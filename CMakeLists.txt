cmake_minimum_required(VERSION 3.18)
project(LLM LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Torch REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(PCRE2 REQUIRED IMPORTED_TARGET libpcre2-8)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

add_executable(app
  main.cpp src/dataset.cpp src/tokenizer.cpp src/pretokenizer.cpp)
target_include_directories(app PRIVATE include)
target_link_libraries(app PRIVATE "${TORCH_LIBRARIES}" PkgConfig::PCRE2)
