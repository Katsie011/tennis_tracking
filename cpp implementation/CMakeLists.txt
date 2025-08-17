cmake_minimum_required(VERSION 3.16)
project(BallTracking)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Force use of clang++ on macOS with explicit standard library
if(APPLE)
    set(CMAKE_CXX_COMPILER "/usr/bin/clang++")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -stdlib=libc++ -std=c++17")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -stdlib=libc++")
    
    # Explicitly set system include paths
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -I/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/include/c++/v1")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -I/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/include")
endif()

# Use conda environment's PyTorch installation
set(CONDA_PREFIX "$ENV{CONDA_PREFIX}")
set(TORCH_ROOT "${CONDA_PREFIX}/lib/python3.11/site-packages/torch")

# Find OpenCV
find_package(OpenCV REQUIRED)

# Add executable
add_executable(ball_tracking_example 
    main.cpp
    BallDetection.cpp
    BallTrackNet.cpp
    Visualization.cpp
    CourtDetection.cpp
)

# Include directories for PyTorch
target_include_directories(ball_tracking_example PRIVATE 
    "${TORCH_ROOT}/include"
    "${TORCH_ROOT}/include/torch/csrc/api/include"
)

# Link directories for PyTorch libraries
target_link_directories(ball_tracking_example PRIVATE 
    "${TORCH_ROOT}/lib"
)

# Link libraries
target_link_libraries(ball_tracking_example 
    ${OpenCV_LIBS}
    torch
    torch_cpu
    c10
)

# Copy the weights file to build directory
file(COPY ${CMAKE_SOURCE_DIR}/../TrackNet/Weights_traced_model.pt DESTINATION ${CMAKE_BINARY_DIR})