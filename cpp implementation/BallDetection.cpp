// module;

// export BallDetection;

#include <torch/torch.h>
#include <opencv2/opencv.hpp>
#include <stdio.h>
#include <iostream>
#include <vector>
#include <cmath>
// #include "BallTrackNet.cpp"
#include "BallDetection.h"

// IMPLEMENTATION of Position methods
Position::Position() : x(-1), y(-1) {}

Position::Position(int x, int y) : x(x), y(y) {}

bool Position::isValid() const
{
    return x != -1 && y != -1;
}

double Position::distanceTo(const Position &other) const
{
    if (!isValid() || !other.isValid())
        return std::numeric_limits<double>::max();
    return std::sqrt(std::pow(x - other.x, 2) + std::pow(y - other.y, 2));
}

// IMPLEMENTATION of BallDetector methods
BallDetector::BallDetector(const std::string &weights_path, int out_channels)
    : detector(out_channels), device(torch::kCPU), threshold_dist(100)
{

    // Load model weights
    loadModel(weights_path);

    // Initialize frame storage
    current_frame = cv::Mat();
    last_frame = cv::Mat();
    before_last_frame = cv::Mat();

    // Initialize model dimensions
    model_input_width = 640;
    model_input_height = 360;
}

BallDetector::~BallDetector() = default;

// Load the trained model weights
void BallDetector::loadModel(const std::string &weights_path)
{
    try
    {
        std::cout << "Loading model weights from: " << weights_path << std::endl;

        torch::serialize::InputArchive archive;
        archive.load_from(weights_path);

        detector->load(archive);
        detector->eval();

        std::cout << "Model loaded successfully!" << std::endl;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error loading model: " << e.what() << std::endl;
        throw;
    }
}

// Combine three frames into input tensor (similar to Python combine_three_frames)
torch::Tensor BallDetector::combine_three_frames(const cv::Mat &frame1, const cv::Mat &frame2, const cv::Mat &frame3)
{
    // Check frame dimensions
    if (frame1.empty() || frame2.empty() || frame3.empty())
    {
        std::cerr << "Error: One or more frames are empty" << std::endl;
        return torch::Tensor();
    }

    std::cout << "Combining frames: " << frame1.cols << "x" << frame1.rows << std::endl;

    // Resize frames to model input dimensions
    cv::Mat resized1, resized2, resized3;
    cv::resize(frame1, resized1, cv::Size(model_input_width, model_input_height));
    cv::resize(frame2, resized2, cv::Size(model_input_width, model_input_height));
    cv::resize(frame3, resized3, cv::Size(model_input_width, model_input_height));

    // Convert to float and normalize to [0, 1]
    cv::Mat float1, float2, float3;
    resized1.convertTo(float1, CV_32F, 1.0 / 255.0);
    resized2.convertTo(float2, CV_32F, 1.0 / 255.0);
    resized3.convertTo(float3, CV_32F, 1.0 / 255.0);

    // Create tensors from OpenCV matrices
    auto tensor1 = torch::from_blob(float1.data, {model_input_height, model_input_width, 3}, torch::kFloat32);
    auto tensor2 = torch::from_blob(float2.data, {model_input_height, model_input_width, 3}, torch::kFloat32);
    auto tensor3 = torch::from_blob(float3.data, {model_input_height, model_input_width, 3}, torch::kFloat32);

    // Concatenate along channel dimension: (H, W, 9) where 9 = 3*3 RGB channels
    auto combined = torch::cat({tensor1, tensor2, tensor3}, 2);

    // Permute to channels-first format: (9, H, W)
    combined = combined.permute({2, 0, 1});

    // Add batch dimension: (1, 9, H, W)
    combined = combined.unsqueeze(0);

    return combined;
}

// Main ball detection method (equivalent to Python detect_ball)
Position BallDetector::detectBall(const cv::Mat &frame)
{
    // Save frame dimensions on first call
    if (video_width == 0)
    {
        video_width = frame.cols;
        video_height = frame.rows;
        std::cout << "Video dimensions: " << video_width << "x" << video_height << std::endl;
    }

    // Update frame storage
    last_frame = before_last_frame;
    before_last_frame = current_frame;
    frame.copyTo(current_frame);

    // Debug: Check frame storage status
    std::cout << "Frame storage - current: " << !current_frame.empty()
              << ", before_last: " << !before_last_frame.empty()
              << ", last: " << !last_frame.empty() << std::endl;

    // Only detect if we have 3 frames
    if (last_frame.empty() || before_last_frame.empty())
    {
        std::cout << "Not enough frames yet, waiting for 3 frames..." << std::endl;
        return Position(); // Return invalid position
    }

    std::cout << "Running ball detection with 3 frames..." << std::endl;

    try
    {
        // Combine the three frames
        auto frames_tensor = combine_three_frames(current_frame, before_last_frame, last_frame);

        // Run inference
        auto prediction = detector->inference(frames_tensor);

        Position detected_pos(prediction.first, prediction.second);

        if (detected_pos.isValid())
        {
            // Rescale coordinates to original video dimensions
            int scaled_x = static_cast<int>(detected_pos.x * (video_width / model_input_width));
            int scaled_y = static_cast<int>(detected_pos.y * (video_height / model_input_height));

            Position scaled_pos(scaled_x, scaled_y);

            // Check distance from previous location to remove outliers
            if (!xy_coordinates.empty() && xy_coordinates.back().isValid())
            {
                double distance = scaled_pos.distanceTo(xy_coordinates.back());
                if (distance > threshold_dist)
                {
                    std::cout << "Outlier detected (distance: " << distance << "), ignoring" << std::endl;
                    scaled_pos = Position(); // Mark as invalid
                }
            }

            // Store the position
            xy_coordinates.push_back(scaled_pos);

            return scaled_pos;
        }
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error during ball detection: " << e.what() << std::endl;
    }

    // If no ball detected or error occurred
    xy_coordinates.push_back(Position());
    return Position();
}

// Getter methods
std::vector<Position> BallDetector::getCoordinates() const
{
    return xy_coordinates;
}

std::vector<int> BallDetector::getBouncesIndices() const
{
    return bounces_indices;
}

int BallDetector::getVideoWidth() const
{
    return video_width;
}

int BallDetector::getVideoHeight() const
{
    return video_height;
}

cv::Mat BallDetector::getLastFrame()
{
    return last_frame;
}
cv::Mat BallDetector::getBeforeLastFrame()
{
    return before_last_frame;
}

// Clear stored data
void BallDetector::clearData()
{
    xy_coordinates.clear();
    bounces_indices.clear();

    this->before_last_frame.release();
    this->last_frame.release();
    this->current_frame.release();
}

// Set threshold distance for outlier detection
void BallDetector::setThresholdDistance(int threshold)
{
    threshold_dist = threshold;
}
