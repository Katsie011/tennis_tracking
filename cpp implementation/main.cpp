#include <torch/torch.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include "BallTrackNet.cpp"

// Function to combine three frames into a single tensor
torch::Tensor combine_three_frames(const cv::Mat &frame1, const cv::Mat &frame2, const cv::Mat &frame3,
                                   int width, int height)
{
    // Resize frames to model input dimensions
    cv::Mat resized1, resized2, resized3;
    cv::resize(frame1, resized1, cv::Size(width, height));
    cv::resize(frame2, resized2, cv::Size(width, height));
    cv::resize(frame3, resized3, cv::Size(width, height));

    // Convert to float and normalize to [0, 1]
    cv::Mat float1, float2, float3;
    resized1.convertTo(float1, CV_32F, 1.0 / 255.0);
    resized2.convertTo(float2, CV_32F, 1.0 / 255.0);
    resized3.convertTo(float3, CV_32F, 1.0 / 255.0);

    // Create tensors from OpenCV matrices
    auto tensor1 = torch::from_blob(float1.data, {height, width, 3}, torch::kFloat32);
    auto tensor2 = torch::from_blob(float2.data, {height, width, 3}, torch::kFloat32);
    auto tensor3 = torch::from_blob(float3.data, {height, width, 3}, torch::kFloat32);

    // Concatenate along channel dimension: (H, W, 9) where 9 = 3*3 RGB channels
    auto combined = torch::cat({tensor1, tensor2, tensor3}, 2);

    // Permute to channels-first format: (9, H, W)
    combined = combined.permute({2, 0, 1});

    // Add batch dimension: (1, 9, H, W)
    combined = combined.unsqueeze(0);

    return combined;
}

int main()
{
    try
    {
        // 1. Initialize the model
        std::cout << "Initializing BallTrackerNet..." << std::endl;
        BallTrackerNet model(2); // 2 output channels for binary classification

        // 2. Load the trained weights
        std::cout << "Loading model weights..." << std::endl;
        std::string weights_path = "TrackNet/Weights_traced_model.pt";

        // Load the state dict using the correct API for newer PyTorch versions
        torch::serialize::InputArchive archive;
        archive.load_from(weights_path);

        // Load the model state into the model using InputArchive
        model->load(archive);
        model->eval();

        std::cout << "Model loaded successfully!" << std::endl;

        // 3. Prepare input frames (example with dummy frames)
        // In practice, you would read these from a video file
        int model_width = 640;
        int model_height = 360;

        // Create dummy frames for demonstration
        // In real usage, replace these with actual video frames
        cv::Mat frame1 = cv::Mat::zeros(model_height, model_width, CV_8UC3);
        cv::Mat frame2 = cv::Mat::zeros(model_height, model_width, CV_8UC3);
        cv::Mat frame3 = cv::Mat::zeros(model_height, model_width, CV_8UC3);

        // Add some dummy content (e.g., a circle to simulate a ball)
        cv::circle(frame1, cv::Point(320, 180), 30, cv::Scalar(255, 255, 255), -1);
        cv::circle(frame2, cv::Point(325, 185), 30, cv::Scalar(255, 255, 255), -1);
        cv::circle(frame3, cv::Point(330, 190), 30, cv::Scalar(255, 255, 255), -1);

        // 4. Combine frames into input tensor
        std::cout << "Preparing input tensor..." << std::endl;
        auto input_tensor = combine_three_frames(frame1, frame2, frame3, model_width, model_height);

        std::cout << "Input tensor shape: " << input_tensor.sizes() << std::endl;

        // 5. Make prediction
        std::cout << "Running inference..." << std::endl;
        torch::NoGradGuard no_grad;

        auto prediction = model->inference(input_tensor);

        // 6. Process results
        if (prediction.first != -1 && prediction.second != -1)
        {
            std::cout << "Ball detected at coordinates: ("
                      << prediction.first << ", " << prediction.second << ")" << std::endl;

            // Scale coordinates back to original video dimensions if needed
            int original_width = 1280; // Example original video width
            int original_height = 720; // Example original video height

            int scaled_x = static_cast<int>(prediction.first * (original_width / model_width));
            int scaled_y = static_cast<int>(prediction.second * (original_height / model_height));

            std::cout << "Scaled to original video coordinates: ("
                      << scaled_x << ", " << scaled_y << ")" << std::endl;
        }
        else
        {
            std::cout << "No ball detected in the frames." << std::endl;
        }
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}