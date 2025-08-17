#include <torch/torch.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <filesystem>
#include "BallDetection.h"
#include "Visualization.h"
#include "CourtDetection.h"

int main(int argc, char *argv[])
{
    try
    {
        // 1. Parse arguments for weights and video path, with defaults
        std::string default_weights_path = "TrackNet/Weights_traced_model.pt";
        std::string default_video_path = "Data/alcaraz_vs_sinner.webp";
        std::string weights_path = default_weights_path;
        std::string video_path = default_video_path;

        if (argc >= 2)
        {
            weights_path = argv[1];
        }
        if (argc >= 3)
        {
            video_path = argv[2];
        }

        std::cout << "Using weights: " << weights_path << std::endl;
        std::cout << "Using video: " << video_path << std::endl;

        // 2. Initialize the BallDetector
        std::cout << "Initializing BallDetector..." << std::endl;
        BallDetector detector(weights_path, 2);
        std::cout << "BallDetector initialized successfully!" << std::endl;

        // 3. Load the video data
        std::cout << "Loading video data..." << std::endl;
        cv::VideoCapture cap(video_path);
        if (!cap.isOpened())
        {
            std::cerr << "Error: Could not open video file " << video_path << std::endl;
            return -1;
        }

        // Get video properties
        int total_frames = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));
        std::cout << "Video has " << total_frames << " frames" << std::endl;

        // Initialize court detector ONCE, outside the loop
        CourtDetector court_detector(detector.getVideoWidth(), detector.getVideoHeight());

        // 3. Process frames
        cv::Mat frame;
        int frame_count = 0;

        Visualization viz(detector.getVideoWidth(), detector.getVideoHeight());

        while (cap.read(frame))
        {
            frame_count++;
            std::cout << "Processing frame " << frame_count << "/" << total_frames << std::endl;

            // Debug: Check frame dimensions
            std::cout << "Frame " << frame_count << " dimensions: " << frame.cols << "x" << frame.rows << std::endl;

            // Detect court first
            CourtDetector court_detector(detector.getVideoWidth(), detector.getVideoHeight());
            CourtCorners court_corners = court_detector.detectCourt(frame);

            // Get the court overlay frame - ADD ERROR CHECKING
            cv::Mat court_overlay = court_detector.getProcessedFrame();
            if (court_overlay.empty())
            {
                std::cout << "Court detection failed, using original frame" << std::endl;
                court_overlay = frame.clone(); // Fallback to original frame
            }

            // Debug: Check court_overlay dimensions
            std::cout << "Court overlay dimensions: " << court_overlay.cols << "x" << court_overlay.rows << std::endl;

            // Detect ball in this frame
            Position ball_pos = detector.detectBall(frame);

            // Get the ball trail for visualization
            std::vector<Position> ball_trail = detector.getCoordinates();

            // Visualize the frame with court detection
            viz.visualizeFrame(court_overlay, // Use court overlay instead of original frame
                               detector.getLastFrame(),
                               detector.getBeforeLastFrame(),
                               ball_pos,
                               ball_trail,
                               frame_count);

            if (ball_pos.isValid())
            {
                std::cout << "Ball detected at: (" << ball_pos.x << ", " << ball_pos.y << ")" << std::endl;

                // Draw ball location on frame
                cv::circle(frame, cv::Point(ball_pos.x, ball_pos.y), 20, cv::Scalar(0, 255, 0), 3);
            }
            else
            {
                std::cout << "No ball detected in frame " << frame_count << std::endl;
            }

            // Save every 10th frame for visualization
            if (frame_count % 10 == 0)
            {
                std::string filename = "frame_" + std::to_string(frame_count) + ".jpg";
                cv::imwrite(filename, frame);
                std::cout << "Saved " << filename << std::endl;
            }

            // Process only first 100 frames for testing
            if (frame_count >= 100)
                break;
        }

        // 4. Get final results
        std::vector<Position> all_positions = detector.getCoordinates();
        std::cout << "\nDetection complete!" << std::endl;
        std::cout << "Total positions recorded: " << all_positions.size() << std::endl;
        std::cout << "Video dimensions: " << detector.getVideoWidth() << "x" << detector.getVideoHeight() << std::endl;

        cap.release();
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}