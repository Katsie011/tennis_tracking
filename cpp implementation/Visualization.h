#ifndef VISUALIZATION_H
#define VISUALIZATION_H

#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include "BallDetection.h"

class Visualization
{
public:
    Visualization(int display_width = 1280, int display_height = 720);
    ~Visualization() = default;

    // Main visualization method
    void visualizeFrame(const cv::Mat &current_frame,
                        const cv::Mat &last_frame,
                        const cv::Mat &before_last_frame,
                        const Position &ball_position,
                        const std::vector<Position> &ball_trail,
                        int frame_number);

    // Show the 3-frame input that goes to the model
    void showModelInput(const cv::Mat &frame1, const cv::Mat &frame2, const cv::Mat &frame3);

    // Show ball detection results
    void showDetectionResult(const cv::Mat &frame, const Position &ball_pos,
                             const std::vector<Position> &trail);

    // Save visualization
    void saveVisualization(const std::string &filename);

    // Set display options
    void setShowTrail(bool show) { show_trail = show; }
    void setShowModelInput(bool show) { show_model_input = show; }
    void setTrailLength(int length) { trail_length = length; }

private:
    int display_width;
    int display_height;
    bool show_trail;
    bool show_model_input;
    int trail_length;

    // Helper methods
    cv::Mat createModelInputDisplay(const cv::Mat &frame1, const cv::Mat &frame2, const cv::Mat &frame3);
    cv::Mat drawBallTrail(const cv::Mat &frame, const std::vector<Position> &trail);
    cv::Mat addTextOverlay(const cv::Mat &frame, const Position &ball_pos, int frame_number);
    cv::Mat createSideBySideDisplay(const cv::Mat &original, const cv::Mat &processed);
};

#endif // VISUALIZATION_H
