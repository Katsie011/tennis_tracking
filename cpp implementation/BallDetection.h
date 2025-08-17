#ifndef BALL_DETECTION_H
#define BALL_DETECTION_H

#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include "BallTrackNet.cpp"

struct Position
{
    int x;
    int y;

    Position();
    Position(int x, int y);
    bool isValid() const;
    double distanceTo(const Position &other) const;
};

class BallDetector
{
public:
    BallDetector(const std::string &weights_path, int out_channels = 2);
    ~BallDetector();

    void loadModel(const std::string &weights_path);
    Position detectBall(const cv::Mat &frame);
    std::vector<Position> getCoordinates() const;
    std::vector<int> getBouncesIndices() const;
    int getVideoWidth() const;
    int getVideoHeight() const;
    void clearData();
    void setThresholdDistance(int threshold);
    cv::Mat getLastFrame();
    cv::Mat getBeforeLastFrame();
    
private:
    BallTrackerNet detector;
    torch::Device device;

    int video_width;
    int video_height;
    int model_input_width;
    int model_input_height;
    int threshold_dist;

    cv::Mat current_frame;
    cv::Mat last_frame;
    cv::Mat before_last_frame;

    std::vector<Position> xy_coordinates;
    std::vector<int> bounces_indices;

    // Private methods
    torch::Tensor combine_three_frames(const cv::Mat &frame1, const cv::Mat &frame2, const cv::Mat &frame3);
};

#endif // BALL_DETECTION_H
